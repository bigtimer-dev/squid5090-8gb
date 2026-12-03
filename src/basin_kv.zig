//! BasinKV bounded-VRAM sparse bulk KV subsystem (8 global NoPE visits).
//!
//! Cross-feature invariants enforced here:
//! 1. **Tail ring vs cold host tier (R01):** `basin_host_*` holds sealed 16-token blocks
//!    `[0 .. sealed_blks * 16)`. The VRAM `k_cache`/`v_cache` arrays act as a circular
//!    `tail_cap` (1,536-token) ring. `flush_partial_tail(pos)` MUST NOT copy from the ring
//!    when `pos <= sealed_blks * 16` or when `tok0 = pos & ~15` has already been overwritten
//!    by newer decode positions (`tok0 < current_position -| tail_cap`).
//! 2. **Lookahead pre-admission (R08):** Eligible blocks exiting the 1,024-token local tail
//!    must be computed for the next step `pos0 + batch_size` (clamped to `pos0 >> 4` sealed
//!    blocks) so attention sinks and exiting blocks are never dropped for a step.
//! 3. **VRAM sizing parity:** `compute_vram_bytes` and `init_buffers` allocate identical
//!    aligned sizes from `Engine.arena`.

const std = @import("std");
const constants = @import("constants.zig");
const cuda = @import("cuda.zig");
const tiger = @import("tiger.zig");

pub const global_visit_count: usize = 8;
pub const block_tokens: u32 = 16;
pub const tail_cap: u32 = 1536; // 1024 + 512 (exact 96 x 16 blocks -> zero wrap inside any block)
pub const c_stride: u32 = 32;
pub const prefill_tile_toks: u32 = 8192; // 8.5 MiB Q4 tile inside idle 36 MiB p_moe_act_h

pub const Config = struct {
    enabled: bool = false,
    resident_tokens: u32 = 2048,
    w_blks: u32 = 128,
    cap_c: u32 = 8,
    alpha: f32 = 0.25,
    cofetch: i32 = 1,
};

pub const PartialTailCopy = struct {
    tok0: u32,
    r_slot: u32,
    rem: u32,
};

pub const TailRestoreRange = struct {
    tail_start: u32,
    tail_n: u32,
};

pub fn enabled_env() bool {
    if (tiger.getenv("SQUID_BASIN_KV")) |v| {
        const s = std.mem.span(v);
        return s.len > 0 and !std.mem.eql(u8, s, "0") and !std.mem.eql(u8, s, "off") and !std.mem.eql(u8, s, "false");
    }
    return false;
}

pub fn config_env() Config {
    var cfg = Config{};
    if (!enabled_env()) return cfg;
    cfg.enabled = true;
    if (tiger.getenv("SQUID_BASIN_RESIDENT")) |v| {
        if (std.fmt.parseInt(u32, std.mem.span(v), 10)) |parsed| {
            const clamped = @min(@as(u32, 8192), @max(@as(u32, 512), parsed));
            cfg.resident_tokens = (clamped + 255) & ~@as(u32, 255);
        } else |_| {}
    }
    cfg.w_blks = cfg.resident_tokens / block_tokens;
    if (tiger.getenv("SQUID_BASIN_CAP")) |v| {
        if (std.fmt.parseInt(u32, std.mem.span(v), 10)) |parsed| {
            cfg.cap_c = @min(c_stride, @max(@as(u32, 1), parsed));
        } else |_| {}
    }
    if (tiger.getenv("SQUID_BASIN_ALPHA")) |v| {
        if (std.fmt.parseFloat(f32, std.mem.span(v))) |parsed| {
            cfg.alpha = parsed;
        } else |_| {}
    }
    if (tiger.getenv("SQUID_BASIN_COFETCH")) |v| {
        const s = std.mem.span(v);
        if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "off")) cfg.cofetch = 0;
    }
    return cfg;
}

/// Number of 16-token blocks covering `context_tokens_max`.
pub fn blocks_for_context(context_tokens_max: u32) u32 {
    return (context_tokens_max + block_tokens - 1) / block_tokens;
}

/// Number of complete 16-token blocks sealed at `pos`.
pub fn sealed_blocks_for_pos(pos: u32) u32 {
    return pos >> 4;
}

/// Compute the trailing partial-block `[tok0 .. pos)` range to copy from VRAM tail_ring to
/// `basin_host_*`, or `null` if no copy should occur (aligned, already sealed in host, or
/// evicted from the circular VRAM tail ring by newer decode steps).
pub fn partial_tail_copy(pos: u32, current_position: i32, sealed_blks: u32) ?PartialTailCopy {
    const rem: u32 = pos & (block_tokens - 1);
    if (rem == 0) return null;
    if (pos <= sealed_blks * block_tokens) return null;
    const tok0: u32 = pos & ~@as(u32, block_tokens - 1);
    const cur_pos: u32 = @intCast(@max(current_position, 0));
    if (tok0 < cur_pos -| tail_cap) return null;
    return .{
        .tok0 = tok0,
        .r_slot = tok0 % tail_cap,
        .rem = rem,
    };
}

/// Compute the `[tail_start .. tail_start + tail_n)` suffix copied back into VRAM tail rings on restore.
pub fn tail_restore_range(token_count: u32) TailRestoreRange {
    const tail_n: u32 = @min(token_count, tail_cap);
    return .{
        .tail_start = token_count - tail_n,
        .tail_n = tail_n,
    };
}

/// Eligible bulk block count at `pos` for post-prefill priming (`seal_and_prime`).
pub fn prime_elig_end(pos: u32) u32 {
    if (pos <= constants.rel_extent) return 0;
    const tail_start: u32 = (pos - constants.rel_extent + 1) & ~@as(u32, block_tokens - 1);
    return tail_start >> 4;
}

/// Eligible bulk block count pre-admitted during decode lookahead (R08 invariant:
/// pre-admit for `pos0 + batch_size`, clamped to already-sealed blocks `pos0 >> 4`).
pub fn lookahead_elig_end(pos0: u32, batch_size: u32) u32 {
    const pos_next: u32 = pos0 +| batch_size;
    if (pos_next <= constants.rel_extent) return 0;
    const tail_start: u32 = (pos_next - constants.rel_extent + 1) & ~@as(u32, block_tokens - 1);
    return @min(tail_start >> 4, pos0 >> 4);
}

pub fn compute_vram_bytes(context_tokens_max: u32, cfg: Config) u64 {
    if (!cfg.enabled) return 0;
    const a = constants.vram_alignment_bytes;
    const m64: u64 = blocks_for_context(context_tokens_max);
    const w_blks64: u64 = cfg.w_blks;
    const w_tok64: u64 = cfg.resident_tokens;
    const n_kv: u64 = constants.kv_head_count;
    const d_head: u64 = constants.head_dim;
    const hot_data_bytes: u64 = tiger.align_up_u64(n_kv * w_tok64 * (d_head / 2), a);
    const hot_scale_bytes: u64 = tiger.align_up_u64(n_kv * w_tok64 * constants.kv_q4_groups_per_head * 2, a);
    const idx_q_bytes: u64 = tiger.align_up_u64(n_kv * m64 * d_head, a);
    const idx_s_bytes: u64 = tiger.align_up_u64(n_kv * m64 * 4, a);
    const g2c_bytes: u64 = tiger.align_up_u64(n_kv * w_blks64 * 4, a);
    const c2g_bytes: u64 = tiger.align_up_u64(n_kv * m64 * 4, a);
    const admit_bytes: u64 = tiger.align_up_u64(n_kv * c_stride * 4, a);
    const step_bytes: u64 = tiger.align_up_u64(n_kv * 4, a);
    const q_snap_bytes: u64 = tiger.align_up_u64(@as(u64, constants.mtp_block_size_max) * constants.query_dim * 4, a);

    var total: u64 = idx_s_bytes; // shared basin_scores
    const per_g: u64 = 2 * hot_data_bytes + 2 * hot_scale_bytes +
        2 * idx_q_bytes + 2 * idx_s_bytes +
        2 * g2c_bytes + c2g_bytes + 2 * admit_bytes + step_bytes + q_snap_bytes;
    total += per_g * global_visit_count;
    return total;
}

pub fn init_buffers(self: anytype, context_tokens_max: u32) void {
    const m64: u64 = self.basin_m_blks;
    const w_blks64: u64 = self.basin_cfg.w_blks;
    const w_tok64: u64 = self.basin_cfg.resident_tokens;
    const n_kv: u64 = constants.kv_head_count;
    const d_head: u64 = constants.head_dim;
    const hot_data_bytes: u64 = n_kv * w_tok64 * (d_head / 2);
    const hot_scale_bytes: u64 = n_kv * w_tok64 * constants.kv_q4_groups_per_head * 2;
    const idx_q_elems: u64 = n_kv * m64 * d_head;
    const idx_s_elems: u64 = n_kv * m64;
    const g2c_elems: u64 = n_kv * w_blks64;
    const c2g_elems: u64 = n_kv * m64;
    const admit_elems: u64 = n_kv * c_stride;
    const q_snap_elems: u64 = @as(u64, constants.mtp_block_size_max) * constants.query_dim;

    self.basin_scores = self.arena.alloc_many(f32, idx_s_elems);
    var gi: usize = 0;
    while (gi < global_visit_count) : (gi += 1) {
        self.basin_hot_k[gi] = self.arena.alloc_raw(hot_data_bytes);
        self.basin_hot_v[gi] = self.arena.alloc_raw(hot_data_bytes);
        self.basin_hot_ks[gi] = self.arena.alloc_raw(hot_scale_bytes);
        self.basin_hot_vs[gi] = self.arena.alloc_raw(hot_scale_bytes);
        self.basin_idx_kmin[gi] = self.arena.alloc_many(i8, idx_q_elems);
        self.basin_idx_kmax[gi] = self.arena.alloc_many(i8, idx_q_elems);
        self.basin_idx_smin[gi] = self.arena.alloc_many(f32, idx_s_elems);
        self.basin_idx_smax[gi] = self.arena.alloc_many(f32, idx_s_elems);
        self.basin_g2c[gi] = self.arena.alloc_many(i32, g2c_elems);
        self.basin_c2g[gi] = self.arena.alloc_many(i32, c2g_elems);
        self.basin_lrs[gi] = self.arena.alloc_many(i32, g2c_elems);
        self.basin_admit_src[gi] = self.arena.alloc_many(i32, admit_elems);
        self.basin_admit_dst[gi] = self.arena.alloc_many(i32, admit_elems);
        self.basin_step_h[gi] = self.arena.alloc_many(i32, n_kv);
        self.basin_q_snap[gi] = self.arena.alloc_many(f32, q_snap_elems);
    }

    // Single mapped pinned host buffer for all 8 global visits' cold Q4 KV (NHD layout, zero VRAM!)
    const a = constants.vram_alignment_bytes;
    const ctx64: u64 = context_tokens_max;
    const hk_bytes: u64 = tiger.align_up_u64(ctx64 * (constants.kv_dim / 2), a);
    const hs_bytes: u64 = tiger.align_up_u64(ctx64 * constants.kv_q4_scales_per_token * 2, a);
    const per_visit_host: u64 = 2 * hk_bytes + 2 * hs_bytes;
    const total_host: u64 = per_visit_host * global_visit_count;
    var h_raw: ?*anyopaque = null;
    var d_raw: ?*anyopaque = null;
    tiger.assert_cuda(cuda.squid_cuda_malloc_host_pinned(&h_raw, @intCast(total_host), 1));
    tiger.assert_cuda(cuda.squid_cuda_host_get_device_pointer(&d_raw, h_raw.?));
    self.basin_host_base_h = h_raw;
    self.basin_host_base_d = d_raw;
    const h_base: usize = @intFromPtr(h_raw.?);
    const d_base: usize = @intFromPtr(d_raw.?);
    gi = 0;
    while (gi < global_visit_count) : (gi += 1) {
        const v_off: usize = @intCast(@as(u64, gi) * per_visit_host);
        const ok: usize = v_off;
        const ov: usize = ok + @as(usize, @intCast(hk_bytes));
        const oks: usize = ov + @as(usize, @intCast(hk_bytes));
        const ovs: usize = oks + @as(usize, @intCast(hs_bytes));
        self.basin_host_k_h[gi] = @ptrFromInt(h_base + ok);
        self.basin_host_v_h[gi] = @ptrFromInt(h_base + ov);
        self.basin_host_ks_h[gi] = @ptrFromInt(h_base + oks);
        self.basin_host_vs_h[gi] = @ptrFromInt(h_base + ovs);
        self.basin_host_k_d[gi] = @ptrFromInt(d_base + ok);
        self.basin_host_v_d[gi] = @ptrFromInt(d_base + ov);
        self.basin_host_ks_d[gi] = @ptrFromInt(d_base + oks);
        self.basin_host_vs_d[gi] = @ptrFromInt(d_base + ovs);
    }
    const host_gib: f64 = @as(f64, @floatFromInt(total_host)) / (1024.0 * 1024.0 * 1024.0);
    const basin_vram_mib: f64 = @as(f64, @floatFromInt(compute_vram_bytes(context_tokens_max, self.basin_cfg))) / (1024.0 * 1024.0);
    tiger.print_stdout(
        "[basin] Sparse bulk KV ON: W={d} tok ({d} blks), C={d}, Quest INT8 alpha={d:.2}, cofetch={d} | GPU={d:.1} MiB + tail={d} tok | pinned host={d:.2} GiB\n",
        .{ self.basin_cfg.resident_tokens, self.basin_cfg.w_blks, self.basin_cfg.cap_c, self.basin_cfg.alpha, self.basin_cfg.cofetch, basin_vram_mib, tail_cap, host_gib },
    );
}

pub fn deinit(self: anytype) void {
    if (self.basin_host_base_h) |p| tiger.assert_cuda(cuda.squid_cuda_free_host(p));
    if (self.basin_join_ev) |e| tiger.assert_cuda(cuda.squid_cuda_event_destroy(e));
    if (self.basin_fork_ev) |e| tiger.assert_cuda(cuda.squid_cuda_event_destroy(e));
    if (self.basin_stream) |s| tiger.assert_cuda(cuda.squid_cuda_stream_destroy(s));
}

pub fn reset(self: anytype) void {
    if (!self.basin_enabled) return;
    const n_kv: usize = constants.kv_head_count;
    const g2c_bytes: usize = n_kv * self.basin_cfg.w_blks * @sizeOf(i32);
    const c2g_bytes: usize = n_kv * self.basin_m_blks * @sizeOf(i32);
    const step_bytes: usize = n_kv * @sizeOf(i32);
    const q_snap_bytes: usize = constants.mtp_block_size_max * constants.query_dim * @sizeOf(f32);
    var gi: usize = 0;
    while (gi < global_visit_count) : (gi += 1) {
        tiger.assert_cuda(cuda.squid_cuda_memset_async(@ptrCast(self.basin_g2c[gi]), 0xFF, g2c_bytes, self.stream));
        tiger.assert_cuda(cuda.squid_cuda_memset_async(@ptrCast(self.basin_c2g[gi]), 0xFF, c2g_bytes, self.stream));
        tiger.assert_cuda(cuda.squid_cuda_memset_async(@ptrCast(self.basin_lrs[gi]), 0, g2c_bytes, self.stream));
        tiger.assert_cuda(cuda.squid_cuda_memset_async(@ptrCast(self.basin_step_h[gi]), 0, step_bytes, self.stream));
        tiger.assert_cuda(cuda.squid_cuda_memset_async(@ptrCast(self.basin_q_snap[gi]), 0, q_snap_bytes, self.stream));
    }
    self.basin_sealed_blks = 0;
}

/// Flush all complete 16-token blocks AND any trailing partial-block tokens `[pos & ~15 .. pos)`
/// from VRAM tail_ring into pinned host cold KV so host holds exact `[0..pos)` before checkpoint/save.
pub fn flush_partial_tail(self: anytype, pos: u32) void {
    if (!self.basin_enabled) return;
    flush_and_seal_to(self, pos);
    const pt = partial_tail_copy(pos, self.current_position, self.basin_sealed_blks) orelse return;
    const r_k_off: usize = @as(usize, pt.r_slot) * (constants.kv_dim / 2);
    const r_s_off: usize = @as(usize, pt.r_slot) * constants.kv_q4_scales_per_token * 2;
    const h_k_off: usize = @as(usize, pt.tok0) * (constants.kv_dim / 2);
    const h_s_off: usize = @as(usize, pt.tok0) * constants.kv_q4_scales_per_token * 2;
    const rem_k_bytes: usize = @as(usize, pt.rem) * (constants.kv_dim / 2);
    const rem_s_bytes: usize = @as(usize, pt.rem) * constants.kv_q4_scales_per_token * 2;
    var gi: usize = 0;
    while (gi < global_visit_count) : (gi += 1) {
        const vi: usize = self.basin_g_to_visit[gi];
        const k_dev_base: usize = @intFromPtr(self.k_cache[vi].?);
        const v_dev_base: usize = @intFromPtr(self.v_cache[vi].?);
        const ks_dev_base: usize = @intFromPtr(self.k_scale[vi].?);
        const vs_dev_base: usize = @intFromPtr(self.v_scale[vi].?);
        tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(self.basin_host_k_h[gi] + h_k_off), @ptrFromInt(k_dev_base + r_k_off), rem_k_bytes, self.stream));
        tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(self.basin_host_v_h[gi] + h_k_off), @ptrFromInt(v_dev_base + r_k_off), rem_k_bytes, self.stream));
        tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(self.basin_host_ks_h[gi] + h_s_off), @ptrFromInt(ks_dev_base + r_s_off), rem_s_bytes, self.stream));
        tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(self.basin_host_vs_h[gi] + h_s_off), @ptrFromInt(vs_dev_base + r_s_off), rem_s_bytes, self.stream));
    }
}

/// Re-populate VRAM tail rings from pinned host cold KV `[pos - tail .. pos)`, reset hot slabs, and re-seal/prime.
pub fn restore_to_pos(self: anytype, token_count: u32) void {
    if (!self.basin_enabled) return;
    const r = tail_restore_range(token_count);
    if (r.tail_n > 0) {
        var gi: usize = 0;
        while (gi < global_visit_count) : (gi += 1) {
            const vi_g: usize = self.basin_g_to_visit[gi];
            const d_k_off: usize = @as(usize, r.tail_start) * (constants.kv_dim / 2);
            const d_s_off: usize = @as(usize, r.tail_start) * constants.kv_q4_scales_per_token * 2;
            cuda.squid_launch_basin_copy_q4_to_ring(
                @ptrFromInt(@intFromPtr(self.basin_host_k_d[gi].?) + d_k_off),
                @ptrFromInt(@intFromPtr(self.basin_host_v_d[gi].?) + d_k_off),
                @ptrFromInt(@intFromPtr(self.basin_host_ks_d[gi].?) + d_s_off),
                @ptrFromInt(@intFromPtr(self.basin_host_vs_d[gi].?) + d_s_off),
                self.k_cache[vi_g].?,
                self.v_cache[vi_g].?,
                self.k_scale[vi_g].?,
                self.v_scale[vi_g].?,
                @intCast(r.tail_start),
                @intCast(r.tail_n),
                @intCast(tail_cap),
                self.stream,
            );
        }
    }
    reset(self);
    seal_and_prime(self, token_count);
}

/// Flush & seal any newly completed 16-token blocks in `[basin_sealed_blks .. pos >> 4)`
/// from VRAM tail_ring into pinned host cold KV + GPU Quest INT8 index.
/// Zero work on 15 out of 16 tokens; ~10 us once every 16 tokens.
pub fn flush_and_seal_to(self: anytype, pos: u32) void {
    if (!self.basin_enabled) return;
    const target_blks: u32 = sealed_blocks_for_pos(pos);
    if (target_blks <= self.basin_sealed_blks) return;
    const start_blk: u32 = self.basin_sealed_blks;
    const n_blks: u32 = target_blks - start_blk;
    const blk_k_bytes: usize = block_tokens * (constants.kv_dim / 2);
    const blk_s_bytes: usize = block_tokens * constants.kv_q4_scales_per_token * 2;
    var gi: usize = 0;
    while (gi < global_visit_count) : (gi += 1) {
        const vi: usize = self.basin_g_to_visit[gi];
        const k_dev_base: usize = @intFromPtr(self.k_cache[vi].?);
        const v_dev_base: usize = @intFromPtr(self.v_cache[vi].?);
        const ks_dev_base: usize = @intFromPtr(self.k_scale[vi].?);
        const vs_dev_base: usize = @intFromPtr(self.v_scale[vi].?);
        var blk: u32 = start_blk;
        while (blk < target_blks) : (blk += 1) {
            const tok0: u32 = blk * block_tokens;
            const r_slot: u32 = tok0 % tail_cap;
            const r_k_off: usize = @as(usize, r_slot) * (constants.kv_dim / 2);
            const r_s_off: usize = @as(usize, r_slot) * constants.kv_q4_scales_per_token * 2;
            const h_k_off: usize = @as(usize, tok0) * (constants.kv_dim / 2);
            const h_s_off: usize = @as(usize, tok0) * constants.kv_q4_scales_per_token * 2;
            tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(self.basin_host_k_h[gi] + h_k_off), @ptrFromInt(k_dev_base + r_k_off), blk_k_bytes, self.stream));
            tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(self.basin_host_v_h[gi] + h_k_off), @ptrFromInt(v_dev_base + r_k_off), blk_k_bytes, self.stream));
            tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(self.basin_host_ks_h[gi] + h_s_off), @ptrFromInt(ks_dev_base + r_s_off), blk_s_bytes, self.stream));
            tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(self.basin_host_vs_h[gi] + h_s_off), @ptrFromInt(vs_dev_base + r_s_off), blk_s_bytes, self.stream));
        }
        cuda.squid_launch_basin_seal_quest_from_q4(
            self.k_cache[vi].?,
            self.k_scale[vi].?,
            @intCast(tail_cap),
            @intCast(start_blk),
            @intCast(n_blks),
            @intCast(self.basin_m_blks),
            self.basin_idx_kmin[gi],
            self.basin_idx_kmax[gi],
            self.basin_idx_smin[gi],
            self.basin_idx_smax[gi],
            self.stream,
        );
    }
    self.basin_sealed_blks = target_blks;
}

/// After batched prefill reaches `pos` (where host cold KV already holds `[0..pos)`),
/// seal any unsealed blocks into Quest INT8 and prime all `w_blks` hot slots via UVA gather.
pub fn seal_and_prime(self: anytype, pos: u32) void {
    if (!self.basin_enabled) return;
    const total_blks: u32 = sealed_blocks_for_pos(pos);
    if (total_blks > self.basin_sealed_blks) {
        const start_blk: u32 = self.basin_sealed_blks;
        const n_blks: u32 = total_blks - start_blk;
        var gi: usize = 0;
        while (gi < global_visit_count) : (gi += 1) {
            cuda.squid_launch_basin_seal_quest_from_q4(
                self.basin_host_k_d[gi].?,
                self.basin_host_ks_d[gi].?,
                @intCast(self.context_tokens_max),
                @intCast(start_blk),
                @intCast(n_blks),
                @intCast(self.basin_m_blks),
                self.basin_idx_kmin[gi],
                self.basin_idx_kmax[gi],
                self.basin_idx_smin[gi],
                self.basin_idx_smax[gi],
                self.stream,
            );
        }
        self.basin_sealed_blks = total_blks;
    }
    const elig_end: u32 = prime_elig_end(pos);
    if (elig_end == 0) return;
    const target_fill: u32 = @min(elig_end, self.basin_cfg.w_blks);
    const passes: u32 = (target_fill + c_stride - 1) / c_stride;
    var gi: usize = 0;
    while (gi < global_visit_count) : (gi += 1) {
        var p: u32 = 0;
        while (p < passes) : (p += 1) {
            cuda.squid_launch_basin_lookahead(
                self.basin_q_snap[gi],
                self.basin_idx_kmin[gi],
                self.basin_idx_kmax[gi],
                self.basin_idx_smin[gi],
                self.basin_idx_smax[gi],
                self.basin_scores,
                self.basin_g2c[gi],
                self.basin_c2g[gi],
                self.basin_lrs[gi],
                self.basin_admit_src[gi],
                self.basin_admit_dst[gi],
                self.basin_step_h[gi],
                self.basin_host_k_d[gi].?,
                self.basin_host_v_d[gi].?,
                self.basin_host_ks_d[gi].?,
                self.basin_host_vs_d[gi].?,
                self.basin_hot_k[gi].?,
                self.basin_hot_v[gi].?,
                self.basin_hot_ks[gi].?,
                self.basin_hot_vs[gi].?,
                1,
                @intCast(self.basin_m_blks),
                @intCast(self.basin_cfg.w_blks),
                @intCast(c_stride),
                @intCast(c_stride),
                @intCast(elig_end),
                null,
                self.basin_cfg.alpha,
                self.basin_cfg.cofetch,
                self.stream,
            );
        }
    }
}
