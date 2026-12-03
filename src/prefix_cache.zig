//! Host-RAM prefix KV cache, side-request shield, and PrefixStore snapshot bridge.
//!
//! Cross-feature invariants enforced here:
//! 1. **Local state layout parity:** `compute_local_state_bytes`, `save_local_state_checkpoint`,
//!    and `restore_local_state_bytes` walk the exact same visit/ring/DSpark byte order and
//!    assert `off == local_state_bytes`.
//! 2. **BasinKV flush before snapshot/shield save (R01, R09):** Before reading `basin_host_*`
//!    on a save or checkpoint, `basin_kv.flush_partial_tail(pos)` flushes any unsealed trailing
//!    tokens (skipping wrapped ring positions) and syncs the stream; on restore,
//!    `basin_kv.restore_to_pos(token_count)` repopulates VRAM tail rings and primes hot slabs.
//! 3. **Image boundary safety:** `filter_snapshot_images` refuses to save a snapshot if an
//!    image token span straddles the cut (`start < len < start + tokens`).
//! 4. **Checkpoint persistence preference:** `select_persist_checkpoint` prefers slot 2
//!    (`prefill_end`) over slot 3 (`decode_end`) because OpenAI clients strip thinking tokens
//!    from assistant turns.

const std = @import("std");
const constants = @import("constants.zig");
const cuda = @import("cuda.zig");
const tiger = @import("tiger.zig");
const vision_mod = @import("vision.zig");
const prefix_store_mod = @import("prefix_store.zig");
const basin_kv = @import("basin_kv.zig");

pub const checkpoint_count: usize = 4;
pub const side_shield_max_tokens: u32 = 16384;
/// A side request is shielded only if its prompt leaves at least this much room for the reply inside the shield.
pub const side_min_reply_tokens: u32 = 512;

pub const LocalStateCheckpoint = struct {
    pos: u32 = 0,
    valid: bool = false,
    data: []u8 = &.{},
};

pub const PrefixCache = struct {
    enabled: bool = false,
    local_state_bytes: usize = 0,
    session_tokens: []i32 = &.{},
    session_len: u32 = 0,
    session_use_mtp: bool = false,
    gpu_live_at_pos: i32 = -1,
    checkpoints: [checkpoint_count]LocalStateCheckpoint = @splat(.{}),
    side_shield_max_tokens: u32 = 0,
    side_shield_buf: []u8 = &.{},
    store: prefix_store_mod.PrefixStore = .{},
    active_store_id: u64 = 0,
    last_persisted_len: u32 = 0,
};

pub const KVByteSizes = struct {
    data: usize,
    scale: usize,
};

pub const PersistChoice = struct {
    slot_idx: usize,
    pos: u32,
};

pub fn global_kv_bytes_for_tokens(kv_format: constants.KVFormat, token_count: u32) KVByteSizes {
    const tc: usize = token_count;
    return switch (kv_format) {
        .bf16 => .{ .data = tc * constants.kv_dim * 2, .scale = 0 },
        .fp8 => .{ .data = tc * constants.kv_dim, .scale = tc * constants.kv_head_count * 2 },
        .q4, .wht_q4 => .{ .data = tc * (constants.kv_dim / 2), .scale = tc * constants.kv_q4_scales_per_token * 2 },
    };
}

pub fn compute_local_state_bytes_for(
    schedule: *const [constants.visit_count]constants.VisitInfo,
    local_kv_format: constants.KVFormat,
    kv_format: constants.KVFormat,
    kv_cap: *const [constants.visit_count]i32,
    has_dspark: bool,
    ds_kv_cap: *const [constants.mtp_layer_count]i32,
    ds_ring_sink: i32,
) usize {
    var total: usize = 0;
    var vi: u32 = 0;
    while (vi < constants.visit_count) : (vi += 1) {
        if (!schedule[vi].is_global) {
            const sz = global_kv_bytes_for_tokens(local_kv_format, @intCast(kv_cap[vi]));
            total += 2 * (sz.data + sz.scale);
        }
        total += 2 * constants.sconv_ring_slots * constants.kv_dim * 4;
        total += 2 * constants.sconv_ring_slots * constants.hidden_dim * 4;
    }
    if (has_dspark) {
        var ml: u32 = 0;
        while (ml < constants.mtp_layer_count) : (ml += 1) {
            if (constants.is_mtp_local_layer(ml)) {
                total += 2 * @as(usize, @intCast(ds_kv_cap[ml])) * constants.kv_dim * 2;
            } else if (ds_ring_sink > 0) {
                const dsz = global_kv_bytes_for_tokens(kv_format, @intCast(ds_kv_cap[ml]));
                total += 2 * (dsz.data + dsz.scale);
            }
        }
        total += constants.sconv_ring_slots * constants.hidden_dim * 4;
    }
    return total;
}

pub fn compute_global_kv_prefix_bytes_for(
    schedule: *const [constants.visit_count]constants.VisitInfo,
    kv_format: constants.KVFormat,
    token_count: u32,
    has_dspark: bool,
    ds_kv_cap_1: i32,
    ds_ring_sink: i32,
) usize {
    const sz = global_kv_bytes_for_tokens(kv_format, token_count);
    var total: usize = 0;
    var vi: u32 = 0;
    while (vi < constants.visit_count) : (vi += 1) {
        if (schedule[vi].is_global) {
            total += 2 * sz.data + 2 * sz.scale;
        }
    }
    if (has_dspark and ds_ring_sink == 0) {
        const ds_tokens: u32 = @min(token_count, @as(u32, @intCast(ds_kv_cap_1)));
        const dsz = global_kv_bytes_for_tokens(kv_format, ds_tokens);
        total += 2 * dsz.data + 2 * dsz.scale; // DSpark layer 1 (global)
    }
    return total;
}

/// Prefer slot 2 (`prefill_end`) over slot 3 (`decode_end`) so assistant thinking tokens
/// stripped by OpenAI clients do not invalidate next-turn prefix reuse.
pub fn select_persist_checkpoint(
    checkpoints: *const [checkpoint_count]LocalStateCheckpoint,
    session_len: u32,
    min_tokens: u32,
) ?PersistChoice {
    const ckpt2 = checkpoints[2];
    if (ckpt2.valid and ckpt2.pos <= session_len and ckpt2.pos >= min_tokens) {
        return .{ .slot_idx = 2, .pos = ckpt2.pos };
    }
    var best_slot: ?usize = null;
    var best_pos: u32 = 0;
    for (checkpoints, 0..) |ckpt, sidx| {
        if (ckpt.valid and ckpt.pos <= session_len and ckpt.pos >= min_tokens and ckpt.pos > best_pos) {
            best_pos = ckpt.pos;
            best_slot = sidx;
        }
    }
    const sidx = best_slot orelse return null;
    return .{ .slot_idx = sidx, .pos = best_pos };
}

/// Collect images strictly contained in `[0 .. token_count)`. Returns `null` if any image
/// straddles the cut boundary (`im.start < token_count < im.start + im.tokens`).
pub fn filter_snapshot_images(
    images: []const vision_mod.SessionImage,
    token_count: usize,
    out: *[vision_mod.images_per_request_max]vision_mod.SessionImage,
) ?usize {
    var img_count: usize = 0;
    for (images) |im| {
        if (im.start >= token_count) continue;
        if (im.start + im.tokens > token_count) return null;
        out[img_count] = im;
        img_count += 1;
    }
    return img_count;
}

pub fn can_shield_side_request(prompt_len: u32, shield_max_tokens: u32) bool {
    return @as(u64, prompt_len) + side_min_reply_tokens <= shield_max_tokens;
}

pub fn compute_local_state_bytes(self: anytype) usize {
    return compute_local_state_bytes_for(
        &self.schedule,
        self.local_kv_format,
        self.kv_format,
        &self.kv_cap,
        self.ds_f_ring != null,
        &self.ds_kv_cap,
        self.ds_ring_sink,
    );
}

pub fn compute_global_kv_prefix_bytes(self: anytype, token_count: u32) usize {
    return compute_global_kv_prefix_bytes_for(
        &self.schedule,
        self.kv_format,
        token_count,
        self.ds_f_ring != null,
        self.ds_kv_cap[1],
        self.ds_ring_sink,
    );
}

pub fn enable_with_options(
    self: anytype,
    cache_dir: []const u8,
    disable_disk: bool,
    expected_global_kv_bytes_cb: *const fn (*const anyopaque, u32) usize,
) void {
    tiger.assert(self.weights != null);
    if (self.prefix_cache.enabled) return;

    const shield_max: u32 = @min(side_shield_max_tokens, self.context_tokens_max);
    const local_bytes: usize = compute_local_state_bytes(self);
    const shield_bytes: usize = compute_global_kv_prefix_bytes(self, shield_max);
    tiger.assert(local_bytes > 0 and shield_bytes > 0);

    self.prefix_cache.local_state_bytes = local_bytes;
    self.prefix_cache.side_shield_max_tokens = shield_max;
    self.prefix_cache.session_tokens = tiger.alloc_host_zeroed(i32, self.context_tokens_max);
    for (&self.prefix_cache.checkpoints) |*ckpt| {
        ckpt.data = tiger.alloc_host_zeroed(u8, local_bytes);
        ckpt.pos = 0;
        ckpt.valid = false;
    }
    self.prefix_cache.side_shield_buf = tiger.alloc_host_zeroed(u8, shield_bytes);
    self.prefix_cache.session_len = 0;
    self.prefix_cache.gpu_live_at_pos = -1;
    self.prefix_cache.active_store_id = 0;
    self.prefix_cache.last_persisted_len = 0;
    self.prefix_cache.enabled = true;

    const host_mib: f64 = @as(f64, @floatFromInt(local_bytes * checkpoint_count + shield_bytes + self.context_tokens_max * 4)) / (1024.0 * 1024.0);
    tiger.print_stdout(
        "[cache] Prefix KV cache enabled ({d} checkpoints + {d}-tok side-request shield, host RAM={d:.1} MiB, extra VRAM=0.0 MiB)\n",
        .{ checkpoint_count, shield_max, host_mib },
    );

    const fp: u64 = compute_fingerprint(self);
    self.prefix_cache.store.init(
        cache_dir,
        disable_disk,
        fp,
        local_bytes,
        self.context_tokens_max,
        expected_global_kv_bytes_cb,
        @ptrCast(self),
    );
}

pub fn compute_fingerprint(self: anytype) u64 {
    const w = self.weights.?;
    var h: u64 = tiger.hash_update_u64(14695981039346656037, w.fingerprint);
    h = tiger.hash_update_u64(h, @intFromEnum(self.kv_format));
    h = tiger.hash_update_u64(h, @intFromEnum(self.local_kv_format));
    h = tiger.hash_update_u64(h, @intFromBool(self.ds_f_ring != null));
    h = tiger.hash_update_u64(h, self.prefix_cache.local_state_bytes);
    h = tiger.hash_update_u64(h, constants.hidden_dim);
    h = tiger.hash_update_u64(h, constants.layer_count);
    h = tiger.hash_update_u64(h, constants.visit_count);
    h = tiger.hash_update_u64(h, constants.kv_dim);
    h = tiger.hash_update_u64(h, constants.swa_window_tokens);
    h = tiger.hash_update_u64(h, constants.sconv_ring_slots);
    var vi: u32 = 0;
    while (vi < constants.visit_count) : (vi += 1) {
        if (!self.schedule[vi].is_global) {
            h = tiger.hash_update_u64(h, @intCast(self.kv_cap[vi]));
        }
    }
    if (self.ds_f_ring != null) {
        var ml: u32 = 0;
        while (ml < constants.mtp_layer_count) : (ml += 1) {
            h = tiger.hash_update_u64(h, @intCast(self.ds_kv_cap[ml]));
        }
        h = tiger.hash_update_u64(h, @intCast(self.ds_ring_sink));
    }
    h = tiger.hash_update_u64(h, @intFromBool(self.basin_enabled));
    if (self.basin_enabled) h = tiger.hash_update_u64(h, self.basin_cfg.w_blks);
    return h;
}

pub fn deinit(self: anytype) void {
    if (!self.prefix_cache.enabled) return;
    self.prefix_cache.store.deinit();
    if (self.prefix_cache.session_tokens.len > 0) tiger.free_host_slice(i32, self.prefix_cache.session_tokens);
    for (&self.prefix_cache.checkpoints) |*ckpt| {
        if (ckpt.data.len > 0) tiger.free_host_slice(u8, ckpt.data);
    }
    if (self.prefix_cache.side_shield_buf.len > 0) tiger.free_host_slice(u8, self.prefix_cache.side_shield_buf);
    self.prefix_cache = .{};
}

pub fn flush_store(self: anytype) void {
    if (!self.prefix_cache.enabled or !self.prefix_cache.store.enabled) return;
    save_live_session_to_store(self, null);
}

pub fn save_local_state_checkpoint(self: anytype, slot_idx: usize, pos: u32) void {
    tiger.assert(self.prefix_cache.enabled and slot_idx < checkpoint_count);
    const ckpt = &self.prefix_cache.checkpoints[slot_idx];
    const dst = ckpt.data;
    var off: usize = 0;

    var vi: u32 = 0;
    while (vi < constants.visit_count) : (vi += 1) {
        if (!self.schedule[vi].is_global) {
            const sz = global_kv_bytes_for_tokens(self.local_kv_format, @intCast(self.kv_cap[vi]));
            tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(dst[off..].ptr), self.k_cache[vi].?, sz.data, self.stream));
            off += sz.data;
            tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(dst[off..].ptr), self.v_cache[vi].?, sz.data, self.stream));
            off += sz.data;
            if (sz.scale > 0) {
                tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(dst[off..].ptr), self.k_scale[vi].?, sz.scale, self.stream));
                off += sz.scale;
                tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(dst[off..].ptr), self.v_scale[vi].?, sz.scale, self.stream));
                off += sz.scale;
            }
        }
        const kv_ring_bytes: usize = constants.sconv_ring_slots * constants.kv_dim * 4;
        const h_ring_bytes: usize = constants.sconv_ring_slots * constants.hidden_dim * 4;
        tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(dst[off..].ptr), @ptrCast(self.k_ring[vi]), kv_ring_bytes, self.stream));
        off += kv_ring_bytes;
        tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(dst[off..].ptr), @ptrCast(self.v_ring[vi]), kv_ring_bytes, self.stream));
        off += kv_ring_bytes;
        tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(dst[off..].ptr), @ptrCast(self.attn_ring[vi]), h_ring_bytes, self.stream));
        off += h_ring_bytes;
        tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(dst[off..].ptr), @ptrCast(self.mlp_ring[vi]), h_ring_bytes, self.stream));
        off += h_ring_bytes;
    }
    if (self.ds_f_ring) |fr| {
        var ml: u32 = 0;
        while (ml < constants.mtp_layer_count) : (ml += 1) {
            if (constants.is_mtp_local_layer(ml)) {
                const kv_bytes: usize = @as(usize, @intCast(self.ds_kv_cap[ml])) * constants.kv_dim * 2;
                tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(dst[off..].ptr), self.ds_k_cache[ml].?, kv_bytes, self.stream));
                off += kv_bytes;
                tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(dst[off..].ptr), self.ds_v_cache[ml].?, kv_bytes, self.stream));
                off += kv_bytes;
            } else if (self.ds_ring_sink > 0) {
                const dsz = global_kv_bytes_for_tokens(self.kv_format, @intCast(self.ds_kv_cap[ml]));
                tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(dst[off..].ptr), self.ds_k_cache[ml].?, dsz.data, self.stream));
                off += dsz.data;
                tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(dst[off..].ptr), self.ds_v_cache[ml].?, dsz.data, self.stream));
                off += dsz.data;
                if (dsz.scale > 0) {
                    tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(dst[off..].ptr), self.ds_k_scale[ml].?, dsz.scale, self.stream));
                    off += dsz.scale;
                    tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(dst[off..].ptr), self.ds_v_scale[ml].?, dsz.scale, self.stream));
                    off += dsz.scale;
                }
            }
        }
        const fr_bytes: usize = constants.sconv_ring_slots * constants.hidden_dim * 4;
        tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(dst[off..].ptr), @ptrCast(fr), fr_bytes, self.stream));
        off += fr_bytes;
    }
    tiger.assert(off == self.prefix_cache.local_state_bytes);
    if (self.basin_enabled) basin_kv.flush_partial_tail(self, pos);
    tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));
    ckpt.pos = pos;
    ckpt.valid = true;
}

pub fn restore_local_state_checkpoint(self: anytype, slot_idx: usize) void {
    tiger.assert(self.prefix_cache.enabled and slot_idx < checkpoint_count);
    const ckpt = &self.prefix_cache.checkpoints[slot_idx];
    tiger.assert(ckpt.valid);
    restore_local_state_bytes(self, ckpt.data);
}

pub fn restore_local_state_bytes(self: anytype, src: []const u8) void {
    tiger.assert(src.len == self.prefix_cache.local_state_bytes);
    var off: usize = 0;

    var vi: u32 = 0;
    while (vi < constants.visit_count) : (vi += 1) {
        if (!self.schedule[vi].is_global) {
            const sz = global_kv_bytes_for_tokens(self.local_kv_format, @intCast(self.kv_cap[vi]));
            tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(self.k_cache[vi].?, @ptrCast(src[off..].ptr), sz.data, self.stream));
            off += sz.data;
            tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(self.v_cache[vi].?, @ptrCast(src[off..].ptr), sz.data, self.stream));
            off += sz.data;
            if (sz.scale > 0) {
                tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(self.k_scale[vi].?, @ptrCast(src[off..].ptr), sz.scale, self.stream));
                off += sz.scale;
                tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(self.v_scale[vi].?, @ptrCast(src[off..].ptr), sz.scale, self.stream));
                off += sz.scale;
            }
        }
        const kv_ring_bytes: usize = constants.sconv_ring_slots * constants.kv_dim * 4;
        const h_ring_bytes: usize = constants.sconv_ring_slots * constants.hidden_dim * 4;
        tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.k_ring[vi]), @ptrCast(src[off..].ptr), kv_ring_bytes, self.stream));
        off += kv_ring_bytes;
        tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.v_ring[vi]), @ptrCast(src[off..].ptr), kv_ring_bytes, self.stream));
        off += kv_ring_bytes;
        tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.attn_ring[vi]), @ptrCast(src[off..].ptr), h_ring_bytes, self.stream));
        off += h_ring_bytes;
        tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.mlp_ring[vi]), @ptrCast(src[off..].ptr), h_ring_bytes, self.stream));
        off += h_ring_bytes;
    }
    if (self.ds_f_ring) |fr| {
        var ml: u32 = 0;
        while (ml < constants.mtp_layer_count) : (ml += 1) {
            if (constants.is_mtp_local_layer(ml)) {
                const kv_bytes: usize = @as(usize, @intCast(self.ds_kv_cap[ml])) * constants.kv_dim * 2;
                tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(self.ds_k_cache[ml].?, @ptrCast(src[off..].ptr), kv_bytes, self.stream));
                off += kv_bytes;
                tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(self.ds_v_cache[ml].?, @ptrCast(src[off..].ptr), kv_bytes, self.stream));
                off += kv_bytes;
            } else if (self.ds_ring_sink > 0) {
                const dsz = global_kv_bytes_for_tokens(self.kv_format, @intCast(self.ds_kv_cap[ml]));
                tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(self.ds_k_cache[ml].?, @ptrCast(src[off..].ptr), dsz.data, self.stream));
                off += dsz.data;
                tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(self.ds_v_cache[ml].?, @ptrCast(src[off..].ptr), dsz.data, self.stream));
                off += dsz.data;
                if (dsz.scale > 0) {
                    tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(self.ds_k_scale[ml].?, @ptrCast(src[off..].ptr), dsz.scale, self.stream));
                    off += dsz.scale;
                    tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(self.ds_v_scale[ml].?, @ptrCast(src[off..].ptr), dsz.scale, self.stream));
                    off += dsz.scale;
                }
            }
        }
        const fr_bytes: usize = constants.sconv_ring_slots * constants.hidden_dim * 4;
        tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(fr), @ptrCast(src[off..].ptr), fr_bytes, self.stream));
        off += fr_bytes;
    }
    tiger.assert(off == self.prefix_cache.local_state_bytes);
}

pub fn copy_global_kv_shield(self: anytype, token_count: u32, save_d2h: bool) void {
    tiger.assert(self.prefix_cache.enabled and token_count > 0 and token_count <= self.prefix_cache.side_shield_max_tokens);
    copy_global_kv_buffer(self, self.prefix_cache.side_shield_buf, token_count, save_d2h);
}

pub fn copy_global_kv_buffer(self: anytype, buf: []u8, token_count: u32, save_d2h: bool) void {
    tiger.assert(token_count > 0 and token_count <= self.context_tokens_max);
    const sz = global_kv_bytes_for_tokens(self.kv_format, token_count);
    var off: usize = 0;
    if (self.basin_enabled and save_d2h) {
        basin_kv.flush_partial_tail(self, token_count);
        tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));
    }

    var vi: u32 = 0;
    while (vi < constants.visit_count) : (vi += 1) {
        if (!self.schedule[vi].is_global) continue;
        if (self.basin_enabled) {
            const gi: usize = @intCast(self.basin_visit_to_g[vi]);
            if (save_d2h) {
                @memcpy(buf[off .. off + sz.data], self.basin_host_k_h[gi][0..sz.data]);
                off += sz.data;
                @memcpy(buf[off .. off + sz.data], self.basin_host_v_h[gi][0..sz.data]);
                off += sz.data;
                if (sz.scale > 0) {
                    @memcpy(buf[off .. off + sz.scale], self.basin_host_ks_h[gi][0..sz.scale]);
                    off += sz.scale;
                    @memcpy(buf[off .. off + sz.scale], self.basin_host_vs_h[gi][0..sz.scale]);
                    off += sz.scale;
                }
            } else {
                @memcpy(self.basin_host_k_h[gi][0..sz.data], buf[off .. off + sz.data]);
                off += sz.data;
                @memcpy(self.basin_host_v_h[gi][0..sz.data], buf[off .. off + sz.data]);
                off += sz.data;
                if (sz.scale > 0) {
                    @memcpy(self.basin_host_ks_h[gi][0..sz.scale], buf[off .. off + sz.scale]);
                    off += sz.scale;
                    @memcpy(self.basin_host_vs_h[gi][0..sz.scale], buf[off .. off + sz.scale]);
                    off += sz.scale;
                }
            }
            continue;
        }
        if (save_d2h) {
            tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(buf[off..].ptr), self.k_cache[vi].?, sz.data, self.stream));
            off += sz.data;
            tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(buf[off..].ptr), self.v_cache[vi].?, sz.data, self.stream));
            off += sz.data;
            if (sz.scale > 0) {
                tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(buf[off..].ptr), self.k_scale[vi].?, sz.scale, self.stream));
                off += sz.scale;
                tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(buf[off..].ptr), self.v_scale[vi].?, sz.scale, self.stream));
                off += sz.scale;
            }
        } else {
            tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(self.k_cache[vi].?, @ptrCast(buf[off..].ptr), sz.data, self.stream));
            off += sz.data;
            tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(self.v_cache[vi].?, @ptrCast(buf[off..].ptr), sz.data, self.stream));
            off += sz.data;
            if (sz.scale > 0) {
                tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(self.k_scale[vi].?, @ptrCast(buf[off..].ptr), sz.scale, self.stream));
                off += sz.scale;
                tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(self.v_scale[vi].?, @ptrCast(buf[off..].ptr), sz.scale, self.stream));
                off += sz.scale;
            }
        }
    }
    if (self.ds_f_ring != null and self.ds_ring_sink == 0) {
        const ds_tokens: u32 = @min(token_count, @as(u32, @intCast(self.ds_kv_cap[1])));
        const dsz = global_kv_bytes_for_tokens(self.kv_format, ds_tokens);
        if (save_d2h) {
            tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(buf[off..].ptr), self.ds_k_cache[1].?, dsz.data, self.stream));
            off += dsz.data;
            tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(buf[off..].ptr), self.ds_v_cache[1].?, dsz.data, self.stream));
            off += dsz.data;
            if (dsz.scale > 0) {
                tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(buf[off..].ptr), self.ds_k_scale[1].?, dsz.scale, self.stream));
                off += dsz.scale;
                tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(buf[off..].ptr), self.ds_v_scale[1].?, dsz.scale, self.stream));
                off += dsz.scale;
            }
        } else {
            tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(self.ds_k_cache[1].?, @ptrCast(buf[off..].ptr), dsz.data, self.stream));
            off += dsz.data;
            tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(self.ds_v_cache[1].?, @ptrCast(buf[off..].ptr), dsz.data, self.stream));
            off += dsz.data;
            if (dsz.scale > 0) {
                tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(self.ds_k_scale[1].?, @ptrCast(buf[off..].ptr), dsz.scale, self.stream));
                off += dsz.scale;
                tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(self.ds_v_scale[1].?, @ptrCast(buf[off..].ptr), dsz.scale, self.stream));
                off += dsz.scale;
            }
        }
    }
    tiger.assert(off <= buf.len);
    if (self.basin_enabled and !save_d2h) {
        basin_kv.restore_to_pos(self, token_count);
    }
    tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));
}

pub fn save_snapshot_to_store(
    self: anytype,
    tokens: []const i32,
    images: []const vision_mod.SessionImage,
    use_mtp: bool,
    is_system_prefix: bool,
    local_state_src: []const u8,
    supersede_id: u64,
    pinned_idx: ?usize,
) u64 {
    if (!self.prefix_cache.enabled or !self.prefix_cache.store.enabled) return 0;
    if (tokens.len < self.prefix_cache.store.min_tokens or tokens.len > self.context_tokens_max) return 0;

    var img_buf: [vision_mod.images_per_request_max]vision_mod.SessionImage = undefined;
    const img_count = filter_snapshot_images(images, tokens.len, &img_buf) orelse return 0;
    const snap_imgs = img_buf[0..img_count];

    const token_count: u32 = @intCast(tokens.len);
    const g_bytes: usize = compute_global_kv_prefix_bytes(self, token_count);
    const t0: u64 = tiger.clock_monotonic_ns();
    const res = self.prefix_cache.store.begin_save(
        tokens,
        snap_imgs,
        use_mtp,
        is_system_prefix,
        supersede_id,
        pinned_idx,
        g_bytes,
    ) orelse return 0;

    const local_bytes: usize = self.prefix_cache.local_state_bytes;
    tiger.assert(local_state_src.len == local_bytes);
    @memcpy(res.buf[0..local_bytes], local_state_src);
    copy_global_kv_buffer(self, res.buf[local_bytes..], token_count, true);

    const sid: u64 = self.prefix_cache.store.commit_save(
        res,
        tokens,
        snap_imgs,
        use_mtp,
        is_system_prefix,
        g_bytes,
        pinned_idx,
    );
    if (sid != 0) {
        const ms: f64 = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - t0)) / 1_000_000.0;
        const mib: f64 = @as(f64, @floatFromInt(local_bytes + g_bytes)) / (1024.0 * 1024.0);
        const tag: []const u8 = if (is_system_prefix) "sys" else "session";
        tiger.print_stdout(
            "[cache] PrefixStore save ({s}, slot={d}, {d} tok, {d:.1} MiB, {d:.1} ms, RAM={d:.0}/{d:.0} MiB)\n",
            .{
                tag,
                res.slot_idx,
                token_count,
                mib,
                ms,
                @as(f64, @floatFromInt(self.prefix_cache.store.ram_used_bytes)) / (1024.0 * 1024.0),
                @as(f64, @floatFromInt(self.prefix_cache.store.ram_budget_bytes)) / (1024.0 * 1024.0),
            },
        );
    }
    return sid;
}

pub fn save_live_session_to_store(self: anytype, pinned_idx: ?usize) void {
    if (!self.prefix_cache.enabled or !self.prefix_cache.store.enabled) return;
    const sess_len: u32 = self.prefix_cache.session_len;
    if (sess_len < self.prefix_cache.store.min_tokens) return;

    const choice = select_persist_checkpoint(&self.prefix_cache.checkpoints, sess_len, self.prefix_cache.store.min_tokens) orelse return;
    const sid = save_snapshot_to_store(
        self,
        self.prefix_cache.session_tokens[0..choice.pos],
        self.session_images[0..self.session_image_count],
        self.prefix_cache.session_use_mtp,
        false,
        self.prefix_cache.checkpoints[choice.slot_idx].data,
        self.prefix_cache.active_store_id,
        pinned_idx,
    );
    if (sid != 0) {
        self.prefix_cache.active_store_id = sid;
        self.prefix_cache.last_persisted_len = choice.pos;
    }
}
