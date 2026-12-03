//! VRAM expert decode cache (Banks A/B, VRAM-bank demotion holes, KV-tail slots),
//! prefill-stage tail lending, lazy background refill, and adaptive routing swaps.
//!
//! Cross-feature invariants enforced here:
//! 1. **Slot address encoding:** Slots `[0, na)` are Bank A (prefill buffer region),
//!    `[na, nab)` are persistent Bank B (`moe_bank2_tag | (c - na)`), `[nab, tb)` are
//!    VRAM-bank demotion holes, and `[tb, n)` are KV-tail slots (`moe_tail_tag | (c - nab)`).
//!    Resident experts of demoted layers use `moe_host_tag | e` in `cmap`.
//! 2. **Lazy copy stream isolation (R11):** Background H2D uploads run on dedicated
//!    `dcache_copy_stream` (never `aux_stream`, which is owned by `dspark_commit`).
//!    Any operation writing cache slots on `stream` (tail guard, hole restore, prefill
//!    tail lending) calls `fill_join()` first.
//! 3. **KV-tail safety margin:** Tail slot `t` covers global KV positions `>= tail_pos[t]`.
//!    `tail_guard(hi)` switches off and zeros every tail slot with `tail_pos[t] < hi + margin`
//!    before KV writes or reads can reach it.
//! 4. **Prefill-stage lending:** `stage_lend` merges usable tail slots into contiguous regions
//!    and hands them to the CUDA prefill expert stage; `stage_lend_end` MUST reclaim them
//!    before decode or tail guards touch those slots.

const std = @import("std");
const constants = @import("constants.zig");
const cuda = @import("cuda.zig");
const tiger = @import("tiger.zig");
const weights_mod = @import("weights.zig");

pub const lazy_ring: usize = 8;
pub const lazy_chunk: usize = 32; // experts per chunk (4 copies each)
pub const lazy_inflight: usize = 128; // experts queued ahead of the landed ones (~520 pending operations)
pub const tail_margin_tokens: u32 = 64;

pub const moe_host_tag: i32 = 1 << 16;
pub const moe_bank2_tag: i32 = 1 << 17;
pub const moe_tail_tag: i32 = 1 << 18;

/// Encode cache slot `c` into a `cmap` / `glist` code matching `kernels_gemv.cu`.
pub fn encode_slot(c: usize, na: u32, nab: u32) i32 {
    if (c >= nab) return @intCast((@as(usize, @intCast(moe_tail_tag))) | (c - nab));
    return if (c < na) @intCast(c) else @intCast((@as(usize, @intCast(moe_bank2_tag))) | (c - na));
}

/// Decode a `cmap` / `glist` cache-slot code back into a linear slot index `c`.
pub fn decode_slot(v: i32, na: u32, nab: u32) usize {
    const u: usize = @intCast(v);
    if (u & @as(usize, @intCast(moe_tail_tag)) != 0) return nab + (u & 0xffff);
    return if (u & @as(usize, @intCast(moe_bank2_tag)) != 0) na + (u & 0xffff) else u;
}

/// Count usable KV-tail slots (ordered by non-increasing `tail_pos`) when KV positions
/// `[0, hi)` may be live or written.
pub fn tail_usable_count(tail_pos: []const u32, margin: u32, hi: u32) u32 {
    const lim: u64 = @as(u64, hi) + margin;
    var t: u32 = 0;
    while (t < tail_pos.len and tail_pos[t] >= lim) : (t += 1) {}
    return t;
}

/// Sort `ptrs_in` ascending and coalesce adjacent `slot_bytes` chunks into contiguous regions
/// for `squid_prefill_stage_borrow`. Returns the number of merged regions written.
pub fn merge_contiguous_regions(
    ptrs_in: []const u64,
    slot_bytes: u64,
    out_ptrs: []u64,
    out_sizes: []u64,
) usize {
    if (ptrs_in.len == 0) return 0;
    var sorted: [256]u64 = undefined;
    const n: usize = @min(ptrs_in.len, sorted.len);
    @memcpy(sorted[0..n], ptrs_in[0..n]);
    std.sort.pdq(u64, sorted[0..n], {}, std.sort.asc(u64));
    var m: usize = 0;
    for (sorted[0..n]) |addr| {
        if (m > 0 and out_ptrs[m - 1] + out_sizes[m - 1] == addr) {
            out_sizes[m - 1] += slot_bytes;
        } else {
            out_ptrs[m] = addr;
            out_sizes[m] = slot_bytes;
            m += 1;
        }
    }
    return m;
}

/// Hysteresis rule for adaptive cache swaps: admit only if `admit_score > evict_score * 1.25 + 0.5`.
pub fn should_admit_swap(admit_score: f32, evict_score: f32) bool {
    return admit_score > evict_score * 1.25 + 0.5;
}

pub fn init_decode_bank(self: anytype) void {
    const env = std.mem.span(tiger.getenv("SQUID_DECODE_BANK") orelse return);
    if (env.len == 0 or env[0] == '0') return;
    const w = self.weights.?;
    if (w.host_expert_banks == 0) return;
    const on_host = struct {
        fn f(wm: anytype, l: u32) bool {
            return weights_mod.bank_on_host(wm.host_expert_banks, l, 0) and weights_mod.bank_on_host(wm.host_expert_banks, l, 1);
        }
    }.f;
    // "1" = pick automatically; any other number = that physical layer.
    var layer: i32 = -1;
    if (std.fmt.parseInt(u32, env, 10)) |v| {
        if (v != 1) layer = @intCast(@min(v, 1000));
    } else |_| {}
    if (layer < 0) {
        // Prefer a loop layer (visited 3 x per token), then any host-resident layer.
        var l: u32 = constants.loop_start_layer;
        while (l < constants.loop_end_layer) : (l += 1) {
            if (on_host(w, l)) {
                layer = @intCast(l);
                break;
            }
        }
        if (layer < 0) {
            l = 0;
            while (l < constants.layer_count) : (l += 1) {
                if (on_host(w, l)) {
                    layer = @intCast(l);
                    break;
                }
            }
        }
    }
    if (layer < 0 or layer >= constants.layer_count or !on_host(w, @intCast(layer))) {
        tiger.print_stdout("[dbank] no host-resident expert layer to copy; off\n", .{});
        return;
    }
    const lw = &w.layers[@intCast(layer)];
    if (lw.w13.is_nvfp4 == 0 or lw.w2.is_nvfp4 == 0) {
        tiger.print_stdout("[dbank] layer {d} is not NVFP4; off\n", .{layer});
        return;
    }
    const a = constants.vram_alignment_bytes;
    const banks = [_]*const cuda.CExpertBank{ &lw.w13, &lw.w2 };
    var need: u64 = 0;
    for (banks, 0..) |eb, k| {
        const n: u64 = @as(u64, @intCast(eb.n_experts)) * @as(u64, @intCast(eb.rows)) * @as(u64, @intCast(eb.cols));
        self.dbank_bytes[2 * k] = n / 2;
        self.dbank_bytes[2 * k + 1] = n / 16;
        self.dbank_src[2 * k] = @ptrCast(eb.data.?);
        self.dbank_src[2 * k + 1] = @ptrCast(eb.scales.?);
        need += tiger.align_up_u64(n / 2, a) + tiger.align_up_u64(n / 16, a);
    }
    const region: [*]u8 = @ptrCast(self.p_tokens);
    const region_end: usize = @intFromPtr(self.arena.base_ptr.?) + @as(usize, @intCast(self.arena.capacity_bytes));
    const have: u64 = region_end - @intFromPtr(region);
    if (need > have) {
        tiger.print_stdout("[dbank] layer {d} needs {d:.0} MiB, prefill buffers hold {d:.0} MiB; off\n", .{ layer, @as(f64, @floatFromInt(need)) / 1048576.0, @as(f64, @floatFromInt(have)) / 1048576.0 });
        return;
    }
    var off: u64 = 0;
    for (0..4) |k| {
        self.dbank_dst[k] = @ptrCast(region + @as(usize, @intCast(off)));
        off += tiger.align_up_u64(self.dbank_bytes[k], a);
    }
    self.dbank_w13 = lw.w13;
    self.dbank_w13.data = @ptrCast(self.dbank_dst[0].?);
    self.dbank_w13.scales = @ptrCast(self.dbank_dst[1].?);
    self.dbank_w2 = lw.w2;
    self.dbank_w2.data = @ptrCast(self.dbank_dst[2].?);
    self.dbank_w2.scales = @ptrCast(self.dbank_dst[3].?);
    self.dbank_layer = layer;
    self.dbank_valid = false;
    tiger.print_stdout("[dbank] B = 1 decode reads layer {d}'s experts ({d:.0} MiB) from a VRAM copy in the prefill buffers ({d:.0} MiB)\n", .{ layer, @as(f64, @floatFromInt(need)) / 1048576.0, @as(f64, @floatFromInt(have)) / 1048576.0 });
}

pub fn init_decode_cache(self: anytype) void {
    const prior_path = tiger.getenv("SQUID_DECODE_CACHE") orelse return;
    if (std.mem.span(prior_path).len == 0 or prior_path[0] == '0') return;
    const w = self.weights.?;
    if (self.cpu_moe_layers == 0) {
        tiger.print_stdout("[dcache] needs the CPU expert path (SQUID_CPU_MOE=1); off\n", .{});
        return;
    }
    if (self.dbank_layer >= 0) {
        tiger.print_stdout("[dcache] replaces the decode bank (SQUID_DECODE_BANK)\n", .{});
        self.dbank_layer = -1;
    }
    // Candidate layers.
    var layers: u32 = 0;
    const lenv: []const u8 = if (tiger.getenv("SQUID_DECODE_CACHE_LAYERS")) |v| std.mem.span(v) else "loop";
    if (std.mem.eql(u8, lenv, "host")) {
        layers = self.cpu_moe_layers;
    } else if (std.mem.eql(u8, lenv, "loop")) {
        var l: u32 = constants.loop_start_layer;
        while (l < constants.loop_end_layer) : (l += 1) layers |= @as(u32, 1) << @intCast(l);
        layers &= self.cpu_moe_layers;
    } else {
        const t = if (lenv.len > 2 and lenv[0] == '0' and (lenv[1] == 'x' or lenv[1] == 'X')) lenv[2..] else lenv;
        layers = (std.fmt.parseInt(u32, t, 16) catch 0) & self.cpu_moe_layers;
    }
    if (layers == 0) {
        tiger.print_stdout("[dcache] no CPU-served layer selected ({s}); off\n", .{lenv});
        return;
    }
    // Prior: [24][128] u32 counts.
    const ne = constants.expert_count;
    var prior: [constants.layer_count * constants.expert_count]u32 = undefined;
    {
        const fd = tiger.open(prior_path, tiger.O_RDONLY);
        if (fd < 0) {
            tiger.print_stdout("[dcache] cannot open prior {s}; off\n", .{prior_path});
            return;
        }
        defer _ = tiger.close(fd);
        const buf: [*]u8 = @ptrCast(&prior);
        var total: usize = 0;
        while (total < @sizeOf(@TypeOf(prior))) {
            const n = tiger.read(fd, buf + total, @sizeOf(@TypeOf(prior)) - total);
            if (n <= 0) break;
            total += @intCast(n);
        }
        if (total != @sizeOf(@TypeOf(prior))) {
            tiger.print_stdout("[dcache] prior {s}: {d} bytes, expected {d}; off\n", .{ prior_path, total, @sizeOf(@TypeOf(prior)) });
            return;
        }
    }
    // Capacity of the prefill buffers, per expert: w13 (rows x cols NVFP4 + scales) + w2.
    const l0: u32 = @ctz(layers);
    const lw0 = &w.layers[l0];
    const n13: u64 = @as(u64, @intCast(lw0.w13.rows)) * @as(u64, @intCast(lw0.w13.cols));
    const n2: u64 = @as(u64, @intCast(lw0.w2.rows)) * @as(u64, @intCast(lw0.w2.cols));
    self.dcache_esz = .{ n13 / 2, n13 / 16, n2 / 2, n2 / 16 };
    const a = constants.vram_alignment_bytes;
    for (self.dcache_esz) |b| tiger.assert(b % a == 0);
    const per_expert: u64 = self.dcache_esz[0] + self.dcache_esz[1] + self.dcache_esz[2] + self.dcache_esz[3];
    const region: [*]u8 = @ptrCast(self.p_tokens);
    const region_end: usize = @intFromPtr(self.arena.base_ptr.?) + @as(usize, @intCast(self.arena.capacity_bytes));
    const have: u64 = region_end - @intFromPtr(region);
    var cap: u64 = have / per_expert;
    if (tiger.getenv("SQUID_DECODE_CACHE_N")) |v| cap = @min(cap, std.fmt.parseInt(u64, std.mem.span(v), 10) catch cap);
    const cap_a: u64 = cap;
    if (tiger.getenv("SQUID_DECODE_CACHE_N2")) |v| cap += std.fmt.parseInt(u64, std.mem.span(v), 10) catch 0;
    // Rank (layer, expert) by prior count; ties: lower layer, lower expert.
    var cand: [constants.layer_count * constants.expert_count]u32 = undefined;
    var nc: usize = 0;
    var l: u32 = 0;
    while (l < constants.layer_count) : (l += 1) {
        if ((layers >> @intCast(l)) & 1 == 0) continue;
        const lw = &w.layers[l];
        tiger.assert(lw.w13.is_nvfp4 != 0 and lw.w2.is_nvfp4 != 0 and lw.w13.rows == lw0.w13.rows and lw.w13.cols == lw0.w13.cols and lw.w2.rows == lw0.w2.rows and lw.w2.cols == lw0.w2.cols);
        for (0..ne) |e| {
            cand[nc] = l * ne + @as(u32, @intCast(e));
            nc += 1;
        }
    }
    const Ctx = struct {
        p: *const [constants.layer_count * constants.expert_count]u32,
        fn lt(ctx: @This(), x: u32, y: u32) bool {
            if (ctx.p[x] != ctx.p[y]) return ctx.p[x] > ctx.p[y];
            return x < y;
        }
    };
    std.sort.pdq(u32, cand[0..nc], Ctx{ .p = &prior }, Ctx.lt);
    var n: usize = @intCast(@min(cap, nc));
    const na: usize = @intCast(@min(cap_a, n));
    if (n > na) {
        var p_b: ?*anyopaque = null;
        if (cuda.squid_cuda_malloc(&p_b, @intCast(per_expert * (n - na))) != 0 or p_b == null) {
            tiger.print_stdout("[dcache] bank B: cannot allocate {d} slots; off\n", .{n - na});
            n = na;
        } else {
            self.dcache_regb = p_b;
            var offb: u64 = 0;
            for (0..4) |k| {
                self.dcache_dstb[k] = @as([*]u8, @ptrCast(p_b.?)) + @as(usize, @intCast(offb));
                offb += self.dcache_esz[k] * (n - na);
            }
        }
    }
    self.dcache_na = @intCast(na);
    // Tail slots: the next-ranked experts, in rank order (the slots switched off first as the context grows hold
    // the least-used of them).
    const nab: usize = n;
    self.dcache_nab = @intCast(nab);
    if (tiger.getenv("SQUID_DECODE_CACHE_DEMOTE")) |v| {
        const want = std.fmt.parseInt(usize, std.mem.span(v), 10) catch 0;
        if (want > 0) {
            n += demote_setup(self, &prior, @min(want, nc - nab), per_expert);
        }
        if (tiger.getenv("SQUID_DECODE_CACHE_HOLE_CHECK")) |cv| self.dcache_hole_check = cv[0] == '1';
    }
    self.dcache_tb = @intCast(n);
    if (tiger.getenv("SQUID_DECODE_CACHE_TAIL")) |v| {
        const want = std.fmt.parseInt(usize, std.mem.span(v), 10) catch 0;
        if (want > 0) {
            n += tail_layout(self, per_expert, @min(want, nc - n));
        }
        if (tiger.getenv("SQUID_DECODE_CACHE_TAIL_CHECK")) |cv| self.dcache_tail_check = cv[0] == '1';
    }
    set_slot_table(self);
    if (n == 0) {
        tiger.print_stdout("[dcache] no room ({d:.0} MiB); off\n", .{@as(f64, @floatFromInt(have)) / 1048576.0});
        return;
    }
    // Cache slot order (banks A, B): by (layer, expert), so the uploads read host RAM in order.
    std.sort.pdq(u32, cand[0..nab], {}, std.sort.asc(u32));
    self.dcache_sel = std.heap.page_allocator.alloc(u16, n) catch unreachable;
    var cmap: [constants.layer_count * constants.expert_count]i32 = @splat(-1);
    var es_h = std.heap.page_allocator.alloc(f32, 2 * n) catch unreachable;
    defer std.heap.page_allocator.free(es_h);
    var es13: [constants.expert_count]f32 = undefined;
    var es2: [constants.expert_count]f32 = undefined;
    var cur_l: u32 = 0xffff;
    var covered: u64 = 0;
    var total_cnt: u64 = 0;
    l = 0;
    while (l < constants.layer_count) : (l += 1) {
        if ((layers >> @intCast(l)) & 1 == 0) continue;
        for (0..ne) |e| total_cnt += prior[l * ne + e];
    }
    for (cand[0..n], 0..) |id, c| {
        const cl: u32 = id / ne;
        const ce: u32 = id % ne;
        if (cl != cur_l) {
            const lw = &w.layers[cl];
            tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h(@ptrCast(&es13), @ptrCast(lw.w13.expert_scale.?), @sizeOf(@TypeOf(es13))));
            tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h(@ptrCast(&es2), @ptrCast(lw.w2.expert_scale.?), @sizeOf(@TypeOf(es2))));
            cur_l = cl;
        }
        self.dcache_sel[c] = @intCast((cl << 8) | ce);
        cmap[id] = enc(self, c);
        es_h[c] = es13[ce];
        es_h[n + c] = es2[ce];
        covered += prior[id];
    }
    // Host state for adaptation (cheap; kept even when adaptation is off).
    const nn = constants.layer_count * ne;
    const pa = std.heap.page_allocator;
    self.dcache_cmap_h = pa.alloc(i32, nn) catch unreachable;
    @memcpy(self.dcache_cmap_h, &cmap);
    self.dcache_es_h = pa.alloc(f32, 2 * n) catch unreachable;
    @memcpy(self.dcache_es_h, es_h);
    if (tiger.getenv("SQUID_DECODE_CACHE_LAZY")) |lv| self.dcache_lazy = lv[0] == '1';
    if (self.dcache_lazy) {
        tiger.assert(n < 4096);
        self.dcache_pend = pa.alloc(u32, n) catch unreachable;
        tiger.assert_cuda(cuda.squid_cuda_stream_create(&self.dcache_copy_stream));
        tiger.assert_cuda(cuda.squid_cuda_event_create(&self.dcache_fill_fork, 0));
        tiger.assert_cuda(cuda.squid_cuda_event_create(&self.dcache_fill_last, 0));
        for (&self.dcache_fill_evs) |*e| tiger.assert_cuda(cuda.squid_cuda_event_create(e, 0));
        tiger.print_stdout("[dcache] lazy upload: the per-request slot uploads run on dcache_copy_stream in chunks of {d} while decoding starts\n", .{lazy_chunk});
    }
    self.dcache_sel0 = pa.alloc(u16, n) catch unreachable;
    @memcpy(self.dcache_sel0, self.dcache_sel);
    self.dcache_tail_on = tail_count(self, 0);
    for (self.dcache_tb + self.dcache_tail_on..n) |c| {
        const id = self.dcache_sel[c];
        const k: usize = @as(usize, id >> 8) * ne + (id & 0xff);
        cmap[k] = -1;
        self.dcache_cmap_h[k] = -1;
        self.dcache_sel[c] = 0xffff;
    }
    apply_static(self, &cmap);
    apply_static(self, self.dcache_cmap_h);
    self.dcache_prior = pa.alloc(f32, nn) catch unreachable;
    self.dcache_sess = pa.alloc(f32, nn) catch unreachable;
    self.dcache_hist_last = pa.alloc(u32, nn) catch unreachable;
    self.dcache_les = pa.alloc(f32, 2 * nn) catch unreachable;
    @memset(self.dcache_sess, 0);
    @memset(self.dcache_hist_last, 0);
    @memset(self.dcache_les, 0);
    {
        // prior uses per token over the candidate layers: (count share) x (8 slots x visits/token of those layers)
        var uses_per_tok: f64 = 0;
        for (self.schedule) |v| {
            if ((layers >> @intCast(v.physical_layer)) & 1 == 1) uses_per_tok += @floatFromInt(constants.top_k_experts);
        }
        for (self.dcache_prior, 0..) |*x, k| {
            const in_layers = (layers >> @intCast(k / ne)) & 1 == 1;
            x.* = if (in_layers and total_cnt > 0) @floatCast(@as(f64, @floatFromInt(prior[k])) / @as(f64, @floatFromInt(total_cnt)) * uses_per_tok) else 0;
        }
        var ll: u32 = 0;
        while (ll < constants.layer_count) : (ll += 1) {
            if ((layers >> @intCast(ll)) & 1 == 0) continue;
            const lw = &w.layers[ll];
            tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h(@ptrCast(self.dcache_les.ptr + ll * ne), @ptrCast(lw.w13.expert_scale.?), ne * @sizeOf(f32)));
            tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h(@ptrCast(self.dcache_les.ptr + nn + ll * ne), @ptrCast(lw.w2.expert_scale.?), ne * @sizeOf(f32)));
        }
    }
    if (tiger.getenv("SQUID_DECODE_CACHE_PCIE")) |v| {
        self.dcache_pcie_h = std.fmt.parseInt(i32, std.mem.span(v), 10) catch -1;
        tiger.print_stdout("[dcache] PCIe slot when at most {d} of 8 are cached\n", .{self.dcache_pcie_h});
    }
    if (tiger.getenv("SQUID_DECODE_CACHE_ADAPT")) |v| {
        var it = std.mem.splitScalar(u8, std.mem.span(v), ',');
        const a_n = std.fmt.parseInt(u32, it.next() orelse "0", 10) catch 0;
        const a_m = std.fmt.parseInt(u32, it.next() orelse "8", 10) catch 8;
        if (it.next()) |x| self.dcache_adapt_decay = std.fmt.parseFloat(f32, x) catch 0.9;
        if (it.next()) |x| self.dcache_adapt_w = std.fmt.parseFloat(f32, x) catch 4.0;
        if (it.next()) |x| self.dcache_adapt_reset = std.mem.eql(u8, x, "reset");
        if (a_n > 0 and a_m > 0) {
            var p_h: ?*anyopaque = null;
            tiger.assert_cuda(cuda.squid_cuda_malloc(&p_h, nn * @sizeOf(u32)));
            tiger.assert_cuda(cuda.squid_cuda_memset_async(p_h.?, 0, nn * @sizeOf(u32), self.stream));
            self.dcache_hist = @ptrCast(@alignCast(p_h.?));
            self.dcache_adapt_n = a_n;
            self.dcache_adapt_m = @min(a_m, 64);
            tiger.print_stdout("[dcache] adaptive: every {d} tokens up to {d} swaps (decay {d:.2}, prior weight {d:.1}{s})\n", .{ a_n, self.dcache_adapt_m, self.dcache_adapt_decay, self.dcache_adapt_w, if (self.dcache_adapt_reset) ", reset per request" else "" });
        }
    }
    var p_cmap: ?*anyopaque = null;
    var p_es: ?*anyopaque = null;
    var p_gl: ?*anyopaque = null;
    tiger.assert_cuda(cuda.squid_cuda_malloc(&p_cmap, @sizeOf(@TypeOf(cmap))));
    tiger.assert_cuda(cuda.squid_cuda_malloc(&p_es, 2 * n * @sizeOf(f32)));
    // [0, 18): the B = 1 visit's GPU slot list; spec verify (B = n): token t's at 32 t, posted flag at 256,
    // per-slot GPU codes at [320, 384).
    tiger.assert_cuda(cuda.squid_cuda_malloc(&p_gl, 384 * @sizeOf(i32)));
    tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d(p_cmap.?, @ptrCast(&cmap), @sizeOf(@TypeOf(cmap))));
    tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d(p_es.?, @ptrCast(es_h.ptr), 2 * n * @sizeOf(f32)));
    tiger.assert_cuda(cuda.squid_cuda_memset_async(p_gl.?, 0, 384 * @sizeOf(i32), self.stream));
    tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));
    self.dcache_cmap = @ptrCast(@alignCast(p_cmap.?));
    self.dcache_es = @ptrCast(@alignCast(p_es.?));
    self.dcache_glist = @ptrCast(@alignCast(p_gl.?));
    var off: u64 = 0;
    for (0..4) |k| {
        self.dcache_dst[k] = region + @as(usize, @intCast(off));
        off += self.dcache_esz[k] * na;
    }
    tiger.assert(off <= have);
    self.dcache_w13 = lw0.w13;
    self.dcache_w13.n_experts = @intCast(n);
    self.dcache_w13.data = self.dcache_dst[0];
    self.dcache_w13.scales = self.dcache_dst[1];
    self.dcache_w13.expert_scale = self.dcache_es.?;
    self.dcache_w2 = lw0.w2;
    self.dcache_w2.n_experts = @intCast(n);
    self.dcache_w2.data = self.dcache_dst[2];
    self.dcache_w2.scales = self.dcache_dst[3];
    self.dcache_w2.expert_scale = self.dcache_es.? + n;
    self.dcache_w13.n_experts = @intCast(na);
    self.dcache_w2.n_experts = @intCast(na);
    self.dcache_w13b = self.dcache_w13;
    self.dcache_w2b = self.dcache_w2;
    if (nab > na) {
        self.dcache_w13b.n_experts = @intCast(nab - na);
        self.dcache_w13b.data = self.dcache_dstb[0];
        self.dcache_w13b.scales = self.dcache_dstb[1];
        self.dcache_w13b.expert_scale = self.dcache_es.? + na;
        self.dcache_w2b.n_experts = @intCast(nab - na);
        self.dcache_w2b.data = self.dcache_dstb[2];
        self.dcache_w2b.scales = self.dcache_dstb[3];
        self.dcache_w2b.expert_scale = self.dcache_es.? + n + na;
    }
    self.dcache_loaded = std.heap.page_allocator.alloc(u16, n - na) catch unreachable;
    @memset(self.dcache_loaded, 0xffff);
    self.dcache_layers = layers;
    self.dcache_n = @intCast(n);
    self.dcache_valid = false;
    tiger.print_stdout("[dcache] B = 1 decode: {d} experts of layers mask 0x{x:0>6} cached, {d} in the prefill buffers ({d:.0} of {d:.0} MiB) + {d} in bank B ({d:.0} MiB); + {d} in VRAM-bank holes; + {d} in KV tails ({d} usable at once, margin {d} positions); prior covers {d:.1}% of their routing\n", .{ n, layers, na, @as(f64, @floatFromInt(off)) / 1048576.0, @as(f64, @floatFromInt(have)) / 1048576.0, nab - na, @as(f64, @floatFromInt(per_expert * (nab - na))) / 1048576.0, self.dcache_nh, n - self.dcache_tb, self.dcache_tail_on, self.dcache_tail_margin, if (total_cnt > 0) 100.0 * @as(f64, @floatFromInt(covered)) / @as(f64, @floatFromInt(total_cnt)) else 0.0 });
}

pub fn deinit(self: anytype) void {
    if (self.dbank_uploads > 0) {
        tiger.print_stdout("[dbank] {d} uploads of layer {d}'s experts, avg {d:.1} ms\n", .{ self.dbank_uploads, self.dbank_layer, @as(f64, @floatFromInt(self.dbank_upload_ns)) / @as(f64, @floatFromInt(self.dbank_uploads)) / 1e6 });
    }
    if (self.dcache_n > 0) {
        if (self.dcache_uploads > 0) tiger.print_stdout("[dcache] {d} uploads of {d} experts, avg {d:.1} ms\n", .{ self.dcache_uploads, self.dcache_n, @as(f64, @floatFromInt(self.dcache_upload_ns)) / @as(f64, @floatFromInt(self.dcache_uploads)) / 1e6 });
        if (self.dcache_adapt_steps > 0) tiger.print_stdout("[dcache] adaptive: {d} steps, {d} swaps ({d:.2} per step)\n", .{ self.dcache_adapt_steps, self.dcache_swaps, @as(f64, @floatFromInt(self.dcache_swaps)) / @as(f64, @floatFromInt(self.dcache_adapt_steps)) });
        if (self.dcache_tail_pos.len > 0) tiger.print_stdout("[dcache] tail slots: {d}, {d} usable at exit, switched off {d} times\n", .{ self.dcache_tail_pos.len, self.dcache_tail_on, self.dcache_tail_evicts });
        if (self.dcache_nh > 0) tiger.print_stdout("[dcache] hole slots: {d}, restored {d} times\n", .{ self.dcache_nh, self.dcache_hole_restores });
        if (self.dcache_lazy) {
            tiger.print_stdout("[dcache] lazy uploads: {d}, avg copy {d:.1} ms ({d} timed); {d} token boundaries with a fill in flight; {d} joined before landing\n", .{ self.dcache_lazy_fills, if (self.dcache_lazy_timed > 0) self.dcache_lazy_fill_ms / @as(f64, @floatFromInt(self.dcache_lazy_timed)) else 0.0, self.dcache_lazy_timed, self.dcache_lazy_tokens, self.dcache_lazy_late });
            if (self.dcache_fill_fork) |e| tiger.assert_cuda(cuda.squid_cuda_event_destroy(e));
            if (self.dcache_fill_last) |e| tiger.assert_cuda(cuda.squid_cuda_event_destroy(e));
            for (self.dcache_fill_evs) |ev| if (ev) |e| tiger.assert_cuda(cuda.squid_cuda_event_destroy(e));
            if (self.dcache_copy_stream) |s| tiger.assert_cuda(cuda.squid_cuda_stream_destroy(s));
            std.heap.page_allocator.free(self.dcache_pend);
        }
        if (self.dcache_hist) |p| tiger.assert_cuda(cuda.squid_cuda_free(@ptrCast(p)));
        const pa = std.heap.page_allocator;
        pa.free(self.dcache_hist_last);
        pa.free(self.dcache_prior);
        pa.free(self.dcache_sess);
        pa.free(self.dcache_cmap_h);
        pa.free(self.dcache_es_h);
        pa.free(self.dcache_les);
        pa.free(self.dcache_sel0);
        if (self.dcache_cmap) |p| tiger.assert_cuda(cuda.squid_cuda_free(@ptrCast(p)));
        if (self.dcache_es) |p| tiger.assert_cuda(cuda.squid_cuda_free(@ptrCast(p)));
        if (self.dcache_glist) |p| tiger.assert_cuda(cuda.squid_cuda_free(@ptrCast(p)));
        std.heap.page_allocator.free(self.dcache_sel);
        std.heap.page_allocator.free(self.dcache_loaded);
        if (self.dcache_tail_pos.len > 0) {
            pa.free(self.dcache_tail_pos);
            pa.free(self.dcache_tail_ptr);
        }
        if (self.dcache_regb) |p| tiger.assert_cuda(cuda.squid_cuda_free(p));
        if (self.dcache_nh > 0) {
            pa.free(self.dcache_hole_ptr);
            if (self.dcache_demote_host) |p| tiger.assert_cuda(cuda.squid_cuda_free_host(p));
            self.dcache_nh = 0;
        }
        self.dcache_n = 0;
    }
}

/// Device address of array k (w13 data, w13 scales, w2 data, w2 scales) of cache slot c.
pub fn slot_ptr(self: anytype, k: usize, c: usize) [*]u8 {
    const sz: usize = @intCast(self.dcache_esz[k]);
    if (c >= self.dcache_nab) {
        const t: usize = c - self.dcache_nab;
        if (t < self.dcache_nh) return @ptrFromInt(self.dcache_hole_ptr[t][k]);
        var off: usize = 0;
        for (0..k) |i| off += @intCast(self.dcache_esz[i]);
        return @ptrFromInt(self.dcache_tail_ptr[t - self.dcache_nh] + off);
    }
    return if (c < self.dcache_na) self.dcache_dst[k].? + c * sz else self.dcache_dstb[k].? + (c - self.dcache_na) * sz;
}

pub fn enc(self: anytype, c: usize) i32 {
    return encode_slot(c, self.dcache_na, self.dcache_nab);
}

pub fn dec(self: anytype, v: i32) usize {
    return decode_slot(v, self.dcache_na, self.dcache_nab);
}

pub fn ensure_decode_cache(self: anytype) void {
    stage_lend_end(self);
    if (self.dcache_n == 0 or self.dcache_valid) return;
    fill_join(self); // (none in flight in practice: restores and prefills follow a join)
    const w = self.weights.?;
    const t0: u64 = tiger.clock_monotonic_ns();
    const lazy: bool = self.dcache_lazy and self.dcache_lazy_armed;
    const ne = constants.expert_count;
    var np: usize = 0;
    for (self.dcache_sel, 0..) |id, c| {
        if (id == 0xffff) continue; // tail slot switched off
        if (c >= self.dcache_na) {
            if (self.dcache_loaded[c - self.dcache_na] == id) continue;
            self.dcache_loaded[c - self.dcache_na] = id;
        }
        if (lazy) {
            const kk: usize = @as(usize, id >> 8) * ne + (id & 0xff);
            self.dcache_pend[np] = @intCast(kk * 4096 + c);
            np += 1;
            self.dcache_cmap_h[kk] = -1; // the CPU computes it until its chunk has landed
            continue;
        }
        const lw = &w.layers[id >> 8];
        const e: u64 = id & 0xff;
        const srcs = [4]*const anyopaque{ @ptrCast(lw.w13.data.?), @ptrCast(lw.w13.scales.?), @ptrCast(lw.w2.data.?), @ptrCast(lw.w2.scales.?) };
        for (0..4) |k| {
            const sz = self.dcache_esz[k];
            const src: [*]const u8 = @ptrCast(srcs[k]);
            tiger.assert_cuda(cuda.squid_cuda_memcpy_default_async(@ptrCast(slot_ptr(self, k, c)), @ptrCast(src + e * sz), @intCast(sz), self.stream));
        }
    }
    if (lazy and np > 0) {
        // after everything queued so far (the prefill that used bank A's buffers, the hole restores)
        tiger.assert_cuda(cuda.squid_cuda_event_record(self.dcache_fill_fork, self.stream));
        tiger.assert_cuda(cuda.squid_cuda_stream_wait_event(self.dcache_copy_stream, self.dcache_fill_fork));
        self.dcache_npend = np;
        self.dcache_pq = 0;
        self.dcache_pc = 0;
        self.dcache_fill_head = 0;
        self.dcache_fill_tail = 0;
        self.dcache_lazy_fills += 1;
        fill_topup(self);
        tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.dcache_cmap.?), @ptrCast(self.dcache_cmap_h.ptr), self.dcache_cmap_h.len * @sizeOf(i32), self.stream));
    }
    tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));
    self.dcache_upload_ns += tiger.clock_monotonic_ns() - t0;
    self.dcache_uploads += 1;
    if (self.dcache_nh > 0) self.dcache_holes_dirty = true;
    self.dcache_valid = true;
}

/// Lazy upload: queue the 4 copies of listed upload i on dcache_copy_stream (skipped if its slot was switched off).
pub fn fill_copy(self: anytype, i: usize) void {
    const ne = constants.expert_count;
    const pc = self.dcache_pend[i];
    const k: usize = pc / 4096;
    const c: usize = pc % 4096;
    const id = self.dcache_sel[c];
    if (id == 0xffff or @as(usize, id >> 8) * ne + (id & 0xff) != k) return;
    const lw = &self.weights.?.layers[id >> 8];
    const e: u64 = id & 0xff;
    const srcs = [4]*const anyopaque{ @ptrCast(lw.w13.data.?), @ptrCast(lw.w13.scales.?), @ptrCast(lw.w2.data.?), @ptrCast(lw.w2.scales.?) };
    for (0..4) |a| {
        const sz = self.dcache_esz[a];
        const src: [*]const u8 = @ptrCast(srcs[a]);
        tiger.assert_cuda(cuda.squid_cuda_memcpy_default_async(@ptrCast(slot_ptr(self, a, c)), @ptrCast(src + e * sz), @intCast(sz), self.dcache_copy_stream));
    }
}

/// Lazy upload: queue more chunks, at most lazy_inflight experts ahead of the switched-on ones.
pub fn fill_topup(self: anytype) void {
    while (self.dcache_pq < self.dcache_npend and self.dcache_pq - self.dcache_pc < lazy_inflight and
        self.dcache_fill_tail - self.dcache_fill_head < lazy_ring)
    {
        const end = @min(self.dcache_pq + lazy_chunk, self.dcache_npend);
        while (self.dcache_pq < end) : (self.dcache_pq += 1) fill_copy(self, self.dcache_pq);
        const r = self.dcache_fill_tail % lazy_ring;
        tiger.assert_cuda(cuda.squid_cuda_event_record(self.dcache_fill_evs[r], self.dcache_copy_stream));
        self.dcache_fill_end[r] = end;
        self.dcache_fill_tail += 1;
    }
}

/// Lazy upload: point the cmap at listed uploads [pc, end) (their copies are visible to later stream work).
pub fn fill_commit(self: anytype, end: usize) void {
    const ne = constants.expert_count;
    while (self.dcache_pc < end) : (self.dcache_pc += 1) {
        const pc = self.dcache_pend[self.dcache_pc];
        const k: usize = pc / 4096;
        const c: usize = pc % 4096;
        const id = self.dcache_sel[c];
        if (id == 0xffff or @as(usize, id >> 8) * ne + (id & 0xff) != k) continue; // slot switched off meanwhile
        self.dcache_cmap_h[k] = enc(self, c);
    }
}

pub fn fill_done(self: anytype) void {
    self.dcache_npend = 0;
    self.dcache_pq = 0;
    self.dcache_pc = 0;
    self.dcache_fill_head = 0;
    self.dcache_fill_tail = 0;
}

/// Token boundary (stream idle): switch on the chunks that have landed.
pub fn fill_poll(self: anytype) void {
    if (self.dcache_npend == 0) return;
    var moved = false;
    while (self.dcache_fill_head < self.dcache_fill_tail) {
        const r = self.dcache_fill_head % lazy_ring;
        const q = cuda.squid_cuda_event_query(self.dcache_fill_evs[r]);
        if (q == 1) break;
        tiger.assert_cuda(q);
        fill_commit(self, self.dcache_fill_end[r]);
        self.dcache_fill_head += 1;
        moved = true;
    }
    if (moved) tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.dcache_cmap.?), @ptrCast(self.dcache_cmap_h.ptr), self.dcache_cmap_h.len * @sizeOf(i32), self.stream));
    if (self.dcache_pc == self.dcache_npend) {
        var ms: f32 = 0;
        const last = self.dcache_fill_evs[(self.dcache_fill_head - 1) % lazy_ring];
        if (cuda.squid_cuda_event_elapsed_ms(&ms, self.dcache_fill_fork, last) == 0) {
            self.dcache_lazy_fill_ms += ms;
            self.dcache_lazy_timed += 1;
        }
        fill_done(self);
    } else self.dcache_lazy_tokens += 1;
}

/// Anything that writes the slots on the stream (tail guard, end-of-request restores, the next prefill) must
/// follow a fill in flight: queue the rest, make the stream wait for it (no host block), switch everything on.
pub fn fill_join(self: anytype) void {
    if (self.dcache_npend == 0) return;
    while (self.dcache_pq < self.dcache_npend) : (self.dcache_pq += 1) fill_copy(self, self.dcache_pq);
    tiger.assert_cuda(cuda.squid_cuda_event_record(self.dcache_fill_last, self.dcache_copy_stream));
    tiger.assert_cuda(cuda.squid_cuda_stream_wait_event(self.stream, self.dcache_fill_last));
    self.dcache_lazy_late += 1;
    fill_commit(self, self.dcache_npend);
    tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.dcache_cmap.?), @ptrCast(self.dcache_cmap_h.ptr), self.dcache_cmap_h.len * @sizeOf(i32), self.stream));
    fill_done(self);
}

/// Between decode tokens (stream idle): fold the post kernel's routing counts into the session scores and swap up
/// to M cached experts for hotter uncached ones (copies queued on the decode stream, before the next token).
pub fn adapt(self: anytype) void {
    if (self.dcache_adapt_n == 0 or !self.dcache_valid) return;
    if (self.dcache_npend > 0) return; // lazy fill in flight: its experts look uncached; adapt after it lands
    const ne = constants.expert_count;
    const nn = constants.layer_count * ne;
    var hist: [constants.layer_count * constants.expert_count]u32 = undefined;
    tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h(@ptrCast(&hist), @ptrCast(self.dcache_hist.?), nn * @sizeOf(u32)));
    const W = self.dcache_adapt_w;
    var cached: [constants.layer_count * constants.expert_count]u32 = undefined;
    var uncached: [constants.layer_count * constants.expert_count]u32 = undefined;
    var nc: usize = 0;
    var nu: usize = 0;
    var score: [constants.layer_count * constants.expert_count]f32 = undefined;
    for (0..nn) |k| {
        if ((self.dcache_layers >> @intCast(k / ne)) & 1 == 0) continue;
        const d = hist[k] -% self.dcache_hist_last[k];
        self.dcache_hist_last[k] = hist[k];
        self.dcache_sess[k] = self.dcache_sess[k] * self.dcache_adapt_decay + @as(f32, @floatFromInt(d));
        score[k] = W * self.dcache_prior[k] + self.dcache_sess[k];
        if (self.dcache_cmap_h[k] >= 0) {
            cached[nc] = @intCast(k);
            nc += 1;
        } else {
            uncached[nu] = @intCast(k);
            nu += 1;
        }
    }
    const Ctx = struct {
        sc: *const [constants.layer_count * constants.expert_count]f32,
        fn asc(ctx: @This(), x: u32, y: u32) bool {
            return ctx.sc[x] < ctx.sc[y] or (ctx.sc[x] == ctx.sc[y] and x < y);
        }
        fn desc(ctx: @This(), x: u32, y: u32) bool {
            return ctx.sc[x] > ctx.sc[y] or (ctx.sc[x] == ctx.sc[y] and x < y);
        }
    };
    std.sort.pdq(u32, cached[0..nc], Ctx{ .sc = &score }, Ctx.asc);
    std.sort.pdq(u32, uncached[0..nu], Ctx{ .sc = &score }, Ctx.desc);
    self.dcache_adapt_steps += 1;
    const w = self.weights.?;
    const n: usize = self.dcache_n;
    var swaps: usize = 0;
    while (swaps < self.dcache_adapt_m and swaps < nc and swaps < nu) : (swaps += 1) {
        const ev = cached[swaps];
        const ad = uncached[swaps];
        if (!should_admit_swap(score[ad], score[ev])) break;
        const c: usize = dec(self, self.dcache_cmap_h[ev]);
        self.dcache_cmap_h[ev] = -1;
        self.dcache_cmap_h[ad] = enc(self, c);
        const al: u32 = ad / ne;
        const ae: u64 = ad % ne;
        self.dcache_sel[c] = @intCast((al << 8) | @as(u32, @intCast(ae)));
        if (c >= self.dcache_na) self.dcache_loaded[c - self.dcache_na] = self.dcache_sel[c];
        self.dcache_es_h[c] = self.dcache_les[ad];
        self.dcache_es_h[n + c] = self.dcache_les[nn + ad];
        const lw = &w.layers[al];
        const srcs = [4]*const anyopaque{ @ptrCast(lw.w13.data.?), @ptrCast(lw.w13.scales.?), @ptrCast(lw.w2.data.?), @ptrCast(lw.w2.scales.?) };
        for (0..4) |k| {
            const sz = self.dcache_esz[k];
            const src: [*]const u8 = @ptrCast(srcs[k]);
            tiger.assert_cuda(cuda.squid_cuda_memcpy_default_async(@ptrCast(slot_ptr(self, k, c)), @ptrCast(src + ae * sz), @intCast(sz), self.stream));
        }
    }
    if (swaps > 0) {
        tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.dcache_cmap.?), @ptrCast(self.dcache_cmap_h.ptr), nn * @sizeOf(i32), self.stream));
        tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.dcache_es.?), @ptrCast(self.dcache_es_h.ptr), 2 * n * @sizeOf(f32), self.stream));
        self.dcache_swaps += swaps;
    }
}

/// New request (SQUID_DECODE_CACHE_ADAPT=...,reset): forget the session counts and return to the prior's
/// selection (the next ensure_decode_cache uploads it; called only before a batched prefill invalidates the cache).
pub fn reset_session(self: anytype, hi: u32) void {
    stage_lend_end(self);
    if (self.dcache_n == 0) return;
    tail_guard(self, hi);
    const on = tail_count(self, hi);
    if (self.dcache_adapt_n == 0 or !self.dcache_adapt_reset) {
        if (on > self.dcache_tail_on) tail_refill(self, on);
        return;
    }
    reset_selection(self, on);
}

/// Reset mode: the prior's selection with `on` tail slots in use.
pub fn reset_selection(self: anytype, on: u32) void {
    const ne = constants.expert_count;
    @memset(self.dcache_sess, 0);
    @memcpy(self.dcache_sel, self.dcache_sel0);
    for (self.dcache_sel[self.dcache_tb + on ..]) |*x| x.* = 0xffff;
    self.dcache_tail_on = on;
    @memset(self.dcache_cmap_h, -1);
    apply_static(self, self.dcache_cmap_h);
    const n: usize = self.dcache_n;
    for (self.dcache_sel, 0..) |id, c| {
        if (id == 0xffff) continue;
        const k: usize = @as(usize, id >> 8) * ne + (id & 0xff);
        self.dcache_cmap_h[k] = enc(self, c);
        self.dcache_es_h[c] = self.dcache_les[k];
        self.dcache_es_h[n + c] = self.dcache_les[constants.layer_count * ne + k];
    }
    tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.dcache_cmap.?), @ptrCast(self.dcache_cmap_h.ptr), self.dcache_cmap_h.len * @sizeOf(i32), self.stream));
    tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.dcache_es.?), @ptrCast(self.dcache_es_h.ptr), 2 * n * @sizeOf(f32), self.stream));
    self.dcache_valid = false;
}

/// End of a request's decode (reset mode): copy the prior's experts back into the persistent slots (bank B, the
/// live tail slots) that the adaptive cache swapped.
pub fn restore_persistent(self: anytype) void {
    if (self.dcache_n == 0 or self.dcache_adapt_n == 0 or !self.dcache_adapt_reset) return;
    const w = self.weights.?;
    const end: usize = self.dcache_tb + self.dcache_tail_on;
    var queued: bool = false;
    for (self.dcache_na..end) |c| {
        if (c >= self.dcache_nab and c < self.dcache_tb) continue;
        const id = self.dcache_sel0[c];
        if (id == 0xffff or self.dcache_loaded[c - self.dcache_na] == id) continue;
        self.dcache_loaded[c - self.dcache_na] = id;
        const lw = &w.layers[id >> 8];
        const e: u64 = id & 0xff;
        const srcs = [4]*const anyopaque{ @ptrCast(lw.w13.data.?), @ptrCast(lw.w13.scales.?), @ptrCast(lw.w2.data.?), @ptrCast(lw.w2.scales.?) };
        for (0..4) |k| {
            const sz = self.dcache_esz[k];
            const src: [*]const u8 = @ptrCast(srcs[k]);
            tiger.assert_cuda(cuda.squid_cuda_memcpy_default_async(@ptrCast(slot_ptr(self, k, c)), @ptrCast(src + e * sz), @intCast(sz), self.stream));
        }
        queued = true;
    }
    if (queued) reset_selection(self, self.dcache_tail_on);
}

/// Tail slots: whole experts at the ends of the global K / V data arrays, ordered by the first KV position each
/// covers, highest first. Returns the slot count (<= want).
pub fn tail_layout(self: anytype, per_expert: u64, want: usize) usize {
    if (self.basin_enabled) return 0;
    const bpp: u64 = switch (self.kv_format) {
        .bf16 => constants.kv_dim * 2,
        .fp8 => constants.kv_dim,
        .q4, .wht_q4 => constants.kv_dim / 2,
    };
    const max_all = 1024;
    var pos: [max_all]u32 = undefined;
    var ptr: [max_all]usize = undefined;
    var m: usize = 0;
    var vi: u32 = 0;
    while (vi < constants.visit_count) : (vi += 1) {
        if (!self.schedule[vi].is_global) continue;
        const bytes: u64 = @as(u64, @intCast(self.kv_cap[vi])) * bpp;
        for ([2]?*anyopaque{ self.k_cache[vi], self.v_cache[vi] }) |arr| {
            var j: u64 = 0;
            while ((j + 1) * per_expert <= bytes and m < max_all and j < 64) : (j += 1) {
                const off = bytes - (j + 1) * per_expert;
                pos[m] = @intCast(off / bpp);
                ptr[m] = @intFromPtr(arr.?) + @as(usize, @intCast(off));
                m += 1;
            }
        }
    }
    var ord: [max_all]u16 = undefined;
    for (0..m) |i| ord[i] = @intCast(i);
    const Ctx = struct {
        p: *const [max_all]u32,
        fn gt(ctx: @This(), x: u16, y: u16) bool {
            if (ctx.p[x] != ctx.p[y]) return ctx.p[x] > ctx.p[y];
            return x < y;
        }
    };
    std.sort.pdq(u16, ord[0..m], Ctx{ .p = &pos }, Ctx.gt);
    const nt: usize = @min(@min(want, m), 256);
    if (nt == 0) return 0;
    const pa = std.heap.page_allocator;
    self.dcache_tail_pos = pa.alloc(u32, nt) catch unreachable;
    self.dcache_tail_ptr = pa.alloc(usize, nt) catch unreachable;
    for (0..nt) |t| {
        self.dcache_tail_pos[t] = pos[ord[t]];
        self.dcache_tail_ptr[t] = ptr[ord[t]];
    }
    self.dcache_tail_margin = tail_margin_tokens;
    self.dcache_tail_pe = per_expert;
    return nt;
}

/// The kernels' pointer-table slots (MOE_TAIL_TAG | t): the holes [0, nh), then the KV tails.
pub fn set_slot_table(self: anytype) void {
    const nh: usize = self.dcache_nh;
    const nt: usize = self.dcache_tail_ptr.len;
    if (nh + nt == 0) return;
    const max_t = 640; // MOE_TAIL_MAX (kernels_gemv.cu)
    tiger.assert(nh + nt <= max_t);
    var t13: [max_t]?*const anyopaque = @splat(null);
    var t13s: [max_t]?*const anyopaque = @splat(null);
    var t2: [max_t]?*const anyopaque = @splat(null);
    var t2s: [max_t]?*const anyopaque = @splat(null);
    for (0..nh) |t| {
        t13[t] = @ptrFromInt(self.dcache_hole_ptr[t][0]);
        t13s[t] = @ptrFromInt(self.dcache_hole_ptr[t][1]);
        t2[t] = @ptrFromInt(self.dcache_hole_ptr[t][2]);
        t2s[t] = @ptrFromInt(self.dcache_hole_ptr[t][3]);
    }
    const o1: usize = @intCast(self.dcache_esz[0]);
    const o2: usize = o1 + @as(usize, @intCast(self.dcache_esz[1]));
    const o3: usize = o2 + @as(usize, @intCast(self.dcache_esz[2]));
    for (0..nt) |j| {
        const p = self.dcache_tail_ptr[j];
        t13[nh + j] = @ptrFromInt(p);
        t13s[nh + j] = @ptrFromInt(p + o1);
        t2[nh + j] = @ptrFromInt(p + o2);
        t2s[nh + j] = @ptrFromInt(p + o3);
    }
    tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));
    tiger.assert_cuda(cuda.squid_set_moe_tail_slots(&t13, &t13s, &t2, &t2s, @intCast(nh + nt), @intCast(self.dcache_nab)));
}

/// Demotion setup (SQUID_DECODE_CACHE_DEMOTE): picks the `want` coldest experts of the VRAM-resident layers, copies
/// them to pinned host RAM, hands them to the CPU worker and records their VRAM regions as hole slots.
pub fn demote_setup(
    self: anytype,
    prior: *const [constants.layer_count * constants.expert_count]u32,
    want: usize,
    per_expert: u64,
) usize {
    const w = self.weights.?;
    const ne = constants.expert_count;
    const lw0 = &w.layers[@ctz(self.cpu_moe_layers)];
    var cand: [constants.layer_count * constants.expert_count]u32 = undefined;
    var nc: usize = 0;
    var l: u32 = 0;
    while (l < constants.layer_count) : (l += 1) {
        if ((self.cpu_moe_layers >> @intCast(l)) & 1 == 1) continue;
        if (weights_mod.bank_on_host(w.host_expert_banks, l, 0) or weights_mod.bank_on_host(w.host_expert_banks, l, 1)) continue;
        const lw = &w.layers[l];
        if (lw.w13.is_nvfp4 == 0 or lw.w2.is_nvfp4 == 0 or lw.w13.data == null or lw.w13.expert_scale == null or lw.w2.expert_scale == null) continue;
        if (lw.w13.rows != lw0.w13.rows or lw.w13.cols != lw0.w13.cols or lw.w2.rows != lw0.w2.rows or lw.w2.cols != lw0.w2.cols) continue;
        for (0..ne) |e| {
            cand[nc] = l * ne + @as(u32, @intCast(e));
            nc += 1;
        }
    }
    // coldest first; ties: higher (layer, expert) first
    const Ctx = struct {
        p: *const [constants.layer_count * constants.expert_count]u32,
        fn lt(ctx: @This(), x: u32, y: u32) bool {
            if (ctx.p[x] != ctx.p[y]) return ctx.p[x] < ctx.p[y];
            return x > y;
        }
    };
    std.sort.pdq(u32, cand[0..nc], Ctx{ .p = prior }, Ctx.lt);
    const k: usize = @min(@min(want, nc), 384);
    if (k == 0) return 0;
    std.sort.pdq(u32, cand[0..k], {}, std.sort.asc(u32));
    var host: ?*anyopaque = null;
    const host_bytes: u64 = per_expert * @as(u64, @intCast(k));
    if (cuda.squid_cuda_malloc_host_pinned(&host, @intCast(host_bytes), 0) != 0 or host == null) {
        tiger.print_stdout("[dcache] demotion: cannot pin {d} MiB of host RAM; off\n", .{host_bytes / 1048576});
        return 0;
    }
    self.dcache_demote_host = host;
    const hb: [*]u8 = @ptrCast(host.?);
    const pa = std.heap.page_allocator;
    self.dcache_hole_ptr = pa.alloc([4]usize, k) catch unreachable;
    var es13: [constants.expert_count]f32 = undefined;
    var es2: [constants.expert_count]f32 = undefined;
    var cur_l: u32 = 0xffff;
    var cold: u64 = 0;
    var total: u64 = 0;
    for (cand[0..k], 0..) |id, t| {
        const dl: u32 = id / ne;
        const de: usize = id % ne;
        const lw = &w.layers[dl];
        if (dl != cur_l) {
            tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h(@ptrCast(&es13), @ptrCast(lw.w13.expert_scale.?), @sizeOf(@TypeOf(es13))));
            tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h(@ptrCast(&es2), @ptrCast(lw.w2.expert_scale.?), @sizeOf(@TypeOf(es2))));
            cur_l = dl;
        }
        const bases = [4]usize{ @intFromPtr(lw.w13.data.?), @intFromPtr(lw.w13.scales.?), @intFromPtr(lw.w2.data.?), @intFromPtr(lw.w2.scales.?) };
        var off: usize = 0;
        var hp: [4][*]const u8 = undefined;
        for (0..4) |a| {
            const sz: usize = @intCast(self.dcache_esz[a]);
            self.dcache_hole_ptr[t][a] = bases[a] + de * sz;
            const dst: [*]u8 = hb + t * @as(usize, @intCast(per_expert)) + off;
            tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h(@ptrCast(dst), @ptrFromInt(self.dcache_hole_ptr[t][a]), sz));
            hp[a] = dst;
            off += sz;
        }
        cuda.cpu_moe_set_expert(@intCast(dl), @intCast(de), hp[0], hp[1], es13[de], hp[2], hp[3], es2[de]);
        self.dcache_demoted[dl] |= @as(u128, 1) << @intCast(de);
        self.dcache_demote_layers |= @as(u32, 1) << @intCast(dl);
        cold += prior[id];
    }
    l = 0;
    while (l < constants.layer_count) : (l += 1) {
        if ((self.dcache_demote_layers >> @intCast(l)) & 1 == 0) continue;
        for (0..ne) |e| total += prior[l * ne + e];
    }
    self.dcache_nh = @intCast(k);
    self.dcache_holes_dirty = false;
    tiger.print_stdout("[dcache] demoted the {d} coldest experts of layers mask 0x{x:0>6} to the CPU ({d:.1}% of those layers' prior routing; {d:.0} MiB pinned host copies); their VRAM holds {d} more cache slots\n", .{ k, self.dcache_demote_layers, if (total > 0) 100.0 * @as(f64, @floatFromInt(cold)) / @as(f64, @floatFromInt(total)) else 0.0, @as(f64, @floatFromInt(host_bytes)) / 1048576.0, k });
    return k;
}

/// cmap rows of the layers with demoted experts (static): resident expert e -> MOE_HOST_TAG | e, demoted -> -1.
pub fn apply_static(self: anytype, cm: []i32) void {
    if (self.dcache_demote_layers == 0) return;
    const ne = constants.expert_count;
    var l: u32 = 0;
    while (l < constants.layer_count) : (l += 1) {
        if ((self.dcache_demote_layers >> @intCast(l)) & 1 == 0) continue;
        for (0..ne) |e| {
            const dem = (self.dcache_demoted[l] >> @intCast(e)) & 1 == 1;
            cm[l * ne + e] = if (dem) -1 else (moe_host_tag | @as(i32, @intCast(e)));
        }
    }
}

/// Copy the demoted experts back into their holes (queued on the stream) so that prefill and B > 1 passes see
/// whole VRAM banks; the hole slots are re-uploaded by the next ensure_decode_cache.
pub fn holes_restore(self: anytype) void {
    if (self.dcache_nh == 0 or !self.dcache_holes_dirty) return;
    fill_join(self); // no lazy upload may still be writing the holes on dcache_copy_stream
    const hb: [*]const u8 = @ptrCast(self.dcache_demote_host.?);
    const pe: usize = @intCast(self.dcache_esz[0] + self.dcache_esz[1] + self.dcache_esz[2] + self.dcache_esz[3]);
    for (0..self.dcache_nh) |t| {
        var off: usize = 0;
        for (0..4) |a| {
            const sz: usize = @intCast(self.dcache_esz[a]);
            tiger.assert_cuda(cuda.squid_cuda_memcpy_default_async(@ptrFromInt(self.dcache_hole_ptr[t][a]), @ptrCast(hb + t * pe + off), sz, self.stream));
            off += sz;
        }
        self.dcache_loaded[self.dcache_nab + t - self.dcache_na] = 0xffff;
    }
    self.dcache_holes_dirty = false;
    self.dcache_valid = false;
    self.dcache_hole_restores += 1;
    if (self.dcache_hole_check) hole_verify(self);
}

/// SQUID_DECODE_CACHE_HOLE_CHECK=1: compare every restored hole with its host copy (slow; for testing).
pub fn hole_verify(self: anytype) void {
    tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));
    const pa = std.heap.page_allocator;
    const buf = pa.alloc(u8, @intCast(self.dcache_esz[0])) catch unreachable;
    defer pa.free(buf);
    const hb: [*]const u8 = @ptrCast(self.dcache_demote_host.?);
    const pe: usize = @intCast(self.dcache_esz[0] + self.dcache_esz[1] + self.dcache_esz[2] + self.dcache_esz[3]);
    var bad: u32 = 0;
    for (0..self.dcache_nh) |t| {
        var off: usize = 0;
        for (0..4) |a| {
            const sz: usize = @intCast(self.dcache_esz[a]);
            tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h(@ptrCast(buf.ptr), @ptrFromInt(self.dcache_hole_ptr[t][a]), sz));
            if (!std.mem.eql(u8, buf[0..sz], hb[t * pe + off .. t * pe + off + sz])) {
                bad += 1;
                break;
            }
            off += sz;
        }
    }
    tiger.print_stdout("[dcache] hole check after restore {d}: {d} of {d} holes intact\n", .{ self.dcache_hole_restores, self.dcache_nh - bad, self.dcache_nh });
}

/// Batched prefill: lend the usable tail slots [0, tail_on) to the prefill expert stage (merged into contiguous
/// regions).
pub fn stage_lend(self: anytype, chunk_len: u32) void {
    if (!self.stage_lend_on or self.stage_lent > 0 or self.dcache_tail_on == 0) return;
    fill_join(self); // no lazy upload may still be writing them
    const n: usize = self.dcache_tail_on;
    var p: [256]u64 = undefined;
    for (0..n) |t| p[t] = self.dcache_tail_ptr[t];
    var ptrs: [256]u64 = undefined;
    var sizes: [256]u64 = undefined;
    const m: usize = merge_contiguous_regions(p[0..n], self.dcache_tail_pe, &ptrs, &sizes);
    if (cuda.squid_prefill_stage_borrow(&ptrs, &sizes, @intCast(m), @intCast(chunk_len), self.stream) > 0) self.stage_lent = self.dcache_tail_on;
}

/// Take the lent tail slots back (before anything else writes or reads them).
pub fn stage_lend_end(self: anytype) void {
    if (self.stage_lent == 0) return;
    cuda.squid_prefill_stage_return();
    for (0..self.stage_lent) |t| self.dcache_loaded[self.dcache_tb + t - self.dcache_na] = 0xffff;
    self.stage_lent = 0;
    self.dcache_valid = false;
}

/// Tail slots usable when KV positions [0, hi) may be live or written.
pub fn tail_count(self: anytype, hi: u32) u32 {
    return tail_usable_count(self.dcache_tail_pos, self.dcache_tail_margin, hi);
}

/// Before KV positions [0, hi) are written or read: switch off the tail slots the KV (+ margin) could reach.
pub fn tail_guard(self: anytype, hi: u32) void {
    stage_lend_end(self);
    const on = tail_count(self, hi);
    if (on >= self.dcache_tail_on) return;
    fill_join(self);
    const ne = constants.expert_count;
    const pe: usize = @intCast(self.dcache_esz[0] + self.dcache_esz[1] + self.dcache_esz[2] + self.dcache_esz[3]);
    var t: u32 = on;
    while (t < self.dcache_tail_on) : (t += 1) {
        const c: usize = self.dcache_tb + t;
        const id = self.dcache_sel[c];
        if (id != 0xffff) {
            self.dcache_cmap_h[@as(usize, id >> 8) * ne + (id & 0xff)] = -1;
            self.dcache_sel[c] = 0xffff;
        }
        self.dcache_loaded[c - self.dcache_na] = 0xffff;
        tiger.assert_cuda(cuda.squid_cuda_memset_async(@ptrFromInt(self.dcache_tail_ptr[t]), 0, pe, self.stream));
        self.dcache_tail_evicts += 1;
    }
    self.dcache_tail_on = on;
    tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.dcache_cmap.?), @ptrCast(self.dcache_cmap_h.ptr), self.dcache_cmap_h.len * @sizeOf(i32), self.stream));
}

/// No per-request reset: tail slots [tail_on, on) are usable again; each takes its prior expert if not cached elsewhere.
pub fn tail_refill(self: anytype, on: u32) void {
    const ne = constants.expert_count;
    const nn = constants.layer_count * ne;
    const n: usize = self.dcache_n;
    var t: u32 = self.dcache_tail_on;
    while (t < on) : (t += 1) {
        const c: usize = self.dcache_tb + t;
        const id = self.dcache_sel0[c];
        const k: usize = @as(usize, id >> 8) * ne + (id & 0xff);
        if (self.dcache_cmap_h[k] >= 0) continue;
        self.dcache_sel[c] = id;
        self.dcache_cmap_h[k] = enc(self, c);
        self.dcache_es_h[c] = self.dcache_les[k];
        self.dcache_es_h[n + c] = self.dcache_les[nn + k];
    }
    self.dcache_tail_on = on;
    tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.dcache_cmap.?), @ptrCast(self.dcache_cmap_h.ptr), self.dcache_cmap_h.len * @sizeOf(i32), self.stream));
    tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.dcache_es.?), @ptrCast(self.dcache_es_h.ptr), 2 * n * @sizeOf(f32), self.stream));
    self.dcache_valid = false;
}

/// SQUID_DECODE_CACHE_TAIL_CHECK=1: compare every live tail slot with its expert's host copy (slow; for testing).
pub fn tail_verify(self: anytype) void {
    tiger.assert(self.stage_lent == 0);
    if (self.dcache_tail_pos.len == 0) return;
    const w = self.weights.?;
    if (w.pinned_host_experts == null or w.host_expert_dev == null) return;
    const host_base: [*]const u8 = @ptrCast(w.pinned_host_experts.?);
    const dev_base: usize = @intFromPtr(w.host_expert_dev.?);
    tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));
    const pa = std.heap.page_allocator;
    const buf = pa.alloc(u8, @intCast(self.dcache_esz[0])) catch unreachable;
    defer pa.free(buf);
    var checked: u32 = 0;
    var bad: u32 = 0;
    var t: u32 = 0;
    while (t < self.dcache_tail_on) : (t += 1) {
        const c: usize = self.dcache_tb + t;
        const id = self.dcache_sel[c];
        if (id == 0xffff) continue;
        checked += 1;
        if (self.dcache_loaded[c - self.dcache_na] != id) {
            bad += 1;
            continue;
        }
        const lw = &w.layers[id >> 8];
        const e: usize = id & 0xff;
        const srcs = [4][*]const u8{
            host_base + (@intFromPtr(lw.w13.data.?) - dev_base),
            host_base + (@intFromPtr(lw.w13.scales.?) - dev_base),
            host_base + (@intFromPtr(lw.w2.data.?) - dev_base),
            host_base + (@intFromPtr(lw.w2.scales.?) - dev_base),
        };
        for (0..4) |k| {
            const sz: usize = @intCast(self.dcache_esz[k]);
            tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h(@ptrCast(buf.ptr), @ptrCast(slot_ptr(self, k, c)), sz));
            if (!std.mem.eql(u8, buf[0..sz], srcs[k][e * sz .. e * sz + sz])) {
                bad += 1;
                break;
            }
        }
    }
    tiger.print_stdout("[dcache] tail check at pos {d}: {d} of {d} live tail slots intact ({d} usable, {d} switched off so far)\n", .{ self.current_position, checked - bad, checked, self.dcache_tail_on, self.dcache_tail_evicts });
}

/// Before B = 1 decode: (re)copy the decode bank / cache if a batched prefill chunk reused its space.
pub fn ensure_decode_bank(self: anytype) void {
    ensure_decode_cache(self);
    if (self.dbank_layer < 0 or self.dbank_valid) return;
    const t0: u64 = tiger.clock_monotonic_ns();
    for (0..4) |k| {
        tiger.assert_cuda(cuda.squid_cuda_memcpy_default_async(self.dbank_dst[k].?, self.dbank_src[k].?, @intCast(self.dbank_bytes[k]), self.stream));
    }
    tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));
    self.dbank_upload_ns += tiger.clock_monotonic_ns() - t0;
    self.dbank_uploads += 1;
    self.dbank_valid = true;
}
