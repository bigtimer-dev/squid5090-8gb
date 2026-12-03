// TigerStyle Inference Engine: single-arena runtime VRAM, 48-visit Blackwell forward pass,
// CUDA Graphs (B=1 decode, speculative B=2..8, prefill B=8), aux_stream DSpark overlap,
// zero-allocation streaming token generation, and long-context benchmark.

const std = @import("std");
const constants = @import("constants.zig");
const cuda = @import("cuda.zig");
const tiger = @import("tiger.zig");
const vram_arena = @import("vram_arena.zig");
const weights_mod = @import("weights.zig");
const vision_mod = @import("vision.zig");
const prefix_store_mod = @import("prefix_store.zig");

pub const TokenCallbackFn = *const fn (context: *anyopaque, token_id: i32) bool;

pub const SampleParams = struct {
    temperature: f32 = 0.0,
    top_p: f32 = 0.95,
    top_k: i32 = 0,
    seed: u64 = 0,
};

pub const GenerateStats = struct {
    prompt_tokens: u32 = 0,
    cached_tokens: u32 = 0,
    generated_tokens: u32 = 0,
    prefill_ms: f64 = 0.0,
    decode_ms: f64 = 0.0,
    spec_steps: u32 = 0,
    lookup_steps: u32 = 0,
    total_drafts: u32 = 0,
    total_accepted: u32 = 0,
    last_token_id: i32 = -1,
    image_error: bool = false, // an image could not be decoded or encoded: nothing was generated
    images_encoded: u32 = 0,
    image_ms: f64 = 0.0,
};

/// Zero-malloc O(1) n-gram prompt-lookup drafter (inspired by Atomic Engine's hybrid lookup + DSpark fallback).
/// Keeps a recent 8,192-token ring and a 16,384-slot two-entry hash index (~320 KiB host RAM, 0 VRAM).
/// On a >=6-token exact suffix match, proposes the next 7 tokens directly to the B=8 verify graph,
/// bypassing the DSpark neural pass completely (~5 ns CPU lookup vs ~400 us GPU draft).
const PromptLookupIndex = struct {
    const hist_cap: usize = 8_192;
    const hist_mask: usize = hist_cap - 1;
    const table_cap: usize = 16_384;
    const table_mask: usize = table_cap - 1;
    const min_match_len: u32 = 16;

    hist: [hist_cap]i32 = @splat(0),
    count: u32 = 0,
    gen: u16 = 0,
    table_hash: [table_cap]u64 = @splat(0),
    table_pos0: [table_cap]u32 = @splat(0),
    table_pos1: [table_cap]u32 = @splat(0),
    table_gen: [table_cap]u16 = @splat(0),

    fn reset(self: *PromptLookupIndex) void {
        self.count = 0;
        self.gen +%= 1;
        if (self.gen == 0) {
            @memset(&self.table_gen, 0);
            self.gen = 1;
        }
    }

    inline fn hash4(a: i32, b: i32, c: i32, d: i32) u64 {
        var h: u64 = @as(u64, @bitCast(@as(i64, a))) *% 0x9E3779B97F4A7C15;
        h = (h ^ @as(u64, @bitCast(@as(i64, b)))) *% 0xBF58476D1CE4E5B9;
        h = (h ^ @as(u64, @bitCast(@as(i64, c)))) *% 0x94D049BB133111EB;
        h = (h ^ @as(u64, @bitCast(@as(i64, d)))) *% 0x9E3779B97F4A7C15;
        return h ^ (h >> 31);
    }

    inline fn at(self: *const PromptLookupIndex, abs_idx: u32) i32 {
        return self.hist[abs_idx & hist_mask];
    }

    fn push(self: *PromptLookupIndex, tok: i32) void {
        const idx = self.count;
        self.hist[idx & hist_mask] = tok;
        self.count = idx + 1;
        if (self.count >= 4) {
            const h = hash4(self.at(self.count - 4), self.at(self.count - 3), self.at(self.count - 2), self.at(self.count - 1));
            const slot: usize = @intCast(h & table_mask);
            if (self.table_gen[slot] == self.gen and self.table_hash[slot] == h) {
                self.table_pos1[slot] = self.table_pos0[slot];
                self.table_pos0[slot] = self.count;
            } else {
                self.table_hash[slot] = h;
                self.table_pos0[slot] = self.count;
                self.table_pos1[slot] = 0;
                self.table_gen[slot] = self.gen;
            }
        }
    }

    fn match(self: *const PromptLookupIndex, out_drafts: *[constants.mtp_draft_count_max]i32) bool {
        const n = self.count;
        if (n < min_match_len + constants.mtp_draft_count_max + 1) return false;
        const h = hash4(self.at(n - 4), self.at(n - 3), self.at(n - 2), self.at(n - 1));
        const slot: usize = @intCast(h & table_mask);
        if (self.table_gen[slot] != self.gen or self.table_hash[slot] != h) return false;

        const cand: u32 = if (self.table_pos0[slot] == n) self.table_pos1[slot] else self.table_pos0[slot];
        if (cand < min_match_len) return false;
        if (cand + constants.mtp_draft_count_max >= n) return false;
        const win_lo: u32 = if (n > hist_cap) (n - @as(u32, @intCast(hist_cap))) else 0;
        if (cand - min_match_len < win_lo) return false;

        var k: u32 = 1;
        while (k <= min_match_len) : (k += 1) {
            if (self.at(cand - k) != self.at(n - k)) return false;
        }
        var j: u32 = 0;
        while (j < constants.mtp_draft_count_max) : (j += 1) {
            out_drafts[j] = self.at(cand + j);
        }
        return true;
    }
};

const prefix_checkpoint_count: usize = 4;
const side_shield_max_tokens: u32 = 16384;
/// A side request is shielded only if its prompt leaves at least this much room for the reply inside the shield.
const side_min_reply_tokens: u32 = 512;
const prefill_batch_max: u32 = 2048;
const prefill_local_attn_sub: u32 = 256;

/// KV format of the 40 sliding-window visits: bf16 (default), or fp8 with SQUID_LOCAL_KV=fp8 (the format of
/// --kv fp8: E4M3 + a half scale per token and KV head; numerical change).
pub const basin_global_visit_count: usize = 8;
pub const basin_block_tokens: u32 = 16;
pub const basin_tail_cap: u32 = 1536; // 1024 + 512 (exact 96 x 16 blocks -> zero wrap inside any block)
pub const basin_c_stride: u32 = 32;
pub const basin_prefill_tile_toks: u32 = 8192; // 8.5 MiB Q4 tile inside idle 36 MiB p_moe_act_h

pub const BasinKVConfig = struct {
    enabled: bool = false,
    resident_tokens: u32 = 2048,
    w_blks: u32 = 128,
    cap_c: u32 = 8,
    alpha: f32 = 0.25,
    cofetch: i32 = 1,
};

pub fn basin_kv_enabled_env() bool {
    if (tiger.getenv("SQUID_BASIN_KV")) |v| {
        const s = std.mem.span(v);
        return s.len > 0 and !std.mem.eql(u8, s, "0") and !std.mem.eql(u8, s, "off") and !std.mem.eql(u8, s, "false");
    }
    return false;
}

pub fn basin_kv_config_env() BasinKVConfig {
    var cfg = BasinKVConfig{};
    if (!basin_kv_enabled_env()) return cfg;
    cfg.enabled = true;
    if (tiger.getenv("SQUID_BASIN_RESIDENT")) |v| {
        if (std.fmt.parseInt(u32, std.mem.span(v), 10)) |parsed| {
            const clamped = @min(@as(u32, 8192), @max(@as(u32, 512), parsed));
            cfg.resident_tokens = (clamped + 255) & ~@as(u32, 255);
        } else |_| {}
    }
    cfg.w_blks = cfg.resident_tokens / basin_block_tokens;
    if (tiger.getenv("SQUID_BASIN_CAP")) |v| {
        if (std.fmt.parseInt(u32, std.mem.span(v), 10)) |parsed| {
            cfg.cap_c = @min(basin_c_stride, @max(@as(u32, 1), parsed));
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

pub fn local_kv_format_env() constants.KVFormat {
    if (tiger.getenv("SQUID_LOCAL_KV")) |v| {
        const s = std.mem.span(v);
        if (std.mem.eql(u8, s, "fp8")) return .fp8;
        if (std.mem.eql(u8, s, "q4")) return .q4;
        if (std.mem.eql(u8, s, "wht_q4") or std.mem.eql(u8, s, "wht-q4")) return .wht_q4;
    }
    return .bf16;
}

pub const DsparkGlobalKVSpec = struct {
    cap: u32,
    sink: u32,
};

/// Static sink + local ring KV cap for DSpark Layer 1 (BasinKV DraftRing).
/// SQUID_DSPARK_RING=0 (or "off"/"full") restores the full context_tokens_max buffer;
/// default 4096 uses sink=64 + ring=4096 + guard=8 (4168 slots, freeing ~132 MiB VRAM at 128K q4).
pub fn dspark_global_kv_spec(context_tokens_max: u32) DsparkGlobalKVSpec {
    var win: u32 = constants.mtp_draft_ring_default_window;
    if (tiger.getenv("SQUID_DSPARK_RING")) |v| {
        const s = std.mem.span(v);
        if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "off") or std.mem.eql(u8, s, "full")) {
            win = 0;
        } else if (std.fmt.parseInt(u32, s, 10)) |parsed| {
            win = parsed;
        } else |_| {}
    }
    const full_cap: u32 = if (context_tokens_max > 524_288) 65_536 else context_tokens_max;
    if (win == 0) return .{ .cap = full_cap, .sink = 0 };
    const sink: u32 = constants.mtp_draft_ring_sink;
    const min_win: u32 = 256;
    const eff_win: u32 = @max(win, min_win);
    const ring_cap: u32 = sink + eff_win + constants.mtp_block_size_max;
    if (ring_cap >= full_cap) return .{ .cap = full_cap, .sink = 0 };
    return .{ .cap = ring_cap, .sink = sink };
}
const prefill_sub_chunks_max: u32 = prefill_batch_max / constants.mtp_block_size_max; // 256

/// Runtime prefill chunk cap: SQUID_PREFILL_CHUNK (multiple of 8, 32..prefill_batch_max), default prefill_batch_max.
/// Smaller chunks shrink the prefill arena (~0.33 MiB/token) to leave VRAM for expert banks on small GPUs.
pub fn prefill_chunk_tokens() u32 {
    const env = tiger.getenv("SQUID_PREFILL_CHUNK") orelse return prefill_batch_max;
    const v = std.fmt.parseInt(u32, std.mem.span(env), 10) catch return prefill_batch_max;
    return @min(prefill_batch_max, @max(@as(u32, 32), v & ~@as(u32, 7)));
}

/// VRAM the runtime arena will need (same formula Engine.init uses), so the weight loader can size its expert budget.
pub fn estimate_runtime_vram_bytes(context_tokens_max: u32, kv_format: constants.KVFormat, has_dspark: bool) u64 {
    const schedule = constants.build_visit_schedule();
    return compute_runtime_vram_bytes(&schedule, context_tokens_max, kv_format, has_dspark, cuda.squid_sizeof_expert_groups(), prefill_chunk_tokens());
}

inline fn offset_f16_ptr(base: *anyopaque, elem_offset: usize) *anyopaque {
    const bytes: [*]u8 = @ptrCast(base);
    return @ptrCast(bytes + elem_offset * 2);
}

const LocalStateCheckpoint = struct {
    pos: u32 = 0,
    valid: bool = false,
    data: []u8 = &.{},
};

const PrefixCache = struct {
    enabled: bool = false,
    local_state_bytes: usize = 0,
    session_tokens: []i32 = &.{},
    session_len: u32 = 0,
    session_use_mtp: bool = false,
    gpu_live_at_pos: i32 = -1,
    checkpoints: [prefix_checkpoint_count]LocalStateCheckpoint = @splat(.{}),
    side_shield_max_tokens: u32 = 0,
    side_shield_buf: []u8 = &.{},
    store: prefix_store_mod.PrefixStore = .{},
    active_store_id: u64 = 0,
    last_persisted_len: u32 = 0,
};

pub const Engine = struct {
    weights: ?*const weights_mod.ModelWeights = null,
    context_tokens_max: u32 = 0,
    prefill_cap: u32 = prefill_batch_max,
    use_graphs: bool = true,
    kv_format: constants.KVFormat = .fp8,
    local_kv_format: constants.KVFormat = .bf16,
    current_position: i32 = 0,
    schedule: [constants.visit_count]constants.VisitInfo = undefined,

    arena: vram_arena.VRAMArena = .{},
    stream: ?*anyopaque = null,
    aux_stream: ?*anyopaque = null,
    fork_event: ?*anyopaque = null,
    join_event: ?*anyopaque = null,
    done_event: ?*anyopaque = null,

    // CPU expert path (decode, B = 1): layers whose two expert banks both live in host RAM are computed by CPU
    // threads (cpu/cpu_moe.c, RAM bandwidth) instead of being streamed to the GPU over PCIe. Bit l = physical
    // layer l; 0 = off. cpu_moe_ctr[0] = request sequence counter, [1] = timeout flag (device memory).
    cpu_moe_layers: u32 = 0,
    // SQUID_CPU_MOE_GPU_SLOTS=n (0-7): the GPU computes top-k slots [0, n) of each CPU-served visit over PCIe
    // (zero-copy) while the CPU computes the rest; both read host RAM at the same time.
    cpu_moe_gpu_slots: i32 = 0,
    // SQUID_CPU_MOE_GPU_KSPLIT=k (multiple of 128, < 1152; needs GPU_SLOTS): the GPU also computes intermediate
    // rows [0, k) of slot GPU_SLOTS, the CPU the rest of that slot (balances the two sides).
    cpu_moe_gpu_ksplit: i32 = 0,
    cpu_moe_l2pf: i32 = 0,
    // SQUID_DECODE_BANK=1|<layer>: B = 1 decode never touches the batched-prefill buffers (~0.7 GiB at the end of
    // the runtime arena), so they hold a VRAM copy of one host-resident layer's two expert banks while decoding.
    // The copy (~547 MiB over PCIe) is made before the first decode step after any batched prefill chunk (which
    // reuses the space) and only the B = 1 decode graph reads it; every other path keeps using the host banks.
    dbank_layer: i32 = -1,
    dbank_valid: bool = false,
    dbank_use: bool = false,
    dbank_w13: cuda.CExpertBank = .{},
    dbank_w2: cuda.CExpertBank = .{},
    dbank_src: [4]?*const anyopaque = @splat(null),
    dbank_dst: [4]?*anyopaque = @splat(null),
    dbank_bytes: [4]u64 = @splat(0),
    dbank_uploads: u64 = 0,
    dbank_upload_ns: u64 = 0,
    // SQUID_DECODE_CACHE=<prior>: like the decode bank, but the prefill buffers hold the most-routed experts of several
    // CPU-served layers (chosen from a prior: [24][128] u32 routing counts, e.g. tools/decode-cache/route_prior.py). In a B = 1
    // decode visit of such a layer the GPU computes the cached top-k slots from VRAM and the CPU the others (no PCIe
    // slot). SQUID_DECODE_CACHE_LAYERS=loop (default: CPU-served loop layers) | host (every CPU-served layer) | 0x<mask>;
    // SQUID_DECODE_CACHE_N=n caps the expert count (default: as many as fit). Replaces SQUID_DECODE_BANK.
    // SQUID_DECODE_CACHE_N2=m: m more slots in a dedicated VRAM allocation (bank B: survives batched prefills, e.g. the
    // VRAM a smaller SQUID_EXPERT_VRAM_MB leaves free). Slots [0, na) are bank A (prefill buffers), [na, n) bank B.
    dcache_n: u32 = 0,
    dcache_na: u32 = 0,
    dcache_dstb: [4]?[*]u8 = @splat(null),
    dcache_regb: ?*anyopaque = null,
    dcache_w13b: cuda.CExpertBank = .{},
    dcache_w2b: cuda.CExpertBank = .{},
    dcache_loaded: []u16 = &.{}, // expert held by each bank B / tail slot ((layer << 8) | expert; 0xffff: none)
    // SQUID_DECODE_CACHE_TAIL=t: up to t more slots in the idle ends of the global K / V data arrays (sized for the full
    // context, written only up to the current position). Slots [nab, n) live there (MOE_TAIL_TAG in kernels_gemv.cu),
    // ordered by the first KV position each covers (non-increasing); [nab, nab + tail_on) are usable at the current KV
    // extent. dcache_tail_guard switches slots off (expert back to the CPU, slot zeroed) before any KV write or read can
    // reach them (+ margin); a new request switches the usable ones back on. SQUID_DECODE_CACHE_TAIL_CHECK=1 compares
    // every live tail slot with its host copy after each request.
    dcache_nab: u32 = 0,
    dcache_tail_pos: []u32 = &.{},
    dcache_tail_ptr: []usize = &.{},
    dcache_tail_on: u32 = 0,
    dcache_tail_margin: u32 = 0,
    dcache_tail_pe: u64 = 0, // bytes per tail slot
    // SQUID_PREFILL_STAGE_LEND (default 1): a batched prefill lends the usable tail slots [0, tail_on) to the prefill
    // expert stage as more copy slots (they lie past every KV position the request reaches, + margin).
    // stage_lend_end takes them back before anything else writes them; the decode cache then re-uploads them.
    stage_lend_on: bool = true,
    stage_lent: u32 = 0,
    prefill_guard_hi: u32 = 0, // floor KV position guarded during per-chunk tail lending (cached prefix or shielded session)
    dcache_tail_evicts: u64 = 0,
    dcache_tail_check: bool = false,
    // SQUID_DECODE_CACHE_DEMOTE=k: the k coldest experts (by the prior) of the VRAM-resident layers are computed by the
    // CPU from pinned host copies; their regions of the VRAM banks ("holes") become k more cache slots for the
    // CPU-served layers: slots [nab, tb) (pointer-table slots, MOE_TAIL_TAG like the KV tails, which follow at
    // [tb, n)). A decode visit of a layer with demoted experts takes the cache path (resident experts are entries
    // MOE_HOST_TAG | e of the layer's own VRAM bank, no PCIe slot). Prefill and B > 1 passes read the VRAM banks
    // whole, so dcache_holes_restore copies the demoted experts back (end of every request, and before any prefill
    // if still needed) and ensure_decode_cache re-uploads the hole slots (like bank A). SQUID_DECODE_CACHE_HOLE_CHECK=1
    // compares every hole with its host copy after each restore.
    dcache_nh: u32 = 0,
    dcache_tb: u32 = 0,
    dcache_hole_ptr: [][4]usize = &.{},
    dcache_demote_layers: u32 = 0,
    dcache_demoted: [constants.layer_count]u128 = @splat(0),
    dcache_demote_host: ?*anyopaque = null,
    dcache_holes_dirty: bool = false,
    dcache_hole_restores: u64 = 0,
    dcache_hole_check: bool = false,
    // SQUID_DECODE_CACHE_LAZY=1: ensure_decode_cache lists the slot uploads and decoding starts at once; the copies
    // run on dcache_copy_stream in chunks (one event each, at most lazy_inflight experts queued ahead of the landed ones, so
    // the copy queue never blocks the host) and each landed chunk switches its experts on in the cmap at a token
    // boundary. Until then they are "not cached" (the CPU computes them).
    dcache_lazy: bool = false,
    dcache_lazy_armed: bool = false, // set by generate around its ensure_decode_bank (the only caller that polls)
    dcache_copy_stream: ?*anyopaque = null,
    dcache_fill_fork: ?*anyopaque = null,
    dcache_fill_last: ?*anyopaque = null, // the join's event
    dcache_fill_evs: [lazy_ring]?*anyopaque = @splat(null),
    dcache_fill_end: [lazy_ring]usize = @splat(0), // pend index after the chunk each event closes
    dcache_fill_head: usize = 0, // events [head, tail) in flight (ring indices mod lazy_ring)
    dcache_fill_tail: usize = 0,
    dcache_pend: []u32 = &.{}, // k * 4096 + slot of each listed upload
    dcache_npend: usize = 0, // uploads of the fill in progress (0 = none)
    dcache_pq: usize = 0, // queued
    dcache_pc: usize = 0, // switched on
    dcache_lazy_fills: u64 = 0,
    dcache_lazy_tokens: u64 = 0, // token boundaries with a fill still in flight
    dcache_lazy_late: u64 = 0, // fills joined (still in flight at the end of decode or at a tail guard)
    dcache_lazy_fill_ms: f64 = 0, // summed copy time of the fills that landed during decode
    dcache_lazy_timed: u64 = 0,
    dcache_valid: bool = false,
    dcache_layers: u32 = 0,
    dcache_w13: cuda.CExpertBank = .{},
    dcache_w2: cuda.CExpertBank = .{},
    dcache_dst: [4]?[*]u8 = @splat(null), // region arrays: w13 data, w13 scales, w2 data, w2 scales ([n] experts each)
    dcache_esz: [4]u64 = @splat(0), // bytes per expert in each array
    dcache_sel: []u16 = &.{}, // cache slot -> (layer << 8) | expert
    dcache_cmap: ?[*]i32 = null, // device [24][128]: cache slot or -1
    dcache_es: ?[*]f32 = null, // device [2][n]: expert scales of the cached w13 / w2 banks
    dcache_glist: ?[*]i32 = null, // device [18]: per-visit GPU slot list (see cpu_moe_post_cache_kernel)
    dcache_uploads: u64 = 0,
    dcache_upload_ns: u64 = 0,
    // SQUID_DECODE_CACHE_ADAPT=N,M[,decay[,W[,reset]]]: every N decode tokens swap up to M cached experts for hotter
    // uncached ones. Score = W * prior uses/token + session uses (decayed by `decay` per step); an expert is admitted
    // if its score beats the evicted one's by 25% + 0.5. The post kernel counts uses in dcache_hist (device [24][128]).
    // reset: the session counts restart at every generate call (the selection returns to the prior's).
    dcache_adapt_n: u32 = 0,
    dcache_adapt_m: u32 = 0,
    dcache_adapt_decay: f32 = 0.9,
    dcache_adapt_w: f32 = 4.0,
    dcache_adapt_reset: bool = false,
    // SQUID_DECODE_CACHE_PCIE=h: on a cache visit with at most h routed experts cached, the GPU also computes the first
    // uncached one from the host bank over PCIe (-1: never).
    dcache_pcie_h: i32 = -1,
    dcache_hist: ?[*]u32 = null,
    dcache_hist_last: []u32 = &.{},
    dcache_prior: []f32 = &.{}, // uses per token
    dcache_sess: []f32 = &.{},
    dcache_cmap_h: []i32 = &.{},
    dcache_es_h: []f32 = &.{}, // [2][n]
    dcache_les: []f32 = &.{}, // [2][24][128]: expert scales of the candidate layers (w13, w2)
    dcache_sel0: []u16 = &.{}, // the prior's selection (for reset)
    dcache_swaps: u64 = 0,
    dcache_adapt_steps: u64 = 0,
    cpu_moe_sh_host: ?*anyopaque = null,
    cpu_moe_sh_dev: ?*anyopaque = null,
    cpu_moe_ctr: ?[*]u32 = null,
    h_cpu_moe_err: ?*u32 = null,

    // SQUID_ROUTE_TRACE=path: record every B = 1 decode token's top-8 expert ids per visit ([token][48][8] i32,
    // mapped host memory) and write them to `path` at exit (prefixed by the u32 token count).
    trace_host: ?*anyopaque = null,
    trace_dev: ?*anyopaque = null,
    trace_ctr: ?[*]u32 = null,
    // Teacher-forced scoring (SQUID_SCORE_FORCE / SQUID_SCORE_OUT), see init_score.
    score_force: []i32 = &.{},
    score_rec: []f32 = &.{},
    score_logits: []f32 = &.{},
    score_len: usize = 0,
    score_n: usize = 0,

    // Cached CUDA Graphs
    b1_graph_exec: ?*anyopaque = null,
    spec_graph_exec: [constants.mtp_draft_count_max + 1]?*anyopaque = @splat(null),
    draft_graph_exec: ?*anyopaque = null,
    verify_b8_graph_exec: ?*anyopaque = null,
    adaptive_graph: ?*anyopaque = null,
    adaptive_graph_threshold: f32 = -1.0,
    spec_threshold: f32 = 0.80,
    // Spec verify on the decode cache: one CPU request per visit for all the pass's tokens (SQUID_SPEC_MULTI=0: one
    // request per token, spec P1).
    spec_multi: bool = true,
    // SQUID_SPEC_ADAPT (default on): --mtp 7 on the CPU + GPU path drafts 7 with confidences and verifies width
    // 2 / 4 / 8 by the run of drafts with confidence >= spec_threshold (the VRAM path's adaptive graph); 0: fixed k.
    spec_cpu_adapt: bool = true,
    spec_mtk: bool = true, // SQUID_SPEC_MTK: the GPU slots of a MULTI verify visit as one n-token pass (0: per token)
    // SQUID_PREFILL_CPU_MAX (CPU + GPU experts with the decode cache): the passes of <= 8 tokens that end a prompt run on
    // the decode path (prefill_tail_cpu), and a remainder of at most this many tokens skips the batched chunk for them:
    // ~75 ms per 8 tokens there vs ~1.1 s + ~3.4 ms per token for a chunk, which streams every host expert once (even
    // at ~170 on the RTX 4060 Laptop). 32 keeps upstream's chunk split; 0 = off (upstream: the passes read the GPU
    // banks, streaming their host experts over PCIe).
    prefill_cpu_max: u32 = 160,
    use_prompt_lookup: bool = true,
    prefill_b8_graph_exec: [2]?*anyopaque = .{ null, null },

    // Pinned host readback/upload buffers (zero-malloc decode loop)
    h_accepted: ?[*]i32 = null,
    h_num_accepted: ?*i32 = null,
    h_chosen_width: ?*i32 = null,
    h_lookup_drafts: ?[*]i32 = null,

    // Multi-checkpoint host-RAM prefix KV cache (zero extra VRAM!)
    prefix_cache: PrefixCache = .{},
    prompt_lookup: PromptLookupIndex = .{},

    // Per-visit KV caches and sconv rings
    kv_cap: [constants.visit_count]i32 = @splat(0),
    k_cache: [constants.visit_count]?*anyopaque = @splat(null),
    v_cache: [constants.visit_count]?*anyopaque = @splat(null),
    k_scale: [constants.visit_count]?*anyopaque = @splat(null),
    v_scale: [constants.visit_count]?*anyopaque = @splat(null),
    k_ring: [constants.visit_count][*]f32 = undefined,
    v_ring: [constants.visit_count][*]f32 = undefined,
    attn_ring: [constants.visit_count][*]f32 = undefined,
    mlp_ring: [constants.visit_count][*]f32 = undefined,

    // DSpark KV caches and f_ring
    ds_kv_cap: [constants.mtp_layer_count]i32 = .{ 0, 0, 0 },
    ds_ring_sink: i32 = 0,
    ds_k_cache: [constants.mtp_layer_count]?*anyopaque = .{ null, null, null },
    ds_v_cache: [constants.mtp_layer_count]?*anyopaque = .{ null, null, null },
    ds_k_scale: [constants.mtp_layer_count]?*anyopaque = .{ null, null, null },
    ds_v_scale: [constants.mtp_layer_count]?*anyopaque = .{ null, null, null },
    ds_f_ring: ?[*]f32 = null,

    // BasinKV bounded-VRAM sparse bulk KV (8 global visits, Quest INT8 + pinned NHD Q4 host cold tier)
    basin_enabled: bool = false,
    basin_cfg: BasinKVConfig = .{},
    basin_m_blks: u32 = 0,
    basin_sealed_blks: u32 = 0,
    basin_visit_to_g: [constants.visit_count]i8 = @splat(-1),
    basin_g_to_visit: [basin_global_visit_count]u32 = @splat(0),
    basin_stream: ?*anyopaque = null,
    basin_fork_ev: ?*anyopaque = null,
    basin_join_ev: ?*anyopaque = null,
    basin_hot_k: [basin_global_visit_count]?*anyopaque = @splat(null),
    basin_hot_v: [basin_global_visit_count]?*anyopaque = @splat(null),
    basin_hot_ks: [basin_global_visit_count]?*anyopaque = @splat(null),
    basin_hot_vs: [basin_global_visit_count]?*anyopaque = @splat(null),
    basin_idx_kmin: [basin_global_visit_count][*]i8 = undefined,
    basin_idx_kmax: [basin_global_visit_count][*]i8 = undefined,
    basin_idx_smin: [basin_global_visit_count][*]f32 = undefined,
    basin_idx_smax: [basin_global_visit_count][*]f32 = undefined,
    basin_g2c: [basin_global_visit_count][*]i32 = undefined,
    basin_c2g: [basin_global_visit_count][*]i32 = undefined,
    basin_lrs: [basin_global_visit_count][*]i32 = undefined,
    basin_admit_src: [basin_global_visit_count][*]i32 = undefined,
    basin_admit_dst: [basin_global_visit_count][*]i32 = undefined,
    basin_step_h: [basin_global_visit_count][*]i32 = undefined,
    basin_q_snap: [basin_global_visit_count][*]f32 = undefined,
    basin_scores: [*]f32 = undefined,
    basin_host_base_h: ?*anyopaque = null,
    basin_host_base_d: ?*anyopaque = null,
    basin_host_k_h: [basin_global_visit_count][*]u8 = undefined,
    basin_host_v_h: [basin_global_visit_count][*]u8 = undefined,
    basin_host_ks_h: [basin_global_visit_count][*]u8 = undefined,
    basin_host_vs_h: [basin_global_visit_count][*]u8 = undefined,
    basin_host_k_d: [basin_global_visit_count]?*anyopaque = @splat(null),
    basin_host_v_d: [basin_global_visit_count]?*anyopaque = @splat(null),
    basin_host_ks_d: [basin_global_visit_count]?*anyopaque = @splat(null),
    basin_host_vs_d: [basin_global_visit_count]?*anyopaque = @splat(null),

    // Activation scratch arena (sized for B = mtp_block_size_max = 8)
    split_buf: [*]f32 = undefined,
    d_pos: *i32 = undefined,
    d_tokens: [*]i32 = undefined,
    d_next_tokens: [*]i32 = undefined,
    d_anchor: *i32 = undefined,
    d_drafts: [*]i32 = undefined,
    d_draft_conf: [*]f32 = undefined,
    d_chosen_width: *i32 = undefined,
    d_accepted: [*]i32 = undefined,
    d_num_acc: *i32 = undefined,

    hidden: [*]f32 = undefined,
    prelude: [*]f32 = undefined,
    partial: [*]f32 = undefined,
    blocks: [*]f32 = undefined,
    saved: [*]f32 = undefined,
    prior_last: [*]f32 = undefined,
    attn_in: [3][*]f32 = undefined,
    attn_in_h: [3]*anyopaque = undefined,

    qrgs: [*]f32 = undefined,
    k_proj: [*]f32 = undefined,
    v_proj: [*]f32 = undefined,
    attn_gated: [*]f32 = undefined,
    attn_gated_h: *anyopaque = undefined,
    o_proj: [*]f32 = undefined,
    residual: [*]f32 = undefined,
    mlp_in: [*]f32 = undefined,
    mlp_normed: [*]f32 = undefined,
    mlp_normed_h: *anyopaque = undefined,
    ctrl_msg: [*]f32 = undefined,
    ctrl_cat: [*]f32 = undefined,
    ctrl_d: [*]f32 = undefined,
    router_logits: [*]f32 = undefined,
    route_ids: [*]i32 = undefined,
    route_ctr: ?[*]u32 = null, // device [16]: last-block counter of the fused B = 1 router (SQUID_ROUTE_FUSED)
    route_fused: bool = false,
    oproj_post_fused: bool = false,
    route_w: [*]f32 = undefined,
    exp_groups: *anyopaque = undefined,
    moe_act_h: *anyopaque = undefined,
    moe_down: [*]f32 = undefined,
    moe_slot_out: [*]f32 = undefined,
    taps: [*]f32 = undefined,
    ds_mix: [*]f32 = undefined,
    ds_kv: [*]f32 = undefined,
    ds_ws: [*]f32 = undefined,
    lm_blk_val: [*]f32 = undefined,
    lm_blk_idx: [*]i32 = undefined,
    lm_logits: [*]f32 = undefined,
    d_sample_cfg: *cuda.CSampleConfig = undefined,
    sample_params: SampleParams = .{},

    // Fast batched prefill scratch (B <= 256, ~119 MiB total inside same VRAMArena)
    p_tokens: [*]i32 = undefined,
    p_pos_vec: [*]i32 = undefined,
    p_hidden: [*]f32 = undefined,
    // Images in the prompt (vision.zig): the server sets `images` for one request; `img_rows` are the embeddings of
    // those the prefill reaches (null for images inside a reused prefix), written over their placeholders' rows
    // after the token embedding. The encoder runs in the prefill buffers before the prefill.
    vision: ?*vision_mod.Vision = null,
    images: []const vision_mod.ImageRef = &.{},
    img_rows: [vision_mod.images_per_request_max]?[*]const f32 = @splat(null),
    img_inject_pos: i64 = -1, // B <= 8 forward: prompt index of row 0 when the batch holds image rows
    session_images: [vision_mod.images_per_request_max]vision_mod.SessionImage = undefined,
    session_image_count: u32 = 0,
    p_prelude: [*]f32 = undefined,
    p_partial: [*]f32 = undefined,
    p_blocks: [*]f32 = undefined,
    p_saved: [*]f32 = undefined,
    p_prior_last: [*]f32 = undefined,
    p_attn_in: [3][*]f32 = undefined,
    p_attn_in_h: [3]*anyopaque = undefined,
    p_qrgs: [*]f32 = undefined,
    p_k_proj: [*]f32 = undefined,
    p_v_proj: [*]f32 = undefined,
    p_attn_gated_h: *anyopaque = undefined,
    p_o_proj: [*]f32 = undefined,
    p_residual: [*]f32 = undefined,
    p_mlp_in: [*]f32 = undefined,
    p_mlp_normed: [*]f32 = undefined,
    p_mlp_normed_h: *anyopaque = undefined,
    p_router_logits: [*]f32 = undefined,
    p_route_ids: [*]i32 = undefined,
    p_route_w: [*]f32 = undefined,
    p_exp_offsets: [*]i32 = undefined,
    p_sorted_tok: [*]i32 = undefined,
    p_sorted_slot: [*]i32 = undefined,
    p_sorted_w: [*]f32 = undefined,
    p_moe_act_h: *anyopaque = undefined,
    p_moe_slot_out: [*]f32 = undefined,
    p_taps: [*]f32 = undefined,
    p_w_f16: *anyopaque = undefined,
    p_ctrl_msg: [*]f32 = undefined,
    p_ctrl_cat_h: *anyopaque = undefined,
    p_ctrl_d: [*]f32 = undefined,
    p_ctrl_d_h: *anyopaque = undefined,
    p_ctrl_f: [*]f32 = undefined,
    p_ctrl_g: [*]f32 = undefined,

    pub fn init(
        self: *Engine,
        weights: *const weights_mod.ModelWeights,
        context_tokens_max: u32,
        use_graphs: bool,
        kv_format: constants.KVFormat,
    ) void {
        tiger.assert(context_tokens_max >= 64);
        tiger.assert(self.arena.base_ptr == null);

        self.weights = weights;
        self.context_tokens_max = context_tokens_max;
        self.use_graphs = use_graphs;
        self.kv_format = kv_format;
        self.local_kv_format = local_kv_format_env();
        if (self.local_kv_format != .bf16) tiger.print_stdout("[kv] sliding-window visits: {s} KV (SQUID_LOCAL_KV)\n", .{self.local_kv_format.name()});
        self.basin_cfg = basin_kv_config_env();
        self.basin_enabled = self.basin_cfg.enabled and (kv_format == .q4 or kv_format == .wht_q4);
        if (self.basin_enabled) {
            self.kv_format = .q4; // BasinKV uses unrotated Q4 host/hot slabs + Quest INT8
            self.basin_m_blks = (context_tokens_max + basin_block_tokens - 1) / basin_block_tokens;
        }
        self.schedule = constants.build_visit_schedule();
        self.prefill_cap = prefill_chunk_tokens();

        tiger.assert_cuda(cuda.squid_cuda_stream_create(&self.stream));
        tiger.assert_cuda(cuda.squid_cuda_stream_create(&self.aux_stream));
        tiger.assert_cuda(cuda.squid_cuda_event_create(&self.fork_event, 1));
        tiger.assert_cuda(cuda.squid_cuda_event_create(&self.join_event, 1));
        tiger.assert_cuda(cuda.squid_cuda_event_create(&self.done_event, 1));
        if (self.basin_enabled) {
            tiger.assert_cuda(cuda.squid_cuda_stream_create(&self.basin_stream));
            tiger.assert_cuda(cuda.squid_cuda_event_create(&self.basin_fork_ev, 1));
            tiger.assert_cuda(cuda.squid_cuda_event_create(&self.basin_join_ev, 1));
        }

        const expert_groups_bytes: u64 = cuda.squid_sizeof_expert_groups();
        tiger.assert(expert_groups_bytes > 0);
        const has_dspark: bool = (weights.dspark.loaded != 0);

        // Pass 1: compute exact aligned runtime VRAM requirement -> 1 single cudaMalloc!
        const runtime_bytes: u64 = compute_runtime_vram_bytes(
            &self.schedule,
            context_tokens_max,
            self.kv_format,
            has_dspark,
            expert_groups_bytes,
            self.prefill_cap,
        );
        self.arena = vram_arena.VRAMArena.init(runtime_bytes);

        // Pass 2: carve every runtime buffer from the single contiguous VRAMArena
        var g_idx: usize = 0;
        var vi: u32 = 0;
        while (vi < constants.visit_count) : (vi += 1) {
            const is_glob: bool = self.schedule[vi].is_global;
            const cap: u32 = if (is_glob)
                (if (self.basin_enabled) basin_tail_cap else context_tokens_max)
            else
                (constants.swa_window_tokens + prefill_local_attn_sub);
            const vfmt: constants.KVFormat = if (is_glob) self.kv_format else self.local_kv_format;
            self.kv_cap[vi] = @intCast(cap);
            self.alloc_kv_pair(cap, vfmt, &self.k_cache[vi], &self.v_cache[vi], &self.k_scale[vi], &self.v_scale[vi]);
            if (is_glob) {
                self.basin_visit_to_g[vi] = @intCast(g_idx);
                self.basin_g_to_visit[g_idx] = vi;
                g_idx += 1;
            }
            self.k_ring[vi] = self.arena.alloc_many(f32, constants.sconv_ring_slots * constants.kv_dim);
            self.v_ring[vi] = self.arena.alloc_many(f32, constants.sconv_ring_slots * constants.kv_dim);
            self.attn_ring[vi] = self.arena.alloc_many(f32, constants.sconv_ring_slots * constants.hidden_dim);
            self.mlp_ring[vi] = self.arena.alloc_many(f32, constants.sconv_ring_slots * constants.hidden_dim);
        }
        tiger.assert(g_idx == basin_global_visit_count);

        if (self.basin_enabled) {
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
            const admit_elems: u64 = n_kv * basin_c_stride;
            const q_snap_elems: u64 = @as(u64, constants.mtp_block_size_max) * constants.query_dim;

            self.basin_scores = self.arena.alloc_many(f32, idx_s_elems);
            var gi: usize = 0;
            while (gi < basin_global_visit_count) : (gi += 1) {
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
            const total_host: u64 = per_visit_host * basin_global_visit_count;
            var h_raw: ?*anyopaque = null;
            var d_raw: ?*anyopaque = null;
            tiger.assert_cuda(cuda.squid_cuda_malloc_host_pinned(&h_raw, @intCast(total_host), 1));
            tiger.assert_cuda(cuda.squid_cuda_host_get_device_pointer(&d_raw, h_raw.?));
            self.basin_host_base_h = h_raw;
            self.basin_host_base_d = d_raw;
            const h_base: usize = @intFromPtr(h_raw.?);
            const d_base: usize = @intFromPtr(d_raw.?);
            gi = 0;
            while (gi < basin_global_visit_count) : (gi += 1) {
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
            const basin_vram_mib: f64 = @as(f64, @floatFromInt(compute_basin_vram_bytes(context_tokens_max, self.basin_cfg))) / (1024.0 * 1024.0);
            tiger.print_stdout(
                "[basin] Sparse bulk KV ON: W={d} tok ({d} blks), C={d}, Quest INT8 alpha={d:.2}, cofetch={d} | GPU={d:.1} MiB + tail={d} tok | pinned host={d:.2} GiB\n",
                .{ self.basin_cfg.resident_tokens, self.basin_cfg.w_blks, self.basin_cfg.cap_c, self.basin_cfg.alpha, self.basin_cfg.cofetch, basin_vram_mib, basin_tail_cap, host_gib },
            );
        }

        if (has_dspark) {
            const ds_glob = dspark_global_kv_spec(context_tokens_max);
            self.ds_ring_sink = @intCast(ds_glob.sink);
            var ml: u32 = 0;
            while (ml < constants.mtp_layer_count) : (ml += 1) {
                const is_loc: bool = constants.is_mtp_local_layer(ml);
                const cap: u32 = if (is_loc)
                    (constants.swa_window_tokens + constants.mtp_block_size_max)
                else
                    ds_glob.cap;
                const lfmt: constants.KVFormat = if (is_loc) .bf16 else kv_format;
                self.ds_kv_cap[ml] = @intCast(cap);
                self.alloc_kv_pair(cap, lfmt, &self.ds_k_cache[ml], &self.ds_v_cache[ml], &self.ds_k_scale[ml], &self.ds_v_scale[ml]);
            }
            if (ds_glob.sink > 0) {
                const full_cap: u32 = if (context_tokens_max > 524_288) 65_536 else context_tokens_max;
                const saved_bytes: u64 = constants.kv_cache_pair_vram_bytes(full_cap, kv_format) -
                    constants.kv_cache_pair_vram_bytes(ds_glob.cap, kv_format);
                const saved_mib: f64 = @as(f64, @floatFromInt(saved_bytes)) / (1024.0 * 1024.0);
                tiger.print_stdout(
                    "[dspark] DraftRing global KV cap={d} (sink={d} + window={d} + guard={d}, saved {d:.1} MiB VRAM)\n",
                    .{ ds_glob.cap, ds_glob.sink, ds_glob.cap - ds_glob.sink - constants.mtp_block_size_max, constants.mtp_block_size_max, saved_mib },
                );
            }
            self.ds_f_ring = self.arena.alloc_many(f32, constants.sconv_ring_slots * constants.hidden_dim);
        }

        self.split_buf = self.arena.alloc_many(f32, constants.split_buffer_floats);

        const b_max: u64 = constants.mtp_block_size_max;
        self.d_pos = self.arena.alloc_one(i32);
        self.d_tokens = self.arena.alloc_many(i32, b_max);
        self.d_next_tokens = self.arena.alloc_many(i32, b_max);
        self.d_anchor = self.arena.alloc_one(i32);
        self.d_drafts = self.arena.alloc_many(i32, constants.mtp_draft_count_max);
        self.d_draft_conf = self.arena.alloc_many(f32, constants.mtp_draft_count_max);
        self.d_chosen_width = self.arena.alloc_one(i32);
        self.d_accepted = self.arena.alloc_many(i32, b_max);
        self.d_num_acc = self.arena.alloc_one(i32);

        var h_acc_raw: ?*anyopaque = null;
        tiger.assert_cuda(cuda.squid_cuda_malloc_host_pinned(&h_acc_raw, @intCast(b_max * @sizeOf(i32)), 0));
        self.h_accepted = @ptrCast(@alignCast(h_acc_raw.?));

        var h_nacc_raw: ?*anyopaque = null;
        tiger.assert_cuda(cuda.squid_cuda_malloc_host_pinned(&h_nacc_raw, @sizeOf(i32), 0));
        self.h_num_accepted = @ptrCast(@alignCast(h_nacc_raw.?));

        var h_cw_raw: ?*anyopaque = null;
        tiger.assert_cuda(cuda.squid_cuda_malloc_host_pinned(&h_cw_raw, @sizeOf(i32), 0));
        self.h_chosen_width = @ptrCast(@alignCast(h_cw_raw.?));
        var h_ld_raw: ?*anyopaque = null;
        tiger.assert_cuda(cuda.squid_cuda_malloc_host_pinned(&h_ld_raw, constants.mtp_draft_count_max * @sizeOf(i32), 0));
        self.h_lookup_drafts = @ptrCast(@alignCast(h_ld_raw.?));

        self.hidden = self.arena.alloc_many(f32, b_max * constants.hidden_dim);
        self.prelude = self.arena.alloc_many(f32, b_max * constants.hidden_dim);
        self.partial = self.arena.alloc_many(f32, b_max * constants.hidden_dim);
        self.blocks = self.arena.alloc_many(f32, b_max * 4 * constants.hidden_dim);
        self.saved = self.arena.alloc_many(f32, b_max * constants.hidden_dim);
        self.prior_last = self.arena.alloc_many(f32, b_max * constants.hidden_dim);

        var s_idx: u32 = 0;
        while (s_idx < 3) : (s_idx += 1) {
            self.attn_in[s_idx] = self.arena.alloc_many(f32, b_max * constants.hidden_dim);
            self.attn_in_h[s_idx] = self.arena.alloc_raw(b_max * constants.hidden_dim * 2);
        }

        self.qrgs = self.arena.alloc_many(f32, b_max * constants.qrgs_out_dim);
        self.k_proj = self.arena.alloc_many(f32, b_max * constants.kv_dim);
        self.v_proj = self.arena.alloc_many(f32, b_max * constants.kv_dim);
        self.attn_gated = self.arena.alloc_many(f32, b_max * constants.query_dim);
        self.attn_gated_h = self.arena.alloc_raw(b_max * constants.query_dim * 2);
        self.o_proj = self.arena.alloc_many(f32, b_max * constants.hidden_dim);
        self.residual = self.arena.alloc_many(f32, b_max * constants.hidden_dim);
        self.mlp_in = self.arena.alloc_many(f32, b_max * constants.hidden_dim);
        self.mlp_normed = self.arena.alloc_many(f32, b_max * constants.hidden_dim);
        self.mlp_normed_h = self.arena.alloc_raw(b_max * constants.hidden_dim * 2);
        self.ctrl_msg = self.arena.alloc_many(f32, 3 * b_max * constants.hidden_dim);
        self.ctrl_cat = self.arena.alloc_many(f32, 3 * b_max * 2 * constants.hidden_dim);
        self.ctrl_d = self.arena.alloc_many(f32, 3 * b_max * constants.gate_rank);
        self.router_logits = self.arena.alloc_many(f32, b_max * constants.expert_count);
        self.route_ids = self.arena.alloc_many(i32, b_max * constants.top_k_experts);
        self.route_w = self.arena.alloc_many(f32, b_max * constants.top_k_experts);
        self.route_ctr = self.arena.alloc_many(u32, 16);
        {
            const zeros: [16]u32 = @splat(0);
            tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d(@ptrCast(self.route_ctr.?), @ptrCast(&zeros), @sizeOf(@TypeOf(zeros))));
        }
        self.route_fused = if (tiger.getenv("SQUID_ROUTE_FUSED")) |v| v[0] != '0' else true;
        self.spec_multi = if (tiger.getenv("SQUID_SPEC_MULTI")) |v| v[0] != '0' else true;
        self.spec_mtk = if (tiger.getenv("SQUID_SPEC_MTK")) |v| v[0] != '0' else true;
        self.spec_cpu_adapt = if (tiger.getenv("SQUID_SPEC_ADAPT")) |v| v[0] != '0' else true;
        if (tiger.getenv("SQUID_PREFILL_CPU_MAX")) |v| self.prefill_cpu_max = std.fmt.parseInt(u32, std.mem.span(v), 10) catch self.prefill_cpu_max;
        self.oproj_post_fused = if (tiger.getenv("SQUID_OPROJ_POST_FUSED")) |v| v[0] != '0' else true;
        self.exp_groups = self.arena.alloc_raw(expert_groups_bytes);
        self.moe_act_h = self.arena.alloc_raw(b_max * constants.top_k_experts * constants.intermediate_dim * 2);
        self.moe_down = self.arena.alloc_many(f32, b_max * constants.hidden_dim);
        self.moe_slot_out = self.arena.alloc_many(f32, b_max * constants.top_k_experts * constants.hidden_dim);
        self.taps = self.arena.alloc_many(f32, 4 * b_max * constants.hidden_dim);
        self.ds_mix = self.arena.alloc_many(f32, 3 * b_max * constants.hidden_dim);
        self.ds_kv = self.arena.alloc_many(f32, b_max * 2 * constants.kv_dim);
        self.ds_ws = if (has_dspark) self.arena.alloc_many(f32, constants.dspark_workspace_floats) else self.split_buf;
        self.lm_blk_val = self.arena.alloc_many(f32, b_max * 1024);
        self.lm_blk_idx = self.arena.alloc_many(i32, b_max * 1024);
        // Alias lm_logits inside split_buf (non-overlapping: split_buf only live in attention, lm_logits only in lm_head/sample).
        comptime tiger.assert(constants.mtp_block_size_max * constants.vocab_unpadded_count <= constants.split_buffer_floats);
        self.lm_logits = self.split_buf;
        self.d_sample_cfg = self.arena.alloc_one(cuda.CSampleConfig);
        const zero_cfg: cuda.CSampleConfig = .{};
        tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.d_sample_cfg), @ptrCast(&zero_cfg), @sizeOf(cuda.CSampleConfig), self.stream));

        // Fast batched prefill arena (B <= prefill_cap)
        const pb: u64 = self.prefill_cap;
        const pa = constants.vram_alignment_bytes;
        self.p_tokens = self.arena.alloc_many(i32, pb);
        self.p_pos_vec = self.arena.alloc_many(i32, prefill_sub_chunks_max);
        self.p_hidden = self.arena.alloc_many(f32, pb * constants.hidden_dim);
        self.p_prelude = self.arena.alloc_many(f32, pb * constants.hidden_dim);
        self.p_partial = self.arena.alloc_many(f32, pb * constants.hidden_dim);
        self.p_blocks = self.arena.alloc_many(f32, pb * 4 * constants.hidden_dim);
        self.p_saved = self.arena.alloc_many(f32, pb * constants.hidden_dim);
        self.p_prior_last = self.arena.alloc_many(f32, pb * constants.hidden_dim);
        self.p_residual = self.arena.alloc_many(f32, pb * constants.hidden_dim);
        self.p_route_ids = self.arena.alloc_many(i32, pb * constants.top_k_experts);
        self.p_route_w = self.arena.alloc_many(f32, pb * constants.top_k_experts);
        self.p_exp_offsets = self.arena.alloc_many(i32, 1024);
        self.p_sorted_tok = self.arena.alloc_many(i32, pb * constants.top_k_experts);
        self.p_sorted_slot = self.arena.alloc_many(i32, pb * constants.top_k_experts);
        self.p_sorted_w = self.arena.alloc_many(f32, pb * constants.top_k_experts);
        // Alias p_w_f16 (only used by cuBLAS GEMMs: ctrl/qkv/sconv/o/router) inside p_moe_act_h (only live moe_gate_up -> moe_down).
        const moe_act_bytes: u64 = @max(
            pb * constants.top_k_experts * constants.intermediate_dim * 2,
            @as(u64, constants.qrgs_out_dim) * constants.hidden_dim * 2,
        );
        self.p_moe_act_h = self.arena.alloc_raw(moe_act_bytes);
        self.p_w_f16 = self.p_moe_act_h;
        // Alias disjoint prefill visit-stage buffers inside p_moe_slot_out (only live moe_down -> next visit sconv_post_res).
        const slot_out_bytes: u64 = pb * constants.top_k_experts * constants.hidden_dim * 4;
        self.p_moe_slot_out = self.arena.alloc_many(f32, pb * constants.top_k_experts * constants.hidden_dim);
        {
            const base: usize = @intFromPtr(self.p_moe_slot_out);
            const h_f32: u64 = tiger.align_up_u64(pb * constants.hidden_dim * 4, pa);
            const h_f16: u64 = tiger.align_up_u64(pb * constants.hidden_dim * 2, pa);
            const cd_f32: u64 = tiger.align_up_u64(pb * constants.gate_rank * 4, pa);
            const cd_f16: u64 = tiger.align_up_u64(pb * constants.gate_rank * 2, pa);
            // Stage A (depth_norm + ctrl): p_ctrl_msg, p_ctrl_f/cat_h (disjoint in controller_one), p_ctrl_g, p_attn_in[0..2], p_attn_in_h[0..2], p_ctrl_d, p_ctrl_d_h
            var off: u64 = 0;
            self.p_ctrl_msg = @ptrFromInt(base + @as(usize, @intCast(off)));
            off += h_f32;
            self.p_ctrl_f = @ptrFromInt(base + @as(usize, @intCast(off)));
            self.p_ctrl_cat_h = @ptrFromInt(base + @as(usize, @intCast(off)));
            off += h_f32;
            self.p_ctrl_g = @ptrFromInt(base + @as(usize, @intCast(off)));
            off += h_f32;
            const ai0_off: u64 = off;
            s_idx = 0;
            while (s_idx < 3) : (s_idx += 1) {
                self.p_attn_in[s_idx] = @ptrFromInt(base + @as(usize, @intCast(off)));
                off += h_f32;
            }
            const aih0_off: u64 = off;
            s_idx = 0;
            while (s_idx < 3) : (s_idx += 1) {
                self.p_attn_in_h[s_idx] = @ptrFromInt(base + @as(usize, @intCast(off)));
                off += h_f16;
            }
            const cd_off: u64 = off;
            self.p_ctrl_d = @ptrFromInt(base + @as(usize, @intCast(off)));
            off += cd_f32;
            self.p_ctrl_d_h = @ptrFromInt(base + @as(usize, @intCast(off)));
            off += cd_f16;
            tiger.assert(off <= slot_out_bytes);

            // Stage B (qkv + sconv + attn + o_proj): lives below aih0_off so p_attn_in_h[0..2] and p_ctrl_d stay intact!
            var off_b: u64 = 0;
            self.p_qrgs = @ptrFromInt(base + @as(usize, @intCast(off_b)));
            off_b += tiger.align_up_u64(pb * constants.qrgs_out_dim * 4, pa);
            self.p_k_proj = @ptrFromInt(base + @as(usize, @intCast(off_b)));
            off_b += tiger.align_up_u64(pb * constants.kv_dim * 4, pa);
            self.p_v_proj = @ptrFromInt(base + @as(usize, @intCast(off_b)));
            off_b += tiger.align_up_u64(pb * constants.kv_dim * 4, pa);
            self.p_attn_gated_h = @ptrFromInt(base + @as(usize, @intCast(off_b)));
            off_b += tiger.align_up_u64(pb * constants.query_dim * 2, pa);
            self.p_o_proj = @ptrFromInt(base + @as(usize, @intCast(off_b)));
            off_b += h_f32;
            tiger.assert(off_b <= aih0_off);

            // Stage C (mlp_depth_norm + mlp_ctrl + router + moe_gate_up): lives in [ai0_off .. cd_off), disjoint from p_ctrl_*!
            // p_mlp_in aliases p_attn_in[2] (for !is_global & use_prior, cs=0,1 write attn_in[0,1] leaving attn_in[2] intact,
            // and cs=2 runs in-place; for Stage C, attn_in[2] is dead and disjoint from p_mlp_normed/h & p_router_logits).
            self.p_mlp_in = self.p_attn_in[2];
            self.p_mlp_normed = @ptrFromInt(base + @as(usize, @intCast(ai0_off)));
            self.p_mlp_normed_h = @ptrFromInt(base + @as(usize, @intCast(ai0_off + h_f32)));
            self.p_router_logits = @ptrFromInt(base + @as(usize, @intCast(ai0_off + h_f32 + h_f16)));
            const rl_bytes: u64 = tiger.align_up_u64(pb * constants.expert_count * 4, pa);
            tiger.assert(ai0_off + h_f32 + h_f16 + rl_bytes <= ai0_off + 2 * h_f32);
            tiger.assert(ai0_off + 3 * h_f32 <= cd_off);
        }
        if (has_dspark) {
            self.p_taps = self.arena.alloc_many(f32, 4 * pb * constants.hidden_dim);
        } else {
            self.p_taps = self.p_moe_slot_out; // unused when !has_dspark
        }

        // Paired TigerStyle invariant: Pass 1 == Pass 2!
        self.arena.assert_exact_fill();

        // Pre-initialize cuBLAS handle during startup so Chunk 0 prefill pays 0ms cold handle creation.
        cuda.squid_launch_prefill_warmup_cublas(self.stream);

        const rt_gib: f64 = @as(f64, @floatFromInt(self.arena.capacity_bytes)) / (1024.0 * 1024.0 * 1024.0);
        tiger.print_stdout(
            "[engine] Initialized max_ctx={d} | kv={s} | runtime VRAM={d:.2} GiB (1 arena, {d} slices) | graphs={s}\n",
            .{ context_tokens_max, self.kv_format.name(), rt_gib, self.arena.allocation_count, if (use_graphs) "on" else "off" },
        );
        self.reset();
        self.init_cpu_moe();
        self.init_decode_bank();
        self.init_decode_cache();
        self.init_route_trace();
        self.init_score();
        // Prefill expert stage (cuda/kernels_prefill.cu): VRAM slots the copy engine fills with host-bank experts.
        const stage_b: u64 = cuda.squid_prefill_stage_init();
        if (stage_b > 0) tiger.print_stdout("[stage] prefill expert GEMMs copy host-RAM experts through {d:.0} MiB of VRAM\n", .{@as(f64, @floatFromInt(stage_b)) / 1048576.0});
        if (tiger.getenv("SQUID_PREFILL_STAGE_LEND")) |v| self.stage_lend_on = v[0] != '0';
        if ((stage_b > 0 or weights.host_expert_banks != 0) and self.stage_lend_on and self.dcache_tail_pos.len > 0)
            tiger.print_stdout("[stage] prefill also borrows the decode cache's usable KV-tail slots (up to {d:.0} MiB)\n", .{@as(f64, @floatFromInt(self.dcache_tail_pe * self.dcache_tail_pos.len)) / 1048576.0});
    }

    fn init_decode_bank(self: *Engine) void {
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

    fn init_decode_cache(self: *Engine) void {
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
                n += self.dcache_demote_setup(&prior, @min(want, nc - nab), per_expert);
            }
            if (tiger.getenv("SQUID_DECODE_CACHE_HOLE_CHECK")) |cv| self.dcache_hole_check = cv[0] == '1';
        }
        self.dcache_tb = @intCast(n);
        if (tiger.getenv("SQUID_DECODE_CACHE_TAIL")) |v| {
            const want = std.fmt.parseInt(usize, std.mem.span(v), 10) catch 0;
            if (want > 0) {
                n += self.dcache_tail_layout(per_expert, @min(want, nc - n));
            }
            if (tiger.getenv("SQUID_DECODE_CACHE_TAIL_CHECK")) |cv| self.dcache_tail_check = cv[0] == '1';
        }
        self.dcache_set_slot_table();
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
            cmap[id] = self.dcache_enc(c);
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
        self.dcache_tail_on = self.dcache_tail_count(0);
        for (self.dcache_tb + self.dcache_tail_on..n) |c| {
            const id = self.dcache_sel[c];
            const k: usize = @as(usize, id >> 8) * ne + (id & 0xff);
            cmap[k] = -1;
            self.dcache_cmap_h[k] = -1;
            self.dcache_sel[c] = 0xffff;
        }
        self.dcache_apply_static(&cmap);
        self.dcache_apply_static(self.dcache_cmap_h);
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

    /// Device address of array k (w13 data, w13 scales, w2 data, w2 scales) of cache slot c.
    fn dcache_slot_ptr(self: *const Engine, k: usize, c: usize) [*]u8 {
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

    /// cmap / glist entry of cache slot c (MOE_BANK2_TAG in kernels_gemv.cu marks bank B).
    fn dcache_enc(self: *const Engine, c: usize) i32 {
        if (c >= self.dcache_nab) return @intCast((1 << 18) | (c - self.dcache_nab));
        return if (c < self.dcache_na) @intCast(c) else @intCast((1 << 17) | (c - self.dcache_na));
    }

    fn dcache_dec(self: *const Engine, v: i32) usize {
        const u: usize = @intCast(v);
        if (u & (1 << 18) != 0) return self.dcache_nab + (u & 0xffff);
        return if (u & (1 << 17) != 0) self.dcache_na + (u & 0xffff) else u;
    }

    fn ensure_decode_cache(self: *Engine) void {
        self.stage_lend_end();
        if (self.dcache_n == 0 or self.dcache_valid) return;
        self.dcache_fill_join(); // (none in flight in practice: restores and prefills follow a join)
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
                tiger.assert_cuda(cuda.squid_cuda_memcpy_default_async(@ptrCast(self.dcache_slot_ptr(k, c)), @ptrCast(src + e * sz), @intCast(sz), self.stream));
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
            self.dcache_fill_topup();
            tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.dcache_cmap.?), @ptrCast(self.dcache_cmap_h.ptr), self.dcache_cmap_h.len * @sizeOf(i32), self.stream));
        }
        tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));
        self.dcache_upload_ns += tiger.clock_monotonic_ns() - t0;
        self.dcache_uploads += 1;
        if (self.dcache_nh > 0) self.dcache_holes_dirty = true;
        self.dcache_valid = true;
    }

    /// Lazy upload: queue the 4 copies of listed upload i on dcache_copy_stream (skipped if its slot was switched off).
    fn dcache_fill_copy(self: *Engine, i: usize) void {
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
            tiger.assert_cuda(cuda.squid_cuda_memcpy_default_async(@ptrCast(self.dcache_slot_ptr(a, c)), @ptrCast(src + e * sz), @intCast(sz), self.dcache_copy_stream));
        }
    }

    /// Lazy upload: queue more chunks, at most lazy_inflight experts ahead of the switched-on ones. Called right
    /// after a token's graph launch (GPU busy, host idle) and when the fill starts.
    fn dcache_fill_topup(self: *Engine) void {
        while (self.dcache_pq < self.dcache_npend and self.dcache_pq - self.dcache_pc < lazy_inflight and
            self.dcache_fill_tail - self.dcache_fill_head < lazy_ring)
        {
            const end = @min(self.dcache_pq + lazy_chunk, self.dcache_npend);
            while (self.dcache_pq < end) : (self.dcache_pq += 1) self.dcache_fill_copy(self.dcache_pq);
            const r = self.dcache_fill_tail % lazy_ring;
            tiger.assert_cuda(cuda.squid_cuda_event_record(self.dcache_fill_evs[r], self.dcache_copy_stream));
            self.dcache_fill_end[r] = end;
            self.dcache_fill_tail += 1;
        }
    }

    /// Lazy upload: point the cmap at listed uploads [pc, end) (their copies are visible to later stream work).
    fn dcache_fill_commit(self: *Engine, end: usize) void {
        const ne = constants.expert_count;
        while (self.dcache_pc < end) : (self.dcache_pc += 1) {
            const pc = self.dcache_pend[self.dcache_pc];
            const k: usize = pc / 4096;
            const c: usize = pc % 4096;
            const id = self.dcache_sel[c];
            if (id == 0xffff or @as(usize, id >> 8) * ne + (id & 0xff) != k) continue; // slot switched off meanwhile
            self.dcache_cmap_h[k] = self.dcache_enc(c);
        }
    }

    fn dcache_fill_done(self: *Engine) void {
        self.dcache_npend = 0;
        self.dcache_pq = 0;
        self.dcache_pc = 0;
        self.dcache_fill_head = 0;
        self.dcache_fill_tail = 0;
    }

    /// Token boundary (stream idle): switch on the chunks that have landed.
    fn dcache_fill_poll(self: *Engine) void {
        if (self.dcache_npend == 0) return;
        var moved = false;
        while (self.dcache_fill_head < self.dcache_fill_tail) {
            const r = self.dcache_fill_head % lazy_ring;
            const q = cuda.squid_cuda_event_query(self.dcache_fill_evs[r]);
            if (q == 1) break;
            tiger.assert_cuda(q);
            self.dcache_fill_commit(self.dcache_fill_end[r]);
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
            self.dcache_fill_done();
        } else self.dcache_lazy_tokens += 1;
    }

    /// Anything that writes the slots on the stream (tail guard, end-of-request restores, the next prefill) must
    /// follow a fill in flight: queue the rest, make the stream wait for it (no host block), switch everything on.
    fn dcache_fill_join(self: *Engine) void {
        if (self.dcache_npend == 0) return;
        while (self.dcache_pq < self.dcache_npend) : (self.dcache_pq += 1) self.dcache_fill_copy(self.dcache_pq);
        tiger.assert_cuda(cuda.squid_cuda_event_record(self.dcache_fill_last, self.dcache_copy_stream));
        tiger.assert_cuda(cuda.squid_cuda_stream_wait_event(self.stream, self.dcache_fill_last));
        self.dcache_lazy_late += 1;
        self.dcache_fill_commit(self.dcache_npend);
        tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.dcache_cmap.?), @ptrCast(self.dcache_cmap_h.ptr), self.dcache_cmap_h.len * @sizeOf(i32), self.stream));
        self.dcache_fill_done();
    }

    /// Between decode tokens (stream idle): fold the post kernel's routing counts into the session scores and swap up
    /// to M cached experts for hotter uncached ones (copies queued on the decode stream, before the next token).
    fn adapt_decode_cache(self: *Engine) void {
        if (self.dcache_adapt_n == 0 or !self.dcache_valid) return;
        if (self.dcache_npend > 0) return; // lazy fill in flight: its experts look uncached; adapt after it lands
        const ne = constants.expert_count;
        const nn = constants.layer_count * ne;
        var hist: [constants.layer_count * constants.expert_count]u32 = undefined;
        tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h(@ptrCast(&hist), @ptrCast(self.dcache_hist.?), nn * @sizeOf(u32)));
        const W = self.dcache_adapt_w;
        // candidate ids: experts of the cache layers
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
            if (!(score[ad] > score[ev] * 1.25 + 0.5)) break;
            const c: usize = self.dcache_dec(self.dcache_cmap_h[ev]);
            self.dcache_cmap_h[ev] = -1;
            self.dcache_cmap_h[ad] = self.dcache_enc(c);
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
                tiger.assert_cuda(cuda.squid_cuda_memcpy_default_async(@ptrCast(self.dcache_slot_ptr(k, c)), @ptrCast(src + ae * sz), @intCast(sz), self.stream));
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
    /// `hi`: KV positions [0, hi) may hold live KV or be written before decode (prompt, cached session): tail slots
    /// that reach below hi + margin are switched off, the others usable again.
    fn reset_decode_cache_session(self: *Engine, hi: u32) void {
        self.stage_lend_end();
        if (self.dcache_n == 0) return;
        self.dcache_tail_guard(hi);
        const on = self.dcache_tail_count(hi);
        if (self.dcache_adapt_n == 0 or !self.dcache_adapt_reset) {
            if (on > self.dcache_tail_on) self.dcache_tail_refill(on);
            return;
        }
        self.dcache_reset_selection(on);
    }

    /// Reset mode: the prior's selection with `on` tail slots in use (cmap / es rebuilt and queued; the next
    /// ensure_decode_cache uploads whatever differs).
    fn dcache_reset_selection(self: *Engine, on: u32) void {
        const ne = constants.expert_count;
        @memset(self.dcache_sess, 0);
        @memcpy(self.dcache_sel, self.dcache_sel0);
        for (self.dcache_sel[self.dcache_tb + on ..]) |*x| x.* = 0xffff;
        self.dcache_tail_on = on;
        @memset(self.dcache_cmap_h, -1);
        self.dcache_apply_static(self.dcache_cmap_h);
        const n: usize = self.dcache_n;
        for (self.dcache_sel, 0..) |id, c| {
            if (id == 0xffff) continue;
            const k: usize = @as(usize, id >> 8) * ne + (id & 0xff);
            self.dcache_cmap_h[k] = self.dcache_enc(c);
            self.dcache_es_h[c] = self.dcache_les[k];
            self.dcache_es_h[n + c] = self.dcache_les[constants.layer_count * ne + k];
        }
        tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.dcache_cmap.?), @ptrCast(self.dcache_cmap_h.ptr), self.dcache_cmap_h.len * @sizeOf(i32), self.stream));
        tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.dcache_es.?), @ptrCast(self.dcache_es_h.ptr), 2 * n * @sizeOf(f32), self.stream));
        self.dcache_valid = false;
    }

    /// End of a request's decode (reset mode): copy the prior's experts back into the persistent slots (bank B, the
    /// live tail slots) that the adaptive cache swapped. The copies are queued on the stream without waiting: they run
    /// while the server answers, and the next request's work queues behind them, so its upload is bank A only (was
    /// bank A + every swapped persistent slot, ~+27 ms per request with 224 tail slots). The selection returns to
    /// the prior now, as the next request's reset would; bank A stays stale until ensure_decode_cache, which every
    /// decode path runs first (dcache_valid = false).
    fn dcache_restore_persistent(self: *Engine) void {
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
                tiger.assert_cuda(cuda.squid_cuda_memcpy_default_async(@ptrCast(self.dcache_slot_ptr(k, c)), @ptrCast(src + e * sz), @intCast(sz), self.stream));
            }
            queued = true;
        }
        // The device cmap / es must stop pointing at the restored slots' previous experts. The tail slots in use stay
        // as they are: only the next request's reset knows which KV positions it keeps (a shielded side request
        // keeps the session's, above its own position).
        if (queued) self.dcache_reset_selection(self.dcache_tail_on);
    }

    /// Tail slots: whole experts (w13 data, w13 scales, w2 data, w2 scales back to back) at the ends of the global K / V
    /// data arrays, ordered by the first KV position each covers, highest first. Also loads the kernels' slot table.
    /// Returns the slot count (<= want).
    fn dcache_tail_layout(self: *Engine, per_expert: u64, want: usize) usize {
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
        // Prefill chunks end at the prompt end (prefill_range / prefill_final_range clip them); B <= 8 forward passes and
        // decode steps write and read at most a block past the current position.
        self.dcache_tail_margin = 64;
        self.dcache_tail_pe = per_expert;
        return nt;
    }

    /// The kernels' pointer-table slots (MOE_TAIL_TAG | t): the holes [0, nh), then the KV tails.
    fn dcache_set_slot_table(self: *Engine) void {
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
    /// them to pinned host RAM, hands them to the CPU worker and records their VRAM regions as hole slots. Returns the
    /// hole count.
    fn dcache_demote_setup(self: *Engine, prior: *const [constants.layer_count * constants.expert_count]u32, want: usize, per_expert: u64) usize {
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

    /// cmap rows of the layers with demoted experts (static): resident expert e -> MOE_HOST_TAG | e (the layer's own
    /// VRAM bank), demoted -> -1 (CPU).
    fn dcache_apply_static(self: *const Engine, cm: []i32) void {
        if (self.dcache_demote_layers == 0) return;
        const ne = constants.expert_count;
        var l: u32 = 0;
        while (l < constants.layer_count) : (l += 1) {
            if ((self.dcache_demote_layers >> @intCast(l)) & 1 == 0) continue;
            for (0..ne) |e| {
                const dem = (self.dcache_demoted[l] >> @intCast(e)) & 1 == 1;
                cm[l * ne + e] = if (dem) -1 else @as(i32, (1 << 16) | @as(i32, @intCast(e)));
            }
        }
    }

    /// Copy the demoted experts back into their holes (queued on the stream) so that prefill and B > 1 passes see
    /// whole VRAM banks; the hole slots are re-uploaded by the next ensure_decode_cache.
    fn dcache_holes_restore(self: *Engine) void {
        if (self.dcache_nh == 0 or !self.dcache_holes_dirty) return;
        self.dcache_fill_join(); // no lazy upload may still be writing the holes on aux_stream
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
        if (self.dcache_hole_check) self.dcache_hole_verify();
    }

    /// SQUID_DECODE_CACHE_HOLE_CHECK=1: compare every restored hole with its host copy (slow; for testing).
    fn dcache_hole_verify(self: *Engine) void {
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
    /// regions). The request's reset_decode_cache_session switched off every slot below its prompt (+ margin); copies
    /// into the lent regions are queued after everything already on the stream (decode passes that read them).
    fn stage_lend(self: *Engine, chunk_len: u32) void {
        if (!self.stage_lend_on or self.stage_lent > 0 or self.dcache_tail_on == 0) return;
        self.dcache_fill_join(); // no lazy upload may still be writing them
        const n: usize = self.dcache_tail_on;
        var p: [256]u64 = undefined;
        for (0..n) |t| p[t] = self.dcache_tail_ptr[t];
        std.sort.pdq(u64, p[0..n], {}, std.sort.asc(u64));
        var ptrs: [256]u64 = undefined;
        var sizes: [256]u64 = undefined;
        var m: usize = 0;
        for (p[0..n]) |a| {
            if (m > 0 and ptrs[m - 1] + sizes[m - 1] == a) {
                sizes[m - 1] += self.dcache_tail_pe;
            } else {
                ptrs[m] = a;
                sizes[m] = self.dcache_tail_pe;
                m += 1;
            }
        }
        if (cuda.squid_prefill_stage_borrow(&ptrs, &sizes, @intCast(m), @intCast(chunk_len), self.stream) > 0) self.stage_lent = self.dcache_tail_on;
    }

    /// Take the lent tail slots back (before anything else writes or reads them). Stage copies into them are already
    /// ordered before every later op on the stream (each is followed there by the GEMM that reads it).
    fn stage_lend_end(self: *Engine) void {
        if (self.stage_lent == 0) return;
        cuda.squid_prefill_stage_return();
        for (0..self.stage_lent) |t| self.dcache_loaded[self.dcache_tb + t - self.dcache_na] = 0xffff;
        self.stage_lent = 0;
        self.dcache_valid = false;
    }

    /// Tail slots usable when KV positions [0, hi) may be live or written.
    fn dcache_tail_count(self: *const Engine, hi: u32) u32 {
        const lim: u64 = @as(u64, hi) + self.dcache_tail_margin;
        var t: u32 = 0;
        while (t < self.dcache_tail_pos.len and self.dcache_tail_pos[t] >= lim) : (t += 1) {}
        return t;
    }

    /// Before KV positions [0, hi) are written or read: switch off the tail slots the KV (+ margin) could reach. Their
    /// experts go back to the CPU and the slot memory is zeroed (a stray read past the context end sees zeros, as
    /// before). Queued on the stream ahead of the next forward pass.
    fn dcache_tail_guard(self: *Engine, hi: u32) void {
        self.stage_lend_end();
        const on = self.dcache_tail_count(hi);
        if (on >= self.dcache_tail_on) return;
        self.dcache_fill_join();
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

    /// No per-request reset: tail slots [tail_on, on) are usable again; each takes its prior expert if that one is
    /// not cached elsewhere (uploaded by the next ensure_decode_cache).
    fn dcache_tail_refill(self: *Engine, on: u32) void {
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
            self.dcache_cmap_h[k] = self.dcache_enc(c);
            self.dcache_es_h[c] = self.dcache_les[k];
            self.dcache_es_h[n + c] = self.dcache_les[nn + k];
        }
        self.dcache_tail_on = on;
        tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.dcache_cmap.?), @ptrCast(self.dcache_cmap_h.ptr), self.dcache_cmap_h.len * @sizeOf(i32), self.stream));
        tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.dcache_es.?), @ptrCast(self.dcache_es_h.ptr), 2 * n * @sizeOf(f32), self.stream));
        self.dcache_valid = false;
    }

    /// SQUID_DECODE_CACHE_TAIL_CHECK=1: compare every live tail slot with its expert's host copy (slow; for testing).
    fn dcache_tail_verify(self: *Engine) void {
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
                tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h(@ptrCast(buf.ptr), @ptrCast(self.dcache_slot_ptr(k, c)), sz));
                if (!std.mem.eql(u8, buf[0..sz], srcs[k][e * sz .. e * sz + sz])) {
                    bad += 1;
                    break;
                }
            }
        }
        tiger.print_stdout("[dcache] tail check at pos {d}: {d} of {d} live tail slots intact ({d} usable, {d} switched off so far)\n", .{ self.current_position, checked - bad, checked, self.dcache_tail_on, self.dcache_tail_evicts });
    }

    /// Before B = 1 decode: (re)copy the decode bank / cache if a batched prefill chunk reused its space.
    fn ensure_decode_bank(self: *Engine) void {
        self.ensure_decode_cache();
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

    const score_tokens_max: usize = 65536;

    // SQUID_SCORE_FORCE=<file of token ids> + SQUID_SCORE_OUT=<path>: teacher-forced scoring of the B = 1 decode
    // path (no MTP). The token after the prompt and every decode step take the next forced token instead of the
    // sampled one; each position records 5 x 4 bytes {forced id, argmax id, log p(forced), log p(argmax), top1 - top2
    // logit}, written to SQUID_SCORE_OUT at the end of each generate. Needs --temp > 0: the LM head writes the full
    // logits only when sampling (the sampled token itself is discarded).
    fn init_score(self: *Engine) void {
        const path = tiger.getenv("SQUID_SCORE_FORCE") orelse return;
        if (tiger.getenv("SQUID_SCORE_OUT") == null) return;
        self.score_force = tiger.alloc_host_zeroed(i32, score_tokens_max);
        const n = cuda.cpu_moe_read_tokens(path, self.score_force.ptr, @intCast(score_tokens_max));
        self.score_len = @intCast(@max(n, 0));
        self.score_rec = tiger.alloc_host_zeroed(f32, score_tokens_max * 5);
        self.score_logits = tiger.alloc_host_zeroed(f32, constants.vocab_unpadded_count);
        tiger.print_stdout("[score] teacher-forcing {d} tokens\n", .{self.score_len});
    }

    // Records the position whose logits are at `logits_dev` (device, [vocab]) and returns the forced next token.
    fn score_step(self: *Engine, logits_dev: [*]const f32) i32 {
        tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(self.score_logits.ptr), @ptrCast(logits_dev), constants.vocab_unpadded_count * @sizeOf(f32), self.stream));
        tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));
        const forced = self.score_force[self.score_n];
        cuda.cpu_moe_score_logits(self.score_logits.ptr, @intCast(constants.vocab_unpadded_count), forced, self.score_rec[self.score_n * 5 ..].ptr);
        self.score_n += 1;
        return forced;
    }

    fn score_flush(self: *Engine) void {
        if (self.score_n == 0) return;
        const path = tiger.getenv("SQUID_SCORE_OUT").?;
        const rc = cuda.cpu_moe_write_file(path, @ptrCast(self.score_rec.ptr), self.score_n * 5 * @sizeOf(f32));
        tiger.print_stdout("[score] wrote {d} positions to {s} (rc {d})\n", .{ self.score_n, path, rc });
    }

    const trace_tokens_max: u32 = 32768;

    fn init_route_trace(self: *Engine) void {
        if (tiger.getenv("SQUID_ROUTE_TRACE") == null) return;
        const bytes: usize = @as(usize, trace_tokens_max) * constants.visit_count * 8 * 4;
        var h: ?*anyopaque = null;
        tiger.assert_cuda(cuda.squid_cuda_malloc_host_pinned(&h, bytes, 1));
        var d: ?*anyopaque = null;
        tiger.assert_cuda(cuda.squid_cuda_host_get_device_pointer(&d, h.?));
        var ctr: ?*anyopaque = null;
        tiger.assert_cuda(cuda.squid_cuda_malloc(&ctr, 16));
        tiger.assert_cuda(cuda.squid_cuda_memset_async(ctr.?, 0, 16, self.stream));
        tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));
        self.trace_host = h;
        self.trace_dev = d;
        self.trace_ctr = @ptrCast(@alignCast(ctr.?));
        tiger.print_stdout("[trace] recording decode routing (up to {d} tokens)\n", .{trace_tokens_max});
    }

    fn deinit_route_trace(self: *Engine) void {
        const h = self.trace_host orelse return;
        const path = tiger.getenv("SQUID_ROUTE_TRACE").?;
        tiger.assert_cuda(cuda.squid_cuda_device_sync());
        var n: u32 = 0;
        tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h(@ptrCast(&n), @ptrCast(self.trace_ctr.?), 4));
        n = @min(n, trace_tokens_max);
        const row_bytes: usize = constants.visit_count * 8 * 4;
        const out = std.heap.page_allocator.alloc(u8, 4 + @as(usize, n) * row_bytes) catch unreachable;
        defer std.heap.page_allocator.free(out);
        std.mem.writeInt(u32, out[0..4], n, .little);
        @memcpy(out[4..], @as([*]const u8, @ptrCast(h))[0 .. @as(usize, n) * row_bytes]);
        const rc = cuda.cpu_moe_write_file(path, @ptrCast(out.ptr), out.len);
        tiger.print_stdout("[trace] wrote {d} tokens to {s} (rc {d})\n", .{ n, path, rc });
        tiger.assert_cuda(cuda.squid_cuda_free(@ptrCast(self.trace_ctr.?)));
        tiger.assert_cuda(cuda.squid_cuda_free_host(h));
        self.trace_host = null;
    }

    fn init_cpu_moe(self: *Engine) void {
        const w = self.weights.?;
        if (w.host_expert_banks == 0 or w.pinned_host_experts == null) return;
        if (!tiger.env_flag_enabled("SQUID_CPU_MOE")) return;
        if (cuda.cpu_moe_available() == 0) {
            tiger.print_stdout("[cpu-moe] needs AVX-512 F/BW/DQ/VBMI; CPU expert path off\n", .{});
            return;
        }
        const host_base: [*]u8 = @ptrCast(w.pinned_host_experts.?);
        const dev_base: usize = @intFromPtr(w.host_expert_dev.?);
        var mask: u32 = 0;
        var l: u32 = 0;
        while (l < constants.layer_count) : (l += 1) {
            const lw = &w.layers[l];
            if (!weights_mod.bank_on_host(w.host_expert_banks, l, 0) or !weights_mod.bank_on_host(w.host_expert_banks, l, 1)) continue;
            if (lw.w13.is_nvfp4 == 0 or lw.w2.is_nvfp4 == 0 or lw.w13.expert_scale == null or lw.w2.expert_scale == null) continue;
            var es13: [constants.expert_count]f32 = undefined;
            var es2: [constants.expert_count]f32 = undefined;
            tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h(@ptrCast(&es13), @ptrCast(lw.w13.expert_scale.?), @sizeOf(@TypeOf(es13))));
            tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h(@ptrCast(&es2), @ptrCast(lw.w2.expert_scale.?), @sizeOf(@TypeOf(es2))));
            cuda.cpu_moe_set_layer(
                @intCast(l),
                host_base + (@intFromPtr(lw.w13.data.?) - dev_base),
                host_base + (@intFromPtr(lw.w13.scales.?) - dev_base),
                &es13,
                host_base + (@intFromPtr(lw.w2.data.?) - dev_base),
                host_base + (@intFromPtr(lw.w2.scales.?) - dev_base),
                &es2,
            );
            mask |= @as(u32, 1) << @intCast(l);
        }
        if (mask == 0) return;

        var sh_host: ?*anyopaque = null;
        const sh_bytes: usize = cuda.cpu_moe_shared_bytes();
        tiger.assert_cuda(cuda.squid_cuda_malloc_host_pinned(&sh_host, sh_bytes, 1));
        @memset(@as([*]u8, @ptrCast(sh_host.?))[0..sh_bytes], 0);
        var sh_dev: ?*anyopaque = null;
        tiger.assert_cuda(cuda.squid_cuda_host_get_device_pointer(&sh_dev, sh_host.?));
        var ctr: ?*anyopaque = null;
        tiger.assert_cuda(cuda.squid_cuda_malloc(&ctr, 16));
        tiger.assert_cuda(cuda.squid_cuda_memset_async(ctr.?, 0, 16, self.stream));
        tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));

        var n_threads: u32 = 8;
        if (tiger.getenv("SQUID_CPU_MOE_THREADS")) |v| n_threads = std.fmt.parseInt(u32, std.mem.span(v), 10) catch 8;
        n_threads = @max(@as(u32, 1), @min(n_threads, 32));
        // Thread i is pinned to CPU i (on this Zen 4 laptop CPUs 0-7 are distinct cores; 8-15 their SMT siblings).
        // SQUID_CPU_MOE_PIN=0 leaves placement to the scheduler.
        var cpus: [32]c_int = undefined;
        const pin: bool = if (tiger.getenv("SQUID_CPU_MOE_PIN")) |v| v[0] != '0' else true;
        for (&cpus, 0..) |*c, i| c.* = if (pin) @intCast(i) else -1;
        tiger.assert(cuda.cpu_moe_start(sh_host.?, @intCast(n_threads), &cpus) == 0);
        // SQUID_ENGINE_CPU=n pins the engine (CUDA-launching) thread to CPU n.
        if (tiger.getenv("SQUID_ENGINE_CPU")) |v| {
            const cpu = std.fmt.parseInt(i32, std.mem.span(v), 10) catch -1;
            if (cpu >= 0) cuda.cpu_moe_pin_current_thread(cpu);
        }

        var h_err_raw: ?*anyopaque = null;
        tiger.assert_cuda(cuda.squid_cuda_malloc_host_pinned(&h_err_raw, @sizeOf(u32), 0));
        const h_err: *u32 = @ptrCast(@alignCast(h_err_raw.?));
        h_err.* = 0;

        self.cpu_moe_layers = mask;
        self.cpu_moe_sh_host = sh_host;
        self.cpu_moe_sh_dev = sh_dev;
        self.cpu_moe_ctr = @ptrCast(@alignCast(ctr.?));
        self.h_cpu_moe_err = h_err;
        tiger.print_stdout("[cpu-moe] on: {d} layers (mask 0x{x:0>6}) computed by {d} CPU threads{s}, kernel {s}\n", .{ @popCount(mask), mask, n_threads, if (pin) " (pinned)" else "", std.mem.span(cuda.cpu_moe_kernel_name()) });

        if (tiger.getenv("SQUID_CPU_MOE_GPU_SLOTS")) |v| {
            const n = std.fmt.parseInt(i32, std.mem.span(v), 10) catch 0;
            self.cpu_moe_gpu_slots = @max(0, @min(n, 7));
            if (self.cpu_moe_gpu_slots > 0) tiger.print_stdout("[cpu-moe] GPU + CPU split: the GPU computes top-k slots [0, {d}) of each CPU-served visit over PCIe\n", .{self.cpu_moe_gpu_slots});
            if (tiger.getenv("SQUID_CPU_MOE_GPU_KSPLIT")) |kv| {
                const k = std.fmt.parseInt(i32, std.mem.span(kv), 10) catch 0;
                if (self.cpu_moe_gpu_slots > 0 and k > 0 and k < 1152 and @mod(k, 128) == 0) {
                    self.cpu_moe_gpu_ksplit = k;
                    tiger.print_stdout("[cpu-moe] ... plus intermediate rows [0, {d}) of slot {d} (the CPU does the rest of it)\n", .{ k, self.cpu_moe_gpu_slots });
                }
            }
        }

        if (tiger.getenv("SQUID_CPU_MOE_L2PF")) |v| {
            const m = std.fmt.parseInt(i32, std.mem.span(v), 10) catch 0;
            if (self.cpu_moe_gpu_slots > 0 and (m == 1 or m == 2)) {
                self.cpu_moe_l2pf = m;
                tiger.print_stdout("[cpu-moe] L2 prefetch of the next visit's dense weights during split visits (mode {d})\n", .{m});
            }
        }

        if (tiger.getenv("SQUID_CPU_MOE_CHECK")) |v| {
            if (v[0] == '1') self.check_cpu_moe();
        }
    }

    /// SQUID_CPU_MOE_CHECK=1: run random inputs through both the GPU kernels and the CPU path for every
    /// CPU-served layer and print how far apart they are.
    // SQUID_CPU_MOE_L2PF: pull the NVFP4 QKVRG + o_proj weights of layer `nlw` into the GPU L2 (see kernels_cpumoe.cu).
    /// gate != null: the kernel does nothing when gate[0] == 0 (a decode-cache visit with no CPU request).
    fn launch_l2_prefetch_layer(self: *Engine, nlw: *const weights_mod.LayerWeights, gate: ?[*]const i32) void {
        const lins = [_]*const cuda.CLinearWeight{ &nlw.w_qrgs, &nlw.w_k, &nlw.w_v, &nlw.w_o };
        var ptrs: [8]?*const anyopaque = undefined;
        var bytes: [8]u32 = undefined;
        var n: usize = 0;
        for (lins) |lin| {
            if (lin.kind != @intFromEnum(constants.WeightKind.nvfp4) or lin.data == null or lin.scales == null) continue;
            const rc: u64 = @as(u64, @intCast(lin.rows)) * @as(u64, @intCast(lin.cols));
            ptrs[n] = lin.data;
            bytes[n] = @intCast(rc / 2);
            ptrs[n + 1] = @ptrCast(lin.scales);
            bytes[n + 1] = @intCast(rc / 16);
            n += 2;
        }
        if (n > 0) cuda.squid_launch_l2_prefetch_if(&ptrs, &bytes, @intCast(n), self.cpu_moe_l2pf, gate, self.stream);
    }

    fn check_cpu_moe(self: *Engine) void {
        const w = self.weights.?;
        var rng: u64 = 0x9e3779b97f4a7c15;
        var worst_rel: f64 = 0.0;
        var l: u32 = 0;
        while (l < constants.layer_count) : (l += 1) {
            if ((self.cpu_moe_layers >> @intCast(l)) & 1 == 0) continue;
            var x16: [constants.hidden_dim]f16 = undefined;
            for (&x16) |*xv| {
                rng = rng *% 6364136223846793005 +% 1442695040888963407;
                const u: f32 = @as(f32, @floatFromInt(@as(u32, @truncate(rng >> 40)))) / 16777216.0;
                xv.* = @floatCast((u - 0.5) * 4.0);
            }
            var ids: [constants.top_k_experts]i32 = undefined;
            var wts: [constants.top_k_experts]f32 = undefined;
            for (&ids, &wts, 0..) |*id, *wt, k| {
                id.* = @intCast((l * 7 + @as(u32, @intCast(k)) * 17 + 3) % constants.expert_count);
                wt.* = 0.05 + 0.025 * @as(f32, @floatFromInt(k));
            }
            tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d(self.mlp_normed_h, @ptrCast(&x16), @sizeOf(@TypeOf(x16))));
            tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d(@ptrCast(self.route_ids), @ptrCast(&ids), @sizeOf(@TypeOf(ids))));
            tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d(@ptrCast(self.route_w), @ptrCast(&wts), @sizeOf(@TypeOf(wts))));
            var y_gpu: [constants.hidden_dim]f32 = undefined;
            var y_cpu: [constants.hidden_dim]f32 = undefined;
            const lw = &w.layers[l];
            cuda.squid_launch_moe_gate_up_h(&lw.w13, self.mlp_normed_h, self.route_ids, self.exp_groups, self.moe_act_h, 1, self.stream);
            cuda.squid_launch_moe_down_h(&lw.w2, self.moe_act_h, self.route_ids, self.route_w, self.exp_groups, self.moe_down, 1, self.stream);
            tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));
            tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h(@ptrCast(&y_gpu), @ptrCast(self.moe_down), @sizeOf(@TypeOf(y_gpu))));
            tiger.assert_cuda(cuda.squid_cuda_memset_async(@ptrCast(self.moe_down), 0, @sizeOf(@TypeOf(y_gpu)), self.stream));
            cuda.cpu_moe_kick();
            if (self.cpu_moe_gpu_slots > 0) {
                cuda.squid_launch_cpu_moe_post(self.mlp_normed_h, self.route_ids, self.route_w, self.cpu_moe_sh_dev.?, self.cpu_moe_ctr.?, @intCast(l), self.cpu_moe_gpu_slots, self.cpu_moe_gpu_ksplit, self.stream);
                cuda.squid_launch_moe_slots_h(&lw.w13, &lw.w2, self.mlp_normed_h, self.route_ids, self.route_w, self.moe_act_h, self.moe_down, self.cpu_moe_gpu_slots, self.cpu_moe_gpu_ksplit, self.stream);
                cuda.squid_launch_cpu_moe_wait_add(self.cpu_moe_sh_dev.?, self.cpu_moe_ctr.?, self.moe_down, @ptrCast(self.cpu_moe_ctr.? + 1), self.stream);
            } else {
                cuda.squid_launch_cpu_moe_exchange(self.mlp_normed_h, self.route_ids, self.route_w, self.cpu_moe_sh_dev.?, self.cpu_moe_ctr.?, @intCast(l), self.moe_down, @ptrCast(self.cpu_moe_ctr.? + 1), self.stream);
            }
            tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));
            tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h(@ptrCast(&y_cpu), @ptrCast(self.moe_down), @sizeOf(@TypeOf(y_cpu))));
            var max_abs: f64 = 0.0;
            var max_ref: f64 = 0.0;
            var se: f64 = 0.0;
            var sr: f64 = 0.0;
            for (y_gpu, y_cpu) |a, b| {
                const d: f64 = @abs(@as(f64, a) - @as(f64, b));
                max_abs = @max(max_abs, d);
                max_ref = @max(max_ref, @abs(@as(f64, a)));
                se += d * d;
                sr += @as(f64, a) * @as(f64, a);
            }
            const rel: f64 = @sqrt(se / @max(sr, 1e-30));
            worst_rel = @max(worst_rel, rel);
            tiger.print_stdout("[cpu-moe] check layer {d:>2}: rel L2 err {e:.3} | max abs diff {e:.3} (max |y| {d:.3})\n", .{ l, rel, max_abs, max_ref });
        }
        var flag: [2]u32 = undefined;
        tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h(@ptrCast(&flag), @ptrCast(self.cpu_moe_ctr.?), 8));
        tiger.print_stdout("[cpu-moe] check done: worst rel L2 err {e:.3}, requests {d}, timeout flag {d}\n", .{ worst_rel, flag[0], flag[1] });
        if (flag[1] != 0) {
            tiger.print_stderr("[cpu-moe] FATAL: GPU timed out waiting for CPU MoE worker during check_cpu_moe (timeout flag = {d})\n", .{flag[1]});
            @panic("CPU MoE GPU timeout");
        }
    }

    fn queue_cpu_moe_err_check(self: *Engine) void {
        if (self.cpu_moe_layers == 0) return;
        if (self.h_cpu_moe_err) |ep| {
            tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(ep), @ptrCast(self.cpu_moe_ctr.? + 1), @sizeOf(u32), self.stream));
        }
    }

    fn assert_cpu_moe_ok(self: *Engine, where: []const u8) void {
        if (self.cpu_moe_layers == 0) return;
        if (self.h_cpu_moe_err) |ep| {
            if (ep.* != 0) {
                tiger.print_stderr("[cpu-moe] FATAL: GPU timed out waiting for CPU MoE worker during {s} (timeout flag = {d})\n", .{ where, ep.* });
                @panic("CPU MoE GPU timeout");
            }
        }
    }

    fn deinit_cpu_moe(self: *Engine) void {
        if (self.cpu_moe_layers == 0) return;
        cuda.cpu_moe_stop();
        var req: u64 = 0;
        var busy: u64 = 0;
        var mx: u64 = 0;
        cuda.cpu_moe_stats(&req, &busy, &mx);
        if (req > 0) {
            tiger.print_stdout("[cpu-moe] {d} visits, avg {d:.1} us, max {d:.1} us\n", .{ req, @as(f64, @floatFromInt(busy)) / @as(f64, @floatFromInt(req)) / 1000.0, @as(f64, @floatFromInt(mx)) / 1000.0 });
        }
        if (self.h_cpu_moe_err) |p| tiger.assert_cuda(cuda.squid_cuda_free_host(@ptrCast(p)));
        self.h_cpu_moe_err = null;
        if (self.cpu_moe_ctr) |c| tiger.assert_cuda(cuda.squid_cuda_free(@ptrCast(c)));
        if (self.cpu_moe_sh_host) |p| tiger.assert_cuda(cuda.squid_cuda_free_host(p));
        self.cpu_moe_layers = 0;
    }

    const lazy_ring: usize = 8;
    const lazy_chunk: usize = 32; // experts per chunk (4 copies each)
    const lazy_inflight: usize = 128; // experts queued ahead of the landed ones (~520 pending operations)

    pub fn deinit(self: *Engine) void {
        // 1. Drain every GPU stream before stopping CPU MoE threads or freeing host/device memory
        // (covers in-flight dcache_*_restore on stream, dspark_commit on aux_stream, basin_lookahead on
        // basin_stream, and lazy decode-cache H2D copies on dcache_copy_stream).
        if (self.stream) |s| tiger.assert_cuda(cuda.squid_cuda_stream_sync(s));
        if (self.aux_stream) |s| tiger.assert_cuda(cuda.squid_cuda_stream_sync(s));
        if (self.basin_stream) |s| tiger.assert_cuda(cuda.squid_cuda_stream_sync(s));
        if (self.dcache_copy_stream) |s| tiger.assert_cuda(cuda.squid_cuda_stream_sync(s));

        // 2. Stop CPU MoE threads and free vision host resources BEFORE freeing host/device buffers.
        self.deinit_route_trace();
        self.deinit_cpu_moe();
        if (self.vision) |v| {
            v.deinit();
            self.vision = null;
        }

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
        if (self.b1_graph_exec) |g| tiger.assert_cuda(cuda.squid_cuda_graph_destroy(g));
        for (&self.spec_graph_exec) |*g| {
            if (g.*) |exec| tiger.assert_cuda(cuda.squid_cuda_graph_destroy(exec));
            g.* = null;
        }
        if (self.draft_graph_exec) |g| tiger.assert_cuda(cuda.squid_cuda_graph_destroy(g));
        if (self.verify_b8_graph_exec) |g| tiger.assert_cuda(cuda.squid_cuda_graph_destroy(g));
        if (self.adaptive_graph) |g| tiger.assert_cuda(cuda.squid_adaptive_graph_destroy(g));
        for (&self.prefill_b8_graph_exec) |*g| {
            if (g.*) |exec| tiger.assert_cuda(cuda.squid_cuda_graph_destroy(exec));
            g.* = null;
        }
        if (self.h_accepted) |p| tiger.assert_cuda(cuda.squid_cuda_free_host(@ptrCast(p)));
        if (self.h_num_accepted) |p| tiger.assert_cuda(cuda.squid_cuda_free_host(@ptrCast(p)));
        if (self.h_chosen_width) |p| tiger.assert_cuda(cuda.squid_cuda_free_host(@ptrCast(p)));
        if (self.h_lookup_drafts) |p| tiger.assert_cuda(cuda.squid_cuda_free_host(@ptrCast(p)));
        if (self.score_force.len > 0) tiger.free_host_slice(i32, self.score_force);
        if (self.score_rec.len > 0) tiger.free_host_slice(f32, self.score_rec);
        if (self.score_logits.len > 0) tiger.free_host_slice(f32, self.score_logits);
        self.deinit_prefix_cache();
        if (self.basin_host_base_h) |p| tiger.assert_cuda(cuda.squid_cuda_free_host(p));
        if (self.basin_join_ev) |e| tiger.assert_cuda(cuda.squid_cuda_event_destroy(e));
        if (self.basin_fork_ev) |e| tiger.assert_cuda(cuda.squid_cuda_event_destroy(e));
        if (self.basin_stream) |s| tiger.assert_cuda(cuda.squid_cuda_stream_destroy(s));
        self.arena.deinit();
        if (self.done_event) |e| tiger.assert_cuda(cuda.squid_cuda_event_destroy(e));
        if (self.fork_event) |e| tiger.assert_cuda(cuda.squid_cuda_event_destroy(e));
        if (self.join_event) |e| tiger.assert_cuda(cuda.squid_cuda_event_destroy(e));
        if (self.aux_stream) |s| tiger.assert_cuda(cuda.squid_cuda_stream_destroy(s));
        if (self.stream) |s| tiger.assert_cuda(cuda.squid_cuda_stream_destroy(s));
        self.* = .{};
    }

    pub fn reset(self: *Engine) void {
        tiger.assert(self.stream != null);
        self.current_position = 0;
        tiger.assert_cuda(cuda.squid_cuda_memset_async(@ptrCast(self.d_pos), 0, @sizeOf(i32), self.stream));
        var vi: u32 = 0;
        while (vi < constants.visit_count) : (vi += 1) {
            tiger.assert_cuda(cuda.squid_cuda_memset_async(@ptrCast(self.k_ring[vi]), 0, constants.sconv_ring_slots * constants.kv_dim * 4, self.stream));
            tiger.assert_cuda(cuda.squid_cuda_memset_async(@ptrCast(self.v_ring[vi]), 0, constants.sconv_ring_slots * constants.kv_dim * 4, self.stream));
            tiger.assert_cuda(cuda.squid_cuda_memset_async(@ptrCast(self.attn_ring[vi]), 0, constants.sconv_ring_slots * constants.hidden_dim * 4, self.stream));
            tiger.assert_cuda(cuda.squid_cuda_memset_async(@ptrCast(self.mlp_ring[vi]), 0, constants.sconv_ring_slots * constants.hidden_dim * 4, self.stream));
        }
        if (self.ds_f_ring) |fr| {
            tiger.assert_cuda(cuda.squid_cuda_memset_async(@ptrCast(fr), 0, constants.sconv_ring_slots * constants.hidden_dim * 4, self.stream));
        }
        if (self.basin_enabled) {
            self.basin_reset();
        }
        tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));
    }

    fn basin_reset(self: *Engine) void {
        if (!self.basin_enabled) return;
        const n_kv: usize = constants.kv_head_count;
        const g2c_bytes: usize = n_kv * self.basin_cfg.w_blks * @sizeOf(i32);
        const c2g_bytes: usize = n_kv * self.basin_m_blks * @sizeOf(i32);
        const step_bytes: usize = n_kv * @sizeOf(i32);
        const q_snap_bytes: usize = constants.mtp_block_size_max * constants.query_dim * @sizeOf(f32);
        var gi: usize = 0;
        while (gi < basin_global_visit_count) : (gi += 1) {
            tiger.assert_cuda(cuda.squid_cuda_memset_async(@ptrCast(self.basin_g2c[gi]), 0xFF, g2c_bytes, self.stream));
            tiger.assert_cuda(cuda.squid_cuda_memset_async(@ptrCast(self.basin_c2g[gi]), 0xFF, c2g_bytes, self.stream));
            tiger.assert_cuda(cuda.squid_cuda_memset_async(@ptrCast(self.basin_lrs[gi]), 0, g2c_bytes, self.stream));
            tiger.assert_cuda(cuda.squid_cuda_memset_async(@ptrCast(self.basin_step_h[gi]), 0, step_bytes, self.stream));
            tiger.assert_cuda(cuda.squid_cuda_memset_async(@ptrCast(self.basin_q_snap[gi]), 0, q_snap_bytes, self.stream));
        }
        self.basin_sealed_blks = 0;
    }

    /// Flush all complete 16-token blocks AND any trailing partial-block tokens [pos & ~15 .. pos)
    /// from VRAM tail_ring into pinned host cold KV so host holds exact [0..pos) before checkpoint/save.
    fn basin_flush_partial_tail(self: *Engine, pos: u32) void {
        if (!self.basin_enabled) return;
        self.basin_flush_and_seal_to(pos);
        const rem: u32 = pos & 15;
        if (rem == 0) return;
        // If `pos` is already inside sealed blocks, `basin_host_*` already holds exact [0..pos);
        // copying from the circular VRAM tail ring would overwrite host KV with newer wrapped tokens.
        if (pos <= self.basin_sealed_blks * basin_block_tokens) return;
        const tok0: u32 = pos & ~@as(u32, 15);
        const cur_pos: u32 = @intCast(@max(self.current_position, 0));
        if (tok0 < cur_pos -| basin_tail_cap) return;
        const r_slot: u32 = tok0 % basin_tail_cap;
        const r_k_off: usize = @as(usize, r_slot) * (constants.kv_dim / 2);
        const r_s_off: usize = @as(usize, r_slot) * constants.kv_q4_scales_per_token * 2;
        const h_k_off: usize = @as(usize, tok0) * (constants.kv_dim / 2);
        const h_s_off: usize = @as(usize, tok0) * constants.kv_q4_scales_per_token * 2;
        const rem_k_bytes: usize = @as(usize, rem) * (constants.kv_dim / 2);
        const rem_s_bytes: usize = @as(usize, rem) * constants.kv_q4_scales_per_token * 2;
        var gi: usize = 0;
        while (gi < basin_global_visit_count) : (gi += 1) {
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

    /// Re-populate VRAM tail rings from pinned host cold KV [pos - tail .. pos), reset hot slabs, and re-seal/prime.
    fn basin_restore_to_pos(self: *Engine, token_count: u32) void {
        if (!self.basin_enabled) return;
        const tail_n: u32 = @min(token_count, basin_tail_cap);
        const tail_start: u32 = token_count - tail_n;
        if (tail_n > 0) {
            var gi: usize = 0;
            while (gi < basin_global_visit_count) : (gi += 1) {
                const vi_g: usize = self.basin_g_to_visit[gi];
                const d_k_off: usize = @as(usize, tail_start) * (constants.kv_dim / 2);
                const d_s_off: usize = @as(usize, tail_start) * constants.kv_q4_scales_per_token * 2;
                cuda.squid_launch_basin_copy_q4_to_ring(
                    @ptrFromInt(@intFromPtr(self.basin_host_k_d[gi].?) + d_k_off),
                    @ptrFromInt(@intFromPtr(self.basin_host_v_d[gi].?) + d_k_off),
                    @ptrFromInt(@intFromPtr(self.basin_host_ks_d[gi].?) + d_s_off),
                    @ptrFromInt(@intFromPtr(self.basin_host_vs_d[gi].?) + d_s_off),
                    self.k_cache[vi_g].?,
                    self.v_cache[vi_g].?,
                    self.k_scale[vi_g].?,
                    self.v_scale[vi_g].?,
                    @intCast(tail_start),
                    @intCast(tail_n),
                    @intCast(basin_tail_cap),
                    self.stream,
                );
            }
        }
        self.basin_reset();
        self.basin_seal_and_prime(token_count);
    }

    /// Flush & seal any newly completed 16-token blocks in [basin_sealed_blks .. pos >> 4)
    /// from VRAM tail_ring into pinned host cold KV + GPU Quest INT8 index.
    /// Zero work on 15 out of 16 tokens; ~10 us once every 16 tokens.
    fn basin_flush_and_seal_to(self: *Engine, pos: u32) void {
        if (!self.basin_enabled) return;
        const target_blks: u32 = pos >> 4;
        if (target_blks <= self.basin_sealed_blks) return;
        const start_blk: u32 = self.basin_sealed_blks;
        const n_blks: u32 = target_blks - start_blk;
        const blk_k_bytes: usize = basin_block_tokens * (constants.kv_dim / 2);
        const blk_s_bytes: usize = basin_block_tokens * constants.kv_q4_scales_per_token * 2;
        var gi: usize = 0;
        while (gi < basin_global_visit_count) : (gi += 1) {
            const vi: usize = self.basin_g_to_visit[gi];
            const k_dev_base: usize = @intFromPtr(self.k_cache[vi].?);
            const v_dev_base: usize = @intFromPtr(self.v_cache[vi].?);
            const ks_dev_base: usize = @intFromPtr(self.k_scale[vi].?);
            const vs_dev_base: usize = @intFromPtr(self.v_scale[vi].?);
            var blk: u32 = start_blk;
            while (blk < target_blks) : (blk += 1) {
                const tok0: u32 = blk * basin_block_tokens;
                const r_slot: u32 = tok0 % basin_tail_cap;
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
                @intCast(basin_tail_cap),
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

    /// After batched prefill reaches `pos` (where host cold KV already holds [0..pos)),
    /// seal any unsealed blocks into Quest INT8 and prime all W_BLKS hot slots via UVA gather.
    fn basin_seal_and_prime(self: *Engine, pos: u32) void {
        if (!self.basin_enabled) return;
        const total_blks: u32 = pos >> 4;
        if (total_blks > self.basin_sealed_blks) {
            const start_blk: u32 = self.basin_sealed_blks;
            const n_blks: u32 = total_blks - start_blk;
            var gi: usize = 0;
            while (gi < basin_global_visit_count) : (gi += 1) {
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
        if (pos <= constants.rel_extent) return;
        const tail_start: u32 = (pos - constants.rel_extent + 1) & ~@as(u32, 15);
        const elig_end: u32 = tail_start >> 4;
        if (elig_end == 0) return;
        const target_fill: u32 = @min(elig_end, self.basin_cfg.w_blks);
        const passes: u32 = (target_fill + basin_c_stride - 1) / basin_c_stride;
        var gi: usize = 0;
        while (gi < basin_global_visit_count) : (gi += 1) {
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
                    @intCast(basin_c_stride),
                    @intCast(basin_c_stride),
                    @intCast(elig_end),
                    null,
                    self.basin_cfg.alpha,
                    self.basin_cfg.cofetch,
                    self.stream,
                );
            }
        }
    }

    /// Allocate static host-RAM prefix KV cache (zero extra VRAM, zero malloc per request).
    /// Stores 4 local-state+ring checkpoints (~157 MiB each) + up to a 16K-token global-KV side-request shield
    /// + multi-slot RAM/disk PrefixStore for shared system prompts, thread switching, and restart persistence.
    pub fn enable_prefix_cache(self: *Engine) void {
        self.enable_prefix_cache_with_options("", false);
    }

    pub fn enable_prefix_cache_with_options(self: *Engine, cache_dir: []const u8, disable_disk: bool) void {
        tiger.assert(self.weights != null);
        if (self.prefix_cache.enabled) return;

        const shield_max: u32 = @min(side_shield_max_tokens, self.context_tokens_max);
        const local_bytes: usize = self.compute_local_state_bytes();
        const shield_bytes: usize = self.compute_global_kv_prefix_bytes(shield_max);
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

        const host_mib: f64 = @as(f64, @floatFromInt(local_bytes * prefix_checkpoint_count + shield_bytes + self.context_tokens_max * 4)) / (1024.0 * 1024.0);
        tiger.print_stdout(
            "[cache] Prefix KV cache enabled ({d} checkpoints + {d}-tok side-request shield, host RAM={d:.1} MiB, extra VRAM=0.0 MiB)\n",
            .{ prefix_checkpoint_count, shield_max, host_mib },
        );

        const fp: u64 = self.compute_prefix_fingerprint();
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

    fn expected_global_kv_bytes_cb(ctx: *const anyopaque, token_count: u32) usize {
        const self: *const Engine = @ptrCast(@alignCast(ctx));
        return self.compute_global_kv_prefix_bytes(token_count);
    }

    fn compute_prefix_fingerprint(self: *const Engine) u64 {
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

    fn deinit_prefix_cache(self: *Engine) void {
        if (!self.prefix_cache.enabled) return;
        self.prefix_cache.store.deinit();
        if (self.prefix_cache.session_tokens.len > 0) tiger.free_host_slice(i32, self.prefix_cache.session_tokens);
        for (&self.prefix_cache.checkpoints) |*ckpt| {
            if (ckpt.data.len > 0) tiger.free_host_slice(u8, ckpt.data);
        }
        if (self.prefix_cache.side_shield_buf.len > 0) tiger.free_host_slice(u8, self.prefix_cache.side_shield_buf);
        self.prefix_cache = .{};
    }

    /// Flush the current live GPU session to the persistent PrefixStore (e.g. before server shutdown).
    pub fn flush_prefix_store(self: *Engine) void {
        if (!self.prefix_cache.enabled or !self.prefix_cache.store.enabled) return;
        self.save_live_session_to_store(null);
    }

    fn compute_local_state_bytes(self: *const Engine) usize {
        var total: usize = 0;
        var vi: u32 = 0;
        while (vi < constants.visit_count) : (vi += 1) {
            if (!self.schedule[vi].is_global) {
                const sz = global_kv_bytes_for_tokens(self.local_kv_format, @intCast(self.kv_cap[vi]));
                total += 2 * (sz.data + sz.scale);
            }
            total += 2 * constants.sconv_ring_slots * constants.kv_dim * 4;
            total += 2 * constants.sconv_ring_slots * constants.hidden_dim * 4;
        }
        if (self.ds_f_ring != null) {
            var ml: u32 = 0;
            while (ml < constants.mtp_layer_count) : (ml += 1) {
                if (constants.is_mtp_local_layer(ml)) {
                    total += 2 * @as(usize, @intCast(self.ds_kv_cap[ml])) * constants.kv_dim * 2;
                } else if (self.ds_ring_sink > 0) {
                    const dsz = global_kv_bytes_for_tokens(self.kv_format, @intCast(self.ds_kv_cap[ml]));
                    total += 2 * (dsz.data + dsz.scale);
                }
            }
            total += constants.sconv_ring_slots * constants.hidden_dim * 4;
        }
        return total;
    }

    fn global_kv_bytes_for_tokens(kv_format: constants.KVFormat, token_count: u32) struct { data: usize, scale: usize } {
        const tc: usize = token_count;
        return switch (kv_format) {
            .bf16 => .{ .data = tc * constants.kv_dim * 2, .scale = 0 },
            .fp8 => .{ .data = tc * constants.kv_dim, .scale = tc * constants.kv_head_count * 2 },
            .q4, .wht_q4 => .{ .data = tc * (constants.kv_dim / 2), .scale = tc * constants.kv_q4_scales_per_token * 2 },
        };
    }

    fn compute_global_kv_prefix_bytes(self: *const Engine, token_count: u32) usize {
        const sz = global_kv_bytes_for_tokens(self.kv_format, token_count);
        var total: usize = 0;
        var vi: u32 = 0;
        while (vi < constants.visit_count) : (vi += 1) {
            if (self.schedule[vi].is_global) {
                total += 2 * sz.data + 2 * sz.scale;
            }
        }
        if (self.ds_f_ring != null and self.ds_ring_sink == 0) {
            const ds_tokens: u32 = @min(token_count, @as(u32, @intCast(self.ds_kv_cap[1])));
            const dsz = global_kv_bytes_for_tokens(self.kv_format, ds_tokens);
            total += 2 * dsz.data + 2 * dsz.scale; // DSpark layer 1 (global)
        }
        return total;
    }

    fn save_local_state_checkpoint(self: *Engine, slot_idx: usize, pos: u32) void {
        tiger.assert(self.prefix_cache.enabled and slot_idx < prefix_checkpoint_count);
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
        if (self.basin_enabled) self.basin_flush_partial_tail(pos);
        tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));
        ckpt.pos = pos;
        ckpt.valid = true;
    }

    fn restore_local_state_checkpoint(self: *Engine, slot_idx: usize) void {
        tiger.assert(self.prefix_cache.enabled and slot_idx < prefix_checkpoint_count);
        const ckpt = &self.prefix_cache.checkpoints[slot_idx];
        tiger.assert(ckpt.valid);
        self.restore_local_state_bytes(ckpt.data);
    }

    fn restore_local_state_bytes(self: *Engine, src: []const u8) void {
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

    fn copy_global_kv_shield(self: *Engine, token_count: u32, save_d2h: bool) void {
        tiger.assert(self.prefix_cache.enabled and token_count > 0 and token_count <= self.prefix_cache.side_shield_max_tokens);
        self.copy_global_kv_buffer(self.prefix_cache.side_shield_buf, token_count, save_d2h);
    }

    fn copy_global_kv_buffer(self: *Engine, buf: []u8, token_count: u32, save_d2h: bool) void {
        tiger.assert(token_count > 0 and token_count <= self.context_tokens_max);
        const sz = global_kv_bytes_for_tokens(self.kv_format, token_count);
        var off: usize = 0;
        if (self.basin_enabled and save_d2h) {
            self.basin_flush_partial_tail(token_count);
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
            self.basin_restore_to_pos(token_count);
        }
        tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));
    }

    fn save_snapshot_to_store(
        self: *Engine,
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

        // Collect only images strictly contained in [0..tokens.len); abort if an image straddles the cut.
        var img_buf: [vision_mod.images_per_request_max]vision_mod.SessionImage = undefined;
        var img_count: usize = 0;
        for (images) |im| {
            if (im.start >= tokens.len) continue;
            if (im.start + im.tokens > tokens.len) return 0;
            img_buf[img_count] = im;
            img_count += 1;
        }
        const snap_imgs = img_buf[0..img_count];

        const token_count: u32 = @intCast(tokens.len);
        const g_bytes: usize = self.compute_global_kv_prefix_bytes(token_count);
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
        self.copy_global_kv_buffer(res.buf[local_bytes..], token_count, true);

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

    fn save_live_session_to_store(self: *Engine, pinned_idx: ?usize) void {
        if (!self.prefix_cache.enabled or !self.prefix_cache.store.enabled) return;
        const sess_len: u32 = self.prefix_cache.session_len;
        if (sess_len < self.prefix_cache.store.min_tokens) return;

        // Prefer slot 2 (prefill_end) over slot 3 (decode_end): OpenAI clients strip model thinking tokens
        // from assistant history on the next turn, so decode_end tokens diverge at prompt_len while prefill_end
        // is an exact prefix of the next turn's prompt. Fall back to the longest valid checkpoint if slot 2 is unset.
        var best_slot: ?usize = null;
        var best_pos: u32 = 0;
        const ckpt2 = self.prefix_cache.checkpoints[2];
        if (ckpt2.valid and ckpt2.pos <= sess_len and ckpt2.pos >= self.prefix_cache.store.min_tokens) {
            best_slot = 2;
            best_pos = ckpt2.pos;
        } else {
            for (self.prefix_cache.checkpoints, 0..) |ckpt, sidx| {
                if (ckpt.valid and ckpt.pos <= sess_len and ckpt.pos >= self.prefix_cache.store.min_tokens and ckpt.pos > best_pos) {
                    best_pos = ckpt.pos;
                    best_slot = sidx;
                }
            }
        }
        const sidx = best_slot orelse return;
        const sid = self.save_snapshot_to_store(
            self.prefix_cache.session_tokens[0..best_pos],
            self.session_images[0..self.session_image_count],
            self.prefix_cache.session_use_mtp,
            false,
            self.prefix_cache.checkpoints[sidx].data,
            self.prefix_cache.active_store_id,
            pinned_idx,
        );
        if (sid != 0) {
            self.prefix_cache.active_store_id = sid;
            self.prefix_cache.last_persisted_len = best_pos;
        }
    }

    /// Generate up to `max_new_tokens` into `out_tokens` (and optionally invoke `on_token`).
    /// ZERO heap allocations occur during the entire prefill + decode execution!
    pub fn generate(
        self: *Engine,
        prompt: []const i32,
        max_new_tokens_in: u32,
        num_drafts_in: u32,
        out_tokens: []i32,
        on_token: ?TokenCallbackFn,
        callback_context: ?*anyopaque,
    ) GenerateStats {
        return self.generate_with_hint(prompt, 0, max_new_tokens_in, num_drafts_in, out_tokens, on_token, callback_context);
    }

    pub fn generate_with_hint(
        self: *Engine,
        prompt: []const i32,
        system_prefix_hint: u32,
        max_new_tokens_in: u32,
        num_drafts_in: u32,
        out_tokens: []i32,
        on_token: ?TokenCallbackFn,
        callback_context: ?*anyopaque,
    ) GenerateStats {
        tiger.assert(self.weights != null);
        var stats: GenerateStats = .{ .prompt_tokens = @intCast(prompt.len) };
        if (prompt.len == 0 or max_new_tokens_in == 0) return stats;
        if (prompt.len >= self.context_tokens_max) return stats;

        var max_new_tokens: u32 = max_new_tokens_in;
        const room: u32 = self.context_tokens_max - @as(u32, @intCast(prompt.len));
        if (max_new_tokens > room) max_new_tokens = room;
        if (out_tokens.len > 0 and max_new_tokens > out_tokens.len) {
            max_new_tokens = @intCast(out_tokens.len);
        }

        const w = self.weights.?;
        const num_drafts: u32 = if (num_drafts_in > constants.mtp_draft_count_max) constants.mtp_draft_count_max else num_drafts_in;
        const use_mtp: bool = (num_drafts > 0 and w.dspark.loaded != 0);
        const prompt_len: u32 = @intCast(prompt.len);
        if (self.images.len > 0 and (self.vision == null or self.images.len > vision_mod.images_per_request_max or !self.vision.?.ready())) {
            stats.image_error = true;
            return stats;
        }

        // Upload per-request sampling config to device (zero CUDA graph rebuild!).
        const cfg_h: cuda.CSampleConfig = .{
            .inv_temp = if (self.sample_params.temperature >= 1e-4) (1.0 / self.sample_params.temperature) else 0.0,
            .top_p = self.sample_params.top_p,
            .top_k = self.sample_params.top_k,
            .pad = 0,
            .seed = self.sample_params.seed,
        };
        tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.d_sample_cfg), @ptrCast(&cfg_h), @sizeOf(cuda.CSampleConfig), self.stream));

        // --- PREFIX KV CACHE MATCHING & SIDE-REQUEST SHIELDING ---
        const prefill_start_ns: u64 = tiger.clock_monotonic_ns();
        var start_pos: u32 = 0;
        var shield_tokens: u32 = 0;

        if (self.prefix_cache.enabled) {
            const max_match: u32 = @min(self.prefix_cache.session_len, if (prompt_len > 1) prompt_len - 1 else 0);
            var common: u32 = 0;
            while (common < max_match and self.prefix_cache.session_tokens[common] == prompt[common]) : (common += 1) {}
            common = self.image_safe_common(common);

            // Evaluate best live GPU / 4-checkpoint resume point.
            var live_best_pos: u32 = 0;
            var live_matched_live: bool = false;
            var live_best_slot: ?usize = null;
            if (common > 0 and use_mtp == self.prefix_cache.session_use_mtp) {
                const reusable_limit: u32 = common;
                if (self.prefix_cache.gpu_live_at_pos > 0 and @as(u32, @intCast(self.prefix_cache.gpu_live_at_pos)) <= reusable_limit) {
                    live_best_pos = @intCast(self.prefix_cache.gpu_live_at_pos);
                    live_matched_live = true;
                }
                for (self.prefix_cache.checkpoints, 0..) |ckpt, sidx| {
                    if (ckpt.valid and ckpt.pos <= reusable_limit and ckpt.pos > live_best_pos) {
                        live_best_pos = ckpt.pos;
                        live_best_slot = sidx;
                        live_matched_live = false;
                    }
                }
            }

            // Evaluate best multi-slot RAM/disk PrefixStore match.
            const store_match_idx: ?usize = self.prefix_cache.store.find_best_match(prompt, self.images, use_mtp);
            const store_best_pos: u32 = if (store_match_idx) |idx| self.prefix_cache.store.slots[idx].token_count else 0;

            // Short non-matching side request while holding a long session? Shield global KV prefix!
            // If the incoming prompt actually matches a substantial PrefixStore entry (>= 512 tok), prefer restoring
            // from PrefixStore (saving the outgoing session first) instead of uncached prefill under the shield.
            const shield_max: u32 = self.prefix_cache.side_shield_max_tokens;
            const side_pad: u32 = 16 + 2 * constants.mtp_block_size_max;
            const side_need: u32 = prompt_len + max_new_tokens + side_pad;
            const side_prompt_fits: bool = prompt_len + side_min_reply_tokens + side_pad <= shield_max and prompt_len * 2 <= self.prefix_cache.session_len;
            if (self.prefix_cache.session_len >= 1024 and common < 512 and side_prompt_fits and store_best_pos < 512) {
                shield_tokens = @min(self.prefix_cache.session_len, @min(side_need, shield_max));
                self.copy_global_kv_shield(shield_tokens, true);
                self.reset();
            } else {
                var restored_from_store: bool = false;
                if (store_best_pos > live_best_pos) {
                    const sidx = store_match_idx.?;
                    // Preserve outgoing live session before overwriting GPU KV (pinning `sidx` against eviction).
                    self.save_live_session_to_store(sidx);

                    const t_load: u64 = tiger.clock_monotonic_ns();
                    if (self.prefix_cache.store.acquire_payload(sidx)) |loaded| {
                        defer self.prefix_cache.store.release_payload(loaded);
                        // Guard any KV-tail decode-cache slots overlapping [0..loaded.token_count) BEFORE H2D restore!
                        if (self.dcache_n > 0) self.dcache_tail_guard(loaded.token_count);
                        self.restore_local_state_bytes(loaded.data[0..loaded.local_state_bytes]);
                        self.copy_global_kv_buffer(loaded.data[loaded.local_state_bytes..], loaded.token_count, false);

                        start_pos = loaded.token_count;
                        self.current_position = @intCast(start_pos);
                        tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.d_pos), @ptrCast(&self.current_position), @sizeOf(i32), self.stream));
                        stats.cached_tokens = start_pos;

                        // Populate live session metadata for the restored prefix.
                        @memcpy(self.prefix_cache.session_tokens[0..start_pos], prompt[0..start_pos]);
                        self.prefix_cache.session_len = start_pos;
                        self.prefix_cache.session_use_mtp = use_mtp;
                        self.prefix_cache.gpu_live_at_pos = @intCast(start_pos);
                        const slot = &self.prefix_cache.store.slots[sidx];
                        self.session_image_count = slot.image_count;
                        for (slot.images[0..slot.image_count], 0..) |im, k| self.session_images[k] = im;

                        for (&self.prefix_cache.checkpoints) |*ckpt| ckpt.valid = false;
                        // Keep restored local state in checkpoint 0 (for sys prefix) or 2 so rollback/save works immediately.
                        const ckpt_slot: usize = if (loaded.is_system_prefix) 0 else 2;
                        @memcpy(self.prefix_cache.checkpoints[ckpt_slot].data, loaded.data[0..loaded.local_state_bytes]);
                        self.prefix_cache.checkpoints[ckpt_slot].pos = start_pos;
                        self.prefix_cache.checkpoints[ckpt_slot].valid = true;

                        self.prefix_cache.active_store_id = if (loaded.is_system_prefix) 0 else loaded.slot_id;
                        self.prefix_cache.last_persisted_len = start_pos;
                        restored_from_store = true;

                        const ms: f64 = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - t_load)) / 1_000_000.0;
                        const src_name: []const u8 = if (loaded.from_disk) "disk" else "RAM";
                        tiger.print_stdout(
                            "[cache] PrefixStore HIT ({s}, slot={d}, {d} tok, {d:.1} ms)\n",
                            .{ src_name, sidx, start_pos, ms },
                        );
                    }
                }

                if (!restored_from_store) {
                    if (live_best_pos > 0) {
                        // Branching/rolling back past a large live suffix (e.g. switching threads that share a system prompt)?
                        // Snapshot the outgoing thread before overwriting its suffix in GPU KV!
                        if (self.prefix_cache.session_len > live_best_pos and (self.prefix_cache.session_len - live_best_pos) >= 512) {
                            self.save_live_session_to_store(null);
                            self.prefix_cache.active_store_id = 0;
                            self.prefix_cache.last_persisted_len = live_best_pos;
                        }
                        start_pos = live_best_pos;
                        if (!live_matched_live) {
                            self.restore_local_state_checkpoint(live_best_slot.?);
                            if (self.basin_enabled) self.basin_restore_to_pos(start_pos);
                        } else if (self.basin_enabled) {
                            self.basin_flush_partial_tail(start_pos);
                        }
                        self.current_position = @intCast(start_pos);
                        tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.d_pos), @ptrCast(&self.current_position), @sizeOf(i32), self.stream));
                        stats.cached_tokens = start_pos;
                    } else {
                        self.save_live_session_to_store(null);
                        self.prefix_cache.active_store_id = 0;
                        self.prefix_cache.last_persisted_len = 0;
                        self.reset();
                        for (&self.prefix_cache.checkpoints) |*ckpt| ckpt.valid = false;
                    }
                }
            }
        } else {
            self.reset();
        }
        var side_wrote_kv: bool = false;
        defer if (shield_tokens > 0) {
            const side_end: u32 = @as(u32, @intCast(self.current_position)) + 16 + constants.mtp_block_size_max;
            if (side_wrote_kv and self.prefix_cache.session_len > shield_tokens and side_end > shield_tokens) {
                // The side reply overwrote session KV beyond the shield: the cached session is no longer valid.
                self.prefix_cache.session_len = 0;
                self.prefix_cache.active_store_id = 0;
                self.prefix_cache.last_persisted_len = 0;
                for (&self.prefix_cache.checkpoints) |*ckpt| ckpt.valid = false;
            } else {
                self.copy_global_kv_shield(shield_tokens, false);
            }
            self.prefix_cache.gpu_live_at_pos = -1;
        };

        // Guard only KV positions that are already live (cached prefix or shielded session) so earlier prefill
        // chunks can borrow idle KV-tail VRAM up to each chunk's end; prefill_chunk_batched / tail paths guard progressively.
        const guard_base: u32 = if (shield_tokens > 0) self.prefix_cache.session_len else start_pos;
        self.prefill_guard_hi = guard_base;
        self.reset_decode_cache_session(guard_base);

        // --- IMAGES: embeddings for those the prefill reaches (cached, or the encoder runs in the prefill buffers) ---
        if (self.images.len > 0) {
            const t_img = tiger.clock_monotonic_ns();
            const before = self.vision.?.encodes;
            if (!self.prepare_images(start_pos)) {
                if (shield_tokens == 0) {
                    // Nothing of this prompt was written yet, but cache matching may have moved the state: drop it.
                    self.prefix_cache.session_len = 0;
                    self.prefix_cache.active_store_id = 0;
                    self.prefix_cache.last_persisted_len = 0;
                    self.session_image_count = 0;
                    for (&self.prefix_cache.checkpoints) |*ckpt| ckpt.valid = false;
                    self.prefix_cache.gpu_live_at_pos = -1;
                }
                self.reset();
                stats.image_error = true;
                return stats;
            }
            stats.images_encoded = @intCast(self.vision.?.encodes - before);
            stats.image_ms = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - t_img)) / 1_000_000.0;
        }

        // --- PREFILL (ONLY prompt[start_pos .. prompt_len]) ---
        side_wrote_kv = true;
        const rem_tokens: u32 = prompt_len - start_pos;
        if (self.use_graphs and rem_tokens > constants.mtp_block_size_max) {
            self.ensure_prefill_b8_graph(use_mtp);
        }

        // Intermediate checkpoint targets (only when updating main session, not shielded side requests)
        var target_sys: u32 = 0;
        var target_2k: u32 = 0;
        if (self.prefix_cache.enabled and shield_tokens == 0) {
            if (system_prefix_hint >= 128 and system_prefix_hint > start_pos and system_prefix_hint < prompt_len) {
                target_sys = system_prefix_hint;
            }
            const p2k: u32 = ((prompt_len - 1) / 2048) * 2048;
            if (p2k >= 2048 and p2k > start_pos and p2k < prompt_len and p2k != target_sys) {
                target_2k = p2k;
            }
        }

        // Run prefill segment helper up to `seg_end` (strictly < prompt_len for intermediate checkpoints)
        var i: u32 = start_pos;
        const targets = [_]struct { pos: u32, slot: usize }{
            if (target_sys > 0 and (target_2k == 0 or target_sys < target_2k)) .{ .pos = target_sys, .slot = 0 } else .{ .pos = target_2k, .slot = 1 },
            if (target_sys > 0 and target_2k > 0) (if (target_sys < target_2k) .{ .pos = target_2k, .slot = 1 } else .{ .pos = target_sys, .slot = 0 }) else .{ .pos = 0, .slot = 0 },
        };
        for (targets) |tgt| {
            if (tgt.pos > i and tgt.pos < prompt_len) {
                i = self.prefill_range(prompt, i, tgt.pos, use_mtp, false);
                self.save_local_state_checkpoint(tgt.slot, i);
                if (tgt.slot == 0 and self.prefix_cache.store.enabled and i >= self.prefix_cache.store.min_tokens) {
                    var sys_imgs: [vision_mod.images_per_request_max]vision_mod.SessionImage = undefined;
                    var sys_img_n: usize = 0;
                    for (self.images) |im| {
                        if (im.start < i) {
                            sys_imgs[sys_img_n] = .{ .start = im.start, .tokens = im.tokens, .hash = im.hash };
                            sys_img_n += 1;
                        }
                    }
                    _ = self.save_snapshot_to_store(
                        prompt[0..i],
                        sys_imgs[0..sys_img_n],
                        use_mtp,
                        true,
                        self.prefix_cache.checkpoints[0].data,
                        0,
                        null,
                    );
                }
            }
        }

        // Final prefill segment up to prompt_len (computing lm_head on the final chunk)
        const last_batch: u32 = self.prefill_final_range(prompt, i, prompt_len, use_mtp);

        var first_tok: i32 = 0;
        tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(&first_tok), @ptrCast(self.d_next_tokens + (last_batch - 1)), @sizeOf(i32), self.stream));
        tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.d_pos), @ptrCast(&self.current_position), @sizeOf(i32), self.stream));
        tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));

        // Update session tokens & save prefill_end checkpoint (Slot 2) BEFORE decode overwrites rings/local KV!
        if (self.prefix_cache.enabled and shield_tokens == 0) {
            @memcpy(self.prefix_cache.session_tokens[start_pos..prompt_len], prompt[start_pos..prompt_len]);
            self.prefix_cache.session_len = prompt_len;
            self.session_image_count = @intCast(self.images.len);
            for (self.images, 0..) |im, k| self.session_images[k] = .{ .start = im.start, .tokens = im.tokens, .hash = im.hash };
            self.prefix_cache.session_use_mtp = use_mtp;
            self.prefix_cache.gpu_live_at_pos = @intCast(prompt_len);
            for (&self.prefix_cache.checkpoints) |*ckpt| {
                if (ckpt.valid and ckpt.pos > prompt_len) ckpt.valid = false;
            }
            if (prompt_len >= 128) {
                self.save_local_state_checkpoint(2, prompt_len);
            } else if (self.basin_enabled) {
                self.basin_flush_partial_tail(prompt_len);
            }
        }
        stats.prefill_ms = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - prefill_start_ns)) / 1_000_000.0;

        self.score_n = 0;
        if (self.score_len > 0 and !use_mtp) {
            first_tok = self.score_step(self.lm_logits + @as(usize, last_batch - 1) * constants.vocab_unpadded_count);
        }
        if (out_tokens.len > 0) out_tokens[0] = first_tok;
        stats.generated_tokens = 1;
        stats.last_token_id = first_tok;
        if (on_token) |cb| {
            if (!cb(callback_context.?, first_tok)) {
                if (self.prefix_cache.enabled and shield_tokens == 0 and self.prefix_cache.store.enabled and (prompt_len - start_pos) >= 1024) {
                    self.save_live_session_to_store(null);
                }
                self.stage_lend_end();
                self.dcache_fill_join();
                self.dcache_restore_persistent();
                self.dcache_holes_restore();
                return stats;
            }
        }
        if (first_tok == constants.eos_token_id or stats.generated_tokens >= max_new_tokens) {
            if (self.prefix_cache.enabled and shield_tokens == 0 and self.prefix_cache.store.enabled and (prompt_len - start_pos) >= 1024) {
                self.save_live_session_to_store(null);
            }
            self.stage_lend_end();
            self.dcache_fill_join();
            self.dcache_restore_persistent();
            self.dcache_holes_restore();
            return stats;
        }

        // Prepare decode CUDA Graph before starting decode timer
        // Drafting on the CPU + GPU expert path: the B = 1 loop's cache machinery (kick, decode bank, lazy fill, adapt,
        // tail guard), adaptive width at --mtp 7 (spec_cpu_adapt), else a fixed draft count.
        const spec_cpu: bool = use_mtp and self.cpu_moe_layers != 0;
        const use_adaptive: bool = use_mtp and !spec_cpu and self.use_graphs and num_drafts == constants.mtp_draft_count_max and self.spec_threshold > 0.0;
        const spec_cpu_adapt: bool = spec_cpu and self.spec_cpu_adapt and self.use_graphs and num_drafts == constants.mtp_draft_count_max and self.spec_threshold > 0.0;
        const spec_room_ok: bool = !use_mtp or (@as(u64, @intCast(self.current_position)) + (num_drafts + 1) <= self.context_tokens_max);
        if (spec_cpu) {
            tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.d_anchor), @ptrCast(&first_tok), @sizeOf(i32), self.stream));
            self.dcache_lazy_armed = true;
            self.ensure_decode_bank();
            self.dcache_lazy_armed = false;
            if (spec_room_ok) {
                self.dbank_use = true;
                if (spec_cpu_adapt) self.ensure_adaptive_graphs() else self.ensure_spec_graph(num_drafts);
                self.dbank_use = false;
            }
        } else if (!use_mtp) {
            tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.d_tokens), @ptrCast(&first_tok), @sizeOf(i32), self.stream));
            self.dcache_lazy_armed = true;
            self.ensure_decode_bank();
            self.dcache_lazy_armed = false;
            self.ensure_b1_graph();
        } else if (use_adaptive) {
            tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.d_anchor), @ptrCast(&first_tok), @sizeOf(i32), self.stream));
            if (spec_room_ok) self.ensure_adaptive_graphs();
        } else {
            tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.d_anchor), @ptrCast(&first_tok), @sizeOf(i32), self.stream));
            if (spec_room_ok) self.ensure_spec_graph(num_drafts);
        }
        tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));

        // --- DECODE ---
        var prev_fed_tok: i32 = first_tok;
        var spec_stopped: bool = false;
        const decode_start_ns: u64 = tiger.clock_monotonic_ns();
        if (!use_mtp) {
            while (stats.generated_tokens < max_new_tokens and @as(u64, @intCast(self.current_position)) < self.context_tokens_max) {
                if (self.dcache_tail_on > 0) {
                    const cp: u32 = @intCast(self.current_position);
                    if (@as(u64, cp) + 1 + self.dcache_tail_margin > self.dcache_tail_pos[self.dcache_tail_on - 1]) self.dcache_tail_guard(cp + 1);
                }
                if (self.cpu_moe_layers != 0) cuda.cpu_moe_kick();
                if (self.use_graphs) {
                    tiger.assert_cuda(cuda.squid_cuda_graph_launch(self.b1_graph_exec.?, self.stream));
                } else {
                    self.dbank_use = self.dbank_layer >= 0 or self.dcache_n > 0;
                    self.record_target_forward(1, false, true);
                    self.dbank_use = false;
                    cuda.squid_launch_inc_pos_and_copy_tok(self.d_pos, &self.d_tokens[0], &self.d_next_tokens[0], self.stream);
                }
                tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(self.h_accepted.?), @ptrCast(self.d_next_tokens), @sizeOf(i32), self.stream));
                self.queue_cpu_moe_err_check();
                if (self.dcache_npend > 0) self.dcache_fill_topup();
                tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));
                self.assert_cpu_moe_ok("decode(b1)");
                if (self.dcache_npend > 0) self.dcache_fill_poll();

                if (self.prefix_cache.enabled and shield_tokens == 0 and self.prefix_cache.session_len < self.context_tokens_max) {
                    self.prefix_cache.session_tokens[self.prefix_cache.session_len] = prev_fed_tok;
                    self.prefix_cache.session_len += 1;
                }
                var tok: i32 = self.h_accepted.?[0];
                if (self.score_n < self.score_len) {
                    tok = self.score_step(self.lm_logits);
                    tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.d_tokens), @ptrCast(&self.score_force[self.score_n - 1]), @sizeOf(i32), self.stream));
                } else if (self.score_len > 0) {
                    break;
                }
                prev_fed_tok = tok;
                if (out_tokens.len > 0) out_tokens[stats.generated_tokens] = tok;
                stats.generated_tokens += 1;
                stats.last_token_id = tok;
                self.current_position += 1;
                if (self.basin_enabled) self.basin_flush_and_seal_to(@intCast(self.current_position));
                if (self.dcache_adapt_n > 0 and stats.generated_tokens % self.dcache_adapt_n == 0) self.adapt_decode_cache();
                if (on_token) |cb| {
                    if (!cb(callback_context.?, tok)) break;
                }
                if (tok == constants.eos_token_id) break;
            }
            self.dcache_fill_join();
            self.score_flush();
            if (self.dcache_tail_check) self.dcache_tail_verify();
        } else if (spec_cpu) {
            const batch: i32 = @intCast(num_drafts + 1); // adaptive: the widest pass (8); the chosen width is <= it
            const batch_u: u32 = @intCast(batch);
            var width_passes = [_]u32{ 0, 0, 0 }; // adaptive: passes of width 2 / 4 / 8

            const ds_ks_const: [constants.mtp_layer_count]?*const anyopaque = .{ self.ds_k_scale[0], self.ds_k_scale[1], self.ds_k_scale[2] };
            const ds_vs_const: [constants.mtp_layer_count]?*const anyopaque = .{ self.ds_v_scale[0], self.ds_v_scale[1], self.ds_v_scale[2] };
            while (stats.generated_tokens < max_new_tokens) {
                // Never let a speculative pass write KV slots >= context_tokens_max (which would wrap onto BOS/sinks).
                if (@as(u64, @intCast(self.current_position)) + batch_u > self.context_tokens_max) break;
                // A pass writes KV positions [cp, cp + batch): keep the tail slots clear of all of them.
                if (self.dcache_tail_on > 0) {
                    const cp: u32 = @intCast(self.current_position);
                    if (@as(u64, cp) + batch_u + self.dcache_tail_margin > self.dcache_tail_pos[self.dcache_tail_on - 1]) self.dcache_tail_guard(cp + batch_u);
                }
                cuda.cpu_moe_kick();
                if (spec_cpu_adapt) { // draft 7 + confidences; the switch graph verifies width 2 / 4 / 8 and copies back
                    tiger.assert_cuda(cuda.squid_cuda_graph_launch(self.draft_graph_exec.?, self.stream));
                    tiger.assert_cuda(cuda.squid_adaptive_graph_launch(self.adaptive_graph.?, self.stream));
                } else if (self.use_graphs) {
                    tiger.assert_cuda(cuda.squid_cuda_graph_launch(self.spec_graph_exec[num_drafts].?, self.stream));
                } else {
                    self.dbank_use = true;
                    cuda.squid_launch_dspark_draft(w.embed.?, w.embed_norm.?, &w.dspark, self.d_anchor, self.d_pos, @intCast(num_drafts), &self.ds_k_cache, &self.ds_v_cache, &ds_ks_const, &ds_vs_const, &self.ds_kv_cap, self.ds_ring_sink, @intFromEnum(self.kv_format), self.split_buf, self.ds_f_ring.?, self.ds_ws, self.d_drafts, null, self.stream);
                    cuda.squid_launch_assemble_verify_tokens(self.d_anchor, self.d_drafts, self.d_tokens, @intCast(num_drafts), self.stream);
                    self.record_target_forward(batch, true, true);
                    cuda.squid_launch_spec_verify(self.d_next_tokens, self.d_drafts, batch, self.d_accepted, self.d_num_acc, self.d_pos, self.d_anchor, self.stream);
                    self.dbank_use = false;
                }
                if (!spec_cpu_adapt) {
                    tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(self.h_num_accepted.?), @ptrCast(self.d_num_acc), @sizeOf(i32), self.stream));
                    tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(self.h_accepted.?), @ptrCast(self.d_accepted), @as(usize, batch_u) * @sizeOf(i32), self.stream));
                }
                self.queue_cpu_moe_err_check();
                if (self.dcache_npend > 0) self.dcache_fill_topup();
                tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));
                self.assert_cpu_moe_ok("decode(spec_cpu)");
                if (self.dcache_npend > 0) self.dcache_fill_poll();

                const width: i32 = if (spec_cpu_adapt) self.h_chosen_width.?.* else batch;
                tiger.assert(width == batch or (spec_cpu_adapt and (width == 2 or width == 4)));
                width_passes[if (width == 2) 0 else if (width == 4) 1 else 2] += 1;
                const n_acc_i32: i32 = self.h_num_accepted.?.*;
                tiger.assert(n_acc_i32 >= 1 and n_acc_i32 <= width);
                const n_acc: u32 = @intCast(n_acc_i32);
                if (self.prefix_cache.enabled and shield_tokens == 0) {
                    var ci: u32 = 0;
                    while (ci < n_acc and self.prefix_cache.session_len < self.context_tokens_max) : (ci += 1) {
                        const fed: i32 = if (ci == 0) prev_fed_tok else self.h_accepted.?[ci - 1];
                        self.prefix_cache.session_tokens[self.prefix_cache.session_len] = fed;
                        self.prefix_cache.session_len += 1;
                    }
                }
                prev_fed_tok = self.h_accepted.?[n_acc - 1];
                stats.spec_steps += 1;
                stats.total_drafts += @intCast(width - 1);
                stats.total_accepted += (n_acc - 1);
                self.current_position += n_acc_i32;
                if (self.basin_enabled) self.basin_flush_and_seal_to(@intCast(self.current_position));

                const gen_before: u32 = stats.generated_tokens;
                var stop_now: bool = false;
                var idx: u32 = 0;
                while (idx < n_acc and stats.generated_tokens < max_new_tokens) : (idx += 1) {
                    const tok: i32 = self.h_accepted.?[idx];
                    if (out_tokens.len > 0) out_tokens[stats.generated_tokens] = tok;
                    stats.generated_tokens += 1;
                    stats.last_token_id = tok;
                    if (on_token) |cb| {
                        if (!cb(callback_context.?, tok)) {
                            stop_now = true;
                            break;
                        }
                    }
                    if (tok == constants.eos_token_id) {
                        stop_now = true;
                        break;
                    }
                }
                if (stop_now) {
                    spec_stopped = true;
                    break;
                }
                if (self.dcache_adapt_n > 0 and stats.generated_tokens / self.dcache_adapt_n != gen_before / self.dcache_adapt_n) self.adapt_decode_cache();
            }
            if (spec_cpu_adapt) std.debug.print("[spec] adaptive widths 2 / 4 / 8: {d} / {d} / {d} passes (threshold {d:.2})\n", .{ width_passes[0], width_passes[1], width_passes[2], self.spec_threshold });
        } else if (use_adaptive) {
            // Hybrid O(1) Prompt-Lookup + Overlapped Adaptive {2, 4, 8} DSpark Speculative Decode!
            // Seed prompt-lookup ring with trailing prompt tokens + first_tok (<=8192 tok -> <25 us CPU).
            if (self.use_prompt_lookup) {
                self.prompt_lookup.reset();
                const seed_start: usize = if (prompt.len > PromptLookupIndex.hist_cap) (prompt.len - PromptLookupIndex.hist_cap) else 0;
                for (prompt[seed_start..]) |ptok| self.prompt_lookup.push(ptok);
                self.prompt_lookup.push(first_tok);
            }

            var draft_in_flight: bool = false;
            while (stats.generated_tokens < max_new_tokens) {
                // Adaptive passes can verify up to mtp_block_size_max (8) tokens: break to B=1 tail before KV wrap.
                if (@as(u64, @intCast(self.current_position)) + constants.mtp_block_size_max > self.context_tokens_max) break;
                var lookup_hit: bool = false;
                if (self.use_prompt_lookup) {
                    const out_ptr: *[constants.mtp_draft_count_max]i32 = @ptrCast(self.h_lookup_drafts.?);
                    if (self.prompt_lookup.match(out_ptr)) {
                        lookup_hit = true;
                        tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(
                            @ptrCast(self.d_drafts),
                            @ptrCast(self.h_lookup_drafts.?),
                            constants.mtp_draft_count_max * @sizeOf(i32),
                            self.stream,
                        ));
                        tiger.assert_cuda(cuda.squid_cuda_graph_launch(self.verify_b8_graph_exec.?, self.stream));
                        tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));
                        draft_in_flight = false;
                        stats.lookup_steps += 1;
                    }
                }
                if (!lookup_hit) {
                    if (!draft_in_flight) {
                        tiger.assert_cuda(cuda.squid_cuda_graph_launch(self.draft_graph_exec.?, self.stream));
                    }
                    tiger.assert_cuda(cuda.squid_adaptive_graph_launch(self.adaptive_graph.?, self.stream));
                    tiger.assert_cuda(cuda.squid_cuda_event_record(self.done_event, self.stream));
                    // Overlap next round's DSpark draft while host reads verified tokens & emits SSE!
                    tiger.assert_cuda(cuda.squid_cuda_graph_launch(self.draft_graph_exec.?, self.stream));
                    draft_in_flight = true;
                    tiger.assert_cuda(cuda.squid_cuda_event_sync(self.done_event));
                }

                const n_acc_i32: i32 = self.h_num_accepted.?.*;
                const chosen_w_i32: i32 = if (lookup_hit) constants.mtp_block_size_max else self.h_chosen_width.?.*;
                tiger.assert(chosen_w_i32 == 2 or chosen_w_i32 == 4 or chosen_w_i32 == 8);
                tiger.assert(n_acc_i32 >= 1 and n_acc_i32 <= chosen_w_i32);
                const n_acc: u32 = @intCast(n_acc_i32);

                if (self.prefix_cache.enabled and shield_tokens == 0) {
                    var ci: u32 = 0;
                    while (ci < n_acc and self.prefix_cache.session_len < self.context_tokens_max) : (ci += 1) {
                        const fed: i32 = if (ci == 0) prev_fed_tok else self.h_accepted.?[ci - 1];
                        self.prefix_cache.session_tokens[self.prefix_cache.session_len] = fed;
                        self.prefix_cache.session_len += 1;
                    }
                }
                prev_fed_tok = self.h_accepted.?[n_acc - 1];

                stats.spec_steps += 1;
                stats.total_drafts += @intCast(chosen_w_i32 - 1);
                stats.total_accepted += (n_acc - 1);
                self.current_position += n_acc_i32;
                if (self.basin_enabled) self.basin_flush_and_seal_to(@intCast(self.current_position));

                var stop_now: bool = false;
                var idx: u32 = 0;
                while (idx < n_acc and stats.generated_tokens < max_new_tokens) : (idx += 1) {
                    const tok: i32 = self.h_accepted.?[idx];
                    if (self.use_prompt_lookup) self.prompt_lookup.push(tok);
                    if (out_tokens.len > 0) out_tokens[stats.generated_tokens] = tok;
                    stats.generated_tokens += 1;
                    stats.last_token_id = tok;
                    if (on_token) |cb| {
                        if (!cb(callback_context.?, tok)) {
                            stop_now = true;
                            break;
                        }
                    }
                    if (tok == constants.eos_token_id) {
                        stop_now = true;
                        break;
                    }
                }
                if (stop_now) {
                    spec_stopped = true;
                    break;
                }
            }
            // Drain any trailing overlapped draft cleanly before returning
            if (draft_in_flight) {
                tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));
            }
        } else {
            const batch: i32 = @intCast(num_drafts + 1);
            const batch_u: u32 = @intCast(batch);
            while (stats.generated_tokens < max_new_tokens) {
                if (@as(u64, @intCast(self.current_position)) + batch_u > self.context_tokens_max) break;
                if (self.use_graphs) {
                    tiger.assert_cuda(cuda.squid_cuda_graph_launch(self.spec_graph_exec[num_drafts].?, self.stream));
                } else {
                    const ds_ks_const: [constants.mtp_layer_count]?*const anyopaque = .{ self.ds_k_scale[0], self.ds_k_scale[1], self.ds_k_scale[2] };
                    const ds_vs_const: [constants.mtp_layer_count]?*const anyopaque = .{ self.ds_v_scale[0], self.ds_v_scale[1], self.ds_v_scale[2] };
                    cuda.squid_launch_dspark_draft(
                        w.embed.?,
                        w.embed_norm.?,
                        &w.dspark,
                        self.d_anchor,
                        self.d_pos,
                        @intCast(num_drafts),
                        &self.ds_k_cache,
                        &self.ds_v_cache,
                        &ds_ks_const,
                        &ds_vs_const,
                        &self.ds_kv_cap,
                        self.ds_ring_sink,
                        @intFromEnum(self.kv_format),
                        self.split_buf,
                        self.ds_f_ring.?,
                        self.ds_ws,
                        self.d_drafts,
                        null,
                        self.stream,
                    );
                    cuda.squid_launch_assemble_verify_tokens(self.d_anchor, self.d_drafts, self.d_tokens, @intCast(num_drafts), self.stream);
                    self.record_target_forward(batch, true, true);
                    cuda.squid_launch_spec_verify(self.d_next_tokens, self.d_drafts, batch, self.d_accepted, self.d_num_acc, self.d_pos, self.d_anchor, self.stream);
                }

                tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(self.h_num_accepted.?), @ptrCast(self.d_num_acc), @sizeOf(i32), self.stream));
                tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(self.h_accepted.?), @ptrCast(self.d_accepted), @as(usize, @intCast(batch)) * @sizeOf(i32), self.stream));
                tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));

                const n_acc_i32: i32 = self.h_num_accepted.?.*;
                tiger.assert(n_acc_i32 >= 1 and n_acc_i32 <= batch);
                const n_acc: u32 = @intCast(n_acc_i32);

                // The n_acc tokens that were actually fed into the KV cache are [prev_fed_tok, h_accepted[0..n_acc-1]]!
                if (self.prefix_cache.enabled and shield_tokens == 0) {
                    var ci: u32 = 0;
                    while (ci < n_acc and self.prefix_cache.session_len < self.context_tokens_max) : (ci += 1) {
                        const fed: i32 = if (ci == 0) prev_fed_tok else self.h_accepted.?[ci - 1];
                        self.prefix_cache.session_tokens[self.prefix_cache.session_len] = fed;
                        self.prefix_cache.session_len += 1;
                    }
                }
                prev_fed_tok = self.h_accepted.?[n_acc - 1];

                stats.spec_steps += 1;
                stats.total_drafts += num_drafts;
                stats.total_accepted += (n_acc - 1);
                self.current_position += n_acc_i32;
                if (self.basin_enabled) self.basin_flush_and_seal_to(@intCast(self.current_position));

                var stop_now: bool = false;
                var idx: u32 = 0;
                while (idx < n_acc and stats.generated_tokens < max_new_tokens) : (idx += 1) {
                    const tok: i32 = self.h_accepted.?[idx];
                    if (out_tokens.len > 0) out_tokens[stats.generated_tokens] = tok;
                    stats.generated_tokens += 1;
                    stats.last_token_id = tok;
                    if (on_token) |cb| {
                        if (!cb(callback_context.?, tok)) {
                            stop_now = true;
                            break;
                        }
                    }
                    if (tok == constants.eos_token_id) {
                        stop_now = true;
                        break;
                    }
                }
                if (stop_now) {
                    spec_stopped = true;
                    break;
                }
            }
        }
        // Final <= num_drafts tokens near context_tokens_max: finish with exact B=1 steps (committing DSpark)
        // so global KV never wraps onto slot 0 and current_position never overshoots context_tokens_max.
        if (use_mtp and !spec_stopped and stats.generated_tokens < max_new_tokens and @as(u64, @intCast(self.current_position)) < self.context_tokens_max) {
            tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.d_tokens), @ptrCast(&prev_fed_tok), @sizeOf(i32), self.stream));
            while (stats.generated_tokens < max_new_tokens and @as(u64, @intCast(self.current_position)) < self.context_tokens_max) {
                if (self.dcache_tail_on > 0) {
                    const cp: u32 = @intCast(self.current_position);
                    if (@as(u64, cp) + 1 + self.dcache_tail_margin > self.dcache_tail_pos[self.dcache_tail_on - 1]) self.dcache_tail_guard(cp + 1);
                }
                if (self.cpu_moe_layers != 0) cuda.cpu_moe_kick();
                self.dbank_use = self.dbank_layer >= 0 or self.dcache_n > 0;
                self.record_target_forward(1, true, true);
                self.dbank_use = false;
                cuda.squid_launch_inc_pos_and_copy_tok(self.d_pos, &self.d_tokens[0], &self.d_next_tokens[0], self.stream);
                tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(self.h_accepted.?), @ptrCast(self.d_next_tokens), @sizeOf(i32), self.stream));
                self.queue_cpu_moe_err_check();
                if (self.dcache_npend > 0) self.dcache_fill_topup();
                tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));
                self.assert_cpu_moe_ok("decode(spec_tail_b1)");
                if (self.dcache_npend > 0) self.dcache_fill_poll();

                if (self.prefix_cache.enabled and shield_tokens == 0 and self.prefix_cache.session_len < self.context_tokens_max) {
                    self.prefix_cache.session_tokens[self.prefix_cache.session_len] = prev_fed_tok;
                    self.prefix_cache.session_len += 1;
                }
                const tok: i32 = self.h_accepted.?[0];
                prev_fed_tok = tok;
                if (out_tokens.len > 0) out_tokens[stats.generated_tokens] = tok;
                stats.generated_tokens += 1;
                stats.last_token_id = tok;
                self.current_position += 1;
                if (self.basin_enabled) self.basin_flush_and_seal_to(@intCast(self.current_position));
                if (on_token) |cb| {
                    if (!cb(callback_context.?, tok)) break;
                }
                if (tok == constants.eos_token_id) break;
            }
        }
        if (spec_cpu) {
            self.dcache_fill_join();
            if (self.dcache_tail_check) self.dcache_tail_verify();
        }
        stats.decode_ms = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - decode_start_ns)) / 1_000_000.0;

        if (self.prefix_cache.enabled and shield_tokens == 0) {
            self.prefix_cache.gpu_live_at_pos = self.current_position;
            if (self.prefix_cache.session_len >= 128) {
                self.save_local_state_checkpoint(3, self.prefix_cache.session_len);
            } else if (self.basin_enabled) {
                self.basin_flush_partial_tail(self.prefix_cache.session_len);
            }
            const added_since_persist: u32 = if (prompt_len > self.prefix_cache.last_persisted_len)
                (prompt_len - self.prefix_cache.last_persisted_len)
            else
                0;
            if (self.prefix_cache.store.enabled and (added_since_persist >= 1024 or (prompt_len - start_pos) >= 1024)) {
                self.save_live_session_to_store(null);
            }
        }
        self.dcache_restore_persistent(); // queued behind the checkpoint copies; runs while the answer goes out
        self.dcache_holes_restore(); // likewise: the next request's prefill needs whole VRAM banks
        return stats;
    }

    /// Longest prefix the cached session can share once images are taken into account: the placeholder tokens are
    /// the same for every image, so a span must be the same image at the same position on both sides.
    fn image_safe_common(self: *const Engine, common_in: u32) u32 {
        var common = common_in;
        for (self.session_images[0..self.session_image_count]) |si| {
            if (si.start >= common) continue;
            var same = false;
            for (self.images) |im| {
                if (im.start == si.start) {
                    same = (im.hash == si.hash and im.tokens == si.tokens);
                    break;
                }
            }
            if (!same) common = si.start;
        }
        for (self.images) |im| {
            if (im.start >= common) continue;
            var found = false;
            for (self.session_images[0..self.session_image_count]) |si| {
                if (si.start == im.start) {
                    found = true;
                    break;
                }
            }
            if (!found) common = im.start;
        }
        return common;
    }

    /// Embeddings of the images the prefill from `start_pos` reaches. The encoder (when they are not cached) uses
    /// the prefill buffers, like a prefill chunk: the decode bank / cache copies there are gone afterwards.
    fn prepare_images(self: *Engine, start_pos: u32) bool {
        const vis = self.vision.?;
        vis.begin_request();
        const region: *anyopaque = @ptrCast(self.p_tokens);
        const region_end: usize = @intFromPtr(self.arena.base_ptr.?) + @as(usize, @intCast(self.arena.capacity_bytes));
        const have: u64 = region_end - @intFromPtr(region);
        for (self.images, 0..) |*im, k| {
            self.img_rows[k] = null;
            if (im.start + im.tokens <= start_pos) continue;
            self.dbank_valid = false; // as before a prefill chunk: the region holds the decode bank / cache
            self.dcache_fill_join(); // ensure no lazy upload is still writing bank A or holes on aux_stream
            self.dcache_holes_restore();
            self.dcache_valid = false;
            self.img_rows[k] = vis.embeddings(im, region, have, self.stream) orelse return false;
        }
        return true;
    }

    /// Bytes of the prefill buffers (the tail of the runtime arena), which the image encoder borrows.
    pub fn prefill_region_bytes(self: *const Engine) u64 {
        const region_end: usize = @intFromPtr(self.arena.base_ptr.?) + @as(usize, @intCast(self.arena.capacity_bytes));
        return region_end - @intFromPtr(self.p_tokens);
    }

    fn images_overlap(self: *const Engine, pos0: u32, count: u32) bool {
        for (self.images) |im| {
            if (im.start < pos0 + count and pos0 < im.start + im.tokens) return true;
        }
        return false;
    }

    /// Rows [pos0, pos0 + count) of the prompt in `dst` (just embedded): image rows get their embeddings instead
    /// (no token embedding norm, as the reference feeds them).
    fn inject_image_rows(self: *Engine, dst: [*]f32, pos0: u32, count: u32) void {
        for (self.images, 0..) |im, k| {
            const a: u32 = @max(pos0, im.start);
            const b: u32 = @min(pos0 + count, im.start + im.tokens);
            if (a >= b) continue;
            const rows = self.img_rows[k].?; // every image the prefill reaches has them (prepare_images)
            tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(
                @ptrCast(dst + @as(usize, a - pos0) * constants.hidden_dim),
                @ptrCast(rows + @as(usize, a - im.start) * constants.hidden_dim),
                @as(usize, b - a) * constants.hidden_dim * 4,
                self.stream,
            ));
        }
    }

    fn prefill_range(self: *Engine, prompt: []const i32, start_i: u32, end_i: u32, use_mtp: bool, compute_last_lm: bool) u32 {
        tiger.assert(end_i >= start_i);
        self.dcache_holes_restore();
        var i: u32 = start_i;
        // Fast batched Tensor Core + multi-token MoE prefill (chunks of 32..256, multiples of 8)
        while (end_i - i >= 32 and (!compute_last_lm or end_i - i > 32)) {
            const avail: u32 = if (compute_last_lm) (end_i - i - 1) else (end_i - i);
            const chunk: u32 = @min(self.prefill_cap, avail & ~@as(u32, 7));
            if (chunk < 32) break;
            self.prefill_chunk_batched(prompt, i, chunk, use_mtp);
            i += chunk;
        }
        self.stage_lend_end();
        if (self.dcache_tail_on > 0) self.dcache_tail_guard(@max(end_i, self.prefill_guard_hi));
        if (self.basin_enabled) self.basin_seal_and_prime(i);
        if (self.use_graphs and end_i - i >= constants.mtp_block_size_max and !self.images_overlap(i, end_i - i)) {
            const pgraph = self.prefill_b8_graph_exec[if (use_mtp) 1 else 0].?;
            tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.d_pos), @ptrCast(&self.current_position), @sizeOf(i32), self.stream));
            while (i + constants.mtp_block_size_max <= end_i and (!compute_last_lm or i + constants.mtp_block_size_max < end_i)) {
                tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(
                    @ptrCast(self.d_tokens),
                    @ptrCast(prompt[i..].ptr),
                    constants.mtp_block_size_max * @sizeOf(i32),
                    self.stream,
                ));
                tiger.assert_cuda(cuda.squid_cuda_graph_launch(pgraph, self.stream));
                self.current_position += constants.mtp_block_size_max;
                if (self.basin_enabled) self.basin_flush_and_seal_to(@intCast(self.current_position));
                i += constants.mtp_block_size_max;
            }
        }
        while (i < end_i) {
            const batch: u32 = @intCast(tiger.min_u64(constants.mtp_block_size_max, end_i - i));
            const is_last: bool = compute_last_lm and (i + batch == end_i);
            tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.d_tokens), @ptrCast(prompt[i..].ptr), batch * @sizeOf(i32), self.stream));
            tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.d_pos), @ptrCast(&self.current_position), @sizeOf(i32), self.stream));
            self.img_inject_pos = if (self.images_overlap(i, batch)) i else -1;
            self.record_target_forward(@intCast(batch), use_mtp, is_last);
            self.img_inject_pos = -1;
            self.current_position += @intCast(batch);
            if (self.basin_enabled) self.basin_flush_and_seal_to(@intCast(self.current_position));
            i += batch;
        }
        return i;
    }

    fn prefill_final_range(self: *Engine, prompt: []const i32, start_i: u32, prompt_len: u32, use_mtp: bool) u32 {
        tiger.assert(start_i < prompt_len);
        const cpu_tail: bool = self.prefill_cpu_max > 0 and self.cpu_moe_layers != 0 and (self.dbank_layer >= 0 or self.dcache_n > 0);
        // its B <= 8 passes (graph or not) read the VRAM banks whole; the chunks restore the holes themselves
        if (!cpu_tail) self.dcache_holes_restore();
        var i: u32 = start_i;
        const tail_max: u32 = if (cpu_tail) @max(self.prefill_cpu_max, 32) else 32;
        // Fast batched Tensor Core + multi-token MoE prefill leaving 1..31 tokens for final lm_head chunk
        while (prompt_len - i > tail_max) {
            const avail: u32 = prompt_len - i - 1;
            const chunk: u32 = @min(self.prefill_cap, avail & ~@as(u32, 7));
            if (chunk < 32) break;
            self.prefill_chunk_batched(prompt, i, chunk, use_mtp);
            i += chunk;
        }
        self.stage_lend_end();
        if (self.dcache_tail_on > 0) self.dcache_tail_guard(@max(prompt_len, self.prefill_guard_hi));
        if (self.basin_enabled) self.basin_seal_and_prime(i);
        if (cpu_tail) return self.prefill_tail_cpu(prompt, i, prompt_len, use_mtp);
        if (self.use_graphs and prompt_len - i > constants.mtp_block_size_max and !self.images_overlap(i, prompt_len - i)) {
            const pgraph = self.prefill_b8_graph_exec[if (use_mtp) 1 else 0].?;
            tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.d_pos), @ptrCast(&self.current_position), @sizeOf(i32), self.stream));
            while (i + constants.mtp_block_size_max < prompt_len) {
                tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(
                    @ptrCast(self.d_tokens),
                    @ptrCast(prompt[i..].ptr),
                    constants.mtp_block_size_max * @sizeOf(i32),
                    self.stream,
                ));
                tiger.assert_cuda(cuda.squid_cuda_graph_launch(pgraph, self.stream));
                self.current_position += constants.mtp_block_size_max;
                if (self.basin_enabled) self.basin_flush_and_seal_to(@intCast(self.current_position));
                i += constants.mtp_block_size_max;
            }
        }
        var last_batch: u32 = 1;
        while (i < prompt_len) {
            const batch: u32 = @intCast(tiger.min_u64(constants.mtp_block_size_max, prompt_len - i));
            const is_last: bool = (i + batch == prompt_len);
            tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.d_tokens), @ptrCast(prompt[i..].ptr), batch * @sizeOf(i32), self.stream));
            tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.d_pos), @ptrCast(&self.current_position), @sizeOf(i32), self.stream));
            self.img_inject_pos = if (self.images_overlap(i, batch)) i else -1;
            self.record_target_forward(@intCast(batch), use_mtp, is_last);
            self.img_inject_pos = -1;
            self.current_position += @intCast(batch);
            if (self.basin_enabled) self.basin_flush_and_seal_to(@intCast(self.current_position));
            i += batch;
            last_batch = batch;
        }
        return last_batch;
    }

    /// Fork: the passes of <= 8 tokens that end a prompt, on the CPU + GPU decode path. Upstream runs them on the GPU
    /// banks, so each pass streams its routed host experts over PCIe (~250 ms for 8 tokens). Here the decode cache is
    /// set up first (lazy: experts whose copies haven't landed run on the CPU) and each pass is a verify-style pass:
    /// the CPU computes the host experts from RAM, the GPU the cached ones and the VRAM layers. Returns the size of
    /// the last pass, like prefill_final_range.
    fn prefill_tail_cpu(self: *Engine, prompt: []const i32, start_i: u32, prompt_len: u32, use_mtp: bool) u32 {
        self.dcache_lazy_armed = true;
        self.ensure_decode_bank();
        self.dcache_lazy_armed = false;
        var i: u32 = start_i;
        var last_batch: u32 = 1;
        while (i < prompt_len) {
            const batch: u32 = @intCast(tiger.min_u64(constants.mtp_block_size_max, prompt_len - i));
            const is_last: bool = (i + batch == prompt_len);
            if (self.dcache_tail_on > 0) { // a pass writes KV positions [cp, cp + batch)
                const cp: u32 = @intCast(self.current_position);
                if (@as(u64, cp) + batch + self.dcache_tail_margin > self.dcache_tail_pos[self.dcache_tail_on - 1]) self.dcache_tail_guard(cp + batch);
            }
            tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.d_tokens), @ptrCast(prompt[i..].ptr), batch * @sizeOf(i32), self.stream));
            tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.d_pos), @ptrCast(&self.current_position), @sizeOf(i32), self.stream));
            self.img_inject_pos = if (self.images_overlap(i, batch)) i else -1;
            cuda.cpu_moe_kick();
            self.dbank_use = true;
            self.record_target_forward(@intCast(batch), use_mtp, is_last);
            self.dbank_use = false;
            self.img_inject_pos = -1;
            self.queue_cpu_moe_err_check();
            if (self.dcache_npend > 0) self.dcache_fill_topup();
            tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));
            self.assert_cpu_moe_ok("prefill_tail_cpu");
            if (self.dcache_npend > 0) self.dcache_fill_poll();
            self.current_position += @intCast(batch);
            if (self.basin_enabled) self.basin_flush_and_seal_to(@intCast(self.current_position));
            i += batch;
            last_batch = batch;
        }
        return last_batch;
    }

    /// Execute one batched prefill chunk of `chunk_len` tokens (multiple of 8, 32..256).
    /// Uses cuBLAS FP16 Tensor Cores for dense/router GEMMs and multi-token half2 MoE kernels,
    /// while keeping sconv/attention/depth-norm/dspark_commit 100% exact via 8-token sub-slices.
    fn prefill_chunk_batched(self: *Engine, prompt: []const i32, start_i: u32, chunk_len: u32, commit_dspark: bool) void {
        tiger.assert(chunk_len >= 8 and chunk_len <= self.prefill_cap and (chunk_len % 8 == 0));
        self.dbank_valid = false; // the prefill buffers hold the decode bank / cache between prefills
        self.dcache_fill_join(); // ensure no lazy upload is still writing bank A / holes / tails on aux_stream
        self.dcache_holes_restore();
        self.dcache_valid = false;
        if (self.dcache_tail_on > 0) {
            const need_hi: u32 = @max(start_i + chunk_len, self.prefill_guard_hi);
            if (self.dcache_tail_count(need_hi) < self.dcache_tail_on) self.dcache_tail_guard(need_hi);
        }
        self.stage_lend(chunk_len);
        if (self.stage_lent > 0) tiger.assert(@as(u64, start_i) + chunk_len + self.dcache_tail_margin <= self.dcache_tail_pos[self.stage_lent - 1]);
        const w = self.weights.?;
        const b_i32: i32 = @intCast(chunk_len);
        const b_usize: usize = chunk_len;
        const n_sub: usize = chunk_len / 8;

        var h_pos_vec: [prefill_sub_chunks_max]i32 = undefined;
        var s: usize = 0;
        while (s < n_sub) : (s += 1) {
            h_pos_vec[s] = self.current_position + @as(i32, @intCast(s * 8));
        }
        tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.p_pos_vec), @ptrCast(&h_pos_vec), n_sub * @sizeOf(i32), self.stream));
        tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.p_tokens), @ptrCast(prompt[start_i..].ptr), b_usize * @sizeOf(i32), self.stream));

        cuda.squid_launch_embed_norm(w.embed.?, w.embed_norm.?, self.p_tokens, self.p_hidden, b_i32, self.stream);
        if (self.images.len > 0) self.inject_image_rows(self.p_hidden, start_i, chunk_len);

        var block_count: i32 = 0;
        var has_prior: bool = false;
        var prev_mlp_pending: bool = false;

        const prof_on: bool = (tiger.getenv("SQUID_PROF_PREFILL") != null and start_i == 0);
        var t_pre: u64 = 0;
        var t_dense: u64 = 0;
        var t_attn: u64 = 0;
        var t_post: u64 = 0;
        var t_moe: u64 = 0;
        var t_commit: u64 = 0;
        var t_mark: u64 = if (prof_on) blk: {
            tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));
            break :blk tiger.clock_monotonic_ns();
        } else 0;

        var vi: u32 = 0;
        while (vi < constants.visit_count) : (vi += 1) {
            const v = self.schedule[vi];
            const l: u32 = v.physical_layer;
            const lw: *const weights_mod.LayerWeights = &w.layers[l];

            var capture_prelude: bool = false;
            if (v.is_loop and l == constants.loop_start_layer) {
                if (v.pass_index == 0) {
                    capture_prelude = true;
                } else {
                    cuda.squid_launch_extract_block(self.p_blocks, 4, 2, self.p_saved, b_i32, self.stream);
                    cuda.squid_launch_rmsnorm(self.p_hidden, null, self.p_prior_last, b_i32, constants.hidden_dim, constants.hidden_dim, constants.rms_eps, self.stream);
                    tiger.assert_cuda(cuda.squid_cuda_memcpy_d2d_async(@ptrCast(self.p_hidden), @ptrCast(self.p_prelude), b_usize * constants.hidden_dim * 4, self.stream));
                    block_count = 1;
                    has_prior = true;
                }
            }
            const use_prior: bool = v.is_loop and has_prior;
            const tap_slot: i32 = if (!commit_dspark) -1 else if (vi == constants.mtp_target_visits[0]) 0 else if (vi == constants.mtp_target_visits[1]) 1 else if (vi == constants.mtp_target_visits[2]) 2 else -1;

            const distinct_inputs: bool = v.is_global or use_prior;
            const is_block_start: bool = (l % constants.block_layer_count == 0);

            // 1. BATCHED Pre-attention sconv + depth-norm + optional cross-pass controller (B = chunk_len!)
            if (prev_mlp_pending) {
                const prev_lw: *const weights_mod.LayerWeights = &w.layers[self.schedule[vi - 1].physical_layer];
                const abl = ablation_slice(w, true, vi - 1);
                cuda.squid_launch_prefill_sconv_post_res(
                    self.p_moe_slot_out,
                    1,
                    prev_lw.mlp_sconv_w.?,
                    self.mlp_ring[vi - 1],
                    self.p_residual,
                    self.p_hidden,
                    if (capture_prelude) self.p_prelude else null,
                    null,
                    null,
                    0,
                    0,
                    b_i32,
                    &self.p_pos_vec[0],
                    abl.r,
                    abl.d,
                    abl.p,
                    self.stream,
                );
                if (tap_slot >= 0) {
                    cuda.squid_launch_prefill_copy_taps(self.p_hidden, self.p_taps, tap_slot, b_i32, self.stream);
                }
            }
            prev_mlp_pending = false;

            var n0: ?*const anyopaque = null;
            var n1: ?*const anyopaque = null;
            var n2: ?*const anyopaque = null;
            var o0: ?[*]f32 = null;
            var o1: ?[*]f32 = null;
            var o2: ?[*]f32 = null;
            var oh0: ?*anyopaque = null;
            var oh1: ?*anyopaque = null;
            var oh2: ?*anyopaque = null;
            var n_out: i32 = 1;

            if (!distinct_inputs) {
                n0 = lw.attn_norm;
                o0 = self.p_attn_in[0];
                oh0 = self.p_attn_in_h[0];
                n_out = 1;
            } else if (v.is_global and !use_prior) {
                n0 = lw.q_in_norm;
                n1 = lw.k_in_norm;
                n2 = lw.v_in_norm;
                o0 = self.p_attn_in[0];
                o1 = self.p_attn_in[1];
                o2 = self.p_attn_in[2];
                oh0 = self.p_attn_in_h[0];
                oh1 = self.p_attn_in_h[1];
                oh2 = self.p_attn_in_h[2];
                n_out = 3;
            } else if (v.is_global) {
                o0 = self.p_attn_in[0];
                o1 = self.p_attn_in[1];
                o2 = self.p_attn_in[2];
                n_out = 3;
            } else {
                o0 = self.p_mlp_in;
                n_out = 1;
            }

            cuda.squid_launch_fused_depth_norm(
                self.p_hidden,
                if (is_block_start) self.p_partial else null,
                self.p_blocks,
                block_count,
                if (l > 0) w.attn_queries[l - 1] else null,
                n0,
                n1,
                n2,
                o0,
                o1,
                o2,
                oh0,
                oh1,
                oh2,
                n_out,
                b_i32,
                self.stream,
            );

            if (use_prior) {
                const loc: usize = l - constants.loop_start_layer;
                const cp_q: [3][*]const f32 = .{
                    w.cross_pass_queries.? + (2 * loc) * constants.hidden_dim,
                    w.cross_pass_kv_queries.? + (2 * loc) * constants.hidden_dim,
                    w.cross_pass_kv_queries.? + (2 * loc + 1) * constants.hidden_dim,
                };
                const pnorms: [3]*const anyopaque = .{
                    (if (v.is_global) lw.q_in_norm else lw.attn_norm).?,
                    (if (v.is_global) lw.k_in_norm else lw.attn_norm).?,
                    (if (v.is_global) lw.v_in_norm else lw.attn_norm).?,
                };
                var cs: usize = 0;
                while (cs < 3) : (cs += 1) {
                    const x_in = if (v.is_global) self.p_attn_in[cs] else self.p_mlp_in;
                    cuda.squid_launch_prefill_controller_one(
                        x_in,
                        self.p_saved,
                        self.p_prior_last,
                        cp_q[cs],
                        &lw.ctrl[cs],
                        pnorms[cs],
                        self.p_attn_in[cs],
                        self.p_attn_in_h[cs],
                        self.p_ctrl_msg,
                        self.p_ctrl_cat_h,
                        self.p_ctrl_d,
                        self.p_ctrl_d_h,
                        self.p_ctrl_f,
                        self.p_ctrl_g,
                        self.p_w_f16,
                        b_i32,
                        self.stream,
                    );
                }
            }
            if (prof_on) {
                tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));
                const now = tiger.clock_monotonic_ns();
                t_pre += now - t_mark;
                t_mark = now;
            }

            // 2. BATCHED cuBLAS FP16 Tensor Core Attention Projections (B = chunk_len!)
            const in_qh = self.p_attn_in_h[0];
            const in_kh = if (distinct_inputs) self.p_attn_in_h[1] else self.p_attn_in_h[0];
            const in_vh = if (distinct_inputs) self.p_attn_in_h[2] else self.p_attn_in_h[0];
            cuda.squid_launch_prefill_gemm_h(&lw.w_qrgs, in_qh, self.p_qrgs, self.p_w_f16, b_i32, self.stream);
            cuda.squid_launch_prefill_gemm_h(&lw.w_k, in_kh, self.p_k_proj, self.p_w_f16, b_i32, self.stream);
            cuda.squid_launch_prefill_gemm_h(&lw.w_v, in_vh, self.p_v_proj, self.p_w_f16, b_i32, self.stream);
            if (prof_on) {
                tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));
                const now = tiger.clock_monotonic_ns();
                t_dense += now - t_mark;
                t_mark = now;
            }

            // 3. BATCHED Causal sconv + KV store + Blackwell Tensor Core FlashAttention!
            // Global layers: 1-shot batched B<=512 (Q_TOK=32 -> 96 queries/CTA, 128 CTAs = 1 wave!).
            // Local layers: B_sub<=256 (Q_TOK=16 -> 48 queries/CTA, 128 CTAs = 1 wave, 100% ring-safe with kv_cap=1280!).
            if (v.is_global and self.basin_enabled) {
                const gi: usize = @intCast(self.basin_visit_to_g[vi]);
                const pa = constants.vram_alignment_bytes;
                const base: usize = @intFromPtr(self.p_moe_act_h);
                const o_bytes: u64 = tiger.align_up_u64(@as(u64, self.prefill_cap) * constants.query_dim * 4, pa);
                const md_bytes: u64 = tiger.align_up_u64(@as(u64, self.prefill_cap) * constants.head_count * 4, pa);
                const o_acc: [*]f32 = @ptrFromInt(base);
                const m_acc: [*]f32 = @ptrFromInt(base + @as(usize, @intCast(o_bytes)));
                const d_acc: [*]f32 = @ptrFromInt(base + @as(usize, @intCast(o_bytes + md_bytes)));
                const t_off0: u64 = o_bytes + 2 * md_bytes;
                const tk_bytes: u64 = tiger.align_up_u64(@as(u64, basin_prefill_tile_toks) * (constants.kv_dim / 2), pa);
                const ts_bytes: u64 = tiger.align_up_u64(@as(u64, basin_prefill_tile_toks) * constants.kv_q4_scales_per_token * 2, pa);
                const tile_k: *anyopaque = @ptrFromInt(base + @as(usize, @intCast(t_off0)));
                const tile_v: *anyopaque = @ptrFromInt(base + @as(usize, @intCast(t_off0 + tk_bytes)));
                const tile_ks: *anyopaque = @ptrFromInt(base + @as(usize, @intCast(t_off0 + 2 * tk_bytes)));
                const tile_vs: *anyopaque = @ptrFromInt(base + @as(usize, @intCast(t_off0 + 2 * tk_bytes + ts_bytes)));

                // 1. Write chunk [0..chunk_len) linearly into VRAM tile_k/v (kv_cap = -1 preserves exact log-pos tau!)
                cuda.squid_launch_prefill_global_sconv_prep_store(
                    self.p_qrgs,
                    self.p_k_proj,
                    self.p_v_proj,
                    in_kh,
                    in_vh,
                    lw.k_sconv_w.?,
                    lw.v_sconv_w.?,
                    lw.k_sconv_proj.?,
                    lw.v_sconv_proj.?,
                    self.k_ring[vi],
                    self.v_ring[vi],
                    lw.q_clip_scale.?,
                    lw.rel_clip_scale.?,
                    tile_k,
                    tile_v,
                    tile_ks,
                    tile_vs,
                    @intFromEnum(constants.KVFormat.q4),
                    -1,
                    self.p_ctrl_d,
                    self.p_w_f16,
                    b_i32,
                    &self.p_pos_vec[0],
                    self.stream,
                );
                // 2. Snapshot last token's Q of this chunk for post-prefill hot-slab priming
                const last_q_ptr = self.p_qrgs + @as(usize, chunk_len - 1) * constants.qrgs_out_dim;
                cuda.squid_launch_basin_snapshot_q(last_q_ptr, self.basin_q_snap[gi], 1, self.stream);

                // 3. DMA [0..chunk_len) from VRAM staging to pinned host cold KV (13.3 GB/s coalesced!)
                const c_k_bytes: usize = @as(usize, chunk_len) * (constants.kv_dim / 2);
                const c_s_bytes: usize = @as(usize, chunk_len) * constants.kv_q4_scales_per_token * 2;
                const h_k_off: usize = @as(usize, start_i) * (constants.kv_dim / 2);
                const h_s_off: usize = @as(usize, start_i) * constants.kv_q4_scales_per_token * 2;
                tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(self.basin_host_k_h[gi] + h_k_off), tile_k, c_k_bytes, self.stream));
                tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(self.basin_host_v_h[gi] + h_k_off), tile_v, c_k_bytes, self.stream));
                tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(self.basin_host_ks_h[gi] + h_s_off), tile_ks, c_s_bytes, self.stream));
                tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(self.basin_host_vs_h[gi] + h_s_off), tile_vs, c_s_bytes, self.stream));

                // 4. Copy trailing min(chunk_len, basin_tail_cap) tokens into VRAM tail_ring[vi]
                const keep_n: u32 = @min(chunk_len, basin_tail_cap);
                const skip_n: u32 = chunk_len - keep_n;
                const sk_off: usize = @as(usize, skip_n) * (constants.kv_dim / 2);
                const ss_off: usize = @as(usize, skip_n) * constants.kv_q4_scales_per_token * 2;
                cuda.squid_launch_basin_copy_q4_to_ring(
                    @ptrFromInt(@intFromPtr(tile_k) + sk_off),
                    @ptrFromInt(@intFromPtr(tile_v) + sk_off),
                    @ptrFromInt(@intFromPtr(tile_ks) + ss_off),
                    @ptrFromInt(@intFromPtr(tile_vs) + ss_off),
                    self.k_cache[vi].?,
                    self.v_cache[vi].?,
                    self.k_scale[vi].?,
                    self.v_scale[vi].?,
                    @intCast(start_i + skip_n),
                    @intCast(keep_n),
                    @intCast(basin_tail_cap),
                    self.stream,
                );

                // 5. Exact dense global prefill via 8K-token tiles staged in p_moe_act_h (0 extra VRAM!)
                const total_kv: u32 = start_i + chunk_len;
                var kv_base: u32 = 0;
                while (kv_base < total_kv) {
                    const tlen: u32 = @min(basin_prefill_tile_toks, total_kv - kv_base);
                    const is_first: i32 = if (kv_base == 0) 1 else 0;
                    const is_last: i32 = if (kv_base + tlen >= total_kv) 1 else 0;
                    // On chunk 0 (start_i == 0, total_kv <= tile_toks), tile_k/v already hold [0..total_kv)!
                    if (!(start_i == 0 and kv_base == 0 and total_kv <= basin_prefill_tile_toks)) {
                        const tk_copy: usize = @as(usize, tlen) * (constants.kv_dim / 2);
                        const ts_copy: usize = @as(usize, tlen) * constants.kv_q4_scales_per_token * 2;
                        const bk_off: usize = @as(usize, kv_base) * (constants.kv_dim / 2);
                        const bs_off: usize = @as(usize, kv_base) * constants.kv_q4_scales_per_token * 2;
                        tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(tile_k, @ptrCast(self.basin_host_k_h[gi] + bk_off), tk_copy, self.stream));
                        tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(tile_v, @ptrCast(self.basin_host_v_h[gi] + bk_off), tk_copy, self.stream));
                        tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(tile_ks, @ptrCast(self.basin_host_ks_h[gi] + bs_off), ts_copy, self.stream));
                        tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(tile_vs, @ptrCast(self.basin_host_vs_h[gi] + bs_off), ts_copy, self.stream));
                    }
                    cuda.squid_launch_basin_prefill_flash_attn_tiled(
                        self.p_qrgs,
                        lw.rel_logits_proj.?,
                        tile_k,
                        tile_v,
                        tile_ks,
                        tile_vs,
                        @intCast(kv_base),
                        @intCast(tlen),
                        is_first,
                        is_last,
                        o_acc,
                        m_acc,
                        d_acc,
                        self.p_attn_gated_h,
                        b_i32,
                        &self.p_pos_vec[0],
                        self.stream,
                    );
                    kv_base += tlen;
                }
            } else if (v.is_global) {
                cuda.squid_launch_prefill_global_sconv_prep_store(
                    self.p_qrgs,
                    self.p_k_proj,
                    self.p_v_proj,
                    in_kh,
                    in_vh,
                    lw.k_sconv_w.?,
                    lw.v_sconv_w.?,
                    lw.k_sconv_proj.?,
                    lw.v_sconv_proj.?,
                    self.k_ring[vi],
                    self.v_ring[vi],
                    lw.q_clip_scale.?,
                    lw.rel_clip_scale.?,
                    self.k_cache[vi].?,
                    self.v_cache[vi].?,
                    self.k_scale[vi],
                    self.v_scale[vi],
                    @intFromEnum(self.kv_format),
                    self.kv_cap[vi],
                    self.p_ctrl_d,
                    self.p_w_f16,
                    b_i32,
                    &self.p_pos_vec[0],
                    self.stream,
                );
                cuda.squid_launch_prefill_flash_attn_tc(
                    self.p_qrgs,
                    lw.rel_logits_proj.?,
                    self.k_cache[vi].?,
                    self.v_cache[vi].?,
                    self.k_scale[vi],
                    self.v_scale[vi],
                    @intFromEnum(self.kv_format),
                    self.p_attn_gated_h,
                    self.kv_cap[vi],
                    0,
                    b_i32,
                    &self.p_pos_vec[0],
                    self.stream,
                );
            } else {
                var off_u32: u32 = 0;
                while (off_u32 < chunk_len) {
                    const sub_b: u32 = @min(prefill_local_attn_sub, chunk_len - off_u32);
                    const off: usize = off_u32;
                    const d_pos_sub: *const i32 = &self.p_pos_vec[off / 8];
                    const qrgs_sub = self.p_qrgs + off * constants.qrgs_out_dim;
                    const k_sub = self.p_k_proj + off * constants.kv_dim;
                    const v_sub = self.p_v_proj + off * constants.kv_dim;

                    cuda.squid_launch_prefill_local_sconv_prep_store(
                        qrgs_sub,
                        k_sub,
                        v_sub,
                        lw.k_sconv_w.?,
                        lw.v_sconv_w.?,
                        self.k_ring[vi],
                        self.v_ring[vi],
                        lw.q_clip_scale.?,
                        lw.rel_clip_scale.?,
                        self.k_cache[vi].?,
                        self.v_cache[vi].?,
                        self.k_scale[vi],
                        self.v_scale[vi],
                        @intFromEnum(self.local_kv_format),
                        self.kv_cap[vi],
                        @intCast(sub_b),
                        d_pos_sub,
                        self.stream,
                    );

                    cuda.squid_launch_prefill_flash_attn_tc(
                        qrgs_sub,
                        lw.rel_logits_proj.?,
                        self.k_cache[vi].?,
                        self.v_cache[vi].?,
                        self.k_scale[vi],
                        self.v_scale[vi],
                        @intFromEnum(self.local_kv_format),
                        offset_f16_ptr(self.p_attn_gated_h, off * constants.query_dim),
                        self.kv_cap[vi],
                        constants.swa_window_tokens,
                        @intCast(sub_b),
                        d_pos_sub,
                        self.stream,
                    );
                    off_u32 += sub_b;
                }
            }
            if (prof_on) {
                tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));
                const now = tiger.clock_monotonic_ns();
                t_attn += now - t_mark;
                t_mark = now;
            }

            // 4. BATCHED cuBLAS FP16 Tensor Core O Projection (B = chunk_len!)
            cuda.squid_launch_prefill_gemm_h(&lw.w_o, self.p_attn_gated_h, self.p_o_proj, self.p_w_f16, b_i32, self.stream);
            if (w.uncensor_dirs) |ud| cuda.squid_launch_dir_project(self.p_o_proj, ud + @as(usize, l) * constants.hidden_dim, b_i32, self.stream);
            if (prof_on) {
                tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));
                const now = tiger.clock_monotonic_ns();
                t_dense += now - t_mark;
                t_mark = now;
            }

            // 5. BATCHED Attn post sconv + residual + MLP depth-norm (+ optional MLP controller) (B = chunk_len!)
            const is_boundary: bool = (l % constants.block_layer_count == 0);
            const attn_abl = ablation_slice(w, false, vi);
            cuda.squid_launch_prefill_sconv_post_res(
                self.p_o_proj,
                0,
                lw.attn_sconv_w.?,
                self.attn_ring[vi],
                self.p_hidden,
                self.p_residual,
                null,
                self.p_blocks,
                self.p_partial,
                block_count,
                if (is_boundary) 1 else 0,
                b_i32,
                &self.p_pos_vec[0],
                attn_abl.r,
                attn_abl.d,
                attn_abl.p,
                self.stream,
            );
            if (is_boundary) block_count += 1;

            cuda.squid_launch_fused_depth_norm(
                self.p_residual,
                null,
                self.p_blocks,
                block_count,
                w.mlp_queries[l],
                if (use_prior) null else lw.mlp_norm,
                null,
                null,
                if (use_prior) self.p_mlp_in else self.p_mlp_normed,
                null,
                null,
                if (use_prior) null else self.p_mlp_normed_h,
                null,
                null,
                1,
                b_i32,
                self.stream,
            );

            if (use_prior) {
                const loc: usize = l - constants.loop_start_layer;
                cuda.squid_launch_prefill_controller_one(
                    self.p_mlp_in,
                    self.p_saved,
                    self.p_prior_last,
                    w.cross_pass_queries.? + (2 * loc + 1) * constants.hidden_dim,
                    &lw.ctrl[3],
                    lw.mlp_norm.?,
                    self.p_mlp_normed,
                    self.p_mlp_normed_h,
                    self.p_ctrl_msg,
                    self.p_ctrl_cat_h,
                    self.p_ctrl_d,
                    self.p_ctrl_d_h,
                    self.p_ctrl_f,
                    self.p_ctrl_g,
                    self.p_w_f16,
                    b_i32,
                    self.stream,
                );
            }
            if (prof_on) {
                tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));
                const now = tiger.clock_monotonic_ns();
                t_post += now - t_mark;
                t_mark = now;
            }

            // 6. BATCHED MoE Router (cuBLAS TC) + Counting Sort + Multi-Token MoE w13 & w2 (B = chunk_len!)
            const router_lw: cuda.CLinearWeight = if (w.mode == .nvfp4)
                lw.router_nvfp4
            else
                .{
                    .kind = @intFromEnum(constants.WeightKind.bf16),
                    .rows = constants.expert_count,
                    .cols = constants.hidden_dim,
                    .data = lw.router_w,
                };
            cuda.squid_launch_prefill_gemm_h(&router_lw, self.p_mlp_normed_h, self.p_router_logits, self.p_w_f16, b_i32, self.stream);
            cuda.squid_launch_prefill_route_and_sort(
                self.p_router_logits,
                lw.router_bias.?,
                self.p_route_ids,
                self.p_route_w,
                self.p_exp_offsets,
                self.p_sorted_tok,
                self.p_sorted_slot,
                self.p_sorted_w,
                b_i32,
                self.stream,
            );
            cuda.squid_launch_prefill_moe_gate_up_h(
                &lw.w13,
                self.p_mlp_normed_h,
                self.p_exp_offsets,
                self.p_sorted_tok,
                self.p_sorted_slot,
                self.p_moe_act_h,
                b_i32,
                self.stream,
            );
            cuda.squid_launch_prefill_moe_down_h(
                &lw.w2,
                self.p_moe_act_h,
                self.p_exp_offsets,
                self.p_sorted_tok,
                self.p_sorted_slot,
                self.p_sorted_w,
                self.p_moe_slot_out,
                b_i32,
                self.stream,
            );
            if (w.uncensor_dirs) |ud| cuda.squid_launch_dir_project(self.p_moe_slot_out, ud + @as(usize, l) * constants.hidden_dim, b_i32 * @as(i32, constants.top_k_experts), self.stream);
            if (prof_on) {
                tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));
                const now = tiger.clock_monotonic_ns();
                t_moe += now - t_mark;
                t_mark = now;
            }

            if (vi == 17 or vi == 29) {
                const mlp_abl = ablation_slice(w, true, vi);
                cuda.squid_launch_prefill_sconv_post_res(
                    self.p_moe_slot_out,
                    1,
                    lw.mlp_sconv_w.?,
                    self.mlp_ring[vi],
                    self.p_residual,
                    self.p_hidden,
                    null,
                    null,
                    null,
                    0,
                    0,
                    b_i32,
                    &self.p_pos_vec[0],
                    mlp_abl.r,
                    mlp_abl.d,
                    mlp_abl.p,
                    self.stream,
                );
                prev_mlp_pending = false;
            } else {
                prev_mlp_pending = true;
            }
        }

        // Visit 47 final MLP post + DSpark commit
        const last_lw = &w.layers[self.schedule[constants.visit_count - 1].physical_layer];
        const last_mlp_abl = ablation_slice(w, true, constants.visit_count - 1);
        cuda.squid_launch_prefill_sconv_post_res(
            self.p_moe_slot_out,
            1,
            last_lw.mlp_sconv_w.?,
            self.mlp_ring[constants.visit_count - 1],
            self.p_residual,
            self.p_hidden,
            null,
            null,
            null,
            0,
            0,
            b_i32,
            &self.p_pos_vec[0],
            last_mlp_abl.r,
            last_mlp_abl.d,
            last_mlp_abl.p,
            self.stream,
        );
        cuda.squid_launch_fused_depth_norm(
            self.p_hidden,
            null,
            self.p_blocks,
            block_count,
            w.output_query,
            w.final_norm,
            null,
            null,
            self.p_mlp_normed,
            null,
            null,
            null,
            null,
            null,
            1,
            b_i32,
            self.stream,
        );
        if (commit_dspark) {
            cuda.squid_launch_prefill_copy_taps(self.p_mlp_normed, self.p_taps, 3, b_i32, self.stream);
            s = 0;
            while (s < n_sub) : (s += 1) {
                const d_pos_sub: *const i32 = &self.p_pos_vec[s];
                cuda.squid_launch_dspark_commit(
                    &w.dspark,
                    self.p_taps + (s * 4) * 8 * constants.hidden_dim,
                    &self.ds_k_cache,
                    &self.ds_v_cache,
                    &self.ds_k_scale,
                    &self.ds_v_scale,
                    &self.ds_kv_cap,
                    self.ds_ring_sink,
                    @intFromEnum(self.kv_format),
                    self.ds_f_ring.?,
                    self.ds_mix,
                    self.ds_kv,
                    8,
                    d_pos_sub,
                    self.stream,
                );
            }
        }
        if (prof_on) {
            tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));
            t_commit = tiger.clock_monotonic_ns() - t_mark;
            const tot_ms = @as(f64, @floatFromInt(t_pre + t_dense + t_attn + t_post + t_moe + t_commit)) / 1e6;
            tiger.print_stdout(
                "[prof-prefill B={d}] total={d:.2}ms ({d:.0} tok/s) | pre_sub={d:.2}ms dense_tc={d:.2}ms attn_sub={d:.2}ms post_sub={d:.2}ms moe={d:.2}ms commit={d:.2}ms\n",
                .{
                    chunk_len,
                    tot_ms,
                    @as(f64, @floatFromInt(chunk_len)) * 1000.0 / tot_ms,
                    @as(f64, @floatFromInt(t_pre)) / 1e6,
                    @as(f64, @floatFromInt(t_dense)) / 1e6,
                    @as(f64, @floatFromInt(t_attn)) / 1e6,
                    @as(f64, @floatFromInt(t_post)) / 1e6,
                    @as(f64, @floatFromInt(t_moe)) / 1e6,
                    @as(f64, @floatFromInt(t_commit)) / 1e6,
                },
            );
        }
        self.current_position += b_i32;
    }

    /// Long-context latency microbenchmark at simulated KV position `sim_pos`.
    pub fn bench_step_at_pos(self: *Engine, sim_pos_in: i32, num_drafts: u32, iterations: u32) f64 {
        tiger.assert(iterations > 0 and iterations <= 256);
        const w = self.weights.?;
        const use_mtp: bool = (num_drafts > 0 and w.dspark.loaded != 0);
        const max_allowed: i32 = @as(i32, @intCast(self.context_tokens_max)) - @as(i32, @intCast(iterations * constants.mtp_block_size_max)) - 32;
        var sim_pos: i32 = sim_pos_in;
        if (sim_pos > max_allowed) sim_pos = tiger.max_i32(0, max_allowed);

        self.reset();
        self.stage_lend_end();
        const step_toks: u32 = if (use_mtp) (num_drafts + 1) else 1;
        if (self.dcache_tail_pos.len > 0) {
            // decode at sim_pos (+ iterations * step_toks); the memset below also clears the tail slots: re-upload the usable ones
            self.reset_decode_cache_session(@as(u32, @intCast(sim_pos)) + iterations * step_toks + 8);
            for (0..self.dcache_tail_pos.len) |t| self.dcache_loaded[self.dcache_tb + t - self.dcache_na] = 0xffff;
            self.dcache_valid = false;
        }

        // Zero-init global KV caches so synthetic reads are strictly finite (zero NaN)
        var vi: u32 = 0;
        while (vi < constants.visit_count) : (vi += 1) {
            if (!self.schedule[vi].is_global) continue;
            const cap: u64 = @intCast(self.kv_cap[vi]);
            const data_bytes: usize = @intCast(switch (self.kv_format) {
                .bf16 => cap * constants.kv_dim * 2,
                .fp8 => cap * constants.kv_dim,
                .q4, .wht_q4 => cap * (constants.kv_dim / 2),
            });
            tiger.assert_cuda(cuda.squid_cuda_memset_async(self.k_cache[vi].?, 0, data_bytes, self.stream));
            tiger.assert_cuda(cuda.squid_cuda_memset_async(self.v_cache[vi].?, 0, data_bytes, self.stream));
            if (self.k_scale[vi]) |ks| {
                const scale_bytes: usize = @intCast(if (self.kv_format == .fp8)
                    cap * constants.kv_head_count * 2
                else
                    cap * constants.kv_q4_scales_per_token * 2);
                tiger.assert_cuda(cuda.squid_cuda_memset_async(ks, 0, scale_bytes, self.stream));
                tiger.assert_cuda(cuda.squid_cuda_memset_async(self.v_scale[vi].?, 0, scale_bytes, self.stream));
            }
        }
        if (self.basin_enabled) {
            // Zero host cold KV + VRAM hot slabs, seal Quest INT8 blocks through the benchmark window, and prime hot slots at sim_pos.
            const init_toks: u32 = @min(self.context_tokens_max, @as(u32, @intCast(sim_pos)) + iterations * step_toks + 16);
            const hk_zero_bytes: usize = @as(usize, init_toks) * (constants.kv_dim / 2);
            const hs_zero_bytes: usize = @as(usize, init_toks) * constants.kv_q4_scales_per_token * 2;
            const n_kv: u64 = constants.kv_head_count;
            const w_tok64: u64 = @as(u64, self.basin_cfg.w_blks) * basin_block_tokens;
            const hot_data_bytes: usize = @intCast(n_kv * w_tok64 * (constants.head_dim / 2));
            const hot_scale_bytes: usize = @intCast(n_kv * w_tok64 * constants.kv_q4_groups_per_head * 2);
            const seal_blks: u32 = init_toks >> 4;
            var gi: usize = 0;
            while (gi < basin_global_visit_count) : (gi += 1) {
                @memset(self.basin_host_k_h[gi][0..hk_zero_bytes], 0);
                @memset(self.basin_host_v_h[gi][0..hk_zero_bytes], 0);
                @memset(self.basin_host_ks_h[gi][0..hs_zero_bytes], 0);
                @memset(self.basin_host_vs_h[gi][0..hs_zero_bytes], 0);
                tiger.assert_cuda(cuda.squid_cuda_memset_async(self.basin_hot_k[gi].?, 0, hot_data_bytes, self.stream));
                tiger.assert_cuda(cuda.squid_cuda_memset_async(self.basin_hot_v[gi].?, 0, hot_data_bytes, self.stream));
                tiger.assert_cuda(cuda.squid_cuda_memset_async(self.basin_hot_ks[gi].?, 0, hot_scale_bytes, self.stream));
                tiger.assert_cuda(cuda.squid_cuda_memset_async(self.basin_hot_vs[gi].?, 0, hot_scale_bytes, self.stream));
                if (seal_blks > 0) {
                    cuda.squid_launch_basin_seal_quest_from_q4(
                        self.basin_host_k_d[gi].?,
                        self.basin_host_ks_d[gi].?,
                        @intCast(self.context_tokens_max),
                        0,
                        @intCast(seal_blks),
                        @intCast(self.basin_m_blks),
                        self.basin_idx_kmin[gi],
                        self.basin_idx_kmax[gi],
                        self.basin_idx_smin[gi],
                        self.basin_idx_smax[gi],
                        self.stream,
                    );
                }
            }
            self.basin_sealed_blks = seal_blks;
            self.basin_seal_and_prime(@intCast(sim_pos));
        }
        if (use_mtp) {
            const cap: u64 = @intCast(self.ds_kv_cap[1]);
            const data_bytes: usize = @intCast(switch (self.kv_format) {
                .bf16 => cap * constants.kv_dim * 2,
                .fp8 => cap * constants.kv_dim,
                .q4, .wht_q4 => cap * (constants.kv_dim / 2),
            });
            tiger.assert_cuda(cuda.squid_cuda_memset_async(self.ds_k_cache[1].?, 0, data_bytes, self.stream));
            tiger.assert_cuda(cuda.squid_cuda_memset_async(self.ds_v_cache[1].?, 0, data_bytes, self.stream));
            if (self.ds_k_scale[1]) |ks| {
                const scale_bytes: usize = @intCast(if (self.kv_format == .fp8)
                    cap * constants.kv_head_count * 2
                else
                    cap * constants.kv_q4_scales_per_token * 2);
                tiger.assert_cuda(cuda.squid_cuda_memset_async(ks, 0, scale_bytes, self.stream));
                tiger.assert_cuda(cuda.squid_cuda_memset_async(self.ds_v_scale[1].?, 0, scale_bytes, self.stream));
            }
        }

        const seed_tok: i32 = 150_000;
        tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.d_tokens), @ptrCast(&seed_tok), @sizeOf(i32), self.stream));
        tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.d_anchor), @ptrCast(&seed_tok), @sizeOf(i32), self.stream));
        tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.d_pos), @ptrCast(&sim_pos), @sizeOf(i32), self.stream));

        if (!use_mtp) {
            self.ensure_decode_bank();
            self.ensure_b1_graph();
        } else if (self.cpu_moe_layers != 0) {
            // Spec on the CPU + GPU expert path: the verify pass uses CPU MoE (and decode bank/cache if active).
            self.ensure_decode_bank();
            self.dbank_use = true;
            self.ensure_spec_graph(num_drafts);
            self.dbank_use = false;
        } else self.ensure_spec_graph(num_drafts);
        tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));

        const graph_exec: ?*anyopaque = if (self.use_graphs) (if (use_mtp) self.spec_graph_exec[num_drafts].? else self.b1_graph_exec.?) else null;
        const ds_ks_const: [constants.mtp_layer_count]?*const anyopaque = .{ self.ds_k_scale[0], self.ds_k_scale[1], self.ds_k_scale[2] };
        const ds_vs_const: [constants.mtp_layer_count]?*const anyopaque = .{ self.ds_v_scale[0], self.ds_v_scale[1], self.ds_v_scale[2] };
        const batch: i32 = @intCast(step_toks);
        if (self.cpu_moe_layers != 0) cuda.cpu_moe_kick();
        var warmup: u32 = 0;
        while (warmup < 4) : (warmup += 1) {
            tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.d_pos), @ptrCast(&sim_pos), @sizeOf(i32), self.stream));
            if (graph_exec) |g| {
                tiger.assert_cuda(cuda.squid_cuda_graph_launch(g, self.stream));
            } else if (!use_mtp) {
                self.dbank_use = self.dbank_layer >= 0 or self.dcache_n > 0;
                self.record_target_forward(1, false, true);
                self.dbank_use = false;
                cuda.squid_launch_inc_pos_and_copy_tok(self.d_pos, &self.d_tokens[0], &self.d_next_tokens[0], self.stream);
            } else {
                self.dbank_use = self.cpu_moe_layers != 0;
                cuda.squid_launch_dspark_draft(w.embed.?, w.embed_norm.?, &w.dspark, self.d_anchor, self.d_pos, @intCast(num_drafts), &self.ds_k_cache, &self.ds_v_cache, &ds_ks_const, &ds_vs_const, &self.ds_kv_cap, self.ds_ring_sink, @intFromEnum(self.kv_format), self.split_buf, self.ds_f_ring.?, self.ds_ws, self.d_drafts, null, self.stream);
                cuda.squid_launch_assemble_verify_tokens(self.d_anchor, self.d_drafts, self.d_tokens, @intCast(num_drafts), self.stream);
                self.record_target_forward(batch, true, true);
                cuda.squid_launch_spec_verify(self.d_next_tokens, self.d_drafts, batch, self.d_accepted, self.d_num_acc, self.d_pos, self.d_anchor, self.stream);
                self.dbank_use = false;
            }
        }
        self.queue_cpu_moe_err_check();
        tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));
        self.assert_cpu_moe_ok("bench_step_at_pos(warmup)");

        tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.d_pos), @ptrCast(&sim_pos), @sizeOf(i32), self.stream));
        var ev0: ?*anyopaque = null;
        var ev1: ?*anyopaque = null;
        tiger.assert_cuda(cuda.squid_cuda_event_create(&ev0, 0));
        tiger.assert_cuda(cuda.squid_cuda_event_create(&ev1, 0));
        defer tiger.assert_cuda(cuda.squid_cuda_event_destroy(ev0));
        defer tiger.assert_cuda(cuda.squid_cuda_event_destroy(ev1));

        tiger.assert_cuda(cuda.squid_cuda_event_record(ev0, self.stream));
        var it: u32 = 0;
        while (it < iterations) : (it += 1) {
            if (graph_exec) |g| {
                tiger.assert_cuda(cuda.squid_cuda_graph_launch(g, self.stream));
            } else if (!use_mtp) {
                self.dbank_use = self.dbank_layer >= 0 or self.dcache_n > 0;
                self.record_target_forward(1, false, true);
                self.dbank_use = false;
                cuda.squid_launch_inc_pos_and_copy_tok(self.d_pos, &self.d_tokens[0], &self.d_next_tokens[0], self.stream);
            } else {
                self.dbank_use = self.cpu_moe_layers != 0;
                cuda.squid_launch_dspark_draft(w.embed.?, w.embed_norm.?, &w.dspark, self.d_anchor, self.d_pos, @intCast(num_drafts), &self.ds_k_cache, &self.ds_v_cache, &ds_ks_const, &ds_vs_const, &self.ds_kv_cap, self.ds_ring_sink, @intFromEnum(self.kv_format), self.split_buf, self.ds_f_ring.?, self.ds_ws, self.d_drafts, null, self.stream);
                cuda.squid_launch_assemble_verify_tokens(self.d_anchor, self.d_drafts, self.d_tokens, @intCast(num_drafts), self.stream);
                self.record_target_forward(batch, true, true);
                cuda.squid_launch_spec_verify(self.d_next_tokens, self.d_drafts, batch, self.d_accepted, self.d_num_acc, self.d_pos, self.d_anchor, self.stream);
                self.dbank_use = false;
            }
        }
        tiger.assert_cuda(cuda.squid_cuda_event_record(ev1, self.stream));
        self.queue_cpu_moe_err_check();
        tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));
        self.assert_cpu_moe_ok("bench_step_at_pos");

        var elapsed_ms: f32 = 0.0;
        tiger.assert_cuda(cuda.squid_cuda_event_elapsed_ms(&elapsed_ms, ev0, ev1));
        return @as(f64, @floatCast(elapsed_ms)) / @as(f64, @floatFromInt(iterations));
    }

    fn alloc_kv_pair(
        self: *Engine,
        cap_tokens: u32,
        kv_format: constants.KVFormat,
        k_out: *?*anyopaque,
        v_out: *?*anyopaque,
        ks_out: *?*anyopaque,
        vs_out: *?*anyopaque,
    ) void {
        const cap: u64 = cap_tokens;
        switch (kv_format) {
            .bf16 => {
                const bytes = cap * constants.kv_dim * 2;
                k_out.* = self.arena.alloc_raw(bytes);
                v_out.* = self.arena.alloc_raw(bytes);
                ks_out.* = null;
                vs_out.* = null;
            },
            .fp8 => {
                const data_bytes = cap * constants.kv_dim;
                const scale_bytes = cap * constants.kv_head_count * 2;
                k_out.* = self.arena.alloc_raw(data_bytes);
                v_out.* = self.arena.alloc_raw(data_bytes);
                ks_out.* = self.arena.alloc_raw(scale_bytes);
                vs_out.* = self.arena.alloc_raw(scale_bytes);
            },
            .q4, .wht_q4 => {
                const data_bytes = cap * (constants.kv_dim / 2);
                const scale_bytes = cap * constants.kv_q4_scales_per_token * 2;
                k_out.* = self.arena.alloc_raw(data_bytes);
                v_out.* = self.arena.alloc_raw(data_bytes);
                ks_out.* = self.arena.alloc_raw(scale_bytes);
                vs_out.* = self.arena.alloc_raw(scale_bytes);
            },
        }
    }

    fn record_target_forward(self: *Engine, batch_size: i32, commit_dspark: bool, compute_lm_head: bool) void {
        tiger.assert(batch_size >= 1 and batch_size <= constants.mtp_block_size_max);
        const w = self.weights.?;
        const b_usize: usize = @intCast(batch_size);
        // TC moe_down_tc_kernel sums all 8 expert slots in registers and writes [B, HIDDEN] directly into self.moe_down!
        const moe_slotted: u8 = 0;

        cuda.squid_launch_embed_norm(w.embed.?, w.embed_norm.?, self.d_tokens, self.hidden, batch_size, self.stream);
        if (self.img_inject_pos >= 0) self.inject_image_rows(self.hidden, @intCast(self.img_inject_pos), @intCast(batch_size));

        var block_count: i32 = 0;
        var has_prior: bool = false;
        var prev_mlp_pending: bool = false;
        var mlp_udir: ?[*]const f32 = null; // B = 1: uncensor direction of the pending moe_down, fused into its consumer

        var vi: u32 = 0;
        while (vi < constants.visit_count) : (vi += 1) {
            const v = self.schedule[vi];
            const l: u32 = v.physical_layer;
            const lw: *const weights_mod.LayerWeights = &w.layers[l];

            var pre_tap_out: ?[*]f32 = null;
            if (v.is_loop and l == constants.loop_start_layer) {
                if (v.pass_index == 0) {
                    pre_tap_out = self.prelude;
                } else {
                    cuda.squid_launch_extract_block(self.blocks, 4, 2, self.saved, batch_size, self.stream);
                    cuda.squid_launch_rmsnorm(self.hidden, null, self.prior_last, batch_size, constants.hidden_dim, constants.hidden_dim, constants.rms_eps, self.stream);
                    tiger.assert_cuda(cuda.squid_cuda_memcpy_d2d_async(@ptrCast(self.hidden), @ptrCast(self.prelude), b_usize * constants.hidden_dim * 4, self.stream));
                    block_count = 1;
                    has_prior = true;
                }
            }
            const use_prior: bool = v.is_loop and has_prior;

            if (commit_dspark) {
                if (vi == constants.mtp_target_visits[0]) {
                    pre_tap_out = self.taps;
                } else if (vi == constants.mtp_target_visits[1]) {
                    pre_tap_out = self.taps + b_usize * constants.hidden_dim;
                } else if (vi == constants.mtp_target_visits[2]) {
                    pre_tap_out = self.taps + 2 * b_usize * constants.hidden_dim;
                }
            }

            const distinct_inputs: bool = v.is_global or use_prior;
            const partial_dst: ?[*]f32 = if (l % constants.block_layer_count == 0) self.partial else null;
            const use_half_dense: bool = (lw.w_qrgs.kind != @intFromEnum(constants.WeightKind.bf16));

            var n0: ?*const anyopaque = null;
            var n1: ?*const anyopaque = null;
            var n2: ?*const anyopaque = null;
            var o0: ?[*]f32 = null;
            var o1: ?[*]f32 = null;
            var o2: ?[*]f32 = null;
            var oh0: ?*anyopaque = null;
            var oh1: ?*anyopaque = null;
            var oh2: ?*anyopaque = null;
            var n_out: i32 = 1;

            if (!distinct_inputs) {
                n0 = lw.attn_norm;
                o0 = self.attn_in[0];
                oh0 = if (use_half_dense) self.attn_in_h[0] else null;
                n_out = 1;
            } else if (v.is_global and !use_prior) {
                n0 = lw.q_in_norm;
                n1 = lw.k_in_norm;
                n2 = lw.v_in_norm;
                o0 = self.attn_in[0];
                o1 = self.attn_in[1];
                o2 = self.attn_in[2];
                oh0 = if (use_half_dense) self.attn_in_h[0] else null;
                oh1 = if (use_half_dense) self.attn_in_h[1] else null;
                oh2 = if (use_half_dense) self.attn_in_h[2] else null;
                n_out = 3;
            } else if (v.is_global) {
                o0 = self.attn_in[0];
                o1 = self.attn_in[1];
                o2 = self.attn_in[2];
                n_out = 3;
            } else {
                o0 = self.mlp_in;
                n_out = 1;
            }

            if (prev_mlp_pending) {
                const prev_lw: *const weights_mod.LayerWeights = &w.layers[self.schedule[vi - 1].physical_layer];
                const prev_abl = ablation_slice(w, true, vi - 1);
                cuda.squid_launch_mega_mlp_post_next_depth_norm(
                    self.moe_down,
                    moe_slotted,
                    prev_lw.mlp_sconv_w.?,
                    self.mlp_ring[vi - 1],
                    self.residual,
                    self.hidden,
                    pre_tap_out,
                    null,
                    partial_dst,
                    self.blocks,
                    block_count,
                    w.attn_queries[l - 1].?,
                    n0,
                    n1,
                    n2,
                    o0,
                    o1,
                    o2,
                    oh0,
                    oh1,
                    oh2,
                    n_out,
                    batch_size,
                    self.d_pos,
                    prev_abl.r,
                    prev_abl.d,
                    prev_abl.p,
                    mlp_udir,
                    self.stream,
                );
                prev_mlp_pending = false;
                mlp_udir = null;
            } else {
                cuda.squid_launch_fused_depth_norm(
                    self.hidden,
                    partial_dst,
                    self.blocks,
                    block_count,
                    if (l > 0) w.attn_queries[l - 1] else null,
                    n0,
                    n1,
                    n2,
                    o0,
                    o1,
                    o2,
                    oh0,
                    oh1,
                    oh2,
                    n_out,
                    batch_size,
                    self.stream,
                );
            }

            if (use_prior) {
                const loc: usize = l - constants.loop_start_layer;
                const xs: [3][*]f32 = .{
                    if (v.is_global) self.attn_in[0] else self.mlp_in,
                    if (v.is_global) self.attn_in[1] else self.mlp_in,
                    if (v.is_global) self.attn_in[2] else self.mlp_in,
                };
                const outs: [3][*]f32 = .{ self.attn_in[0], self.attn_in[1], self.attn_in[2] };
                const outs_h: [3]?*anyopaque = .{ self.attn_in_h[0], self.attn_in_h[1], self.attn_in_h[2] };
                const cp_q: [3]?[*]const f32 = .{
                    w.cross_pass_queries.? + (2 * loc) * constants.hidden_dim,
                    w.cross_pass_kv_queries.? + (2 * loc) * constants.hidden_dim,
                    w.cross_pass_kv_queries.? + (2 * loc + 1) * constants.hidden_dim,
                };
                const cws: [3]?*const cuda.CControllerWeights = .{ &lw.ctrl[0], &lw.ctrl[1], &lw.ctrl[2] };
                const pnorms: [3]?*const anyopaque = .{
                    if (v.is_global) lw.q_in_norm else lw.attn_norm,
                    if (v.is_global) lw.k_in_norm else lw.attn_norm,
                    if (v.is_global) lw.v_in_norm else lw.attn_norm,
                };
                if (w.mode == .nvfp4) {
                    cuda.squid_launch_controller_mega_nvfp4(
                        &xs,
                        self.saved,
                        self.prior_last,
                        &cp_q,
                        &cws,
                        &pnorms,
                        &outs,
                        if (use_half_dense) &outs_h else null,
                        3,
                        batch_size,
                        self.stream,
                    );
                } else {
                    cuda.squid_launch_controller_merge_batched(
                        &xs,
                        self.saved,
                        self.prior_last,
                        &cp_q,
                        &cws,
                        &pnorms,
                        &outs,
                        if (use_half_dense) &outs_h else null,
                        3,
                        self.ctrl_msg,
                        self.ctrl_cat,
                        self.ctrl_d,
                        batch_size,
                        self.stream,
                    );
                }
            }

            const in_q = self.attn_in[0];
            const in_k = if (distinct_inputs) self.attn_in[1] else self.attn_in[0];
            const in_v = if (distinct_inputs) self.attn_in[2] else self.attn_in[0];
            const in_qh = self.attn_in_h[0];
            const in_kh = if (distinct_inputs) self.attn_in_h[1] else self.attn_in_h[0];
            const in_vh = if (distinct_inputs) self.attn_in_h[2] else self.attn_in_h[0];

            if (lw.w_qrgs.kind == @intFromEnum(constants.WeightKind.nvfp4)) {
                cuda.squid_launch_qkvrg_fused(&lw.w_qrgs, &lw.w_k, &lw.w_v, in_qh, in_kh, in_vh, self.qrgs, self.k_proj, self.v_proj, batch_size, self.stream);
            } else if (lw.w_qrgs.kind == @intFromEnum(constants.WeightKind.fp8)) {
                cuda.squid_launch_linear_h(&lw.w_qrgs, in_qh, self.qrgs, batch_size, 0, self.stream);
                cuda.squid_launch_linear_h(&lw.w_k, in_kh, self.k_proj, batch_size, 0, self.stream);
                cuda.squid_launch_linear_h(&lw.w_v, in_vh, self.v_proj, batch_size, 0, self.stream);
            } else {
                cuda.squid_launch_linear(&lw.w_qrgs, in_q, self.qrgs, batch_size, 0, self.stream);
                cuda.squid_launch_linear(&lw.w_k, in_k, self.k_proj, batch_size, 0, self.stream);
                cuda.squid_launch_linear(&lw.w_v, in_v, self.v_proj, batch_size, 0, self.stream);
            }

            if (v.is_global) {
                cuda.squid_launch_mega_global_sconv_prep_store(
                    self.qrgs,
                    self.k_proj,
                    self.v_proj,
                    in_k,
                    in_v,
                    lw.k_sconv_w.?,
                    lw.v_sconv_w.?,
                    lw.k_sconv_proj.?,
                    lw.v_sconv_proj.?,
                    self.k_ring[vi],
                    self.v_ring[vi],
                    lw.q_clip_scale.?,
                    lw.rel_clip_scale.?,
                    self.k_cache[vi].?,
                    self.v_cache[vi].?,
                    self.k_scale[vi],
                    self.v_scale[vi],
                    @intFromEnum(self.kv_format),
                    self.kv_cap[vi],
                    batch_size,
                    self.d_pos,
                    self.stream,
                );
            } else {
                cuda.squid_launch_mega_local_sconv_prep_store(
                    self.qrgs,
                    self.k_proj,
                    self.v_proj,
                    lw.k_sconv_w.?,
                    lw.v_sconv_w.?,
                    self.k_ring[vi],
                    self.v_ring[vi],
                    lw.q_clip_scale.?,
                    lw.rel_clip_scale.?,
                    self.k_cache[vi].?,
                    self.v_cache[vi].?,
                    self.k_scale[vi],
                    self.v_scale[vi],
                    @intFromEnum(self.local_kv_format),
                    self.kv_cap[vi],
                    batch_size,
                    self.d_pos,
                    self.stream,
                );
            }

            if (v.is_global and self.basin_enabled) {
                const gi: usize = @intCast(self.basin_visit_to_g[vi]);
                // 1. Snapshot Q for asynchronous lookahead scoring on basin_stream
                cuda.squid_launch_basin_snapshot_q(self.qrgs, self.basin_q_snap[gi], batch_size, self.stream);
                // 2. Bounded-VRAM bulk Split-K attention over per-head hot slab (W_BLKS x 16 tokens)
                cuda.squid_launch_basin_bulk_attn(
                    self.qrgs,
                    self.basin_hot_k[gi].?,
                    self.basin_hot_v[gi].?,
                    self.basin_hot_ks[gi].?,
                    self.basin_hot_vs[gi].?,
                    self.basin_g2c[gi],
                    @intCast(self.basin_cfg.w_blks),
                    batch_size,
                    self.d_pos,
                    self.split_buf,
                    self.stream,
                );
                // 3. Fork basin_stream AFTER bulk attn finishes reading hot_k/v to prefetch next step's blocks behind the next 5 SWA layers!
                tiger.assert_cuda(cuda.squid_cuda_event_record(self.basin_fork_ev.?, self.stream));
                tiger.assert_cuda(cuda.squid_cuda_stream_wait_event(self.basin_stream.?, self.basin_fork_ev.?));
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
                    batch_size,
                    @intCast(self.basin_m_blks),
                    @intCast(self.basin_cfg.w_blks),
                    @intCast(self.basin_cfg.cap_c),
                    @intCast(basin_c_stride),
                    -1,
                    self.d_pos,
                    self.basin_cfg.alpha,
                    self.basin_cfg.cofetch,
                    self.basin_stream.?,
                );
                // 4. Exact local tail (block-aligned window = -1) + online softmax merge with bulk split_buf!
                cuda.squid_launch_relative_attention_gated(
                    self.qrgs,
                    lw.rel_logits_proj.?,
                    self.k_cache[vi].?,
                    self.v_cache[vi].?,
                    self.k_scale[vi],
                    self.v_scale[vi],
                    @intFromEnum(self.kv_format),
                    self.split_buf,
                    if (use_half_dense) null else self.attn_gated,
                    if (use_half_dense) self.attn_gated_h else null,
                    self.kv_cap[vi],
                    -1,
                    batch_size,
                    self.d_pos,
                    self.stream,
                );
            } else {
                cuda.squid_launch_relative_attention_gated(
                    self.qrgs,
                    lw.rel_logits_proj.?,
                    self.k_cache[vi].?,
                    self.v_cache[vi].?,
                    self.k_scale[vi],
                    self.v_scale[vi],
                    if (v.is_global) @intFromEnum(self.kv_format) else @intFromEnum(self.local_kv_format),
                    self.split_buf,
                    if (use_half_dense) null else self.attn_gated,
                    if (use_half_dense) self.attn_gated_h else null,
                    self.kv_cap[vi],
                    if (v.is_global) 0 else constants.swa_window_tokens,
                    batch_size,
                    self.d_pos,
                    self.stream,
                );
            }

            // B = 1 nvfp4: o_proj is computed inside the mega_attn_post_mlp_in launch below (SQUID_OPROJ_POST_FUSED).
            const oproj_fused = self.oproj_post_fused and batch_size == 1 and use_half_dense and
                lw.w_o.kind == @intFromEnum(constants.WeightKind.nvfp4) and lw.w_o.cols == 3072 and
                lw.w_o.rows == @as(i32, constants.hidden_dim);
            if (oproj_fused) {} else if (use_half_dense) {
                cuda.squid_launch_linear_h(&lw.w_o, self.attn_gated_h, self.o_proj, batch_size, 0, self.stream);
            } else {
                cuda.squid_launch_linear(&lw.w_o, self.attn_gated, self.o_proj, batch_size, 0, self.stream);
            }
            var attn_udir: ?[*]const f32 = null; // B = 1: fused into mega_attn_post_mlp_in
            if (w.uncensor_dirs) |ud| {
                const dir = ud + @as(usize, l) * constants.hidden_dim;
                if (batch_size == 1) attn_udir = dir else cuda.squid_launch_dir_project(self.o_proj, dir, batch_size, self.stream);
            }

            const is_boundary: bool = (l % constants.block_layer_count == 0);
            const attn_abl = ablation_slice(w, false, vi);
            cuda.squid_launch_mega_attn_post_mlp_in_x(
                if (oproj_fused) &lw.w_o else null,
                self.attn_gated_h,
                self.o_proj,
                lw.attn_sconv_w.?,
                self.attn_ring[vi],
                self.hidden,
                self.partial,
                self.blocks,
                block_count,
                if (is_boundary) 1 else 0,
                self.residual,
                w.mlp_queries[l].?,
                if (use_prior) null else lw.mlp_norm,
                if (use_prior) self.mlp_in else self.mlp_normed,
                if (use_prior) null else self.mlp_normed_h,
                batch_size,
                self.d_pos,
                attn_abl.r,
                attn_abl.d,
                attn_abl.p,
                attn_udir,
                self.stream,
            );
            if (is_boundary) block_count += 1;

            if (use_prior) {
                const loc: usize = l - constants.loop_start_layer;
                const xs1: [1][*]f32 = .{self.mlp_in};
                const outs1: [1][*]f32 = .{self.mlp_normed};
                const outs_h1: [1]?*anyopaque = .{self.mlp_normed_h};
                const cp_q1: [3]?[*]const f32 = .{ w.cross_pass_queries.? + (2 * loc + 1) * constants.hidden_dim, null, null };
                const cws1: [3]?*const cuda.CControllerWeights = .{ &lw.ctrl[3], null, null };
                const pnorms1: [3]?*const anyopaque = .{ lw.mlp_norm, null, null };
                if (w.mode == .nvfp4) {
                    cuda.squid_launch_controller_mega_nvfp4(&xs1, self.saved, self.prior_last, &cp_q1, &cws1, &pnorms1, &outs1, &outs_h1, 1, batch_size, self.stream);
                } else {
                    cuda.squid_launch_controller_merge_batched(&xs1, self.saved, self.prior_last, &cp_q1, &cws1, &pnorms1, &outs1, &outs_h1, 1, self.ctrl_msg, self.ctrl_cat, self.ctrl_d, batch_size, self.stream);
                }
            }

            const use_dbank: bool = batch_size == 1 and self.dbank_use and @as(i32, @intCast(l)) == self.dbank_layer;
            // A layer with demoted experts takes the cache path only in B = 1 decode (dbank_use); every other pass reads
            // its VRAM bank whole (restored by dcache_holes_restore).
            const demoted_l: bool = batch_size == 1 and self.dbank_use and (self.dcache_demote_layers >> @intCast(l)) & 1 == 1;
            const cpu_visit: bool = batch_size == 1 and ((self.cpu_moe_layers >> @intCast(l)) & 1 == 1 or demoted_l) and !use_dbank;
            const use_dcache: bool = cpu_visit and self.dbank_use and ((self.dcache_layers >> @intCast(l)) & 1 == 1 or demoted_l);
            const pcie_h: i32 = if (demoted_l) -1 else self.dcache_pcie_h;
            // B = 1: one launch computes the logits, picks the top 8 and, on a decode-cache host visit, posts the CPU's
            // request (bit-identical to the three launches it replaces).
            const fused_route: bool = w.mode == .nvfp4 and batch_size == 1 and self.route_fused;
            const fused_post: bool = fused_route and use_dcache;
            if (fused_route) {
                cuda.squid_launch_route_fused_b1(
                    self.mlp_normed_h,
                    &lw.router_nvfp4,
                    lw.router_bias.?,
                    self.router_logits,
                    self.route_ids,
                    self.route_w,
                    self.route_ctr.?,
                    if (fused_post) self.cpu_moe_sh_dev.? else null,
                    if (fused_post) self.cpu_moe_ctr.? else null,
                    @intCast(l),
                    if (fused_post) self.dcache_cmap.? + @as(usize, l) * constants.expert_count else null,
                    if (fused_post) self.dcache_glist.? else null,
                    if (fused_post) (if (self.dcache_hist) |h| h + @as(usize, l) * constants.expert_count else null) else null,
                    pcie_h,
                    self.stream,
                );
            } else if (w.mode == .nvfp4) {
                cuda.squid_launch_route_topk_nvfp4(
                    self.mlp_normed_h,
                    &lw.router_nvfp4,
                    lw.router_bias.?,
                    self.router_logits,
                    self.route_ids,
                    self.route_w,
                    null,
                    batch_size,
                    self.stream,
                );
            } else {
                cuda.squid_launch_route_topk(
                    self.mlp_normed,
                    lw.router_w.?,
                    lw.router_bias.?,
                    self.router_logits,
                    self.route_ids,
                    self.route_w,
                    null,
                    batch_size,
                    self.stream,
                );
            }
            if (batch_size == 1 and self.trace_dev != null) {
                cuda.squid_launch_route_trace(self.route_ids, self.trace_dev.?, self.trace_ctr.?, @intCast(vi), constants.visit_count, trace_tokens_max, if (vi == constants.visit_count - 1) 1 else 0, self.stream);
            }
            // Spec verify (B > 1) on the CPU + GPU decode path (dbank_use): a visit that B = 1 decode sends to the CPU,
            // the decode cache or demoted experts posts one MULTI request for every token's CPU slots and runs every
            // token's GPU slots in one n-token pass (each distinct expert read once); SQUID_SPEC_MULTI=0 falls back to
            // the B = 1 machinery once per token. Pure VRAM visits take the grouped B > 1 kernels below.
            const spec_demoted: bool = batch_size > 1 and self.dbank_use and (self.dcache_demote_layers >> @intCast(l)) & 1 == 1;
            const spec_cpu: bool = batch_size > 1 and self.dbank_use and @as(i32, @intCast(l)) != self.dbank_layer and
                ((self.cpu_moe_layers >> @intCast(l)) & 1 == 1 or spec_demoted);
            const spec_dcache: bool = spec_cpu and ((self.dcache_layers >> @intCast(l)) & 1 == 1 or spec_demoted);
            const spec_pcie: i32 = if (spec_demoted) -1 else self.dcache_pcie_h;
            var mlp_udir_done: bool = false;
            if (spec_dcache and self.spec_multi and batch_size <= constants.mtp_block_size_max) {
                // One CPU request for every token's uncached slots; the GPU computes each token's cached slots
                // meanwhile; one wait adds the CPU's results (and fuses the rank-1 uncensor projection).
                const glm = self.dcache_glist.?;
                cuda.squid_launch_cpu_moe_post_cache_multi(self.mlp_normed_h, self.route_ids, self.route_w, self.cpu_moe_sh_dev.?, self.cpu_moe_ctr.?, @intCast(l), self.dcache_cmap.? + @as(usize, l) * constants.expert_count, glm, if (self.dcache_hist) |h| h + @as(usize, l) * constants.expert_count else null, spec_pcie, batch_size, self.stream);
                if (self.spec_mtk) { // every token's GPU slots in one up + down pass, each distinct expert read once
                    cuda.squid_launch_moe_slots_multi_h(&self.dcache_w13, &self.dcache_w2, &self.dcache_w13b, &self.dcache_w2b, &lw.w13, &lw.w2, self.mlp_normed_h, self.route_w, self.moe_act_h, self.moe_down, glm + 320, @intCast(batch_size), self.stream);
                } else {
                    var t: usize = 0;
                    while (t < b_usize) : (t += 1) {
                        const xh: *anyopaque = @ptrFromInt(@intFromPtr(self.mlp_normed_h) + t * constants.hidden_dim * 2);
                        cuda.squid_launch_moe_slots_list_h(&self.dcache_w13, &self.dcache_w2, &self.dcache_w13b, &self.dcache_w2b, &lw.w13, &lw.w2, xh, self.route_w + t * constants.top_k_experts, self.moe_act_h, self.moe_down + t * constants.hidden_dim, glm + 32 * t, self.stream);
                    }
                }
                const spec_udir: ?[*]const f32 = if (w.uncensor_dirs) |ud| ud + @as(usize, l) * constants.hidden_dim else null;
                cuda.squid_launch_cpu_moe_wait_add_multi(self.cpu_moe_sh_dev.?, self.cpu_moe_ctr.?, self.moe_down, @ptrCast(self.cpu_moe_ctr.? + 1), glm, batch_size, spec_udir, self.stream);
                mlp_udir_done = true;
            } else if (spec_cpu) {
                var t: usize = 0;
                while (t < b_usize) : (t += 1) {
                    const xh: *anyopaque = @ptrFromInt(@intFromPtr(self.mlp_normed_h) + t * constants.hidden_dim * 2);
                    const ids_t = self.route_ids + t * constants.top_k_experts;
                    const wts_t = self.route_w + t * constants.top_k_experts;
                    const out_t = self.moe_down + t * constants.hidden_dim;
                    if (spec_dcache) {
                        const gl = self.dcache_glist.?;
                        cuda.squid_launch_cpu_moe_post_cache(xh, ids_t, wts_t, self.cpu_moe_sh_dev.?, self.cpu_moe_ctr.?, @intCast(l), self.dcache_cmap.? + @as(usize, l) * constants.expert_count, gl, if (self.dcache_hist) |h| h + @as(usize, l) * constants.expert_count else null, spec_pcie, self.stream);
                        cuda.squid_launch_moe_slots_list_h(&self.dcache_w13, &self.dcache_w2, &self.dcache_w13b, &self.dcache_w2b, &lw.w13, &lw.w2, xh, wts_t, self.moe_act_h, out_t, gl, self.stream);
                        cuda.squid_launch_cpu_moe_wait_add_if(self.cpu_moe_sh_dev.?, self.cpu_moe_ctr.?, out_t, @ptrCast(self.cpu_moe_ctr.? + 1), gl + 17, self.stream);
                    } else if (self.cpu_moe_gpu_slots > 0) {
                        cuda.squid_launch_cpu_moe_post(xh, ids_t, wts_t, self.cpu_moe_sh_dev.?, self.cpu_moe_ctr.?, @intCast(l), self.cpu_moe_gpu_slots, self.cpu_moe_gpu_ksplit, self.stream);
                        cuda.squid_launch_moe_slots_h(&lw.w13, &lw.w2, xh, ids_t, wts_t, self.moe_act_h, out_t, self.cpu_moe_gpu_slots, self.cpu_moe_gpu_ksplit, self.stream);
                        cuda.squid_launch_cpu_moe_wait_add(self.cpu_moe_sh_dev.?, self.cpu_moe_ctr.?, out_t, @ptrCast(self.cpu_moe_ctr.? + 1), self.stream);
                    } else {
                        cuda.squid_launch_cpu_moe_exchange(xh, ids_t, wts_t, self.cpu_moe_sh_dev.?, self.cpu_moe_ctr.?, @intCast(l), out_t, @ptrCast(self.cpu_moe_ctr.? + 1), self.stream);
                    }
                }
            } else if (use_dcache) {
                const gl = self.dcache_glist.?;
                if (!fused_post) cuda.squid_launch_cpu_moe_post_cache(self.mlp_normed_h, self.route_ids, self.route_w, self.cpu_moe_sh_dev.?, self.cpu_moe_ctr.?, @intCast(l), self.dcache_cmap.? + @as(usize, l) * constants.expert_count, gl, if (self.dcache_hist) |h| h + @as(usize, l) * constants.expert_count else null, pcie_h, self.stream);
                cuda.squid_launch_moe_slots_list_h(&self.dcache_w13, &self.dcache_w2, &self.dcache_w13b, &self.dcache_w2b, &lw.w13, &lw.w2, self.mlp_normed_h, self.route_w, self.moe_act_h, self.moe_down, gl, self.stream);
                if (self.cpu_moe_l2pf > 0 and !demoted_l and vi + 1 < constants.visit_count) self.launch_l2_prefetch_layer(&w.layers[self.schedule[vi + 1].physical_layer], gl + 17);
                cuda.squid_launch_cpu_moe_wait_add_if(self.cpu_moe_sh_dev.?, self.cpu_moe_ctr.?, self.moe_down, @ptrCast(self.cpu_moe_ctr.? + 1), gl + 17, self.stream);
            } else if (cpu_visit and self.cpu_moe_gpu_slots > 0) {
                cuda.squid_launch_cpu_moe_post(self.mlp_normed_h, self.route_ids, self.route_w, self.cpu_moe_sh_dev.?, self.cpu_moe_ctr.?, @intCast(l), self.cpu_moe_gpu_slots, self.cpu_moe_gpu_ksplit, self.stream);
                cuda.squid_launch_moe_slots_h(&lw.w13, &lw.w2, self.mlp_normed_h, self.route_ids, self.route_w, self.moe_act_h, self.moe_down, self.cpu_moe_gpu_slots, self.cpu_moe_gpu_ksplit, self.stream);
                if (self.cpu_moe_l2pf > 0 and vi + 1 < constants.visit_count) self.launch_l2_prefetch_layer(&w.layers[self.schedule[vi + 1].physical_layer], null);
                cuda.squid_launch_cpu_moe_wait_add(self.cpu_moe_sh_dev.?, self.cpu_moe_ctr.?, self.moe_down, @ptrCast(self.cpu_moe_ctr.? + 1), self.stream);
            } else if (cpu_visit) {
                cuda.squid_launch_cpu_moe_exchange(self.mlp_normed_h, self.route_ids, self.route_w, self.cpu_moe_sh_dev.?, self.cpu_moe_ctr.?, @intCast(l), self.moe_down, @ptrCast(self.cpu_moe_ctr.? + 1), self.stream);
            } else {
                // The decode bank layer reads its VRAM copy in B > 1 spec verify too.
                const dbank_any: bool = use_dbank or (batch_size > 1 and self.dbank_use and @as(i32, @intCast(l)) == self.dbank_layer);
                cuda.squid_launch_moe_gate_up_h(if (dbank_any) &self.dbank_w13 else &lw.w13, self.mlp_normed_h, self.route_ids, self.exp_groups, self.moe_act_h, batch_size, self.stream);
                cuda.squid_launch_moe_down_h(if (dbank_any) &self.dbank_w2 else &lw.w2, self.moe_act_h, self.route_ids, self.route_w, self.exp_groups, self.moe_down, batch_size, self.stream);
            }
            if (w.uncensor_dirs) |ud| {
                const dir = ud + @as(usize, l) * constants.hidden_dim;
                if (batch_size == 1) mlp_udir = dir else if (!mlp_udir_done) cuda.squid_launch_dir_project(self.moe_down, dir, batch_size, self.stream);
            }

            if (vi == 17 or vi == 29) {
                const mlp_abl = ablation_slice(w, true, vi);
                cuda.squid_launch_mega_mlp_post_res(
                    self.moe_down,
                    moe_slotted,
                    lw.mlp_sconv_w.?,
                    self.mlp_ring[vi],
                    self.residual,
                    self.hidden,
                    batch_size,
                    self.d_pos,
                    mlp_abl.r,
                    mlp_abl.d,
                    mlp_abl.p,
                    mlp_udir,
                    self.stream,
                );
                prev_mlp_pending = false;
                mlp_udir = null;
            } else {
                prev_mlp_pending = true;
            }
        }

        // Visit 47 final MLP post + output depth attention + final norm (+ tap 3)
        const last_mlp_abl = ablation_slice(w, true, constants.visit_count - 1);
        cuda.squid_launch_mega_mlp_post_next_depth_norm(
            self.moe_down,
            moe_slotted,
            w.layers[self.schedule[constants.visit_count - 1].physical_layer].mlp_sconv_w.?,
            self.mlp_ring[constants.visit_count - 1],
            self.residual,
            self.hidden,
            null,
            if (commit_dspark) (self.taps + 3 * b_usize * constants.hidden_dim) else null,
            null,
            self.blocks,
            block_count,
            w.output_query.?,
            w.final_norm,
            null,
            null,
            self.mlp_normed,
            null,
            null,
            null,
            null,
            null,
            1,
            batch_size,
            self.d_pos,
            last_mlp_abl.r,
            last_mlp_abl.d,
            last_mlp_abl.p,
            mlp_udir,
            self.stream,
        );

        // Overlap dspark_commit on aux_stream concurrently with lm_head_argmax on stream!
        if (compute_lm_head) {
            if (commit_dspark) {
                tiger.assert_cuda(cuda.squid_cuda_event_record(self.fork_event, self.stream));
                tiger.assert_cuda(cuda.squid_cuda_stream_wait_event(self.aux_stream, self.fork_event));
                cuda.squid_launch_dspark_commit(
                    &w.dspark,
                    self.taps,
                    &self.ds_k_cache,
                    &self.ds_v_cache,
                    &self.ds_k_scale,
                    &self.ds_v_scale,
                    &self.ds_kv_cap,
                    self.ds_ring_sink,
                    @intFromEnum(self.kv_format),
                    self.ds_f_ring.?,
                    self.ds_mix,
                    self.ds_kv,
                    batch_size,
                    self.d_pos,
                    self.aux_stream,
                );
                tiger.assert_cuda(cuda.squid_cuda_event_record(self.join_event, self.aux_stream));
            }
            cuda.squid_launch_lm_head_argmax(
                &w.unembed,
                self.mlp_normed,
                self.d_next_tokens,
                self.lm_logits,
                self.lm_blk_val,
                self.lm_blk_idx,
                self.d_sample_cfg,
                self.d_pos,
                batch_size,
                self.stream,
            );
            if (commit_dspark) {
                tiger.assert_cuda(cuda.squid_cuda_stream_wait_event(self.stream, self.join_event));
            }
        } else if (commit_dspark) {
            cuda.squid_launch_dspark_commit(
                &w.dspark,
                self.taps,
                &self.ds_k_cache,
                &self.ds_v_cache,
                &self.ds_k_scale,
                &self.ds_v_scale,
                &self.ds_kv_cap,
                self.ds_ring_sink,
                @intFromEnum(self.kv_format),
                self.ds_f_ring.?,
                self.ds_mix,
                self.ds_kv,
                batch_size,
                self.d_pos,
                self.stream,
            );
        }
        if (self.basin_enabled) {
            tiger.assert_cuda(cuda.squid_cuda_event_record(self.basin_join_ev.?, self.basin_stream.?));
            tiger.assert_cuda(cuda.squid_cuda_stream_wait_event(self.stream, self.basin_join_ev.?));
        }
    }

    fn ensure_b1_graph(self: *Engine) void {
        if (self.b1_graph_exec != null or !self.use_graphs) return;
        tiger.assert_cuda(cuda.squid_cuda_graph_begin(self.stream));
        self.dbank_use = self.dbank_layer >= 0 or self.dcache_n > 0;
        self.record_target_forward(1, false, true);
        self.dbank_use = false;
        cuda.squid_launch_inc_pos_and_copy_tok(self.d_pos, &self.d_tokens[0], &self.d_next_tokens[0], self.stream);
        tiger.assert_cuda(cuda.squid_cuda_graph_end_instantiate(self.stream, &self.b1_graph_exec));
        tiger.assert(self.b1_graph_exec != null);
    }

    fn ensure_prefill_b8_graph(self: *Engine, commit_dspark: bool) void {
        const slot: usize = if (commit_dspark) 1 else 0;
        if (self.prefill_b8_graph_exec[slot] != null or !self.use_graphs) return;
        tiger.assert_cuda(cuda.squid_cuda_graph_begin(self.stream));
        self.record_target_forward(constants.mtp_block_size_max, commit_dspark, false);
        cuda.squid_launch_inc_pos_by(self.d_pos, constants.mtp_block_size_max, self.stream);
        tiger.assert_cuda(cuda.squid_cuda_graph_end_instantiate(self.stream, &self.prefill_b8_graph_exec[slot]));
        tiger.assert(self.prefill_b8_graph_exec[slot] != null);
    }

    fn ensure_spec_graph(self: *Engine, num_drafts: u32) void {
        tiger.assert(num_drafts >= 1 and num_drafts <= constants.mtp_draft_count_max);
        if (self.spec_graph_exec[num_drafts] != null or !self.use_graphs) return;
        const w = self.weights.?;
        const batch: i32 = @intCast(num_drafts + 1);
        const ds_ks_const: [constants.mtp_layer_count]?*const anyopaque = .{ self.ds_k_scale[0], self.ds_k_scale[1], self.ds_k_scale[2] };
        const ds_vs_const: [constants.mtp_layer_count]?*const anyopaque = .{ self.ds_v_scale[0], self.ds_v_scale[1], self.ds_v_scale[2] };

        tiger.assert_cuda(cuda.squid_cuda_graph_begin(self.stream));
        cuda.squid_launch_dspark_draft(
            w.embed.?,
            w.embed_norm.?,
            &w.dspark,
            self.d_anchor,
            self.d_pos,
            @intCast(num_drafts),
            &self.ds_k_cache,
            &self.ds_v_cache,
            &ds_ks_const,
            &ds_vs_const,
            &self.ds_kv_cap,
            self.ds_ring_sink,
            @intFromEnum(self.kv_format),
            self.split_buf,
            self.ds_f_ring.?,
            self.ds_ws,
            self.d_drafts,
            null,
            self.stream,
        );
        cuda.squid_launch_assemble_verify_tokens(self.d_anchor, self.d_drafts, self.d_tokens, @intCast(num_drafts), self.stream);
        self.record_target_forward(batch, true, true);
        cuda.squid_launch_spec_verify(self.d_next_tokens, self.d_drafts, batch, self.d_accepted, self.d_num_acc, self.d_pos, self.d_anchor, self.stream);
        tiger.assert_cuda(cuda.squid_cuda_graph_end_instantiate(self.stream, &self.spec_graph_exec[num_drafts]));
        tiger.assert(self.spec_graph_exec[num_drafts] != null);
    }

    fn ensure_adaptive_graphs(self: *Engine) void {
        if (!self.use_graphs) return;
        const w = self.weights.?;
        const ds_ks_const: [constants.mtp_layer_count]?*const anyopaque = .{ self.ds_k_scale[0], self.ds_k_scale[1], self.ds_k_scale[2] };
        const ds_vs_const: [constants.mtp_layer_count]?*const anyopaque = .{ self.ds_v_scale[0], self.ds_v_scale[1], self.ds_v_scale[2] };

        if (self.draft_graph_exec == null) {
            tiger.assert_cuda(cuda.squid_cuda_graph_begin(self.stream));
            cuda.squid_launch_dspark_draft(
                w.embed.?,
                w.embed_norm.?,
                &w.dspark,
                self.d_anchor,
                self.d_pos,
                constants.mtp_draft_count_max,
                &self.ds_k_cache,
                &self.ds_v_cache,
                &ds_ks_const,
                &ds_vs_const,
                &self.ds_kv_cap,
                self.ds_ring_sink,
                @intFromEnum(self.kv_format),
                self.split_buf,
                self.ds_f_ring.?,
                self.ds_ws,
                self.d_drafts,
                self.d_draft_conf,
                self.stream,
            );
            tiger.assert_cuda(cuda.squid_cuda_graph_end_instantiate(self.stream, &self.draft_graph_exec));
            tiger.assert(self.draft_graph_exec != null);
        }

        if (self.verify_b8_graph_exec == null) {
            tiger.assert_cuda(cuda.squid_cuda_graph_begin(self.stream));
            cuda.squid_launch_assemble_verify_tokens(self.d_anchor, self.d_drafts, self.d_tokens, constants.mtp_draft_count_max, self.stream);
            self.record_target_forward(constants.mtp_block_size_max, true, true);
            cuda.squid_launch_spec_verify(self.d_next_tokens, self.d_drafts, constants.mtp_block_size_max, self.d_accepted, self.d_num_acc, self.d_pos, self.d_anchor, self.stream);
            tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(self.h_num_accepted.?), @ptrCast(self.d_num_acc), @sizeOf(i32), self.stream));
            tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(self.h_accepted.?), @ptrCast(self.d_accepted), constants.mtp_block_size_max * @sizeOf(i32), self.stream));
            tiger.assert_cuda(cuda.squid_cuda_graph_end_instantiate(self.stream, &self.verify_b8_graph_exec));
            tiger.assert(self.verify_b8_graph_exec != null);
        }

        if (self.adaptive_graph != null and self.adaptive_graph_threshold == self.spec_threshold) return;
        if (self.adaptive_graph) |old| {
            tiger.assert_cuda(cuda.squid_adaptive_graph_destroy(old));
            self.adaptive_graph = null;
        }

        tiger.assert_cuda(cuda.squid_adaptive_graph_create(
            self.d_anchor,
            self.d_drafts,
            self.d_draft_conf,
            self.spec_threshold,
            self.d_tokens,
            self.d_chosen_width,
            self.d_accepted,
            self.h_accepted.?,
            self.d_num_acc,
            self.h_num_accepted.?,
            self.h_chosen_width.?,
            self.stream,
            &self.adaptive_graph,
        ));
        const widths = [_]i32{ 2, 4, 8 };
        for (widths, 0..) |width, bidx| {
            tiger.assert_cuda(cuda.squid_adaptive_graph_branch_begin(self.adaptive_graph, @intCast(bidx), self.stream));
            self.record_target_forward(width, true, true);
            cuda.squid_launch_spec_verify(self.d_next_tokens, self.d_drafts, width, self.d_accepted, self.d_num_acc, self.d_pos, self.d_anchor, self.stream);
            tiger.assert_cuda(cuda.squid_adaptive_graph_branch_end(self.stream));
        }
        tiger.assert_cuda(cuda.squid_adaptive_graph_instantiate(self.adaptive_graph));
        self.adaptive_graph_threshold = self.spec_threshold;
    }
};

fn compute_basin_vram_bytes(context_tokens_max: u32, cfg: BasinKVConfig) u64 {
    if (!cfg.enabled) return 0;
    const a = constants.vram_alignment_bytes;
    const m64: u64 = (context_tokens_max + basin_block_tokens - 1) / basin_block_tokens;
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
    const admit_bytes: u64 = tiger.align_up_u64(n_kv * basin_c_stride * 4, a);
    const step_bytes: u64 = tiger.align_up_u64(n_kv * 4, a);
    const q_snap_bytes: u64 = tiger.align_up_u64(@as(u64, constants.mtp_block_size_max) * constants.query_dim * 4, a);

    var total: u64 = idx_s_bytes; // shared basin_scores
    const per_g: u64 = 2 * hot_data_bytes + 2 * hot_scale_bytes +
        2 * idx_q_bytes + 2 * idx_s_bytes +
        2 * g2c_bytes + c2g_bytes + 2 * admit_bytes + step_bytes + q_snap_bytes;
    total += per_g * basin_global_visit_count;
    return total;
}

fn compute_runtime_vram_bytes(
    schedule: *const [constants.visit_count]constants.VisitInfo,
    context_tokens_max: u32,
    kv_format: constants.KVFormat,
    has_dspark: bool,
    expert_groups_bytes: u64,
    prefill_cap: u32,
) u64 {
    const a = constants.vram_alignment_bytes;
    const basin_cfg = basin_kv_config_env();
    const basin_on: bool = basin_cfg.enabled and (kv_format == .q4 or kv_format == .wht_q4);
    const eff_kv: constants.KVFormat = if (basin_on) .q4 else kv_format;
    var total: u64 = 0;

    var vi: u32 = 0;
    while (vi < constants.visit_count) : (vi += 1) {
        const is_glob = schedule[vi].is_global;
        const cap: u32 = if (is_glob)
            (if (basin_on) basin_tail_cap else context_tokens_max)
        else
            (constants.swa_window_tokens + prefill_local_attn_sub);
        const vfmt: constants.KVFormat = if (is_glob) eff_kv else local_kv_format_env();
        total += constants.kv_cache_pair_vram_bytes(cap, vfmt);
        total += 2 * tiger.align_up_u64(constants.sconv_ring_slots * constants.kv_dim * 4, a);
        total += 2 * tiger.align_up_u64(constants.sconv_ring_slots * constants.hidden_dim * 4, a);
    }
    if (basin_on) {
        total += compute_basin_vram_bytes(context_tokens_max, basin_cfg);
    }

    if (has_dspark) {
        const ds_glob = dspark_global_kv_spec(context_tokens_max);
        var ml: u32 = 0;
        while (ml < constants.mtp_layer_count) : (ml += 1) {
            const is_loc = constants.is_mtp_local_layer(ml);
            const cap: u32 = if (is_loc)
                (constants.swa_window_tokens + constants.mtp_block_size_max)
            else
                ds_glob.cap;
            const lfmt: constants.KVFormat = if (is_loc) .bf16 else kv_format;
            total += constants.kv_cache_pair_vram_bytes(cap, lfmt);
        }
        total += tiger.align_up_u64(constants.sconv_ring_slots * constants.hidden_dim * 4, a);
    }

    total += tiger.align_up_u64(constants.split_buffer_floats * 4, a);

    const b: u64 = constants.mtp_block_size_max;
    total += tiger.align_up_u64(4, a); // d_pos
    total += tiger.align_up_u64(b * 4, a); // d_tokens
    total += tiger.align_up_u64(b * 4, a); // d_next_tokens
    total += tiger.align_up_u64(4, a); // d_anchor
    total += tiger.align_up_u64(constants.mtp_draft_count_max * 4, a); // d_drafts
    total += tiger.align_up_u64(constants.mtp_draft_count_max * 4, a); // d_draft_conf
    total += tiger.align_up_u64(4, a); // d_chosen_width
    total += tiger.align_up_u64(b * 4, a); // d_accepted
    total += tiger.align_up_u64(4, a); // d_num_acc

    total += 3 * tiger.align_up_u64(b * constants.hidden_dim * 4, a); // hidden, prelude, partial
    total += tiger.align_up_u64(b * 4 * constants.hidden_dim * 4, a); // blocks
    total += 2 * tiger.align_up_u64(b * constants.hidden_dim * 4, a); // saved, prior_last
    total += 3 * (tiger.align_up_u64(b * constants.hidden_dim * 4, a) + tiger.align_up_u64(b * constants.hidden_dim * 2, a));

    total += tiger.align_up_u64(b * constants.qrgs_out_dim * 4, a);
    total += 2 * tiger.align_up_u64(b * constants.kv_dim * 4, a);
    total += tiger.align_up_u64(b * constants.query_dim * 4, a);
    total += tiger.align_up_u64(b * constants.query_dim * 2, a);
    total += 4 * tiger.align_up_u64(b * constants.hidden_dim * 4, a); // o_proj, residual, mlp_in, mlp_normed
    total += tiger.align_up_u64(b * constants.hidden_dim * 2, a); // mlp_normed_h
    total += tiger.align_up_u64(3 * b * constants.hidden_dim * 4, a); // ctrl_msg
    total += tiger.align_up_u64(3 * b * 2 * constants.hidden_dim * 4, a); // ctrl_cat
    total += tiger.align_up_u64(3 * b * constants.gate_rank * 4, a); // ctrl_d
    total += tiger.align_up_u64(b * constants.expert_count * 4, a); // router_logits
    total += 2 * tiger.align_up_u64(b * constants.top_k_experts * 4, a); // route_ids, route_w
    total += tiger.align_up_u64(16 * 4, a); // route_ctr
    total += tiger.align_up_u64(expert_groups_bytes, a);
    total += tiger.align_up_u64(b * constants.top_k_experts * constants.intermediate_dim * 2, a); // moe_act_h
    total += tiger.align_up_u64(b * constants.hidden_dim * 4, a); // moe_down
    total += tiger.align_up_u64(b * constants.top_k_experts * constants.hidden_dim * 4, a); // moe_slot_out
    total += tiger.align_up_u64(4 * b * constants.hidden_dim * 4, a); // taps
    total += tiger.align_up_u64(3 * b * constants.hidden_dim * 4, a); // ds_mix
    total += tiger.align_up_u64(b * 2 * constants.kv_dim * 4, a); // ds_kv
    if (has_dspark) {
        total += tiger.align_up_u64(constants.dspark_workspace_floats * 4, a); // ds_ws
    }
    total += 2 * tiger.align_up_u64(b * 1024 * 4, a); // lm_blk_val, lm_blk_idx (lm_logits aliases split_buf)
    total += tiger.align_up_u64(@sizeOf(cuda.CSampleConfig), a); // d_sample_cfg

    // Fast batched prefill arena (B <= prefill_cap)
    const pb: u64 = prefill_cap;
    total += tiger.align_up_u64(pb * 4, a); // p_tokens
    total += tiger.align_up_u64(prefill_sub_chunks_max * 4, a); // p_pos_vec
    total += 3 * tiger.align_up_u64(pb * constants.hidden_dim * 4, a); // p_hidden, p_prelude, p_partial
    total += tiger.align_up_u64(pb * 4 * constants.hidden_dim * 4, a); // p_blocks
    total += 2 * tiger.align_up_u64(pb * constants.hidden_dim * 4, a); // p_saved, p_prior_last
    total += tiger.align_up_u64(pb * constants.hidden_dim * 4, a); // p_residual (p_mlp_in & p_router_logits aliased in p_moe_slot_out)
    total += 2 * tiger.align_up_u64(pb * constants.top_k_experts * 4, a); // p_route_ids, p_route_w
    total += tiger.align_up_u64(1024 * 4, a); // p_exp_offsets + flat MoE tile table
    total += 3 * tiger.align_up_u64(pb * constants.top_k_experts * 4, a); // p_sorted_tok, p_sorted_slot, p_sorted_w
    total += tiger.align_up_u64(@max(pb * constants.top_k_experts * constants.intermediate_dim * 2, @as(u64, constants.qrgs_out_dim) * constants.hidden_dim * 2), a); // p_moe_act_h (aliases p_w_f16)
    total += tiger.align_up_u64(pb * constants.top_k_experts * constants.hidden_dim * 4, a); // p_moe_slot_out (aliases ctrl/attn_in/qrgs/k/v/attn_gated/o_proj/mlp_normed)
    if (has_dspark) {
        total += tiger.align_up_u64(4 * pb * constants.hidden_dim * 4, a); // p_taps
    }

    return total;
}

const AblationSlice = struct {
    r: ?[*]const f32 = null,
    d: ?[*]const f32 = null,
    p: ?[*]const f32 = null,
};

fn ablation_slice(w: *const weights_mod.ModelWeights, is_mlp: bool, visit_idx: u32) AblationSlice {
    if (!w.ablation.active) return .{};
    const v: usize = @intCast(visit_idx);
    const active = if (is_mlp) w.ablation.mlp_nonzero[v] else w.ablation.attn_nonzero[v];
    if (!active) return .{};
    const dirs = if (is_mlp) w.ablation.mlp_dirs.? else w.ablation.attn_dirs.?;
    const det_opt = if (is_mlp) w.ablation.mlp_det else w.ablation.attn_det;
    const params = if (is_mlp) w.ablation.mlp_params.? else w.ablation.attn_params.?;
    return .{
        .r = dirs + v * constants.hidden_dim,
        .d = if (det_opt) |det| det + v * constants.hidden_dim else null,
        .p = params + v * 4,
    };
}
