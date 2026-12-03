// squid5090-zig — TigerStyle Zig + Blackwell sm_120a CUDA Inference Engine & OpenAI Server.
// Zero dynamic allocations post-init(), single-arena VRAM weights & runtime, always-on assertions.

const std = @import("std");
const constants = @import("constants.zig");
const cuda = @import("cuda.zig");
const engine_mod = @import("engine.zig");
const server_mod = @import("server.zig");
const tiger = @import("tiger.zig");
const tokenizer_mod = @import("tokenizer.zig");
const vision_mod = @import("vision.zig");
const weights_mod = @import("weights.zig");

const bench_runs_max: usize = 64;
const cli_tokens_max: usize = 1_048_576;

pub fn main(init: std.process.Init.Minimal) u8 {
    const argv = init.args.vector;
    if (argv.len < 3) {
        print_usage();
        return 1;
    }

    const command = std.mem.span(argv[1]);
    const model_directory = std.mem.span(argv[2]);

    var tokens_csv: []const u8 = "1,2,3";
    var tokens_file: []const u8 = "";
    var prompt_text: []const u8 = "";
    var mode_str: []const u8 = if (std.mem.eql(u8, command, "serve")) "nvfp4" else "exact";
    var kv_str: []const u8 = "auto";
    var host: []const u8 = "0.0.0.0";
    var model_name: []const u8 = "inkling-2-mini";
    var model_name_explicit: bool = false;
    var ablation_path: []const u8 = "";
    var uncensor_path: []const u8 = "";
    var effort: []const u8 = "none";
    var api_key: []const u8 = "";
    if (tiger.getenv("SQUID_API_KEY")) |env_key| api_key = std.mem.span(env_key);

    var port: u16 = 8000;
    var mtp: u32 = if (std.mem.eql(u8, command, "serve")) 7 else 0;
    var spec_threshold: f32 = 0.80;
    var temperature: f32 = if (std.mem.eql(u8, command, "serve")) 1.0 else 0.0;
    var top_p: f32 = 0.95;
    var top_k: i32 = 0;
    var seed: u64 = 0;
    var max_tokens: u32 = if (std.mem.eql(u8, command, "serve")) 65536 else 128;
    var runs: u32 = 6;
    var ctx: u32 = if (std.mem.eql(u8, command, "serve")) 65536 else 8192;
    var use_graphs: bool = true;
    var use_prompt_lookup: bool = true;
    var embed_on_host: bool = false;
    var raw_prompt: bool = false;
    var raw_thinking: bool = false;
    var keep_history_thinking: bool = false;
    var has_tokens_arg: bool = false;
    var image_path: []const u8 = "";
    var cache_dir: []const u8 = "";
    var disable_prefix_disk: bool = false;
    var kv_basin: bool = false;

    var arg_i: usize = 3;
    while (arg_i < argv.len) : (arg_i += 1) {
        const arg = std.mem.span(argv[arg_i]);
        if (std.mem.eql(u8, arg, "--tokens") and arg_i + 1 < argv.len) {
            arg_i += 1;
            tokens_csv = std.mem.span(argv[arg_i]);
            has_tokens_arg = true;
        } else if (std.mem.eql(u8, arg, "--tokens-file") and arg_i + 1 < argv.len) {
            arg_i += 1;
            tokens_file = std.mem.span(argv[arg_i]);
            has_tokens_arg = true;
        } else if (std.mem.eql(u8, arg, "--image") and arg_i + 1 < argv.len) {
            arg_i += 1;
            image_path = std.mem.span(argv[arg_i]);
        } else if (std.mem.eql(u8, arg, "--prompt") and arg_i + 1 < argv.len) {
            arg_i += 1;
            prompt_text = std.mem.span(argv[arg_i]);
        } else if (std.mem.eql(u8, arg, "--mode") and arg_i + 1 < argv.len) {
            arg_i += 1;
            mode_str = std.mem.span(argv[arg_i]);
        } else if (std.mem.eql(u8, arg, "--kv") and arg_i + 1 < argv.len) {
            arg_i += 1;
            kv_str = std.mem.span(argv[arg_i]);
        } else if (std.mem.eql(u8, arg, "--host") and arg_i + 1 < argv.len) {
            arg_i += 1;
            host = std.mem.span(argv[arg_i]);
        } else if (std.mem.eql(u8, arg, "--port") and arg_i + 1 < argv.len) {
            arg_i += 1;
            port = std.fmt.parseInt(u16, std.mem.span(argv[arg_i]), 10) catch 8000;
        } else if (std.mem.eql(u8, arg, "--model-name") and arg_i + 1 < argv.len) {
            arg_i += 1;
            model_name = std.mem.span(argv[arg_i]);
            model_name_explicit = true;
        } else if (std.mem.eql(u8, arg, "--ablation") and arg_i + 1 < argv.len) {
            arg_i += 1;
            ablation_path = std.mem.span(argv[arg_i]);
        } else if (std.mem.eql(u8, arg, "--uncensor") and arg_i + 1 < argv.len) {
            arg_i += 1;
            uncensor_path = std.mem.span(argv[arg_i]);
        } else if (std.mem.eql(u8, arg, "--effort") and arg_i + 1 < argv.len) {
            arg_i += 1;
            effort = std.mem.span(argv[arg_i]);
        } else if (std.mem.eql(u8, arg, "--api-key") and arg_i + 1 < argv.len) {
            arg_i += 1;
            api_key = std.mem.span(argv[arg_i]);
        } else if (std.mem.eql(u8, arg, "--mtp") and arg_i + 1 < argv.len) {
            arg_i += 1;
            mtp = std.fmt.parseInt(u32, std.mem.span(argv[arg_i]), 10) catch 0;
        } else if (std.mem.eql(u8, arg, "--spec-threshold") and arg_i + 1 < argv.len) {
            arg_i += 1;
            spec_threshold = std.fmt.parseFloat(f32, std.mem.span(argv[arg_i])) catch 0.80;
        } else if (std.mem.eql(u8, arg, "--temp") and arg_i + 1 < argv.len) {
            arg_i += 1;
            temperature = std.fmt.parseFloat(f32, std.mem.span(argv[arg_i])) catch 0.0;
        } else if (std.mem.eql(u8, arg, "--top-p") and arg_i + 1 < argv.len) {
            arg_i += 1;
            top_p = std.fmt.parseFloat(f32, std.mem.span(argv[arg_i])) catch 0.95;
        } else if (std.mem.eql(u8, arg, "--top-k") and arg_i + 1 < argv.len) {
            arg_i += 1;
            top_k = std.fmt.parseInt(i32, std.mem.span(argv[arg_i]), 10) catch 0;
        } else if (std.mem.eql(u8, arg, "--seed") and arg_i + 1 < argv.len) {
            arg_i += 1;
            seed = std.fmt.parseInt(u64, std.mem.span(argv[arg_i]), 10) catch 0;
        } else if (std.mem.eql(u8, arg, "--max-tokens") and arg_i + 1 < argv.len) {
            arg_i += 1;
            const default_mt: u32 = if (std.mem.eql(u8, command, "serve")) 65536 else 128;
            max_tokens = std.fmt.parseInt(u32, std.mem.span(argv[arg_i]), 10) catch default_mt;
        } else if (std.mem.eql(u8, arg, "--runs") and arg_i + 1 < argv.len) {
            arg_i += 1;
            runs = std.fmt.parseInt(u32, std.mem.span(argv[arg_i]), 10) catch 6;
        } else if (std.mem.eql(u8, arg, "--ctx") and arg_i + 1 < argv.len) {
            arg_i += 1;
            ctx = std.fmt.parseInt(u32, std.mem.span(argv[arg_i]), 10) catch 8192;
        } else if (std.mem.eql(u8, arg, "--embed-host")) {
            embed_on_host = true;
        } else if (std.mem.eql(u8, arg, "--no-graph")) {
            use_graphs = false;
        } else if (std.mem.eql(u8, arg, "--no-prompt-lookup")) {
            use_prompt_lookup = false;
        } else if (std.mem.eql(u8, arg, "--raw")) {
            raw_prompt = true;
        } else if (std.mem.eql(u8, arg, "--raw-thinking")) {
            raw_thinking = true;
        } else if (std.mem.eql(u8, arg, "--keep-history-thinking")) {
            keep_history_thinking = true;
        } else if (std.mem.eql(u8, arg, "--cache-dir") and arg_i + 1 < argv.len) {
            arg_i += 1;
            cache_dir = std.mem.span(argv[arg_i]);
        } else if (std.mem.eql(u8, arg, "--no-prefix-disk")) {
            disable_prefix_disk = true;
        } else if (std.mem.eql(u8, arg, "--kv-basin")) {
            kv_basin = true;
        }
    }

    // Vision encoder alone (no language model): encode --image, report timings; SQUID_VISION_DUMP=<prefix> writes
    // the intermediates and the embeddings for comparison with a reference.
    if (std.mem.eql(u8, command, "vision-test")) return vision_test(model_directory, image_path, runs);

    // Fast tokenizer-only diagnostic & benchmark command (no GPU required)
    if (std.mem.eql(u8, command, "tokenize")) {
        var tok: tokenizer_mod.Tokenizer = .{};
        if (!tok.load(model_directory)) return 1;
        defer tok.deinit();

        var scratch = tokenizer_mod.TokenizerScratch.init();
        defer scratch.deinit();

        const ids_buf = tiger.alloc_host_zeroed(i32, cli_tokens_max);
        defer tiger.free_host_slice(i32, ids_buf);

        const t0 = tiger.clock_monotonic_ns();
        const count = (if (raw_prompt)
            tok.encode_into(prompt_text, true, &scratch, ids_buf)
        else
            tok.encode_single_user_prompt(prompt_text, effort, &scratch, ids_buf)) catch |err| {
            tiger.print_stderr("[tokenize] Encoding failed: {s}\n", .{@errorName(err)});
            return 1;
        };
        const enc_us: f64 = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - t0)) / 1000.0;
        tiger.print_stdout("[tokenize] count={d} encode_us={d:.1}\n", .{ count, enc_us });
        print_token_csv("IDS:", ids_buf[0..count]);
        return 0;
    }

    const need_tokenizer: bool = std.mem.eql(u8, command, "serve") or prompt_text.len > 0;
    var tokenizer: tokenizer_mod.Tokenizer = .{};
    if (need_tokenizer) {
        if (!tokenizer.load(model_directory)) return 1;
    }
    defer if (need_tokenizer) tokenizer.deinit();

    if (kv_basin) {
        const c_setenv = struct {
            extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        };
        _ = c_setenv.setenv("SQUID_BASIN_KV", "1", 1);
    }
    const basin_on: bool = kv_basin or engine_mod.basin_kv_enabled_env();
    const quant_mode: constants.QuantMode = parse_mode(mode_str);
    const kv_format: constants.KVFormat = if (basin_on)
        .q4
    else if (std.mem.eql(u8, kv_str, "bf16"))
        .bf16
    else if (std.mem.eql(u8, kv_str, "fp8"))
        .fp8
    else if (std.mem.eql(u8, kv_str, "q4"))
        .q4
    else if (std.mem.eql(u8, kv_str, "wht_q4") or std.mem.eql(u8, kv_str, "wht-q4"))
        .wht_q4
    else if (quant_mode == .exact)
        .bf16
    else if (ctx > 458_752)
        .q4
    else
        .fp8;

    if (ctx > 524_288 and quant_mode != .exact) {
        embed_on_host = true;
    }

    const prompt_ids_buf = tiger.alloc_host_zeroed(i32, cli_tokens_max);
    defer tiger.free_host_slice(i32, prompt_ids_buf);
    var prompt_len: usize = 0;

    if (prompt_text.len > 0 and !has_tokens_arg) {
        var scratch = tokenizer_mod.TokenizerScratch.init();
        defer scratch.deinit();

        prompt_len = (if (raw_prompt)
            tokenizer.encode_into(prompt_text, true, &scratch, prompt_ids_buf)
        else
            tokenizer.encode_single_user_prompt(prompt_text, effort, &scratch, prompt_ids_buf)) catch |err| {
            tiger.print_stderr("Failed to encode --prompt: {s}\n", .{@errorName(err)});
            return 1;
        };
    } else {
        if (tokens_file.len > 0) {
            const file_buf = tiger.alloc_host_zeroed(u8, 8 * 1024 * 1024);
            defer tiger.free_host_slice(u8, file_buf);
            const loaded = read_file_into(tokens_file, file_buf) orelse {
                tiger.print_stderr("Failed to read --tokens-file '{s}'\n", .{tokens_file});
                return 1;
            };
            prompt_len = parse_csv_tokens(loaded, prompt_ids_buf);
        } else {
            prompt_len = parse_csv_tokens(tokens_csv, prompt_ids_buf);
        }
    }

    if (ablation_path.len > 0 and !model_name_explicit) {
        model_name = "inkling-2-mini-abliterated";
    }
    if (uncensor_path.len > 0 and !model_name_explicit) {
        model_name = "inkling-2-mini-uncensored";
    }

    var model_weights: weights_mod.ModelWeights = .{};
    // Small-GPU fork: load the DSpark drafter only when drafting is requested (--mtp > 0); with experts streamed over
    // PCIe, speculative verify steps cost more than they save, and the drafter's VRAM is better spent on expert banks.
    const load_mtp: bool = (mtp > 0 or std.mem.eql(u8, command, "longctx"));
    const runtime_reserve: u64 = engine_mod.estimate_runtime_vram_bytes(ctx, kv_format, load_mtp);
    if (!model_weights.load(model_directory, quant_mode, load_mtp, embed_on_host, ablation_path, uncensor_path, runtime_reserve)) return 1;
    defer model_weights.deinit();

    var engine: engine_mod.Engine = .{};
    engine.init(&model_weights, ctx, use_graphs, kv_format);
    print_vram_free("after init");
    engine.spec_threshold = spec_threshold;
    engine.use_prompt_lookup = use_prompt_lookup;
    engine.sample_params = .{
        .temperature = temperature,
        .top_p = top_p,
        .top_k = top_k,
        .seed = if (seed != 0) seed else tiger.clock_monotonic_ns(),
    };
    var vision: vision_mod.Vision = .{};
    defer engine.deinit();

    if (std.mem.eql(u8, command, "serve")) {
        // Images in chat requests (SQUID_VISION=0 turns them off): the encoder borrows the prefill buffers.
        const vision_env = tiger.getenv("SQUID_VISION");
        if (vision_env == null or !std.mem.eql(u8, std.mem.span(vision_env.?), "0")) {
            vision.init(model_directory, engine.prefill_region_bytes());
            engine.vision = &vision;
        }
        return server_mod.run_openai_server(&engine, &tokenizer, .{
            .host = host,
            .port = port,
            .model_name = model_name,
            .api_key = api_key,
            .default_effort = effort,
            .default_mtp = mtp,
            .default_temperature = temperature,
            .default_top_p = top_p,
            .default_top_k = top_k,
            .context_tokens_max = ctx,
            .default_max_tokens = if (max_tokens > 0) max_tokens else 65536,
            .raw_thinking = raw_thinking,
            .keep_history_thinking = keep_history_thinking,
            .cache_dir = cache_dir,
            .disable_prefix_disk = disable_prefix_disk,
        });
    }

    if (std.mem.eql(u8, command, "longctx")) {
        const test_positions = [_]u32{ 1024, 16384, 32768, 65536, 131072, 262144, 393216, 524288, 786432, 1048000 };
        const total_vram_gib: f64 = @as(f64, @floatFromInt(model_weights.arena.capacity_bytes + engine.arena.capacity_bytes)) / (1024.0 * 1024.0 * 1024.0);
        tiger.print_stdout(
            "=== LONG-CONTEXT SCALING (zig, mode={s}, kv={s}, max_ctx={d}, total_VRAM={d:.2} GiB) ===\n",
            .{ quant_mode.name(), kv_format.name(), ctx, total_vram_gib },
        );
        tiger.print_stdout("  {s:>9} | {s:>11} | {s:>11} | {s:>11} | {s:>13}\n", .{ "pos", "B=1 ms/tok", "B=1 tok/s", "B=4 ms/step", "B=4 @dl=2.5" });
        for (test_positions) |pos_val| {
            if (pos_val + 256 >= ctx) continue;
            const ms1 = engine.bench_step_at_pos(@intCast(pos_val), 0, 24);
            const ms4 = engine.bench_step_at_pos(@intCast(pos_val), 3, 24);
            tiger.print_stdout(
                "  {d:>9} | {d:>8.2} ms | {d:>7.1} t/s | {d:>8.2} ms | {d:>9.1} t/s\n",
                .{ pos_val, ms1, 1000.0 / ms1, ms4, 2500.0 / ms4 },
            );
        }
        return 0;
    }

    const out_tokens_buf = tiger.alloc_host_zeroed(i32, @max(max_tokens, 64));
    defer tiger.free_host_slice(i32, out_tokens_buf);

    if (std.mem.eql(u8, command, "generate")) {
        const st = engine.generate(prompt_ids_buf[0..prompt_len], max_tokens, mtp, out_tokens_buf, null, null);
        print_vram_free("after generate");
        const dec_toks: f64 = @floatFromInt(if (st.generated_tokens > 0) st.generated_tokens - 1 else 0);
        const tps: f64 = if (st.decode_ms > 0.0) (dec_toks * 1000.0 / st.decode_ms) else 0.0;
        const acc_pct: f64 = if (st.total_drafts > 0) (100.0 * @as(f64, @floatFromInt(st.total_accepted)) / @as(f64, @floatFromInt(st.total_drafts))) else 0.0;
        const dl: f64 = if (st.spec_steps > 0) (dec_toks / @as(f64, @floatFromInt(st.spec_steps))) else 1.0;

        tiger.print_stdout(
            "[gen] prompt={d} gen={d} prefill={d:.2}ms decode={d:.2}ms speed={d:.2} tok/s | mtp={d} acc={d:.1}% dl={d:.2} lookup={d}/{d}\n",
            .{ st.prompt_tokens, st.generated_tokens, st.prefill_ms, st.decode_ms, tps, mtp, acc_pct, dl, st.lookup_steps, st.spec_steps },
        );
        print_token_csv("TOKENS:", out_tokens_buf[0..st.generated_tokens]);
        if (need_tokenizer) print_decoded(&tokenizer, out_tokens_buf[0..st.generated_tokens]);
        return 0;
    }

    if (std.mem.eql(u8, command, "bench")) {
        const clamped_runs: usize = @min(@max(runs, 1), bench_runs_max);
        // 1 warmup run (also captures CUDA Graph)
        _ = engine.generate(prompt_ids_buf[0..prompt_len], @min(32, max_tokens), mtp, out_tokens_buf, null, null);
        print_vram_free("after warmup");

        var speeds: [bench_runs_max]f64 = undefined;
        var last_acc: f64 = 0.0;
        var last_dl: f64 = 1.0;
        var last_prefill: f64 = 0.0;
        var sample_len: usize = 0;
        const sample_tokens = tiger.alloc_host_zeroed(i32, @max(max_tokens, 64));
        defer tiger.free_host_slice(i32, sample_tokens);

        var r: usize = 0;
        while (r < clamped_runs) : (r += 1) {
            const st = engine.generate(prompt_ids_buf[0..prompt_len], max_tokens, mtp, out_tokens_buf, null, null);
            const dec_toks: f64 = @floatFromInt(if (st.generated_tokens > 0) st.generated_tokens - 1 else 0);
            const tps: f64 = if (st.decode_ms > 0.0) (dec_toks * 1000.0 / st.decode_ms) else 0.0;
            const acc: f64 = if (st.total_drafts > 0) (100.0 * @as(f64, @floatFromInt(st.total_accepted)) / @as(f64, @floatFromInt(st.total_drafts))) else 0.0;
            const dl: f64 = if (st.spec_steps > 0) (dec_toks / @as(f64, @floatFromInt(st.spec_steps))) else 1.0;
            speeds[r] = tps;
            last_acc = acc;
            last_dl = dl;
            last_prefill = st.prefill_ms;
            if (r == 0) {
                sample_len = st.generated_tokens;
                @memcpy(sample_tokens[0..sample_len], out_tokens_buf[0..sample_len]);
            }
            tiger.print_stdout(
                "  run {d}/{d}: gen={d} decode={d:.2}ms speed={d:.2} tok/s (acc={d:.1}% dl={d:.2})\n",
                .{ r + 1, clamped_runs, st.generated_tokens, st.decode_ms, tps, acc, dl },
            );
        }

        // Insertion sort small runs array (<= 64 elements)
        var si: usize = 1;
        while (si < clamped_runs) : (si += 1) {
            const v = speeds[si];
            var sj: usize = si;
            while (sj > 0 and speeds[sj - 1] > v) : (sj -= 1) speeds[sj] = speeds[sj - 1];
            speeds[sj] = v;
        }
        const median: f64 = if (clamped_runs % 2 == 1)
            speeds[clamped_runs / 2]
        else
            0.5 * (speeds[clamped_runs / 2 - 1] + speeds[clamped_runs / 2]);

        tiger.print_stdout(
            "MEDIAN: {d:.2} tok/s | min={d:.2} max={d:.2} | prefill={d:.2}ms | acc={d:.1}% dl={d:.2} | mode={s} mtp={d} graph={d}\n",
            .{ median, speeds[0], speeds[clamped_runs - 1], last_prefill, last_acc, last_dl, quant_mode.name(), mtp, @as(u8, if (use_graphs) 1 else 0) },
        );
        print_token_csv("TOKENS:", sample_tokens[0..sample_len]);
        if (need_tokenizer) print_decoded(&tokenizer, sample_tokens[0..sample_len]);
        return 0;
    }

    tiger.print_stderr("Unknown command '{s}'\n", .{command});
    return 1;
}

fn parse_mode(s: []const u8) constants.QuantMode {
    if (std.mem.eql(u8, s, "exact")) return .exact;
    if (std.mem.eql(u8, s, "fp8")) return .fp8;
    if (std.mem.eql(u8, s, "nvfp4")) return .nvfp4;
    tiger.print_stderr("Unknown mode '{s}' (expected exact|fp8|nvfp4)\n", .{s});
    @panic("Invalid quantization mode");
}

fn parse_csv_tokens(csv: []const u8, out: []i32) usize {
    var count: usize = 0;
    var pos: usize = 0;
    while (pos < csv.len and count < out.len) {
        while (pos < csv.len and (csv[pos] == ',' or csv[pos] == ' ' or csv[pos] == '\n' or csv[pos] == '\r' or csv[pos] == '\t')) : (pos += 1) {}
        if (pos >= csv.len) break;
        const start = pos;
        while (pos < csv.len and csv[pos] != ',' and csv[pos] != ' ' and csv[pos] != '\n' and csv[pos] != '\r' and csv[pos] != '\t') : (pos += 1) {}
        if (std.fmt.parseInt(i32, csv[start..pos], 10)) |v| {
            out[count] = v;
            count += 1;
        } else |_| {}
    }
    return count;
}

fn vision_test(model_directory: []const u8, image_path: []const u8, runs: u32) u8 {
    if (image_path.len == 0) {
        tiger.print_stderr("vision-test needs --image PATH\n", .{});
        return 1;
    }
    const buf = tiger.alloc_host_zeroed(u8, 64 * 1024 * 1024);
    defer tiger.free_host_slice(u8, buf);
    const bytes = read_file_into(image_path, buf) orelse {
        tiger.print_stderr("cannot read {s}\n", .{image_path});
        return 1;
    };
    const pr = vision_mod.probe(bytes);
    if (pr != .ok) {
        tiger.print_stderr("{s}: {s}\n", .{ image_path, if (pr == .unsupported) "unsupported format" else "broken or oversized image" });
        return 1;
    }
    var scratch_mb: u64 = 722;
    if (tiger.getenv("SQUID_VISION_SCRATCH_MB")) |v| scratch_mb = std.fmt.parseInt(u64, std.mem.span(v), 10) catch scratch_mb;
    const scratch_bytes: u64 = scratch_mb << 20;
    var scratch: ?*anyopaque = null;
    if (cuda.squid_cuda_malloc(&scratch, scratch_bytes) != 0 or scratch == null) {
        tiger.print_stderr("cannot allocate {d} MiB of VRAM\n", .{scratch_mb});
        return 1;
    }
    defer _ = cuda.squid_cuda_free(scratch.?);
    var stream: ?*anyopaque = null;
    tiger.assert_cuda(cuda.squid_cuda_stream_create(&stream));
    defer if (stream) |s| {
        _ = cuda.squid_cuda_stream_sync(s);
        _ = cuda.squid_cuda_stream_destroy(s);
    };
    var vis: vision_mod.Vision = .{};
    vis.init(model_directory, scratch_bytes);
    defer vis.deinit();
    if (vis.max_tokens == 0) {
        tiger.print_stderr("scratch ({d} MiB) too small for vision encoder\n", .{scratch_mb});
        return 1;
    }
    const pl = vision_mod.plan(pr.ok.w, pr.ok.h, vis.max_tokens);
    var img: vision_mod.ImageRef = .{
        .hash = std.hash.Wyhash.hash(0, bytes),
        .bytes = bytes,
        .w = pr.ok.w,
        .h = pr.ok.h,
        .tw = pl.tw,
        .th = pl.th,
        .gw = pl.gw,
        .gh = pl.gh,
        .tokens = pl.tokens,
    };
    tiger.print_stdout("[vision-test] {s}: {d}x{d} -> {d}x{d}, grid {d}x{d}, {d} tokens\n", .{ image_path, img.w, img.h, img.tw, img.th, img.gw, img.gh, img.tokens });
    var r: u32 = 0;
    while (r < @max(runs, 1)) : (r += 1) {
        vis.begin_request();
        img.hash +%= 1; // a miss every run, to time the encoder
        const t0 = tiger.clock_monotonic_ns();
        const emb = vis.embeddings(&img, scratch.?, scratch_bytes, stream) orelse return 1;
        const ms = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - t0)) / 1e6;
        var sum: f64 = 0;
        for (0..@as(usize, img.tokens) * vision_mod.embed_dim) |i| sum += @abs(emb[i]);
        tiger.print_stdout("[vision-test] run {d}: {d:.1} ms, mean |emb| {d:.5}\n", .{ r, ms, sum / @as(f64, @floatFromInt(@as(usize, img.tokens) * vision_mod.embed_dim)) });
    }
    return 0;
}

fn read_file_into(path: []const u8, buf: []u8) ?[]const u8 {
    var pz: [1024]u8 = undefined;
    if (path.len >= pz.len) return null;
    @memcpy(pz[0..path.len], path);
    pz[path.len] = 0;
    const fd = tiger.open(@ptrCast(&pz), tiger.O_RDONLY);
    if (fd < 0) return null;
    defer _ = tiger.close(fd);
    var total: usize = 0;
    var iter: u32 = 0;
    while (total < buf.len and iter < 4096) : (iter += 1) {
        const n = tiger.read(fd, buf[total..].ptr, buf.len - total);
        if (n <= 0) break;
        total += @intCast(n);
    }
    return buf[0..total];
}

fn print_token_csv(prefix: []const u8, tokens: []const i32) void {
    tiger.write_fd_all(1, prefix);
    var chunk: [4096]u8 = undefined;
    var w = tiger.ByteWriter.init(&chunk);
    for (tokens, 0..) |tok, idx| {
        if (w.remaining() < 24) {
            tiger.write_fd_all(1, w.slice());
            w.reset();
        }
        w.append_fmt("{s}{d}", .{ if (idx == 0) " " else ",", tok });
    }
    w.append_byte('\n');
    tiger.write_fd_all(1, w.slice());
}

fn print_decoded(tok: *const tokenizer_mod.Tokenizer, tokens: []const i32) void {
    tiger.write_fd_all(1, "\n--- DECODED OUTPUT ---\n");
    for (tokens) |tid| {
        const bytes = tok.decode_token_bytes(tid, false);
        if (bytes.len > 0) tiger.write_fd_all(1, bytes);
    }
    tiger.write_fd_all(1, "\n----------------------\n");
}

fn print_usage() void {
    tiger.write_fd_all(2,
        "squid5090 — TigerStyle Zig + Blackwell CUDA Inference Engine & OpenAI Server for Inkling-2-Mini\n\n" ++
            "Usage:\n" ++
            "  squid5090 serve    <model_dir> [--host 0.0.0.0] [--port 8000] [--mode nvfp4|fp8|exact] [--kv auto|bf16|fp8|q4] [--ctx 65536] [--mtp 7] [--spec-threshold 0.80] [--temp 1.0] [--top-p 0.95] [--top-k 0] [--keep-history-thinking] [--ablation PATH] [--uncensor PATH] [--model-name inkling-2-mini] [--effort none] [--api-key KEY] [--cache-dir PATH] [--no-prefix-disk]\n" ++
            "  squid5090 generate <model_dir> (--prompt TEXT | --tokens CSV | --tokens-file PATH) [--mode nvfp4] [--kv auto] [--mtp 7] [--spec-threshold 0.80] [--temp 0.0] [--top-p 0.95] [--top-k 0] [--seed N] [--ablation PATH] [--uncensor PATH] [--max-tokens 512] [--ctx 8192]\n" ++
            "  squid5090 bench    <model_dir> (--prompt TEXT | --tokens CSV) [--mode nvfp4] [--kv auto] [--mtp 7] [--spec-threshold 0.80] [--ablation PATH] [--uncensor PATH] [--max-tokens 512] [--runs 6] [--ctx 8192]\n" ++
            "  squid5090 longctx  <model_dir> [--mode nvfp4] [--kv fp8|q4|bf16] [--ctx 1048576]\n" ++
            "  squid5090 tokenize <model_dir> --prompt TEXT [--raw]\n" ++
            "  squid5090 vision-test <model_dir> --image PATH [--runs N]   (image encoder only; SQUID_VISION_DUMP=prefix)\n",
    );
}

fn print_vram_free(tag: []const u8) void {
    var free_b: usize = 0;
    var total_b: usize = 0;
    if (cuda.squid_cuda_mem_get_info(&free_b, &total_b) != 0) return;
    tiger.print_stdout("[mem] VRAM free {s}: {d:.0} MiB of {d:.0} MiB\n", .{ tag, @as(f64, @floatFromInt(free_b)) / 1048576.0, @as(f64, @floatFromInt(total_b)) / 1048576.0 });
}
