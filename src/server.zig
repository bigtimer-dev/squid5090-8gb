// TigerStyle Zero-Malloc-Per-Request OpenAI HTTP/1.1 + SSE Server.
// Every buffer (HTTP request, chat template render, token IDs, SSE frame, JSON response,
// UTF-8 stream decoder, and tokenizer scratch) is allocated ONCE at startup in ServerBuffers.
// During request handling and token streaming: ZERO malloc/free calls and ZERO recursion.

const std = @import("std");
const constants = @import("constants.zig");
const engine_mod = @import("engine.zig");
const tiger = @import("tiger.zig");
const tokenizer_mod = @import("tokenizer.zig");
const vision_mod = @import("vision.zig");

const request_buffer_bytes: usize = 64 * 1024 * 1024; // images arrive as base64 data URLs
const image_bytes_max: usize = 48 * 1024 * 1024; // decoded image files of one request
const prompt_render_bytes: usize = 8 * 1024 * 1024;
const response_buffer_bytes: usize = 8 * 1024 * 1024;
const content_buffer_bytes: usize = 4 * 1024 * 1024;
const reasoning_buffer_bytes: usize = 4 * 1024 * 1024;
const tool_raw_buffer_bytes: usize = 2 * 1024 * 1024;
const tool_store_buffer_bytes: usize = 4 * 1024 * 1024;
const scratch_string_bytes: usize = 4 * 1024 * 1024;
const sse_frame_bytes: usize = 64 * 1024;
const prompt_tokens_max: usize = 1_048_576;
const stop_sequences_max: usize = 8;
const stop_sequence_max_bytes: usize = 64;
const tool_calls_max: usize = 16;

var g_stop_requested = std.atomic.Value(bool).init(false);
var g_stop_pipe_wr = std.atomic.Value(i32).init(-1);

fn handle_signal(_: std.posix.SIG) callconv(.c) void {
    g_stop_requested.store(true, .release);
    const wr_fd = g_stop_pipe_wr.load(.acquire);
    if (wr_fd >= 0) {
        const b: [1]u8 = .{1};
        _ = tiger.write(wr_fd, &b, 1);
    }
}

fn env_timeout_seconds(name: [*:0]const u8, default_s: i64) i64 {
    const raw_z = tiger.getenv(name) orelse return default_s;
    const raw = std.mem.span(raw_z);
    const parsed = std.fmt.parseInt(i64, raw, 10) catch return default_s;
    if (parsed < 1) return 1;
    if (parsed > 3600) return 3600;
    return parsed;
}

pub const ServerConfig = struct {
    host: []const u8 = "0.0.0.0",
    port: u16 = 8000,
    model_name: []const u8 = "inkling-2-mini",
    api_key: []const u8 = "",
    default_effort: []const u8 = "none",
    default_mtp: u32 = 3,
    default_temperature: f32 = 1.0,
    default_top_p: f32 = 0.95,
    default_top_k: i32 = 0,
    context_tokens_max: u32 = 65536,
    default_max_tokens: u32 = 65536,
    raw_thinking: bool = false,
    keep_history_thinking: bool = false,
    cache_dir: []const u8 = "",
    disable_prefix_disk: bool = false,
};

pub const StopList = struct {
    count: usize = 0,
    lengths: [stop_sequences_max]usize = @splat(0),
    storage: [stop_sequences_max][stop_sequence_max_bytes]u8 = undefined,
    max_len: usize = 0,

    fn add(self: *StopList, text: []const u8) void {
        if (text.len == 0 or self.count >= stop_sequences_max or text.len > stop_sequence_max_bytes) return;
        @memcpy(self.storage[self.count][0..text.len], text);
        self.lengths[self.count] = text.len;
        if (text.len > self.max_len) self.max_len = text.len;
        self.count += 1;
    }

    pub fn find_first(self: *const StopList, haystack: []const u8) ?usize {
        var best: ?usize = null;
        var i: usize = 0;
        while (i < self.count) : (i += 1) {
            const needle = self.storage[i][0..self.lengths[i]];
            if (std.mem.indexOf(u8, haystack, needle)) |pos| {
                if (best == null or pos < best.?) best = pos;
            }
        }
        return best;
    }
};

const ToolCallRecord = struct {
    id_hex: [12]u8 = undefined,
    name_offset: usize = 0,
    name_len: usize = 0,
    args_offset: usize = 0,
    args_len: usize = 0,
};

/// Static preallocated host workspace owned by the server for its entire lifetime.
const ServerBuffers = struct {
    request_buf: []u8,
    render_buf: []u8,
    response_buf: []u8,
    content_buf: []u8,
    reasoning_buf: []u8,
    tool_raw_buf: []u8,
    tool_store_buf: []u8,
    scratch_str_buf: []u8,
    sse_buf: []u8,
    prompt_tokens: []i32,
    tok_scratch: tokenizer_mod.TokenizerScratch,
    image_bytes: []u8,
    images: []vision_mod.ImageRef,

    fn init() ServerBuffers {
        return .{
            .request_buf = tiger.alloc_host_zeroed(u8, request_buffer_bytes),
            .render_buf = tiger.alloc_host_zeroed(u8, prompt_render_bytes),
            .response_buf = tiger.alloc_host_zeroed(u8, response_buffer_bytes),
            .content_buf = tiger.alloc_host_zeroed(u8, content_buffer_bytes),
            .reasoning_buf = tiger.alloc_host_zeroed(u8, reasoning_buffer_bytes),
            .tool_raw_buf = tiger.alloc_host_zeroed(u8, tool_raw_buffer_bytes),
            .tool_store_buf = tiger.alloc_host_zeroed(u8, tool_store_buffer_bytes),
            .scratch_str_buf = tiger.alloc_host_zeroed(u8, scratch_string_bytes),
            .sse_buf = tiger.alloc_host_zeroed(u8, sse_frame_bytes),
            .prompt_tokens = tiger.alloc_host_zeroed(i32, prompt_tokens_max),
            .tok_scratch = tokenizer_mod.TokenizerScratch.init(),
            .image_bytes = tiger.alloc_host_zeroed(u8, image_bytes_max),
            .images = tiger.alloc_host_zeroed(vision_mod.ImageRef, vision_mod.images_per_request_max),
        };
    }

    fn deinit(self: *ServerBuffers) void {
        tiger.free_host_slice(u8, self.request_buf);
        tiger.free_host_slice(u8, self.render_buf);
        tiger.free_host_slice(u8, self.response_buf);
        tiger.free_host_slice(u8, self.content_buf);
        tiger.free_host_slice(u8, self.reasoning_buf);
        tiger.free_host_slice(u8, self.tool_raw_buf);
        tiger.free_host_slice(u8, self.tool_store_buf);
        tiger.free_host_slice(u8, self.scratch_str_buf);
        tiger.free_host_slice(u8, self.sse_buf);
        tiger.free_host_slice(i32, self.prompt_tokens);
        tiger.free_host_slice(u8, self.image_bytes);
        tiger.free_host_slice(vision_mod.ImageRef, self.images);
        self.tok_scratch.deinit();
    }
};

const InklingSection = enum(u8) { none, header, thinking, text, tool };

const InklingStreamParser = struct {
    tokenizer: *const tokenizer_mod.Tokenizer,
    raw_thinking: bool,
    section: InklingSection = .none,
    pending_utf8: [16]u8 = undefined,
    pending_utf8_len: usize = 0,
    content_writer: tiger.ByteWriter,
    reasoning_writer: tiger.ByteWriter,
    tool_raw_writer: tiger.ByteWriter,
    tool_store_writer: tiger.ByteWriter,
    tool_calls: [tool_calls_max]ToolCallRecord = undefined,
    tool_call_count: usize = 0,
    prng_state: u64,

    fn init(
        tokenizer: *const tokenizer_mod.Tokenizer,
        raw_thinking: bool,
        buffers: *ServerBuffers,
        seed: u64,
    ) InklingStreamParser {
        return .{
            .tokenizer = tokenizer,
            .raw_thinking = raw_thinking,
            .content_writer = tiger.ByteWriter.init(buffers.content_buf),
            .reasoning_writer = tiger.ByteWriter.init(buffers.reasoning_buf),
            .tool_raw_writer = tiger.ByteWriter.init(buffers.tool_raw_buf),
            .tool_store_writer = tiger.ByteWriter.init(buffers.tool_store_buf),
            .prng_state = seed,
        };
    }

    const FeedDelta = struct {
        reasoning: []const u8 = &.{},
        content: []const u8 = &.{},
    };

    fn feed(self: *InklingStreamParser, token_id: i32) FeedDelta {
        if (token_id == self.tokenizer.id_eos) return .{};

        if (self.raw_thinking) {
            const bytes = self.tokenizer.decode_token_bytes(token_id, false);
            return self.push_utf8_bytes(bytes, false);
        }

        if (token_id == self.tokenizer.id_message_model) {
            self.section = .header;
            self.pending_utf8_len = 0;
            self.tool_raw_writer.reset();
            return .{};
        }
        if (token_id == self.tokenizer.id_thinking) {
            self.section = .thinking;
            self.pending_utf8_len = 0;
            return .{};
        }
        if (token_id == self.tokenizer.id_text) {
            self.section = .text;
            self.pending_utf8_len = 0;
            return .{};
        }
        if (self.tokenizer.id_tool_json >= 0 and token_id == self.tokenizer.id_tool_json) {
            self.section = .tool;
            self.tool_raw_writer.reset();
            return .{};
        }
        if (token_id == self.tokenizer.id_end_message) {
            if (self.section == .tool and self.tool_raw_writer.length > 0) {
                self.parse_and_record_tool_call();
                self.tool_raw_writer.reset();
            }
            self.section = .none;
            self.pending_utf8_len = 0;
            return .{};
        }

        if (self.section == .header) return .{};
        if (self.section == .tool) {
            const bytes = self.tokenizer.decode_token_bytes(token_id, true);
            _ = self.tool_raw_writer.try_append_slice(bytes);
            return .{};
        }

        const bytes = self.tokenizer.decode_token_bytes(token_id, false);
        return self.push_utf8_bytes(bytes, self.section == .thinking);
    }

    fn push_utf8_bytes(self: *InklingStreamParser, bytes: []const u8, is_reasoning: bool) FeedDelta {
        if (bytes.len == 0) return .{};
        var combined: [256]u8 = undefined;
        var comb_len: usize = 0;
        if (self.pending_utf8_len > 0) {
            @memcpy(combined[0..self.pending_utf8_len], self.pending_utf8[0..self.pending_utf8_len]);
            comb_len = self.pending_utf8_len;
        }
        const copy_len = @min(bytes.len, combined.len - comb_len);
        @memcpy(combined[comb_len .. comb_len + copy_len], bytes[0..copy_len]);
        comb_len += copy_len;

        const valid_len = valid_utf8_prefix_len(combined[0..comb_len]);
        const rem_len = comb_len - valid_len;
        if (rem_len <= self.pending_utf8.len) {
            @memcpy(self.pending_utf8[0..rem_len], combined[valid_len..comb_len]);
            self.pending_utf8_len = rem_len;
        } else {
            self.pending_utf8_len = 0;
        }
        if (valid_len == 0) return .{};

        const ready = combined[0..valid_len];
        if (is_reasoning) {
            const start = self.reasoning_writer.length;
            if (!self.reasoning_writer.try_append_slice(ready)) return .{};
            return .{ .reasoning = self.reasoning_writer.buffer[start..self.reasoning_writer.length] };
        } else {
            const start = self.content_writer.length;
            if (!self.content_writer.try_append_slice(ready)) return .{};
            return .{ .content = self.content_writer.buffer[start..self.content_writer.length] };
        }
    }

    fn parse_and_record_tool_call(self: *InklingStreamParser) void {
        if (self.tool_call_count >= tool_calls_max) return;
        const raw = self.tool_raw_writer.slice();
        var pos: usize = 0;
        tokenizer_mod.skip_ws(raw, &pos);
        if (pos >= raw.len or raw[pos] != '{') return;
        pos += 1;

        var key_buf: [128]u8 = undefined;
        var name_buf: [256]u8 = undefined;
        var name_slice: []const u8 = "";
        var args_slice: []const u8 = "{}";

        var iter: u32 = 0;
        while (pos < raw.len and iter < 32) : (iter += 1) {
            tokenizer_mod.skip_ws(raw, &pos);
            if (pos < raw.len and raw[pos] == '}') break;
            const k = tokenizer_mod.parse_json_string(raw, &pos, &key_buf) orelse break;
            tokenizer_mod.skip_ws(raw, &pos);
            if (pos >= raw.len or raw[pos] != ':') break;
            pos += 1;
            tokenizer_mod.skip_ws(raw, &pos);

            if (std.mem.eql(u8, k, "name")) {
                if (tokenizer_mod.parse_json_string(raw, &pos, &name_buf)) |ns| {
                    name_slice = ns;
                } else {
                    name_slice = "";
                    tokenizer_mod.skip_json_value(raw, &pos);
                }
            } else if (std.mem.eql(u8, k, "args") or std.mem.eql(u8, k, "arguments")) {
                const start = pos;
                tokenizer_mod.skip_json_value(raw, &pos);
                args_slice = raw[start..pos];
            } else {
                tokenizer_mod.skip_json_value(raw, &pos);
            }
            tokenizer_mod.skip_ws(raw, &pos);
            if (pos < raw.len and raw[pos] == ',') pos += 1;
        }

        const name_off = self.tool_store_writer.length;
        if (!self.tool_store_writer.try_append_slice(name_slice)) return;
        const args_off = self.tool_store_writer.length;
        if (!self.tool_store_writer.try_append_slice(args_slice)) return;

        var rec: ToolCallRecord = .{
            .name_offset = name_off,
            .name_len = name_slice.len,
            .args_offset = args_off,
            .args_len = args_slice.len,
        };
        fill_random_hex(&self.prng_state, &rec.id_hex);
        self.tool_calls[self.tool_call_count] = rec;
        self.tool_call_count += 1;
    }
};

pub fn run_openai_server(
    engine: *engine_mod.Engine,
    tokenizer: *const tokenizer_mod.Tokenizer,
    config: ServerConfig,
) u8 {
    tiger.assert(config.port > 0);
    tiger.assert(config.context_tokens_max >= 64);

    g_stop_requested.store(false, .release);

    var stop_pipe: [2]i32 = .{ -1, -1 };
    if (tiger.pipe2(&stop_pipe, tiger.O_NONBLOCK | tiger.O_CLOEXEC) != 0) {
        tiger.print_stderr("[server] Failed to create signal wakeup pipe\n", .{});
        return 1;
    }
    g_stop_pipe_wr.store(stop_pipe[1], .release);

    const ign_sa: std.posix.Sigaction = .{
        .handler = .{ .handler = std.posix.SIG.IGN },
        .mask = std.posix.sigemptyset(),
        .flags = 0,
    };
    const stop_sa: std.posix.Sigaction = .{
        .handler = .{ .handler = handle_signal },
        .mask = std.posix.sigemptyset(),
        .flags = 0, // Explicitly no SA_RESTART so blocking syscalls wake cleanly
    };
    const dfl_sa: std.posix.Sigaction = .{
        .handler = .{ .handler = std.posix.SIG.DFL },
        .mask = std.posix.sigemptyset(),
        .flags = 0,
    };
    std.posix.sigaction(std.posix.SIG.PIPE, &ign_sa, null);
    std.posix.sigaction(std.posix.SIG.INT, &stop_sa, null);
    std.posix.sigaction(std.posix.SIG.TERM, &stop_sa, null);
    defer {
        std.posix.sigaction(std.posix.SIG.INT, &dfl_sa, null);
        std.posix.sigaction(std.posix.SIG.TERM, &dfl_sa, null);
        g_stop_pipe_wr.store(-1, .release);
        _ = tiger.close(stop_pipe[0]);
        _ = tiger.close(stop_pipe[1]);
    }

    const listen_fd: i32 = tiger.socket(tiger.AF_INET, tiger.SOCK_STREAM | tiger.SOCK_NONBLOCK | tiger.SOCK_CLOEXEC, 0);
    if (listen_fd < 0) {
        tiger.print_stderr("[server] Failed to create socket\n", .{});
        return 1;
    }
    defer _ = tiger.close(listen_fd);

    var reuse: i32 = 1;
    _ = tiger.setsockopt(listen_fd, tiger.SOL_SOCKET, tiger.SO_REUSEADDR, @ptrCast(&reuse), @sizeOf(i32));

    var addr: tiger.SockaddrIn = .{
        .sin_family = tiger.AF_INET,
        .sin_port = tiger.htons(config.port),
        .sin_addr = 0,
    };
    if (!std.mem.eql(u8, config.host, "0.0.0.0")) {
        var host_z_buf: [128]u8 = undefined;
        tiger.assert(config.host.len < host_z_buf.len);
        @memcpy(host_z_buf[0..config.host.len], config.host);
        host_z_buf[config.host.len] = 0;
        const rc = tiger.inet_pton(tiger.AF_INET, @ptrCast(&host_z_buf), &addr.sin_addr);
        if (rc != 1) {
            tiger.print_stderr("[server] Invalid bind host '{s}'\n", .{config.host});
            return 1;
        }
    }

    if (tiger.bind(listen_fd, &addr, @sizeOf(tiger.SockaddrIn)) < 0) {
        tiger.print_stderr("[server] Failed to bind {s}:{d}\n", .{ config.host, config.port });
        return 1;
    }
    if (tiger.listen(listen_fd, 128) < 0) {
        tiger.print_stderr("[server] Failed to listen\n", .{});
        return 1;
    }

    const recv_timeout_s: i64 = env_timeout_seconds("SQUID_HTTP_RECV_TIMEOUT_S", 10);
    const send_timeout_s: i64 = env_timeout_seconds("SQUID_HTTP_SEND_TIMEOUT_S", 30);
    const recv_tv: tiger.Timeval = .{ .tv_sec = recv_timeout_s, .tv_usec = 0 };
    const send_tv: tiger.Timeval = .{ .tv_sec = send_timeout_s, .tv_usec = 0 };

    engine.enable_prefix_cache_with_options(config.cache_dir, config.disable_prefix_disk);
    var buffers = ServerBuffers.init();
    defer buffers.deinit();

    var prng_state: u64 = tiger.clock_monotonic_ns() ^ 0x9e3779b97f4a7c15;

    tiger.print_stdout(
        "[server] TigerStyle Zig OpenAI API listening on http://{s}:{d}/v1 (model={s}, ctx={d}, max_out={d}, mtp={d}, zero-malloc=on)\n",
        .{ config.host, config.port, config.model_name, config.context_tokens_max, config.default_max_tokens, config.default_mtp },
    );

    var pfds = [2]tiger.PollFd{
        .{ .fd = listen_fd, .events = tiger.POLLIN, .revents = 0 },
        .{ .fd = stop_pipe[0], .events = tiger.POLLIN, .revents = 0 },
    };

    while (!g_stop_requested.load(.acquire)) {
        pfds[0].revents = 0;
        pfds[1].revents = 0;
        const prc: i32 = tiger.poll(&pfds, pfds.len, -1);
        if (prc < 0) {
            if (tiger.get_errno() == tiger.EINTR) continue;
            break;
        }
        if (g_stop_requested.load(.acquire) or (pfds[1].revents & tiger.POLLIN) != 0) break;
        if ((pfds[0].revents & tiger.POLLIN) == 0) continue;

        const client_fd: i32 = tiger.accept(listen_fd, null, null);
        if (client_fd < 0) {
            const err = tiger.get_errno();
            if (err == tiger.EINTR or err == tiger.EAGAIN or err == tiger.EWOULDBLOCK) continue;
            continue;
        }
        var nodelay: i32 = 1;
        _ = tiger.setsockopt(client_fd, tiger.IPPROTO_TCP, tiger.TCP_NODELAY, @ptrCast(&nodelay), @sizeOf(i32));
        _ = tiger.setsockopt(client_fd, tiger.SOL_SOCKET, tiger.SO_RCVTIMEO, @ptrCast(&recv_tv), @sizeOf(tiger.Timeval));
        _ = tiger.setsockopt(client_fd, tiger.SOL_SOCKET, tiger.SO_SNDTIMEO, @ptrCast(&send_tv), @sizeOf(tiger.Timeval));

        handle_connection(client_fd, engine, tokenizer, &config, &buffers, &prng_state, recv_timeout_s);
        _ = tiger.close(client_fd);
    }

    engine.flush_prefix_store();
    tiger.print_stdout("[server] Shutdown complete.\n", .{});
    return 0;
}

pub const ParsedHttpHeaders = struct {
    method: []const u8,
    path: []const u8,
    auth_header: []const u8,
    content_len: usize,
    expect_continue: bool,
};

pub const HttpParseError = struct {
    status: u16,
    message: []const u8,
    err_type: []const u8,
};

pub const HttpHeaderParseResult = union(enum) {
    ok: ParsedHttpHeaders,
    err: HttpParseError,
};

pub fn parse_http_headers(hdr_block: []const u8, body_start: usize, buffer_len: usize) HttpHeaderParseResult {
    const line_end = std.mem.indexOf(u8, hdr_block, "\r\n") orelse hdr_block.len;
    const req_line = hdr_block[0..line_end];
    const sp1 = std.mem.indexOfScalar(u8, req_line, ' ') orelse return .{ .err = .{
        .status = 400,
        .message = "Malformed HTTP request line",
        .err_type = "invalid_request_error",
    } };
    const sp2_rel = std.mem.indexOfScalar(u8, req_line[sp1 + 1 ..], ' ') orelse return .{ .err = .{
        .status = 400,
        .message = "Malformed HTTP request line",
        .err_type = "invalid_request_error",
    } };
    const method = req_line[0..sp1];
    const full_path = req_line[sp1 + 1 .. sp1 + 1 + sp2_rel];
    const path = if (std.mem.indexOfScalar(u8, full_path, '?')) |q| full_path[0..q] else full_path;

    var content_len: usize = 0;
    var has_content_length: bool = false;
    var has_transfer_encoding: bool = false;
    var auth_header: []const u8 = "";
    var expect_continue: bool = false;

    var pos: usize = if (line_end + 2 <= hdr_block.len) line_end + 2 else hdr_block.len;
    var hdr_iter: u32 = 0;
    while (pos < hdr_block.len and hdr_iter < 128) : (hdr_iter += 1) {
        const next_rel = std.mem.indexOf(u8, hdr_block[pos..], "\r\n");
        const line = if (next_rel) |nr| hdr_block[pos .. pos + nr] else hdr_block[pos..];
        if (std.mem.indexOfScalar(u8, line, ':')) |colon| {
            const hname = trim_ascii_ws(line[0..colon]);
            const hval = trim_ascii_ws(line[colon + 1 ..]);
            if (eql_ignore_case(hname, "content-length")) {
                if (has_content_length) {
                    return .{ .err = .{
                        .status = 400,
                        .message = "Duplicate Content-Length header",
                        .err_type = "invalid_request_error",
                    } };
                }
                if (hval.len == 0) {
                    return .{ .err = .{
                        .status = 400,
                        .message = "Invalid Content-Length header",
                        .err_type = "invalid_request_error",
                    } };
                }
                for (hval) |ch| {
                    if (ch < '0' or ch > '9') {
                        return .{ .err = .{
                            .status = 400,
                            .message = "Invalid Content-Length header",
                            .err_type = "invalid_request_error",
                        } };
                    }
                }
                content_len = std.fmt.parseInt(usize, hval, 10) catch return .{ .err = .{
                    .status = 413,
                    .message = "Content-Length exceeds server limit",
                    .err_type = "invalid_request_error",
                } };
                has_content_length = true;
            } else if (eql_ignore_case(hname, "transfer-encoding")) {
                has_transfer_encoding = true;
            } else if (eql_ignore_case(hname, "authorization")) {
                auth_header = hval;
            } else if (eql_ignore_case(hname, "expect") and eql_ignore_case(hval, "100-continue")) {
                expect_continue = true;
            }
        }
        if (next_rel) |nr| {
            pos = pos + nr + 2;
        } else {
            pos = hdr_block.len;
            break;
        }
    }

    if (pos < hdr_block.len) {
        return .{ .err = .{
            .status = 431,
            .message = "Too many HTTP headers",
            .err_type = "invalid_request_error",
        } };
    }
    if (has_transfer_encoding and has_content_length) {
        return .{ .err = .{
            .status = 400,
            .message = "Conflicting Transfer-Encoding and Content-Length headers",
            .err_type = "invalid_request_error",
        } };
    }
    if (has_transfer_encoding) {
        return .{ .err = .{
            .status = 501,
            .message = "Transfer-Encoding is not supported",
            .err_type = "invalid_request_error",
        } };
    }
    if (body_start > buffer_len or content_len > buffer_len - body_start) {
        return .{ .err = .{
            .status = 413,
            .message = "Request body exceeds server limit",
            .err_type = "invalid_request_error",
        } };
    }

    return .{ .ok = .{
        .method = method,
        .path = path,
        .auth_header = auth_header,
        .content_len = content_len,
        .expect_continue = expect_continue,
    } };
}

pub fn verify_bearer_auth(auth_header: []const u8, api_key: []const u8) bool {
    if (api_key.len == 0) return true;
    const prefix = "Bearer ";
    if (auth_header.len < prefix.len or !std.mem.eql(u8, auth_header[0..prefix.len], prefix)) return false;
    const provided = auth_header[prefix.len..];
    var prov_digest: [32]u8 = undefined;
    var key_digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(provided, &prov_digest, .{});
    std.crypto.hash.sha2.Sha256.hash(api_key, &key_digest, .{});
    const hash_eq = std.crypto.timing_safe.eql([32]u8, prov_digest, key_digest);
    return hash_eq and (provided.len == api_key.len);
}

const RawHeaderRead = struct {
    hdr_end: usize,
    received: usize,
};

fn read_http_header_block(fd: i32, buffer: []u8, timeout_s: i64) ?RawHeaderRead {
    tiger.assert(fd >= 0 and buffer.len > 4096);
    var received: usize = 0;
    var header_end: ?usize = null;
    const deadline_ns: u64 = tiger.clock_monotonic_ns() + @as(u64, @intCast(timeout_s)) * 1_000_000_000;

    var recv_iter: u32 = 0;
    while (header_end == null and recv_iter < 4096) : (recv_iter += 1) {
        if (received >= 65536) return null;
        if (tiger.clock_monotonic_ns() > deadline_ns) return null;
        const n: isize = tiger.recv(fd, buffer[received..].ptr, @min(8192, buffer.len - received), 0);
        if (n <= 0) {
            if (n < 0 and tiger.get_errno() == tiger.EINTR) {
                if (g_stop_requested.load(.acquire)) return null;
                continue;
            }
            return null;
        }
        received += @intCast(n);
        header_end = std.mem.indexOf(u8, buffer[0..received], "\r\n\r\n");
    }
    const hdr_end = header_end orelse return null;
    return .{ .hdr_end = hdr_end, .received = received };
}

fn read_http_body(fd: i32, buffer: []u8, body_start: usize, content_len: usize, initial_received: usize, timeout_s: i64) ?[]const u8 {
    if (body_start > buffer.len or content_len > buffer.len - body_start) return null;
    const target_end: usize = body_start + content_len;
    var received: usize = initial_received;
    const deadline_ns: u64 = tiger.clock_monotonic_ns() + @as(u64, @intCast(timeout_s * 3)) * 1_000_000_000;

    var body_iter: u32 = 0;
    while (received < target_end and body_iter < 1_048_576) : (body_iter += 1) {
        if (tiger.clock_monotonic_ns() > deadline_ns) return null;
        const need = target_end - received;
        const n: isize = tiger.recv(fd, buffer[received..].ptr, @min(65536, need), 0);
        if (n <= 0) {
            if (n < 0 and tiger.get_errno() == tiger.EINTR) {
                if (g_stop_requested.load(.acquire)) return null;
                continue;
            }
            return null;
        }
        received += @intCast(n);
    }
    if (received < target_end) return null;
    return buffer[body_start..target_end];
}

fn handle_connection(
    fd: i32,
    engine: *engine_mod.Engine,
    tokenizer: *const tokenizer_mod.Tokenizer,
    config: *const ServerConfig,
    buffers: *ServerBuffers,
    prng_state: *u64,
    recv_timeout_s: i64,
) void {
    const raw_hdr = read_http_header_block(fd, buffers.request_buf, recv_timeout_s) orelse return;
    const body_start = raw_hdr.hdr_end + 4;
    const hdr = switch (parse_http_headers(buffers.request_buf[0..raw_hdr.hdr_end], body_start, buffers.request_buf.len)) {
        .ok => |h| h,
        .err => |e| {
            send_error_json(fd, e.status, e.message, e.err_type, buffers.response_buf);
            return;
        },
    };

    if (std.mem.eql(u8, hdr.method, "OPTIONS")) {
        _ = send_all(fd, "HTTP/1.1 204 No Content\r\n" ++
            "Access-Control-Allow-Origin: *\r\n" ++
            "Access-Control-Allow-Headers: Authorization, Content-Type\r\n" ++
            "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n" ++
            "Content-Length: 0\r\nConnection: close\r\n\r\n");
        return;
    }

    if (std.mem.eql(u8, hdr.method, "GET") and std.mem.eql(u8, hdr.path, "/health")) {
        var bw = tiger.ByteWriter.init(buffers.response_buf);
        const ok = bw.try_append_slice("{\"status\":\"ok\",\"model\":") and
            bw.try_append_json_escaped(config.model_name) and
            bw.try_append_fmt(",\"max_context\":{d},\"mtp\":{d},\"engine\":\"squid5090\"}}", .{ config.context_tokens_max, config.default_mtp });
        if (!ok) {
            send_error_json(fd, 500, "Response exceeded server buffer capacity", "server_error", buffers.response_buf);
            return;
        }
        send_json_response(fd, 200, bw.slice());
        return;
    }

    if (!verify_bearer_auth(hdr.auth_header, config.api_key)) {
        send_error_json(fd, 401, "Invalid API key", "authentication_error", buffers.response_buf);
        return;
    }

    if (hdr.expect_continue and raw_hdr.received < body_start + hdr.content_len) {
        if (!send_all(fd, "HTTP/1.1 100 Continue\r\n\r\n")) return;
    }

    const body = read_http_body(fd, buffers.request_buf, body_start, hdr.content_len, raw_hdr.received, recv_timeout_s) orelse return;

    if (std.mem.eql(u8, hdr.method, "GET") and (std.mem.eql(u8, hdr.path, "/v1/models") or std.mem.eql(u8, hdr.path, "/models"))) {
        var bw = tiger.ByteWriter.init(buffers.response_buf);
        const ok = bw.try_append_slice("{\"object\":\"list\",\"data\":[{\"id\":") and
            bw.try_append_json_escaped(config.model_name) and
            bw.try_append_fmt(",\"object\":\"model\",\"created\":{d},\"owned_by\":\"squid5090\",\"max_model_len\":{d},\"max_output_tokens\":{d}}}]}}", .{ tiger.epoch_seconds(), config.context_tokens_max, config.default_max_tokens });
        if (!ok) {
            send_error_json(fd, 500, "Response exceeded server buffer capacity", "server_error", buffers.response_buf);
            return;
        }
        send_json_response(fd, 200, bw.slice());
        return;
    }

    if (std.mem.eql(u8, hdr.method, "POST") and (std.mem.eql(u8, hdr.path, "/v1/chat/completions") or std.mem.eql(u8, hdr.path, "/chat/completions"))) {
        handle_chat_completions(fd, body, engine, tokenizer, config, buffers, prng_state);
        return;
    }

    if (std.mem.eql(u8, hdr.method, "POST") and (std.mem.eql(u8, hdr.path, "/v1/completions") or std.mem.eql(u8, hdr.path, "/completions"))) {
        handle_text_completions(fd, body, engine, tokenizer, config, buffers, prng_state);
        return;
    }

    send_error_json(fd, 404, "Unknown endpoint", "invalid_request_error", buffers.response_buf);
}

fn handle_chat_completions(
    fd: i32,
    body: []const u8,
    engine: *engine_mod.Engine,
    tokenizer: *const tokenizer_mod.Tokenizer,
    config: *const ServerConfig,
    buffers: *ServerBuffers,
    prng_state: *u64,
) void {
    // Iterative single-pass JSON request extractor (zero DOM allocation!)
    var pos: usize = 0;
    tokenizer_mod.skip_ws(body, &pos);
    if (pos >= body.len or body[pos] != '{') {
        send_error_json(fd, 400, "Invalid JSON body", "invalid_request_error", buffers.response_buf);
        return;
    }
    pos += 1;

    var messages_json: []const u8 = "";
    var tools_json: []const u8 = "";
    var req_model_buf: [128]u8 = undefined;
    var req_model: []const u8 = config.model_name;
    var effort_buf: [32]u8 = undefined;
    var effort: []const u8 = config.default_effort;
    var max_tokens: i32 = @intCast(if (config.default_max_tokens > 0) config.default_max_tokens else 65536);
    var has_max_completion_tokens: bool = false;
    var req_temp: f32 = config.default_temperature;
    var req_top_p: f32 = config.default_top_p;
    var req_top_k: i32 = config.default_top_k;
    var has_seed: bool = false;
    var req_seed: u64 = 0;
    var stream: bool = false;
    var include_usage: bool = false;
    var enable_thinking: bool = true;
    var req_mtp: i32 = @intCast(config.default_mtp);
    var stops: StopList = .{};
    var key_buf: [128]u8 = undefined;

    var field_iter: u32 = 0;
    while (pos < body.len and field_iter < 64) : (field_iter += 1) {
        tokenizer_mod.skip_ws(body, &pos);
        if (pos < body.len and body[pos] == '}') break;
        const k = tokenizer_mod.parse_json_string(body, &pos, &key_buf) orelse {
            send_error_json(fd, 400, "Malformed JSON key", "invalid_request_error", buffers.response_buf);
            return;
        };
        tokenizer_mod.skip_ws(body, &pos);
        if (pos >= body.len or body[pos] != ':') {
            send_error_json(fd, 400, "Expected ':' in JSON", "invalid_request_error", buffers.response_buf);
            return;
        }
        pos += 1;
        tokenizer_mod.skip_ws(body, &pos);

        if (std.mem.eql(u8, k, "messages")) {
            const start = pos;
            tokenizer_mod.skip_json_value(body, &pos);
            messages_json = body[start..pos];
        } else if (std.mem.eql(u8, k, "tools")) {
            const start = pos;
            tokenizer_mod.skip_json_value(body, &pos);
            tools_json = body[start..pos];
        } else if (std.mem.eql(u8, k, "model")) {
            if (tokenizer_mod.parse_json_string(body, &pos, &req_model_buf)) |ms| req_model = ms else tokenizer_mod.skip_json_value(body, &pos);
        } else if (std.mem.eql(u8, k, "reasoning_effort")) {
            if (pos < body.len and body[pos] == '"') {
                if (tokenizer_mod.parse_json_string(body, &pos, &effort_buf)) |es| effort = es else tokenizer_mod.skip_json_value(body, &pos);
            } else {
                const start = pos;
                tokenizer_mod.skip_json_value(body, &pos);
                const raw_num = trim_ascii_ws(body[start..pos]);
                if (raw_num.len > 0 and raw_num.len <= effort_buf.len and !std.mem.eql(u8, raw_num, "null")) {
                    @memcpy(effort_buf[0..raw_num.len], raw_num);
                    effort = effort_buf[0..raw_num.len];
                }
            }
        } else if (std.mem.eql(u8, k, "max_completion_tokens")) {
            if (parse_json_i64_opt(body, &pos)) |v| {
                max_tokens = clamp_i64_to_i32(v, 1, std.math.maxInt(i32));
                has_max_completion_tokens = true;
            }
        } else if (std.mem.eql(u8, k, "max_tokens")) {
            if (parse_json_i64_opt(body, &pos)) |v| {
                if (!has_max_completion_tokens) max_tokens = clamp_i64_to_i32(v, 1, std.math.maxInt(i32));
            }
        } else if (std.mem.eql(u8, k, "temperature")) {
            if (parse_json_f64_opt(body, &pos)) |v| {
                const t: f32 = @floatCast(v);
                if (std.math.isFinite(t)) req_temp = t;
            }
        } else if (std.mem.eql(u8, k, "top_p")) {
            if (parse_json_f64_opt(body, &pos)) |v| {
                const p: f32 = @floatCast(v);
                if (std.math.isFinite(p)) req_top_p = p;
            }
        } else if (std.mem.eql(u8, k, "top_k")) {
            if (parse_json_i64_opt(body, &pos)) |v| req_top_k = clamp_i64_to_i32(v, 0, std.math.maxInt(i32));
        } else if (std.mem.eql(u8, k, "seed")) {
            if (parse_json_i64_opt(body, &pos)) |v| {
                req_seed = @bitCast(v);
                has_seed = true;
            }
        } else if (std.mem.eql(u8, k, "stream")) {
            stream = parse_json_bool(body, &pos);
        } else if (std.mem.eql(u8, k, "enable_thinking")) {
            enable_thinking = parse_json_bool(body, &pos);
        } else if (std.mem.eql(u8, k, "stream_options")) {
            const start = pos;
            tokenizer_mod.skip_json_value(body, &pos);
            include_usage = extract_bool_field(body[start..pos], "include_usage");
        } else if (std.mem.eql(u8, k, "mtp")) {
            if (parse_json_i64_opt(body, &pos)) |v| req_mtp = clamp_i64_to_i32(v, 0, @intCast(constants.mtp_draft_count_max));
        } else if (std.mem.eql(u8, k, "stop")) {
            parse_stop_field(body, &pos, &stops);
        } else {
            tokenizer_mod.skip_json_value(body, &pos);
        }
        tokenizer_mod.skip_ws(body, &pos);
        if (pos < body.len and body[pos] == ',') pos += 1;
    }

    if (messages_json.len < 2 or messages_json[0] != '[') {
        send_error_json(fd, 400, "'messages' must be a non-empty array", "invalid_request_error", buffers.response_buf);
        return;
    }
    if (max_tokens < 1) max_tokens = 1;
    if (!std.math.isFinite(req_temp)) req_temp = config.default_temperature;
    if (!(req_temp >= 0.0)) req_temp = 0.0;
    if (!(req_top_p > 0.0 and req_top_p <= 1.0)) req_top_p = 1.0;
    if (req_top_k < 0) req_top_k = 0;
    req_mtp = tiger.max_i32(0, tiger.min_i32(@intCast(constants.mtp_draft_count_max), req_mtp));

    // Encode Inkling-2-Mini chat template directly into prompt_tokens (control token IDs emitted
    // directly, untrusted message text encoded with parse_special = false, bounded to context_tokens_max).
    const prompt_cap: usize = @min(buffers.prompt_tokens.len, @as(usize, config.context_tokens_max));
    var imgs: ImageCollector = .{ .vision = engine.vision, .bytes_buf = buffers.image_bytes, .refs = buffers.images };
    var enc: ChatPromptEncoder = .{
        .tokenizer = tokenizer,
        .scratch = &buffers.tok_scratch,
        .render_buf = buffers.render_buf,
        .out = buffers.prompt_tokens[0..prompt_cap],
    };
    const system_prefix_tokens: u32 = encode_chat_template_zero_alloc(
        &enc,
        messages_json,
        tools_json,
        effort,
        config.keep_history_thinking,
        enable_thinking,
        buffers.scratch_str_buf,
        &imgs,
    );
    if (imgs.err) |msg| {
        send_error_json(fd, 400, msg, "invalid_request_error", buffers.response_buf);
        return;
    }
    if (enc.err_msg) |msg| {
        send_error_json(fd, enc.err_status, msg, "invalid_request_error", buffers.response_buf);
        return;
    }
    if (imgs.count > 0 and !engine.vision.?.ready()) {
        send_error_json(fd, 500, "The image encoder could not be loaded (see the server log)", "server_error", buffers.response_buf);
        return;
    }
    const prompt_len: usize = enc.len;
    if (prompt_len == 0 or prompt_len >= config.context_tokens_max) {
        send_error_json(fd, 400, "Prompt empty or exceeds max_context", "invalid_request_error", buffers.response_buf);
        return;
    }
    engine.images = imgs.refs[0..imgs.count];
    defer engine.images = &.{};
    const max_room: u32 = config.context_tokens_max - @as(u32, @intCast(prompt_len));
    const gen_limit: u32 = @min(@as(u32, @intCast(max_tokens)), max_room);

    var req_id_buf: [33]u8 = undefined;
    @memcpy(req_id_buf[0..9], "chatcmpl-");
    fill_random_hex(prng_state, req_id_buf[9..33]);
    const req_id = req_id_buf[0..33];
    const created: i64 = tiger.epoch_seconds();

    var parser = InklingStreamParser.init(tokenizer, config.raw_thinking, buffers, prng_state.*);
    if (!enable_thinking) parser.section = .text;
    prng_state.* = prng_state.* *% 6364136223846793005 +% 1;
    if (!has_seed) {
        req_seed = prng_state.* ^ tiger.clock_monotonic_ns();
        prng_state.* = prng_state.* *% 6364136223846793005 +% 1;
    }
    engine.sample_params = .{
        .temperature = req_temp,
        .top_p = req_top_p,
        .top_k = req_top_k,
        .seed = req_seed,
    };

    if (!stream) {
        const NonStreamCtx = struct {
            parser: *InklingStreamParser,
            stops: *const StopList,
            hit_stop: bool = false,

            fn on_token(ctx_ptr: *anyopaque, tid: i32) bool {
                const self: *@This() = @ptrCast(@alignCast(ctx_ptr));
                _ = self.parser.feed(tid);
                if (self.stops.count > 0) {
                    if (self.stops.find_first(self.parser.content_writer.slice())) |idx| {
                        self.parser.content_writer.length = idx;
                        self.hit_stop = true;
                        return false;
                    }
                }
                return true;
            }
        };
        var ctx: NonStreamCtx = .{ .parser = &parser, .stops = &stops };
        const stats = engine.generate_with_hint(
            buffers.prompt_tokens[0..prompt_len],
            system_prefix_tokens,
            gen_limit,
            @intCast(req_mtp),
            &.{},
            NonStreamCtx.on_token,
            @ptrCast(&ctx),
        );
        if (stats.image_error) {
            send_error_json(fd, 400, "An image could not be decoded or encoded (see the server log)", "invalid_request_error", buffers.response_buf);
            return;
        }
        log_images(&stats, imgs.count);

        if (parser.section == .tool and parser.tool_raw_writer.length > 0) {
            _ = parser.content_writer.try_append_slice(parser.tool_raw_writer.slice());
            parser.tool_raw_writer.reset();
        }

        const hit_eos: bool = (stats.last_token_id == constants.eos_token_id);
        const finish_reason: []const u8 = if (parser.tool_call_count > 0) "tool_calls" else if (ctx.hit_stop or hit_eos) "stop" else "length";
        const dec_toks: f64 = @floatFromInt(if (stats.generated_tokens > 0) stats.generated_tokens - 1 else 0);
        const tps: f64 = if (stats.decode_ms > 0.0) (dec_toks * 1000.0 / stats.decode_ms) else 0.0;
        const acc_pct: f64 = if (stats.total_drafts > 0) (100.0 * @as(f64, @floatFromInt(stats.total_accepted)) / @as(f64, @floatFromInt(stats.total_drafts))) else 0.0;
        const dl: f64 = if (stats.spec_steps > 0) (dec_toks / @as(f64, @floatFromInt(stats.spec_steps))) else 1.0;

        var bw = tiger.ByteWriter.init(buffers.response_buf);
        var ok: bool = bw.try_append_slice("{\"id\":") and
            bw.try_append_json_escaped(req_id) and
            bw.try_append_fmt(",\"object\":\"chat.completion\",\"created\":{d},\"model\":", .{created}) and
            bw.try_append_json_escaped(req_model) and
            bw.try_append_slice(",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
        if (ok) {
            if (parser.content_writer.length > 0 or parser.tool_call_count == 0) {
                ok = bw.try_append_json_escaped(parser.content_writer.slice());
            } else {
                ok = bw.try_append_slice("null");
            }
        }
        if (ok and parser.reasoning_writer.length > 0) {
            ok = bw.try_append_slice(",\"reasoning_content\":") and
                bw.try_append_json_escaped(parser.reasoning_writer.slice());
        }
        if (ok and parser.tool_call_count > 0) {
            ok = bw.try_append_slice(",\"tool_calls\":[");
            var ti: usize = 0;
            while (ok and ti < parser.tool_call_count) : (ti += 1) {
                if (ti > 0) ok = bw.try_append_byte(',');
                if (!ok) break;
                const tc = parser.tool_calls[ti];
                const tname = parser.tool_store_writer.buffer[tc.name_offset .. tc.name_offset + tc.name_len];
                const targs = parser.tool_store_writer.buffer[tc.args_offset .. tc.args_offset + tc.args_len];
                ok = bw.try_append_slice("{\"id\":\"call_") and
                    bw.try_append_slice(&tc.id_hex) and
                    bw.try_append_slice("\",\"type\":\"function\",\"function\":{\"name\":") and
                    bw.try_append_json_escaped(tname) and
                    bw.try_append_slice(",\"arguments\":") and
                    bw.try_append_json_escaped(targs) and
                    bw.try_append_slice("}}");
            }
            if (ok) ok = bw.try_append_byte(']');
        }
        if (ok) {
            ok = bw.try_append_slice("},\"finish_reason\":") and
                bw.try_append_json_escaped(finish_reason) and
                bw.try_append_fmt("}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}}}},\"timings\":{{\"prefill_ms\":{d:.2},\"decode_ms\":{d:.2},\"tokens_per_second\":{d:.2},\"cached_tokens\":{d},\"spec_acc_pct\":{d:.1},\"spec_dl\":{d:.2}}}}}", .{
                    stats.prompt_tokens,
                    stats.generated_tokens,
                    stats.prompt_tokens + stats.generated_tokens,
                    stats.cached_tokens,
                    stats.prefill_ms,
                    stats.decode_ms,
                    tps,
                    stats.cached_tokens,
                    acc_pct,
                    dl,
                });
        }

        tiger.print_stdout(
            "[http] POST /v1/chat/completions prompt={d} (cached={d}) gen={d} temp={d:.2} prefill={d:.1}ms decode={d:.1}ms ({d:.1} tok/s, dl={d:.2})\n",
            .{ stats.prompt_tokens, stats.cached_tokens, stats.generated_tokens, req_temp, stats.prefill_ms, stats.decode_ms, tps, dl },
        );
        if (!ok) {
            send_error_json(fd, 500, "Response exceeded server buffer capacity", "server_error", buffers.response_buf);
            return;
        }
        send_json_response(fd, 200, bw.slice());
        return;
    }

    // --- STREAMING SSE RESPONSE (ZERO MALLOC PER TOKEN!) ---
    if (!send_sse_headers(fd)) return;

    if (!send_chat_sse_delta(fd, buffers.sse_buf, req_id, created, req_model, .role, "assistant", null, null)) return;

    const StreamCtx = struct {
        fd: i32,
        sse_buf: []u8,
        req_id: []const u8,
        created: i64,
        req_model: []const u8,
        parser: *InklingStreamParser,
        stops: *const StopList,
        emitted_len: usize = 0,
        hit_stop: bool = false,
        conn_ok: bool = true,

        fn on_token(ctx_ptr: *anyopaque, tid: i32) bool {
            const self: *@This() = @ptrCast(@alignCast(ctx_ptr));
            const delta = self.parser.feed(tid);
            if (delta.reasoning.len > 0) {
                if (!send_chat_sse_delta(self.fd, self.sse_buf, self.req_id, self.created, self.req_model, .reasoning, delta.reasoning, null, null)) {
                    self.conn_ok = false;
                    return false;
                }
            }
            if (delta.content.len > 0) {
                if (self.stops.count > 0) {
                    const full = self.parser.content_writer.slice();
                    if (self.stops.find_first(full)) |idx| {
                        if (idx > self.emitted_len) {
                            _ = send_chat_sse_delta(self.fd, self.sse_buf, self.req_id, self.created, self.req_model, .content, full[self.emitted_len..idx], null, null);
                        }
                        self.emitted_len = idx;
                        self.hit_stop = true;
                        return false;
                    }
                    const hold: usize = if (self.stops.max_len > 1) self.stops.max_len - 1 else 0;
                    if (full.len > self.emitted_len + hold) {
                        const cand_end = full.len - hold;
                        const valid_n = valid_utf8_prefix_len(full[self.emitted_len..cand_end]);
                        if (valid_n > 0) {
                            const send_end = self.emitted_len + valid_n;
                            if (!send_chat_sse_delta(self.fd, self.sse_buf, self.req_id, self.created, self.req_model, .content, full[self.emitted_len..send_end], null, null)) {
                                self.conn_ok = false;
                                return false;
                            }
                            self.emitted_len = send_end;
                        }
                    }
                } else {
                    if (!send_chat_sse_delta(self.fd, self.sse_buf, self.req_id, self.created, self.req_model, .content, delta.content, null, null)) {
                        self.conn_ok = false;
                        return false;
                    }
                    self.emitted_len = self.parser.content_writer.length;
                }
            }
            return true;
        }
    };

    var sctx: StreamCtx = .{
        .fd = fd,
        .sse_buf = buffers.sse_buf,
        .req_id = req_id,
        .created = created,
        .req_model = req_model,
        .parser = &parser,
        .stops = &stops,
    };

    const stats = engine.generate_with_hint(
        buffers.prompt_tokens[0..prompt_len],
        system_prefix_tokens,
        gen_limit,
        @intCast(req_mtp),
        &.{},
        StreamCtx.on_token,
        @ptrCast(&sctx),
    );
    if (!sctx.conn_ok) return;
    if (stats.image_error) {
        _ = send_all(fd, "data: {\"error\":{\"message\":\"An image could not be decoded or encoded (see the server log)\",\"type\":\"invalid_request_error\"}}\n\ndata: [DONE]\n\n");
        return;
    }
    log_images(&stats, imgs.count);

    if (stops.count > 0 and !sctx.hit_stop and sctx.emitted_len < parser.content_writer.length) {
        const rem = parser.content_writer.slice()[sctx.emitted_len..];
        if (!send_chat_sse_delta(fd, buffers.sse_buf, req_id, created, req_model, .content, rem, null, null)) return;
    }

    if (parser.section == .tool and parser.tool_raw_writer.length > 0) {
        const raw_tool = parser.tool_raw_writer.slice();
        var off: usize = 0;
        while (off < raw_tool.len) {
            const take_max = @min(raw_tool.len - off, 8192);
            const raw_slice = raw_tool[off .. off + take_max];
            const valid_n = if (off + take_max < raw_tool.len) valid_utf8_prefix_len(raw_slice) else raw_slice.len;
            const step = if (valid_n > 0) valid_n else raw_slice.len;
            if (!send_chat_sse_delta(fd, buffers.sse_buf, req_id, created, req_model, .content, raw_tool[off .. off + step], null, null)) return;
            off += step;
        }
        parser.tool_raw_writer.reset();
    }

    // Emit streaming OpenAI tool_calls delta chunk(s) before final finish_reason="tool_calls"!
    if (parser.tool_call_count > 0) {
        if (!send_chat_sse_tool_calls(fd, buffers.sse_buf, req_id, created, req_model, &parser)) return;
    }

    const hit_eos: bool = (stats.last_token_id == constants.eos_token_id);
    const finish_reason: []const u8 = if (parser.tool_call_count > 0) "tool_calls" else if (sctx.hit_stop or hit_eos) "stop" else "length";
    const usage_opt: ?engine_mod.GenerateStats = if (include_usage) stats else null;
    _ = send_chat_sse_delta(fd, buffers.sse_buf, req_id, created, req_model, .empty, "", finish_reason, usage_opt);
    _ = send_all(fd, "data: [DONE]\n\n");

    const dec_toks: f64 = @floatFromInt(if (stats.generated_tokens > 0) stats.generated_tokens - 1 else 0);
    const tps: f64 = if (stats.decode_ms > 0.0) (dec_toks * 1000.0 / stats.decode_ms) else 0.0;
    const dl: f64 = if (stats.spec_steps > 0) (dec_toks / @as(f64, @floatFromInt(stats.spec_steps))) else 1.0;
    tiger.print_stdout(
        "[http] POST /v1/chat/completions (stream) prompt={d} (cached={d}) gen={d} temp={d:.2} prefill={d:.1}ms decode={d:.1}ms ({d:.1} tok/s, dl={d:.2})\n",
        .{ stats.prompt_tokens, stats.cached_tokens, stats.generated_tokens, req_temp, stats.prefill_ms, stats.decode_ms, tps, dl },
    );
}

fn handle_text_completions(
    fd: i32,
    body: []const u8,
    engine: *engine_mod.Engine,
    tokenizer: *const tokenizer_mod.Tokenizer,
    config: *const ServerConfig,
    buffers: *ServerBuffers,
    prng_state: *u64,
) void {
    var pos: usize = 0;
    tokenizer_mod.skip_ws(body, &pos);
    if (pos >= body.len or body[pos] != '{') {
        send_error_json(fd, 400, "Invalid JSON body", "invalid_request_error", buffers.response_buf);
        return;
    }
    pos += 1;

    var prompt: []const u8 = "";
    var max_tokens: i32 = 2048;
    var req_temp: f32 = config.default_temperature;
    var req_top_p: f32 = config.default_top_p;
    var req_top_k: i32 = config.default_top_k;
    var has_seed: bool = false;
    var req_seed: u64 = 0;
    var stream: bool = false;
    var echo: bool = false;
    var req_mtp: i32 = @intCast(config.default_mtp);
    var req_model_buf: [128]u8 = undefined;
    var req_model: []const u8 = config.model_name;
    var stops: StopList = .{};
    var key_buf: [128]u8 = undefined;

    var field_iter: u32 = 0;
    while (pos < body.len and field_iter < 64) : (field_iter += 1) {
        tokenizer_mod.skip_ws(body, &pos);
        if (pos < body.len and body[pos] == '}') break;
        const k = tokenizer_mod.parse_json_string(body, &pos, &key_buf) orelse break;
        tokenizer_mod.skip_ws(body, &pos);
        if (pos >= body.len or body[pos] != ':') break;
        pos += 1;
        tokenizer_mod.skip_ws(body, &pos);

        if (std.mem.eql(u8, k, "prompt")) {
            if (pos < body.len and body[pos] == '"') {
                const p_start = pos;
                prompt = tokenizer_mod.parse_json_string(body, &pos, buffers.render_buf) orelse {
                    if (body.len - p_start > buffers.render_buf.len) {
                        send_error_json(fd, 413, "Prompt exceeds server render buffer limit", "invalid_request_error", buffers.response_buf);
                    } else {
                        send_error_json(fd, 400, "Malformed JSON string in 'prompt'", "invalid_request_error", buffers.response_buf);
                    }
                    return;
                };
            } else {
                tokenizer_mod.skip_json_value(body, &pos);
            }
        } else if (std.mem.eql(u8, k, "model")) {
            if (tokenizer_mod.parse_json_string(body, &pos, &req_model_buf)) |ms| req_model = ms else tokenizer_mod.skip_json_value(body, &pos);
        } else if (std.mem.eql(u8, k, "max_tokens")) {
            if (parse_json_i64_opt(body, &pos)) |v| max_tokens = clamp_i64_to_i32(v, 1, std.math.maxInt(i32));
        } else if (std.mem.eql(u8, k, "temperature")) {
            if (parse_json_f64_opt(body, &pos)) |v| {
                const t: f32 = @floatCast(v);
                if (std.math.isFinite(t)) req_temp = t;
            }
        } else if (std.mem.eql(u8, k, "top_p")) {
            if (parse_json_f64_opt(body, &pos)) |v| {
                const p: f32 = @floatCast(v);
                if (std.math.isFinite(p)) req_top_p = p;
            }
        } else if (std.mem.eql(u8, k, "top_k")) {
            if (parse_json_i64_opt(body, &pos)) |v| req_top_k = clamp_i64_to_i32(v, 0, std.math.maxInt(i32));
        } else if (std.mem.eql(u8, k, "seed")) {
            if (parse_json_i64_opt(body, &pos)) |v| {
                req_seed = @bitCast(v);
                has_seed = true;
            }
        } else if (std.mem.eql(u8, k, "stream")) {
            stream = parse_json_bool(body, &pos);
        } else if (std.mem.eql(u8, k, "echo")) {
            echo = parse_json_bool(body, &pos);
        } else if (std.mem.eql(u8, k, "mtp")) {
            if (parse_json_i64_opt(body, &pos)) |v| req_mtp = clamp_i64_to_i32(v, 0, @intCast(constants.mtp_draft_count_max));
        } else if (std.mem.eql(u8, k, "stop")) {
            parse_stop_field(body, &pos, &stops);
        } else {
            tokenizer_mod.skip_json_value(body, &pos);
        }
        tokenizer_mod.skip_ws(body, &pos);
        if (pos < body.len and body[pos] == ',') pos += 1;
    }

    if (prompt.len == 0) {
        send_error_json(fd, 400, "'prompt' must be a non-empty string", "invalid_request_error", buffers.response_buf);
        return;
    }
    if (max_tokens < 1) max_tokens = 1;
    if (!std.math.isFinite(req_temp)) req_temp = config.default_temperature;
    if (!(req_temp >= 0.0)) req_temp = 0.0;
    if (!(req_top_p > 0.0 and req_top_p <= 1.0)) req_top_p = 1.0;
    if (req_top_k < 0) req_top_k = 0;
    req_mtp = tiger.max_i32(0, tiger.min_i32(@intCast(constants.mtp_draft_count_max), req_mtp));

    const prompt_cap: usize = @min(buffers.prompt_tokens.len, @as(usize, config.context_tokens_max));
    const prompt_len = tokenizer.encode_into(prompt, true, &buffers.tok_scratch, buffers.prompt_tokens[0..prompt_cap]) catch |err| {
        const msg: []const u8 = switch (err) {
            error.PieceTooLong => "Prompt contains an oversized unbroken token",
            error.OutputBufferFull => "Prompt exceeds max_context",
        };
        send_error_json(fd, 400, msg, "invalid_request_error", buffers.response_buf);
        return;
    };
    if (prompt_len == 0 or prompt_len >= config.context_tokens_max) {
        send_error_json(fd, 400, "Prompt exceeds max_context", "invalid_request_error", buffers.response_buf);
        return;
    }
    const gen_limit: u32 = @min(@as(u32, @intCast(max_tokens)), config.context_tokens_max - @as(u32, @intCast(prompt_len)));

    var req_id_buf: [29]u8 = undefined;
    @memcpy(req_id_buf[0..5], "cmpl-");
    fill_random_hex(prng_state, req_id_buf[5..29]);
    const req_id = req_id_buf[0..29];
    const created: i64 = tiger.epoch_seconds();

    var parser = InklingStreamParser.init(tokenizer, true, buffers, prng_state.*);
    if (!has_seed) {
        req_seed = prng_state.* ^ tiger.clock_monotonic_ns();
        prng_state.* = prng_state.* *% 6364136223846793005 +% 1;
    }
    engine.sample_params = .{
        .temperature = req_temp,
        .top_p = req_top_p,
        .top_k = req_top_k,
        .seed = req_seed,
    };

    if (!stream) {
        const CmplCtx = struct {
            parser: *InklingStreamParser,
            stops: *const StopList,
            hit_stop: bool = false,
            fn on_token(ctx_ptr: *anyopaque, tid: i32) bool {
                const self: *@This() = @ptrCast(@alignCast(ctx_ptr));
                if (tid == self.parser.tokenizer.id_eos) return false;
                _ = self.parser.feed(tid);
                if (self.stops.count > 0) {
                    if (self.stops.find_first(self.parser.content_writer.slice())) |idx| {
                        self.parser.content_writer.length = idx;
                        self.hit_stop = true;
                        return false;
                    }
                }
                return true;
            }
        };
        var cctx: CmplCtx = .{ .parser = &parser, .stops = &stops };
        const stats = engine.generate(buffers.prompt_tokens[0..prompt_len], gen_limit, @intCast(req_mtp), &.{}, CmplCtx.on_token, @ptrCast(&cctx));
        const hit_eos: bool = (stats.last_token_id == constants.eos_token_id);
        const dec_toks: f64 = @floatFromInt(if (stats.generated_tokens > 0) stats.generated_tokens - 1 else 0);
        const tps: f64 = if (stats.decode_ms > 0.0) (dec_toks * 1000.0 / stats.decode_ms) else 0.0;

        var bw = tiger.ByteWriter.init(buffers.response_buf);
        var ok: bool = bw.try_append_slice("{\"id\":") and
            bw.try_append_json_escaped(req_id) and
            bw.try_append_fmt(",\"object\":\"text_completion\",\"created\":{d},\"model\":", .{created}) and
            bw.try_append_json_escaped(req_model) and
            bw.try_append_slice(",\"choices\":[{\"index\":0,\"text\":");
        if (ok) {
            if (echo) {
                var tw = tiger.ByteWriter.init(buffers.scratch_str_buf);
                _ = tw.try_append_slice(prompt);
                _ = tw.try_append_slice(parser.content_writer.slice());
                ok = bw.try_append_json_escaped(tw.slice());
            } else {
                ok = bw.try_append_json_escaped(parser.content_writer.slice());
            }
        }
        if (ok) {
            ok = bw.try_append_slice(",\"logprobs\":null,\"finish_reason\":") and
                bw.try_append_json_escaped(if (cctx.hit_stop or hit_eos) "stop" else "length") and
                bw.try_append_fmt("}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}},\"timings\":{{\"prefill_ms\":{d:.2},\"decode_ms\":{d:.2},\"tokens_per_second\":{d:.2}}}}}", .{
                    stats.prompt_tokens,
                    stats.generated_tokens,
                    stats.prompt_tokens + stats.generated_tokens,
                    stats.prefill_ms,
                    stats.decode_ms,
                    tps,
                });
        }
        if (!ok) {
            send_error_json(fd, 500, "Response exceeded server buffer capacity", "server_error", buffers.response_buf);
            return;
        }
        send_json_response(fd, 200, bw.slice());
        return;
    }

    if (!send_sse_headers(fd)) return;
    if (echo and prompt.len > 0) {
        if (!send_text_sse_chunk(fd, buffers.sse_buf, req_id, created, req_model, prompt, null)) return;
    }
    const StreamCmplCtx = struct {
        fd: i32,
        sse_buf: []u8,
        req_id: []const u8,
        created: i64,
        req_model: []const u8,
        parser: *InklingStreamParser,
        stops: *const StopList,
        emitted_len: usize = 0,
        hit_stop: bool = false,
        conn_ok: bool = true,
        fn on_token(ctx_ptr: *anyopaque, tid: i32) bool {
            const self: *@This() = @ptrCast(@alignCast(ctx_ptr));
            if (tid == self.parser.tokenizer.id_eos) return false;
            const d = self.parser.feed(tid);
            if (d.content.len > 0) {
                if (self.stops.count > 0) {
                    const full = self.parser.content_writer.slice();
                    if (self.stops.find_first(full)) |idx| {
                        if (idx > self.emitted_len) {
                            if (!send_text_sse_chunk(self.fd, self.sse_buf, self.req_id, self.created, self.req_model, full[self.emitted_len..idx], null)) {
                                self.conn_ok = false;
                            }
                        }
                        self.emitted_len = idx;
                        self.hit_stop = true;
                        return false;
                    }
                    const hold: usize = if (self.stops.max_len > 1) self.stops.max_len - 1 else 0;
                    if (full.len > self.emitted_len + hold) {
                        const cand_end = full.len - hold;
                        const valid_n = valid_utf8_prefix_len(full[self.emitted_len..cand_end]);
                        if (valid_n > 0) {
                            const send_end = self.emitted_len + valid_n;
                            if (!send_text_sse_chunk(self.fd, self.sse_buf, self.req_id, self.created, self.req_model, full[self.emitted_len..send_end], null)) {
                                self.conn_ok = false;
                                return false;
                            }
                            self.emitted_len = send_end;
                        }
                    }
                } else {
                    if (!send_text_sse_chunk(self.fd, self.sse_buf, self.req_id, self.created, self.req_model, d.content, null)) {
                        self.conn_ok = false;
                        return false;
                    }
                    self.emitted_len = self.parser.content_writer.length;
                }
            }
            return true;
        }
    };
    var scctx: StreamCmplCtx = .{
        .fd = fd,
        .sse_buf = buffers.sse_buf,
        .req_id = req_id,
        .created = created,
        .req_model = req_model,
        .parser = &parser,
        .stops = &stops,
    };
    const stats = engine.generate(buffers.prompt_tokens[0..prompt_len], gen_limit, @intCast(req_mtp), &.{}, StreamCmplCtx.on_token, @ptrCast(&scctx));
    if (!scctx.conn_ok) return;
    if (stops.count > 0 and !scctx.hit_stop and scctx.emitted_len < parser.content_writer.length) {
        const rem = parser.content_writer.slice()[scctx.emitted_len..];
        if (!send_text_sse_chunk(fd, buffers.sse_buf, req_id, created, req_model, rem, null)) return;
    }
    const finish_reason: []const u8 = if (scctx.hit_stop or stats.last_token_id == constants.eos_token_id) "stop" else "length";
    _ = send_text_sse_chunk(fd, buffers.sse_buf, req_id, created, req_model, "", finish_reason);
    _ = send_all(fd, "data: [DONE]\n\n");
}

fn send_text_sse_chunk_single(
    fd: i32,
    sse_buf: []u8,
    req_id: []const u8,
    created: i64,
    req_model: []const u8,
    text: []const u8,
    finish_reason: ?[]const u8,
) bool {
    var bw = tiger.ByteWriter.init(sse_buf);
    var ok = bw.try_append_slice("data: {\"id\":") and
        bw.try_append_json_escaped(req_id) and
        bw.try_append_fmt(",\"object\":\"text_completion\",\"created\":{d},\"model\":", .{created}) and
        bw.try_append_json_escaped(req_model) and
        bw.try_append_slice(",\"choices\":[{\"index\":0,\"text\":") and
        bw.try_append_json_escaped(text) and
        bw.try_append_slice(",\"logprobs\":null,\"finish_reason\":");
    if (ok) {
        if (finish_reason) |fr| {
            ok = bw.try_append_json_escaped(fr);
        } else {
            ok = bw.try_append_slice("null");
        }
    }
    if (ok) ok = bw.try_append_slice("}]}\n\n");
    if (!ok) return false;
    return send_all(fd, bw.slice());
}

fn send_text_sse_chunk(
    fd: i32,
    sse_buf: []u8,
    req_id: []const u8,
    created: i64,
    req_model: []const u8,
    text: []const u8,
    finish_reason: ?[]const u8,
) bool {
    if (text.len <= 8192) {
        return send_text_sse_chunk_single(fd, sse_buf, req_id, created, req_model, text, finish_reason);
    }
    var off: usize = 0;
    while (off < text.len) {
        const take_max = @min(text.len - off, 8192);
        const raw = text[off .. off + take_max];
        const valid_n = if (off + take_max < text.len) valid_utf8_prefix_len(raw) else raw.len;
        const step = if (valid_n > 0) valid_n else raw.len;
        const is_last = (off + step == text.len);
        if (!send_text_sse_chunk_single(fd, sse_buf, req_id, created, req_model, text[off .. off + step], if (is_last) finish_reason else null)) {
            return false;
        }
        off += step;
    }
    return true;
}

const DeltaKind = enum { role, content, reasoning, empty };

fn send_chat_sse_delta_single(
    fd: i32,
    sse_buf: []u8,
    req_id: []const u8,
    created: i64,
    req_model: []const u8,
    kind: DeltaKind,
    text: []const u8,
    finish_reason: ?[]const u8,
    usage: ?engine_mod.GenerateStats,
) bool {
    var bw = tiger.ByteWriter.init(sse_buf);
    var ok: bool = bw.try_append_slice("data: {\"id\":") and
        bw.try_append_json_escaped(req_id) and
        bw.try_append_fmt(",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":", .{created}) and
        bw.try_append_json_escaped(req_model) and
        bw.try_append_slice(",\"choices\":[{\"index\":0,\"delta\":{");
    if (ok) {
        switch (kind) {
            .role => {
                ok = bw.try_append_slice("\"role\":") and bw.try_append_json_escaped(text);
            },
            .content => {
                ok = bw.try_append_slice("\"content\":") and bw.try_append_json_escaped(text);
            },
            .reasoning => {
                ok = bw.try_append_slice("\"reasoning_content\":") and bw.try_append_json_escaped(text);
            },
            .empty => {},
        }
    }
    if (ok) {
        ok = bw.try_append_slice("},\"finish_reason\":");
        if (ok) {
            if (finish_reason) |fr| {
                ok = bw.try_append_json_escaped(fr);
            } else {
                ok = bw.try_append_slice("null");
            }
        }
    }
    if (ok) ok = bw.try_append_slice("}]");
    if (ok) {
        if (usage) |st| {
            ok = bw.try_append_fmt(",\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}}}}", .{
                st.prompt_tokens,
                st.generated_tokens,
                st.prompt_tokens + st.generated_tokens,
                st.cached_tokens,
            });
        }
    }
    if (ok) ok = bw.try_append_slice("}\n\n");
    if (!ok) return false;
    return send_all(fd, bw.slice());
}

fn send_chat_sse_delta(
    fd: i32,
    sse_buf: []u8,
    req_id: []const u8,
    created: i64,
    req_model: []const u8,
    kind: DeltaKind,
    text: []const u8,
    finish_reason: ?[]const u8,
    usage: ?engine_mod.GenerateStats,
) bool {
    const chunk_max: usize = 8192;
    if ((kind == .content or kind == .reasoning) and text.len > chunk_max and finish_reason == null and usage == null) {
        var off: usize = 0;
        while (off < text.len) {
            const take_max = @min(text.len - off, chunk_max);
            const raw_slice = text[off .. off + take_max];
            const valid_n = if (off + take_max < text.len) valid_utf8_prefix_len(raw_slice) else raw_slice.len;
            const step = if (valid_n > 0) valid_n else raw_slice.len;
            if (!send_chat_sse_delta_single(fd, sse_buf, req_id, created, req_model, kind, text[off .. off + step], null, null)) return false;
            off += step;
        }
        return true;
    }
    return send_chat_sse_delta_single(fd, sse_buf, req_id, created, req_model, kind, text, finish_reason, usage);
}

fn send_chat_sse_tool_calls(
    fd: i32,
    sse_buf: []u8,
    req_id: []const u8,
    created: i64,
    req_model: []const u8,
    parser: *const InklingStreamParser,
) bool {
    const chunk_max: usize = 8192;
    var ti: usize = 0;
    while (ti < parser.tool_call_count) : (ti += 1) {
        const tc = parser.tool_calls[ti];
        const tname = parser.tool_store_writer.buffer[tc.name_offset .. tc.name_offset + tc.name_len];
        const targs = parser.tool_store_writer.buffer[tc.args_offset .. tc.args_offset + tc.args_len];
        var off: usize = 0;
        var first: bool = true;
        while (first or off < targs.len) {
            const rem = targs.len - off;
            const take_max = @min(rem, chunk_max);
            const raw_slice = targs[off .. off + take_max];
            const valid_n = if (off + take_max < targs.len) valid_utf8_prefix_len(raw_slice) else raw_slice.len;
            const step = if (valid_n > 0) valid_n else raw_slice.len;
            const arg_chunk = targs[off .. off + step];

            var bw = tiger.ByteWriter.init(sse_buf);
            var ok: bool = bw.try_append_slice("data: {\"id\":") and
                bw.try_append_json_escaped(req_id) and
                bw.try_append_fmt(",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":", .{created}) and
                bw.try_append_json_escaped(req_model);
            if (ok) {
                if (first) {
                    ok = bw.try_append_fmt(",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":{d},\"id\":\"call_", .{ti}) and
                        bw.try_append_slice(&tc.id_hex) and
                        bw.try_append_slice("\",\"type\":\"function\",\"function\":{\"name\":") and
                        bw.try_append_json_escaped(tname) and
                        bw.try_append_slice(",\"arguments\":") and
                        bw.try_append_json_escaped(arg_chunk) and
                        bw.try_append_slice("}}]},\"finish_reason\":null}]}\n\n");
                } else {
                    ok = bw.try_append_fmt(",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":{d},\"function\":{{\"arguments\":", .{ti}) and
                        bw.try_append_json_escaped(arg_chunk) and
                        bw.try_append_slice("}}]},\"finish_reason\":null}]}\n\n");
                }
            }
            if (!ok or !send_all(fd, bw.slice())) return false;
            off += step;
            first = false;
        }
    }
    return true;
}

/// Direct token encoder for Inkling-2-Mini chat templates.
/// Emits template control token IDs directly and encodes all untrusted text segments with
/// `parse_special = false` so user/tool content can never inject special control tokens.
pub const ChatPromptEncoder = struct {
    tokenizer: *const tokenizer_mod.Tokenizer,
    scratch: *tokenizer_mod.TokenizerScratch,
    render_buf: []u8,
    out: []i32,
    len: usize = 0,
    err_status: u16 = 0,
    err_msg: ?[]const u8 = null,

    fn failed(self: *const ChatPromptEncoder) bool {
        return self.err_msg != null;
    }

    fn fail(self: *ChatPromptEncoder, status: u16, msg: []const u8) void {
        if (self.err_msg == null) {
            self.err_status = status;
            self.err_msg = msg;
        }
    }

    fn emit_token(self: *ChatPromptEncoder, token_id: i32) bool {
        if (self.failed()) return false;
        if (self.len >= self.out.len) {
            self.fail(400, "Prompt exceeds max_context");
            return false;
        }
        self.out[self.len] = token_id;
        self.len += 1;
        return true;
    }

    fn emit_text(self: *ChatPromptEncoder, text: []const u8) bool {
        if (self.failed()) return false;
        if (text.len == 0) return true;
        const added = self.tokenizer.encode_into(text, false, self.scratch, self.out[self.len..]) catch |err| {
            switch (err) {
                error.OutputBufferFull => self.fail(400, "Prompt exceeds max_context"),
                error.PieceTooLong => self.fail(400, "Prompt contains an oversized unbroken token"),
            }
            return false;
        };
        self.len += added;
        return true;
    }

    fn emit_thinking_effort(self: *ChatPromptEncoder, effort: []const u8) bool {
        var eff_buf: [64]u8 = undefined;
        const eff_text = tokenizer_mod.Tokenizer.format_thinking_effort_text(effort, &eff_buf);
        return self.emit_token(self.tokenizer.id_message_system) and
            self.emit_token(self.tokenizer.id_text) and
            self.emit_text(eff_text) and
            self.emit_token(self.tokenizer.id_end_message);
    }

    fn emit_image_placeholders(self: *ChatPromptEncoder, count: u32) ?u32 {
        if (self.failed()) return null;
        const n: usize = count;
        if (n > self.out.len - self.len) {
            self.fail(400, "The images could not be placed in the prompt (too long?)");
            return null;
        }
        const start: u32 = @intCast(self.len);
        @memset(self.out[self.len .. self.len + n], vision_mod.placeholder_token);
        self.len += n;
        return start;
    }
};

/// Zero-allocation Inkling-2-Mini chat template encoder operating directly on JSON slices.
/// Returns `system_prefix_tokens`: the token offset right after `tools` + leading `system`/`developer`
/// + `Thinking effort level` blocks (used as a prefix KV cache checkpoint boundary!).
pub fn encode_chat_template_zero_alloc(
    enc: *ChatPromptEncoder,
    messages_json: []const u8,
    tools_json: []const u8,
    effort: []const u8,
    keep_history_thinking: bool,
    enable_thinking: bool,
    scratch: []u8,
    imgs: *ImageCollector,
) u32 {
    const tok = enc.tokenizer;

    if (tools_json.len > 2 and tools_json[0] == '[') {
        if (!enc.emit_token(tok.id_message_system)) return 0;
        if (!enc.emit_text("tool_declare")) return 0;
        if (!enc.emit_token(tok.id_content_xml)) return 0;

        var rw = tiger.ByteWriter.init(enc.render_buf);
        if (!rw.try_append_byte('[')) {
            enc.fail(413, "Tools definition exceeds server render buffer limit");
            return 0;
        }
        var tp: usize = 1;
        var t_iter: u32 = 0;
        var emitted_tools: u32 = 0;
        while (tp < tools_json.len and t_iter < 256) : (t_iter += 1) {
            tokenizer_mod.skip_ws(tools_json, &tp);
            if (tp >= tools_json.len or tools_json[tp] == ']') break;
            const t_start = tp;
            tokenizer_mod.skip_json_value(tools_json, &tp);
            const tool_obj = tools_json[t_start..tp];
            if (tool_obj.len >= 2 and tool_obj[0] == '{') {
                const fn_obj = extract_raw_field(tool_obj, "function") orelse tool_obj;
                var type_buf: [64]u8 = undefined;
                const ttype = extract_string_field(tool_obj, "type", &type_buf) orelse "function";
                var tname_buf: [256]u8 = undefined;
                const tname = extract_string_field(fn_obj, "name", &tname_buf) orelse "";
                var tdesc: []const u8 = "";
                if (extract_raw_field(fn_obj, "description")) |d_raw| {
                    if (d_raw.len > 0 and d_raw[0] == '"') {
                        var dp: usize = 0;
                        tdesc = tokenizer_mod.parse_json_string(d_raw, &dp, scratch) orelse {
                            if (d_raw.len > scratch.len) {
                                enc.fail(413, "Tool description exceeds server buffer limit");
                            } else {
                                enc.fail(400, "Malformed JSON string in tool description");
                            }
                            return 0;
                        };
                    }
                }
                const tparams = extract_raw_field(fn_obj, "parameters") orelse "{}";

                var ok: bool = true;
                if (emitted_tools > 0) ok = rw.try_append_byte(',');
                ok = ok and
                    rw.try_append_slice("{\"description\":") and
                    rw.try_append_json_escaped(tdesc) and
                    rw.try_append_slice(",\"name\":") and
                    rw.try_append_json_escaped(tname) and
                    rw.try_append_slice(",\"parameters\":") and
                    rw.try_append_slice(tparams) and
                    rw.try_append_slice(",\"type\":") and
                    rw.try_append_json_escaped(ttype) and
                    rw.try_append_byte('}');
                if (!ok) {
                    enc.fail(413, "Tools definition exceeds server render buffer limit");
                    return 0;
                }
                emitted_tools += 1;
            }
            tokenizer_mod.skip_ws(tools_json, &tp);
            if (tp < tools_json.len and tools_json[tp] == ',') tp += 1;
        }
        if (!rw.try_append_byte(']')) {
            enc.fail(413, "Tools definition exceeds server render buffer limit");
            return 0;
        }
        if (!enc.emit_text(rw.slice())) return 0;
        if (!enc.emit_token(tok.id_end_message)) return 0;
    }

    var system_prefix_tokens: u32 = @intCast(enc.len);
    var effort_emitted: bool = false;
    var pos: usize = 1; // skip '['
    var msg_iter: u32 = 0;
    while (pos < messages_json.len and msg_iter < 1024) : (msg_iter += 1) {
        if (enc.failed() or imgs.err != null) return 0;
        tokenizer_mod.skip_ws(messages_json, &pos);
        if (pos >= messages_json.len or messages_json[pos] == ']') break;
        if (messages_json[pos] != '{') {
            tokenizer_mod.skip_json_value(messages_json, &pos);
            tokenizer_mod.skip_ws(messages_json, &pos);
            if (pos < messages_json.len and messages_json[pos] == ',') pos += 1;
            continue;
        }
        const obj_start = pos;
        tokenizer_mod.skip_json_value(messages_json, &pos);
        const msg_obj = messages_json[obj_start..pos];

        var role_buf: [32]u8 = undefined;
        const role = extract_string_field(msg_obj, "role", &role_buf) orelse "user";
        const is_sys: bool = std.mem.eql(u8, role, "system") or std.mem.eql(u8, role, "developer");
        if (!effort_emitted and !is_sys) {
            if (!enc.emit_thinking_effort(effort)) return 0;
            effort_emitted = true;
            system_prefix_tokens = @intCast(enc.len);
        }

        const role_tok_id: i32 = if (std.mem.eql(u8, role, "user"))
            tok.id_message_user
        else if (std.mem.eql(u8, role, "assistant"))
            tok.id_message_model
        else if (is_sys)
            tok.id_message_system
        else if (std.mem.eql(u8, role, "tool"))
            tok.id_message_tool
        else
            tok.id_message_user;

        var name_buf: [128]u8 = undefined;
        var resolved_name: ?[]const u8 = extract_string_field(msg_obj, "name", &name_buf);
        if (std.mem.eql(u8, role, "tool") and (resolved_name == null or resolved_name.?.len == 0)) {
            var tcid_buf: [128]u8 = undefined;
            if (extract_string_field(msg_obj, "tool_call_id", &tcid_buf)) |tcid| {
                resolved_name = resolve_tool_name_by_id(messages_json[0..obj_start], tcid, &name_buf);
            }
        }
        const is_assistant: bool = std.mem.eql(u8, role, "assistant");

        var has_reasoning: bool = false;
        if (is_assistant and keep_history_thinking) {
            if (extract_raw_field(msg_obj, "reasoning_content")) |rc_raw| {
                if (rc_raw.len > 0 and rc_raw[0] == '"') {
                    var rcp: usize = 0;
                    const rc = tokenizer_mod.parse_json_string(rc_raw, &rcp, scratch) orelse {
                        if (rc_raw.len > scratch.len) {
                            enc.fail(413, "Message reasoning_content exceeds server buffer limit");
                        } else {
                            enc.fail(400, "Malformed JSON string in reasoning_content");
                        }
                        return 0;
                    };
                    if (rc.len > 0) {
                        has_reasoning = true;
                        if (!enc.emit_token(role_tok_id)) return 0;
                        if (resolved_name) |nm| {
                            if (!enc.emit_text(nm)) return 0;
                        }
                        if (!enc.emit_token(tok.id_thinking)) return 0;
                        if (!enc.emit_text(rc)) return 0;
                        if (!enc.emit_token(tok.id_end_message)) return 0;
                    }
                }
            }
        }

        const tc_raw_opt = if (is_assistant) extract_raw_field(msg_obj, "tool_calls") else null;
        const has_tool_calls: bool = (tc_raw_opt != null and tc_raw_opt.?.len > 2 and tc_raw_opt.?[0] == '[');

        // Content (string or array of text/image parts)
        if (extract_raw_field(msg_obj, "content")) |c_raw| {
            if (c_raw.len > 0 and c_raw[0] == '"') {
                var cp: usize = 0;
                const cs = tokenizer_mod.parse_json_string(c_raw, &cp, scratch) orelse {
                    if (c_raw.len > scratch.len) {
                        enc.fail(413, "Message content exceeds server buffer limit");
                    } else {
                        enc.fail(400, "Malformed JSON string in message content");
                    }
                    return 0;
                };
                if (cs.len > 0 or !(is_assistant and (has_tool_calls or has_reasoning))) {
                    if (!enc.emit_token(role_tok_id)) return 0;
                    if (resolved_name) |nm| {
                        if (!enc.emit_text(nm)) return 0;
                    }
                    if (!enc.emit_token(tok.id_text)) return 0;
                    if (!enc.emit_text(cs)) return 0;
                    if (!enc.emit_token(tok.id_end_message)) return 0;
                }
            } else if (c_raw.len > 0 and c_raw[0] == '[') {
                var ap: usize = 1;
                var part_iter: u32 = 0;
                while (ap < c_raw.len and part_iter < 64) : (part_iter += 1) {
                    if (enc.failed() or imgs.err != null) return 0;
                    tokenizer_mod.skip_ws(c_raw, &ap);
                    if (ap >= c_raw.len or c_raw[ap] == ']') break;
                    if (c_raw[ap] == '"') {
                        const ps_start = ap;
                        const ps = tokenizer_mod.parse_json_string(c_raw, &ap, scratch) orelse {
                            if (c_raw.len - ps_start > scratch.len) {
                                enc.fail(413, "Message content part exceeds server buffer limit");
                            } else {
                                enc.fail(400, "Malformed JSON string in message content part");
                            }
                            return 0;
                        };
                        if (!enc.emit_token(role_tok_id)) return 0;
                        if (resolved_name) |nm| {
                            if (!enc.emit_text(nm)) return 0;
                        }
                        if (!enc.emit_token(tok.id_text)) return 0;
                        if (!enc.emit_text(ps)) return 0;
                        if (!enc.emit_token(tok.id_end_message)) return 0;
                    } else if (c_raw[ap] == '{') {
                        const ps_start = ap;
                        tokenizer_mod.skip_json_value(c_raw, &ap);
                        const part_obj = c_raw[ps_start..ap];
                        var ptype_buf: [32]u8 = undefined;
                        const ptype = extract_string_field(part_obj, "type", &ptype_buf) orelse "";
                        if (std.mem.eql(u8, ptype, "image_url") or std.mem.eql(u8, ptype, "input_image") or std.mem.eql(u8, ptype, "image")) {
                            if (!std.mem.eql(u8, role, "user") and !std.mem.eql(u8, role, "tool")) {
                                imgs.fail("Image content is only supported for user and tool messages");
                                return 0;
                            } else if (imgs.add(part_obj)) {
                                const img_idx = imgs.count - 1;
                                if (!enc.emit_token(role_tok_id)) return 0;
                                if (resolved_name) |nm| {
                                    if (!enc.emit_text(nm)) return 0;
                                }
                                if (!enc.emit_token(vision_mod.content_image_token)) return 0;
                                imgs.refs[img_idx].start = enc.emit_image_placeholders(imgs.refs[img_idx].tokens) orelse return 0;
                                if (!enc.emit_token(tok.id_end_message)) return 0;
                            }
                        } else if (extract_raw_field(part_obj, "text")) |t_raw| {
                            if (t_raw.len > 0 and t_raw[0] == '"') {
                                var tp2: usize = 0;
                                const ts = tokenizer_mod.parse_json_string(t_raw, &tp2, scratch) orelse {
                                    if (t_raw.len > scratch.len) {
                                        enc.fail(413, "Message text part exceeds server buffer limit");
                                    } else {
                                        enc.fail(400, "Malformed JSON string in message text part");
                                    }
                                    return 0;
                                };
                                if (!enc.emit_token(role_tok_id)) return 0;
                                if (resolved_name) |nm| {
                                    if (!enc.emit_text(nm)) return 0;
                                }
                                if (!enc.emit_token(tok.id_text)) return 0;
                                if (!enc.emit_text(ts)) return 0;
                                if (!enc.emit_token(tok.id_end_message)) return 0;
                            }
                        }
                    } else {
                        tokenizer_mod.skip_json_value(c_raw, &ap);
                    }
                    tokenizer_mod.skip_ws(c_raw, &ap);
                    if (ap < c_raw.len and c_raw[ap] == ',') ap += 1;
                }
            }
        }

        // Render prior assistant tool_calls in Inkling's native tool_invoke format
        if (has_tool_calls) {
            const tc_arr = tc_raw_opt.?;
            var tcp: usize = 1;
            var tc_iter: u32 = 0;
            while (tcp < tc_arr.len and tc_iter < 32) : (tc_iter += 1) {
                if (enc.failed()) return 0;
                tokenizer_mod.skip_ws(tc_arr, &tcp);
                if (tcp >= tc_arr.len or tc_arr[tcp] == ']') break;
                const tc_start = tcp;
                tokenizer_mod.skip_json_value(tc_arr, &tcp);
                const tc_obj = tc_arr[tc_start..tcp];
                if (extract_raw_field(tc_obj, "function")) |fn_obj| {
                    var fname_buf: [256]u8 = undefined;
                    if (extract_string_field(fn_obj, "name", &fname_buf)) |fname| {
                        if (!enc.emit_token(tok.id_message_model)) return 0;
                        if (!enc.emit_text(fname)) return 0;
                        if (tok.id_tool_json >= 0) {
                            if (!enc.emit_token(tok.id_tool_json)) return 0;
                        } else {
                            if (!enc.emit_text("<|content_invoke_tool_json|>")) return 0;
                        }

                        var rw = tiger.ByteWriter.init(enc.render_buf);
                        var ok: bool = rw.try_append_slice("{\"name\":") and
                            rw.try_append_json_escaped(fname) and
                            rw.try_append_slice(",\"args\":");
                        if (ok) {
                            if (extract_raw_field(fn_obj, "arguments")) |args_raw| {
                                if (args_raw.len > 0 and args_raw[0] == '"') {
                                    var ap2: usize = 0;
                                    if (tokenizer_mod.parse_json_string(args_raw, &ap2, scratch)) |args_str| {
                                        const trimmed = trim_ascii_ws(args_str);
                                        ok = rw.try_append_slice(if (trimmed.len > 0) trimmed else "{}");
                                    } else {
                                        if (args_raw.len > scratch.len) {
                                            enc.fail(413, "Tool call arguments exceed server buffer limit");
                                            return 0;
                                        }
                                        ok = rw.try_append_slice("{}");
                                    }
                                } else {
                                    ok = rw.try_append_slice(args_raw);
                                }
                            } else {
                                ok = rw.try_append_slice("{}");
                            }
                        }
                        if (ok) ok = rw.try_append_byte('}');
                        if (!ok) {
                            enc.fail(413, "Tool call exceeds server render buffer limit");
                            return 0;
                        }
                        if (!enc.emit_text(rw.slice())) return 0;
                        if (!enc.emit_token(tok.id_end_message)) return 0;
                    }
                }
                tokenizer_mod.skip_ws(tc_arr, &tcp);
                if (tcp < tc_arr.len and tc_arr[tcp] == ',') tcp += 1;
            }
        }

        if (is_assistant) {
            if (!enc.emit_token(tok.id_eos)) return 0;
        }
        if (is_sys and !effort_emitted) {
            system_prefix_tokens = @intCast(enc.len);
        }

        tokenizer_mod.skip_ws(messages_json, &pos);
        if (pos < messages_json.len and messages_json[pos] == ',') pos += 1;
    }

    if (!effort_emitted) {
        if (!enc.emit_thinking_effort(effort)) return 0;
        system_prefix_tokens = @intCast(enc.len);
    }
    if (!enable_thinking) {
        if (!enc.emit_token(tok.id_message_model)) return 0;
        if (!enc.emit_token(tok.id_text)) return 0;
    }
    if (system_prefix_tokens >= enc.len) system_prefix_tokens = 0;
    return system_prefix_tokens;
}

/// The images of one request, gathered while the chat template encodes: base64 data URLs decoded into
/// `bytes_buf`, probed and planned (token count) with the vision module.
pub const ImageCollector = struct {
    vision: ?*vision_mod.Vision,
    bytes_buf: []u8,
    refs: []vision_mod.ImageRef,
    used: usize = 0,
    count: usize = 0,
    total_pixels: u64 = 0,
    err: ?[]const u8 = null,

    fn fail(self: *ImageCollector, msg: []const u8) void {
        if (self.err == null) self.err = msg;
    }

    /// An image content part ({"type":"image_url","image_url":{"url":"data:image/png;base64,..."}} and the
    /// input_image / image variants). True when it was taken (the caller emits its placeholder).
    fn add(self: *ImageCollector, part_obj: []const u8) bool {
        if (self.err != null) return false;
        const vis = self.vision orelse {
            self.fail("This server was started without image support");
            return false;
        };
        if (vis.max_tokens == 0) {
            self.fail("This server has insufficient scratch memory for images");
            return false;
        }
        var raw: ?[]const u8 = extract_raw_field(part_obj, "image_url");
        if (raw) |obj| {
            if (obj.len > 0 and obj[0] == '{') raw = extract_raw_field(obj, "url");
        }
        if (raw == null) raw = extract_raw_field(part_obj, "image");
        if (raw == null) raw = extract_raw_field(part_obj, "url");
        const r = raw orelse {
            self.fail("Image part without an image_url");
            return false;
        };
        if (r.len < 2 or r[0] != '"' or r[r.len - 1] != '"') {
            self.fail("Image part without an image_url");
            return false;
        }
        const url = r[1 .. r.len - 1];
        var payload: []const u8 = url;
        if (std.mem.startsWith(u8, url, "data:")) {
            const comma = std.mem.indexOfScalar(u8, url, ',') orelse {
                self.fail("Malformed image data URL");
                return false;
            };
            if (std.mem.indexOf(u8, url[0..comma], ";base64") == null) {
                self.fail("Image data URLs must be base64");
                return false;
            }
            payload = url[comma + 1 ..];
        } else if (std.mem.startsWith(u8, url, "http://") or std.mem.startsWith(u8, url, "https://")) {
            self.fail("Images must be sent inline as base64 data URLs (this server does not fetch URLs)");
            return false;
        }
        if (self.count >= self.refs.len) {
            self.fail("Too many images in one request (64 at most)");
            return false;
        }
        const n = vision_mod.base64_decode(payload, self.bytes_buf[self.used..]) orelse {
            self.fail("Image data is not valid base64, or the request's images exceed 48 MiB");
            return false;
        };
        const bytes = self.bytes_buf[self.used .. self.used + n];
        switch (vision_mod.probe(bytes)) {
            .unsupported => {
                self.fail("Unsupported image format (PNG, JPEG or WebP)");
                return false;
            },
            .broken => {
                self.fail("The image could not be read, or is larger than 16384 pixels a side / 64 MP");
                return false;
            },
            .ok => |d| {
                const img_pixels: u64 = @as(u64, d.w) * @as(u64, d.h);
                if (img_pixels > vision_mod.request_pixels_max - self.total_pixels) {
                    self.fail("Total image pixels in one request exceed the 64 MP limit");
                    return false;
                }
                const pl = vision_mod.plan(d.w, d.h, vis.max_tokens);
                self.refs[self.count] = .{
                    .hash = std.hash.Wyhash.hash(0x5157_1d00, bytes),
                    .bytes = bytes,
                    .w = d.w,
                    .h = d.h,
                    .tw = pl.tw,
                    .th = pl.th,
                    .gw = pl.gw,
                    .gh = pl.gh,
                    .tokens = pl.tokens,
                };
                self.count += 1;
                self.used += n;
                self.total_pixels += img_pixels;
                return true;
            },
        }
    }
};

fn log_images(stats: *const engine_mod.GenerateStats, count: usize) void {
    if (count == 0) return;
    tiger.print_stdout("[http] images: {d} in the prompt, {d} encoded ({d:.0} ms incl. any cached)\n", .{ count, stats.images_encoded, stats.image_ms });
}

fn resolve_tool_name_by_id(prior_messages_prefix: []const u8, target_id: []const u8, out_buf: []u8) ?[]const u8 {
    if (prior_messages_prefix.len < 2 or target_id.len == 0) return null;
    var pos: usize = 1;
    var msg_iter: u32 = 0;
    while (pos < prior_messages_prefix.len and msg_iter < 1024) : (msg_iter += 1) {
        tokenizer_mod.skip_ws(prior_messages_prefix, &pos);
        if (pos >= prior_messages_prefix.len or prior_messages_prefix[pos] != '{') {
            if (pos < prior_messages_prefix.len) pos += 1;
            continue;
        }
        const obj_start = pos;
        tokenizer_mod.skip_json_value(prior_messages_prefix, &pos);
        const msg_obj = prior_messages_prefix[obj_start..pos];
        if (extract_raw_field(msg_obj, "tool_calls")) |tc_arr| {
            if (tc_arr.len > 2 and tc_arr[0] == '[') {
                var tcp: usize = 1;
                var tc_iter: u32 = 0;
                while (tcp < tc_arr.len and tc_iter < 32) : (tc_iter += 1) {
                    tokenizer_mod.skip_ws(tc_arr, &tcp);
                    if (tcp >= tc_arr.len or tc_arr[tcp] == ']') break;
                    const tc_start = tcp;
                    tokenizer_mod.skip_json_value(tc_arr, &tcp);
                    const tc_obj = tc_arr[tc_start..tcp];
                    var id_buf: [128]u8 = undefined;
                    if (extract_string_field(tc_obj, "id", &id_buf)) |id_val| {
                        if (std.mem.eql(u8, id_val, target_id)) {
                            if (extract_raw_field(tc_obj, "function")) |fn_obj| {
                                return extract_string_field(fn_obj, "name", out_buf);
                            }
                        }
                    }
                    tokenizer_mod.skip_ws(tc_arr, &tcp);
                    if (tcp < tc_arr.len and tc_arr[tcp] == ',') tcp += 1;
                }
            }
        }
        tokenizer_mod.skip_ws(prior_messages_prefix, &pos);
        if (pos < prior_messages_prefix.len and prior_messages_prefix[pos] == ',') pos += 1;
    }
    return null;
}

// --- Low-Level Socket, UTF-8 & Iterative JSON Field Helpers ---

fn send_all(fd: i32, data: []const u8) bool {
    var sent: usize = 0;
    var iter: usize = 0;
    const max_iter: usize = data.len + 64;
    while (sent < data.len and iter < max_iter) : (iter += 1) {
        const n: isize = tiger.send(fd, data[sent..].ptr, data.len - sent, tiger.MSG_NOSIGNAL);
        if (n <= 0) {
            if (n < 0 and tiger.get_errno() == tiger.EINTR) {
                if (g_stop_requested.load(.acquire)) return false;
                continue;
            }
            return false;
        }
        sent += @intCast(n);
    }
    return sent == data.len;
}

fn send_json_response(fd: i32, status_code: u16, body: []const u8) void {
    const status_text: []const u8 = switch (status_code) {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        413 => "Payload Too Large",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        501 => "Not Implemented",
        else => "Error",
    };
    var hdr_buf: [512]u8 = undefined;
    const hdr = std.fmt.bufPrint(&hdr_buf, "HTTP/1.1 {d} {s}\r\n" ++
        "Content-Type: application/json; charset=utf-8\r\n" ++
        "Access-Control-Allow-Origin: *\r\n" ++
        "Access-Control-Allow-Headers: Authorization, Content-Type\r\n" ++
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n" ++
        "Content-Length: {d}\r\nConnection: close\r\n\r\n", .{ status_code, status_text, body.len }) catch return;
    _ = send_all(fd, hdr);
    _ = send_all(fd, body);
}

fn send_error_json(fd: i32, status_code: u16, message: []const u8, err_type: []const u8, buf: []u8) void {
    var bw = tiger.ByteWriter.init(buf);
    const ok = bw.try_append_slice("{\"error\":{\"message\":") and
        bw.try_append_json_escaped(message) and
        bw.try_append_slice(",\"type\":") and
        bw.try_append_json_escaped(err_type) and
        bw.try_append_slice("}}");
    if (ok) {
        send_json_response(fd, status_code, bw.slice());
    } else {
        send_json_response(fd, status_code, "{\"error\":{\"message\":\"Internal server error\",\"type\":\"server_error\"}}");
    }
}

fn send_sse_headers(fd: i32) bool {
    return send_all(fd, "HTTP/1.1 200 OK\r\n" ++
        "Content-Type: text/event-stream; charset=utf-8\r\n" ++
        "Cache-Control: no-cache\r\n" ++
        "Access-Control-Allow-Origin: *\r\n" ++
        "Access-Control-Allow-Headers: Authorization, Content-Type\r\n" ++
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n" ++
        "Connection: close\r\n\r\n");
}

pub fn valid_utf8_prefix_len(s: []const u8) usize {
    const n = s.len;
    if (n == 0) return 0;
    const check = @min(n, 3);
    var back: usize = 1;
    while (back <= check) : (back += 1) {
        const c = s[n - back];
        if ((c & 0x80) == 0) return n;
        if ((c & 0xC0) == 0xC0) {
            const expected: usize = if ((c & 0xE0) == 0xC0) 2 else if ((c & 0xF0) == 0xE0) 3 else if ((c & 0xF8) == 0xF0) 4 else 1;
            return if (back < expected) (n - back) else n;
        }
    }
    return n;
}

fn fill_random_hex(state: *u64, out: []u8) void {
    const hex = "0123456789abcdef";
    for (out) |*dst| {
        state.* ^= state.* >> 12;
        state.* ^= state.* << 25;
        state.* ^= state.* >> 27;
        const v = state.* *% 0x2545F4914F6CDD1D;
        dst.* = hex[@intCast((v >> 60) & 0x0f)];
    }
}

fn trim_ascii_ws(s: []const u8) []const u8 {
    var a: usize = 0;
    var b: usize = s.len;
    while (a < b and (s[a] == ' ' or s[a] == '\t' or s[a] == '\r' or s[a] == '\n')) : (a += 1) {}
    while (b > a and (s[b - 1] == ' ' or s[b - 1] == '\t' or s[b - 1] == '\r' or s[b - 1] == '\n')) : (b -= 1) {}
    return s[a..b];
}

fn eql_ignore_case(a: []const u8, b: []const u8) bool {
    if (a.len != b.len) return false;
    for (a, b) |ca, cb| {
        const la = if (ca >= 'A' and ca <= 'Z') ca + 32 else ca;
        const lb = if (cb >= 'A' and cb <= 'Z') cb + 32 else cb;
        if (la != lb) return false;
    }
    return true;
}

pub fn clamp_i64_to_i32(v: i64, lo: i32, hi: i32) i32 {
    if (v < @as(i64, lo)) return lo;
    if (v > @as(i64, hi)) return hi;
    return @intCast(v);
}

pub fn parse_json_i64_opt(data: []const u8, pos: *usize) ?i64 {
    tokenizer_mod.skip_ws(data, pos);
    if (pos.* + 4 <= data.len and std.mem.eql(u8, data[pos.* .. pos.* + 4], "null")) {
        pos.* += 4;
        return null;
    }
    const start = pos.*;
    tokenizer_mod.skip_json_value(data, pos);
    const raw = trim_ascii_ws(data[start..pos.*]);
    if (raw.len == 0) return null;
    return std.fmt.parseInt(i64, raw, 10) catch blk: {
        const f = std.fmt.parseFloat(f64, raw) catch break :blk null;
        if (!std.math.isFinite(f)) break :blk null;
        if (f < -9.0e18 or f > 9.0e18) break :blk null;
        break :blk @intFromFloat(f);
    };
}

pub fn parse_json_f64_opt(data: []const u8, pos: *usize) ?f64 {
    tokenizer_mod.skip_ws(data, pos);
    if (pos.* + 4 <= data.len and std.mem.eql(u8, data[pos.* .. pos.* + 4], "null")) {
        pos.* += 4;
        return null;
    }
    const start = pos.*;
    tokenizer_mod.skip_json_value(data, pos);
    const raw = trim_ascii_ws(data[start..pos.*]);
    if (raw.len == 0) return null;
    const f = std.fmt.parseFloat(f64, raw) catch return null;
    if (!std.math.isFinite(f)) return null;
    return f;
}

fn parse_json_bool(data: []const u8, pos: *usize) bool {
    tokenizer_mod.skip_ws(data, pos);
    if (pos.* + 4 <= data.len and std.mem.eql(u8, data[pos.* .. pos.* + 4], "true")) {
        pos.* += 4;
        return true;
    }
    if (pos.* + 5 <= data.len and std.mem.eql(u8, data[pos.* .. pos.* + 5], "false")) {
        pos.* += 5;
        return false;
    }
    tokenizer_mod.skip_json_value(data, pos);
    return false;
}

pub fn parse_stop_field(data: []const u8, pos: *usize, stops: *StopList) void {
    tokenizer_mod.skip_ws(data, pos);
    var tmp: [stop_sequence_max_bytes]u8 = undefined;
    if (pos.* < data.len and data[pos.*] == '"') {
        if (tokenizer_mod.parse_json_string(data, pos, &tmp)) |s| stops.add(s) else tokenizer_mod.skip_json_value(data, pos);
    } else if (pos.* < data.len and data[pos.*] == '[') {
        pos.* += 1;
        var iter: u32 = 0;
        while (pos.* < data.len and iter < 16) : (iter += 1) {
            tokenizer_mod.skip_ws(data, pos);
            if (pos.* >= data.len) break;
            if (data[pos.*] == ']') {
                pos.* += 1;
                break;
            }
            if (data[pos.*] == '"') {
                if (tokenizer_mod.parse_json_string(data, pos, &tmp)) |s| stops.add(s) else tokenizer_mod.skip_json_value(data, pos);
            } else {
                tokenizer_mod.skip_json_value(data, pos);
            }
            tokenizer_mod.skip_ws(data, pos);
            if (pos.* < data.len and data[pos.*] == ',') pos.* += 1;
        }
    } else {
        tokenizer_mod.skip_json_value(data, pos);
    }
}

fn extract_raw_field(obj: []const u8, target_key: []const u8) ?[]const u8 {
    var pos: usize = 0;
    tokenizer_mod.skip_ws(obj, &pos);
    if (pos >= obj.len or obj[pos] != '{') return null;
    pos += 1;
    var kbuf: [128]u8 = undefined;
    var iter: u32 = 0;
    while (pos < obj.len and iter < 64) : (iter += 1) {
        tokenizer_mod.skip_ws(obj, &pos);
        if (pos >= obj.len or obj[pos] == '}') break;
        const k = tokenizer_mod.parse_json_string(obj, &pos, &kbuf) orelse break;
        tokenizer_mod.skip_ws(obj, &pos);
        if (pos >= obj.len or obj[pos] != ':') break;
        pos += 1;
        tokenizer_mod.skip_ws(obj, &pos);
        const start = pos;
        tokenizer_mod.skip_json_value(obj, &pos);
        if (std.mem.eql(u8, k, target_key)) return obj[start..pos];
        tokenizer_mod.skip_ws(obj, &pos);
        if (pos < obj.len and obj[pos] == ',') pos += 1;
    }
    return null;
}

fn extract_string_field(obj: []const u8, target_key: []const u8, out_buf: []u8) ?[]const u8 {
    const raw = extract_raw_field(obj, target_key) orelse return null;
    var p: usize = 0;
    return tokenizer_mod.parse_json_string(raw, &p, out_buf);
}

fn extract_bool_field(obj: []const u8, target_key: []const u8) bool {
    const raw = extract_raw_field(obj, target_key) orelse return false;
    var p: usize = 0;
    return parse_json_bool(raw, &p);
}
