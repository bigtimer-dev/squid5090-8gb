// Multi-slot host-RAM + disk-backed prefix KV snapshot store for squid5090.
// Preserves shared system prompts, multiple concurrent agent threads, and warm state across restarts.
// Zero extra VRAM; atomic disk persistence (<cache_dir>/<fingerprint>/slot_XX.sqkv).

const std = @import("std");
const tiger = @import("tiger.zig");
const vision_mod = @import("vision.zig");

pub const max_slots: usize = 32;
pub const magic_bytes: [8]u8 = "SQKV0001".*;
pub const format_version: u32 = 1;

const flag_use_mtp: u32 = 1 << 0;
const flag_system_prefix: u32 = 1 << 1;
const flag_known_mask: u32 = flag_use_mtp | flag_system_prefix;

pub const StoredImage = extern struct {
    start: u32 = 0,
    tokens: u32 = 0,
    hash: u64 = 0,
};

pub const FileHeader = extern struct {
    magic: [8]u8 = magic_bytes,
    version: u32 = format_version,
    flags: u32 = 0,
    fingerprint: u64 = 0,
    token_count: u32 = 0,
    image_count: u32 = 0,
    local_state_bytes: u64 = 0,
    global_kv_bytes: u64 = 0,
    tokens_hash: u64 = 0,
    last_used_epoch: i64 = 0,
    payload_hash: u64 = 0,
    reserved: [56]u8 = @splat(0),
};

comptime {
    if (@sizeOf(StoredImage) != 16) {
        @compileError("StoredImage must be exactly 16 bytes");
    }
    if (@sizeOf(FileHeader) != 128) {
        @compileError("FileHeader must be exactly 128 bytes");
    }
}

pub const FileLayout = struct {
    payload_offset: u64,
    total_bytes: u64,
};

pub fn compute_file_layout(
    token_count: u32,
    image_count: u32,
    local_state_bytes: u64,
    global_kv_bytes: u64,
) ?FileLayout {
    const tok_bytes = std.math.mul(u64, @as(u64, token_count), @sizeOf(i32)) catch return null;
    const img_bytes = std.math.mul(u64, @as(u64, image_count), @sizeOf(StoredImage)) catch return null;
    const h_plus_tok = std.math.add(u64, @sizeOf(FileHeader), tok_bytes) catch return null;
    const payload_offset = std.math.add(u64, h_plus_tok, img_bytes) catch return null;
    const payload_bytes = std.math.add(u64, local_state_bytes, global_kv_bytes) catch return null;
    const total_bytes = std.math.add(u64, payload_offset, payload_bytes) catch return null;
    return .{
        .payload_offset = payload_offset,
        .total_bytes = total_bytes,
    };
}

pub fn compute_payload_hash(payload: []const u8) u64 {
    const h: u64 = std.hash.Wyhash.hash(0x5351_4b56_5041_594c, payload);
    return if (h == 0) 1 else h;
}

pub const Slot = struct {
    used: bool = false,
    slot_id: u64 = 0,
    token_count: u32 = 0,
    use_mtp: bool = false,
    is_system_prefix: bool = false,
    tokens_hash: u64 = 0,
    payload_hash: u64 = 0,
    last_used_seq: u64 = 0,
    last_used_epoch: i64 = 0,
    tokens: []i32 = &.{},
    image_count: u32 = 0,
    images: [vision_mod.images_per_request_max]vision_mod.SessionImage = undefined,
    local_state_bytes: usize = 0,
    global_kv_bytes: usize = 0,
    ram_payload: []u8 = &.{},
    on_disk: bool = false,
    disk_bytes: u64 = 0,
};

pub const LoadedPayload = struct {
    data: []u8,
    owned_temp: bool,
    from_disk: bool,
    token_count: u32,
    slot_id: u64,
    is_system_prefix: bool,
    local_state_bytes: usize,
    global_kv_bytes: usize,
};

pub const SaveReservation = struct {
    slot_idx: usize,
    buf: []u8,
    tok_copy: []i32,
    keep_in_ram: bool,
};

const WriteMeta = struct {
    token_count: u32,
    image_count: u32,
    use_mtp: bool,
    is_system_prefix: bool,
    local_state_bytes: usize,
    global_kv_bytes: usize,
    tokens_hash: u64,
    payload_hash: u64,
    last_used_epoch: i64,
};

pub const PrefixStore = struct {
    enabled: bool = false,
    disk_enabled: bool = false,
    dir_path: [512]u8 = @splat(0),
    dir_len: usize = 0,
    dir_fd: i32 = -1,
    lock_fd: i32 = -1,
    fingerprint: u64 = 0,
    local_state_bytes: usize = 0,
    context_tokens_max: u32 = 0,
    min_tokens: u32 = 256,
    ram_budget_bytes: u64 = 4096 * 1024 * 1024,
    disk_budget_bytes: u64 = 16384 * 1024 * 1024,
    ram_used_bytes: u64 = 0,
    disk_used_bytes: u64 = 0,
    access_seq: u64 = 0,
    next_slot_id: u64 = 1,
    slots: [max_slots]Slot = @splat(.{}),

    ram_hits: u64 = 0,
    disk_hits: u64 = 0,
    saves: u64 = 0,

    // Test-only fault injection: 0 = normal, 1 = fail payload alloc, 2 = fail token alloc.
    test_oom_mode: u8 = 0,

    pub fn init(
        self: *PrefixStore,
        cache_dir_override: []const u8,
        disable_disk: bool,
        fingerprint: u64,
        local_state_bytes: usize,
        context_tokens_max: u32,
        expected_global_kv_fn: *const fn (*const anyopaque, u32) usize,
        expected_ctx: *const anyopaque,
    ) void {
        self.* = .{};

        if (tiger.getenv("SQUID_PREFIX_STORE")) |env_on| {
            if (std.mem.eql(u8, std.mem.span(env_on), "0")) {
                tiger.print_stdout("[cache] PrefixStore disabled via SQUID_PREFIX_STORE=0\n", .{});
                return;
            }
        }

        self.fingerprint = fingerprint;
        self.local_state_bytes = local_state_bytes;
        self.context_tokens_max = context_tokens_max;

        if (tiger.getenv("SQUID_PREFIX_CACHE_RAM_MB")) |v| {
            const mb = std.fmt.parseInt(u64, std.mem.span(v), 10) catch 4096;
            self.ram_budget_bytes = mb *| (1024 * 1024);
        }
        if (tiger.getenv("SQUID_PREFIX_CACHE_DISK_MB")) |v| {
            const mb = std.fmt.parseInt(u64, std.mem.span(v), 10) catch 16384;
            self.disk_budget_bytes = mb *| (1024 * 1024);
        }
        if (tiger.getenv("SQUID_PREFIX_CACHE_MIN_TOKENS")) |v| {
            const mt = std.fmt.parseInt(u32, std.mem.span(v), 10) catch 256;
            self.min_tokens = @max(mt, 64);
        }

        // Resolve disk directory (CLI override > env > $XDG_CACHE_HOME > $HOME/.cache)
        var base_dir_buf: [384]u8 = undefined;
        var base_dir: []const u8 = "";
        if (!disable_disk and self.disk_budget_bytes > 0) {
            if (cache_dir_override.len > 0) {
                base_dir = cache_dir_override;
            } else if (tiger.getenv("SQUID_PREFIX_CACHE_DIR")) |env_dir| {
                base_dir = std.mem.span(env_dir);
            } else if (tiger.getenv("XDG_CACHE_HOME")) |xdg| {
                const s = std.mem.span(xdg);
                if (s.len > 0 and s.len + 32 < base_dir_buf.len) {
                    base_dir = std.fmt.bufPrint(&base_dir_buf, "{s}/squid5090/prefix-cache", .{s}) catch "";
                }
            } else if (tiger.getenv("HOME")) |home| {
                const s = std.mem.span(home);
                if (s.len > 0 and s.len + 40 < base_dir_buf.len) {
                    base_dir = std.fmt.bufPrint(&base_dir_buf, "{s}/.cache/squid5090/prefix-cache", .{s}) catch "";
                }
            }
            if (std.mem.eql(u8, base_dir, "none") or std.mem.eql(u8, base_dir, "0")) {
                base_dir = "";
            }
        }

        if (base_dir.len > 0 and base_dir.len + 24 < self.dir_path.len) {
            const full = std.fmt.bufPrint(&self.dir_path, "{s}/{x:0>16}", .{ base_dir, fingerprint }) catch "";
            if (full.len > 0 and ensure_dir_recursive(full)) {
                self.dir_len = full.len;
                self.dir_path[self.dir_len] = 0;
                const dir_z: [*:0]const u8 = @ptrCast(self.dir_path[0 .. self.dir_len + 1].ptr);
                const dfd: i32 = tiger.open(dir_z, tiger.O_RDONLY | tiger.O_DIRECTORY | tiger.O_CLOEXEC);
                if (dfd < 0) {
                    tiger.print_stderr("[cache] PrefixStore warning: could not open dir '{s}'; running RAM-only\n", .{full});
                    self.dir_len = 0;
                } else {
                    var lock_buf: [600]u8 = undefined;
                    const lock_path = self.format_lock_path(&lock_buf);
                    const lfd: i32 = tiger.open(
                        lock_path,
                        tiger.O_RDWR | tiger.O_CREAT | tiger.O_CLOEXEC,
                        @as(u32, 0o600),
                    );
                    if (lfd < 0) {
                        _ = tiger.close(dfd);
                        tiger.print_stderr("[cache] PrefixStore warning: could not open lockfile in '{s}'; running RAM-only\n", .{full});
                        self.dir_len = 0;
                    } else if (!acquire_flock_nonblocking(lfd)) {
                        _ = tiger.close(lfd);
                        _ = tiger.close(dfd);
                        tiger.print_stderr("[cache] PrefixStore warning: '{s}' is locked by another instance; running RAM-only\n", .{full});
                        self.dir_len = 0;
                    } else {
                        self.dir_fd = dfd;
                        self.lock_fd = lfd;
                        self.disk_enabled = true;
                    }
                }
            } else if (full.len > 0) {
                tiger.print_stderr("[cache] PrefixStore warning: could not create '{s}'; running RAM-only\n", .{full});
            }
        }

        if (self.ram_budget_bytes == 0 and !self.disk_enabled) {
            return;
        }
        self.enabled = true;

        var loaded_count: usize = 0;
        if (self.disk_enabled) {
            loaded_count = self.scan_disk_slots(expected_global_kv_fn, expected_ctx);
        }

        if (self.disk_enabled) {
            tiger.print_stdout(
                "[cache] PrefixStore enabled (slots={d}, RAM<={d} MiB, disk<={d} MiB at {s}, loaded={d} persisted, min_tok={d})\n",
                .{
                    max_slots,
                    self.ram_budget_bytes / (1024 * 1024),
                    self.disk_budget_bytes / (1024 * 1024),
                    self.dir_slice(),
                    loaded_count,
                    self.min_tokens,
                },
            );
        } else {
            tiger.print_stdout(
                "[cache] PrefixStore enabled (slots={d}, RAM<={d} MiB, disk=off, min_tok={d})\n",
                .{ max_slots, self.ram_budget_bytes / (1024 * 1024), self.min_tokens },
            );
        }
    }

    pub fn deinit(self: *PrefixStore) void {
        if (self.enabled) {
            for (&self.slots) |*slot| {
                if (slot.tokens.len > 0) tiger.free_host_slice(i32, slot.tokens);
                if (slot.ram_payload.len > 0) tiger.free_host_slice(u8, slot.ram_payload);
                slot.* = .{};
            }
        }
        if (self.lock_fd >= 0) {
            _ = tiger.close(self.lock_fd);
            self.lock_fd = -1;
        }
        if (self.dir_fd >= 0) {
            _ = tiger.close(self.dir_fd);
            self.dir_fd = -1;
        }
        self.* = .{};
    }

    pub fn dir_slice(self: *const PrefixStore) []const u8 {
        return self.dir_path[0..self.dir_len];
    }

    fn format_lock_path(self: *const PrefixStore, buf: []u8) [*:0]const u8 {
        const s = std.fmt.bufPrint(buf[0 .. buf.len - 1], "{s}/prefix_store.lock", .{self.dir_slice()}) catch unreachable;
        buf[s.len] = 0;
        return @ptrCast(buf[0 .. s.len + 1].ptr);
    }

    fn format_slot_path(self: *const PrefixStore, buf: []u8, idx: usize, tmp: bool) [*:0]const u8 {
        const s = if (tmp)
            std.fmt.bufPrint(buf[0 .. buf.len - 1], "{s}/slot_{d:0>2}.sqkv.{d}.tmp", .{ self.dir_slice(), idx, tiger.getpid() }) catch unreachable
        else
            std.fmt.bufPrint(buf[0 .. buf.len - 1], "{s}/slot_{d:0>2}.sqkv", .{ self.dir_slice(), idx }) catch unreachable;
        buf[s.len] = 0;
        return @ptrCast(buf[0 .. s.len + 1].ptr);
    }

    pub fn compute_tokens_hash(tokens: []const i32, images: []const vision_mod.SessionImage) u64 {
        var h: u64 = 14695981039346656037;
        h = tiger.hash_update_u64(h, tokens.len);
        const raw_bytes: [*]const u8 = @ptrCast(tokens.ptr);
        h = tiger.hash_update_bytes(h, raw_bytes[0 .. tokens.len * @sizeOf(i32)]);
        h = tiger.hash_update_u64(h, images.len);
        for (images) |im| {
            h = tiger.hash_update_u64(h, im.start);
            h = tiger.hash_update_u64(h, im.tokens);
            h = tiger.hash_update_u64(h, im.hash);
        }
        return h;
    }

    fn images_match_session(a: []const vision_mod.SessionImage, b: []const vision_mod.SessionImage) bool {
        if (a.len != b.len) return false;
        for (a, b) |x, y| {
            if (x.start != y.start or x.tokens != y.tokens or x.hash != y.hash) return false;
        }
        return true;
    }

    fn images_match_prompt(slot_imgs: []const vision_mod.SessionImage, prompt_imgs: []const vision_mod.ImageRef, prefix_len: u32) bool {
        // Every image in slot must appear at exact same start/tokens/hash in prompt_imgs.
        for (slot_imgs) |si| {
            if (si.start >= prefix_len) return false;
            var matched: bool = false;
            for (prompt_imgs) |pi| {
                if (pi.start == si.start and pi.tokens == si.tokens and pi.hash == si.hash) {
                    matched = true;
                    break;
                }
            }
            if (!matched) return false;
        }
        // Every image in prompt_imgs that starts inside [0..prefix_len) must appear in slot_imgs.
        for (prompt_imgs) |pi| {
            if (pi.start >= prefix_len) continue;
            if (pi.start + pi.tokens > prefix_len) return false; // image straddles prefix end
            var matched: bool = false;
            for (slot_imgs) |si| {
                if (si.start == pi.start and si.tokens == pi.tokens and si.hash == pi.hash) {
                    matched = true;
                    break;
                }
            }
            if (!matched) return false;
        }
        return true;
    }

    pub fn has_exact(
        self: *PrefixStore,
        tokens: []const i32,
        images: []const vision_mod.SessionImage,
        use_mtp: bool,
        promote_system: bool,
    ) ?u64 {
        if (!self.enabled or tokens.len == 0) return null;
        const th = compute_tokens_hash(tokens, images);
        for (&self.slots, 0..) |*slot, idx| {
            if (!slot.used) continue;
            if (slot.use_mtp != use_mtp or slot.token_count != tokens.len or slot.tokens_hash != th) continue;
            if (!std.mem.eql(i32, slot.tokens, tokens)) continue;
            if (!images_match_session(slot.images[0..slot.image_count], images)) continue;
            self.access_seq += 1;
            slot.last_used_seq = self.access_seq;
            slot.last_used_epoch = tiger.epoch_seconds();
            if (promote_system and !slot.is_system_prefix) {
                slot.is_system_prefix = true;
                if (self.disk_enabled and slot.on_disk) {
                    self.sync_slot_header_flags_to_disk(idx);
                }
            }
            return slot.slot_id;
        }
        return null;
    }

    fn sync_slot_header_flags_to_disk(self: *PrefixStore, idx: usize) void {
        const slot = &self.slots[idx];
        var path_buf: [640]u8 = undefined;
        const path_z = self.format_slot_path(&path_buf, idx, false);
        const fd = tiger.open(path_z, tiger.O_RDWR | tiger.O_CLOEXEC);
        if (fd < 0) return;
        defer _ = tiger.close(fd);
        var hdr: FileHeader = undefined;
        if (!tiger.read_fd_exact(fd, std.mem.asBytes(&hdr))) return;
        if (!std.mem.eql(u8, &hdr.magic, &magic_bytes) or
            hdr.version != format_version or
            hdr.fingerprint != self.fingerprint or
            hdr.token_count != slot.token_count or
            hdr.tokens_hash != slot.tokens_hash)
        {
            return;
        }
        if (slot.is_system_prefix) {
            hdr.flags |= flag_system_prefix;
        } else {
            hdr.flags &= ~flag_system_prefix;
        }
        hdr.last_used_epoch = slot.last_used_epoch;
        if (tiger.lseek(fd, 0, tiger.SEEK_SET) != 0) return;
        if (!tiger.write_fd_exact(fd, std.mem.asBytes(&hdr))) return;
        _ = tiger.fsync(fd);
    }

    /// Find the longest stored prefix that exactly matches prompt[0..L] (with L < prompt.len).
    pub fn find_best_match(
        self: *const PrefixStore,
        prompt: []const i32,
        prompt_imgs: []const vision_mod.ImageRef,
        use_mtp: bool,
    ) ?usize {
        if (!self.enabled or prompt.len <= 1) return null;
        var best_idx: ?usize = null;
        var best_len: u32 = 0;
        var best_in_ram: bool = false;

        for (self.slots, 0..) |slot, idx| {
            if (!slot.used) continue;
            if (slot.use_mtp != use_mtp) continue;
            if (slot.token_count == 0 or slot.token_count >= prompt.len) continue;
            if (slot.token_count < best_len) continue;
            if (slot.token_count == best_len and best_in_ram and slot.ram_payload.len == 0) continue;
            if (!std.mem.eql(i32, slot.tokens, prompt[0..slot.token_count])) continue;
            if (!images_match_prompt(slot.images[0..slot.image_count], prompt_imgs, slot.token_count)) continue;

            best_idx = idx;
            best_len = slot.token_count;
            best_in_ram = (slot.ram_payload.len > 0);
        }
        return best_idx;
    }

    /// Load payload for `slot_idx` (zero-I/O if RAM-resident, else read from disk and cache if it fits RAM budget).
    pub fn acquire_payload(self: *PrefixStore, slot_idx: usize) ?LoadedPayload {
        tiger.assert(self.enabled and slot_idx < max_slots);
        const slot = &self.slots[slot_idx];
        tiger.assert(slot.used);

        self.access_seq += 1;
        slot.last_used_seq = self.access_seq;
        slot.last_used_epoch = tiger.epoch_seconds();

        if (slot.ram_payload.len > 0) {
            self.ram_hits += 1;
            return .{
                .data = slot.ram_payload,
                .owned_temp = false,
                .from_disk = false,
                .token_count = slot.token_count,
                .slot_id = slot.slot_id,
                .is_system_prefix = slot.is_system_prefix,
                .local_state_bytes = slot.local_state_bytes,
                .global_kv_bytes = slot.global_kv_bytes,
            };
        }

        if (!slot.on_disk or !self.disk_enabled) return null;

        const payload_bytes: usize = std.math.add(usize, slot.local_state_bytes, slot.global_kv_bytes) catch return null;
        var keep_in_ram: bool = (payload_bytes <= self.ram_budget_bytes);
        if (keep_in_ram) {
            self.evict_ram_to_fit(self.ram_budget_bytes - payload_bytes, slot_idx, null);
            keep_in_ram = (self.ram_used_bytes <= self.ram_budget_bytes - payload_bytes);
        }

        const buf = self.alloc_payload_bytes(payload_bytes) orelse return null;
        if (!self.read_slot_payload_from_disk(slot_idx, buf)) {
            if (buf.len > 0) tiger.free_host_slice(u8, buf);
            self.drop_slot(slot_idx, true);
            return null;
        }

        self.disk_hits += 1;
        if (keep_in_ram) {
            slot.ram_payload = buf;
            self.ram_used_bytes += payload_bytes;
        }
        return .{
            .data = buf,
            .owned_temp = !keep_in_ram,
            .from_disk = true,
            .token_count = slot.token_count,
            .slot_id = slot.slot_id,
            .is_system_prefix = slot.is_system_prefix,
            .local_state_bytes = slot.local_state_bytes,
            .global_kv_bytes = slot.global_kv_bytes,
        };
    }

    pub fn release_payload(_: *PrefixStore, loaded: LoadedPayload) void {
        if (loaded.owned_temp and loaded.data.len > 0) {
            tiger.free_host_slice(u8, loaded.data);
        }
    }

    pub fn abort_save(_: *PrefixStore, res: SaveReservation) void {
        if (res.buf.len > 0) tiger.free_host_slice(u8, res.buf);
        if (res.tok_copy.len > 0) tiger.free_host_slice(i32, res.tok_copy);
    }

    /// Reserve a slot and payload + token buffers to fill with `[local_state | global_kv]`.
    /// Does not drop or evict any existing victim slot before all allocations succeed.
    /// Returns null if identical prefix already exists, budgets are blocked by pinned slots, or allocation fails.
    pub fn begin_save(
        self: *PrefixStore,
        tokens: []const i32,
        images: []const vision_mod.SessionImage,
        use_mtp: bool,
        is_system_prefix: bool,
        supersede_id: u64,
        pinned_idx: ?usize,
        global_kv_bytes: usize,
    ) ?SaveReservation {
        if (!self.enabled or tokens.len < self.min_tokens or tokens.len > self.context_tokens_max) return null;
        if (images.len > vision_mod.images_per_request_max) return null;
        if (self.has_exact(tokens, images, use_mtp, is_system_prefix) != null) return null;

        const payload_bytes: usize = std.math.add(usize, self.local_state_bytes, global_kv_bytes) catch return null;
        const layout = compute_file_layout(
            @intCast(tokens.len),
            @intCast(images.len),
            self.local_state_bytes,
            global_kv_bytes,
        ) orelse return null;

        var pinned_ram: u64 = 0;
        var pinned_disk: u64 = 0;
        if (pinned_idx) |pidx| {
            if (pidx < max_slots and self.slots[pidx].used) {
                pinned_ram = self.slots[pidx].ram_payload.len;
                if (self.slots[pidx].on_disk) pinned_disk = self.slots[pidx].disk_bytes;
            }
        }

        const can_ram: bool = (payload_bytes <= self.ram_budget_bytes) and (pinned_ram <= self.ram_budget_bytes - payload_bytes);
        const can_disk: bool = self.disk_enabled and (layout.total_bytes <= self.disk_budget_bytes) and (pinned_disk <= self.disk_budget_bytes - layout.total_bytes);
        if (!can_ram and !can_disk) return null;

        // Pick target slot (do not mutate it until commit_save):
        // 1. Supersede active session's previous non-system slot if provided
        // 2. First unused slot
        // 3. LRU victim (preferring non-system slots over system prefixes, never pinned_idx)
        var target_idx: ?usize = null;
        if (!is_system_prefix and supersede_id != 0) {
            for (self.slots, 0..) |slot, idx| {
                if (slot.used and slot.slot_id == supersede_id and !slot.is_system_prefix and (pinned_idx == null or pinned_idx.? != idx)) {
                    target_idx = idx;
                    break;
                }
            }
        }
        if (target_idx == null) {
            for (self.slots, 0..) |slot, idx| {
                if (!slot.used) {
                    target_idx = idx;
                    break;
                }
            }
        }
        if (target_idx == null) {
            target_idx = self.pick_lru_slot(pinned_idx, true) orelse self.pick_lru_slot(pinned_idx, false);
        }
        const idx = target_idx orelse return null;

        // Allocate BOTH payload and token buffers before dropping or evicting any victim slot.
        const buf = self.alloc_payload_bytes(payload_bytes) orelse return null;
        const tok_copy = self.alloc_token_slice(tokens.len) orelse {
            if (buf.len > 0) tiger.free_host_slice(u8, buf);
            return null;
        };
        return .{
            .slot_idx = idx,
            .buf = buf,
            .tok_copy = tok_copy,
            .keep_in_ram = can_ram,
        };
    }

    pub fn commit_save(
        self: *PrefixStore,
        res: SaveReservation,
        tokens: []const i32,
        images: []const vision_mod.SessionImage,
        use_mtp: bool,
        is_system_prefix: bool,
        global_kv_bytes: usize,
        pinned_idx: ?usize,
    ) u64 {
        tiger.assert(self.enabled and res.slot_idx < max_slots);
        tiger.assert(res.tok_copy.len == tokens.len);
        tiger.assert(images.len <= vision_mod.images_per_request_max);

        const slot_idx = res.slot_idx;
        const old_slot = &self.slots[slot_idx];
        const old_ram: u64 = if (old_slot.used) old_slot.ram_payload.len else 0;
        const old_disk: u64 = if (old_slot.used and old_slot.on_disk) old_slot.disk_bytes else 0;

        const layout = compute_file_layout(
            @intCast(tokens.len),
            @intCast(images.len),
            self.local_state_bytes,
            global_kv_bytes,
        ) orelse {
            self.abort_save(res);
            return 0;
        };

        // Evict other RAM slots if needed and re-check budget after eviction.
        var keep_ram: bool = res.keep_in_ram and (res.buf.len <= self.ram_budget_bytes);
        if (keep_ram) {
            const ram_cap: u64 = (self.ram_budget_bytes - res.buf.len) +| old_ram;
            self.evict_ram_to_fit(ram_cap, slot_idx, pinned_idx);
            const eff_ram: u64 = self.ram_used_bytes -| old_ram;
            keep_ram = (eff_ram <= self.ram_budget_bytes - res.buf.len);
        }

        // Evict other disk slots if needed and re-check budget after eviction.
        var can_disk: bool = self.disk_enabled and (layout.total_bytes <= self.disk_budget_bytes);
        if (can_disk) {
            const disk_cap: u64 = (self.disk_budget_bytes - layout.total_bytes) +| old_disk;
            self.evict_disk_to_fit(disk_cap, slot_idx, pinned_idx);
            const eff_disk: u64 = self.disk_used_bytes -| old_disk;
            can_disk = (eff_disk <= self.disk_budget_bytes - layout.total_bytes);
        }

        if (!keep_ram and !can_disk) {
            // Pinned slots blocked both RAM and disk eviction; preserve existing slot untouched.
            self.abort_save(res);
            return 0;
        }

        const now_epoch: i64 = tiger.epoch_seconds();
        const th: u64 = compute_tokens_hash(tokens, images);
        const ph: u64 = compute_payload_hash(res.buf);
        const meta: WriteMeta = .{
            .token_count = @intCast(tokens.len),
            .image_count = @intCast(images.len),
            .use_mtp = use_mtp,
            .is_system_prefix = is_system_prefix,
            .local_state_bytes = self.local_state_bytes,
            .global_kv_bytes = global_kv_bytes,
            .tokens_hash = th,
            .payload_hash = ph,
            .last_used_epoch = now_epoch,
        };

        var wrote_disk: bool = false;
        if (can_disk) {
            wrote_disk = self.write_slot_to_disk(slot_idx, meta, tokens, images, res.buf);
        }

        if (!keep_ram and !wrote_disk) {
            // Disk-only write failed; preserve existing victim slot completely intact.
            self.abort_save(res);
            return 0;
        }

        // Commit point: replace old slot occupant cleanly.
        // If `wrote_disk` is true, `rename()` already atomically replaced the on-disk file, so do not unlink it.
        if (old_slot.used) {
            self.drop_slot(slot_idx, !wrote_disk);
        }

        @memcpy(res.tok_copy, tokens);
        self.access_seq += 1;
        const sid: u64 = self.next_slot_id;
        self.next_slot_id += 1;

        const slot = &self.slots[slot_idx];
        slot.* = .{
            .used = true,
            .slot_id = sid,
            .token_count = meta.token_count,
            .use_mtp = use_mtp,
            .is_system_prefix = is_system_prefix,
            .tokens_hash = th,
            .payload_hash = ph,
            .last_used_seq = self.access_seq,
            .last_used_epoch = now_epoch,
            .tokens = res.tok_copy,
            .image_count = meta.image_count,
            .local_state_bytes = self.local_state_bytes,
            .global_kv_bytes = global_kv_bytes,
            .ram_payload = if (keep_ram) res.buf else &.{},
            .on_disk = wrote_disk,
            .disk_bytes = if (wrote_disk) layout.total_bytes else 0,
        };
        for (images, 0..) |im, k| slot.images[k] = im;
        if (keep_ram) {
            self.ram_used_bytes += res.buf.len;
        } else if (res.buf.len > 0) {
            tiger.free_host_slice(u8, res.buf);
        }
        if (wrote_disk) {
            self.disk_used_bytes += layout.total_bytes;
        }

        self.saves += 1;
        return sid;
    }

    fn drop_slot(self: *PrefixStore, idx: usize, remove_disk: bool) void {
        const slot = &self.slots[idx];
        if (slot.tokens.len > 0) tiger.free_host_slice(i32, slot.tokens);
        if (slot.ram_payload.len > 0) {
            tiger.assert(self.ram_used_bytes >= slot.ram_payload.len);
            self.ram_used_bytes -= slot.ram_payload.len;
            tiger.free_host_slice(u8, slot.ram_payload);
        }
        if (slot.on_disk) {
            if (remove_disk and self.disk_enabled) {
                var pbuf: [600]u8 = undefined;
                _ = tiger.unlink(self.format_slot_path(&pbuf, idx, false));
                if (self.dir_fd >= 0) _ = tiger.fsync(self.dir_fd);
            }
            if (self.disk_used_bytes >= slot.disk_bytes) {
                self.disk_used_bytes -= slot.disk_bytes;
            } else {
                self.disk_used_bytes = 0;
            }
        }
        slot.* = .{};
    }

    fn pick_lru_slot(self: *const PrefixStore, pinned_idx: ?usize, skip_system: bool) ?usize {
        var victim: ?usize = null;
        var best_seq: u64 = std.math.maxInt(u64);
        for (self.slots, 0..) |slot, idx| {
            if (!slot.used) continue;
            if (pinned_idx != null and pinned_idx.? == idx) continue;
            if (skip_system and slot.is_system_prefix) continue;
            if (slot.last_used_seq < best_seq) {
                best_seq = slot.last_used_seq;
                victim = idx;
            }
        }
        return victim;
    }

    fn evict_ram_to_fit(self: *PrefixStore, target_used_cap: u64, protect_a: ?usize, protect_b: ?usize) void {
        while (self.ram_used_bytes > target_used_cap) {
            // Prefer evicting non-system RAM payloads first; prefer disk-backed ones so data isn't lost.
            var victim: ?usize = null;
            var best_tier: u8 = 255;
            var best_seq: u64 = std.math.maxInt(u64);
            for (self.slots, 0..) |slot, idx| {
                if (!slot.used or slot.ram_payload.len == 0) continue;
                if (protect_a != null and protect_a.? == idx) continue;
                if (protect_b != null and protect_b.? == idx) continue;
                const tier: u8 = (@as(u8, @intFromBool(slot.is_system_prefix)) << 1) | @as(u8, @intFromBool(!slot.on_disk));
                if (tier < best_tier or (tier == best_tier and slot.last_used_seq < best_seq)) {
                    best_tier = tier;
                    best_seq = slot.last_used_seq;
                    victim = idx;
                }
            }
            const v = victim orelse break;
            if (self.slots[v].on_disk) {
                // Keep metadata + disk file; drop only RAM payload.
                tiger.assert(self.ram_used_bytes >= self.slots[v].ram_payload.len);
                self.ram_used_bytes -= self.slots[v].ram_payload.len;
                tiger.free_host_slice(u8, self.slots[v].ram_payload);
                self.slots[v].ram_payload = &.{};
            } else {
                self.drop_slot(v, false);
            }
        }
    }

    fn evict_disk_to_fit(self: *PrefixStore, target_used_cap: u64, protect_a: ?usize, protect_b: ?usize) void {
        var unlinked_any: bool = false;
        while (self.disk_used_bytes > target_used_cap) {
            var victim: ?usize = null;
            var best_tier: u8 = 255;
            var best_seq: u64 = std.math.maxInt(u64);
            for (self.slots, 0..) |slot, idx| {
                if (!slot.used or !slot.on_disk) continue;
                if (protect_a != null and protect_a.? == idx) continue;
                if (protect_b != null and protect_b.? == idx) continue;
                const tier: u8 = @intFromBool(slot.is_system_prefix);
                if (tier < best_tier or (tier == best_tier and slot.last_used_seq < best_seq)) {
                    best_tier = tier;
                    best_seq = slot.last_used_seq;
                    victim = idx;
                }
            }
            const v = victim orelse break;
            var pbuf: [600]u8 = undefined;
            _ = tiger.unlink(self.format_slot_path(&pbuf, v, false));
            unlinked_any = true;
            if (self.disk_used_bytes >= self.slots[v].disk_bytes) {
                self.disk_used_bytes -= self.slots[v].disk_bytes;
            } else {
                self.disk_used_bytes = 0;
            }
            self.slots[v].on_disk = false;
            self.slots[v].disk_bytes = 0;
            if (self.slots[v].ram_payload.len == 0) {
                self.drop_slot(v, false);
            }
        }
        if (unlinked_any and self.dir_fd >= 0) {
            _ = tiger.fsync(self.dir_fd);
        }
    }

    fn write_slot_to_disk(
        self: *const PrefixStore,
        idx: usize,
        meta: WriteMeta,
        tokens: []const i32,
        images: []const vision_mod.SessionImage,
        payload: []const u8,
    ) bool {
        var tmp_buf: [600]u8 = undefined;
        var dst_buf: [600]u8 = undefined;
        const tmp_path = self.format_slot_path(&tmp_buf, idx, true);
        const dst_path = self.format_slot_path(&dst_buf, idx, false);

        const fd: i32 = tiger.open(
            tmp_path,
            tiger.O_WRONLY | tiger.O_CREAT | tiger.O_TRUNC | tiger.O_CLOEXEC,
            @as(u32, 0o600),
        );
        if (fd < 0) return false;

        var hdr: FileHeader = .{
            .magic = magic_bytes,
            .version = format_version,
            .flags = (if (meta.use_mtp) flag_use_mtp else 0) | (if (meta.is_system_prefix) flag_system_prefix else 0),
            .fingerprint = self.fingerprint,
            .token_count = meta.token_count,
            .image_count = meta.image_count,
            .local_state_bytes = meta.local_state_bytes,
            .global_kv_bytes = meta.global_kv_bytes,
            .tokens_hash = meta.tokens_hash,
            .last_used_epoch = meta.last_used_epoch,
            .payload_hash = meta.payload_hash,
        };

        var ok: bool = tiger.write_fd_exact(fd, std.mem.asBytes(&hdr));
        if (ok and tokens.len > 0) {
            const tok_bytes: [*]const u8 = @ptrCast(tokens.ptr);
            ok = tiger.write_fd_exact(fd, tok_bytes[0 .. tokens.len * @sizeOf(i32)]);
        }
        if (ok and images.len > 0) {
            var stored_imgs: [vision_mod.images_per_request_max]StoredImage = undefined;
            for (images, 0..) |im, k| {
                stored_imgs[k] = .{ .start = im.start, .tokens = im.tokens, .hash = im.hash };
            }
            const img_bytes: [*]const u8 = @ptrCast(&stored_imgs[0]);
            ok = tiger.write_fd_exact(fd, img_bytes[0 .. images.len * @sizeOf(StoredImage)]);
        }
        if (ok and payload.len > 0) {
            ok = tiger.write_fd_exact(fd, payload);
        }
        if (ok) {
            ok = (tiger.fsync(fd) == 0);
        }
        const closed: bool = (tiger.close(fd) == 0);
        if (!ok or !closed) {
            _ = tiger.unlink(tmp_path);
            return false;
        }
        if (tiger.rename(tmp_path, dst_path) != 0) {
            _ = tiger.unlink(tmp_path);
            return false;
        }
        if (self.dir_fd >= 0) {
            _ = tiger.fsync(self.dir_fd);
        }
        return true;
    }

    fn read_slot_payload_from_disk(self: *const PrefixStore, idx: usize, dst: []u8) bool {
        const slot = &self.slots[idx];
        var path_buf: [600]u8 = undefined;
        const path = self.format_slot_path(&path_buf, idx, false);
        const fd: i32 = tiger.open(path, tiger.O_RDONLY | tiger.O_CLOEXEC);
        if (fd < 0) return false;
        defer _ = tiger.close(fd);

        const size_i64: i64 = tiger.lseek(fd, 0, tiger.SEEK_END);
        if (size_i64 <= @sizeOf(FileHeader) or tiger.lseek(fd, 0, tiger.SEEK_SET) != 0) return false;
        const file_bytes: u64 = @intCast(size_i64);

        var hdr: FileHeader = undefined;
        if (!tiger.read_fd_exact(fd, std.mem.asBytes(&hdr))) return false;
        if (!std.mem.eql(u8, &hdr.magic, &magic_bytes) or hdr.version != format_version) return false;
        if ((hdr.flags & ~flag_known_mask) != 0) return false;
        if (((hdr.flags & flag_use_mtp) != 0) != slot.use_mtp) return false;
        if (hdr.fingerprint != self.fingerprint or hdr.token_count != slot.token_count or hdr.tokens_hash != slot.tokens_hash) return false;
        if (hdr.image_count != slot.image_count or hdr.image_count > vision_mod.images_per_request_max) return false;
        if (hdr.local_state_bytes != slot.local_state_bytes or hdr.global_kv_bytes != slot.global_kv_bytes) return false;
        if (hdr.payload_hash == 0 or hdr.payload_hash != slot.payload_hash) return false;

        const expected_payload_len: usize = std.math.add(usize, slot.local_state_bytes, slot.global_kv_bytes) catch return false;
        if (dst.len != expected_payload_len) return false;

        const layout = compute_file_layout(hdr.token_count, hdr.image_count, hdr.local_state_bytes, hdr.global_kv_bytes) orelse return false;
        if (file_bytes != layout.total_bytes or layout.payload_offset > std.math.maxInt(i64)) return false;

        const payload_off: i64 = @intCast(layout.payload_offset);
        if (tiger.lseek(fd, payload_off, tiger.SEEK_SET) != payload_off) return false;
        if (!tiger.read_fd_exact(fd, dst)) return false;

        if (compute_payload_hash(dst) != hdr.payload_hash) {
            tiger.print_stderr("[cache] PrefixStore payload checksum mismatch on slot {d}; discarding corrupt entry\n", .{idx});
            return false;
        }
        return true;
    }

    fn cleanup_stale_tmp_files(self: *const PrefixStore) void {
        const dir_z: [*:0]const u8 = @ptrCast(self.dir_path[0 .. self.dir_len + 1].ptr);
        const dfd: i32 = tiger.open(dir_z, tiger.O_RDONLY | tiger.O_DIRECTORY | tiger.O_CLOEXEC);
        if (dfd < 0) return;
        defer _ = tiger.close(dfd);

        var dent_buf: [4096]u8 align(@alignOf(std.os.linux.dirent64)) = undefined;
        var path_buf: [640]u8 = undefined;
        var unlinked: bool = false;
        var iter: u32 = 0;
        while (iter < 1024) : (iter += 1) {
            const rc = std.os.linux.getdents64(dfd, &dent_buf, dent_buf.len);
            const n_signed: isize = @bitCast(rc);
            if (n_signed <= 0) break;
            const n: usize = @intCast(n_signed);
            var off: usize = 0;
            while (off + @offsetOf(std.os.linux.dirent64, "name") < n) {
                const ent: *const std.os.linux.dirent64 = @ptrCast(@alignCast(&dent_buf[off]));
                if (ent.reclen == 0 or off + ent.reclen > n) break;
                const name_ptr: [*:0]const u8 = @ptrCast(&ent.name);
                const name = std.mem.span(name_ptr);
                if (std.mem.startsWith(u8, name, "slot_") and std.mem.endsWith(u8, name, ".tmp")) {
                    if (std.fmt.bufPrint(path_buf[0 .. path_buf.len - 1], "{s}/{s}", .{ self.dir_slice(), name })) |p| {
                        path_buf[p.len] = 0;
                        _ = tiger.unlink(@ptrCast(path_buf[0 .. p.len + 1].ptr));
                        unlinked = true;
                    } else |_| {}
                }
                off += ent.reclen;
            }
        }
        if (unlinked and self.dir_fd >= 0) {
            _ = tiger.fsync(self.dir_fd);
        }
    }

    fn scan_disk_slots(
        self: *PrefixStore,
        expected_global_kv_fn: *const fn (*const anyopaque, u32) usize,
        expected_ctx: *const anyopaque,
    ) usize {
        // Exclusive flock is held: safe to clean up any leftover .tmp files from crashed processes.
        self.cleanup_stale_tmp_files();

        const now_epoch: i64 = tiger.epoch_seconds();
        var loaded_indices: [max_slots]usize = undefined;
        var loaded_count: usize = 0;

        var idx: usize = 0;
        while (idx < max_slots) : (idx += 1) {
            var path_buf: [600]u8 = undefined;
            const path = self.format_slot_path(&path_buf, idx, false);
            const fd: i32 = tiger.open(path, tiger.O_RDONLY | tiger.O_CLOEXEC);
            if (fd < 0) continue;

            const size_i64: i64 = tiger.lseek(fd, 0, tiger.SEEK_END);
            if (size_i64 <= @sizeOf(FileHeader) or tiger.lseek(fd, 0, tiger.SEEK_SET) != 0) {
                _ = tiger.close(fd);
                continue;
            }
            const file_bytes: u64 = @intCast(size_i64);

            var hdr: FileHeader = undefined;
            if (!tiger.read_fd_exact(fd, std.mem.asBytes(&hdr))) {
                _ = tiger.close(fd);
                continue;
            }

            // Validate all untrusted header fields BEFORE computing file layout or calling callbacks.
            const valid_hdr: bool = std.mem.eql(u8, &hdr.magic, &magic_bytes) and
                hdr.version == format_version and
                (hdr.flags & ~flag_known_mask) == 0 and
                hdr.fingerprint == self.fingerprint and
                hdr.token_count > 0 and
                hdr.token_count <= self.context_tokens_max and
                hdr.image_count <= vision_mod.images_per_request_max and
                hdr.local_state_bytes == self.local_state_bytes and
                hdr.payload_hash != 0 and
                hdr.global_kv_bytes == expected_global_kv_fn(expected_ctx, hdr.token_count);

            if (!valid_hdr) {
                _ = tiger.close(fd);
                continue;
            }

            const layout = compute_file_layout(hdr.token_count, hdr.image_count, hdr.local_state_bytes, hdr.global_kv_bytes) orelse {
                _ = tiger.close(fd);
                continue;
            };
            if (file_bytes != layout.total_bytes) {
                _ = tiger.close(fd);
                continue;
            }

            const tok_buf = alloc_raw_tokens(hdr.token_count) orelse {
                _ = tiger.close(fd);
                continue;
            };
            const tok_bytes: [*]u8 = @ptrCast(tok_buf.ptr);
            var ok: bool = tiger.read_fd_exact(fd, tok_bytes[0 .. @as(usize, hdr.token_count) * @sizeOf(i32)]);

            var imgs: [vision_mod.images_per_request_max]vision_mod.SessionImage = undefined;
            if (ok and hdr.image_count > 0) {
                var raw_imgs: [vision_mod.images_per_request_max]StoredImage = undefined;
                const img_bytes: [*]u8 = @ptrCast(&raw_imgs[0]);
                ok = tiger.read_fd_exact(fd, img_bytes[0 .. @as(usize, hdr.image_count) * @sizeOf(StoredImage)]);
                if (ok) {
                    for (raw_imgs[0..hdr.image_count], 0..) |ri, k| {
                        const img_end: u64 = @as(u64, ri.start) + @as(u64, ri.tokens);
                        if (ri.tokens == 0 or img_end > hdr.token_count) {
                            ok = false;
                            break;
                        }
                        imgs[k] = .{ .start = ri.start, .tokens = ri.tokens, .hash = ri.hash };
                    }
                }
            }
            _ = tiger.close(fd);

            if (!ok or compute_tokens_hash(tok_buf, imgs[0..hdr.image_count]) != hdr.tokens_hash) {
                tiger.free_host_slice(i32, tok_buf);
                continue;
            }

            // Clamp disk timestamps to [0, now_epoch] so corrupted/future clocks cannot poison LRU ordering.
            const clamped_epoch: i64 = if (hdr.last_used_epoch < 0)
                0
            else if (hdr.last_used_epoch > now_epoch)
                now_epoch
            else
                hdr.last_used_epoch;

            const sid: u64 = self.next_slot_id;
            self.next_slot_id += 1;

            const slot = &self.slots[idx];
            slot.* = .{
                .used = true,
                .slot_id = sid,
                .token_count = hdr.token_count,
                .use_mtp = (hdr.flags & flag_use_mtp) != 0,
                .is_system_prefix = (hdr.flags & flag_system_prefix) != 0,
                .tokens_hash = hdr.tokens_hash,
                .payload_hash = hdr.payload_hash,
                .last_used_seq = 0,
                .last_used_epoch = clamped_epoch,
                .tokens = tok_buf,
                .image_count = hdr.image_count,
                .local_state_bytes = @intCast(hdr.local_state_bytes),
                .global_kv_bytes = @intCast(hdr.global_kv_bytes),
                .ram_payload = &.{},
                .on_disk = true,
                .disk_bytes = file_bytes,
            };
            for (imgs[0..hdr.image_count], 0..) |im, k| slot.images[k] = im;
            self.disk_used_bytes += file_bytes;
            loaded_indices[loaded_count] = idx;
            loaded_count += 1;
        }

        // Normalize LRU sequence numbers to 1..loaded_count ordered by clamped last_used_epoch (ties by slot idx).
        var i: usize = 1;
        while (i < loaded_count) : (i += 1) {
            const key = loaded_indices[i];
            const key_epoch = self.slots[key].last_used_epoch;
            var j: usize = i;
            while (j > 0) : (j -= 1) {
                const prev = loaded_indices[j - 1];
                const prev_epoch = self.slots[prev].last_used_epoch;
                if (prev_epoch < key_epoch or (prev_epoch == key_epoch and prev < key)) break;
                loaded_indices[j] = prev;
            }
            loaded_indices[j] = key;
        }
        for (loaded_indices[0..loaded_count], 0..) |sidx, rank| {
            self.slots[sidx].last_used_seq = @as(u64, rank) + 1;
        }
        self.access_seq = loaded_count;

        // Enforce disk_budget_bytes across scanned slots (e.g., if budget was reduced between runs).
        if (self.disk_used_bytes > self.disk_budget_bytes) {
            self.evict_disk_to_fit(self.disk_budget_bytes, null, null);
        }

        var active: usize = 0;
        for (self.slots) |slot| {
            if (slot.used) active += 1;
        }
        return active;
    }

    fn alloc_payload_bytes(self: *const PrefixStore, count: usize) ?[]u8 {
        if (self.test_oom_mode == 1) return null;
        return alloc_raw_bytes(count);
    }

    fn alloc_token_slice(self: *const PrefixStore, count: usize) ?[]i32 {
        if (self.test_oom_mode == 2) return null;
        return alloc_raw_tokens(count);
    }
};

fn acquire_flock_nonblocking(fd: i32) bool {
    var iter: u32 = 0;
    while (iter < 64) : (iter += 1) {
        if (tiger.flock(fd, tiger.LOCK_EX | tiger.LOCK_NB) == 0) return true;
        if (tiger.get_errno() != tiger.EINTR) return false;
    }
    return false;
}

fn alloc_raw_bytes(count: usize) ?[]u8 {
    if (count == 0) return &.{};
    const raw: ?*anyopaque = tiger.malloc(count);
    const ptr = raw orelse return null;
    const typed: [*]u8 = @ptrCast(ptr);
    return typed[0..count];
}

fn alloc_raw_tokens(count: usize) ?[]i32 {
    if (count == 0) return &.{};
    const bytes = std.math.mul(usize, count, @sizeOf(i32)) catch return null;
    const raw: ?*anyopaque = tiger.malloc(bytes);
    const ptr = raw orelse return null;
    const typed: [*]i32 = @ptrCast(@alignCast(ptr));
    return typed[0..count];
}

fn is_directory_z(path_z: [*:0]const u8) bool {
    const fd = tiger.open(path_z, tiger.O_RDONLY | tiger.O_DIRECTORY | tiger.O_CLOEXEC);
    if (fd < 0) return false;
    _ = tiger.close(fd);
    return true;
}

fn ensure_dir_recursive(path: []const u8) bool {
    if (path.len == 0 or path.len >= 512) return false;
    var buf: [512]u8 = undefined;
    @memcpy(buf[0..path.len], path);
    buf[path.len] = 0;

    var i: usize = 1;
    while (i < path.len) : (i += 1) {
        if (buf[i] == '/') {
            buf[i] = 0;
            const part_z: [*:0]const u8 = @ptrCast(buf[0 .. i + 1].ptr);
            const rc = tiger.mkdir(part_z, 0o700);
            if (rc != 0) {
                if (tiger.get_errno() != tiger.EEXIST or !is_directory_z(part_z)) return false;
            }
            buf[i] = '/';
        }
    }
    const full_z: [*:0]const u8 = @ptrCast(buf[0 .. path.len + 1].ptr);
    const rc = tiger.mkdir(full_z, 0o700);
    if (rc != 0) {
        if (tiger.get_errno() != tiger.EEXIST or !is_directory_z(full_z)) return false;
    }
    return true;
}
