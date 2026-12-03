const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});

    // Default to .fast (ReleaseFast) so plain `zig build` produces a full-speed
    // inference binary (TigerStyle's 243 release-active assertions remain enabled).
    // `zig build test` defaults to .debug unless -Doptimize=... is explicitly passed.
    const user_optimize = b.option(
        std.builtin.Optimize,
        "optimize",
        "Optimization mode: fast (default for exe), safe, small, debug",
    );
    const optimize: std.builtin.Optimize = user_optimize orelse switch (b.graph.release_mode) {
        .off, .any, .fast => .fast,
        .safe => .safe,
        .small => .small,
    };
    const test_optimize: std.builtin.Optimize = user_optimize orelse switch (b.graph.release_mode) {
        .off => .debug,
        .any, .fast => .fast,
        .safe => .safe,
        .small => .small,
    };

    const cuda_arch = b.option(
        []const u8,
        "cuda-arch",
        "CUDA Blackwell SM architecture (default: 120a)",
    ) orelse "120a";

    const cuda_path = b.option(
        []const u8,
        "cuda-path",
        "CUDA toolkit root directory (default: /usr/local/cuda)",
    ) orelse "/usr/local/cuda";

    const nvcc_bin = b.fmt("{s}/bin/nvcc", .{cuda_path});
    const cuda_lib = b.fmt("{s}/lib64", .{cuda_path});
    const gencode = b.fmt("arch=compute_{s},code=sm_{s}", .{ cuda_arch, cuda_arch });
    var sm_digits_end: usize = 0;
    while (sm_digits_end < cuda_arch.len and cuda_arch[sm_digits_end] >= '0' and cuda_arch[sm_digits_end] <= '9') {
        sm_digits_end += 1;
    }
    const cuda_sm_def = b.fmt("-DSQUID_CUDA_SM={s}", .{if (sm_digits_end > 0) cuda_arch[0..sm_digits_end] else "0"});

    const root_module = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });

    // Compile all 4 Blackwell CUDA translation units in parallel with full
    // content-addressed Zig caching (including header dependency tracking).
    const cuda_headers = [_][]const u8{
        "cuda/config.hpp",
        "cuda/weights.hpp",
        "cuda/kernels.hpp",
        "cuda/kernels_common.cuh",
        "cpu/cpu_moe.h",
    };

    const cuda_sources = [_]struct { src: []const u8, obj: []const u8 }{
        .{ .src = "cuda/kernels_gemv.cu", .obj = "kernels_gemv.o" },
        .{ .src = "cuda/kernels_inkling.cu", .obj = "kernels_inkling.o" },
        .{ .src = "cuda/kernels_dspark.cu", .obj = "kernels_dspark.o" },
        .{ .src = "cuda/kernels_prefill.cu", .obj = "kernels_prefill.o" },
        .{ .src = "cuda/cuda_abi.cu", .obj = "cuda_abi.o" },
        .{ .src = "cuda/kernels_cpumoe.cu", .obj = "kernels_cpumoe.o" },
        .{ .src = "cuda/kernels_vision.cu", .obj = "kernels_vision.o" },
        .{ .src = "cuda/kernels_basin.cu", .obj = "kernels_basin.o" },
    };

    for (cuda_sources) |cu| {
        const nvcc = b.addSystemCommand(&.{
            nvcc_bin,
            "-O3",
            "--use_fast_math",
            "-std=c++20",
            cuda_sm_def,
            "-gencode",
            gencode,
            "--expt-relaxed-constexpr",
            "-I",
        });
        nvcc.addDirectoryArg(b.path("cuda"));
        nvcc.addArg("-c");
        nvcc.addFileArg(b.path(cu.src));
        nvcc.addArg("-o");
        const obj_file = nvcc.addOutputFileArg(cu.obj);
        for (cuda_headers) |hdr| {
            nvcc.addFileInput(b.path(hdr));
        }
        root_module.addObjectFile(obj_file);
    }

    // CPU expert compute for decode (AVX-512 with a scalar fallback, chosen at run time).
    root_module.addCSourceFile(.{ .file = b.path("cpu/cpu_moe.c"), .flags = &.{ "-O3", "-std=gnu11", "-fno-strict-aliasing" } });
    // Image decoding for vision requests: the system libpng, libjpeg-turbo and libwebp (PNG, JPEG, WebP from memory).
    root_module.addCSourceFile(.{ .file = b.path("cpu/image_decode.c"), .flags = &.{ "-O2", "-std=gnu11" } });
    root_module.addIncludePath(b.path("cpu"));

    root_module.addLibraryPath(.{ .cwd_relative = cuda_lib });
    root_module.linkSystemLibrary("cudart", .{});
    root_module.linkSystemLibrary("cublas", .{});
    root_module.linkSystemLibrary("stdc++", .{});
    root_module.linkSystemLibrary("m", .{});
    root_module.linkSystemLibrary("pthread", .{});
    root_module.linkSystemLibrary("png16", .{});
    root_module.linkSystemLibrary("turbojpeg", .{});
    root_module.linkSystemLibrary("webp", .{});

    const exe = b.addExecutable(.{
        .name = "squid5090",
        .root_module = root_module,
    });
    b.installArtifact(exe);

    // `zig build run -- <subcommand> <args...>`
    const run_cmd = b.addRunArtifact(exe);
    run_cmd.step.dependOn(b.getInstallStep());
    run_cmd.addPassthruArgs();
    const run_step = b.step("run", "Run squid5090 with arbitrary CLI arguments");
    run_step.dependOn(&run_cmd.step);

    // `zig build serve -- <model_dir> [--port 8000 --ctx 65536 --mtp 3 ...]`
    const serve_cmd = b.addRunArtifact(exe);
    serve_cmd.step.dependOn(b.getInstallStep());
    serve_cmd.addArg("serve");
    serve_cmd.addPassthruArgs();
    const serve_step = b.step("serve", "Start the native Zig OpenAI HTTP/SSE API server");
    serve_step.dependOn(&serve_cmd.step);

    // `zig build bench -- <model_dir> [--mode nvfp4 --mtp 3 ...]`
    const bench_cmd = b.addRunArtifact(exe);
    bench_cmd.step.dependOn(b.getInstallStep());
    bench_cmd.addArg("bench");
    bench_cmd.addPassthruArgs();
    const bench_step = b.step("bench", "Run multi-iteration median decode benchmark");
    bench_step.dependOn(&bench_cmd.step);

    // `zig build longctx -- <model_dir> [--mode nvfp4 --kv q4 --ctx 1048576]`
    const longctx_cmd = b.addRunArtifact(exe);
    longctx_cmd.step.dependOn(b.getInstallStep());
    longctx_cmd.addArg("longctx");
    longctx_cmd.addPassthruArgs();
    const longctx_step = b.step("longctx", "Run long-context scaling sweep (up to 1M tokens)");
    longctx_step.dependOn(&longctx_cmd.step);

    // `zig build test`: fast, GPU-free unit tests (no nvcc / CUDA link required).
    const test_module = b.createModule(.{
        .root_source_file = b.path("src/unit_tests.zig"),
        .target = target,
        .optimize = test_optimize,
        .link_libc = true,
    });
    test_module.addCSourceFile(.{ .file = b.path("cpu/image_decode.c"), .flags = &.{ "-O2", "-std=gnu11" } });
    test_module.linkSystemLibrary("png16", .{});
    test_module.linkSystemLibrary("turbojpeg", .{});
    test_module.linkSystemLibrary("webp", .{});
    const unit_tests = b.addTest(.{
        .root_module = test_module,
    });
    const run_unit_tests = b.addRunArtifact(unit_tests);
    const test_step = b.step("test", "Run fast GPU-free unit tests");
    test_step.dependOn(&run_unit_tests.step);
}
