const std = @import("std");

/// 标量内核目标：基线 CPU（x86_64 baseline / aarch64 baseline / wasm 无 simd128）。
fn scalarTarget(b: *std.Build, base: std.Build.ResolvedTarget) std.Build.ResolvedTarget {
    var q = base.query;
    q.cpu_model = .baseline;
    q.cpu_features_add = .empty;
    q.cpu_features_sub = .empty;
    return b.resolveTargetQuery(q);
}

/// SIMD 内核目标：与宿主同架构/OS/ABI，仅 CPU 特性升级；
/// 运行时再由 dispatch 按 CPUID/HWCAP 实际挑选，选不到就回退标量。
fn simdTarget(
    b: *std.Build,
    base: std.Build.ResolvedTarget,
    enable_avxvnni: bool,
    wasm_threads: bool,
) std.Build.ResolvedTarget {
    const arch = base.result.cpu.arch;
    var add = std.Target.Cpu.Feature.Set.empty;
    var model: std.Target.Query.CpuModel = .baseline;
    switch (arch) {
        .x86_64 => {
            model = .{ .explicit = &std.Target.x86.cpu.x86_64_v3 };
            if (enable_avxvnni) {
                add.addFeature(@backingInt(std.Target.x86.Feature.avxvnni));
                add.addFeature(@backingInt(std.Target.x86.Feature.avxvnniint8));
            }
        },
        .aarch64 => {
            // apple_m1 特性集含 dotprod + fullfp16；只取特性位、不采用其型号。
            add.addFeatureSet(std.Target.aarch64.cpu.apple_m1.features);
        },
        .wasm32 => {
            add.addFeature(@backingInt(std.Target.wasm.Feature.simd128));
            if (wasm_threads) {
                add.addFeature(@backingInt(std.Target.wasm.Feature.atomics));
                add.addFeature(@backingInt(std.Target.wasm.Feature.bulk_memory));
            }
        },
        else => {},
    }
    var q = base.query;
    q.cpu_model = model;
    q.cpu_features_add = add;
    q.cpu_features_sub = .empty;
    return b.resolveTargetQuery(q);
}

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const build_lib = b.option(bool, "build-lib", "Build and install the C ABI library (include/zstt.h)") orelse true;
    const enable_avxvnni = b.option(bool, "enable-avxvnni", "Compile the AVX-VNNI kernel variant (x86_64 only; runtime dispatch still applies)") orelse true;
    const wasm_threads = b.option(bool, "wasm-threads", "Add wasm atomics/bulk-memory features (page must also be crossOriginIsolated for threads)") orelse false;
    const enable_vulkan = b.option(bool, "enable-vulkan", "Compile the optional Vulkan GPU GEMM offload (runtime-detected, CPU fallback)") orelse true;

    const is_freestanding = target.result.os.tag == .freestanding;

    const options = b.addOptions();
    options.addOption([]const u8, "version", "0.1.0");
    options.addOption(bool, "enable_avxvnni", enable_avxvnni);
    options.addOption(bool, "enable_vulkan", enable_vulkan);

    // 同一份 kernels.zig 按架构分别编译 scalar/simd 对象文件（Zig 0.17 不允许
    // 同一源文件同时属于两个 module，运行时热路径走模块内标量/向量双实现，见 dispatch.zig）。
    const scalar_obj = b.addObject(.{
        .name = "zstt_kernels_scalar",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/kernels_obj.zig"),
            .target = scalarTarget(b, target),
            .optimize = optimize,
            .link_libc = false,
        }),
    });
    b.getInstallStep().dependOn(&b.addInstallFile(scalar_obj.getEmittedBin(), "zstt_kernels_scalar.o").step);
    const simd_obj = b.addObject(.{
        .name = "zstt_kernels_simd",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/kernels_obj.zig"),
            .target = simdTarget(b, target, enable_avxvnni, wasm_threads),
            .optimize = optimize,
            .link_libc = false,
        }),
    });
    b.getInstallStep().dependOn(&b.addInstallFile(simd_obj.getEmittedBin(), "zstt_kernels_simd.o").step);

    // 对外 Zig 模块（供包内 exe 与测试复用；核心库零 libc）。
    const mod = b.addModule("zstt", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
    });
    mod.addOptions("build_options", options);

    // C ABI 动态库（Windows/macOS/Linux/freestanding WASM）。核心库不链接 libc。
    // wasi 只出 CLI 可执行文件：动态库需要 PIC 对象，与 wasi-libc 静态链接冲突。
    if (build_lib and target.result.os.tag != .wasi) {
        const lib_mod = b.createModule(.{
            .root_source_file = b.path("src/root.zig"),
            .target = target,
            .optimize = optimize,
            // wasi 目标的 std.Io/Thread 实现需要 wasi-libc（Zig 静态提供）；其余平台核心库零 libc。
            .link_libc = target.result.os.tag == .wasi,
            // wasm 动态库（reactor）需要位置无关代码，否则 wasm-ld 拒绝绝对重定位。
            .pic = if (target.result.cpu.arch == .wasm32) true else null,
        });
        lib_mod.addOptions("build_options", options);
        const lib = b.addLibrary(.{
            .name = "zstt",
            .root_module = lib_mod,
            .linkage = .dynamic,
        });
        b.installArtifact(lib);
    }

    // CLI 可执行文件（freestanding 没有 CLI 入口，只出库）。
    if (!is_freestanding) {
        const exe_mod = b.createModule(.{
            .root_source_file = b.path("cli/main.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = target.result.os.tag == .macos or target.result.os.tag == .ios or target.result.os.tag == .wasi,
            .imports = &.{.{ .name = "zstt", .module = mod }},
        });
        const exe = b.addExecutable(.{
            .name = "zstt",
            .root_module = exe_mod,
        });
        b.installArtifact(exe);

        const run_step = b.step("run", "Run the CLI");
        const run_cmd = b.addRunArtifact(exe);
        run_cmd.step.dependOn(b.getInstallStep());
        run_cmd.addPassthruArgs();
        run_step.dependOn(&run_cmd.step);
    }

    const test_step = b.step("test", "Run all tests");
    const mod_tests = b.addTest(.{ .root_module = mod });
    const run_mod_tests = b.addRunArtifact(mod_tests);
    test_step.dependOn(&run_mod_tests.step);
    const tests_mod = b.createModule(.{
        .root_source_file = b.path("tests/integration.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "zstt", .module = mod }},
    });
    const integration_tests = b.addTest(.{ .root_module = tests_mod });
    const run_integration_tests = b.addRunArtifact(integration_tests);
    test_step.dependOn(&run_integration_tests.step);
}
