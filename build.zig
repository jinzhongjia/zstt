const std = @import("std");

const KernelVariant = struct {
    /// Runtime-selectable name; src/kernels/dispatch.zig maps it to CPU features.
    name: []const u8,
    target: std.Build.ResolvedTarget,
};

fn variantTarget(b: *std.Build, base: std.Build.ResolvedTarget, model: *const std.Target.Cpu.Model, extra: []const std.Target.Cpu.Feature.Set.Index) std.Build.ResolvedTarget {
    var add = std.Target.Cpu.Feature.Set.empty;
    for (extra) |f| add.addFeature(f);
    var q = base.query;
    q.cpu_model = .{ .explicit = model };
    q.cpu_features_add = add;
    q.cpu_features_sub = .empty;
    return b.resolveTargetQuery(q);
}

/// CPU levels the kernels are compiled for in addition to the build target.
/// Each one is only used when the running CPU supports it, so a binary built
/// for a baseline CPU still runs its vector kernels on AVX2/AVX-512/dotprod
/// hardware. Levels the build target already covers are skipped.
fn kernelVariants(b: *std.Build, base: std.Build.ResolvedTarget, enable_avxvnni: bool) []const KernelVariant {
    var list: std.ArrayList(KernelVariant) = .empty;
    const x86 = std.Target.x86;
    const arm = std.Target.aarch64;
    switch (base.result.cpu.arch) {
        .x86_64 => {
            list.append(b.allocator, .{ .name = "x86_64_v3", .target = variantTarget(b, base, &x86.cpu.x86_64_v3, &.{}) }) catch @panic("OOM");
            if (enable_avxvnni) {
                list.append(b.allocator, .{ .name = "x86_64_v3_vnni", .target = variantTarget(b, base, &x86.cpu.x86_64_v3, &.{@backingInt(x86.Feature.avxvnni)}) }) catch @panic("OOM");
            }
            list.append(b.allocator, .{ .name = "x86_64_v4", .target = variantTarget(b, base, &x86.cpu.x86_64_v4, &.{@backingInt(x86.Feature.avx512vnni)}) }) catch @panic("OOM");
        },
        .aarch64 => {
            list.append(b.allocator, .{ .name = "aarch64_dotprod", .target = variantTarget(b, base, base.result.cpu.model, &.{ @backingInt(arm.Feature.neon), @backingInt(arm.Feature.dotprod) }) }) catch @panic("OOM");
        },
        else => {},
    }
    var keep: std.ArrayList(KernelVariant) = .empty;
    for (list.items) |v| {
        if (base.result.cpu.features.isSuperSetOf(v.target.result.cpu.features)) continue;
        keep.append(b.allocator, v) catch @panic("OOM");
    }
    return keep.items;
}

/// A module exposing `list`, the kernel copies compiled for each variant.
/// Zig compiles one module per file, so every variant gets its own copy of
/// kernels.zig and the dtype definitions it uses.
fn kernelVariantsModule(b: *std.Build, variants: []const KernelVariant, optimize: std.builtin.OptimizeMode) *std.Build.Module {
    var list_src: std.ArrayList(u8) = .empty;
    list_src.appendSlice(b.allocator, "pub const list = .{\n") catch @panic("OOM");
    var imports: std.ArrayList(std.Build.Module.Import) = .empty;
    for (variants, 0..) |v, i| {
        const wf = b.addWriteFiles();
        _ = wf.addCopyFile(b.path("src/kernels/kernels.zig"), "kernels/kernels.zig");
        _ = wf.addCopyFile(b.path("src/loader/dtype.zig"), "loader/dtype.zig");
        const root = wf.add("variant.zig", b.fmt(
            \\pub const name = "{s}";
            \\pub const k = @import("kernels/kernels.zig");
            \\pub const dt = @import("loader/dtype.zig");
            \\
        , .{v.name}));
        const m = b.createModule(.{ .root_source_file = root, .target = v.target, .optimize = optimize });
        const import_name = b.fmt("zstt_kernel_variant_{d}", .{i});
        imports.append(b.allocator, .{ .name = import_name, .module = m }) catch @panic("OOM");
        list_src.appendSlice(b.allocator, b.fmt("    @import(\"{s}\"),\n", .{import_name})) catch @panic("OOM");
    }
    list_src.appendSlice(b.allocator, "};\n") catch @panic("OOM");
    const wf = b.addWriteFiles();
    const root = wf.add("kernel_variants.zig", list_src.items);
    return b.createModule(.{ .root_source_file = root, .optimize = optimize, .imports = imports.items });
}

pub fn build(b: *std.Build) void {
    const requested_target = b.standardTargetOptions(.{});
    const wasm_threads = b.option(bool, "wasm-threads", "Add wasm atomics/bulk-memory features (page must also be crossOriginIsolated for threads)") orelse false;
    const target = if (wasm_threads and requested_target.result.cpu.arch == .wasm32) blk: {
        var q = requested_target.query;
        q.cpu_features_add.addFeature(@backingInt(std.Target.wasm.Feature.atomics));
        q.cpu_features_add.addFeature(@backingInt(std.Target.wasm.Feature.bulk_memory));
        break :blk b.resolveTargetQuery(q);
    } else requested_target;
    const optimize = b.standardOptimizeOption(.{});
    const build_lib = b.option(bool, "build-lib", "Build and install the C ABI library (include/zstt.h)") orelse true;
    const enable_avxvnni = b.option(bool, "enable-avxvnni", "Also compile an AVX-VNNI kernel variant (x86_64 only; picked at runtime when the CPU has it)") orelse true;
    const enable_vulkan = b.option(bool, "enable-vulkan", "Compile the optional Vulkan GPU GEMM offload (runtime-detected, CPU fallback)") orelse true;
    const enable_metal = b.option(bool, "enable-metal", "Compile the optional native Metal GPU GEMM offload on macOS (runtime-detected, CPU fallback)") orelse true;

    const is_freestanding = target.result.os.tag == .freestanding;
    const os_tag = target.result.os.tag;
    const link_libc = os_tag == .macos or os_tag == .ios or os_tag == .wasi or (os_tag == .linux and enable_vulkan and target.result.abi.isGnu());

    const options = b.addOptions();
    options.addOption([]const u8, "version", "0.1.0");
    options.addOption(bool, "enable_avxvnni", enable_avxvnni);
    options.addOption(bool, "enable_vulkan", enable_vulkan);
    options.addOption(bool, "enable_metal", enable_metal);

    const kernel_variants = kernelVariantsModule(b, kernelVariants(b, target, enable_avxvnni), optimize);

    const mod = b.addModule("zstt", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
    });
    mod.addOptions("build_options", options);
    mod.addImport("zstt_kernel_variants", kernel_variants);

    if (build_lib and target.result.os.tag != .wasi) {
        const lib_mod = b.createModule(.{
            .root_source_file = b.path("src/root.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = link_libc,
            .pic = if (target.result.cpu.arch == .wasm32) true else null,
        });
        lib_mod.addOptions("build_options", options);
        lib_mod.addImport("zstt_kernel_variants", kernel_variants);
        const lib = b.addLibrary(.{
            .name = "zstt",
            .root_module = lib_mod,
            .linkage = .dynamic,
        });
        b.installArtifact(lib);
    }

    if (!is_freestanding) {
        const exe_mod = b.createModule(.{
            .root_source_file = b.path("cli/main.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = link_libc,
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

        const bench_exe = b.addExecutable(.{
            .name = "zstt-bench-kernels",
            .root_module = b.createModule(.{
                .root_source_file = b.path("tools/bench_kernels.zig"),
                .target = target,
                .optimize = optimize,
                .link_libc = link_libc,
                .imports = &.{.{ .name = "zstt", .module = mod }},
            }),
        });
        const bench_step = b.step("bench", "Run the kernel microbenchmark");
        const bench_run = b.addRunArtifact(bench_exe);
        bench_run.addPassthruArgs();
        bench_step.dependOn(&bench_run.step);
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
    const gpu_tests_mod = b.createModule(.{
        .root_source_file = b.path("src/platform/vulkan.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = link_libc,
    });
    gpu_tests_mod.addOptions("build_options", options);
    const gpu_tests = b.addTest(.{ .root_module = gpu_tests_mod });
    const run_gpu_tests = b.addRunArtifact(gpu_tests);
    test_step.dependOn(&run_gpu_tests.step);
    const metal_tests_mod = b.createModule(.{
        .root_source_file = b.path("src/platform/metal.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = link_libc,
    });
    metal_tests_mod.addOptions("build_options", options);
    const metal_tests = b.addTest(.{ .root_module = metal_tests_mod });
    const run_metal_tests = b.addRunArtifact(metal_tests);
    test_step.dependOn(&run_metal_tests.step);
}
