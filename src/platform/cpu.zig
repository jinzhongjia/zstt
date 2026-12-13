const std = @import("std");
const builtin = @import("builtin");

pub const Features = struct {
    avx2_fma: bool = false,
    avxvnni: bool = false,
    /// AVX-512 F/BW/CD/DQ/VL with OS-enabled ZMM state (the x86-64-v4 level).
    avx512: bool = false,
    avx512vnni: bool = false,
    neon_dotprod: bool = false,
    neon_fp16: bool = false,
    simd128: bool = false,
};

fn hasBuiltinFeature(name: []const u8) bool {
    const ArchTable = @field(std.Target, @tagName(builtin.cpu.arch.family()));
    const F = ArchTable.Feature;
    inline for (std.enums.values(F)) |feat| {
        if (std.mem.eql(u8, @tagName(feat), name)) {
            return builtin.cpu.features.isEnabled(@backingInt(feat));
        }
    }
    return false;
}

const CpuidResult = struct { eax: u32, ebx: u32, ecx: u32, edx: u32 };

fn cpuid(leaf: u32, subleaf: u32) CpuidResult {
    var eax: u32 = undefined;
    var ebx: u32 = undefined;
    var ecx: u32 = undefined;
    var edx: u32 = undefined;
    asm volatile ("cpuid"
        : [eax] "={eax}" (eax),
          [ebx] "={ebx}" (ebx),
          [ecx] "={ecx}" (ecx),
          [edx] "={edx}" (edx)
        : [leaf] "{eax}" (leaf),
          [subleaf] "{ecx}" (subleaf)
        : .{ .memory = true }
    );
    return .{ .eax = eax, .ebx = ebx, .ecx = ecx, .edx = edx };
}

fn detectX86() Features {
    if (comptime builtin.cpu.arch != .x86_64) return Features{};
    var f = Features{};
    const l1 = cpuid(1, 0);
    const osxsave = (l1.ecx >> 27) & 1 != 0;
    const avx = (l1.ecx >> 28) & 1 != 0;
    const fma = (l1.ecx >> 12) & 1 != 0;
    var ymm_ok = false;
    var zmm_ok = false;
    if (osxsave and avx) {
        var lo: u32 = undefined;
        var hi: u32 = undefined;
        asm volatile ("xgetbv"
            : [lo] "={eax}" (lo),
              [hi] "={edx}" (hi)
            : [ecx] "{ecx}" (@as(u32, 0))
            : .{ .memory = true }
        );
        const xcr0_val: u64 = (@as(u64, hi) << 32) | lo;
        ymm_ok = (xcr0_val & 0x6) == 0x6;
        // opmask, ZMM_Hi256 and Hi16_ZMM state must all be OS-enabled.
        zmm_ok = ymm_ok and (xcr0_val & 0xE0) == 0xE0;
    }
    const l7 = cpuid(7, 0);
    const avx2 = (l7.ebx >> 5) & 1 != 0;
    f.avx2_fma = avx and fma and avx2 and ymm_ok;
    if (f.avx2_fma) {
        const l7_1 = cpuid(7, 1);
        f.avxvnni = (l7_1.eax >> 4) & 1 != 0;
        const avx512f = (l7.ebx >> 16) & 1 != 0;
        const avx512dq = (l7.ebx >> 17) & 1 != 0;
        const avx512cd = (l7.ebx >> 28) & 1 != 0;
        const avx512bw = (l7.ebx >> 30) & 1 != 0;
        const avx512vl = (l7.ebx >> 31) & 1 != 0;
        f.avx512 = zmm_ok and avx512f and avx512dq and avx512cd and avx512bw and avx512vl;
        f.avx512vnni = f.avx512 and (l7.ecx >> 11) & 1 != 0;
    }
    return f;
}

var detect_lock = std.atomic.Value(bool).init(false);
var detect_bits = std.atomic.Value(u32).init(0);
var detect_ready = std.atomic.Value(bool).init(false);

fn encodeFeatures(f: Features) u32 {
    var bits: u32 = 0;
    if (f.avx2_fma) bits |= 1;
    if (f.avxvnni) bits |= 2;
    if (f.neon_dotprod) bits |= 4;
    if (f.neon_fp16) bits |= 8;
    if (f.simd128) bits |= 16;
    if (f.avx512) bits |= 32;
    if (f.avx512vnni) bits |= 64;
    return bits;
}
fn decodeFeatures(bits: u32) Features {
    return .{
        .avx2_fma = bits & 1 != 0,
        .avxvnni = bits & 2 != 0,
        .neon_dotprod = bits & 4 != 0,
        .neon_fp16 = bits & 8 != 0,
        .simd128 = bits & 16 != 0,
        .avx512 = bits & 32 != 0,
        .avx512vnni = bits & 64 != 0,
    };
}

fn detectUncached() Features {
    switch (builtin.cpu.arch) {
        .x86_64 => return detectX86(),
        .aarch64 => {
            var f = Features{};
            f.neon_dotprod = hasBuiltinFeature("dotprod") or runtimeArmDotprod();
            f.neon_fp16 = hasBuiltinFeature("fullfp16") or hasBuiltinFeature("fp16");
            return f;
        },
        .wasm32 => {
            var f = Features{};
            f.simd128 = hasBuiltinFeature("simd128");
            return f;
        },
        else => return Features{},
    }
}

/// Runtime check for the Armv8.2 SDOT/UDOT instructions when the build target
/// does not already guarantee them.
fn runtimeArmDotprod() bool {
    switch (builtin.os.tag) {
        // Every Apple Silicon core implements FEAT_DotProd.
        .macos, .ios => return true,
        .linux => {
            const HWCAP_ASIMDDP: usize = 1 << 20;
            return std.os.linux.getauxval(std.elf.AT.HWCAP) & HWCAP_ASIMDDP != 0;
        },
        else => return false,
    }
}

pub fn detect() Features {
    if (detect_ready.load(.acquire)) return decodeFeatures(detect_bits.load(.monotonic));
    while (detect_lock.cmpxchgStrong(false, true, .acquire, .monotonic) != null) {
        if (detect_ready.load(.acquire)) return decodeFeatures(detect_bits.load(.monotonic));
        std.atomic.spinLoopHint();
    }
    defer detect_lock.store(false, .release);
    if (detect_ready.load(.acquire)) return decodeFeatures(detect_bits.load(.monotonic));
    const f = detectUncached();
    detect_bits.store(encodeFeatures(f), .monotonic);
    detect_ready.store(true, .release);
    return f;
}
