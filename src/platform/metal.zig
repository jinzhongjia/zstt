const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");

pub const supported: bool = build_options.enable_metal and builtin.os.tag == .macos and builtin.link_libc;

const SEL = *opaque {};
const Class = *opaque {};

const FnObjcGetClass = *const fn ([*:0]const u8) callconv(.c) ?Class;
const FnSelRegisterName = *const fn ([*:0]const u8) callconv(.c) SEL;
const FnAutoreleasePoolPush = *const fn () callconv(.c) *anyopaque;
const FnAutoreleasePoolPop = *const fn (*anyopaque) callconv(.c) void;
const FnCreateSystemDefaultDevice = *const fn () callconv(.c) ?*MTLDevice;

const ObjcRuntime = struct {
    libobjc: std.DynLib,
    libfoundation: std.DynLib,
    libmetal: std.DynLib,
    get_class: FnObjcGetClass,
    sel_register: FnSelRegisterName,
    msg_send: *const anyopaque,
    pool_push: FnAutoreleasePoolPush,
    pool_pop: FnAutoreleasePoolPop,
    create_device: FnCreateSystemDefaultDevice,
};

var objc_runtime: ?ObjcRuntime = null;
const GpuState = enum(u8) { unknown, ready, unavailable };
/// Published with release after `gpu` is written, read with acquire, so the
/// lock-free fast path in getGpu never sees `.ready` before the device.
var gpu_state: GpuState = .unknown;

fn loadGpuState() GpuState {
    return @atomicLoad(GpuState, &gpu_state, .acquire);
}
var gpu: ?Gpu = null;
/// Serializes every use of the shared device, queues and buffer caches. Held
/// across `waitUntilCompleted`, so it must block rather than spin: on macOS
/// this is os_unfair_lock (waiters sleep in the kernel). The atomic fallback
/// only exists so the file still compiles where Metal is not supported.
var gpu_lock_os: if (supported) std.c.os_unfair_lock else void = if (supported) .{} else {};
var gpu_lock_spin = std.atomic.Value(bool).init(false);
var gpu_enabled: bool = true;

pub fn setEnabled(on: bool) void {
    gpu_enabled = on;
}

var debug_enabled: bool = false;

pub fn setDebugEnabled(on: bool) void {
    debug_enabled = on;
}

/// Log (with `--debug`) why a Metal graph path fell back to CPU. The graph
/// wrappers call this at their validation/return points so "GPU silently
/// not engaged" is diagnosable from one transcript run.
pub fn logFallback(tag: []const u8, reason: []const u8) void {
    // std.debug.print pulls in std.Io.Threaded, which does not analyze on
    // wasm32-freestanding; skip entirely there (same guard as dbgPrint).
    if (comptime builtin.os.tag == .freestanding) return;
    if (!debug_enabled) return;
    // Print each (tag, reason) pair once: decoder-step wrappers run per token.
    var h: u64 = 1469598103934665603;
    for (tag) |c| h = (h ^ c) *% 1099511628211;
    h = (h ^ 0xff) *% 1099511628211;
    for (reason) |c| h = (h ^ c) *% 1099511628211;
    const slot: usize = @intCast(h % logged_fallbacks.len);
    if (logged_fallbacks[slot] == h +% 1) return;
    logged_fallbacks[slot] = h +% 1;
    std.debug.print("[gpu] {s}: CPU fallback ({s})\n", .{ tag, reason });
}

var logged_fallbacks: [64]u64 = @splat(0);

fn lockGpu() void {
    if (comptime supported) {
        std.c.os_unfair_lock_lock(&gpu_lock_os);
        return;
    }
    while (gpu_lock_spin.cmpxchgWeak(false, true, .acquire, .monotonic) != null) std.atomic.spinLoopHint();
}

fn unlockGpu() void {
    // Buffers retired inside the critical section are released only now, so
    // a MetalBuf handed out earlier in the same call is never freed under it.
    // Command buffers retain what they reference, so in-flight GPU work is safe.
    if (comptime supported) {
        if (loadGpuState() == .ready) {
            if (gpu) |*g| drainRetired(g);
        }
        std.c.os_unfair_lock_unlock(&gpu_lock_os);
        return;
    }
    gpu_lock_spin.store(false, .release);
}

fn msgSend(obj: anytype, sel_name: [:0]const u8, args: anytype, comptime ReturnType: type) ReturnType {
    const rt = objc_runtime.?;
    const sel = rt.sel_register(sel_name.ptr);
    const receiver: *anyopaque = @ptrCast(obj);
    const args_info = @typeInfo(@TypeOf(args));
    if (args_info != .@"struct") @compileError("args must be a tuple");
    const argc = args_info.@"struct".field_types.len;
    if (argc == 0) {
        const F = fn (*anyopaque, SEL) callconv(.c) ReturnType;
        const f: *const F = @ptrCast(@alignCast(rt.msg_send));
        return f(receiver, sel);
    } else if (argc == 1) {
        const A0 = @TypeOf(args[0]);
        const F = fn (*anyopaque, SEL, A0) callconv(.c) ReturnType;
        const f: *const F = @ptrCast(@alignCast(rt.msg_send));
        return f(receiver, sel, args[0]);
    } else if (argc == 2) {
        const A0 = @TypeOf(args[0]);
        const A1 = @TypeOf(args[1]);
        const F = fn (*anyopaque, SEL, A0, A1) callconv(.c) ReturnType;
        const f: *const F = @ptrCast(@alignCast(rt.msg_send));
        return f(receiver, sel, args[0], args[1]);
    } else if (argc == 3) {
        const A0 = @TypeOf(args[0]);
        const A1 = @TypeOf(args[1]);
        const A2 = @TypeOf(args[2]);
        const F = fn (*anyopaque, SEL, A0, A1, A2) callconv(.c) ReturnType;
        const f: *const F = @ptrCast(@alignCast(rt.msg_send));
        return f(receiver, sel, args[0], args[1], args[2]);
    }
    @compileError("too many objc_msgSend args");
}

fn classMsgSend(class_name: [:0]const u8, sel_name: [:0]const u8, args: anytype, comptime ReturnType: type) ReturnType {
    const rt = objc_runtime.?;
    const class = rt.get_class(class_name.ptr) orelse @panic("Objective-C class not found");
    return msgSend(class, sel_name, args, ReturnType);
}

fn releaseObj(obj: anytype) void {
    msgSend(obj, "release", .{}, void);
}

const NSString = opaque {
    fn initWithUTF8String(s: [:0]const u8) ?*NSString {
        const alloced = classMsgSend("NSString", "alloc", .{}, ?*NSString) orelse return null;
        return msgSend(alloced, "initWithUTF8String:", .{s.ptr}, ?*NSString);
    }

    fn utf8(self: *NSString) [*:0]const u8 {
        return msgSend(self, "UTF8String", .{}, [*:0]const u8);
    }
};

const NSError = opaque {
    fn localizedDescription(self: *NSError) ?*NSString {
        return msgSend(self, "localizedDescription", .{}, ?*NSString);
    }
};

const MTLSize = extern struct {
    width: usize,
    height: usize,
    depth: usize,

    fn init(w: usize, h: usize, d: usize) MTLSize {
        return .{ .width = w, .height = h, .depth = d };
    }
};

const MTLResourceStorageModeShared: u64 = 0 << 4;
const MTLCommandBufferStatusCompleted: isize = 4;

const MTLDevice = opaque {
    fn newCommandQueue(self: *MTLDevice) ?*MTLCommandQueue {
        return msgSend(self, "newCommandQueue", .{}, ?*MTLCommandQueue);
    }

    fn newBufferWithLength(self: *MTLDevice, length: usize, options: u64) ?*MTLBuffer {
        return msgSend(self, "newBufferWithLength:options:", .{ length, options }, ?*MTLBuffer);
    }

    fn newLibraryWithSource(self: *MTLDevice, source: *NSString, err: *?*NSError) ?*MTLLibrary {
        const options: ?*anyopaque = null;
        return msgSend(self, "newLibraryWithSource:options:error:", .{ source, options, err }, ?*MTLLibrary);
    }

    fn newComputePipelineStateWithFunction(self: *MTLDevice, func: *MTLFunction, err: *?*NSError) ?*MTLComputePipelineState {
        return msgSend(self, "newComputePipelineStateWithFunction:error:", .{ func, err }, ?*MTLComputePipelineState);
    }
};

const MTLCommandQueue = opaque {
    fn commandBuffer(self: *MTLCommandQueue) ?*MTLCommandBuffer {
        return msgSend(self, "commandBuffer", .{}, ?*MTLCommandBuffer);
    }
};

const MTLCommandBuffer = opaque {
    fn computeCommandEncoder(self: *MTLCommandBuffer) ?*MTLComputeCommandEncoder {
        return msgSend(self, "computeCommandEncoder", .{}, ?*MTLComputeCommandEncoder);
    }

    fn commit(self: *MTLCommandBuffer) void {
        msgSend(self, "commit", .{}, void);
    }

    fn waitUntilCompleted(self: *MTLCommandBuffer) void {
        msgSend(self, "waitUntilCompleted", .{}, void);
    }

    fn status(self: *MTLCommandBuffer) isize {
        return msgSend(self, "status", .{}, isize);
    }
};

const MTLComputeCommandEncoder = opaque {
    fn setComputePipelineState(self: *MTLComputeCommandEncoder, state: *MTLComputePipelineState) void {
        msgSend(self, "setComputePipelineState:", .{state}, void);
    }

    fn setBuffer(self: *MTLComputeCommandEncoder, buffer: *MTLBuffer, offset: usize, index: usize) void {
        msgSend(self, "setBuffer:offset:atIndex:", .{ buffer, offset, index }, void);
    }

    fn setBytes(self: *MTLComputeCommandEncoder, bytes: *const anyopaque, length: usize, index: usize) void {
        msgSend(self, "setBytes:length:atIndex:", .{ bytes, length, index }, void);
    }

    fn dispatchThreadgroups(self: *MTLComputeCommandEncoder, threadgroups: MTLSize, threads_per_threadgroup: MTLSize) void {
        msgSend(self, "dispatchThreadgroups:threadsPerThreadgroup:", .{ threadgroups, threads_per_threadgroup }, void);
    }

    fn memoryBarrierWithScope(self: *MTLComputeCommandEncoder, scope: u64) void {
        msgSend(self, "memoryBarrierWithScope:", .{scope}, void);
    }

    fn endEncoding(self: *MTLComputeCommandEncoder) void {
        msgSend(self, "endEncoding", .{}, void);
    }
};

const MTLBuffer = opaque {
    fn contents(self: *MTLBuffer) *anyopaque {
        return msgSend(self, "contents", .{}, *anyopaque);
    }
};

const MTLLibrary = opaque {
    fn newFunctionWithName(self: *MTLLibrary, name: *NSString) ?*MTLFunction {
        return msgSend(self, "newFunctionWithName:", .{name}, ?*MTLFunction);
    }
};

const MTLFunction = opaque {};
const MTLComputePipelineState = opaque {};

const MetalBuf = struct {
    buffer: *MTLBuffer,
    mapped: [*]u8,
    size: usize,
    fp: u64 = 0,
};

fn weightFp(bytes: []const u8) u64 {
    var h: u64 = 1469598103934665603;
    const mix = struct {
        fn f(hh: *u64, b: u8) void {
            hh.* ^= b;
            hh.* *%= 1099511628211;
        }
    }.f;
    const head = bytes[0..@min(64, bytes.len)];
    const tail = bytes[bytes.len - @min(64, bytes.len) ..];
    for (head) |b| mix(&h, b);
    for (tail) |b| mix(&h, b);
    h ^= bytes.len;
    return h;
}

const Gpu = struct {
    device: *MTLDevice,
    queue: *MTLCommandQueue,
    library: *MTLLibrary,
    pipeline_f32: *MTLComputePipelineState,
    pipeline_conv2d: *MTLComputePipelineState,
    pipeline_qkv_split: *MTLComputePipelineState,
    pipeline_transpose_tc: *MTLComputePipelineState,
    pipeline_dwconv1d: *MTLComputePipelineState,
    pipeline_transpose_add_ct: *MTLComputePipelineState,
    pipeline_transpose_ct: *MTLComputePipelineState,
    pipeline_add_scaled: *MTLComputePipelineState,
    pipeline_glu_transpose_ct: *MTLComputePipelineState,
    pipeline_silu: *MTLComputePipelineState,
    pipeline_relu: *MTLComputePipelineState,
    pipeline_bf16: *MTLComputePipelineState,
    pipeline_f16: *MTLComputePipelineState,
    pipeline_gemm_q8_0: *MTLComputePipelineState,
    pipeline_gemm_q4_0: *MTLComputePipelineState,
    pipeline_gemm_q4_k: *MTLComputePipelineState,
    pipeline_gemv: *MTLComputePipelineState,
    pipeline_add_bias: *MTLComputePipelineState,
    pipeline_add: *MTLComputePipelineState,
    pipeline_gelu: *MTLComputePipelineState,
    pipeline_ln: *MTLComputePipelineState,
    pipeline_scores: *MTLComputePipelineState,
    pipeline_softmax: *MTLComputePipelineState,
    pipeline_values: *MTLComputePipelineState,
    pipeline_gemv_f32: *MTLComputePipelineState,
    pipeline_gemv_q8_0: *MTLComputePipelineState,
    pipeline_gemv_q4_0: *MTLComputePipelineState,
    pipeline_gemv_q4_k: *MTLComputePipelineState,
    pipeline_copy: *MTLComputePipelineState,
    pipeline_attn1_scores: *MTLComputePipelineState,
    pipeline_attn1_values: *MTLComputePipelineState,
    pipeline_gemv_fused: *MTLComputePipelineState,
    pipeline_gemv3: *MTLComputePipelineState,
    pipeline_gemv3_bf16: *MTLComputePipelineState,
    pipeline_gemv3_f16: *MTLComputePipelineState,
    pipeline_attn1_fused: *MTLComputePipelineState,
    pipeline_unpack_qkv: *MTLComputePipelineState,
    pipeline_rope: *MTLComputePipelineState,
    pipeline_silu_gate: *MTLComputePipelineState,
    pipeline_rmsnorm: *MTLComputePipelineState,
    pipeline_rope_neox: *MTLComputePipelineState,
    pipeline_swiglu: *MTLComputePipelineState,
    pipeline_gemv_bf16_fused: *MTLComputePipelineState,
    pipeline_gemv_bf16_fused_gelu: *MTLComputePipelineState,
    pipeline_gemv_f16_fused: *MTLComputePipelineState,
    pipeline_gemv_qkv_bf16: *MTLComputePipelineState,
    pipeline_gemv_qkv_f32: *MTLComputePipelineState,
    pipeline_gemv_qkv_f16: *MTLComputePipelineState,
    pipeline_gemv2_bf16: *MTLComputePipelineState,
    pipeline_gemv2_f32: *MTLComputePipelineState,
    pipeline_gemv2_f16: *MTLComputePipelineState,
    pipeline_qk_rms_rope: *MTLComputePipelineState,
    pipeline_attn1_gqa: *MTLComputePipelineState,
    pipeline_attn_prefill_gqa: *MTLComputePipelineState,
    pipeline_attn_full_gqa: *MTLComputePipelineState,
    pipeline_attn_full_gqa_tiled: *MTLComputePipelineState,
    pipeline_attn_rel_chunk: *MTLComputePipelineState,
    pipeline_frame_cmvn: *MTLComputePipelineState,
    pipeline_conv1d_im2col: *MTLComputePipelineState,
    pipeline_attn_window: *MTLComputePipelineState,
    pipeline_lstm_gates: *MTLComputePipelineState,
    pipeline_add_relu: *MTLComputePipelineState,
    pipeline_glu_transpose_pad: *MTLComputePipelineState,
    pipeline_dwconv_fused_zip: *MTLComputePipelineState,
    pipeline_unpack_qk_pos: *MTLComputePipelineState,
    pipeline_attn_pos_add: *MTLComputePipelineState,
    pipeline_attn_mask_softmax: *MTLComputePipelineState,
    pipeline_unpack_heads: *MTLComputePipelineState,
    pipeline_unpack_heads_t: *MTLComputePipelineState,
    pipeline_pack_heads: *MTLComputePipelineState,
    pipeline_pack_heads_mul: *MTLComputePipelineState,
    pipeline_nonlin_split: *MTLComputePipelineState,
    pipeline_bypass_blend: *MTLComputePipelineState,
    pipeline_bias_norm: *MTLComputePipelineState,
    pipeline_swoosh: *MTLComputePipelineState,
    cache_dyn: std.AutoHashMap(usize, MetalBuf),
    cache_session: std.AutoHashMap(usize, MetalBuf),
    graph_scratch: ?MetalBuf = null,
    zero_bias: ?MetalBuf = null,
    cache_a: std.AutoHashMap(usize, MetalBuf),
    cache_b: std.AutoHashMap(usize, MetalBuf),
    cache_c: std.AutoHashMap(usize, MetalBuf),
    cache_w: std.AutoHashMap(usize, MetalBuf),
    c_pool: std.ArrayList(MetalBuf) = .empty,
    /// MTLBuffers dropped from a cache while the GPU lock is held; released
    /// in `unlockGpu`.
    retired: std.ArrayList(*MTLBuffer) = .empty,
};

fn loadObjcRuntime() ?ObjcRuntime {
    var libobjc = std.DynLib.open("/usr/lib/libobjc.A.dylib") catch return null;
    const libfoundation = std.DynLib.open("/System/Library/Frameworks/Foundation.framework/Foundation") catch return null;
    var libmetal = std.DynLib.open("/System/Library/Frameworks/Metal.framework/Metal") catch return null;

    const get_class = libobjc.lookup(FnObjcGetClass, "objc_getClass") orelse return null;
    const sel_register = libobjc.lookup(FnSelRegisterName, "sel_registerName") orelse return null;
    const msg_send = libobjc.lookup(*const anyopaque, "objc_msgSend") orelse return null;
    const pool_push = libobjc.lookup(FnAutoreleasePoolPush, "objc_autoreleasePoolPush") orelse return null;
    const pool_pop = libobjc.lookup(FnAutoreleasePoolPop, "objc_autoreleasePoolPop") orelse return null;
    const create_device = libmetal.lookup(FnCreateSystemDefaultDevice, "MTLCreateSystemDefaultDevice") orelse return null;

    return .{
        .libobjc = libobjc,
        .libfoundation = libfoundation,
        .libmetal = libmetal,
        .get_class = get_class,
        .sel_register = sel_register,
        .msg_send = msg_send,
        .pool_push = pool_push,
        .pool_pop = pool_pop,
        .create_device = create_device,
    };
}

fn poolPush() *anyopaque {
    return objc_runtime.?.pool_push();
}

fn poolPop(token: *anyopaque) void {
    objc_runtime.?.pool_pop(token);
}

fn logMetalError(err: ?*NSError, what: []const u8) void {
    if (err) |e| {
        if (e.localizedDescription()) |desc| {
            std.log.err("Metal {s} failed: {s}", .{ what, std.mem.span(desc.utf8()) });
            return;
        }
    }
    std.log.err("Metal {s} failed", .{what});
}

const shader_source: [:0]const u8 =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\
    \\struct GemmParams { uint m; uint n; uint k; };
    \\struct GemvParams { uint n; uint k; };
    \\struct ConvParams { uint cin; uint cout; uint hin; uint win; uint hout; uint wout; };
    \\struct DwConvParams { uint channels; uint t_in; uint ksize; uint stride; uint pad; uint t_out; };
    \\
    \\inline float bf16At(device const ushort* b, uint idx) {
    \\    return as_type<float>(uint(b[idx]) << 16);
    \\}
    \\inline float f16At(device const ushort* b, uint idx) {
    \\    uint h = uint(b[idx]);
    \\    uint sign = (h >> 15) & 1u;
    \\    uint exp = (h >> 10) & 0x1fu;
    \\    uint frac = h & 0x3ffu;
    \\    uint f;
    \\    if (exp == 0u) {
    \\        if (frac == 0u) {
    \\            f = sign << 31;
    \\        } else {
    \\            uint e = 0u;
    \\            uint m = frac;
    \\            while ((m & 0x400u) == 0u) { m <<= 1; e += 1u; }
    \\            f = (sign << 31) | ((113u - e) << 23) | ((m & 0x3ffu) << 13);
    \\        }
    \\    } else if (exp == 31u) {
    \\        f = (sign << 31) | (255u << 23) | (frac << 13);
    \\    } else {
    \\        f = (sign << 31) | ((exp + 112u) << 23) | (frac << 13);
    \\    }
    \\    return as_type<float>(f);
    \\}
    \\
    \\kernel void gemm_f32(
    \\    device const float* a [[buffer(0)]],
    \\    device const float* b [[buffer(1)]],
    \\    device float* c [[buffer(2)]],
    \\    constant GemmParams& pc [[buffer(3)]],
    \\    uint2 tgid [[threadgroup_position_in_grid]],
    \\    uint2 lid [[thread_position_in_threadgroup]]
    \\) {
    \\    threadgroup float As[16][65];
    \\    threadgroup float Bs[16][65];
    \\    uint tx = lid.x;
    \\    uint ty = lid.y;
    \\    uint lin = ty * 16 + tx;
    \\    uint brow = tgid.y * 64;
    \\    uint bcol = tgid.x * 64;
    \\    float acc[4][4];
    \\    for (uint ii = 0; ii < 4; ii++) {
    \\        for (uint jj = 0; jj < 4; jj++) acc[ii][jj] = 0.0f;
    \\    }
    \\    for (uint t = 0; t < pc.k; t += 16) {
    \\        for (uint i = 0; i < 4; i++) {
    \\            uint idx = lin + i * 256;
    \\            uint ar = idx / 16;
    \\            uint ak = idx % 16;
    \\            uint gr = brow + ar;
    \\            uint gk = t + ak;
    \\            As[ak][ar] = (gr < pc.m && gk < pc.k) ? a[gr * pc.k + gk] : 0.0f;
    \\            uint br = idx / 16;
    \\            uint bk = idx % 16;
    \\            uint gk2 = t + bk;
    \\            uint gc = bcol + br;
    \\            Bs[bk][br] = (gk2 < pc.k && gc < pc.n) ? b[gc * pc.k + gk2] : 0.0f;
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        for (uint kk = 0; kk < 16; kk++) {
    \\            float av[4];
    \\            float bv[4];
    \\            for (uint ii = 0; ii < 4; ii++) av[ii] = As[kk][ty * 4 + ii];
    \\            for (uint jj = 0; jj < 4; jj++) bv[jj] = Bs[kk][tx * 4 + jj];
    \\            for (uint ii = 0; ii < 4; ii++) {
    \\                for (uint jj = 0; jj < 4; jj++) acc[ii][jj] += av[ii] * bv[jj];
    \\            }
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    for (uint ii = 0; ii < 4; ii++) {
    \\        uint row = brow + ty * 4 + ii;
    \\        for (uint jj = 0; jj < 4; jj++) {
    \\            uint col = bcol + tx * 4 + jj;
    \\            if (row < pc.m && col < pc.n) c[row * pc.n + col] = acc[ii][jj];
    \\        }
    \\    }
    \\}
    \\
    \\kernel void gemm_bf16(
    \\    device const float* a [[buffer(0)]],
    \\    device const ushort* b [[buffer(1)]],
    \\    device float* c [[buffer(2)]],
    \\    constant GemmParams& pc [[buffer(3)]],
    \\    uint2 tgid [[threadgroup_position_in_grid]],
    \\    uint2 lid [[thread_position_in_threadgroup]]
    \\) {
    \\    threadgroup float As[16][65];
    \\    threadgroup float Bs[16][65];
    \\    uint tx = lid.x;
    \\    uint ty = lid.y;
    \\    uint lin = ty * 16 + tx;
    \\    uint brow = tgid.y * 64;
    \\    uint bcol = tgid.x * 64;
    \\    float acc[4][4];
    \\    for (uint ii = 0; ii < 4; ii++) {
    \\        for (uint jj = 0; jj < 4; jj++) acc[ii][jj] = 0.0f;
    \\    }
    \\    for (uint t = 0; t < pc.k; t += 16) {
    \\        for (uint i = 0; i < 4; i++) {
    \\            uint idx = lin + i * 256;
    \\            uint ar = idx / 16;
    \\            uint ak = idx % 16;
    \\            uint gr = brow + ar;
    \\            uint gk = t + ak;
    \\            As[ak][ar] = (gr < pc.m && gk < pc.k) ? a[gr * pc.k + gk] : 0.0f;
    \\            uint br = idx / 16;
    \\            uint bk = idx % 16;
    \\            uint gk2 = t + bk;
    \\            uint gc = bcol + br;
    \\            Bs[bk][br] = (gk2 < pc.k && gc < pc.n) ? bf16At(b, gc * pc.k + gk2) : 0.0f;
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        for (uint kk = 0; kk < 16; kk++) {
    \\            float av[4];
    \\            float bv[4];
    \\            for (uint ii = 0; ii < 4; ii++) av[ii] = As[kk][ty * 4 + ii];
    \\            for (uint jj = 0; jj < 4; jj++) bv[jj] = Bs[kk][tx * 4 + jj];
    \\            for (uint ii = 0; ii < 4; ii++) {
    \\                for (uint jj = 0; jj < 4; jj++) acc[ii][jj] += av[ii] * bv[jj];
    \\            }
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    for (uint ii = 0; ii < 4; ii++) {
    \\        uint row = brow + ty * 4 + ii;
    \\        for (uint jj = 0; jj < 4; jj++) {
    \\            uint col = bcol + tx * 4 + jj;
    \\            if (row < pc.m && col < pc.n) c[row * pc.n + col] = acc[ii][jj];
    \\        }
    \\    }
    \\}
    \\
    \\kernel void gemm_f16(
    \\    device const float* a [[buffer(0)]],
    \\    device const ushort* b [[buffer(1)]],
    \\    device float* c [[buffer(2)]],
    \\    constant GemmParams& pc [[buffer(3)]],
    \\    uint2 tgid [[threadgroup_position_in_grid]],
    \\    uint2 lid [[thread_position_in_threadgroup]]
    \\) {
    \\    threadgroup float As[16][65];
    \\    threadgroup float Bs[16][65];
    \\    uint tx = lid.x;
    \\    uint ty = lid.y;
    \\    uint lin = ty * 16 + tx;
    \\    uint brow = tgid.y * 64;
    \\    uint bcol = tgid.x * 64;
    \\    float acc[4][4];
    \\    for (uint ii = 0; ii < 4; ii++) {
    \\        for (uint jj = 0; jj < 4; jj++) acc[ii][jj] = 0.0f;
    \\    }
    \\    for (uint t = 0; t < pc.k; t += 16) {
    \\        for (uint i = 0; i < 4; i++) {
    \\            uint idx = lin + i * 256;
    \\            uint ar = idx / 16;
    \\            uint ak = idx % 16;
    \\            uint gr = brow + ar;
    \\            uint gk = t + ak;
    \\            As[ak][ar] = (gr < pc.m && gk < pc.k) ? a[gr * pc.k + gk] : 0.0f;
    \\            uint br = idx / 16;
    \\            uint bk = idx % 16;
    \\            uint gk2 = t + bk;
    \\            uint gc = bcol + br;
    \\            Bs[bk][br] = (gk2 < pc.k && gc < pc.n) ? f16At(b, gc * pc.k + gk2) : 0.0f;
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        for (uint kk = 0; kk < 16; kk++) {
    \\            float av[4];
    \\            float bv[4];
    \\            for (uint ii = 0; ii < 4; ii++) av[ii] = As[kk][ty * 4 + ii];
    \\            for (uint jj = 0; jj < 4; jj++) bv[jj] = Bs[kk][tx * 4 + jj];
    \\            for (uint ii = 0; ii < 4; ii++) {
    \\                for (uint jj = 0; jj < 4; jj++) acc[ii][jj] += av[ii] * bv[jj];
    \\            }
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    for (uint ii = 0; ii < 4; ii++) {
    \\        uint row = brow + ty * 4 + ii;
    \\        for (uint jj = 0; jj < 4; jj++) {
    \\            uint col = bcol + tx * 4 + jj;
    \\            if (row < pc.m && col < pc.n) c[row * pc.n + col] = acc[ii][jj];
    \\        }
    \\    }
    \\}
    \\
    \\kernel void gemv_bf16(
    \\    device const float* a [[buffer(0)]],
    \\    device const ushort* b [[buffer(1)]],
    \\    device float* c [[buffer(2)]],
    \\    constant GemvParams& pc [[buffer(3)]],
    \\    uint tgid [[threadgroup_position_in_grid]],
    \\    uint lid [[thread_index_in_threadgroup]]
    \\) {
    \\    threadgroup float red[256];
    \\    uint lane = lid % 32;
    \\    uint warp = lid / 32;
    \\    uint row = tgid * 8 + warp;
    \\    float acc = 0.0f;
    \\    if (row < pc.n) {
    \\        for (uint kk = lane; kk < pc.k; kk += 32) {
    \\            acc += a[kk] * bf16At(b, row * pc.k + kk);
    \\        }
    \\    }
    \\    for (uint stride = 16; stride > 0; stride >>= 1) acc += simd_shuffle_down(acc, stride);
    \\    if (lane == 0 && row < pc.n) c[row] = acc;
    \\}
    \\
    \\
    \\kernel void gemv_f32(
    \\    device const float* a [[buffer(0)]],
    \\    device const float* b [[buffer(1)]],
    \\    device float* c [[buffer(2)]],
    \\    constant GemvParams& pc [[buffer(3)]],
    \\    uint tgid [[threadgroup_position_in_grid]],
    \\    uint lid [[thread_index_in_threadgroup]]
    \\) {
    \\    threadgroup float red[256];
    \\    uint lane = lid % 32;
    \\    uint warp = lid / 32;
    \\    uint row = tgid * 8 + warp;
    \\    float acc = 0.0f;
    \\    if (row < pc.n) {
    \\        device const float* wr = b + row * pc.k;
    \\        for (uint kk = lane; kk < pc.k; kk += 32) acc += a[kk] * wr[kk];
    \\    }
    \\    for (uint stride = 16; stride > 0; stride >>= 1) acc += simd_shuffle_down(acc, stride);
    \\    if (lane == 0 && row < pc.n) c[row] = acc;
    \\}
    \\
    
    \\inline float q8At(device const uchar* b, uint row, uint k, uint kdim) {
    \\    uint blk = k / 32u;
    \\    uint off = k % 32u;
    \\    uint base = row * (kdim / 32u) * 34u + blk * 34u;
    \\    float scale = f16At((device const ushort*)b, base / 2u);
    \\    int v = int(b[base + 2u + off]);
    \\    if (v > 127) v -= 256;
    \\    return scale * float(v);
    \\}
    \\
    \\inline float q4At(device const uchar* b, uint row, uint k, uint kdim) {
    \\    uint blk = k / 32u;
    \\    uint off = k % 32u;
    \\    uint base = row * (kdim / 32u) * 18u + blk * 18u;
    \\    float scale = f16At((device const ushort*)b, base / 2u);
    \\    uint byte = uint(b[base + 2u + (off & 15u)]);
    \\    uint nib = (off < 16u) ? (byte & 15u) : (byte >> 4);
    \\    return scale * float(int(nib) - 8);
    \\}
    \\
    \\kernel void gemm_q8_0(
    \\    device const float* a [[buffer(0)]],
    \\    device const uchar* b [[buffer(1)]],
    \\    device float* c [[buffer(2)]],
    \\    constant GemmParams& pc [[buffer(3)]],
    \\    uint2 tgid [[threadgroup_position_in_grid]],
    \\    uint2 lid [[thread_position_in_threadgroup]]
    \\) {
    \\    threadgroup float As[16][65];
    \\    threadgroup float Bs[16][65];
    \\    uint tx = lid.x;
    \\    uint ty = lid.y;
    \\    uint lin = ty * 16 + tx;
    \\    uint brow = tgid.y * 64;
    \\    uint bcol = tgid.x * 64;
    \\    float acc[4][4];
    \\    for (uint ii = 0; ii < 4; ii++) {
    \\        for (uint jj = 0; jj < 4; jj++) acc[ii][jj] = 0.0f;
    \\    }
    \\    for (uint t = 0; t < pc.k; t += 16) {
    \\        for (uint i = 0; i < 4; i++) {
    \\            uint idx = lin + i * 256;
    \\            uint ar = idx / 16;
    \\            uint ak = idx % 16;
    \\            uint gr = brow + ar;
    \\            uint gk = t + ak;
    \\            As[ak][ar] = (gr < pc.m && gk < pc.k) ? a[gr * pc.k + gk] : 0.0f;
    \\            uint br = idx / 16;
    \\            uint bk = idx % 16;
    \\            uint gk2 = t + bk;
    \\            uint gc = bcol + br;
    \\            Bs[bk][br] = (gk2 < pc.k && gc < pc.n) ? q8At(b, gc, gk2, pc.k) : 0.0f;
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        for (uint kk = 0; kk < 16; kk++) {
    \\            float av[4];
    \\            float bv[4];
    \\            for (uint ii = 0; ii < 4; ii++) av[ii] = As[kk][ty * 4 + ii];
    \\            for (uint jj = 0; jj < 4; jj++) bv[jj] = Bs[kk][tx * 4 + jj];
    \\            for (uint ii = 0; ii < 4; ii++) {
    \\                for (uint jj = 0; jj < 4; jj++) acc[ii][jj] += av[ii] * bv[jj];
    \\            }
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    for (uint ii = 0; ii < 4; ii++) {
    \\        uint row = brow + ty * 4 + ii;
    \\        for (uint jj = 0; jj < 4; jj++) {
    \\            uint col = bcol + tx * 4 + jj;
    \\            if (row < pc.m && col < pc.n) c[row * pc.n + col] = acc[ii][jj];
    \\        }
    \\    }
    \\}
    \\
    \\kernel void gemm_q4_0(
    \\    device const float* a [[buffer(0)]],
    \\    device const uchar* b [[buffer(1)]],
    \\    device float* c [[buffer(2)]],
    \\    constant GemmParams& pc [[buffer(3)]],
    \\    uint2 tgid [[threadgroup_position_in_grid]],
    \\    uint2 lid [[thread_position_in_threadgroup]]
    \\) {
    \\    threadgroup float As[16][65];
    \\    threadgroup float Bs[16][65];
    \\    uint tx = lid.x;
    \\    uint ty = lid.y;
    \\    uint lin = ty * 16 + tx;
    \\    uint brow = tgid.y * 64;
    \\    uint bcol = tgid.x * 64;
    \\    float acc[4][4];
    \\    for (uint ii = 0; ii < 4; ii++) {
    \\        for (uint jj = 0; jj < 4; jj++) acc[ii][jj] = 0.0f;
    \\    }
    \\    for (uint t = 0; t < pc.k; t += 16) {
    \\        for (uint i = 0; i < 4; i++) {
    \\            uint idx = lin + i * 256;
    \\            uint ar = idx / 16;
    \\            uint ak = idx % 16;
    \\            uint gr = brow + ar;
    \\            uint gk = t + ak;
    \\            As[ak][ar] = (gr < pc.m && gk < pc.k) ? a[gr * pc.k + gk] : 0.0f;
    \\            uint br = idx / 16;
    \\            uint bk = idx % 16;
    \\            uint gk2 = t + bk;
    \\            uint gc = bcol + br;
    \\            Bs[bk][br] = (gk2 < pc.k && gc < pc.n) ? q4At(b, gc, gk2, pc.k) : 0.0f;
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        for (uint kk = 0; kk < 16; kk++) {
    \\            float av[4];
    \\            float bv[4];
    \\            for (uint ii = 0; ii < 4; ii++) av[ii] = As[kk][ty * 4 + ii];
    \\            for (uint jj = 0; jj < 4; jj++) bv[jj] = Bs[kk][tx * 4 + jj];
    \\            for (uint ii = 0; ii < 4; ii++) {
    \\                for (uint jj = 0; jj < 4; jj++) acc[ii][jj] += av[ii] * bv[jj];
    \\            }
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    for (uint ii = 0; ii < 4; ii++) {
    \\        uint row = brow + ty * 4 + ii;
    \\        for (uint jj = 0; jj < 4; jj++) {
    \\            uint col = bcol + tx * 4 + jj;
    \\            if (row < pc.m && col < pc.n) c[row * pc.n + col] = acc[ii][jj];
    \\        }
    \\    }
    \\}
    \\
    \\kernel void gemv_q8_0(
    \\    device const float* a [[buffer(0)]],
    \\    device const uchar* b [[buffer(1)]],
    \\    device float* c [[buffer(2)]],
    \\    constant GemvParams& pc [[buffer(3)]],
    \\    uint tgid [[threadgroup_position_in_grid]],
    \\    uint lid [[thread_index_in_threadgroup]]
    \\) {
    \\    threadgroup float red[256];
    \\    uint lane = lid % 32;
    \\    uint warp = lid / 32;
    \\    uint row = tgid * 8 + warp;
    \\    float acc = 0.0f;
    \\    if (row < pc.n) {
    \\        for (uint kk = lane; kk < pc.k; kk += 32) acc += a[kk] * q8At(b, row, kk, pc.k);
    \\    }
    \\    for (uint stride = 16; stride > 0; stride >>= 1) acc += simd_shuffle_down(acc, stride);
    \\    if (lane == 0 && row < pc.n) c[row] = acc;
    \\}
    \\
    \\kernel void gemv_q4_0(
    \\    device const float* a [[buffer(0)]],
    \\    device const uchar* b [[buffer(1)]],
    \\    device float* c [[buffer(2)]],
    \\    constant GemvParams& pc [[buffer(3)]],
    \\    uint tgid [[threadgroup_position_in_grid]],
    \\    uint lid [[thread_index_in_threadgroup]]
    \\) {
    \\    threadgroup float red[256];
    \\    uint lane = lid % 32;
    \\    uint warp = lid / 32;
    \\    uint row = tgid * 8 + warp;
    \\    float acc = 0.0f;
    \\    if (row < pc.n) {
    \\        for (uint kk = lane; kk < pc.k; kk += 32) acc += a[kk] * q4At(b, row, kk, pc.k);
    \\    }
    \\    for (uint stride = 16; stride > 0; stride >>= 1) acc += simd_shuffle_down(acc, stride);
    \\    if (lane == 0 && row < pc.n) c[row] = acc;
    \\}
    \\

    \\inline uint q4kBits6(device const uchar* b, uint base, uint bitpos) {
    \\    uint bytepos = bitpos / 8u;
    \\    uint shift = bitpos % 8u;
    \\    uint v = uint(b[base + bytepos]) | (uint(b[base + bytepos + 1u]) << 8) | (uint(b[base + bytepos + 2u]) << 16);
    \\    return (v >> shift) & 63u;
    \\}
    \\
    \\inline float q4kAt(device const uchar* b, uint row, uint k, uint kdim) {
    \\    uint sb = k / 256u;
    \\    uint idx = k % 256u;
    \\    uint base = row * (kdim / 256u) * 144u + sb * 144u;
    \\    float d = f16At((device const ushort*)b, base / 2u);
    \\    float dmin = f16At((device const ushort*)b, (base + 2u) / 2u);
    \\    uint chunk = idx / 64u;
    \\    uint rem = idx % 64u;
    \\    uint hi = (rem >= 32u) ? 1u : 0u;
    \\    uint l = rem % 32u;
    \\    uint grp = chunk * 2u + hi;
    \\    uint scb = base + 4u;
    \\    uint sc;
    \\    uint mn;
    \\    if (grp < 4u) {
    \\        sc = uint(b[scb + grp]) & 63u;
    \\        mn = uint(b[scb + grp + 4u]) & 63u;
    \\    } else {
    \\        sc = (uint(b[scb + grp + 4u]) & 15u) | ((uint(b[scb + grp - 4u]) >> 6) << 4);
    \\        mn = (uint(b[scb + grp + 4u]) >> 4) | ((uint(b[scb + grp]) >> 6) << 4);
    \\    }
    \\    uint byte = uint(b[base + 16u + chunk * 32u + l]);
    \\    uint nib = (hi != 0u) ? (byte >> 4) : (byte & 15u);
    \\    return d * float(sc) * float(nib) - dmin * float(mn);
    \\}
    \\
\\kernel void gemm_q4_k(
    \\    device const float* a [[buffer(0)]],
    \\    device const uchar* b [[buffer(1)]],
    \\    device float* c [[buffer(2)]],
    \\    constant GemmParams& pc [[buffer(3)]],
    \\    uint2 tgid [[threadgroup_position_in_grid]],
    \\    uint2 lid [[thread_position_in_threadgroup]]
    \\) {
    \\    threadgroup float As[16][65];
    \\    threadgroup float Bs[16][65];
    \\    uint tx = lid.x;
    \\    uint ty = lid.y;
    \\    uint lin = ty * 16 + tx;
    \\    uint brow = tgid.y * 64;
    \\    uint bcol = tgid.x * 64;
    \\    float acc[4][4];
    \\    for (uint ii = 0; ii < 4; ii++) {
    \\        for (uint jj = 0; jj < 4; jj++) acc[ii][jj] = 0.0f;
    \\    }
    \\    for (uint t = 0; t < pc.k; t += 16) {
    \\        for (uint i = 0; i < 4; i++) {
    \\            uint idx = lin + i * 256;
    \\            uint ar = idx / 16;
    \\            uint ak = idx % 16;
    \\            uint gr = brow + ar;
    \\            uint gk = t + ak;
    \\            As[ak][ar] = (gr < pc.m && gk < pc.k) ? a[gr * pc.k + gk] : 0.0f;
    \\            uint br = idx / 16;
    \\            uint bk = idx % 16;
    \\            uint gk2 = t + bk;
    \\            uint gc = bcol + br;
    \\            Bs[bk][br] = (gk2 < pc.k && gc < pc.n) ? q4kAt(b, gc, gk2, pc.k) : 0.0f;
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        for (uint kk = 0; kk < 16; kk++) {
    \\            float av[4];
    \\            float bv[4];
    \\            for (uint ii = 0; ii < 4; ii++) av[ii] = As[kk][ty * 4 + ii];
    \\            for (uint jj = 0; jj < 4; jj++) bv[jj] = Bs[kk][tx * 4 + jj];
    \\            for (uint ii = 0; ii < 4; ii++) {
    \\                for (uint jj = 0; jj < 4; jj++) acc[ii][jj] += av[ii] * bv[jj];
    \\            }
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    for (uint ii = 0; ii < 4; ii++) {
    \\        uint row = brow + ty * 4 + ii;
    \\        for (uint jj = 0; jj < 4; jj++) {
    \\            uint col = bcol + tx * 4 + jj;
    \\            if (row < pc.m && col < pc.n) c[row * pc.n + col] = acc[ii][jj];
    \\        }
    \\    }
    \\}
    \\
    \\kernel void gemv_q4_k(
    \\    device const float* a [[buffer(0)]],
    \\    device const uchar* b [[buffer(1)]],
    \\    device float* c [[buffer(2)]],
    \\    constant GemvParams& pc [[buffer(3)]],
    \\    uint tgid [[threadgroup_position_in_grid]],
    \\    uint lid [[thread_index_in_threadgroup]]
    \\) {
    \\    threadgroup float red[256];
    \\    uint lane = lid % 32;
    \\    uint warp = lid / 32;
    \\    uint row = tgid * 8 + warp;
    \\    float acc = 0.0f;
    \\    if (row < pc.n) {
    \\        for (uint kk = lane; kk < pc.k; kk += 32) acc += a[kk] * q4kAt(b, row, kk, pc.k);
    \\    }
    \\    for (uint stride = 16; stride > 0; stride >>= 1) acc += simd_shuffle_down(acc, stride);
    \\    if (lane == 0 && row < pc.n) c[row] = acc;
    \\}
    \\
    
    \\kernel void lstm_gates(
    \\    device const float* gates [[buffer(0)]],
    \\    device float* cstate [[buffer(1)]],
    \\    device float* hstate [[buffer(2)]],
    \\    constant GemvParams& pc [[buffer(3)]],
    \\    uint gid [[thread_position_in_grid]]
    \\) {
    \\    if (gid >= pc.n) return;
    \\    uint hd = pc.n;
    \\    float i_gate = 1.0f / (1.0f + exp(-gates[gid]));
    \\    float f_gate = 1.0f / (1.0f + exp(-gates[hd + gid]));
    \\    float g_gate = tanh(clamp(gates[2u * hd + gid], -20.0f, 20.0f));
    \\    float o_gate = 1.0f / (1.0f + exp(-gates[3u * hd + gid]));
    \\    float c_new = f_gate * cstate[gid] + i_gate * g_gate;
    \\    cstate[gid] = c_new;
    \\    hstate[gid] = o_gate * tanh(clamp(c_new, -20.0f, 20.0f));
    \\}
    \\
    \\kernel void add_relu(
    \\    device const float* a [[buffer(0)]],
    \\    device const float* b [[buffer(1)]],
    \\    device float* out [[buffer(2)]],
    \\    constant GemvParams& pc [[buffer(3)]],
    \\    uint gid [[thread_position_in_grid]]
    \\) {
    \\    if (gid >= pc.n) return;
    \\    out[gid] = max(a[gid] + b[gid], 0.0f);
    \\}
    \\

    \\struct ZipDwParams { uint c; uint t; uint len; uint left_pad; uint chunk; uint ksz; uint causal_k; };
    \\struct ZipAttnParams { uint t; uint heads; uint q; uint p; uint phd; uint in_dim; uint pos_len; };
    \\struct ZipMaskParams { uint t; uint chunk; uint left_chunks; };
    \\struct ZipHeadsParams { uint t; uint cols; uint heads; uint hd; };
    \\struct ZipBiasNormParams { uint rows; uint dim; float log_scale; };
    \\struct ZipSwooshParams { uint n; float shift; float sub; };
    \\struct ZipConvPadParams { uint t; uint c; uint len; uint left_pad; };
    \\
    \\kernel void glu_transpose_pad(
    \\    device const float* inp [[buffer(0)]],
    \\    device float* out [[buffer(1)]],
    \\    constant ZipConvPadParams& pc [[buffer(2)]],
    \\    uint gid [[thread_position_in_grid]]
    \\) {
    \\    uint total = pc.c * pc.len;
    \\    if (gid >= total) return;
    \\    uint ch = gid / pc.len;
    \\    uint pos = gid % pc.len;
    \\    float v = 0.0f;
    \\    if (pos >= pc.left_pad && pos < pc.left_pad + pc.t) {
    \\        uint t = pos - pc.left_pad;
    \\        float a = inp[t * 2u * pc.c + ch];
    \\        float g = inp[t * 2u * pc.c + pc.c + ch];
    \\        v = a / (1.0f + exp(-g));
    \\    }
    \\    out[gid] = v;
    \\}
    \\
    \\kernel void dwconv_fused_zip(
    \\    device const float* xc [[buffer(0)]],
    \\    device const float* causal_w [[buffer(1)]],
    \\    device const float* causal_b [[buffer(2)]],
    \\    device const float* chunk_w [[buffer(3)]],
    \\    device const float* chunk_b [[buffer(4)]],
    \\    device const float* chunk_scale [[buffer(5)]],
    \\    device float* out [[buffer(6)]],
    \\    constant ZipDwParams& pc [[buffer(7)]],
    \\    uint gid [[thread_position_in_grid]]
    \\) {
    \\    uint total = pc.c * pc.t;
    \\    if (gid >= total) return;
    \\    uint ch = gid / pc.t;
    \\    uint i = gid % pc.t;
    \\    device const float* xrow = xc + ch * pc.len;
    \\    float acc_c = causal_b[ch];
    \\    device const float* cw = causal_w + ch * pc.causal_k;
    \\    for (uint ki = 0; ki < pc.causal_k; ki++) acc_c += cw[ki] * xrow[i + ki];
    \\    uint base = (i / pc.chunk) * pc.chunk;
    \\    uint i_rel = i - base;
    \\    uint ki_lo = (pc.left_pad > i_rel) ? (pc.left_pad - i_rel) : 0u;
    \\    int vv = int(pc.left_pad) + int(pc.chunk) - int(i_rel);
    \\    uint ki_hi = min(pc.ksz, uint(max(vv, 0)));
    \\    float acc_k = chunk_b[ch];
    \\    device const float* kw = chunk_w + ch * pc.ksz;
    \\    uint xbase = pc.left_pad + base;
    \\    for (uint ki = ki_lo; ki < ki_hi; ki++) {
    \\        acc_k += kw[ki] * xrow[xbase + (i_rel + ki - pc.left_pad)];
    \\    }
    \\    float sc = 1.0f;
    \\    if (pc.chunk < pc.ksz) {
    \\        sc += chunk_scale[ch * pc.ksz + i_rel];
    \\        sc += chunk_scale[(pc.c + ch) * pc.ksz + (pc.ksz - pc.chunk + i_rel)];
    \\    } else {
    \\        if (i_rel < pc.ksz) sc += chunk_scale[ch * pc.ksz + i_rel];
    \\        if (i_rel >= pc.chunk - pc.ksz) sc += chunk_scale[(pc.c + ch) * pc.ksz + (i_rel - (pc.chunk - pc.ksz))];
    \\    }
    \\    out[gid] = acc_c + acc_k * sc;
    \\}
    \\
    \\kernel void unpack_qk_pos(
    \\    device const float* proj [[buffer(0)]],
    \\    device float* qpack [[buffer(1)]],
    \\    device float* kpack [[buffer(2)]],
    \\    device float* qpos [[buffer(3)]],
    \\    constant ZipAttnParams& pc [[buffer(4)]],
    \\    uint gid [[thread_position_in_grid]]
    \\) {
    \\    uint total = pc.t * pc.in_dim;
    \\    if (gid >= total) return;
    \\    uint t = gid / pc.in_dim;
    \\    uint col = gid % pc.in_dim;
    \\    float v = proj[gid];
    \\    if (col < pc.q) {
    \\        uint h = col / (pc.q / pc.heads);
    \\        qpack[h * pc.t * (pc.q / pc.heads) + t * (pc.q / pc.heads) + (col % (pc.q / pc.heads))] = v;
    \\    } else if (col < 2u * pc.q) {
    \\        uint c2 = col - pc.q;
    \\        uint h = c2 / (pc.q / pc.heads);
    \\        kpack[h * pc.t * (pc.q / pc.heads) + t * (pc.q / pc.heads) + (c2 % (pc.q / pc.heads))] = v;
    \\    } else {
    \\        qpos[t * pc.p + (col - 2u * pc.q)] = v;
    \\    }
    \\}
    \\
    \\kernel void attn_pos_add(
    \\    device const float* qpos [[buffer(0)]],
    \\    device const float* pe_proj [[buffer(1)]],
    \\    device float* scores [[buffer(2)]],
    \\    constant ZipAttnParams& pc [[buffer(3)]],
    \\    uint gid [[thread_position_in_grid]]
    \\) {
    \\    uint total = pc.heads * pc.t * pc.t;
    \\    if (gid >= total) return;
    \\    uint kk = gid % pc.t;
    \\    uint tmp = gid / pc.t;
    \\    uint ti = tmp % pc.t;
    \\    uint h = tmp / pc.t;
    \\    uint base = (pc.t - 1u) - ti;
    \\    float acc = 0.0f;
    \\    for (uint pd = 0; pd < pc.phd; pd++) {
    \\        float scale = qpos[ti * pc.p + h * pc.phd + pd];
    \\        acc += scale * pe_proj[(base + kk) * pc.p + h * pc.phd + pd];
    \\    }
    \\    scores[gid] += acc;
    \\}
    \\
    \\kernel void attn_mask_softmax(
    \\    device float* scores [[buffer(0)]],
    \\    constant ZipMaskParams& pc [[buffer(1)]],
    \\    uint2 tgid [[threadgroup_position_in_grid]],
    \\    uint lid [[thread_index_in_threadgroup]]
    \\) {
    \\    threadgroup float red[256];
    \\    uint ti = tgid.x;
    \\    uint h = tgid.y;
    \\    uint t = pc.t;
    \\    uint cq = ti / pc.chunk;
    \\    uint lo = (cq > pc.left_chunks) ? (cq - pc.left_chunks) * pc.chunk : 0u;
    \\    uint hi = min(t, (cq + 1u) * pc.chunk);
    \\    device float* row = scores + (h * t + ti) * t;
    \\    float local_max = -INFINITY;
    \\    for (uint key = lid; key < t; key += 256) {
    \\        float v = (key >= lo && key < hi) ? row[key] : -1000.0f;
    \\        row[key] = v;
    \\        local_max = max(local_max, v);
    \\    }
    \\    red[lid] = local_max;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for (uint stride = 128; stride > 0; stride >>= 1) {
    \\        if (lid < stride) red[lid] = max(red[lid], red[lid + stride]);
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    float mx = red[0];
    \\    float local_sum = 0.0f;
    \\    for (uint key = lid; key < t; key += 256) {
    \\        float e = exp(row[key] - mx);
    \\        row[key] = e;
    \\        local_sum += e;
    \\    }
    \\    red[lid] = local_sum;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for (uint stride = 128; stride > 0; stride >>= 1) {
    \\        if (lid < stride) red[lid] += red[lid + stride];
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    float inv_sum = 1.0f / red[0];
    \\    for (uint key = lid; key < t; key += 256) row[key] *= inv_sum;
    \\}
    \\
    \\kernel void unpack_heads(
    \\    device const float* inp [[buffer(0)]],
    \\    device float* out [[buffer(1)]],
    \\    constant ZipHeadsParams& pc [[buffer(2)]],
    \\    uint gid [[thread_position_in_grid]]
    \\) {
    \\    uint total = pc.heads * pc.t * pc.hd;
    \\    if (gid >= total) return;
    \\    uint hd = pc.hd;
    \\    uint h = gid / (pc.t * hd);
    \\    uint rem = gid % (pc.t * hd);
    \\    uint tt = rem / hd;
    \\    uint dd = rem % hd;
    \\    out[gid] = inp[tt * pc.cols + h * hd + dd];
    \\}
    \\
    
    \\kernel void unpack_heads_t(
    \\    device const float* inp [[buffer(0)]],
    \\    device float* out [[buffer(1)]],
    \\    constant ZipHeadsParams& pc [[buffer(2)]],
    \\    uint gid [[thread_position_in_grid]]
    \\) {
    \\    uint total = pc.heads * pc.t * pc.hd;
    \\    if (gid >= total) return;
    \\    uint hd = pc.hd;
    \\    uint h = gid / (hd * pc.t);
    \\    uint rem = gid % (hd * pc.t);
    \\    uint dd = rem / pc.t;
    \\    uint tt = rem % pc.t;
    \\    out[gid] = inp[tt * pc.cols + h * hd + dd];
    \\}
    \\
\\kernel void pack_heads(
    \\    device const float* inp [[buffer(0)]],
    \\    device float* out [[buffer(1)]],
    \\    constant ZipHeadsParams& pc [[buffer(2)]],
    \\    uint gid [[thread_position_in_grid]]
    \\) {
    \\    uint total = pc.heads * pc.t * pc.hd;
    \\    if (gid >= total) return;
    \\    uint hd = pc.hd;
    \\    uint h = gid / (pc.t * hd);
    \\    uint rem = gid % (pc.t * hd);
    \\    uint tt = rem / hd;
    \\    uint dd = rem % hd;
    \\    out[tt * pc.cols + h * hd + dd] = inp[gid];
    \\}
    \\
    \\kernel void pack_heads_mul(
    \\    device const float* inp [[buffer(0)]],
    \\    device const float* gate [[buffer(1)]],
    \\    device float* out [[buffer(2)]],
    \\    constant ZipHeadsParams& pc [[buffer(3)]],
    \\    uint gid [[thread_position_in_grid]]
    \\) {
    \\    uint total = pc.heads * pc.t * pc.hd;
    \\    if (gid >= total) return;
    \\    uint hd = pc.hd;
    \\    uint h = gid / (pc.t * hd);
    \\    uint rem = gid % (pc.t * hd);
    \\    uint tt = rem / hd;
    \\    uint dd = rem % hd;
    \\    uint oidx = tt * pc.cols + h * hd + dd;
    \\    out[oidx] = inp[gid] * gate[oidx];
    \\}
    \\
    \\kernel void nonlin_split(
    \\    device const float* y [[buffer(0)]],
    \\    device float* z [[buffer(1)]],
    \\    device float* g [[buffer(2)]],
    \\    constant ZipHeadsParams& pc [[buffer(3)]],
    \\    uint gid [[thread_position_in_grid]]
    \\) {
    \\    uint total = pc.t * pc.hd;
    \\    if (gid >= total) return;
    \\    uint i = gid / pc.hd;
    \\    uint j = gid % pc.hd;
    \\    float a = y[i * 3u * pc.hd + j];
    \\    float b = y[i * 3u * pc.hd + pc.hd + j];
    \\    z[gid] = b * tanh(clamp(a, -20.0f, 20.0f));
    \\    g[gid] = y[i * 3u * pc.hd + 2u * pc.hd + j];
    \\}
    \\
    \\kernel void bypass_blend(
    \\    device float* dst [[buffer(0)]],
    \\    device const float* orig [[buffer(1)]],
    \\    device const float* scale [[buffer(2)]],
    \\    constant ZipHeadsParams& pc [[buffer(3)]],
    \\    uint gid [[thread_position_in_grid]]
    \\) {
    \\    uint total = pc.t * pc.cols;
    \\    if (gid >= total) return;
    \\    uint j = gid % pc.cols;
    \\    float o = orig[gid];
    \\    dst[gid] = o + (dst[gid] - o) * scale[j];
    \\}
    \\
    \\kernel void bias_norm(
    \\    device float* x [[buffer(0)]],
    \\    device const float* bias [[buffer(1)]],
    \\    constant ZipBiasNormParams& pc [[buffer(2)]],
    \\    uint gid [[threadgroup_position_in_grid]],
    \\    uint lid [[thread_index_in_threadgroup]]
    \\) {
    \\    threadgroup float red[256];
    \\    uint dim = pc.dim;
    \\    device float* row = x + gid * dim;
    \\    float local = 0.0f;
    \\    for (uint j = lid; j < dim; j += 256) {
    \\        float dv = row[j] - bias[j];
    \\        local += dv * dv;
    \\    }
    \\    red[lid] = local;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for (uint stride = 128; stride > 0; stride >>= 1) {
    \\        if (lid < stride) red[lid] += red[lid + stride];
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    float mean = red[0] / float(dim);
    \\    float scale = exp(pc.log_scale) / sqrt(mean + 1e-20f);
    \\    for (uint j = lid; j < dim; j += 256) row[j] *= scale;
    \\}
    \\

    \\kernel void swoosh(
    \\    device float* x [[buffer(0)]],
    \\    constant ZipSwooshParams& pc [[buffer(1)]],
    \\    uint gid [[thread_position_in_grid]]
    \\) {
    \\    if (gid >= pc.n) return;
    \\    float v = x[gid];
    \\    float y = v - pc.shift;
    \\    float m = max(0.0f, y);
    \\    x[gid] = m + log(1.0f + exp(-abs(y))) - 0.08f * v - pc.sub;
    \\}
    \\
\\struct GraphParams { uint rows; uint cols; uint heads; uint dh; float scale; float eps; };
    \\struct TiledAttnParams { uint seq; uint cols; uint heads; uint dh; float scale; uint block; };
    \\struct GemvFusedParams { uint n; uint k; uint flags; };
    \\struct QkvGemvParams { uint qn; uint kn; uint vn; uint k; };
    \\struct QkRopeParams { uint q_heads; uint kv_heads; uint dh; uint pos; float eps; };
    \\struct RelAttnParams { uint seq; uint d; uint heads; uint dh; uint chunk; uint left_chunks; float scale; uint q_start; uint block; };
    \\struct CmvnParams { uint frames; uint fl; float kscale; };
    \\struct Conv1dIm2colParams { uint t_in; uint cin; uint k; uint stride; uint pad; uint t_out; };
    \\struct WindowAttnParams { uint seq; uint d; uint heads; uint dh; uint left; uint right; float scale; };
    \\
    \\inline float gelu_msl(float v) {
    \\    float z = v * 0.7071067811865476f;
    \\    float ax = abs(z);
    \\    float t = 1.0f / (1.0f + 0.3275911f * ax);
    \\    float y = 1.061405429f * t + -1.453152027f;
    \\    y = y * t + 1.421413741f;
    \\    y = y * t + -0.284496736f;
    \\    y = y * t + 0.254829592f;
    \\    y = y * t;
    \\    float erf = sign(z) * (1.0f - y * exp(-ax * ax));
    \\    return 0.5f * v * (1.0f + erf);
    \\}
    \\
    \\kernel void gemv_fused(
    \\    device const float* x [[buffer(0)]],
    \\    device const float* w [[buffer(1)]],
    \\    device float* out [[buffer(2)]],
    \\    constant GemvFusedParams& pc [[buffer(3)]],
    \\    device const float* bias [[buffer(4)]],
    \\    device const float* residual [[buffer(5)]],
    \\    uint tgid [[threadgroup_position_in_grid]],
    \\    uint lid [[thread_index_in_threadgroup]]
    \\) {
    \\    threadgroup float red[256];
    \\    uint lane = lid % 32;
    \\    uint warp = lid / 32;
    \\    uint row = tgid * 8 + warp;
    \\    float acc = 0.0f;
    \\    if (row < pc.n) {
    \\        device const float* wr = w + row * pc.k;
    \\        if ((pc.k & 3u) == 0u) {
    \\            device const float4* x4 = (device const float4*)x;
    \\            device const float4* wr4 = (device const float4*)wr;
    \\            for (uint kk = lane; kk < pc.k / 4u; kk += 32) acc += dot(x4[kk], wr4[kk]);
    \\        } else {
    \\            for (uint kk = lane; kk < pc.k; kk += 32) acc += x[kk] * wr[kk];
    \\        }
    \\    }
    \\    for (uint stride = 16; stride > 0; stride >>= 1) acc += simd_shuffle_down(acc, stride);
    \\    if (lane == 0 && row < pc.n) {
    \\        float v = acc + bias[row];
    \\        if ((pc.flags & 1u) != 0u) v = gelu_msl(v);
    \\        if ((pc.flags & 2u) != 0u) v += residual[row];
    \\        out[row] = v;
    \\    }
    \\}
    \\
    \\kernel void gemv_bf16_fused_gelu(
    \\    device const float* x [[buffer(0)]],
    \\    device const ushort* w [[buffer(1)]],
    \\    device float* out [[buffer(2)]],
    \\    constant GemvFusedParams& pc [[buffer(3)]],
    \\    device const float* bias [[buffer(4)]],
    \\    device const float* residual [[buffer(5)]],
    \\    uint tgid [[threadgroup_position_in_grid]],
    \\    uint lid [[thread_index_in_threadgroup]]
    \\) {
    \\    threadgroup float red[256];
    \\    uint lane = lid % 32;
    \\    uint warp = lid / 32;
    \\    uint row = tgid * 8 + warp;
    \\    float acc = 0.0f;
    \\    if (row < pc.n) {
    \\        device const ushort* wr = w + row * pc.k;
    \\        for (uint kk = lane; kk < pc.k; kk += 32) acc += x[kk] * bf16At(wr, kk);
    \\    }
    \\    for (uint stride = 16; stride > 0; stride >>= 1) acc += simd_shuffle_down(acc, stride);
    \\    if (lane == 0 && row < pc.n) {
    \\        float v = acc + bias[row];
    \\        if ((pc.flags & 1u) != 0u) v = gelu_msl(v);
    \\        if ((pc.flags & 2u) != 0u) v += residual[row];
    \\        out[row] = v;
    \\    }
    \\}
    \\
    \\kernel void gemv_f16_fused(
    \\    device const float* x [[buffer(0)]],
    \\    device const ushort* w [[buffer(1)]],
    \\    device float* out [[buffer(2)]],
    \\    constant GemvFusedParams& pc [[buffer(3)]],
    \\    device const float* bias [[buffer(4)]],
    \\    device const float* residual [[buffer(5)]],
    \\    uint tgid [[threadgroup_position_in_grid]],
    \\    uint lid [[thread_index_in_threadgroup]]
    \\) {
    \\    threadgroup float red[256];
    \\    uint lane = lid % 32;
    \\    uint warp = lid / 32;
    \\    uint row = tgid * 8 + warp;
    \\    float acc = 0.0f;
    \\    if (row < pc.n) {
    \\        device const ushort* wr = w + row * pc.k;
    \\        for (uint kk = lane; kk < pc.k; kk += 32) acc += x[kk] * f16At(wr, kk);
    \\    }
    \\    for (uint stride = 16; stride > 0; stride >>= 1) acc += simd_shuffle_down(acc, stride);
    \\    if (lane == 0 && row < pc.n) {
    \\        float v = acc + bias[row];
    \\        if ((pc.flags & 1u) != 0u) v = gelu_msl(v);
    \\        if ((pc.flags & 2u) != 0u) v += residual[row];
    \\        out[row] = v;
    \\    }
    \\}
    \\
    \\kernel void gemv3_f32(
    \\    device const float* x [[buffer(0)]],
    \\    device const float* wq [[buffer(1)]],
    \\    device const float* wk [[buffer(2)]],
    \\    device const float* wv [[buffer(3)]],
    \\    device float* qout [[buffer(4)]],
    \\    device float* kout [[buffer(5)]],
    \\    device float* vout [[buffer(6)]],
    \\    constant GemvParams& pc [[buffer(7)]],
    \\    device const float* bq [[buffer(8)]],
    \\    device const float* bk [[buffer(9)]],
    \\    device const float* bv [[buffer(10)]],
    \\    uint tgid [[threadgroup_position_in_grid]],
    \\    uint lid [[thread_index_in_threadgroup]]
    \\) {
    \\    threadgroup float red[256];
    \\    uint groups_per_part = (pc.n + 7u) / 8u;
    \\    uint part = tgid / groups_per_part;
    \\    uint local_group = tgid % groups_per_part;
    \\    uint lane = lid % 32;
    \\    uint warp = lid / 32;
    \\    uint row = local_group * 8 + warp;
    \\    device const float* w = wq;
    \\    device float* out = qout;
    \\    device const float* bias = bq;
    \\    if (part == 1) {
    \\        w = wk; out = kout; bias = bk;
    \\    } else if (part == 2) {
    \\        w = wv; out = vout; bias = bv;
    \\    }
    \\    float acc = 0.0f;
    \\    if (row < pc.n) {
    \\        device const float* wr = w + row * pc.k;
    \\        if ((pc.k & 3u) == 0u) {
    \\            device const float4* x4 = (device const float4*)x;
    \\            device const float4* wr4 = (device const float4*)wr;
    \\            for (uint kk = lane; kk < pc.k / 4u; kk += 32) acc += dot(x4[kk], wr4[kk]);
    \\        } else {
    \\            for (uint kk = lane; kk < pc.k; kk += 32) acc += x[kk] * wr[kk];
    \\        }
    \\    }
    \\    for (uint stride = 16; stride > 0; stride >>= 1) acc += simd_shuffle_down(acc, stride);
    \\    if (lane == 0 && row < pc.n) out[row] = acc + bias[row];
    \\}
    \\
    \\kernel void gemv3_f16(
    \\    device const float* x [[buffer(0)]],
    \\    device const ushort* wq [[buffer(1)]],
    \\    device const ushort* wk [[buffer(2)]],
    \\    device const ushort* wv [[buffer(3)]],
    \\    device float* qout [[buffer(4)]],
    \\    device float* kout [[buffer(5)]],
    \\    device float* vout [[buffer(6)]],
    \\    constant GemvParams& pc [[buffer(7)]],
    \\    device const float* bq [[buffer(8)]],
    \\    device const float* bk [[buffer(9)]],
    \\    device const float* bv [[buffer(10)]],
    \\    uint tgid [[threadgroup_position_in_grid]],
    \\    uint lid [[thread_index_in_threadgroup]]
    \\) {
    \\    threadgroup float red[256];
    \\    uint groups_per_part = (pc.n + 7u) / 8u;
    \\    uint part = tgid / groups_per_part;
    \\    uint local_group = tgid % groups_per_part;
    \\    uint lane = lid % 32;
    \\    uint warp = lid / 32;
    \\    uint row = local_group * 8 + warp;
    \\    device const ushort* w = wq;
    \\    device float* out = qout;
    \\    device const float* bias = bq;
    \\    if (part == 1) {
    \\        w = wk; out = kout; bias = bk;
    \\    } else if (part == 2) {
    \\        w = wv; out = vout; bias = bv;
    \\    }
    \\    float acc = 0.0f;
    \\    if (row < pc.n) {
    \\        device const ushort* wr = w + row * pc.k;
    \\        for (uint kk = lane; kk < pc.k; kk += 32) acc += x[kk] * f16At(wr, kk);
    \\    }
    \\    for (uint stride = 16; stride > 0; stride >>= 1) acc += simd_shuffle_down(acc, stride);
    \\    if (lane == 0 && row < pc.n) out[row] = acc + bias[row];
    \\}
    \\
    \\kernel void gemv3_bf16(
    \\    device const float* x [[buffer(0)]],
    \\    device const ushort* wq [[buffer(1)]],
    \\    device const ushort* wk [[buffer(2)]],
    \\    device const ushort* wv [[buffer(3)]],
    \\    device float* qout [[buffer(4)]],
    \\    device float* kout [[buffer(5)]],
    \\    device float* vout [[buffer(6)]],
    \\    constant GemvParams& pc [[buffer(7)]],
    \\    device const float* bq [[buffer(8)]],
    \\    device const float* bk [[buffer(9)]],
    \\    device const float* bv [[buffer(10)]],
    \\    uint tgid [[threadgroup_position_in_grid]],
    \\    uint lid [[thread_index_in_threadgroup]]
    \\) {
    \\    threadgroup float red[256];
    \\    uint groups_per_part = (pc.n + 7u) / 8u;
    \\    uint part = tgid / groups_per_part;
    \\    uint local_group = tgid % groups_per_part;
    \\    uint lane = lid % 32;
    \\    uint warp = lid / 32;
    \\    uint row = local_group * 8 + warp;
    \\    device const ushort* w = wq;
    \\    device float* out = qout;
    \\    device const float* bias = bq;
    \\    if (part == 1) {
    \\        w = wk; out = kout; bias = bk;
    \\    } else if (part == 2) {
    \\        w = wv; out = vout; bias = bv;
    \\    }
    \\    float acc = 0.0f;
    \\    if (row < pc.n) {
    \\        device const ushort* wr = w + row * pc.k;
    \\        for (uint kk = lane; kk < pc.k; kk += 32) acc += x[kk] * bf16At(wr, kk);
    \\    }
    \\    for (uint stride = 16; stride > 0; stride >>= 1) acc += simd_shuffle_down(acc, stride);
    \\    if (lane == 0 && row < pc.n) out[row] = acc + bias[row];
    \\}
    \\
    \\kernel void attn1_fused(
    \\    device const float* q [[buffer(0)]],
    \\    device const float* k [[buffer(1)]],
    \\    device const float* v [[buffer(2)]],
    \\    constant GraphParams& pc [[buffer(3)]],
    \\    device float* scores [[buffer(4)]],
    \\    device float* out [[buffer(5)]],
    \\    uint h [[threadgroup_position_in_grid]],
    \\    uint lid [[thread_index_in_threadgroup]]
    \\) {
    \\    threadgroup float red[256];
    \\    device float* sr = scores + h * pc.rows;
    \\    device const float* qr = q + h * pc.dh;
    \\    float local_max = -INFINITY;
    \\    for (uint key = lid; key < pc.rows; key += 256) {
    \\        device const float* kr = k + key * pc.cols + h * pc.dh;
    \\        float acc = 0.0f;
    \\        for (uint j = 0; j < pc.dh; j++) acc += qr[j] * kr[j];
    \\        acc *= pc.scale;
    \\        sr[key] = acc;
    \\        local_max = max(local_max, acc);
    \\    }
    \\    red[lid] = local_max;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for (uint stride = 128; stride > 0; stride >>= 1) {
    \\        if (lid < stride) red[lid] = max(red[lid], red[lid + stride]);
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    float mx = red[0];
    \\    float local_sum = 0.0f;
    \\    for (uint key = lid; key < pc.rows; key += 256) {
    \\        float e = exp(sr[key] - mx);
    \\        sr[key] = e;
    \\        local_sum += e;
    \\    }
    \\    red[lid] = local_sum;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for (uint stride = 128; stride > 0; stride >>= 1) {
    \\        if (lid < stride) red[lid] += red[lid + stride];
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    float inv_sum = 1.0f / red[0];
    \\    uint parts_per_dim = max(1u, 256u / pc.dh);
    \\    uint di = lid / parts_per_dim;
    \\    uint part = lid % parts_per_dim;
    \\    float acc = 0.0f;
    \\    if (di < pc.dh) {
    \\        for (uint key = part; key < pc.rows; key += parts_per_dim) acc += sr[key] * inv_sum * v[key * pc.cols + h * pc.dh + di];
    \\    }
    \\    red[lid] = acc;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (di < pc.dh && part == 0) {
    \\        float total = 0.0f;
    \\        for (uint j = 0; j < parts_per_dim; j++) total += red[di * parts_per_dim + j];
    \\        out[h * pc.dh + di] = total;
    \\    }
    \\}
    \\
    \\kernel void copy_vec(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]], device float* unused [[buffer(2)]], constant GraphParams& pc [[buffer(3)]], uint gid [[thread_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]) {
    \\    uint idx = tgid * 256 + gid;
    \\    if (idx < pc.rows * pc.cols) dst[idx] = src[idx];
    \\}
    \\
    \\kernel void attn1_scores(device const float* q [[buffer(0)]], device const float* k [[buffer(1)]], device float* scores [[buffer(2)]], constant GraphParams& pc [[buffer(3)]], uint gid [[thread_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]) {
    \\    uint idx = tgid * 256 + gid;
    \\    if (idx >= pc.heads * pc.rows) return;
    \\    uint h = idx / pc.rows;
    \\    uint key = idx % pc.rows;
    \\    device const float* qr = q + h * pc.dh;
    \\    device const float* kr = k + key * pc.cols + h * pc.dh;
    \\    float acc = 0.0f;
    \\    for (uint j = 0; j < pc.dh; j++) acc += qr[j] * kr[j];
    \\    scores[idx] = acc * pc.scale;
    \\}
    \\
    \\kernel void attn1_values(device const float* scores [[buffer(0)]], device const float* v [[buffer(1)]], device float* out [[buffer(2)]], constant GraphParams& pc [[buffer(3)]], uint gid [[thread_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]) {
    \\    uint idx = tgid * 256 + gid;
    \\    if (idx >= pc.cols) return;
    \\    uint h = idx / pc.dh;
    \\    uint di = idx % pc.dh;
    \\    device const float* sr = scores + h * pc.rows;
    \\    float acc = 0.0f;
    \\    for (uint key = 0; key < pc.rows; key++) acc += sr[key] * v[key * pc.cols + h * pc.dh + di];
    \\    out[idx] = acc;
    \\}
    \\
    \\kernel void add_bias(device float* x [[buffer(0)]], device const float* bias [[buffer(1)]], constant GraphParams& pc [[buffer(3)]], uint gid [[thread_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]) {
    \\    uint idx = tgid * 256 + gid;
    \\    if (idx < pc.rows * pc.cols) x[idx] += bias[idx % pc.cols];
    \\}
    \\
    \\kernel void add_inplace(device float* x [[buffer(0)]], device const float* y [[buffer(1)]], constant GraphParams& pc [[buffer(3)]], uint gid [[thread_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]) {
    \\    uint idx = tgid * 256 + gid;
    \\    if (idx < pc.rows * pc.cols) x[idx] += y[idx];
    \\}
    \\
    \\kernel void gelu_inplace(device float* x [[buffer(0)]], device const float* unused [[buffer(1)]], constant GraphParams& pc [[buffer(3)]], uint gid [[thread_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]) {
    \\    uint idx = tgid * 256 + gid;
    \\    if (idx >= pc.rows * pc.cols) return;
    \\    float v = x[idx];
    \\    float z = v * 0.7071067811865476f;
    \\    float ax = abs(z);
    \\    float t = 1.0f / (1.0f + 0.3275911f * ax);
    \\    float y = 1.061405429f * t + -1.453152027f;
    \\    y = y * t + 1.421413741f;
    \\    y = y * t + -0.284496736f;
    \\    y = y * t + 0.254829592f;
    \\    y = y * t;
    \\    float erf = sign(z) * (1.0f - y * exp(-ax * ax));
    \\    x[idx] = 0.5f * v * (1.0f + erf);
    \\}
    \\
    \\kernel void layer_norm_rows(device const float* inp [[buffer(0)]], device float* out [[buffer(1)]], device const float* weight [[buffer(2)]], constant GraphParams& pc [[buffer(3)]], device const float* bias [[buffer(4)]], uint row [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]]) {
    \\    threadgroup float red[256];
    \\    device const float* src = inp + row * pc.cols;
    \\    device float* dst = out + row * pc.cols;
    \\    float sum = 0.0f;
    \\    for (uint i = lid; i < pc.cols; i += 256) sum += src[i];
    \\    red[lid] = sum;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for (uint stride = 128; stride > 0; stride >>= 1) {
    \\        if (lid < stride) red[lid] += red[lid + stride];
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    float mean = red[0] / float(pc.cols);
    \\    float vs = 0.0f;
    \\    for (uint i = lid; i < pc.cols; i += 256) {
    \\        float d = src[i] - mean;
    \\        vs += d * d;
    \\    }
    \\    red[lid] = vs;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for (uint stride = 128; stride > 0; stride >>= 1) {
    \\        if (lid < stride) red[lid] += red[lid + stride];
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    float inv = rsqrt(red[0] / float(pc.cols) + pc.eps);
    \\    for (uint i = lid; i < pc.cols; i += 256) {
    \\        float bv = (bias != nullptr) ? bias[i] : 0.0f;
    \\        dst[i] = (src[i] - mean) * inv * weight[i] + bv;
    \\    }
    \\}
    \\
    \\kernel void attn_scores(device const float* q [[buffer(0)]], device const float* k [[buffer(1)]], device float* scores [[buffer(2)]], constant GraphParams& pc [[buffer(3)]], uint gid [[thread_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]) {
    \\    uint idx = tgid * 256 + gid;
    \\    uint tt = pc.rows * pc.rows;
    \\    if (idx >= pc.heads * tt) return;
    \\    uint h = idx / tt;
    \\    uint rem = idx % tt;
    \\    uint qi = rem / pc.rows;
    \\    uint kj = rem % pc.rows;
    \\    device const float* qr = q + qi * pc.cols + h * pc.dh;
    \\    device const float* kr = k + kj * pc.cols + h * pc.dh;
    \\    float acc = 0.0f;
    \\    for (uint j = 0; j < pc.dh; j++) acc += qr[j] * kr[j];
    \\    scores[idx] = acc * pc.scale;
    \\}
    \\
    \\kernel void softmax_rows(device float* x [[buffer(0)]], device const float* unused [[buffer(1)]], constant GraphParams& pc [[buffer(3)]], uint lid [[thread_index_in_threadgroup]], uint row [[threadgroup_position_in_grid]]) {
    \\    if (lid != 0) return;
    \\    device float* r = x + row * pc.cols;
    \\    float mx = r[0];
    \\    for (uint i = 1; i < pc.cols; i++) mx = max(mx, r[i]);
    \\    float sum = 0.0f;
    \\    for (uint i = 0; i < pc.cols; i++) {
    \\        r[i] = exp(r[i] - mx);
    \\        sum += r[i];
    \\    }
    \\    float inv = 1.0f / sum;
    \\    for (uint i = 0; i < pc.cols; i++) r[i] *= inv;
    \\}
    \\
    \\kernel void attn_values(device const float* scores [[buffer(0)]], device const float* v [[buffer(1)]], device float* out [[buffer(2)]], constant GraphParams& pc [[buffer(3)]], uint gid [[thread_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]) {
    \\    uint idx = tgid * 256 + gid;
    \\    if (idx >= pc.rows * pc.cols) return;
    \\    uint row = idx / pc.cols;
    \\    uint col = idx % pc.cols;
    \\    uint h = col / pc.dh;
    \\    uint di = col % pc.dh;
    \\    device const float* sr = scores + (h * pc.rows + row) * pc.rows;
    \\    float acc = 0.0f;
    \\    for (uint kj = 0; kj < pc.rows; kj++) acc += sr[kj] * v[kj * pc.cols + h * pc.dh + di];
    \\    out[idx] = acc;
    \\}
    \\
    \\struct RopeParams { uint rows; uint cols; uint heads; uint dh; uint rot_dim; uint pos_offset; };
    \\
    \\kernel void unpack_qkv(
    \\    device const float* qkv [[buffer(0)]],
    \\    device float* q [[buffer(1)]],
    \\    device float* k [[buffer(2)]],
    \\    device float* v [[buffer(3)]],
    \\    constant GraphParams& pc [[buffer(4)]],
    \\    uint gid [[thread_index_in_threadgroup]],
    \\    uint tgid [[threadgroup_position_in_grid]]
    \\) {
    \\    uint idx = tgid * 256 + gid;
    \\    if (idx >= pc.rows * pc.cols) return;
    \\    uint row = idx / pc.cols;
    \\    uint col = idx % pc.cols;
    \\    q[idx] = qkv[row * pc.cols * 3u + col];
    \\    k[idx] = qkv[row * pc.cols * 3u + pc.cols + col];
    \\    v[idx] = qkv[row * pc.cols * 3u + pc.cols * 2u + col];
    \\}
    \\
    \\kernel void rope_interleaved(
    \\    device float* x [[buffer(0)]],
    \\    device const float* cos_table [[buffer(1)]],
    \\    device const float* sin_table [[buffer(2)]],
    \\    constant RopeParams& pc [[buffer(3)]],
    \\    uint gid [[thread_index_in_threadgroup]],
    \\    uint tgid [[threadgroup_position_in_grid]]
    \\) {
    \\    uint half_rot = pc.rot_dim / 2u;
    \\    uint idx = tgid * 256 + gid;
    \\    if (half_rot == 0u || idx >= pc.rows * pc.heads * half_rot) return;
    \\    uint row = idx / (pc.heads * half_rot);
    \\    uint rem = idx % (pc.heads * half_rot);
    \\    uint h = rem / half_rot;
    \\    uint i = rem % half_rot;
    \\    uint pos = row + pc.pos_offset;
    \\    float c = cos_table[pos * half_rot + i];
    \\    float sn = sin_table[pos * half_rot + i];
    \\    uint base = row * pc.cols + h * pc.dh + i * 2u;
    \\    float a = x[base];
    \\    float b = x[base + 1u];
    \\    x[base] = a * c - b * sn;
    \\    x[base + 1u] = a * sn + b * c;
    \\}
    \\
    \\kernel void silu_gate_inplace(device float* x [[buffer(0)]], device const float* unused [[buffer(1)]], constant GraphParams& pc [[buffer(3)]], uint gid [[thread_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]) {
    \\    uint idx = tgid * 256 + gid;
    \\    if (idx >= pc.rows * pc.cols) return;
    \\    uint row = idx / pc.cols;
    \\    uint col = idx % pc.cols;
    \\    uint base = row * pc.cols * 2u;
    \\    float gate = x[base + pc.cols + col];
    \\    x[base + col] = x[base + col] * (gate / (1.0f + exp(-gate)));
    \\}
    \\
    \\kernel void rms_norm_rows(device const float* inp [[buffer(0)]], device float* out [[buffer(1)]], device const float* weight [[buffer(2)]], constant GraphParams& pc [[buffer(3)]], device const float* unused_bias [[buffer(4)]], uint row [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]]) {
    \\    threadgroup float red[256];
    \\    device const float* src = inp + row * pc.cols;
    \\    device float* dst = out + row * pc.cols;
    \\    float ss = 0.0f;
    \\    for (uint i = lid; i < pc.cols; i += 256) {
    \\        float v = src[i];
    \\        ss += v * v;
    \\    }
    \\    red[lid] = ss;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for (uint stride = 128; stride > 0; stride >>= 1) {
    \\        if (lid < stride) red[lid] += red[lid + stride];
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    float inv = rsqrt(red[0] / float(pc.cols) + pc.eps);
    \\    for (uint i = lid; i < pc.cols; i += 256) dst[i] = src[i] * inv * weight[i];
    \\}
    \\
    \\kernel void rope_neox(
    \\    device float* x [[buffer(0)]],
    \\    device const float* cos_table [[buffer(1)]],
    \\    device const float* sin_table [[buffer(2)]],
    \\    constant RopeParams& pc [[buffer(3)]],
    \\    uint gid [[thread_index_in_threadgroup]],
    \\    uint tgid [[threadgroup_position_in_grid]]
    \\) {
    \\    uint half_rot = pc.rot_dim / 2u;
    \\    uint idx = tgid * 256 + gid;
    \\    if (half_rot == 0u || idx >= pc.rows * pc.heads * half_rot) return;
    \\    uint row = idx / (pc.heads * half_rot);
    \\    uint rem = idx % (pc.heads * half_rot);
    \\    uint h = rem / half_rot;
    \\    uint i = rem % half_rot;
    \\    uint pos = row + pc.pos_offset;
    \\    float c = cos_table[pos * half_rot + i];
    \\    float sn = sin_table[pos * half_rot + i];
    \\    uint base = row * pc.cols + h * pc.dh + i;
    \\    float a = x[base];
    \\    float b = x[base + half_rot];
    \\    x[base] = a * c - b * sn;
    \\    x[base + half_rot] = a * sn + b * c;
    \\}
    \\
    \\kernel void swiglu_mul(device const float* gate [[buffer(0)]], device const float* up [[buffer(1)]], device float* out [[buffer(2)]], constant GraphParams& pc [[buffer(3)]], uint gid [[thread_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]) {
    \\    uint idx = tgid * 256 + gid;
    \\    if (idx >= pc.rows * pc.cols) return;
    \\    float g = gate[idx];
    \\    out[idx] = (g / (1.0f + exp(-g))) * up[idx];
    \\}
    \\
    \\kernel void gemv_bf16_fused(
    \\    device const float* x [[buffer(0)]],
    \\    device const ushort* w [[buffer(1)]],
    \\    device float* out [[buffer(2)]],
    \\    constant GemvFusedParams& pc [[buffer(3)]],
    \\    device const float* bias [[buffer(4)]],
    \\    device const float* residual [[buffer(5)]],
    \\    uint tgid [[threadgroup_position_in_grid]],
    \\    uint lid [[thread_index_in_threadgroup]]
    \\) {
    \\    uint lane = lid % 32;
    \\    uint warp = lid / 32;
    \\    uint row = tgid * 8 + warp;
    \\    float acc = 0.0f;
    \\    if (row < pc.n) {
    \\        device const ushort* wr = w + row * pc.k;
    \\        if ((pc.k & 1u) == 0u) {
    \\            device const uint* wr32 = (device const uint*)wr;
    \\            for (uint kk = lane * 2u; kk < pc.k; kk += 64u) {
    \\                uint pair = wr32[kk / 2u];
    \\                acc += x[kk] * as_type<float>((pair & 0xffffu) << 16);
    \\                acc += x[kk + 1u] * as_type<float>((pair >> 16) << 16);
    \\            }
    \\        } else {
    \\            for (uint kk = lane; kk < pc.k; kk += 32) acc += x[kk] * bf16At(wr, kk);
    \\        }
    \\    }
    \\    for (uint stride = 16; stride > 0; stride >>= 1) acc += simd_shuffle_down(acc, stride);
    \\    if (lane == 0 && row < pc.n) {
    \\        float v = acc + bias[row];
    \\        if ((pc.flags & 2u) != 0u) v += residual[row];
    \\        out[row] = v;
    \\    }
    \\}
    \\
    \\kernel void attn1_gqa_fused(
    \\    device const float* q [[buffer(0)]],
    \\    device const float* k [[buffer(1)]],
    \\    device const float* v [[buffer(2)]],
    \\    constant GraphParams& pc [[buffer(3)]],
    \\    device float* scores [[buffer(4)]],
    \\    device float* out [[buffer(5)]],
    \\    uint h [[threadgroup_position_in_grid]],
    \\    uint lid [[thread_index_in_threadgroup]]
    \\) {
    \\    threadgroup float red[256];
    \\    uint kv_heads = pc.cols / pc.dh;
    \\    uint q_per_kv = pc.heads / kv_heads;
    \\    uint kh = h / q_per_kv;
    \\    device float* sr = scores + h * pc.rows;
    \\    device const float* qr = q + h * pc.dh;
    \\    float local_max = -INFINITY;
    \\    for (uint key = lid; key < pc.rows; key += 256) {
    \\        device const float* kr = k + key * pc.cols + kh * pc.dh;
    \\        float acc = 0.0f;
    \\        for (uint j = 0; j < pc.dh; j++) acc += qr[j] * kr[j];
    \\        acc *= pc.scale;
    \\        sr[key] = acc;
    \\        local_max = max(local_max, acc);
    \\    }
    \\    red[lid] = local_max;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for (uint stride = 128; stride > 0; stride >>= 1) {
    \\        if (lid < stride) red[lid] = max(red[lid], red[lid + stride]);
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    float mx = red[0];
    \\    float local_sum = 0.0f;
    \\    for (uint key = lid; key < pc.rows; key += 256) {
    \\        float e = exp(sr[key] - mx);
    \\        sr[key] = e;
    \\        local_sum += e;
    \\    }
    \\    red[lid] = local_sum;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for (uint stride = 128; stride > 0; stride >>= 1) {
    \\        if (lid < stride) red[lid] += red[lid + stride];
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    float inv_sum = 1.0f / red[0];
    \\    uint parts_per_dim = max(1u, 256u / pc.dh);
    \\    uint di = lid / parts_per_dim;
    \\    uint part = lid % parts_per_dim;
    \\    float acc = 0.0f;
    \\    if (di < pc.dh) {
    \\        for (uint key = part; key < pc.rows; key += parts_per_dim) acc += sr[key] * inv_sum * v[key * pc.cols + kh * pc.dh + di];
    \\    }
    \\    red[lid] = acc;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (di < pc.dh && part == 0) {
    \\        float total = 0.0f;
    \\        for (uint j = 0; j < parts_per_dim; j++) total += red[di * parts_per_dim + j];
    \\        out[h * pc.dh + di] = total;
    \\    }
    \\}
    \\
    \\kernel void gemv_qkv_bf16(
    \\    device const float* x [[buffer(0)]],
    \\    device const ushort* wq [[buffer(1)]],
    \\    device const ushort* wk [[buffer(2)]],
    \\    device const ushort* wv [[buffer(3)]],
    \\    device float* qout [[buffer(4)]],
    \\    device float* kout [[buffer(5)]],
    \\    device float* vout [[buffer(6)]],
    \\    constant QkvGemvParams& pc [[buffer(7)]],
    \\    uint tgid [[threadgroup_position_in_grid]],
    \\    uint lid [[thread_index_in_threadgroup]]
    \\) {
    \\    uint lane = lid % 32;
    \\    uint warp = lid / 32;
    \\    uint gq = (pc.qn + 7u) / 8u;
    \\    uint gk = (pc.kn + 7u) / 8u;
    \\    device const ushort* w = wq;
    \\    device float* out = qout;
    \\    uint n = pc.qn;
    \\    uint local_group = tgid;
    \\    if (tgid >= gq + gk) {
    \\        w = wv; out = vout; n = pc.vn; local_group = tgid - gq - gk;
    \\    } else if (tgid >= gq) {
    \\        w = wk; out = kout; n = pc.kn; local_group = tgid - gq;
    \\    }
    \\    uint row = local_group * 8 + warp;
    \\    float acc = 0.0f;
    \\    if (row < n) {
    \\        device const ushort* wr = w + row * pc.k;
    \\        if ((pc.k & 1u) == 0u) {
    \\            device const uint* wr32 = (device const uint*)wr;
    \\            for (uint kk = lane * 2u; kk < pc.k; kk += 64u) {
    \\                uint pair = wr32[kk / 2u];
    \\                acc += x[kk] * as_type<float>((pair & 0xffffu) << 16);
    \\                acc += x[kk + 1u] * as_type<float>((pair >> 16) << 16);
    \\            }
    \\        } else {
    \\            for (uint kk = lane; kk < pc.k; kk += 32) acc += x[kk] * bf16At(wr, kk);
    \\        }
    \\    }
    \\    for (uint stride = 16; stride > 0; stride >>= 1) acc += simd_shuffle_down(acc, stride);
    \\    if (lane == 0 && row < n) out[row] = acc;
    \\}
    \\
    \\kernel void gemv_qkv_f16(
    \\    device const float* x [[buffer(0)]],
    \\    device const ushort* wq [[buffer(1)]],
    \\    device const ushort* wk [[buffer(2)]],
    \\    device const ushort* wv [[buffer(3)]],
    \\    device float* qout [[buffer(4)]],
    \\    device float* kout [[buffer(5)]],
    \\    device float* vout [[buffer(6)]],
    \\    constant QkvGemvParams& pc [[buffer(7)]],
    \\    uint tgid [[threadgroup_position_in_grid]],
    \\    uint lid [[thread_index_in_threadgroup]]
    \\) {
    \\    uint lane = lid % 32;
    \\    uint warp = lid / 32;
    \\    uint gq = (pc.qn + 7u) / 8u;
    \\    uint gk = (pc.kn + 7u) / 8u;
    \\    device const ushort* w = wq;
    \\    device float* out = qout;
    \\    uint n = pc.qn;
    \\    uint local_group = tgid;
    \\    if (tgid >= gq + gk) {
    \\        w = wv; out = vout; n = pc.vn; local_group = tgid - gq - gk;
    \\    } else if (tgid >= gq) {
    \\        w = wk; out = kout; n = pc.kn; local_group = tgid - gq;
    \\    }
    \\    uint row = local_group * 8 + warp;
    \\    float acc = 0.0f;
    \\    if (row < n) {
    \\        device const ushort* wr = w + row * pc.k;
    \\        for (uint kk = lane; kk < pc.k; kk += 32) acc += x[kk] * f16At(wr, kk);
    \\    }
    \\    for (uint stride = 16; stride > 0; stride >>= 1) acc += simd_shuffle_down(acc, stride);
    \\    if (lane == 0 && row < n) out[row] = acc;
    \\}
    \\
    \\kernel void gemv_qkv_f32(
    \\    device const float* x [[buffer(0)]],
    \\    device const float* wq [[buffer(1)]],
    \\    device const float* wk [[buffer(2)]],
    \\    device const float* wv [[buffer(3)]],
    \\    device float* qout [[buffer(4)]],
    \\    device float* kout [[buffer(5)]],
    \\    device float* vout [[buffer(6)]],
    \\    constant QkvGemvParams& pc [[buffer(7)]],
    \\    uint tgid [[threadgroup_position_in_grid]],
    \\    uint lid [[thread_index_in_threadgroup]]
    \\) {
    \\    uint lane = lid % 32;
    \\    uint warp = lid / 32;
    \\    uint gq = (pc.qn + 7u) / 8u;
    \\    uint gk = (pc.kn + 7u) / 8u;
    \\    device const float* w = wq;
    \\    device float* out = qout;
    \\    uint n = pc.qn;
    \\    uint local_group = tgid;
    \\    if (tgid >= gq + gk) {
    \\        w = wv; out = vout; n = pc.vn; local_group = tgid - gq - gk;
    \\    } else if (tgid >= gq) {
    \\        w = wk; out = kout; n = pc.kn; local_group = tgid - gq;
    \\    }
    \\    uint row = local_group * 8 + warp;
    \\    float acc = 0.0f;
    \\    if (row < n) {
    \\        device const float* wr = w + row * pc.k;
    \\        for (uint kk = lane; kk < pc.k; kk += 32) acc += x[kk] * wr[kk];
    \\    }
    \\    for (uint stride = 16; stride > 0; stride >>= 1) acc += simd_shuffle_down(acc, stride);
    \\    if (lane == 0 && row < n) out[row] = acc;
    \\}
    \\
    \\kernel void gemv2_bf16(
    \\    device const float* x [[buffer(0)]],
    \\    device const ushort* wa [[buffer(1)]],
    \\    device const ushort* wb [[buffer(2)]],
    \\    device float* outa [[buffer(3)]],
    \\    device float* outb [[buffer(4)]],
    \\    constant GemvParams& pc [[buffer(5)]],
    \\    uint tgid [[threadgroup_position_in_grid]],
    \\    uint lid [[thread_index_in_threadgroup]]
    \\) {
    \\    uint lane = lid % 32;
    \\    uint warp = lid / 32;
    \\    uint groups = (pc.n + 7u) / 8u;
    \\    uint part = tgid / groups;
    \\    uint local_group = tgid - part * groups;
    \\    device const ushort* w = part == 0 ? wa : wb;
    \\    device float* out = part == 0 ? outa : outb;
    \\    uint row = local_group * 8 + warp;
    \\    float acc = 0.0f;
    \\    if (row < pc.n) {
    \\        device const ushort* wr = w + row * pc.k;
    \\        if ((pc.k & 1u) == 0u) {
    \\            device const uint* wr32 = (device const uint*)wr;
    \\            for (uint kk = lane * 2u; kk < pc.k; kk += 64u) {
    \\                uint pair = wr32[kk / 2u];
    \\                acc += x[kk] * as_type<float>((pair & 0xffffu) << 16);
    \\                acc += x[kk + 1u] * as_type<float>((pair >> 16) << 16);
    \\            }
    \\        } else {
    \\            for (uint kk = lane; kk < pc.k; kk += 32) acc += x[kk] * bf16At(wr, kk);
    \\        }
    \\    }
    \\    for (uint stride = 16; stride > 0; stride >>= 1) acc += simd_shuffle_down(acc, stride);
    \\    if (lane == 0 && row < pc.n) out[row] = acc;
    \\}
    \\
    \\kernel void gemv2_f16(
    \\    device const float* x [[buffer(0)]],
    \\    device const ushort* wa [[buffer(1)]],
    \\    device const ushort* wb [[buffer(2)]],
    \\    device float* outa [[buffer(3)]],
    \\    device float* outb [[buffer(4)]],
    \\    constant GemvParams& pc [[buffer(5)]],
    \\    uint tgid [[threadgroup_position_in_grid]],
    \\    uint lid [[thread_index_in_threadgroup]]
    \\) {
    \\    uint lane = lid % 32;
    \\    uint warp = lid / 32;
    \\    uint groups = (pc.n + 7u) / 8u;
    \\    uint part = tgid / groups;
    \\    uint local_group = tgid - part * groups;
    \\    device const ushort* w = part == 0 ? wa : wb;
    \\    device float* out = part == 0 ? outa : outb;
    \\    uint row = local_group * 8 + warp;
    \\    float acc = 0.0f;
    \\    if (row < pc.n) {
    \\        device const ushort* wr = w + row * pc.k;
    \\        for (uint kk = lane; kk < pc.k; kk += 32) acc += x[kk] * f16At(wr, kk);
    \\    }
    \\    for (uint stride = 16; stride > 0; stride >>= 1) acc += simd_shuffle_down(acc, stride);
    \\    if (lane == 0 && row < pc.n) out[row] = acc;
    \\}
    \\
    \\kernel void gemv2_f32(
    \\    device const float* x [[buffer(0)]],
    \\    device const float* wa [[buffer(1)]],
    \\    device const float* wb [[buffer(2)]],
    \\    device float* outa [[buffer(3)]],
    \\    device float* outb [[buffer(4)]],
    \\    constant GemvParams& pc [[buffer(5)]],
    \\    uint tgid [[threadgroup_position_in_grid]],
    \\    uint lid [[thread_index_in_threadgroup]]
    \\) {
    \\    uint lane = lid % 32;
    \\    uint warp = lid / 32;
    \\    uint groups = (pc.n + 7u) / 8u;
    \\    uint part = tgid / groups;
    \\    uint local_group = tgid - part * groups;
    \\    device const float* w = part == 0 ? wa : wb;
    \\    device float* out = part == 0 ? outa : outb;
    \\    uint row = local_group * 8 + warp;
    \\    float acc = 0.0f;
    \\    if (row < pc.n) {
    \\        device const float* wr = w + row * pc.k;
    \\        for (uint kk = lane; kk < pc.k; kk += 32) acc += x[kk] * wr[kk];
    \\    }
    \\    for (uint stride = 16; stride > 0; stride >>= 1) acc += simd_shuffle_down(acc, stride);
    \\    if (lane == 0 && row < pc.n) out[row] = acc;
    \\}
    \\
    \\kernel void qk_rms_rope_neox(
    \\    device float* q [[buffer(0)]],
    \\    device float* k [[buffer(1)]],
    \\    device const float* qnorm [[buffer(2)]],
    \\    device const float* knorm [[buffer(3)]],
    \\    device const float* cos_table [[buffer(4)]],
    \\    device const float* sin_table [[buffer(5)]],
    \\    constant QkRopeParams& pc [[buffer(6)]],
    \\    uint part [[threadgroup_position_in_grid]],
    \\    uint lid [[thread_index_in_threadgroup]]
    \\) {
    \\    threadgroup float red[256];
    \\    bool is_q = part < pc.q_heads;
    \\    uint h = is_q ? part : part - pc.q_heads;
    \\    device float* x = is_q ? q + h * pc.dh : k + h * pc.dh;
    \\    device const float* weight = is_q ? qnorm : knorm;
    \\    float ss = 0.0f;
    \\    for (uint i = lid; i < pc.dh; i += 256) {
    \\        float v = x[i];
    \\        ss += v * v;
    \\    }
    \\    red[lid] = ss;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for (uint stride = 128; stride > 0; stride >>= 1) {
    \\        if (lid < stride) red[lid] += red[lid + stride];
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    float inv = rsqrt(red[0] / float(pc.dh) + pc.eps);
    \\    uint half_dim = pc.dh / 2u;
    \\    if (lid < half_dim) {
    \\        uint i = lid;
    \\        float a = x[i] * inv * weight[i];
    \\        float b = x[i + half_dim] * inv * weight[i + half_dim];
    \\        float c = cos_table[pc.pos * half_dim + i];
    \\        float sn = sin_table[pc.pos * half_dim + i];
    \\        x[i] = a * c - b * sn;
    \\        x[i + half_dim] = a * sn + b * c;
    \\    }
    \\}
    \\
    \\kernel void attn_prefill_gqa(
    \\    device const float* q [[buffer(0)]],
    \\    device const float* k [[buffer(1)]],
    \\    device const float* v [[buffer(2)]],
    \\    constant GraphParams& pc [[buffer(3)]],
    \\    device float* scores [[buffer(4)]],
    \\    device float* out [[buffer(5)]],
    \\    uint2 tgid [[threadgroup_position_in_grid]],
    \\    uint lid [[thread_index_in_threadgroup]]
    \\) {
    \\    threadgroup float red[256];
    \\    uint t = tgid.x;
    \\    uint h = tgid.y;
    \\    uint seq = pc.rows;
    \\    uint allowed = t + 1u;
    \\    uint kv_heads = pc.cols / pc.dh;
    \\    uint q_per_kv = pc.heads / kv_heads;
    \\    uint kh = h / q_per_kv;
    \\    device float* sr = scores + (h * seq + t) * seq;
    \\    device const float* qr = q + t * pc.heads * pc.dh + h * pc.dh;
    \\    float local_max = -INFINITY;
    \\    for (uint key = lid; key < allowed; key += 256) {
    \\        device const float* kr = k + key * pc.cols + kh * pc.dh;
    \\        float acc = 0.0f;
    \\        for (uint j = 0; j < pc.dh; j++) acc += qr[j] * kr[j];
    \\        acc *= pc.scale;
    \\        sr[key] = acc;
    \\        local_max = max(local_max, acc);
    \\    }
    \\    red[lid] = local_max;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for (uint stride = 128; stride > 0; stride >>= 1) {
    \\        if (lid < stride) red[lid] = max(red[lid], red[lid + stride]);
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    float mx = red[0];
    \\    float local_sum = 0.0f;
    \\    for (uint key = lid; key < allowed; key += 256) {
    \\        float e = exp(sr[key] - mx);
    \\        sr[key] = e;
    \\        local_sum += e;
    \\    }
    \\    red[lid] = local_sum;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for (uint stride = 128; stride > 0; stride >>= 1) {
    \\        if (lid < stride) red[lid] += red[lid + stride];
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    float inv_sum = 1.0f / red[0];
    \\    uint parts_per_dim = max(1u, 256u / pc.dh);
    \\    uint di = lid / parts_per_dim;
    \\    uint part = lid % parts_per_dim;
    \\    float acc = 0.0f;
    \\    if (di < pc.dh) {
    \\        for (uint key = part; key < allowed; key += parts_per_dim) acc += sr[key] * inv_sum * v[key * pc.cols + kh * pc.dh + di];
    \\    }
    \\    red[lid] = acc;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (di < pc.dh && part == 0) {
    \\        float total = 0.0f;
    \\        for (uint j = 0; j < parts_per_dim; j++) total += red[di * parts_per_dim + j];
    \\        out[t * pc.heads * pc.dh + h * pc.dh + di] = total;
    \\    }
    \\}
    \\kernel void attn_full_gqa(
    \\    device const float* q [[buffer(0)]],
    \\    device const float* k [[buffer(1)]],
    \\    device const float* v [[buffer(2)]],
    \\    constant GraphParams& pc [[buffer(3)]],
    \\    device float* scores [[buffer(4)]],
    \\    device float* out [[buffer(5)]],
    \\    uint2 tgid [[threadgroup_position_in_grid]],
    \\    uint lid [[thread_index_in_threadgroup]]
    \\) {
    \\    threadgroup float red[256];
    \\    uint t = tgid.x;
    \\    uint h = tgid.y;
    \\    uint seq = pc.rows;
    \\    uint allowed = seq;
    \\    uint kv_heads = pc.cols / pc.dh;
    \\    uint q_per_kv = pc.heads / kv_heads;
    \\    uint kh = h / q_per_kv;
    \\    device float* sr = scores + (h * seq + t) * seq;
    \\    device const float* qr = q + t * pc.heads * pc.dh + h * pc.dh;
    \\    float local_max = -INFINITY;
    \\    for (uint key = lid; key < allowed; key += 256) {
    \\        device const float* kr = k + key * pc.cols + kh * pc.dh;
    \\        float acc = 0.0f;
    \\        for (uint j = 0; j < pc.dh; j++) acc += qr[j] * kr[j];
    \\        acc *= pc.scale;
    \\        sr[key] = acc;
    \\        local_max = max(local_max, acc);
    \\    }
    \\    red[lid] = local_max;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for (uint stride = 128; stride > 0; stride >>= 1) {
    \\        if (lid < stride) red[lid] = max(red[lid], red[lid + stride]);
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    float mx = red[0];
    \\    float local_sum = 0.0f;
    \\    for (uint key = lid; key < allowed; key += 256) {
    \\        float e = exp(sr[key] - mx);
    \\        sr[key] = e;
    \\        local_sum += e;
    \\    }
    \\    red[lid] = local_sum;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for (uint stride = 128; stride > 0; stride >>= 1) {
    \\        if (lid < stride) red[lid] += red[lid + stride];
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    float inv_sum = 1.0f / red[0];
    \\    uint parts_per_dim = max(1u, 256u / pc.dh);
    \\    uint di = lid / parts_per_dim;
    \\    uint part = lid % parts_per_dim;
    \\    float acc = 0.0f;
    \\    if (di < pc.dh) {
    \\        for (uint key = part; key < allowed; key += parts_per_dim) acc += sr[key] * inv_sum * v[key * pc.cols + kh * pc.dh + di];
    \\    }
    \\    red[lid] = acc;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (di < pc.dh && part == 0) {
    \\        float total = 0.0f;
    \\        for (uint j = 0; j < parts_per_dim; j++) total += red[di * parts_per_dim + j];
    \\        out[t * pc.heads * pc.dh + h * pc.dh + di] = total;
    \\    }
    \\}
    \\
    \\kernel void attn_full_gqa_tiled(
    \\    device const float* q [[buffer(0)]],
    \\    device const float* k [[buffer(1)]],
    \\    device const float* v [[buffer(2)]],
    \\    constant TiledAttnParams& pc [[buffer(3)]],
    \\    device float* scores [[buffer(4)]],
    \\    device float* out [[buffer(5)]],
    \\    uint2 tgid [[threadgroup_position_in_grid]],
    \\    uint lid [[thread_index_in_threadgroup]]
    \\) {
    \\    threadgroup float red[256];
    \\    uint tl = tgid.x;
    \\    uint h = tgid.y;
    \\    uint seq = pc.seq;
    \\    uint allowed = seq;
    \\    uint kv_heads = pc.cols / pc.dh;
    \\    uint q_per_kv = pc.heads / kv_heads;
    \\    uint kh = h / q_per_kv;
    \\    device float* sr = scores + (h * pc.block + tl) * seq;
    \\    device const float* qr = q + tl * pc.heads * pc.dh + h * pc.dh;
    \\    float local_max = -INFINITY;
    \\    for (uint key = lid; key < allowed; key += 256) {
    \\        device const float* kr = k + key * pc.cols + kh * pc.dh;
    \\        float acc = 0.0f;
    \\        for (uint j = 0; j < pc.dh; j++) acc += qr[j] * kr[j];
    \\        acc *= pc.scale;
    \\        sr[key] = acc;
    \\        local_max = max(local_max, acc);
    \\    }
    \\    red[lid] = local_max;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for (uint stride = 128; stride > 0; stride >>= 1) {
    \\        if (lid < stride) red[lid] = max(red[lid], red[lid + stride]);
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    float mx = red[0];
    \\    float local_sum = 0.0f;
    \\    for (uint key = lid; key < allowed; key += 256) {
    \\        float e = exp(sr[key] - mx);
    \\        sr[key] = e;
    \\        local_sum += e;
    \\    }
    \\    red[lid] = local_sum;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for (uint stride = 128; stride > 0; stride >>= 1) {
    \\        if (lid < stride) red[lid] += red[lid + stride];
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    float inv_sum = 1.0f / red[0];
    \\    uint parts_per_dim = max(1u, 256u / pc.dh);
    \\    uint di = lid / parts_per_dim;
    \\    uint part = lid % parts_per_dim;
    \\    float acc = 0.0f;
    \\    if (di < pc.dh) {
    \\        for (uint key = part; key < allowed; key += parts_per_dim) acc += sr[key] * inv_sum * v[key * pc.cols + kh * pc.dh + di];
    \\    }
    \\    red[lid] = acc;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (di < pc.dh && part == 0) {
    \\        float total = 0.0f;
    \\        for (uint j = 0; j < parts_per_dim; j++) total += red[di * parts_per_dim + j];
    \\        out[tl * pc.heads * pc.dh + h * pc.dh + di] = total;
    \\    }
    \\}
    \\
    \\kernel void attn_rel_chunk(
    \\    device const float* q [[buffer(0)]],
    \\    device const float* k [[buffer(1)]],
    \\    device const float* v [[buffer(2)]],
    \\    constant RelAttnParams& pc [[buffer(3)]],
    \\    device float* scores [[buffer(4)]],
    \\    device float* out [[buffer(5)]],
    \\    device const float* relk [[buffer(6)]],
    \\    device const float* bias_u [[buffer(7)]],
    \\    device const float* bias_v [[buffer(8)]],
    \\    uint2 tgid [[threadgroup_position_in_grid]],
    \\    uint lid [[thread_index_in_threadgroup]]
    \\) {
    \\    threadgroup float red[256];
    \\    uint tl = tgid.x;
    \\    uint t = pc.q_start + tl;
    \\    uint h = tgid.y;
    \\    uint seq = pc.seq;
    \\    uint chunk_q = t / pc.chunk;
    \\    uint klo = (chunk_q >= pc.left_chunks) ? (chunk_q - pc.left_chunks) * pc.chunk : 0u;
    \\    uint khi = min(chunk_q * pc.chunk + pc.chunk - 1u, seq - 1u);
    \\    uint nk = khi - klo + 1u;
    \\    device float* sr = scores + (h * pc.block + tl) * seq;
    \\    device const float* qr = q + tl * pc.d + h * pc.dh;
    \\    float local_max = -INFINITY;
    \\    for (uint ki = lid; ki < nk; ki += 256) {
    \\        uint key = klo + ki;
    \\        device const float* kr = k + key * pc.d + h * pc.dh;
    \\        int rel_signed = int(key) - int(t) + int(seq) - 1;
    \\        device const float* rr = relk + uint(rel_signed) * pc.d + h * pc.dh;
    \\        float acc_ac = 0.0f;
    \\        float acc_bd = 0.0f;
    \\        for (uint j = 0; j < pc.dh; j++) {
    \\            acc_ac += (qr[j] + bias_u[h * pc.dh + j]) * kr[j];
    \\            acc_bd += (qr[j] + bias_v[h * pc.dh + j]) * rr[j];
    \\        }
    \\        float sc = (acc_ac + acc_bd) * pc.scale;
    \\        sr[ki] = sc;
    \\        local_max = max(local_max, sc);
    \\    }
    \\    red[lid] = local_max;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for (uint stride = 128; stride > 0; stride >>= 1) {
    \\        if (lid < stride) red[lid] = max(red[lid], red[lid + stride]);
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    float mx = red[0];
    \\    float local_sum = 0.0f;
    \\    for (uint ki = lid; ki < nk; ki += 256) {
    \\        float e = exp(sr[ki] - mx);
    \\        sr[ki] = e;
    \\        local_sum += e;
    \\    }
    \\    red[lid] = local_sum;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for (uint stride = 128; stride > 0; stride >>= 1) {
    \\        if (lid < stride) red[lid] += red[lid + stride];
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    float inv_sum = 1.0f / red[0];
    \\    uint parts_per_dim = max(1u, 256u / pc.dh);
    \\    uint di = lid / parts_per_dim;
    \\    uint part = lid % parts_per_dim;
    \\    float acc = 0.0f;
    \\    if (di < pc.dh) {
    \\        for (uint ki = part; ki < nk; ki += parts_per_dim) {
    \\            uint key = klo + ki;
    \\            acc += sr[ki] * inv_sum * v[key * pc.d + h * pc.dh + di];
    \\        }
    \\    }
    \\    red[lid] = acc;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (di < pc.dh && part == 0) {
    \\        float total = 0.0f;
    \\        for (uint j = 0; j < parts_per_dim; j++) total += red[di * parts_per_dim + j];
    \\        out[tl * pc.d + h * pc.dh + di] = total;
    \\    }
    \\}
    \\
    
    \\kernel void frame_cmvn_comp(
    \\    device float* x [[buffer(0)]],
    \\    constant CmvnParams& pc [[buffer(1)]],
    \\    uint gid [[thread_position_in_grid]]
    \\) {
    \\    if (gid >= pc.frames) return;
    \\    device float* f = x + gid * pc.fl;
    \\    float mean = 0.0f;
    \\    for (uint i = 0; i < pc.fl; i++) mean += f[i];
    \\    mean /= float(pc.fl);
    \\    float ss = 0.0f;
    \\    for (uint i = 0; i < pc.fl; i++) { f[i] -= mean; ss += f[i] * f[i]; }
    \\    float inv = 1.0f / sqrt(ss / float(pc.fl) + 1e-6f);
    \\    for (uint i = 0; i < pc.fl; i++) f[i] = asinh(pc.kscale * (f[i] * inv));
    \\}
    \\
    \\kernel void conv1d_im2col(
    \\    device const float* in [[buffer(0)]],
    \\    device float* col [[buffer(1)]],
    \\    constant Conv1dIm2colParams& pc [[buffer(2)]],
    \\    uint gid [[thread_position_in_grid]]
    \\) {
    \\    uint total = pc.t_out * pc.cin * pc.k;
    \\    if (gid >= total) return;
    \\    uint ck = pc.cin * pc.k;
    \\    uint t = gid / ck;
    \\    uint rem = gid % ck;
    \\    uint ic = rem / pc.k;
    \\    uint ki = rem % pc.k;
    \\    int src = int(t * pc.stride) - int(pc.pad) + int(ki);
    \\    float v = 0.0f;
    \\    if (src >= 0 && src < int(pc.t_in)) v = in[ic * pc.t_in + uint(src)];
    \\    col[gid] = v;
    \\}
    \\
    \\kernel void attn_window(
    \\    device const float* q [[buffer(0)]],
    \\    device const float* k [[buffer(1)]],
    \\    device const float* v [[buffer(2)]],
    \\    constant WindowAttnParams& pc [[buffer(3)]],
    \\    device float* scores [[buffer(4)]],
    \\    device float* out [[buffer(5)]],
    \\    uint2 tgid [[threadgroup_position_in_grid]],
    \\    uint lid [[thread_index_in_threadgroup]]
    \\) {
    \\    threadgroup float red[256];
    \\    uint t = tgid.x;
    \\    uint h = tgid.y;
    \\    uint seq = pc.seq;
    \\    uint klo = (t + 1u > pc.left) ? (t + 1u - pc.left) : 0u;
    \\    uint khi = (pc.right == 0u) ? t : min(t + pc.right - 1u, seq - 1u);
    \\    uint nk = khi - klo + 1u;
    \\    device float* sr = scores + (h * seq + t) * seq;
    \\    device const float* qr = q + t * pc.d + h * pc.dh;
    \\    float local_max = -INFINITY;
    \\    for (uint ki = lid; ki < nk; ki += 256) {
    \\        uint key = klo + ki;
    \\        device const float* kr = k + key * pc.d + h * pc.dh;
    \\        float acc = 0.0f;
    \\        for (uint j = 0; j < pc.dh; j++) acc += qr[j] * kr[j];
    \\        float sc = acc * pc.scale;
    \\        sr[ki] = sc;
    \\        local_max = max(local_max, sc);
    \\    }
    \\    red[lid] = local_max;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for (uint stride = 128; stride > 0; stride >>= 1) {
    \\        if (lid < stride) red[lid] = max(red[lid], red[lid + stride]);
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    float mx = red[0];
    \\    float local_sum = 0.0f;
    \\    for (uint ki = lid; ki < nk; ki += 256) {
    \\        float e = exp(sr[ki] - mx);
    \\        sr[ki] = e;
    \\        local_sum += e;
    \\    }
    \\    red[lid] = local_sum;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for (uint stride = 128; stride > 0; stride >>= 1) {
    \\        if (lid < stride) red[lid] += red[lid + stride];
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    float inv_sum = 1.0f / red[0];
    \\    uint parts_per_dim = max(1u, 256u / pc.dh);
    \\    uint di = lid / parts_per_dim;
    \\    uint part = lid % parts_per_dim;
    \\    float acc = 0.0f;
    \\    if (di < pc.dh) {
    \\        for (uint ki = part; ki < nk; ki += parts_per_dim) {
    \\            uint key = klo + ki;
    \\            acc += sr[ki] * inv_sum * v[key * pc.d + h * pc.dh + di];
    \\        }
    \\    }
    \\    red[lid] = acc;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (di < pc.dh && part == 0) {
    \\        float total = 0.0f;
    \\        for (uint j = 0; j < parts_per_dim; j++) total += red[di * parts_per_dim + j];
    \\        out[t * pc.d + h * pc.dh + di] = total;
    \\    }
    \\}
    \\
\\kernel void conv2d_s2p1(
    \\    device const float* inp [[buffer(0)]],
    \\    device const float* weight [[buffer(1)]],
    \\    device float* out [[buffer(2)]],
    \\    constant ConvParams& pc [[buffer(3)]],
    \\    device const float* bias [[buffer(4)]],
    \\    uint gid [[thread_index_in_threadgroup]],
    \\    uint tgid [[threadgroup_position_in_grid]]
    \\) {
    \\    uint idx = tgid * 256 + gid;
    \\    uint spatial = pc.hout * pc.wout;
    \\    if (idx >= pc.cout * spatial) return;
    \\    uint oc = idx / spatial;
    \\    uint rem = idx % spatial;
    \\    uint oy = rem / pc.wout;
    \\    uint ox = rem % pc.wout;
    \\    float acc = bias[oc];
    \\    for (uint ic = 0; ic < pc.cin; ic++) {
    \\        for (uint ky = 0; ky < 3u; ky++) {
    \\            int iy = int(oy * 2u + ky) - 1;
    \\            if (iy < 0 || iy >= int(pc.hin)) continue;
    \\            for (uint kx = 0; kx < 3u; kx++) {
    \\                int ix = int(ox * 2u + kx) - 1;
    \\                if (ix < 0 || ix >= int(pc.win)) continue;
    \\                uint widx = ((oc * pc.cin + ic) * 3u + ky) * 3u + kx;
    \\                acc += inp[(ic * pc.hin + uint(iy)) * pc.win + uint(ix)] * weight[widx];
    \\            }
    \\        }
    \\    }
    \\    out[idx] = acc;
    \\}
    \\
    \\kernel void qkv_split3(device const float* qkv [[buffer(0)]], device float* q [[buffer(1)]], device float* kv [[buffer(2)]], constant GraphParams& pc [[buffer(3)]], uint gid [[thread_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]) {
    \\    uint idx = tgid * 256 + gid;
    \\    uint total = pc.rows * pc.cols;
    \\    if (idx >= total) return;
    \\    uint t = idx / pc.cols;
    \\    uint c = idx % pc.cols;
    \\    q[idx] = qkv[t * pc.cols * 3u + c];
    \\    kv[idx] = qkv[t * pc.cols * 3u + pc.cols + c];
    \\    kv[total + idx] = qkv[t * pc.cols * 3u + pc.cols * 2u + c];
    \\}
    \\
    \\kernel void transpose_tc(device const float* inp [[buffer(0)]], device float* out [[buffer(1)]], device float* unused [[buffer(2)]], constant GraphParams& pc [[buffer(3)]], uint gid [[thread_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]) {
    \\    uint idx = tgid * 256 + gid;
    \\    if (idx >= pc.rows * pc.cols) return;
    \\    uint t = idx / pc.cols;
    \\    uint c = idx % pc.cols;
    \\    out[c * pc.rows + t] = inp[idx];
    \\}
    \\
    \\kernel void depthwise_conv1d(device const float* inp [[buffer(0)]], device const float* weight [[buffer(1)]], device float* out [[buffer(2)]], constant DwConvParams& pc [[buffer(3)]], device const float* bias [[buffer(4)]], uint gid [[thread_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]) {
    \\    uint idx = tgid * 256 + gid;
    \\    if (idx >= pc.channels * pc.t_out) return;
    \\    uint c = idx / pc.t_out;
    \\    uint ot = idx % pc.t_out;
    \\    float acc = bias[c];
    \\    for (uint kk = 0; kk < pc.ksize; kk++) {
    \\        int it = int(ot * pc.stride + kk) - int(pc.pad);
    \\        if (it >= 0 && it < int(pc.t_in)) acc += inp[c * pc.t_in + uint(it)] * weight[c * pc.ksize + kk];
    \\    }
    \\    out[idx] = acc;
    \\}
    \\
    \\kernel void transpose_add_ct(device const float* conv_ct [[buffer(0)]], device const float* residual_tc [[buffer(1)]], device float* out_tc [[buffer(2)]], constant GraphParams& pc [[buffer(3)]], uint gid [[thread_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]) {
    \\    uint idx = tgid * 256 + gid;
    \\    if (idx >= pc.rows * pc.cols) return;
    \\    uint t = idx / pc.cols;
    \\    uint c = idx % pc.cols;
    \\    out_tc[idx] = conv_ct[c * pc.rows + t] + residual_tc[idx];
    \\}
    \\
    \\kernel void transpose_ct(device const float* inp [[buffer(0)]], device float* out [[buffer(1)]], device float* unused [[buffer(2)]], constant GraphParams& pc [[buffer(3)]], uint gid [[thread_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]) {
    \\    uint idx = tgid * 256 + gid;
    \\    if (idx >= pc.rows * pc.cols) return;
    \\    uint t = idx / pc.cols;
    \\    uint c = idx % pc.cols;
    \\    out[idx] = inp[c * pc.rows + t];
    \\}
    \\
    \\kernel void add_scaled_inplace(device float* x [[buffer(0)]], device const float* y [[buffer(1)]], constant GraphParams& pc [[buffer(3)]], uint gid [[thread_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]) {
    \\    uint idx = tgid * 256 + gid;
    \\    if (idx < pc.rows * pc.cols) x[idx] += pc.scale * y[idx];
    \\}
    \\
    \\kernel void glu_transpose_ct(device const float* inp [[buffer(0)]], device float* out [[buffer(1)]], device float* unused [[buffer(2)]], constant GraphParams& pc [[buffer(3)]], uint gid [[thread_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]) {
    \\    uint idx = tgid * 256 + gid;
    \\    if (idx >= pc.rows * pc.cols) return;
    \\    uint t = idx / pc.cols;
    \\    uint c = idx % pc.cols;
    \\    float a = inp[t * 2u * pc.cols + c];
    \\    float gate = inp[t * 2u * pc.cols + pc.cols + c];
    \\    out[c * pc.rows + t] = a / (1.0f + exp(-gate));
    \\}
    \\
    \\kernel void silu_inplace(device float* x [[buffer(0)]], device const float* unused [[buffer(1)]], constant GraphParams& pc [[buffer(3)]], uint gid [[thread_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]) {
    \\    uint idx = tgid * 256 + gid;
    \\    if (idx >= pc.rows * pc.cols) return;
    \\    float v = x[idx];
    \\    x[idx] = v / (1.0f + exp(-v));
    \\}
    \\
    \\kernel void relu_inplace(device float* x [[buffer(0)]], device const float* unused [[buffer(1)]], constant GraphParams& pc [[buffer(3)]], uint gid [[thread_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]) {
    \\    uint idx = tgid * 256 + gid;
    \\    if (idx < pc.rows * pc.cols) x[idx] = max(x[idx], 0.0f);
    \\}
;

fn compileShaderLibrary(device: *MTLDevice) ?*MTLLibrary {
    const token = poolPush();
    defer poolPop(token);
    const source = NSString.initWithUTF8String(shader_source) orelse return null;
    defer releaseObj(source);
    var err: ?*NSError = null;
    const library = device.newLibraryWithSource(source, &err);
    if (library == null) logMetalError(err, "shader compilation");
    return library;
}

fn makePipeline(device: *MTLDevice, library: *MTLLibrary, name: [:0]const u8) ?*MTLComputePipelineState {
    const token = poolPush();
    defer poolPop(token);
    const ns_name = NSString.initWithUTF8String(name) orelse return null;
    defer releaseObj(ns_name);
    const function = library.newFunctionWithName(ns_name) orelse return null;
    defer releaseObj(function);
    var err: ?*NSError = null;
    const pipeline = device.newComputePipelineStateWithFunction(function, &err);
    if (pipeline == null) logMetalError(err, "pipeline creation");
    return pipeline;
}

fn initGpu(alloc: std.mem.Allocator) ?Gpu {
    if (!supported or !gpu_enabled) return null;
    if (objc_runtime == null) {
        objc_runtime = loadObjcRuntime() orelse return null;
    }
    const rt = objc_runtime.?;
    const device = rt.create_device() orelse return null;
    const queue = device.newCommandQueue() orelse return null;
    const library = compileShaderLibrary(device) orelse return null;
    const pipeline_f32 = makePipeline(device, library, "gemm_f32") orelse return null;
    const pipeline_conv2d = makePipeline(device, library, "conv2d_s2p1") orelse return null;
    const pipeline_qkv_split = makePipeline(device, library, "qkv_split3") orelse return null;
    const pipeline_transpose_tc = makePipeline(device, library, "transpose_tc") orelse return null;
    const pipeline_dwconv1d = makePipeline(device, library, "depthwise_conv1d") orelse return null;
    const pipeline_transpose_add_ct = makePipeline(device, library, "transpose_add_ct") orelse return null;
    const pipeline_transpose_ct = makePipeline(device, library, "transpose_ct") orelse return null;
    const pipeline_add_scaled = makePipeline(device, library, "add_scaled_inplace") orelse return null;
    const pipeline_glu_transpose_ct = makePipeline(device, library, "glu_transpose_ct") orelse return null;
    const pipeline_silu = makePipeline(device, library, "silu_inplace") orelse return null;
    const pipeline_relu = makePipeline(device, library, "relu_inplace") orelse return null;
    const pipeline_bf16 = makePipeline(device, library, "gemm_bf16") orelse return null;
    const pipeline_f16 = makePipeline(device, library, "gemm_f16") orelse return null;
    const pipeline_gemm_q8_0 = makePipeline(device, library, "gemm_q8_0") orelse return null;
    const pipeline_gemm_q4_0 = makePipeline(device, library, "gemm_q4_0") orelse return null;
    const pipeline_gemm_q4_k = makePipeline(device, library, "gemm_q4_k") orelse return null;
    const pipeline_gemv = makePipeline(device, library, "gemv_bf16") orelse return null;
    const pipeline_add_bias = makePipeline(device, library, "add_bias") orelse return null;
    const pipeline_add = makePipeline(device, library, "add_inplace") orelse return null;
    const pipeline_gelu = makePipeline(device, library, "gelu_inplace") orelse return null;
    const pipeline_ln = makePipeline(device, library, "layer_norm_rows") orelse return null;
    const pipeline_scores = makePipeline(device, library, "attn_scores") orelse return null;
    const pipeline_softmax = makePipeline(device, library, "softmax_rows") orelse return null;
    const pipeline_values = makePipeline(device, library, "attn_values") orelse return null;
    const pipeline_gemv_f32 = makePipeline(device, library, "gemv_f32") orelse return null;
    const pipeline_gemv_q8_0 = makePipeline(device, library, "gemv_q8_0") orelse return null;
    const pipeline_gemv_q4_0 = makePipeline(device, library, "gemv_q4_0") orelse return null;
    const pipeline_gemv_q4_k = makePipeline(device, library, "gemv_q4_k") orelse return null;
    const pipeline_copy = makePipeline(device, library, "copy_vec") orelse return null;
    const pipeline_attn1_scores = makePipeline(device, library, "attn1_scores") orelse return null;
    const pipeline_attn1_values = makePipeline(device, library, "attn1_values") orelse return null;
    const pipeline_gemv_fused = makePipeline(device, library, "gemv_fused") orelse return null;
    const pipeline_gemv3 = makePipeline(device, library, "gemv3_f32") orelse return null;
    const pipeline_gemv3_bf16 = makePipeline(device, library, "gemv3_bf16") orelse return null;
    const pipeline_gemv3_f16 = makePipeline(device, library, "gemv3_f16") orelse return null;
    const pipeline_attn1_fused = makePipeline(device, library, "attn1_fused") orelse return null;
    const pipeline_unpack_qkv = makePipeline(device, library, "unpack_qkv") orelse return null;
    const pipeline_rope = makePipeline(device, library, "rope_interleaved") orelse return null;
    const pipeline_silu_gate = makePipeline(device, library, "silu_gate_inplace") orelse return null;
    const pipeline_rmsnorm = makePipeline(device, library, "rms_norm_rows") orelse return null;
    const pipeline_rope_neox = makePipeline(device, library, "rope_neox") orelse return null;
    const pipeline_swiglu = makePipeline(device, library, "swiglu_mul") orelse return null;
    const pipeline_gemv_bf16_fused = makePipeline(device, library, "gemv_bf16_fused") orelse return null;
    const pipeline_gemv_bf16_fused_gelu = makePipeline(device, library, "gemv_bf16_fused_gelu") orelse return null;
    const pipeline_gemv_f16_fused = makePipeline(device, library, "gemv_f16_fused") orelse return null;
    const pipeline_gemv_qkv_bf16 = makePipeline(device, library, "gemv_qkv_bf16") orelse return null;
    const pipeline_gemv_qkv_f32 = makePipeline(device, library, "gemv_qkv_f32") orelse return null;
    const pipeline_gemv_qkv_f16 = makePipeline(device, library, "gemv_qkv_f16") orelse return null;
    const pipeline_gemv2_bf16 = makePipeline(device, library, "gemv2_bf16") orelse return null;
    const pipeline_gemv2_f32 = makePipeline(device, library, "gemv2_f32") orelse return null;
    const pipeline_gemv2_f16 = makePipeline(device, library, "gemv2_f16") orelse return null;
    const pipeline_qk_rms_rope = makePipeline(device, library, "qk_rms_rope_neox") orelse return null;
    const pipeline_attn1_gqa = makePipeline(device, library, "attn1_gqa_fused") orelse return null;
    const pipeline_attn_prefill_gqa = makePipeline(device, library, "attn_prefill_gqa") orelse return null;
    const pipeline_attn_full_gqa = makePipeline(device, library, "attn_full_gqa") orelse return null;
    const pipeline_attn_full_gqa_tiled = makePipeline(device, library, "attn_full_gqa_tiled") orelse return null;
    const pipeline_attn_rel_chunk = makePipeline(device, library, "attn_rel_chunk") orelse return null;
    const pipeline_frame_cmvn = makePipeline(device, library, "frame_cmvn_comp") orelse return null;
    const pipeline_conv1d_im2col = makePipeline(device, library, "conv1d_im2col") orelse return null;
    const pipeline_attn_window = makePipeline(device, library, "attn_window") orelse return null;
    const pipeline_lstm_gates = makePipeline(device, library, "lstm_gates") orelse return null;
    const pipeline_add_relu = makePipeline(device, library, "add_relu") orelse return null;
    const pipeline_glu_transpose_pad = makePipeline(device, library, "glu_transpose_pad") orelse return null;
    const pipeline_dwconv_fused_zip = makePipeline(device, library, "dwconv_fused_zip") orelse return null;
    const pipeline_unpack_qk_pos = makePipeline(device, library, "unpack_qk_pos") orelse return null;
    const pipeline_attn_pos_add = makePipeline(device, library, "attn_pos_add") orelse return null;
    const pipeline_attn_mask_softmax = makePipeline(device, library, "attn_mask_softmax") orelse return null;
    const pipeline_unpack_heads = makePipeline(device, library, "unpack_heads") orelse return null;
    const pipeline_unpack_heads_t = makePipeline(device, library, "unpack_heads_t") orelse return null;
    const pipeline_pack_heads = makePipeline(device, library, "pack_heads") orelse return null;
    const pipeline_pack_heads_mul = makePipeline(device, library, "pack_heads_mul") orelse return null;
    const pipeline_nonlin_split = makePipeline(device, library, "nonlin_split") orelse return null;
    const pipeline_bypass_blend = makePipeline(device, library, "bypass_blend") orelse return null;
    const pipeline_bias_norm = makePipeline(device, library, "bias_norm") orelse return null;
    const pipeline_swoosh = makePipeline(device, library, "swoosh") orelse return null;
    return .{
        .device = device,
        .queue = queue,
        .library = library,
        .pipeline_f32 = pipeline_f32,
        .pipeline_conv2d = pipeline_conv2d,
        .pipeline_qkv_split = pipeline_qkv_split,
        .pipeline_transpose_tc = pipeline_transpose_tc,
        .pipeline_dwconv1d = pipeline_dwconv1d,
        .pipeline_transpose_add_ct = pipeline_transpose_add_ct,
        .pipeline_transpose_ct = pipeline_transpose_ct,
        .pipeline_add_scaled = pipeline_add_scaled,
        .pipeline_glu_transpose_ct = pipeline_glu_transpose_ct,
        .pipeline_silu = pipeline_silu,
        .pipeline_relu = pipeline_relu,
        .pipeline_bf16 = pipeline_bf16,
        .pipeline_f16 = pipeline_f16,
        .pipeline_gemm_q8_0 = pipeline_gemm_q8_0,
        .pipeline_gemm_q4_0 = pipeline_gemm_q4_0,
        .pipeline_gemm_q4_k = pipeline_gemm_q4_k,
        .pipeline_gemv = pipeline_gemv,
        .pipeline_add_bias = pipeline_add_bias,
        .pipeline_add = pipeline_add,
        .pipeline_gelu = pipeline_gelu,
        .pipeline_ln = pipeline_ln,
        .pipeline_scores = pipeline_scores,
        .pipeline_softmax = pipeline_softmax,
        .pipeline_values = pipeline_values,
        .pipeline_gemv_f32 = pipeline_gemv_f32,
        .pipeline_gemv_q8_0 = pipeline_gemv_q8_0,
        .pipeline_gemv_q4_0 = pipeline_gemv_q4_0,
        .pipeline_gemv_q4_k = pipeline_gemv_q4_k,
        .pipeline_copy = pipeline_copy,
        .pipeline_attn1_scores = pipeline_attn1_scores,
        .pipeline_attn1_values = pipeline_attn1_values,
        .pipeline_gemv_fused = pipeline_gemv_fused,
        .pipeline_gemv3 = pipeline_gemv3,
        .pipeline_gemv3_bf16 = pipeline_gemv3_bf16,
        .pipeline_gemv3_f16 = pipeline_gemv3_f16,
        .pipeline_attn1_fused = pipeline_attn1_fused,
        .pipeline_unpack_qkv = pipeline_unpack_qkv,
        .pipeline_rope = pipeline_rope,
        .pipeline_silu_gate = pipeline_silu_gate,
        .pipeline_rmsnorm = pipeline_rmsnorm,
        .pipeline_rope_neox = pipeline_rope_neox,
        .pipeline_swiglu = pipeline_swiglu,
        .pipeline_gemv_bf16_fused = pipeline_gemv_bf16_fused,
        .pipeline_gemv_bf16_fused_gelu = pipeline_gemv_bf16_fused_gelu,
        .pipeline_gemv_f16_fused = pipeline_gemv_f16_fused,
        .pipeline_gemv_qkv_bf16 = pipeline_gemv_qkv_bf16,
        .pipeline_gemv_qkv_f32 = pipeline_gemv_qkv_f32,
        .pipeline_gemv_qkv_f16 = pipeline_gemv_qkv_f16,
        .pipeline_gemv2_bf16 = pipeline_gemv2_bf16,
        .pipeline_gemv2_f32 = pipeline_gemv2_f32,
        .pipeline_gemv2_f16 = pipeline_gemv2_f16,
        .pipeline_qk_rms_rope = pipeline_qk_rms_rope,
        .pipeline_attn1_gqa = pipeline_attn1_gqa,
        .pipeline_attn_prefill_gqa = pipeline_attn_prefill_gqa,
        .pipeline_attn_full_gqa = pipeline_attn_full_gqa,
        .pipeline_attn_full_gqa_tiled = pipeline_attn_full_gqa_tiled,
        .pipeline_attn_rel_chunk = pipeline_attn_rel_chunk,
        .pipeline_frame_cmvn = pipeline_frame_cmvn,
        .pipeline_conv1d_im2col = pipeline_conv1d_im2col,
        .pipeline_attn_window = pipeline_attn_window,
        .pipeline_lstm_gates = pipeline_lstm_gates,
        .pipeline_add_relu = pipeline_add_relu,
        .pipeline_glu_transpose_pad = pipeline_glu_transpose_pad,
        .pipeline_dwconv_fused_zip = pipeline_dwconv_fused_zip,
        .pipeline_unpack_qk_pos = pipeline_unpack_qk_pos,
        .pipeline_attn_pos_add = pipeline_attn_pos_add,
        .pipeline_attn_mask_softmax = pipeline_attn_mask_softmax,
        .pipeline_unpack_heads = pipeline_unpack_heads,
        .pipeline_unpack_heads_t = pipeline_unpack_heads_t,
        .pipeline_pack_heads = pipeline_pack_heads,
        .pipeline_pack_heads_mul = pipeline_pack_heads_mul,
        .pipeline_nonlin_split = pipeline_nonlin_split,
        .pipeline_bypass_blend = pipeline_bypass_blend,
        .pipeline_bias_norm = pipeline_bias_norm,
        .pipeline_swoosh = pipeline_swoosh,
        .cache_a = std.AutoHashMap(usize, MetalBuf).init(alloc),
        .cache_b = std.AutoHashMap(usize, MetalBuf).init(alloc),
        .cache_c = std.AutoHashMap(usize, MetalBuf).init(alloc),
        .cache_w = std.AutoHashMap(usize, MetalBuf).init(alloc),
        .cache_dyn = std.AutoHashMap(usize, MetalBuf).init(alloc),
        .cache_session = std.AutoHashMap(usize, MetalBuf).init(alloc),
    };
}

fn getGpu(alloc: std.mem.Allocator) ?*Gpu {
    _ = alloc;
    if (!supported or !gpu_enabled) return null;
    switch (loadGpuState()) {
        .ready => return &gpu.?,
        .unavailable => return null,
        .unknown => {},
    }
    lockGpu();
    defer unlockGpu();
    switch (loadGpuState()) {
        .ready => return &gpu.?,
        .unavailable => return null,
        .unknown => {},
    }
    gpu = initGpu(std.heap.page_allocator);
    @atomicStore(GpuState, &gpu_state, if (gpu != null) .ready else .unavailable, .release);
    return if (gpu) |*g| g else null;
}

fn allocateBuffer(g: *Gpu, size: usize) ?MetalBuf {
    if (size == 0) return null;
    const obj = g.device.newBufferWithLength(size, MTLResourceStorageModeShared) orelse return null;
    return .{ .buffer = obj, .mapped = @ptrCast(obj.contents()), .size = size };
}

/// Queue a buffer for release at the end of the current critical section.
/// If the list cannot grow the buffer is leaked rather than freed early.
fn retire(g: *Gpu, buf: *MTLBuffer) void {
    g.retired.append(std.heap.page_allocator, buf) catch {};
}

fn drainRetired(g: *Gpu) void {
    for (g.retired.items) |buf| releaseObj(buf);
    g.retired.clearRetainingCapacity();
}

fn retireAll(g: *Gpu, cache: *std.AutoHashMap(usize, MetalBuf)) void {
    var it = cache.valueIterator();
    while (it.next()) |b| retire(g, b.buffer);
    cache.clearRetainingCapacity();
}

/// Size-keyed scratch caches (a/b/c) see a new size for nearly every audio
/// length, so without a bound they keep one buffer per length ever seen.
const scratch_max_entries = 32;
const scratch_max_bytes: usize = 512 << 20;

fn getBuffer(g: *Gpu, cache: *std.AutoHashMap(usize, MetalBuf), size: usize) ?MetalBuf {
    if (cache.get(size)) |b| return b;
    if (cache.count() >= scratch_max_entries) {
        retireAll(g, cache);
    } else {
        var total: usize = size;
        var it = cache.valueIterator();
        while (it.next()) |b| total += b.size;
        if (total > scratch_max_bytes) retireAll(g, cache);
    }
    const b = allocateBuffer(g, size) orelse return null;
    cache.put(size, b) catch {
        retire(g, b.buffer);
        return b;
    };
    return b;
}

fn getWeightBuffer(g: *Gpu, host_bytes: []const u8) ?MetalBuf {
    const key = @intFromPtr(host_bytes.ptr);
    const fp = weightFp(host_bytes);
    const old = g.cache_w.get(key);
    if (old) |b| {
        if (b.size == host_bytes.len and b.fp == fp) return b;
    }
    var b = allocateBuffer(g, host_bytes.len) orelse return null;
    b.fp = fp;
    @memcpy(b.mapped[0..host_bytes.len], host_bytes);
    g.cache_w.put(key, b) catch {
        retire(g, b.buffer);
        return b;
    };
    // Same host address, different contents (a freed model's mapping was
    // reused): the old upload is unreachable now.
    if (old) |o| retire(g, o.buffer);
    return b;
}

/// Release every cached upload and scratch buffer. Called when an engine is
/// destroyed: weight uploads are keyed by host address and would otherwise
/// outlive the mapping they were copied from. Other live engines simply
/// re-upload on their next call. Decoder/KV buffers are owned by callers.
pub fn dropCachedBuffers() void {
    if (!supported) return;
    if (loadGpuState() != .ready) return;
    lockGpu();
    defer unlockGpu();
    const g = &gpu.?;
    retireAll(g, &g.cache_w);
    retireAll(g, &g.cache_dyn);
    retireAll(g, &g.cache_session);
    retireAll(g, &g.cache_a);
    retireAll(g, &g.cache_b);
    retireAll(g, &g.cache_c);
    for (g.c_pool.items) |b| retire(g, b.buffer);
    g.c_pool.clearRetainingCapacity();
    if (g.graph_scratch) |b| retire(g, b.buffer);
    g.graph_scratch = null;
}

fn acquireC(g: *Gpu, size: usize) ?MetalBuf {
    var i: usize = g.c_pool.items.len;
    while (i > 0) {
        i -= 1;
        if (g.c_pool.items[i].size >= size) {
            return g.c_pool.orderedRemove(i);
        }
    }
    return allocateBuffer(g, size);
}

fn releaseC(g: *Gpu, b: MetalBuf) void {
    g.c_pool.append(std.heap.page_allocator, b) catch {};
}

fn runCompute(
    g: *Gpu,
    pipeline: *MTLComputePipelineState,
    a: MetalBuf,
    b: MetalBuf,
    c: MetalBuf,
    params: []const u8,
    groups_x: usize,
    groups_y: usize,
    threads_x: usize,
    threads_y: usize,
) bool {
    const token = poolPush();
    defer poolPop(token);
    const cb = g.queue.commandBuffer() orelse return false;
    const encoder = cb.computeCommandEncoder() orelse return false;
    encoder.setComputePipelineState(pipeline);
    encoder.setBuffer(a.buffer, 0, 0);
    encoder.setBuffer(b.buffer, 0, 1);
    encoder.setBuffer(c.buffer, 0, 2);
    encoder.setBytes(params.ptr, params.len, 3);
    encoder.dispatchThreadgroups(MTLSize.init(groups_x, groups_y, 1), MTLSize.init(threads_x, threads_y, 1));
    encoder.endEncoding();
    cb.commit();
    cb.waitUntilCompleted();
    return cb.status() == MTLCommandBufferStatusCompleted;
}

const GemmParams = extern struct {
    m: u32,
    n: u32,
    k: u32,
};

const GemvParams = extern struct {
    n: u32,
    k: u32,
};

const GemvFusedParams = extern struct {
    n: u32,
    k: u32,
    flags: u32,
};

const ConvParams = extern struct {
    cin: u32,
    cout: u32,
    hin: u32,
    win: u32,
    hout: u32,
    wout: u32,
};

const DwConvParams = extern struct {
    channels: u32,
    t_in: u32,
    ksize: u32,
    stride: u32,
    pad: u32,
    t_out: u32,
};

pub fn conv2dS2P1(alloc: std.mem.Allocator, inp: []const f32, w: []const f32, bias: ?[]const f32, out: []f32, cin: usize, cout: usize, h_in: usize, w_in: usize) bool {
    if (!supported or cin == 0 or cout == 0 or h_in == 0 or w_in == 0) return false;
    const h_out = (h_in + 2 - 3) / 2 + 1;
    const w_out = (w_in + 2 - 3) / 2 + 1;
    if (inp.len != cin * h_in * w_in or w.len != cout * cin * 9 or out.len != cout * h_out * w_out) return false;
    if (bias) |b| {
        if (b.len != cout) return false;
    }
    const g = getGpu(alloc) orelse return false;
    lockGpu();
    defer unlockGpu();
    const bi = getBuffer(g, &g.cache_a, inp.len * 4) orelse return false;
    const bw = getWeightBuffer(g, std.mem.sliceAsBytes(w)) orelse return false;
    const bo = getBuffer(g, &g.cache_c, out.len * 4) orelse return false;
    const bb = if (bias) |b| getWeightBuffer(g, std.mem.sliceAsBytes(b)) orelse return false else getBiasBuffer(g, &.{}, cout) orelse return false;
    @memcpy(bi.mapped[0 .. inp.len * 4], std.mem.sliceAsBytes(inp));
    const token = poolPush();
    defer poolPop(token);
    const cb = g.queue.commandBuffer() orelse return false;
    const enc = cb.computeCommandEncoder() orelse return false;
    enc.setComputePipelineState(g.pipeline_conv2d);
    enc.setBuffer(bi.buffer, 0, 0);
    enc.setBuffer(bw.buffer, 0, 1);
    enc.setBuffer(bo.buffer, 0, 2);
    var pc = ConvParams{ .cin = @intCast(cin), .cout = @intCast(cout), .hin = @intCast(h_in), .win = @intCast(w_in), .hout = @intCast(h_out), .wout = @intCast(w_out) };
    enc.setBytes(&pc, @sizeOf(ConvParams), 3);
    enc.setBuffer(bb.buffer, 0, 4);
    enc.dispatchThreadgroups(MTLSize.init((out.len + 255) / 256, 1, 1), MTLSize.init(256, 1, 1));
    enc.endEncoding();
    cb.commit();
    cb.waitUntilCompleted();
    if (cb.status() != MTLCommandBufferStatusCompleted) return false;
    @memcpy(std.mem.sliceAsBytes(out), bo.mapped[0 .. out.len * 4]);
    return true;
}

pub fn depthwiseConv1d(alloc: std.mem.Allocator, inp: []const f32, w: []const f32, bias: ?[]const f32, out: []f32, channels: usize, t_in: usize, kernel: usize, stride: usize, pad: usize, t_out: usize) bool {
    if (!supported or channels == 0 or t_in == 0 or kernel == 0 or inp.len != channels * t_in or out.len != channels * t_out or w.len != channels * kernel) return false;
    if (bias) |b| {
        if (b.len != channels) return false;
    }
    const g = getGpu(alloc) orelse return false;
    lockGpu();
    defer unlockGpu();
    const bi = getBuffer(g, &g.cache_a, inp.len * 4) orelse return false;
    const bw = getWeightBuffer(g, std.mem.sliceAsBytes(w)) orelse return false;
    const bo = getBuffer(g, &g.cache_c, out.len * 4) orelse return false;
    const bb = if (bias) |b| getWeightBuffer(g, std.mem.sliceAsBytes(b)) orelse return false else getBiasBuffer(g, &.{}, channels) orelse return false;
    @memcpy(bi.mapped[0 .. inp.len * 4], std.mem.sliceAsBytes(inp));
    const token = poolPush();
    defer poolPop(token);
    const cb = g.queue.commandBuffer() orelse return false;
    const enc = cb.computeCommandEncoder() orelse return false;
    enc.setComputePipelineState(g.pipeline_dwconv1d);
    enc.setBuffer(bi.buffer, 0, 0);
    enc.setBuffer(bw.buffer, 0, 1);
    enc.setBuffer(bo.buffer, 0, 2);
    var pc = DwConvParams{ .channels = @intCast(channels), .t_in = @intCast(t_in), .ksize = @intCast(kernel), .stride = @intCast(stride), .pad = @intCast(pad), .t_out = @intCast(t_out) };
    enc.setBytes(&pc, @sizeOf(DwConvParams), 3);
    enc.setBuffer(bb.buffer, 0, 4);
    enc.dispatchThreadgroups(MTLSize.init((out.len + 255) / 256, 1, 1), MTLSize.init(256, 1, 1));
    enc.endEncoding();
    cb.commit();
    cb.waitUntilCompleted();
    if (cb.status() != MTLCommandBufferStatusCompleted) return false;
    @memcpy(std.mem.sliceAsBytes(out), bo.mapped[0 .. out.len * 4]);
    return true;
}

fn gemmImpl(alloc: std.mem.Allocator, a: []align(1) const f32, b: []align(1) const f32, c: []align(1) f32, m: usize, k: usize, n: usize, cache_weight: bool) bool {
    if (!supported) return false;
    if (a.len != m * k or b.len != n * k or c.len != m * n) return false;
    const g = getGpu(alloc) orelse return false;
    lockGpu();
    defer unlockGpu();
    const ba = getBuffer(g, &g.cache_a, a.len * 4) orelse return false;
    const b_bytes = std.mem.sliceAsBytes(b);
    const bb = if (cache_weight) blk: {
        break :blk getWeightBuffer(g, b_bytes) orelse return false;
    } else blk: {
        const tmp = getBuffer(g, &g.cache_b, b_bytes.len) orelse return false;
        @memcpy(tmp.mapped[0..b_bytes.len], b_bytes);
        break :blk tmp;
    };
    const bc = getBuffer(g, &g.cache_c, c.len * 4) orelse return false;
    @memcpy(ba.mapped[0 .. a.len * 4], std.mem.sliceAsBytes(a));
    var pc = GemmParams{ .m = @intCast(m), .n = @intCast(n), .k = @intCast(k) };
    if (!runCompute(g, g.pipeline_f32, ba, bb, bc, std.mem.asBytes(&pc), (n + 63) / 64, (m + 63) / 64, 16, 16)) return false;
    @memcpy(std.mem.sliceAsBytes(c), bc.mapped[0 .. c.len * 4]);
    return true;
}

/// GEMM whose right-hand operand is a persistent model weight and may be cached by address.
pub fn gemm(alloc: std.mem.Allocator, a: []align(1) const f32, b: []align(1) const f32, c: []align(1) f32, m: usize, k: usize, n: usize) bool {
    return gemmImpl(alloc, a, b, c, m, k, n, true);
}

/// GEMM whose right-hand operand is ephemeral activation data and must be copied per call.
pub fn gemmDynamic(alloc: std.mem.Allocator, a: []align(1) const f32, b: []align(1) const f32, c: []align(1) f32, m: usize, k: usize, n: usize) bool {
    return gemmImpl(alloc, a, b, c, m, k, n, false);
}

pub fn gemmBf16(alloc: std.mem.Allocator, a: []const f32, b_bf16: []const u8, c: []f32, m: usize, k: usize, n: usize) bool {
    if (!supported) return false;
    if (a.len != m * k or b_bf16.len != n * k * 2 or c.len != m * n) return false;
    const g = getGpu(alloc) orelse return false;
    lockGpu();
    defer unlockGpu();
    const bw = getWeightBuffer(g, b_bf16) orelse return false;
    const ba = getBuffer(g, &g.cache_a, a.len * 4) orelse return false;
    const bc = getBuffer(g, &g.cache_c, c.len * 4) orelse return false;
    @memcpy(ba.mapped[0 .. a.len * 4], std.mem.sliceAsBytes(a));
    var pc = GemmParams{ .m = @intCast(m), .n = @intCast(n), .k = @intCast(k) };
    if (!runCompute(g, g.pipeline_bf16, ba, bw, bc, std.mem.asBytes(&pc), (n + 63) / 64, (m + 63) / 64, 16, 16)) return false;
    @memcpy(std.mem.sliceAsBytes(c), bc.mapped[0 .. c.len * 4]);
    return true;
}

pub fn gemvBf16(alloc: std.mem.Allocator, x: []const f32, w_bf16: []const u8, out: []f32) bool {
    if (!supported) return false;
    const n = out.len;
    const k = x.len;
    if (w_bf16.len != n * k * 2) return false;
    const g = getGpu(alloc) orelse return false;
    lockGpu();
    defer unlockGpu();
    const bw = getWeightBuffer(g, w_bf16) orelse return false;
    const ba = getBuffer(g, &g.cache_a, x.len * 4) orelse return false;
    const bc = getBuffer(g, &g.cache_c, out.len * 4) orelse return false;
    @memcpy(ba.mapped[0 .. x.len * 4], std.mem.sliceAsBytes(x));
    var pc = GemvParams{ .n = @intCast(n), .k = @intCast(k) };
    if (!runCompute(g, g.pipeline_gemv, ba, bw, bc, std.mem.asBytes(&pc), (n + 7) / 8, 1, 256, 1)) return false;
    @memcpy(std.mem.sliceAsBytes(out), bc.mapped[0 .. out.len * 4]);
    return true;
}


/// Op-level quantized GEMM with on-the-fly dequantization in the B-tile load
/// (ggml Q8_0: 34-byte blocks; Q4_0: 18-byte blocks). Requires k % 32 == 0.
pub fn gemmQ8_0(alloc: std.mem.Allocator, a: []const f32, b_q: []const u8, c: []f32, m: usize, k: usize, n: usize) bool {
    if (!supported or k % 32 != 0) return false;
    if (a.len != m * k or b_q.len != n * (k / 32) * 34 or c.len != m * n) return false;
    const g = getGpu(alloc) orelse return false;
    lockGpu();
    defer unlockGpu();
    const bw = getWeightBuffer(g, b_q) orelse return false;
    const ba = getBuffer(g, &g.cache_a, a.len * 4) orelse return false;
    const bc = getBuffer(g, &g.cache_c, c.len * 4) orelse return false;
    @memcpy(ba.mapped[0 .. a.len * 4], std.mem.sliceAsBytes(a));
    var pc = GemmParams{ .m = @intCast(m), .n = @intCast(n), .k = @intCast(k) };
    if (!runCompute(g, g.pipeline_gemm_q8_0, ba, bw, bc, std.mem.asBytes(&pc), (n + 63) / 64, (m + 63) / 64, 16, 16)) return false;
    @memcpy(std.mem.sliceAsBytes(c), bc.mapped[0 .. c.len * 4]);
    return true;
}

pub fn gemmQ4_0(alloc: std.mem.Allocator, a: []const f32, b_q: []const u8, c: []f32, m: usize, k: usize, n: usize) bool {
    if (!supported or k % 32 != 0) return false;
    if (a.len != m * k or b_q.len != n * (k / 32) * 18 or c.len != m * n) return false;
    const g = getGpu(alloc) orelse return false;
    lockGpu();
    defer unlockGpu();
    const bw = getWeightBuffer(g, b_q) orelse return false;
    const ba = getBuffer(g, &g.cache_a, a.len * 4) orelse return false;
    const bc = getBuffer(g, &g.cache_c, c.len * 4) orelse return false;
    @memcpy(ba.mapped[0 .. a.len * 4], std.mem.sliceAsBytes(a));
    var pc = GemmParams{ .m = @intCast(m), .n = @intCast(n), .k = @intCast(k) };
    if (!runCompute(g, g.pipeline_gemm_q4_0, ba, bw, bc, std.mem.asBytes(&pc), (n + 63) / 64, (m + 63) / 64, 16, 16)) return false;
    @memcpy(std.mem.sliceAsBytes(c), bc.mapped[0 .. c.len * 4]);
    return true;
}

pub fn gemvQ8_0(alloc: std.mem.Allocator, x: []const f32, w_q: []const u8, out: []f32) bool {
    if (!supported) return false;
    const n = out.len;
    const k = x.len;
    if (k % 32 != 0 or w_q.len != n * (k / 32) * 34) return false;
    const g = getGpu(alloc) orelse return false;
    lockGpu();
    defer unlockGpu();
    const bw = getWeightBuffer(g, w_q) orelse return false;
    const ba = getBuffer(g, &g.cache_a, x.len * 4) orelse return false;
    const bc = getBuffer(g, &g.cache_c, out.len * 4) orelse return false;
    @memcpy(ba.mapped[0 .. x.len * 4], std.mem.sliceAsBytes(x));
    var pc = GemvParams{ .n = @intCast(n), .k = @intCast(k) };
    if (!runCompute(g, g.pipeline_gemv_q8_0, ba, bw, bc, std.mem.asBytes(&pc), (n + 7) / 8, 1, 256, 1)) return false;
    @memcpy(std.mem.sliceAsBytes(out), bc.mapped[0 .. out.len * 4]);
    return true;
}

pub fn gemvQ4_0(alloc: std.mem.Allocator, x: []const f32, w_q: []const u8, out: []f32) bool {
    if (!supported) return false;
    const n = out.len;
    const k = x.len;
    if (k % 32 != 0 or w_q.len != n * (k / 32) * 18) return false;
    const g = getGpu(alloc) orelse return false;
    lockGpu();
    defer unlockGpu();
    const bw = getWeightBuffer(g, w_q) orelse return false;
    const ba = getBuffer(g, &g.cache_a, x.len * 4) orelse return false;
    const bc = getBuffer(g, &g.cache_c, out.len * 4) orelse return false;
    @memcpy(ba.mapped[0 .. x.len * 4], std.mem.sliceAsBytes(x));
    var pc = GemvParams{ .n = @intCast(n), .k = @intCast(k) };
    if (!runCompute(g, g.pipeline_gemv_q4_0, ba, bw, bc, std.mem.asBytes(&pc), (n + 7) / 8, 1, 256, 1)) return false;
    @memcpy(std.mem.sliceAsBytes(out), bc.mapped[0 .. out.len * 4]);
    return true;
}


pub fn gemmQ4K(alloc: std.mem.Allocator, a: []const f32, b_q: []const u8, c: []f32, m: usize, k: usize, n: usize) bool {
    if (!supported or k % 256 != 0) return false;
    if (a.len != m * k or b_q.len != n * (k / 256) * 144 or c.len != m * n) return false;
    const g = getGpu(alloc) orelse return false;
    lockGpu();
    defer unlockGpu();
    const bw = getWeightBuffer(g, b_q) orelse return false;
    const ba = getBuffer(g, &g.cache_a, a.len * 4) orelse return false;
    const bc = getBuffer(g, &g.cache_c, c.len * 4) orelse return false;
    @memcpy(ba.mapped[0 .. a.len * 4], std.mem.sliceAsBytes(a));
    var pc = GemmParams{ .m = @intCast(m), .n = @intCast(n), .k = @intCast(k) };
    if (!runCompute(g, g.pipeline_gemm_q4_k, ba, bw, bc, std.mem.asBytes(&pc), (n + 63) / 64, (m + 63) / 64, 16, 16)) return false;
    @memcpy(std.mem.sliceAsBytes(c), bc.mapped[0 .. c.len * 4]);
    return true;
}

pub fn gemvQ4K(alloc: std.mem.Allocator, x: []const f32, w_q: []const u8, out: []f32) bool {
    if (!supported) return false;
    const n = out.len;
    const k = x.len;
    if (k % 256 != 0 or w_q.len != n * (k / 256) * 144) return false;
    const g = getGpu(alloc) orelse return false;
    lockGpu();
    defer unlockGpu();
    const bw = getWeightBuffer(g, w_q) orelse return false;
    const ba = getBuffer(g, &g.cache_a, x.len * 4) orelse return false;
    const bc = getBuffer(g, &g.cache_c, out.len * 4) orelse return false;
    @memcpy(ba.mapped[0 .. x.len * 4], std.mem.sliceAsBytes(x));
    var pc = GemvParams{ .n = @intCast(n), .k = @intCast(k) };
    if (!runCompute(g, g.pipeline_gemv_q4_k, ba, bw, bc, std.mem.asBytes(&pc), (n + 7) / 8, 1, 256, 1)) return false;
    @memcpy(std.mem.sliceAsBytes(out), bc.mapped[0 .. out.len * 4]);
    return true;
}

pub const GemvJob = struct {
    x: []const f32,
    w_bf16: []const u8,
    out: []f32,
};

/// Batch of BF16 GEMVs sharing one activation vector, submitted in one command buffer.
pub fn gemvBf16Batch(alloc: std.mem.Allocator, jobs: []const GemvJob) bool {
    if (!supported or jobs.len == 0 or jobs.len > 8) return false;
    const x0 = jobs[0].x;
    if (x0.len == 0) return false;
    for (jobs) |job| {
        if (job.x.ptr != x0.ptr or job.x.len != x0.len) return false;
        if (job.w_bf16.len != job.out.len * x0.len * 2) return false;
    }
    const g = getGpu(alloc) orelse return false;
    lockGpu();
    defer unlockGpu();

    var bws: [8]MetalBuf = undefined;
    var bcs: [8]MetalBuf = undefined;
    var n_acquired: usize = 0;
    const cleanup = struct {
        fn f(gg: *Gpu, cs: []MetalBuf, n: usize) void {
            for (cs[0..n]) |b| releaseC(gg, b);
        }
    }.f;

    const ba = getBuffer(g, &g.cache_a, x0.len * 4) orelse return false;
    @memcpy(ba.mapped[0 .. x0.len * 4], std.mem.sliceAsBytes(x0));
    for (jobs, 0..) |job, i| {
        const bw = getWeightBuffer(g, job.w_bf16) orelse {
            cleanup(g, &bcs, n_acquired);
            return false;
        };
        const bc = acquireC(g, job.out.len * 4) orelse {
            cleanup(g, &bcs, n_acquired);
            return false;
        };
        bws[i] = bw;
        bcs[i] = bc;
        n_acquired += 1;
    }

    const token = poolPush();
    defer poolPop(token);
    const cb = g.queue.commandBuffer() orelse {
        cleanup(g, &bcs, n_acquired);
        return false;
    };
    const encoder = cb.computeCommandEncoder() orelse {
        cleanup(g, &bcs, n_acquired);
        return false;
    };
    encoder.setComputePipelineState(g.pipeline_gemv);
    for (jobs, 0..) |job, i| {
        encoder.setBuffer(ba.buffer, 0, 0);
        encoder.setBuffer(bws[i].buffer, 0, 1);
        encoder.setBuffer(bcs[i].buffer, 0, 2);
        var pc = GemvParams{ .n = @intCast(job.out.len), .k = @intCast(x0.len) };
        encoder.setBytes(&pc, @sizeOf(GemvParams), 3);
        encoder.dispatchThreadgroups(MTLSize.init((job.out.len + 7) / 8, 1, 1), MTLSize.init(256, 1, 1));
    }
    encoder.endEncoding();
    cb.commit();
    cb.waitUntilCompleted();
    const ok = cb.status() == MTLCommandBufferStatusCompleted;
    if (ok) {
        for (jobs, 0..) |job, i| {
            @memcpy(std.mem.sliceAsBytes(job.out), bcs[i].mapped[0 .. job.out.len * 4]);
        }
    }
    cleanup(g, &bcs, n_acquired);
    return ok;
}

const GraphParams = extern struct {
    rows: u32,
    cols: u32,
    heads: u32,
    dh: u32,
    scale: f32,
    eps: f32,
};

const RopeParams = extern struct {
    rows: u32,
    cols: u32,
    heads: u32,
    dh: u32,
    rot_dim: u32,
    pos_offset: u32,
};

const QkvGemvParams = extern struct {
    qn: u32,
    kn: u32,
    vn: u32,
    k: u32,
};

const QkRopeParams = extern struct {
    q_heads: u32,
    kv_heads: u32,
    dh: u32,
    pos: u32,
    eps: f32,
};

const RelAttnParams = extern struct {
    seq: u32,
    d: u32,
    heads: u32,
    dh: u32,
    chunk: u32,
    left_chunks: u32,
    scale: f32,
    q_start: u32,
    block: u32,
};

const TiledAttnParams = extern struct {
    seq: u32,
    cols: u32,
    heads: u32,
    dh: u32,
    scale: f32,
    block: u32,
};

const ZipDwParams = extern struct {
    c: u32,
    t: u32,
    len: u32,
    left_pad: u32,
    chunk: u32,
    ksz: u32,
    causal_k: u32,
};

const ZipAttnParams = extern struct {
    t: u32,
    heads: u32,
    q: u32,
    p: u32,
    phd: u32,
    in_dim: u32,
    pos_len: u32,
};

const ZipMaskParams = extern struct {
    t: u32,
    chunk: u32,
    left_chunks: u32,
};

const ZipHeadsParams = extern struct {
    t: u32,
    cols: u32,
    heads: u32,
    hd: u32,
};

const ZipConvPadParams = extern struct {
    t: u32,
    c: u32,
    len: u32,
    left_pad: u32,
};

const ZipBiasNormParams = extern struct {
    rows: u32,
    dim: u32,
    log_scale: f32,
};

const ZipSwooshParams = extern struct {
    n: u32,
    shift: f32,
    sub: f32,
};

const CmvnParams = extern struct {
    frames: u32,
    fl: u32,
    kscale: f32,
};

const Conv1dIm2colParams = extern struct {
    t_in: u32,
    cin: u32,
    k: u32,
    stride: u32,
    pad: u32,
    t_out: u32,
};

const WindowAttnParams = extern struct {
    seq: u32,
    d: u32,
    heads: u32,
    dh: u32,
    left: u32,
    right: u32,
    scale: f32,
};

fn barrier(enc: *MTLComputeCommandEncoder) void {
    enc.memoryBarrierWithScope(1);
}

fn fullFp(bytes: []const u8) u64 {
    return std.hash.Wyhash.hash(0x9e3779b97f4a7c15, bytes);
}

fn getEphemeralBuffer(g: *Gpu, bytes: []const u8) ?MetalBuf {
    const key = @intFromPtr(bytes.ptr);
    const fp = fullFp(bytes);
    if (g.cache_dyn.get(key)) |b0| {
        var b = b0;
        if (b.size == bytes.len) {
            if (b.fp == fp) return b;
            @memcpy(b.mapped[0..bytes.len], bytes);
            b.fp = fp;
            g.cache_dyn.put(key, b) catch {};
            return b;
        }
    }
    var b = allocateBuffer(g, bytes.len) orelse return null;
    @memcpy(b.mapped[0..bytes.len], bytes);
    b.fp = fp;
    const old = g.cache_dyn.fetchPut(key, b) catch {
        retire(g, b.buffer);
        return b;
    };
    if (old) |kv| retire(g, kv.value.buffer);
    return b;
}

fn getGraphScratch(g: *Gpu, size: usize) ?MetalBuf {
    if (g.graph_scratch) |buf| {
        if (buf.size >= size) return buf;
    }
    const buf = allocateBuffer(g, size) orelse return null;
    if (g.graph_scratch) |old| retire(g, old.buffer);
    g.graph_scratch = buf;
    return buf;
}

fn getBiasBuffer(g: *Gpu, bytes: []const u8, elems: usize) ?MetalBuf {
    if (bytes.len == elems * 4) return getWeightBuffer(g, bytes);
    if (bytes.len != 0) return null;
    const need = elems * 4;
    if (g.zero_bias) |z| {
        if (z.size >= need) return z;
    }
    const z = allocateBuffer(g, @max(need, 65536)) orelse return null;
    @memset(z.mapped[0..z.size], 0);
    if (g.zero_bias) |old| retire(g, old.buffer);
    g.zero_bias = z;
    return z;
}

fn graph1d(enc: *MTLComputeCommandEncoder, pipeline: *MTLComputePipelineState, buf: MetalBuf, xoff: usize, aux: MetalBuf, auxoff: usize, pc: *const GraphParams, total: usize) void {
    enc.setComputePipelineState(pipeline);
    enc.setBuffer(buf.buffer, xoff, 0);
    enc.setBuffer(aux.buffer, auxoff, 1);
    enc.setBuffer(buf.buffer, 0, 2);
    enc.setBytes(pc, @sizeOf(GraphParams), 3);
    enc.dispatchThreadgroups(MTLSize.init((total + 255) / 256, 1, 1), MTLSize.init(256, 1, 1));
    barrier(enc);
}

fn graphGemm(enc: *MTLComputeCommandEncoder, g: *Gpu, scratch: MetalBuf, aoff: usize, bw: MetalBuf, coff: usize, m: usize, k: usize, n: usize) void {
    var pc = GemmParams{ .m = @intCast(m), .n = @intCast(n), .k = @intCast(k) };
    enc.setComputePipelineState(g.pipeline_f32);
    enc.setBuffer(scratch.buffer, aoff, 0);
    enc.setBuffer(bw.buffer, 0, 1);
    enc.setBuffer(scratch.buffer, coff, 2);
    enc.setBytes(&pc, @sizeOf(GemmParams), 3);
    enc.dispatchThreadgroups(MTLSize.init((n + 63) / 64, (m + 63) / 64, 1), MTLSize.init(16, 16, 1));
    barrier(enc);
}

fn graphLn(enc: *MTLComputeCommandEncoder, g: *Gpu, scratch: MetalBuf, inoff: usize, outoff: usize, weight: MetalBuf, bias: MetalBuf, pc: *const GraphParams) void {
    enc.setComputePipelineState(g.pipeline_ln);
    enc.setBuffer(scratch.buffer, inoff, 0);
    enc.setBuffer(scratch.buffer, outoff, 1);
    enc.setBuffer(weight.buffer, 0, 2);
    enc.setBytes(pc, @sizeOf(GraphParams), 3);
    enc.setBuffer(bias.buffer, 0, 4);
    enc.dispatchThreadgroups(MTLSize.init(pc.rows, 1, 1), MTLSize.init(256, 1, 1));
    barrier(enc);
}

fn graphSoftmax(enc: *MTLComputeCommandEncoder, g: *Gpu, scratch: MetalBuf, scoreoff: usize, rows: usize, cols: usize) void {
    var pc = GraphParams{ .rows = @intCast(rows), .cols = @intCast(cols), .heads = 0, .dh = 0, .scale = 0, .eps = 0 };
    enc.setComputePipelineState(g.pipeline_softmax);
    enc.setBuffer(scratch.buffer, scoreoff, 0);
    enc.setBuffer(scratch.buffer, scoreoff, 1);
    enc.setBytes(&pc, @sizeOf(GraphParams), 3);
    enc.dispatchThreadgroups(MTLSize.init(rows, 1, 1), MTLSize.init(1, 1, 1));
    barrier(enc);
}

fn graphElement(enc: *MTLComputeCommandEncoder, pipeline: *MTLComputePipelineState, scratch: MetalBuf, xoff: usize, auxoff: usize, rows: usize, cols: usize, total: usize) void {
    var pc = GraphParams{ .rows = @intCast(rows), .cols = @intCast(cols), .heads = 0, .dh = 0, .scale = 0, .eps = 0 };
    graph1d(enc, pipeline, scratch, xoff, scratch, auxoff, &pc, total);
}

fn graphBias(enc: *MTLComputeCommandEncoder, g: *Gpu, scratch: MetalBuf, xoff: usize, bias: MetalBuf, rows: usize, cols: usize) void {
    var pc = GraphParams{ .rows = @intCast(rows), .cols = @intCast(cols), .heads = 0, .dh = 0, .scale = 0, .eps = 0 };
    enc.setComputePipelineState(g.pipeline_add_bias);
    enc.setBuffer(scratch.buffer, xoff, 0);
    enc.setBuffer(bias.buffer, 0, 1);
    enc.setBytes(&pc, @sizeOf(GraphParams), 3);
    enc.dispatchThreadgroups(MTLSize.init((rows * cols + 255) / 256, 1, 1), MTLSize.init(256, 1, 1));
    barrier(enc);
}

fn graphGemv(enc: *MTLComputeCommandEncoder, g: *Gpu, scratch: MetalBuf, xoff: usize, weight: MetalBuf, weight_off: usize, outoff: usize, rows: usize, cols: usize) void {
    var pc = GemvParams{ .n = @intCast(rows), .k = @intCast(cols) };
    enc.setComputePipelineState(g.pipeline_gemv_f32);
    enc.setBuffer(scratch.buffer, xoff, 0);
    enc.setBuffer(weight.buffer, weight_off, 1);
    enc.setBuffer(scratch.buffer, outoff, 2);
    enc.setBytes(&pc, @sizeOf(GemvParams), 3);
    enc.dispatchThreadgroups(MTLSize.init((rows + 7) / 8, 1, 1), MTLSize.init(256, 1, 1));
    barrier(enc);
}

fn graphCopy(enc: *MTLComputeCommandEncoder, g: *Gpu, scratch: MetalBuf, srcoff: usize, dstoff: usize, len: usize) void {
    var pc = GraphParams{ .rows = 1, .cols = @intCast(len), .heads = 0, .dh = 0, .scale = 0, .eps = 0 };
    graph1d(enc, g.pipeline_copy, scratch, srcoff, scratch, dstoff, &pc, len);
}

fn getSessionBuffer(g: *Gpu, key: usize, size: usize) ?MetalBuf {
    if (g.cache_session.get(key)) |b| {
        if (b.size >= size) return b;
    }
    const b = allocateBuffer(g, size) orelse return null;
    const old = g.cache_session.fetchPut(key, b) catch {
        retire(g, b.buffer);
        return b;
    };
    if (old) |kv| retire(g, kv.value.buffer);
    return b;
}

fn graphCopyToBuffer(enc: *MTLComputeCommandEncoder, g: *Gpu, src: MetalBuf, srcoff: usize, dst: MetalBuf, dstoff: usize, len: usize) void {
    var pc = GraphParams{ .rows = 1, .cols = @intCast(len), .heads = 0, .dh = 0, .scale = 0, .eps = 0 };
    graph1d(enc, g.pipeline_copy, src, srcoff, dst, dstoff, &pc, len);
}

fn graphAttn1(enc: *MTLComputeCommandEncoder, g: *Gpu, scratch: MetalBuf, qoff: usize, keys_buf: MetalBuf, keys_off: usize, vals_buf: MetalBuf, vals_off: usize, scoreoff: usize, outoff: usize, keys: usize, d: usize, heads: usize, dh: usize) void {
    var pc = GraphParams{ .rows = @intCast(keys), .cols = @intCast(d), .heads = @intCast(heads), .dh = @intCast(dh), .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(dh))), .eps = 0 };
    enc.setComputePipelineState(g.pipeline_attn1_scores);
    enc.setBuffer(scratch.buffer, qoff, 0);
    enc.setBuffer(keys_buf.buffer, keys_off, 1);
    enc.setBuffer(scratch.buffer, scoreoff, 2);
    enc.setBytes(&pc, @sizeOf(GraphParams), 3);
    enc.dispatchThreadgroups(MTLSize.init((heads * keys + 255) / 256, 1, 1), MTLSize.init(256, 1, 1));
    barrier(enc);
    graphSoftmax(enc, g, scratch, scoreoff, heads, keys);
    enc.setComputePipelineState(g.pipeline_attn1_values);
    enc.setBuffer(scratch.buffer, scoreoff, 0);
    enc.setBuffer(vals_buf.buffer, vals_off, 1);
    enc.setBuffer(scratch.buffer, outoff, 2);
    enc.setBytes(&pc, @sizeOf(GraphParams), 3);
    enc.dispatchThreadgroups(MTLSize.init((d + 255) / 256, 1, 1), MTLSize.init(256, 1, 1));
    barrier(enc);
}

fn align256(x: usize) usize {
    return (x + 255) & ~@as(usize, 255);
}

pub const WhisperGraphLayer = struct {
    ln1_w: []const u8,
    ln1_b: []const u8,
    q_w: []const u8,
    q_b: []const u8,
    k_w: []const u8,
    k_b: []const u8,
    v_w: []const u8,
    v_b: []const u8,
    o_w: []const u8,
    o_b: []const u8,
    ln2_w: []const u8,
    ln2_b: []const u8,
    fc1_w: []const u8,
    fc1_b: []const u8,
    fc2_w: []const u8,
    fc2_b: []const u8,
};

/// Run the Whisper encoder transformer stack as one Metal command graph.
/// `x` is row-major [frames,d]; weights are raw f32 row-major [out,in] tensors.
pub fn whisperEncoderGraph(alloc: std.mem.Allocator, x: []f32, layers: []const WhisperGraphLayer, final_ln_w: []const u8, final_ln_b: []const u8, frames: usize, d: usize, heads: usize, ff: usize, wkind: u32) bool {
    const gemmFn: *const fn (*MTLComputeCommandEncoder, *Gpu, MetalBuf, usize, MetalBuf, usize, usize, usize, usize) void = switch (wkind) {
        0 => graphGemm,
        1 => graphGemmBf16,
        else => graphGemmF16,
    };
    if (!supported or layers.len == 0 or x.len != frames * d or d % heads != 0) return false;
    const g = getGpu(alloc) orelse return false;
    lockGpu();
    defer unlockGpu();
    const dh = d / heads;
    var offs: [9]usize = undefined;
    var cursor: usize = 0;
    inline for (0..7) |i| {
        offs[i] = cursor;
        cursor += align256(frames * d * 4);
    }
    offs[7] = cursor;
    cursor += align256(frames * ff * 4);
    offs[8] = cursor;
    cursor += align256(heads * frames * frames * 4);
    const xoff = offs[0];
    const lnoff = offs[1];
    const qoff = offs[2];
    const koff = offs[3];
    const voff = offs[4];
    const attnoff = offs[5];
    const projoff = offs[6];
    const ffoff = offs[7];
    const scoreoff = offs[8];
    const scratch = getGraphScratch(g, cursor) orelse return false;
    @memcpy(scratch.mapped[xoff .. xoff + x.len * 4], std.mem.sliceAsBytes(x));

    const token = poolPush();
    defer poolPop(token);
    const cb = g.queue.commandBuffer() orelse return false;
    const enc = cb.computeCommandEncoder() orelse return false;
    for (layers) |layer| {
        const lw1 = getWeightBuffer(g, layer.ln1_w) orelse return false;
        const lb1 = getBiasBuffer(g, layer.ln1_b, d) orelse return false;
        const qw = getWeightBuffer(g, layer.q_w) orelse return false;
        const qb = getBiasBuffer(g, layer.q_b, d) orelse return false;
        const kw = getWeightBuffer(g, layer.k_w) orelse return false;
        const kb = getBiasBuffer(g, layer.k_b, d) orelse return false;
        const vw = getWeightBuffer(g, layer.v_w) orelse return false;
        const vb = getBiasBuffer(g, layer.v_b, d) orelse return false;
        const ow = getWeightBuffer(g, layer.o_w) orelse return false;
        const ob = getBiasBuffer(g, layer.o_b, d) orelse return false;
        const lw2 = getWeightBuffer(g, layer.ln2_w) orelse return false;
        const lb2 = getBiasBuffer(g, layer.ln2_b, d) orelse return false;
        const fc1 = getWeightBuffer(g, layer.fc1_w) orelse return false;
        const b1 = getBiasBuffer(g, layer.fc1_b, ff) orelse return false;
        const fc2 = getWeightBuffer(g, layer.fc2_w) orelse return false;
        const b2 = getBiasBuffer(g, layer.fc2_b, d) orelse return false;
        var lnpc = GraphParams{ .rows = @intCast(frames), .cols = @intCast(d), .heads = 0, .dh = 0, .scale = 0, .eps = 1e-5 };
        graphLn(enc, g, scratch, xoff, lnoff, lw1, lb1, &lnpc);
        gemmFn(enc, g, scratch, lnoff, qw, qoff, frames, d, d);
        // Bias tensors are separate Metal allocations, so encode these small ops manually.
        enc.setComputePipelineState(g.pipeline_add_bias);
        enc.setBuffer(scratch.buffer, qoff, 0);
        enc.setBuffer(qb.buffer, 0, 1);
        var bpc = GraphParams{ .rows = @intCast(frames), .cols = @intCast(d), .heads = 0, .dh = 0, .scale = 0, .eps = 0 };
        enc.setBytes(&bpc, @sizeOf(GraphParams), 3);
        enc.dispatchThreadgroups(MTLSize.init((frames * d + 255) / 256, 1, 1), MTLSize.init(256, 1, 1));
        barrier(enc);
        gemmFn(enc, g, scratch, lnoff, kw, koff, frames, d, d);
        enc.setComputePipelineState(g.pipeline_add_bias);
        enc.setBuffer(scratch.buffer, koff, 0);
        enc.setBuffer(kb.buffer, 0, 1);
        enc.setBytes(&bpc, @sizeOf(GraphParams), 3);
        enc.dispatchThreadgroups(MTLSize.init((frames * d + 255) / 256, 1, 1), MTLSize.init(256, 1, 1));
        barrier(enc);
        gemmFn(enc, g, scratch, lnoff, vw, voff, frames, d, d);
        enc.setComputePipelineState(g.pipeline_add_bias);
        enc.setBuffer(scratch.buffer, voff, 0);
        enc.setBuffer(vb.buffer, 0, 1);
        enc.setBytes(&bpc, @sizeOf(GraphParams), 3);
        enc.dispatchThreadgroups(MTLSize.init((frames * d + 255) / 256, 1, 1), MTLSize.init(256, 1, 1));
        barrier(enc);

        var apc = GraphParams{ .rows = @intCast(frames), .cols = @intCast(d), .heads = @intCast(heads), .dh = @intCast(dh), .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(dh))), .eps = 0 };
        enc.setComputePipelineState(g.pipeline_scores);
        enc.setBuffer(scratch.buffer, qoff, 0);
        enc.setBuffer(scratch.buffer, koff, 1);
        enc.setBuffer(scratch.buffer, scoreoff, 2);
        enc.setBytes(&apc, @sizeOf(GraphParams), 3);
        enc.dispatchThreadgroups(MTLSize.init((heads * frames * frames + 255) / 256, 1, 1), MTLSize.init(256, 1, 1));
        barrier(enc);
        graphSoftmax(enc, g, scratch, scoreoff, heads * frames, frames);
        enc.setComputePipelineState(g.pipeline_values);
        enc.setBuffer(scratch.buffer, scoreoff, 0);
        enc.setBuffer(scratch.buffer, voff, 1);
        enc.setBuffer(scratch.buffer, attnoff, 2);
        enc.setBytes(&apc, @sizeOf(GraphParams), 3);
        enc.dispatchThreadgroups(MTLSize.init((frames * d + 255) / 256, 1, 1), MTLSize.init(256, 1, 1));
        barrier(enc);

        gemmFn(enc, g, scratch, attnoff, ow, projoff, frames, d, d);
        enc.setComputePipelineState(g.pipeline_add_bias);
        enc.setBuffer(scratch.buffer, projoff, 0);
        enc.setBuffer(ob.buffer, 0, 1);
        enc.setBytes(&bpc, @sizeOf(GraphParams), 3);
        enc.dispatchThreadgroups(MTLSize.init((frames * d + 255) / 256, 1, 1), MTLSize.init(256, 1, 1));
        barrier(enc);
        graphElement(enc, g.pipeline_add, scratch, xoff, projoff, frames, d, frames * d);
        graphLn(enc, g, scratch, xoff, lnoff, lw2, lb2, &lnpc);
        gemmFn(enc, g, scratch, lnoff, fc1, ffoff, frames, d, ff);
        var fpc = GraphParams{ .rows = @intCast(frames), .cols = @intCast(ff), .heads = 0, .dh = 0, .scale = 0, .eps = 0 };
        enc.setComputePipelineState(g.pipeline_add_bias);
        enc.setBuffer(scratch.buffer, ffoff, 0);
        enc.setBuffer(b1.buffer, 0, 1);
        enc.setBytes(&fpc, @sizeOf(GraphParams), 3);
        enc.dispatchThreadgroups(MTLSize.init((frames * ff + 255) / 256, 1, 1), MTLSize.init(256, 1, 1));
        barrier(enc);
        graphElement(enc, g.pipeline_gelu, scratch, ffoff, ffoff, frames, ff, frames * ff);
        gemmFn(enc, g, scratch, ffoff, fc2, projoff, frames, ff, d);
        enc.setComputePipelineState(g.pipeline_add_bias);
        enc.setBuffer(scratch.buffer, projoff, 0);
        enc.setBuffer(b2.buffer, 0, 1);
        enc.setBytes(&bpc, @sizeOf(GraphParams), 3);
        enc.dispatchThreadgroups(MTLSize.init((frames * d + 255) / 256, 1, 1), MTLSize.init(256, 1, 1));
        barrier(enc);
        graphElement(enc, g.pipeline_add, scratch, xoff, projoff, frames, d, frames * d);
    }
    const flw = getWeightBuffer(g, final_ln_w) orelse return false;
    const flb = getBiasBuffer(g, final_ln_b, d) orelse return false;
    var pc = GraphParams{ .rows = @intCast(frames), .cols = @intCast(d), .heads = 0, .dh = 0, .scale = 0, .eps = 1e-5 };
    graphLn(enc, g, scratch, xoff, lnoff, flw, flb, &pc);
    enc.endEncoding();
    cb.commit();
    cb.waitUntilCompleted();
    if (cb.status() != MTLCommandBufferStatusCompleted) return false;
    @memcpy(std.mem.sliceAsBytes(x), scratch.mapped[lnoff .. lnoff + x.len * 4]);
    return true;
}

fn graphGemvFused(enc: *MTLComputeCommandEncoder, g: *Gpu, scratch: MetalBuf, xoff: usize, weight: MetalBuf, outoff: usize, bias: MetalBuf, residual_off: usize, rows: usize, cols: usize, flags: u32, kind: u32) void {
    var pc = GemvFusedParams{ .n = @intCast(rows), .k = @intCast(cols), .flags = flags };
    const pipe = switch (kind) {
        0 => g.pipeline_gemv_fused,
        1 => g.pipeline_gemv_bf16_fused_gelu,
        else => g.pipeline_gemv_f16_fused,
    };
    enc.setComputePipelineState(pipe);
    enc.setBuffer(scratch.buffer, xoff, 0);
    enc.setBuffer(weight.buffer, 0, 1);
    enc.setBuffer(scratch.buffer, outoff, 2);
    enc.setBytes(&pc, @sizeOf(GemvFusedParams), 3);
    enc.setBuffer(bias.buffer, 0, 4);
    enc.setBuffer(scratch.buffer, residual_off, 5);
    enc.dispatchThreadgroups(MTLSize.init((rows + 7) / 8, 1, 1), MTLSize.init(256, 1, 1));
    barrier(enc);
}

fn graphQkv(enc: *MTLComputeCommandEncoder, g: *Gpu, scratch: MetalBuf, xoff: usize, qw: MetalBuf, kw: MetalBuf, vw: MetalBuf, qoff: usize, kb_out: MetalBuf, kout_off: usize, vb_out: MetalBuf, vout_off: usize, bq: MetalBuf, bk: MetalBuf, bv: MetalBuf, d: usize, kind: u32) void {
    var pc = GemvParams{ .n = @intCast(d), .k = @intCast(d) };
    const pipe = switch (kind) {
        0 => g.pipeline_gemv3,
        1 => g.pipeline_gemv3_bf16,
        else => g.pipeline_gemv3_f16,
    };
    enc.setComputePipelineState(pipe);
    enc.setBuffer(scratch.buffer, xoff, 0);
    enc.setBuffer(qw.buffer, 0, 1);
    enc.setBuffer(kw.buffer, 0, 2);
    enc.setBuffer(vw.buffer, 0, 3);
    enc.setBuffer(scratch.buffer, qoff, 4);
    enc.setBuffer(kb_out.buffer, kout_off, 5);
    enc.setBuffer(vb_out.buffer, vout_off, 6);
    enc.setBytes(&pc, @sizeOf(GemvParams), 7);
    enc.setBuffer(bq.buffer, 0, 8);
    enc.setBuffer(bk.buffer, 0, 9);
    enc.setBuffer(bv.buffer, 0, 10);
    enc.dispatchThreadgroups(MTLSize.init(((d + 7) / 8) * 3, 1, 1), MTLSize.init(256, 1, 1));
    barrier(enc);
}

fn graphAttn1Fused(enc: *MTLComputeCommandEncoder, g: *Gpu, scratch: MetalBuf, qoff: usize, keys_buf: MetalBuf, keys_off: usize, vals_buf: MetalBuf, vals_off: usize, scoreoff: usize, outoff: usize, keys: usize, d: usize, heads: usize, dh: usize) void {
    var pc = GraphParams{ .rows = @intCast(keys), .cols = @intCast(d), .heads = @intCast(heads), .dh = @intCast(dh), .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(dh))), .eps = 0 };
    enc.setComputePipelineState(g.pipeline_attn1_fused);
    enc.setBuffer(scratch.buffer, qoff, 0);
    enc.setBuffer(keys_buf.buffer, keys_off, 1);
    enc.setBuffer(vals_buf.buffer, vals_off, 2);
    enc.setBytes(&pc, @sizeOf(GraphParams), 3);
    enc.setBuffer(scratch.buffer, scoreoff, 4);
    enc.setBuffer(scratch.buffer, outoff, 5);
    enc.dispatchThreadgroups(MTLSize.init(heads, 1, 1), MTLSize.init(256, 1, 1));
    barrier(enc);
}

fn graphRmsNorm(enc: *MTLComputeCommandEncoder, g: *Gpu, scratch: MetalBuf, inoff: usize, outoff: usize, weight: MetalBuf, pc: *const GraphParams) void {
    enc.setComputePipelineState(g.pipeline_rmsnorm);
    enc.setBuffer(scratch.buffer, inoff, 0);
    enc.setBuffer(scratch.buffer, outoff, 1);
    enc.setBuffer(weight.buffer, 0, 2);
    enc.setBytes(pc, @sizeOf(GraphParams), 3);
    enc.setBuffer(scratch.buffer, 0, 4);
    enc.dispatchThreadgroups(MTLSize.init(pc.rows, 1, 1), MTLSize.init(256, 1, 1));
    barrier(enc);
}

fn graphRopeNeoX(enc: *MTLComputeCommandEncoder, g: *Gpu, scratch: MetalBuf, xoff: usize, cosb: MetalBuf, sinb: MetalBuf, rows: usize, cols: usize, heads: usize, dh: usize, rot_dim: usize, pos_offset: usize) void {
    var pc = RopeParams{ .rows = @intCast(rows), .cols = @intCast(cols), .heads = @intCast(heads), .dh = @intCast(dh), .rot_dim = @intCast(rot_dim), .pos_offset = @intCast(pos_offset) };
    enc.setComputePipelineState(g.pipeline_rope_neox);
    enc.setBuffer(scratch.buffer, xoff, 0);
    enc.setBuffer(cosb.buffer, 0, 1);
    enc.setBuffer(sinb.buffer, 0, 2);
    enc.setBytes(&pc, @sizeOf(RopeParams), 3);
    enc.dispatchThreadgroups(MTLSize.init((rows * heads * (rot_dim / 2) + 255) / 256, 1, 1), MTLSize.init(256, 1, 1));
    barrier(enc);
}

fn graphGemvBf16Fused(enc: *MTLComputeCommandEncoder, g: *Gpu, scratch: MetalBuf, xoff: usize, weight: MetalBuf, outoff: usize, bias: MetalBuf, residual_off: usize, rows: usize, cols: usize, flags: u32, kind: u32) void {
    var pc = GemvFusedParams{ .n = @intCast(rows), .k = @intCast(cols), .flags = flags };
    const pipe = switch (kind) {
        0 => g.pipeline_gemv_fused,
        1 => g.pipeline_gemv_bf16_fused,
        else => g.pipeline_gemv_f16_fused,
    };
    enc.setComputePipelineState(pipe);
    enc.setBuffer(scratch.buffer, xoff, 0);
    enc.setBuffer(weight.buffer, 0, 1);
    enc.setBuffer(scratch.buffer, outoff, 2);
    enc.setBytes(&pc, @sizeOf(GemvFusedParams), 3);
    enc.setBuffer(bias.buffer, 0, 4);
    enc.setBuffer(scratch.buffer, residual_off, 5);
    enc.dispatchThreadgroups(MTLSize.init((rows + 7) / 8, 1, 1), MTLSize.init(256, 1, 1));
    barrier(enc);
}

fn graphSwiglu(enc: *MTLComputeCommandEncoder, g: *Gpu, scratch: MetalBuf, gateoff: usize, upoff: usize, outoff: usize, len: usize) void {
    var pc = GraphParams{ .rows = 1, .cols = @intCast(len), .heads = 0, .dh = 0, .scale = 0, .eps = 0 };
    enc.setComputePipelineState(g.pipeline_swiglu);
    enc.setBuffer(scratch.buffer, gateoff, 0);
    enc.setBuffer(scratch.buffer, upoff, 1);
    enc.setBuffer(scratch.buffer, outoff, 2);
    enc.setBytes(&pc, @sizeOf(GraphParams), 3);
    enc.dispatchThreadgroups(MTLSize.init((len + 255) / 256, 1, 1), MTLSize.init(256, 1, 1));
    barrier(enc);
}

fn graphAttn1Gqa(enc: *MTLComputeCommandEncoder, g: *Gpu, scratch: MetalBuf, qoff: usize, keys_buf: MetalBuf, keys_off: usize, vals_buf: MetalBuf, vals_off: usize, scoreoff: usize, outoff: usize, keys: usize, kv_dim: usize, q_heads: usize, dh: usize) void {
    const kv_heads = kv_dim / dh;
    var pc = GraphParams{ .rows = @intCast(keys), .cols = @intCast(kv_dim), .heads = @intCast(q_heads), .dh = @intCast(dh), .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(dh))), .eps = 0 };
    _ = kv_heads;
    enc.setComputePipelineState(g.pipeline_attn1_gqa);
    enc.setBuffer(scratch.buffer, qoff, 0);
    enc.setBuffer(keys_buf.buffer, keys_off, 1);
    enc.setBuffer(vals_buf.buffer, vals_off, 2);
    enc.setBytes(&pc, @sizeOf(GraphParams), 3);
    enc.setBuffer(scratch.buffer, scoreoff, 4);
    enc.setBuffer(scratch.buffer, outoff, 5);
    enc.dispatchThreadgroups(MTLSize.init(q_heads, 1, 1), MTLSize.init(256, 1, 1));
    barrier(enc);
}

pub const MoonshineEncoderGraphLayer = struct {
    ln1_w: []const u8,
    qkv_w: []const u8,
    o_w: []const u8,
    ln2_w: []const u8,
    fc1_w: []const u8,
    fc1_b: []const u8,
    fc2_w: []const u8,
    fc2_b: []const u8,
};

fn graphRope(enc: *MTLComputeCommandEncoder, g: *Gpu, scratch: MetalBuf, xoff: usize, cosb: MetalBuf, sinb: MetalBuf, rows: usize, cols: usize, heads: usize, dh: usize, rot_dim: usize, pos_offset: usize) void {
    var pc = RopeParams{ .rows = @intCast(rows), .cols = @intCast(cols), .heads = @intCast(heads), .dh = @intCast(dh), .rot_dim = @intCast(rot_dim), .pos_offset = @intCast(pos_offset) };
    enc.setComputePipelineState(g.pipeline_rope);
    enc.setBuffer(scratch.buffer, xoff, 0);
    enc.setBuffer(cosb.buffer, 0, 1);
    enc.setBuffer(sinb.buffer, 0, 2);
    enc.setBytes(&pc, @sizeOf(RopeParams), 3);
    enc.dispatchThreadgroups(MTLSize.init((rows * heads * (rot_dim / 2) + 255) / 256, 1, 1), MTLSize.init(256, 1, 1));
    barrier(enc);
}

/// Run the Moonshine encoder transformer stack as one Metal command graph.
/// Input/output `x` is row-major [frames,d]. Weights are raw f32 row-major.
pub fn moonshineEncoderGraph(
    alloc: std.mem.Allocator,
    x: []f32,
    layers: []const MoonshineEncoderGraphLayer,
    final_ln_w: []const u8,
    frames: usize,
    d: usize,
    heads: usize,
    ff: usize,
    rot_dim: usize,
    cos_bytes: []const u8,
    sin_bytes: []const u8,
    eps: f32,    wkind: u32,
) bool {
    const gemmFn: *const fn (*MTLComputeCommandEncoder, *Gpu, MetalBuf, usize, MetalBuf, usize, usize, usize, usize) void = switch (wkind) {
        0 => graphGemm,
        1 => graphGemmBf16,
        else => graphGemmF16,
    };
    if (!supported or layers.len == 0 or x.len != frames * d or d % heads != 0 or rot_dim == 0 or rot_dim % 2 != 0) return false;
    const half_rot = rot_dim / 2;
    if (cos_bytes.len < frames * half_rot * 4 or sin_bytes.len < frames * half_rot * 4) return false;
    const g = getGpu(alloc) orelse return false;
    lockGpu();
    defer unlockGpu();
    const dh = d / heads;
    var off: [10]usize = undefined;
    var cursor: usize = 0;
    off[0] = cursor;
    cursor += align256(frames * d * 4);
    off[1] = cursor;
    cursor += align256(frames * d * 4);
    off[2] = cursor;
    cursor += align256(frames * 3 * d * 4);
    inline for (3..8) |i| {
        off[i] = cursor;
        cursor += align256(frames * d * 4);
    }
    off[8] = cursor;
    cursor += align256(frames * ff * 4);
    off[9] = cursor;
    cursor += align256(heads * frames * frames * 4);
    const xoff = off[0];
    const lnoff = off[1];
    const qkvoff = off[2];
    const qoff = off[3];
    const koff = off[4];
    const voff = off[5];
    const attoff = off[6];
    const projoff = off[7];
    const ffoff = off[8];
    const scoreoff = off[9];
    const scratch = getGraphScratch(g, cursor) orelse return false;
    @memcpy(scratch.mapped[xoff .. xoff + x.len * 4], std.mem.sliceAsBytes(x));
    const zero_d = getBiasBuffer(g, &.{}, d) orelse return false;
    const cosb = getWeightBuffer(g, cos_bytes) orelse return false;
    const sinb = getWeightBuffer(g, sin_bytes) orelse return false;

    const token = poolPush();
    defer poolPop(token);
    const cb = g.queue.commandBuffer() orelse return false;
    const enc = cb.computeCommandEncoder() orelse return false;
    for (layers) |layer| {
        const lw1 = getWeightBuffer(g, layer.ln1_w) orelse return false;
        const qkvw = getWeightBuffer(g, layer.qkv_w) orelse return false;
        const ow = getWeightBuffer(g, layer.o_w) orelse return false;
        const lw2 = getWeightBuffer(g, layer.ln2_w) orelse return false;
        const fc1 = getWeightBuffer(g, layer.fc1_w) orelse return false;
        const b1 = getBiasBuffer(g, layer.fc1_b, ff) orelse return false;
        const fc2 = getWeightBuffer(g, layer.fc2_w) orelse return false;
        const b2 = getBiasBuffer(g, layer.fc2_b, d) orelse return false;

        var lnpc = GraphParams{ .rows = @intCast(frames), .cols = @intCast(d), .heads = 0, .dh = 0, .scale = 0, .eps = eps };
        graphLn(enc, g, scratch, xoff, lnoff, lw1, zero_d, &lnpc);
        gemmFn(enc, g, scratch, lnoff, qkvw, qkvoff, frames, d, 3 * d);

        var upc = GraphParams{ .rows = @intCast(frames), .cols = @intCast(d), .heads = 0, .dh = 0, .scale = 0, .eps = 0 };
        enc.setComputePipelineState(g.pipeline_unpack_qkv);
        enc.setBuffer(scratch.buffer, qkvoff, 0);
        enc.setBuffer(scratch.buffer, qoff, 1);
        enc.setBuffer(scratch.buffer, koff, 2);
        enc.setBuffer(scratch.buffer, voff, 3);
        enc.setBytes(&upc, @sizeOf(GraphParams), 4);
        enc.dispatchThreadgroups(MTLSize.init((frames * d + 255) / 256, 1, 1), MTLSize.init(256, 1, 1));
        barrier(enc);
        graphRope(enc, g, scratch, qoff, cosb, sinb, frames, d, heads, dh, rot_dim, 0);
        graphRope(enc, g, scratch, koff, cosb, sinb, frames, d, heads, dh, rot_dim, 0);

        var apc = GraphParams{ .rows = @intCast(frames), .cols = @intCast(d), .heads = @intCast(heads), .dh = @intCast(dh), .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(dh))), .eps = 0 };
        enc.setComputePipelineState(g.pipeline_scores);
        enc.setBuffer(scratch.buffer, qoff, 0);
        enc.setBuffer(scratch.buffer, koff, 1);
        enc.setBuffer(scratch.buffer, scoreoff, 2);
        enc.setBytes(&apc, @sizeOf(GraphParams), 3);
        enc.dispatchThreadgroups(MTLSize.init((heads * frames * frames + 255) / 256, 1, 1), MTLSize.init(256, 1, 1));
        barrier(enc);
        graphSoftmax(enc, g, scratch, scoreoff, heads * frames, frames);
        enc.setComputePipelineState(g.pipeline_values);
        enc.setBuffer(scratch.buffer, scoreoff, 0);
        enc.setBuffer(scratch.buffer, voff, 1);
        enc.setBuffer(scratch.buffer, attoff, 2);
        enc.setBytes(&apc, @sizeOf(GraphParams), 3);
        enc.dispatchThreadgroups(MTLSize.init((frames * d + 255) / 256, 1, 1), MTLSize.init(256, 1, 1));
        barrier(enc);

        gemmFn(enc, g, scratch, attoff, ow, projoff, frames, d, d);
        graphElement(enc, g.pipeline_add, scratch, xoff, projoff, frames, d, frames * d);
        graphLn(enc, g, scratch, xoff, lnoff, lw2, zero_d, &lnpc);
        gemmFn(enc, g, scratch, lnoff, fc1, ffoff, frames, d, ff);
        graphBias(enc, g, scratch, ffoff, b1, frames, ff);
        graphElement(enc, g.pipeline_gelu, scratch, ffoff, ffoff, frames, ff, frames * ff);
        gemmFn(enc, g, scratch, ffoff, fc2, projoff, frames, ff, d);
        graphBias(enc, g, scratch, projoff, b2, frames, d);
        graphElement(enc, g.pipeline_add, scratch, xoff, projoff, frames, d, frames * d);
    }
    const flw = getWeightBuffer(g, final_ln_w) orelse return false;
    var pc = GraphParams{ .rows = @intCast(frames), .cols = @intCast(d), .heads = 0, .dh = 0, .scale = 0, .eps = eps };
    graphLn(enc, g, scratch, xoff, lnoff, flw, zero_d, &pc);
    enc.endEncoding();
    cb.commit();
    cb.waitUntilCompleted();
    if (cb.status() != MTLCommandBufferStatusCompleted) return false;
    @memcpy(std.mem.sliceAsBytes(x), scratch.mapped[lnoff .. lnoff + x.len * 4]);
    return true;
}

pub const BufferHandle = struct {
    obj: *MTLBuffer,
    mapped: [*]u8,
    size: usize,
};

pub const DecoderBuffers = struct {
    cross_k: BufferHandle,
    cross_v: BufferHandle,
    self_k: BufferHandle,
    self_v: BufferHandle,
};

fn makeHandle(g: *Gpu, size: usize) ?BufferHandle {
    const b = allocateBuffer(g, size) orelse return null;
    return .{ .obj = b.buffer, .mapped = b.mapped, .size = b.size };
}

fn releaseHandle(h: BufferHandle) void {
    releaseObj(h.obj);
}


fn graphFrameCmvn(enc: *MTLComputeCommandEncoder, g: *Gpu, scratch: MetalBuf, xoff: usize, frames: usize, fl: usize, kscale: f32) void {
    var pc = CmvnParams{ .frames = @intCast(frames), .fl = @intCast(fl), .kscale = kscale };
    enc.setComputePipelineState(g.pipeline_frame_cmvn);
    enc.setBuffer(scratch.buffer, xoff, 0);
    enc.setBytes(&pc, @sizeOf(CmvnParams), 1);
    enc.dispatchThreadgroups(MTLSize.init((frames + 63) / 64, 1, 1), MTLSize.init(64, 1, 1));
    barrier(enc);
}

fn graphConv1dCausal(enc: *MTLComputeCommandEncoder, g: *Gpu, scratch: MetalBuf, inoff: usize, weight: MetalBuf, bias: MetalBuf, outoff: usize, coloff: usize, tmpoff: usize, cin: usize, cout: usize, t_in: usize, kernel: usize, stride: usize, pad: usize, t_out: usize) void {
    var pc = Conv1dIm2colParams{ .t_in = @intCast(t_in), .cin = @intCast(cin), .k = @intCast(kernel), .stride = @intCast(stride), .pad = @intCast(pad), .t_out = @intCast(t_out) };
    const total = t_out * cin * kernel;
    enc.setComputePipelineState(g.pipeline_conv1d_im2col);
    enc.setBuffer(scratch.buffer, inoff, 0);
    enc.setBuffer(scratch.buffer, coloff, 1);
    enc.setBytes(&pc, @sizeOf(Conv1dIm2colParams), 2);
    enc.dispatchThreadgroups(MTLSize.init((total + 255) / 256, 1, 1), MTLSize.init(256, 1, 1));
    barrier(enc);
    graphGemm(enc, g, scratch, coloff, weight, tmpoff, t_out, cin * kernel, cout);
    graphBias(enc, g, scratch, tmpoff, bias, t_out, cout);
    graphTransposeTc(enc, g, scratch, tmpoff, outoff, t_out, cout);
}

fn graphAttnWindow(enc: *MTLComputeCommandEncoder, g: *Gpu, scratch: MetalBuf, qoff: usize, koff: usize, voff: usize, scoreoff: usize, outoff: usize, seq: usize, d: usize, heads: usize, dh: usize, left: usize, right: usize) void {
    var pc = WindowAttnParams{ .seq = @intCast(seq), .d = @intCast(d), .heads = @intCast(heads), .dh = @intCast(dh), .left = @intCast(left), .right = @intCast(right), .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(dh))) };
    enc.setComputePipelineState(g.pipeline_attn_window);
    enc.setBuffer(scratch.buffer, qoff, 0);
    enc.setBuffer(scratch.buffer, koff, 1);
    enc.setBuffer(scratch.buffer, voff, 2);
    enc.setBytes(&pc, @sizeOf(WindowAttnParams), 3);
    enc.setBuffer(scratch.buffer, scoreoff, 4);
    enc.setBuffer(scratch.buffer, outoff, 5);
    enc.dispatchThreadgroups(MTLSize.init(seq, heads, 1), MTLSize.init(256, 1, 1));
    barrier(enc);
}

/// Run the Moonshine streaming encoder as one Metal command graph: waveform
/// frames -> CMVN + asinh compression -> linear -> causal convs -> transformer
/// layers with sliding-window attention -> final norm -> + pos_emb. Mirrors
/// the CPU encodeStreaming path.
pub fn moonshineStreamingEncoderGraph(
    alloc: std.mem.Allocator,
    samples: []const f32,
    layers: []const MoonshineEncoderGraphLayer,
    final_ln_w: []const u8,
    lin_w: []const u8,
    conv1_w: []const u8,
    conv1_b: []const u8,
    conv2_w: []const u8,
    conv2_b: []const u8,
    pos_emb: []const u8,
    comp_k: f32,
    frames: usize,
    fl: usize,
    d: usize,
    heads: usize,
    ff: usize,
    eps: f32,
    lefts: []const u32,
    rights: []const u32,
    wkind: u32,
    out: []f32,
) bool {
    const gemmFn: *const fn (*MTLComputeCommandEncoder, *Gpu, MetalBuf, usize, MetalBuf, usize, usize, usize, usize) void = switch (wkind) {
        0 => graphGemm,
        1 => graphGemmBf16,
        else => graphGemmF16,
    };
    if (!supported or layers.len == 0 or frames == 0 or fl == 0 or heads == 0 or d % heads != 0) return false;
    if (lefts.len != layers.len or rights.len != layers.len) return false;
    const dh = d / heads;
    if (dh == 0 or dh > 256) return false;
    const t1 = (frames - 1) / 2 + 1;
    const t2 = (t1 - 1) / 2 + 1;
    if (out.len != t2 * d or samples.len > frames * fl) return false;
    if (lin_w.len != d * fl * 4 or conv1_w.len != 2 * d * d * 5 * 4 or conv2_w.len != d * 2 * d * 5 * 4) return false;
    if (pos_emb.len < t2 * d * 4) return false;
    for (layers, 0..) |_, li| {
        if (lefts[li] == 0 and rights[li] == 0) return false;
    }
    const g = getGpu(alloc) orelse return false;
    lockGpu();
    defer unlockGpu();
    const elems = [17]usize{
        frames * fl,
        frames * d,
        d * frames,
        2 * d * t1,
        t1 * 5 * d,
        d * t2,
        t2 * d,
        t2 * d,
        t2 * 3 * d,
        t2 * d,
        t2 * d,
        t2 * ff,
        t2 * d,
        2 * t2 * d,
        heads * t2 * t2,
        t2 * d,
        2 * d * t1,
    };
    var off: [17]usize = undefined;
    var cursor: usize = 0;
    for (0..17) |i| {
        off[i] = cursor;
        cursor += align256(elems[i] * 4);
    }
    const fxoff = off[0];
    const hoff = off[1];
    const ctoff = off[2];
    const c1off = off[3];
    const coloff = off[4];
    const c2off = off[5];
    const xoff = off[6];
    const hnoff = off[7];
    const qkvoff = off[8];
    const attoff = off[9];
    const tmpoff = off[10];
    const ffoff = off[11];
    const qoff2 = off[12];
    const kvoff = off[13];
    const scoreoff = off[14];
    const peoff = off[15];
    const convtmpoff = off[16];
    const scratch = getGraphScratch(g, cursor) orelse return false;
    @memcpy(scratch.mapped[fxoff..][0..samples.len * 4], std.mem.sliceAsBytes(samples));
    if (frames * fl > samples.len) @memset(scratch.mapped[fxoff + samples.len * 4 ..][0..(frames * fl - samples.len) * 4], 0);
    @memcpy(scratch.mapped[peoff..][0..t2 * d * 4], pos_emb[0..t2 * d * 4]);

    const zero_d = getBiasBuffer(g, &.{}, d) orelse return false;
    const linb = getWeightBuffer(g, lin_w) orelse return false;
    const c1w = getWeightBuffer(g, conv1_w) orelse return false;
    const c1b = getBiasBuffer(g, conv1_b, 2 * d) orelse return false;
    const c2w = getWeightBuffer(g, conv2_w) orelse return false;
    const c2b = getBiasBuffer(g, conv2_b, d) orelse return false;

    const token = poolPush();
    defer poolPop(token);
    const cb = g.queue.commandBuffer() orelse return false;
    const enc = cb.computeCommandEncoder() orelse return false;
    graphFrameCmvn(enc, g, scratch, fxoff, frames, fl, comp_k);
    graphGemm(enc, g, scratch, fxoff, linb, hoff, frames, fl, d);
    graphSilu(enc, g, scratch, hoff, frames * d);
    // Mask the trailing partial frame's embedding like the HF input padding
    // mask (x += -1 * x zeroes the row in place).
    if (samples.len < frames * fl) {
        const last = hoff + (frames - 1) * d * 4;
        graphAddScaled(enc, g, scratch, last, last, d, -1.0);
    }
    graphTransposeTc(enc, g, scratch, hoff, ctoff, frames, d);
    graphConv1dCausal(enc, g, scratch, ctoff, c1w, c1b, c1off, coloff, convtmpoff, d, 2 * d, frames, 5, 2, 4, t1);
    graphSilu(enc, g, scratch, c1off, 2 * d * t1);
    graphConv1dCausal(enc, g, scratch, c1off, c2w, c2b, c2off, coloff, convtmpoff, 2 * d, d, t1, 5, 2, 4, t2);
    graphTransposeCt(enc, g, scratch, c2off, xoff, t2, d);
    var npc = GraphParams{ .rows = @intCast(t2), .cols = @intCast(d), .heads = 0, .dh = 0, .scale = 0, .eps = eps };
    for (layers, 0..) |layer, li| {
        const lw1 = getWeightBuffer(g, layer.ln1_w) orelse return false;
        const qkvw = getWeightBuffer(g, layer.qkv_w) orelse return false;
        const ow = getWeightBuffer(g, layer.o_w) orelse return false;
        const lw2 = getWeightBuffer(g, layer.ln2_w) orelse return false;
        const fc1 = getWeightBuffer(g, layer.fc1_w) orelse return false;
        const b1 = getBiasBuffer(g, layer.fc1_b, ff) orelse return false;
        const fc2 = getWeightBuffer(g, layer.fc2_w) orelse return false;
        const b2 = getBiasBuffer(g, layer.fc2_b, d) orelse return false;
        graphLn(enc, g, scratch, xoff, hnoff, lw1, zero_d, &npc);
        gemmFn(enc, g, scratch, hnoff, qkvw, qkvoff, t2, d, 3 * d);
        graphQkvSplit(enc, g, scratch, qkvoff, qoff2, kvoff, t2, d);
        graphAttnWindow(enc, g, scratch, qoff2, kvoff, kvoff + t2 * d * 4, scoreoff, attoff, t2, d, heads, dh, lefts[li], rights[li]);
        gemmFn(enc, g, scratch, attoff, ow, tmpoff, t2, d, d);
        graphElement(enc, g.pipeline_add, scratch, xoff, tmpoff, t2, d, t2 * d);
        graphLn(enc, g, scratch, xoff, hnoff, lw2, zero_d, &npc);
        gemmFn(enc, g, scratch, hnoff, fc1, ffoff, t2, d, ff);
        graphBias(enc, g, scratch, ffoff, b1, t2, ff);
        graphElement(enc, g.pipeline_gelu, scratch, ffoff, ffoff, t2, ff, t2 * ff);
        gemmFn(enc, g, scratch, ffoff, fc2, tmpoff, t2, ff, d);
        graphBias(enc, g, scratch, tmpoff, b2, t2, d);
        graphElement(enc, g.pipeline_add, scratch, xoff, tmpoff, t2, d, t2 * d);
    }
    const flw = getWeightBuffer(g, final_ln_w) orelse return false;
    graphLn(enc, g, scratch, xoff, hnoff, flw, zero_d, &npc);
    graphElement(enc, g.pipeline_add, scratch, hnoff, peoff, t2, d, t2 * d);
    enc.endEncoding();
    cb.commit();
    cb.waitUntilCompleted();
    if (cb.status() != MTLCommandBufferStatusCompleted) return false;
    @memcpy(std.mem.sliceAsBytes(out), scratch.mapped[hnoff..][0..out.len * 4]);
    return true;
}


pub fn createDecoderBuffers(alloc: std.mem.Allocator, cross_len: usize, self_len: usize) ?DecoderBuffers {
    const g = getGpu(alloc) orelse return null;
    lockGpu();
    defer unlockGpu();
    const ck = makeHandle(g, cross_len) orelse return null;
    const cv = makeHandle(g, cross_len) orelse {
        releaseHandle(ck);
        return null;
    };
    const sk = makeHandle(g, self_len) orelse {
        releaseHandle(ck);
        releaseHandle(cv);
        return null;
    };
    const sv = makeHandle(g, self_len) orelse {
        releaseHandle(ck);
        releaseHandle(cv);
        releaseHandle(sk);
        return null;
    };
    return .{ .cross_k = ck, .cross_v = cv, .self_k = sk, .self_v = sv };
}

pub fn releaseDecoderBuffers(bufs: DecoderBuffers) void {
    releaseHandle(bufs.cross_k);
    releaseHandle(bufs.cross_v);
    releaseHandle(bufs.self_k);
    releaseHandle(bufs.self_v);
}

pub fn writeDecoderBuffer(h: BufferHandle, bytes: []const u8) bool {
    if (bytes.len != h.size) return false;
    @memcpy(h.mapped[0..h.size], bytes);
    return true;
}

fn handleMetalBuf(h: BufferHandle) MetalBuf {
    return .{ .buffer = h.obj, .mapped = h.mapped, .size = h.size, .fp = 0 };
}

pub const KvBuffers = struct {
    self_k: BufferHandle,
    self_v: BufferHandle,
};

pub fn createKvBuffers(alloc: std.mem.Allocator, self_len: usize) ?KvBuffers {
    const g = getGpu(alloc) orelse return null;
    lockGpu();
    defer unlockGpu();
    const sk = makeHandle(g, self_len) orelse return null;
    const sv = makeHandle(g, self_len) orelse {
        releaseHandle(sk);
        return null;
    };
    return .{ .self_k = sk, .self_v = sv };
}

pub fn releaseKvBuffers(bufs: KvBuffers) void {
    releaseHandle(bufs.self_k);
    releaseHandle(bufs.self_v);
}

pub fn writeBufferRegion(h: BufferHandle, dst_offset: usize, bytes: []const u8) bool {
    if (dst_offset + bytes.len > h.size) return false;
    @memcpy(h.mapped[dst_offset .. dst_offset + bytes.len], bytes);
    return true;
}

fn graphGemvQkvBf16(enc: *MTLComputeCommandEncoder, g: *Gpu, scratch: MetalBuf, xoff: usize, wq: MetalBuf, wk: MetalBuf, wv: MetalBuf, qoutoff: usize, kbuf: MetalBuf, koutoff: usize, vbuf: MetalBuf, voutoff: usize, qn: usize, kn: usize, vn: usize, cols: usize, kind: u32) void {
    var pc = QkvGemvParams{ .qn = @intCast(qn), .kn = @intCast(kn), .vn = @intCast(vn), .k = @intCast(cols) };
    const pipe = switch (kind) {
        0 => g.pipeline_gemv_qkv_f32,
        1 => g.pipeline_gemv_qkv_bf16,
        else => g.pipeline_gemv_qkv_f16,
    };
    enc.setComputePipelineState(pipe);
    enc.setBuffer(scratch.buffer, xoff, 0);
    enc.setBuffer(wq.buffer, 0, 1);
    enc.setBuffer(wk.buffer, 0, 2);
    enc.setBuffer(wv.buffer, 0, 3);
    enc.setBuffer(scratch.buffer, qoutoff, 4);
    enc.setBuffer(kbuf.buffer, koutoff, 5);
    enc.setBuffer(vbuf.buffer, voutoff, 6);
    enc.setBytes(&pc, @sizeOf(QkvGemvParams), 7);
    const groups = (qn + 7) / 8 + (kn + 7) / 8 + (vn + 7) / 8;
    enc.dispatchThreadgroups(MTLSize.init(groups, 1, 1), MTLSize.init(256, 1, 1));
    barrier(enc);
}

fn graphGemv2Bf16(enc: *MTLComputeCommandEncoder, g: *Gpu, scratch: MetalBuf, xoff: usize, wa: MetalBuf, wb: MetalBuf, outaoff: usize, outboff: usize, rows: usize, cols: usize, kind: u32) void {
    var pc = GemvParams{ .n = @intCast(rows), .k = @intCast(cols) };
    const pipe = switch (kind) {
        0 => g.pipeline_gemv2_f32,
        1 => g.pipeline_gemv2_bf16,
        else => g.pipeline_gemv2_f16,
    };
    enc.setComputePipelineState(pipe);
    enc.setBuffer(scratch.buffer, xoff, 0);
    enc.setBuffer(wa.buffer, 0, 1);
    enc.setBuffer(wb.buffer, 0, 2);
    enc.setBuffer(scratch.buffer, outaoff, 3);
    enc.setBuffer(scratch.buffer, outboff, 4);
    enc.setBytes(&pc, @sizeOf(GemvParams), 5);
    enc.dispatchThreadgroups(MTLSize.init(2 * ((rows + 7) / 8), 1, 1), MTLSize.init(256, 1, 1));
    barrier(enc);
}

fn graphQkRmsRope(enc: *MTLComputeCommandEncoder, g: *Gpu, scratch: MetalBuf, qoff: usize, kbuf: MetalBuf, koff: usize, qnw: MetalBuf, knw: MetalBuf, cosb: MetalBuf, sinb: MetalBuf, q_heads: usize, kv_heads: usize, hd: usize, pos: usize, eps: f32) void {
    var pc = QkRopeParams{ .q_heads = @intCast(q_heads), .kv_heads = @intCast(kv_heads), .dh = @intCast(hd), .pos = @intCast(pos), .eps = eps };
    enc.setComputePipelineState(g.pipeline_qk_rms_rope);
    enc.setBuffer(scratch.buffer, qoff, 0);
    enc.setBuffer(kbuf.buffer, koff, 1);
    enc.setBuffer(qnw.buffer, 0, 2);
    enc.setBuffer(knw.buffer, 0, 3);
    enc.setBuffer(cosb.buffer, 0, 4);
    enc.setBuffer(sinb.buffer, 0, 5);
    enc.setBytes(&pc, @sizeOf(QkRopeParams), 6);
    enc.dispatchThreadgroups(MTLSize.init(q_heads + kv_heads, 1, 1), MTLSize.init(256, 1, 1));
    barrier(enc);
}

fn graphGemmBf16(enc: *MTLComputeCommandEncoder, g: *Gpu, scratch: MetalBuf, aoff: usize, bw: MetalBuf, coff: usize, m: usize, k: usize, n: usize) void {
    var pc = GemmParams{ .m = @intCast(m), .n = @intCast(n), .k = @intCast(k) };
    enc.setComputePipelineState(g.pipeline_bf16);
    enc.setBuffer(scratch.buffer, aoff, 0);
    enc.setBuffer(bw.buffer, 0, 1);
    enc.setBuffer(scratch.buffer, coff, 2);
    enc.setBytes(&pc, @sizeOf(GemmParams), 3);
    enc.dispatchThreadgroups(MTLSize.init((n + 63) / 64, (m + 63) / 64, 1), MTLSize.init(16, 16, 1));
    barrier(enc);
}
fn graphGemmF16(enc: *MTLComputeCommandEncoder, g: *Gpu, scratch: MetalBuf, aoff: usize, bw: MetalBuf, coff: usize, m: usize, k: usize, n: usize) void {
    var pc = GemmParams{ .m = @intCast(m), .n = @intCast(n), .k = @intCast(k) };
    enc.setComputePipelineState(g.pipeline_f16);
    enc.setBuffer(scratch.buffer, aoff, 0);
    enc.setBuffer(bw.buffer, 0, 1);
    enc.setBuffer(scratch.buffer, coff, 2);
    enc.setBytes(&pc, @sizeOf(GemmParams), 3);
    enc.dispatchThreadgroups(MTLSize.init((n + 63) / 64, (m + 63) / 64, 1), MTLSize.init(16, 16, 1));
    barrier(enc);
}

fn graphAttnPrefillGqa(enc: *MTLComputeCommandEncoder, g: *Gpu, scratch: MetalBuf, qoff: usize, koff: usize, voff: usize, scoreoff: usize, outoff: usize, seq: usize, kv_dim: usize, q_heads: usize, dh: usize) void {
    var pc = GraphParams{ .rows = @intCast(seq), .cols = @intCast(kv_dim), .heads = @intCast(q_heads), .dh = @intCast(dh), .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(dh))), .eps = 0 };
    enc.setComputePipelineState(g.pipeline_attn_prefill_gqa);
    enc.setBuffer(scratch.buffer, qoff, 0);
    enc.setBuffer(scratch.buffer, koff, 1);
    enc.setBuffer(scratch.buffer, voff, 2);
    enc.setBytes(&pc, @sizeOf(GraphParams), 3);
    enc.setBuffer(scratch.buffer, scoreoff, 4);
    enc.setBuffer(scratch.buffer, outoff, 5);
    enc.dispatchThreadgroups(MTLSize.init(seq, q_heads, 1), MTLSize.init(256, 1, 1));
    barrier(enc);
}

fn graphAttnFullGqa(enc: *MTLComputeCommandEncoder, g: *Gpu, scratch: MetalBuf, qoff: usize, koff: usize, voff: usize, scoreoff: usize, outoff: usize, seq: usize, kv_dim: usize, q_heads: usize, dh: usize) void {
    var pc = GraphParams{ .rows = @intCast(seq), .cols = @intCast(kv_dim), .heads = @intCast(q_heads), .dh = @intCast(dh), .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(dh))), .eps = 0 };
    enc.setComputePipelineState(g.pipeline_attn_full_gqa);
    enc.setBuffer(scratch.buffer, qoff, 0);
    enc.setBuffer(scratch.buffer, koff, 1);
    enc.setBuffer(scratch.buffer, voff, 2);
    enc.setBytes(&pc, @sizeOf(GraphParams), 3);
    enc.setBuffer(scratch.buffer, scoreoff, 4);
    enc.setBuffer(scratch.buffer, outoff, 5);
    enc.dispatchThreadgroups(MTLSize.init(seq, q_heads, 1), MTLSize.init(256, 1, 1));
    barrier(enc);
}

fn graphAttnFullGqaTiled(enc: *MTLComputeCommandEncoder, g: *Gpu, scratch: MetalBuf, qoff: usize, koff: usize, voff: usize, scoreoff: usize, outoff: usize, seq: usize, kv_dim: usize, q_heads: usize, dh: usize, block: usize, blen: usize) void {
    var pc = TiledAttnParams{ .seq = @intCast(seq), .cols = @intCast(kv_dim), .heads = @intCast(q_heads), .dh = @intCast(dh), .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(dh))), .block = @intCast(block) };
    enc.setComputePipelineState(g.pipeline_attn_full_gqa_tiled);
    enc.setBuffer(scratch.buffer, qoff, 0);
    enc.setBuffer(scratch.buffer, koff, 1);
    enc.setBuffer(scratch.buffer, voff, 2);
    enc.setBytes(&pc, @sizeOf(TiledAttnParams), 3);
    enc.setBuffer(scratch.buffer, scoreoff, 4);
    enc.setBuffer(scratch.buffer, outoff, 5);
    enc.dispatchThreadgroups(MTLSize.init(blen, q_heads, 1), MTLSize.init(256, 1, 1));
    barrier(enc);
}

fn graphQkvSplit(enc: *MTLComputeCommandEncoder, g: *Gpu, scratch: MetalBuf, qkvoff: usize, qoff: usize, koff: usize, tokens: usize, d: usize) void {
    var pc = GraphParams{ .rows = @intCast(tokens), .cols = @intCast(d), .heads = 0, .dh = 0, .scale = 0, .eps = 0 };
    enc.setComputePipelineState(g.pipeline_qkv_split);
    enc.setBuffer(scratch.buffer, qkvoff, 0);
    enc.setBuffer(scratch.buffer, qoff, 1);
    enc.setBuffer(scratch.buffer, koff, 2);
    enc.setBytes(&pc, @sizeOf(GraphParams), 3);
    enc.dispatchThreadgroups(MTLSize.init((tokens * d + 255) / 256, 1, 1), MTLSize.init(256, 1, 1));
    barrier(enc);
}

fn graphTransposeTc(enc: *MTLComputeCommandEncoder, g: *Gpu, scratch: MetalBuf, inoff: usize, outoff: usize, tokens: usize, channels: usize) void {
    var pc = GraphParams{ .rows = @intCast(tokens), .cols = @intCast(channels), .heads = 0, .dh = 0, .scale = 0, .eps = 0 };
    graph1d(enc, g.pipeline_transpose_tc, scratch, inoff, scratch, outoff, &pc, tokens * channels);
}

fn graphDwConv1d(enc: *MTLComputeCommandEncoder, g: *Gpu, scratch: MetalBuf, inoff: usize, weight: MetalBuf, outoff: usize, zero: MetalBuf, channels: usize, t_in: usize, kernel: usize, stride: usize, pad: usize, t_out: usize) void {
    var pc = DwConvParams{ .channels = @intCast(channels), .t_in = @intCast(t_in), .ksize = @intCast(kernel), .stride = @intCast(stride), .pad = @intCast(pad), .t_out = @intCast(t_out) };
    enc.setComputePipelineState(g.pipeline_dwconv1d);
    enc.setBuffer(scratch.buffer, inoff, 0);
    enc.setBuffer(weight.buffer, 0, 1);
    enc.setBuffer(scratch.buffer, outoff, 2);
    enc.setBytes(&pc, @sizeOf(DwConvParams), 3);
    enc.setBuffer(zero.buffer, 0, 4);
    enc.dispatchThreadgroups(MTLSize.init((channels * t_out + 255) / 256, 1, 1), MTLSize.init(256, 1, 1));
    barrier(enc);
}

fn graphTransposeAddCt(enc: *MTLComputeCommandEncoder, g: *Gpu, scratch: MetalBuf, convoff: usize, resoff: usize, outoff: usize, tokens: usize, channels: usize) void {
    var pc = GraphParams{ .rows = @intCast(tokens), .cols = @intCast(channels), .heads = 0, .dh = 0, .scale = 0, .eps = 0 };
    enc.setComputePipelineState(g.pipeline_transpose_add_ct);
    enc.setBuffer(scratch.buffer, convoff, 0);
    enc.setBuffer(scratch.buffer, resoff, 1);
    enc.setBuffer(scratch.buffer, outoff, 2);
    enc.setBytes(&pc, @sizeOf(GraphParams), 3);
    enc.dispatchThreadgroups(MTLSize.init((tokens * channels + 255) / 256, 1, 1), MTLSize.init(256, 1, 1));
    barrier(enc);
}

fn graphTransposeCt(enc: *MTLComputeCommandEncoder, g: *Gpu, scratch: MetalBuf, inoff: usize, outoff: usize, tokens: usize, channels: usize) void {
    var pc = GraphParams{ .rows = @intCast(tokens), .cols = @intCast(channels), .heads = 0, .dh = 0, .scale = 0, .eps = 0 };
    graph1d(enc, g.pipeline_transpose_ct, scratch, inoff, scratch, outoff, &pc, tokens * channels);
}

fn graphAddScaled(enc: *MTLComputeCommandEncoder, g: *Gpu, scratch: MetalBuf, xoff: usize, yoff: usize, len: usize, scale: f32) void {
    var pc = GraphParams{ .rows = 1, .cols = @intCast(len), .heads = 0, .dh = 0, .scale = scale, .eps = 0 };
    graph1d(enc, g.pipeline_add_scaled, scratch, xoff, scratch, yoff, &pc, len);
}

fn graphGluTransposeCt(enc: *MTLComputeCommandEncoder, g: *Gpu, scratch: MetalBuf, inoff: usize, outoff: usize, tokens: usize, channels: usize) void {
    var pc = GraphParams{ .rows = @intCast(tokens), .cols = @intCast(channels), .heads = 0, .dh = 0, .scale = 0, .eps = 0 };
    graph1d(enc, g.pipeline_glu_transpose_ct, scratch, inoff, scratch, outoff, &pc, tokens * channels);
}

fn graphSilu(enc: *MTLComputeCommandEncoder, g: *Gpu, scratch: MetalBuf, xoff: usize, len: usize) void {
    graphElement(enc, g.pipeline_silu, scratch, xoff, xoff, 1, len, len);
}

pub const SenseSanmGraphLayer = struct {
    norm1_w: []const u8,
    norm1_b: []const u8,
    qkv_w: []const u8,
    qkv_b: []const u8,
    out_w: []const u8,
    out_b: []const u8,
    fsmn_w: []const u8,
    norm2_w: []const u8,
    norm2_b: []const u8,
    ff1_w: []const u8,
    ff1_b: []const u8,
    ff2_w: []const u8,
    ff2_b: []const u8,
};

const SenseOffsets = struct {
    x: usize,
    h: usize,
    qkv: usize,
    q: usize,
    k: usize,
    v: usize,
    vt: usize,
    fsmn_conv: usize,
    fsmn: usize,
    att: usize,
    attn_out: usize,
    h2: usize,
    ff: usize,
    tmp: usize,
    scores: usize,
};

fn graphSanmLayer(enc: *MTLComputeCommandEncoder, g: *Gpu, scratch: MetalBuf, layer: SenseSanmGraphLayer, off: SenseOffsets, zero: MetalBuf, tokens: usize, in_dim: usize, d: usize, heads: usize, ff_dim: usize, kernel: usize, wkind: u32) bool {
    const gemmFn: *const fn (*MTLComputeCommandEncoder, *Gpu, MetalBuf, usize, MetalBuf, usize, usize, usize, usize) void = switch (wkind) {
        0 => graphGemm,
        1 => graphGemmBf16,
        else => graphGemmF16,
    };
    const ln1w = getWeightBuffer(g, layer.norm1_w) orelse return false;
    const ln1b = getWeightBuffer(g, layer.norm1_b) orelse return false;
    const qkvw = getWeightBuffer(g, layer.qkv_w) orelse return false;
    const qkvb = getWeightBuffer(g, layer.qkv_b) orelse return false;
    const outw = getWeightBuffer(g, layer.out_w) orelse return false;
    const outb = getWeightBuffer(g, layer.out_b) orelse return false;
    const fsmnw = getWeightBuffer(g, layer.fsmn_w) orelse return false;
    const ln2w = getWeightBuffer(g, layer.norm2_w) orelse return false;
    const ln2b = getWeightBuffer(g, layer.norm2_b) orelse return false;
    const ff1w = getWeightBuffer(g, layer.ff1_w) orelse return false;
    const ff1b = getWeightBuffer(g, layer.ff1_b) orelse return false;
    const ff2w = getWeightBuffer(g, layer.ff2_w) orelse return false;
    const ff2b = getWeightBuffer(g, layer.ff2_b) orelse return false;
    var npc = GraphParams{ .rows = @intCast(tokens), .cols = @intCast(in_dim), .heads = 0, .dh = 0, .scale = 0, .eps = 1e-5 };
    graphLn(enc, g, scratch, off.x, off.h, ln1w, ln1b, &npc);
    gemmFn(enc, g, scratch, off.h, qkvw, off.qkv, tokens, in_dim, 3 * d);
    graphBias(enc, g, scratch, off.qkv, qkvb, tokens, 3 * d);
    graphQkvSplit(enc, g, scratch, off.qkv, off.q, off.k, tokens, d);
    graphTransposeTc(enc, g, scratch, off.v, off.vt, tokens, d);
    graphDwConv1d(enc, g, scratch, off.vt, fsmnw, off.fsmn_conv, zero, d, tokens, kernel, 1, kernel / 2, tokens);
    graphTransposeAddCt(enc, g, scratch, off.fsmn_conv, off.v, off.fsmn, tokens, d);
    const dh = d / heads;
    graphAttnFullGqa(enc, g, scratch, off.q, off.k, off.v, off.scores, off.att, tokens, d, heads, dh);
    gemmFn(enc, g, scratch, off.att, outw, off.attn_out, tokens, d, d);
    graphBias(enc, g, scratch, off.attn_out, outb, tokens, d);
    graphElement(enc, g.pipeline_add, scratch, off.attn_out, off.fsmn, tokens, d, tokens * d);
    if (in_dim == d) {
        graphElement(enc, g.pipeline_add, scratch, off.x, off.attn_out, tokens, d, tokens * d);
    } else {
        graphCopy(enc, g, scratch, off.attn_out, off.x, tokens * d);
    }
    npc.cols = @intCast(d);
    graphLn(enc, g, scratch, off.x, off.h2, ln2w, ln2b, &npc);
    gemmFn(enc, g, scratch, off.h2, ff1w, off.ff, tokens, d, ff_dim);
    graphBias(enc, g, scratch, off.ff, ff1b, tokens, ff_dim);
    graphElement(enc, g.pipeline_relu, scratch, off.ff, off.ff, tokens, ff_dim, tokens * ff_dim);
    gemmFn(enc, g, scratch, off.ff, ff2w, off.tmp, tokens, ff_dim, d);
    graphBias(enc, g, scratch, off.tmp, ff2b, tokens, d);
    graphElement(enc, g.pipeline_add, scratch, off.x, off.tmp, tokens, d, tokens * d);
    return true;
}

/// Run the complete SenseVoice SAN-M encoder (main blocks, after-norm,
/// tp blocks and tp-norm) as one Metal command graph. Input is the LFR/query
/// feature matrix after scaling and sinusoidal positions.
pub fn senseVoiceEncoderGraph(
    alloc: std.mem.Allocator,
    x_input: []const f32,
    first_layer: SenseSanmGraphLayer,
    layers: []const SenseSanmGraphLayer,
    tp_layers: []const SenseSanmGraphLayer,
    after_norm_w: []const u8,
    after_norm_b: []const u8,
    tp_norm_w: []const u8,
    tp_norm_b: []const u8,
    tokens: usize,
    in_dim: usize,
    d: usize,
    heads: usize,
    ff_dim: usize,
    kernel: usize,
    out: []f32,    wkind: u32,
) bool {
    if (!supported or tokens == 0 or in_dim == 0 or d == 0 or heads == 0 or d % heads != 0 or x_input.len != tokens * in_dim or out.len != tokens * d) return false;
    const dh = d / heads;
    if (dh == 0 or dh > 256 or kernel == 0) return false;
    const g = getGpu(alloc) orelse return false;
    lockGpu();
    defer unlockGpu();

    const x_elems = tokens * @max(in_dim, d);
    const td = tokens * d;
    var cursor: usize = 0;
    var offs = SenseOffsets{
        .x = cursor,
        .h = 0,
        .qkv = 0,
        .q = 0,
        .k = 0,
        .v = 0,
        .vt = 0,
        .fsmn_conv = 0,
        .fsmn = 0,
        .att = 0,
        .attn_out = 0,
        .h2 = 0,
        .ff = 0,
        .tmp = 0,
        .scores = 0,
    };
    cursor += align256(x_elems * 4);
    offs.h = cursor;
    cursor += align256(x_elems * 4);
    offs.qkv = cursor;
    cursor += align256(tokens * 3 * d * 4);
    offs.q = cursor;
    cursor += align256(td * 4);
    offs.k = cursor;
    offs.v = offs.k + td * 4;
    cursor += align256(2 * td * 4);
    offs.vt = cursor;
    cursor += align256(td * 4);
    offs.fsmn_conv = cursor;
    cursor += align256(td * 4);
    offs.fsmn = cursor;
    cursor += align256(td * 4);
    offs.att = cursor;
    cursor += align256(td * 4);
    offs.attn_out = cursor;
    cursor += align256(td * 4);
    offs.h2 = cursor;
    cursor += align256(td * 4);
    offs.ff = cursor;
    cursor += align256(tokens * ff_dim * 4);
    offs.tmp = cursor;
    cursor += align256(td * 4);
    offs.scores = cursor;
    cursor += align256(heads * tokens * tokens * 4);
    const scratch = getGraphScratch(g, cursor) orelse return false;
    @memcpy(scratch.mapped[offs.x .. offs.x + x_input.len * 4], std.mem.sliceAsBytes(x_input));
    const zero = getBiasBuffer(g, &.{}, @max(d, ff_dim)) orelse return false;
    const anw = getWeightBuffer(g, after_norm_w) orelse return false;
    const anb = getWeightBuffer(g, after_norm_b) orelse return false;
    const tnw = getWeightBuffer(g, tp_norm_w) orelse return false;
    const tnb = getWeightBuffer(g, tp_norm_b) orelse return false;

    const token = poolPush();
    defer poolPop(token);
    const cb = g.queue.commandBuffer() orelse return false;
    const enc = cb.computeCommandEncoder() orelse return false;
    if (!graphSanmLayer(enc, g, scratch, first_layer, offs, zero, tokens, in_dim, d, heads, ff_dim, kernel, wkind)) return false;
    for (layers) |layer| {
        if (!graphSanmLayer(enc, g, scratch, layer, offs, zero, tokens, d, d, heads, ff_dim, kernel, wkind)) return false;
    }
    var npc = GraphParams{ .rows = @intCast(tokens), .cols = @intCast(d), .heads = 0, .dh = 0, .scale = 0, .eps = 1e-5 };
    graphLn(enc, g, scratch, offs.x, offs.x, anw, anb, &npc);
    for (tp_layers) |layer| {
        if (!graphSanmLayer(enc, g, scratch, layer, offs, zero, tokens, d, d, heads, ff_dim, kernel, wkind)) return false;
    }
    graphLn(enc, g, scratch, offs.x, offs.x, tnw, tnb, &npc);
    enc.endEncoding();
    cb.commit();
    cb.waitUntilCompleted();
    if (cb.status() != MTLCommandBufferStatusCompleted) return false;
    @memcpy(std.mem.sliceAsBytes(out), scratch.mapped[offs.x .. offs.x + out.len * 4]);
    return true;
}

pub const QwenAudioEncoderGraphLayer = struct {
    ln1_w: []const u8,
    ln1_b: []const u8,
    q_w: []const u8,
    q_b: []const u8,
    k_w: []const u8,
    k_b: []const u8,
    v_w: []const u8,
    v_b: []const u8,
    o_w: []const u8,
    o_b: []const u8,
    ln2_w: []const u8,
    ln2_b: []const u8,
    fc1_w: []const u8,
    fc1_b: []const u8,
    fc2_w: []const u8,
    fc2_b: []const u8,
};

pub const QwenDecoderGraphLayer = struct {
    input_ln_w: []const u8,
    q_w: []const u8,
    k_w: []const u8,
    v_w: []const u8,
    o_w: []const u8,
    q_norm_w: []const u8,
    k_norm_w: []const u8,
    post_ln_w: []const u8,
    gate_w: []const u8,
    up_w: []const u8,
    down_w: []const u8,
};

/// Run the Qwen audio transformer encoder and output projection as one Metal graph.
/// Convolutional frontend/token projection remains on the CPU; `x` is the
/// projected transformer input and `out` receives hidden-size audio embeddings.
pub fn qwenAudioEncoderGraph(
    alloc: std.mem.Allocator,
    x: []const f32,
    layers: []const QwenAudioEncoderGraphLayer,
    ln_post_w: []const u8,
    ln_post_b: []const u8,
    proj1_w: []const u8,
    proj1_b: []const u8,
    proj2_w: []const u8,
    proj2_b: []const u8,
    ntok: usize,
    d: usize,
    heads: usize,
    ff: usize,
    pdim: usize,
    out_d: usize,
    window_tokens: usize,
    out: []f32,    wkind: u32,
) bool {
    const gemmFn: *const fn (*MTLComputeCommandEncoder, *Gpu, MetalBuf, usize, MetalBuf, usize, usize, usize, usize) void = switch (wkind) {
        0 => graphGemm,
        1 => graphGemmBf16,
        else => graphGemmF16,
    };
    if (!supported or layers.len == 0 or ntok == 0 or x.len != ntok * d or out.len != ntok * out_d or heads == 0 or d % heads != 0) return false;
    const dh = d / heads;
    if (dh == 0 or dh > 256) return false;
    const win = if (window_tokens == 0 or window_tokens > ntok) ntok else window_tokens;
    const g = getGpu(alloc) orelse return false;
    lockGpu();
    defer unlockGpu();

    var cursor: usize = 0;
    var off: [11]usize = undefined;
    const elems = [11]usize{
        ntok * d,
        ntok * d,
        ntok * d,
        ntok * d,
        ntok * d,
        ntok * d,
        ntok * d,
        ntok * ff,
        ntok * pdim,
        ntok * out_d,
        heads * win * win,
    };
    for (0..11) |i| {
        off[i] = cursor;
        cursor += align256(elems[i] * 4);
    }
    const xoff = off[0];
    const hoff = off[1];
    const qoff = off[2];
    const koff = off[3];
    const voff = off[4];
    const attoff = off[5];
    const tmpoff = off[6];
    const foff = off[7];
    const midoff = off[8];
    const outoff = off[9];
    const scoreoff = off[10];
    const scratch = getGraphScratch(g, cursor) orelse return false;
    @memcpy(scratch.mapped[xoff .. xoff + x.len * 4], std.mem.sliceAsBytes(x));

    const max_width = @max(@max(d, ff), @max(pdim, out_d));
    const zero = getBiasBuffer(g, &.{}, max_width) orelse return false;
    const biasBuf = struct {
        fn f(gg: *Gpu, bytes: []const u8, width: usize, z: MetalBuf) ?MetalBuf {
            if (bytes.len == width * 4) return getWeightBuffer(gg, bytes);
            if (bytes.len == 0) return z;
            return null;
        }
    }.f;
    const lpw = getWeightBuffer(g, ln_post_w) orelse return false;
    const lpb = biasBuf(g, ln_post_b, d, zero) orelse return false;
    const p1w = getWeightBuffer(g, proj1_w) orelse return false;
    const p1b = biasBuf(g, proj1_b, pdim, zero) orelse return false;
    const p2w = getWeightBuffer(g, proj2_w) orelse return false;
    const p2b = biasBuf(g, proj2_b, out_d, zero) orelse return false;

    const token = poolPush();
    defer poolPop(token);
    const cb = g.queue.commandBuffer() orelse return false;
    const enc = cb.computeCommandEncoder() orelse return false;
    var npc = GraphParams{ .rows = @intCast(ntok), .cols = @intCast(d), .heads = 0, .dh = 0, .scale = 0, .eps = 1e-5 };
    for (layers) |layer| {
        const ln1w = getWeightBuffer(g, layer.ln1_w) orelse return false;
        const ln1b = biasBuf(g, layer.ln1_b, d, zero) orelse return false;
        const qw = getWeightBuffer(g, layer.q_w) orelse return false;
        const qb = biasBuf(g, layer.q_b, d, zero) orelse return false;
        const kw = getWeightBuffer(g, layer.k_w) orelse return false;
        const kb = biasBuf(g, layer.k_b, d, zero) orelse return false;
        const vw = getWeightBuffer(g, layer.v_w) orelse return false;
        const vb = biasBuf(g, layer.v_b, d, zero) orelse return false;
        const ow = getWeightBuffer(g, layer.o_w) orelse return false;
        const ob = biasBuf(g, layer.o_b, d, zero) orelse return false;
        const ln2w = getWeightBuffer(g, layer.ln2_w) orelse return false;
        const ln2b = biasBuf(g, layer.ln2_b, d, zero) orelse return false;
        const fc1w = getWeightBuffer(g, layer.fc1_w) orelse return false;
        const fc1b = biasBuf(g, layer.fc1_b, ff, zero) orelse return false;
        const fc2w = getWeightBuffer(g, layer.fc2_w) orelse return false;
        const fc2b = biasBuf(g, layer.fc2_b, d, zero) orelse return false;

        graphLn(enc, g, scratch, xoff, hoff, ln1w, ln1b, &npc);
        gemmFn(enc, g, scratch, hoff, qw, qoff, ntok, d, d);
        graphBias(enc, g, scratch, qoff, qb, ntok, d);
        gemmFn(enc, g, scratch, hoff, kw, koff, ntok, d, d);
        graphBias(enc, g, scratch, koff, kb, ntok, d);
        gemmFn(enc, g, scratch, hoff, vw, voff, ntok, d, d);
        graphBias(enc, g, scratch, voff, vb, ntok, d);
        var ws: usize = 0;
        while (ws < ntok) {
            const wlen = @min(win, ntok - ws);
            const rowoff = ws * d * 4;
            graphAttnFullGqa(enc, g, scratch, qoff + rowoff, koff + rowoff, voff + rowoff, scoreoff, attoff + rowoff, wlen, d, heads, dh);
            ws += wlen;
        }
        gemmFn(enc, g, scratch, attoff, ow, tmpoff, ntok, d, d);
        graphBias(enc, g, scratch, tmpoff, ob, ntok, d);
        graphElement(enc, g.pipeline_add, scratch, xoff, tmpoff, ntok, d, ntok * d);

        graphLn(enc, g, scratch, xoff, hoff, ln2w, ln2b, &npc);
        gemmFn(enc, g, scratch, hoff, fc1w, foff, ntok, d, ff);
        graphBias(enc, g, scratch, foff, fc1b, ntok, ff);
        graphElement(enc, g.pipeline_gelu, scratch, foff, foff, ntok, ff, ntok * ff);
        gemmFn(enc, g, scratch, foff, fc2w, tmpoff, ntok, ff, d);
        graphBias(enc, g, scratch, tmpoff, fc2b, ntok, d);
        graphElement(enc, g.pipeline_add, scratch, xoff, tmpoff, ntok, d, ntok * d);
    }
    graphLn(enc, g, scratch, xoff, hoff, lpw, lpb, &npc);
    gemmFn(enc, g, scratch, hoff, p1w, midoff, ntok, d, pdim);
    graphBias(enc, g, scratch, midoff, p1b, ntok, pdim);
    graphElement(enc, g.pipeline_gelu, scratch, midoff, midoff, ntok, pdim, ntok * pdim);
    gemmFn(enc, g, scratch, midoff, p2w, outoff, ntok, pdim, out_d);
    graphBias(enc, g, scratch, outoff, p2b, ntok, out_d);
    enc.endEncoding();
    cb.commit();
    cb.waitUntilCompleted();
    if (cb.status() != MTLCommandBufferStatusCompleted) return false;
    @memcpy(std.mem.sliceAsBytes(out), scratch.mapped[outoff .. outoff + out.len * 4]);
    return true;
}

/// Run a Qwen-style causal transformer prefill as one Metal command graph.
/// `x` is updated in place and the GPU/CPU KV cache prefix is populated.
pub fn qwenPrefillGraph(
    alloc: std.mem.Allocator,
    x: []f32,
    layers: []const QwenDecoderGraphLayer,
    gpu_buffers: KvBuffers,
    self_k_host: []f32,
    self_v_host: []f32,
    max_pos: usize,
    seq: usize,
    d: usize,
    q_heads: usize,
    kv_heads: usize,
    hd: usize,
    ff: usize,
    cos_bytes: []const u8,
    sin_bytes: []const u8,
    eps: f32,    wkind: u32,
) bool {
    const gemmFn: *const fn (*MTLComputeCommandEncoder, *Gpu, MetalBuf, usize, MetalBuf, usize, usize, usize, usize) void = switch (wkind) {
        0 => graphGemm,
        1 => graphGemmBf16,
        else => graphGemmF16,
    };
    if (!supported or layers.len == 0 or seq == 0 or seq > max_pos or x.len != seq * d or q_heads == 0 or kv_heads == 0 or q_heads % kv_heads != 0) return false;
    if (hd == 0 or hd > 256 or hd % 2 != 0) return false;
    const q_dim = q_heads * hd;
    const kv_dim = kv_heads * hd;
    if (self_k_host.len != layers.len * max_pos * kv_dim or self_v_host.len != self_k_host.len) return false;
    if (gpu_buffers.self_k.size != self_k_host.len * 4 or gpu_buffers.self_v.size != self_k_host.len * 4) return false;
    const half = hd / 2;
    if (cos_bytes.len < seq * half * 4 or sin_bytes.len < seq * half * 4) return false;
    const g = getGpu(alloc) orelse return false;
    lockGpu();
    defer unlockGpu();

    var off: [10]usize = undefined;
    var cursor: usize = 0;
    inline for (0..10) |i| {
        off[i] = cursor;
        const elems = switch (i) {
            0, 1, 6 => seq * d,
            2, 5 => seq * q_dim,
            3, 4 => seq * kv_dim,
            7, 8 => seq * ff,
            else => q_heads * seq * seq,
        };
        cursor += align256(elems * 4);
    }
    const xoff = off[0];
    const hoff = off[1];
    const qoff = off[2];
    const koff = off[3];
    const voff = off[4];
    const attoff = off[5];
    const tmpoff = off[6];
    const gateoff = off[7];
    const upoff = off[8];
    const scoreoff = off[9];
    const scratch = getGraphScratch(g, cursor) orelse return false;
    const selfkb = handleMetalBuf(gpu_buffers.self_k);
    const selfvb = handleMetalBuf(gpu_buffers.self_v);
    @memcpy(scratch.mapped[xoff .. xoff + x.len * 4], std.mem.sliceAsBytes(x));

    const cosb = getWeightBuffer(g, cos_bytes) orelse return false;
    const sinb = getWeightBuffer(g, sin_bytes) orelse return false;
    const token = poolPush();
    defer poolPop(token);
    const cb = g.queue.commandBuffer() orelse return false;
    const enc = cb.computeCommandEncoder() orelse return false;
    var npc = GraphParams{ .rows = @intCast(seq), .cols = @intCast(d), .heads = 0, .dh = 0, .scale = 0, .eps = eps };
    var qnpc = GraphParams{ .rows = @intCast(seq * q_heads), .cols = @intCast(hd), .heads = 0, .dh = 0, .scale = 0, .eps = eps };
    var knpc = GraphParams{ .rows = @intCast(seq * kv_heads), .cols = @intCast(hd), .heads = 0, .dh = 0, .scale = 0, .eps = eps };
    for (layers, 0..) |layer, li| {
        const lin = getWeightBuffer(g, layer.input_ln_w) orelse return false;
        const qw = getWeightBuffer(g, layer.q_w) orelse return false;
        const kw = getWeightBuffer(g, layer.k_w) orelse return false;
        const vw = getWeightBuffer(g, layer.v_w) orelse return false;
        const ow = getWeightBuffer(g, layer.o_w) orelse return false;
        const qnw = getWeightBuffer(g, layer.q_norm_w) orelse return false;
        const knw = getWeightBuffer(g, layer.k_norm_w) orelse return false;
        const lpw = getWeightBuffer(g, layer.post_ln_w) orelse return false;
        const gatew = getWeightBuffer(g, layer.gate_w) orelse return false;
        const upw = getWeightBuffer(g, layer.up_w) orelse return false;
        const downw = getWeightBuffer(g, layer.down_w) orelse return false;
        const cache_k = li * max_pos * kv_dim * 4;
        const cache_v = li * max_pos * kv_dim * 4;

        graphRmsNorm(enc, g, scratch, xoff, hoff, lin, &npc);
        gemmFn(enc, g, scratch, hoff, qw, qoff, seq, d, q_dim);
        gemmFn(enc, g, scratch, hoff, kw, koff, seq, d, kv_dim);
        gemmFn(enc, g, scratch, hoff, vw, voff, seq, d, kv_dim);
        graphRmsNorm(enc, g, scratch, qoff, qoff, qnw, &qnpc);
        graphRmsNorm(enc, g, scratch, koff, koff, knw, &knpc);
        graphRopeNeoX(enc, g, scratch, qoff, cosb, sinb, seq, q_dim, q_heads, hd, hd, 0);
        graphRopeNeoX(enc, g, scratch, koff, cosb, sinb, seq, kv_dim, kv_heads, hd, hd, 0);
        graphCopyToBuffer(enc, g, scratch, koff, selfkb, cache_k, seq * kv_dim);
        graphCopyToBuffer(enc, g, scratch, voff, selfvb, cache_v, seq * kv_dim);
        graphAttnPrefillGqa(enc, g, scratch, qoff, koff, voff, scoreoff, attoff, seq, kv_dim, q_heads, hd);
        gemmFn(enc, g, scratch, attoff, ow, tmpoff, seq, q_dim, d);
        graphElement(enc, g.pipeline_add, scratch, xoff, tmpoff, seq, d, seq * d);

        graphRmsNorm(enc, g, scratch, xoff, hoff, lpw, &npc);
        gemmFn(enc, g, scratch, hoff, gatew, gateoff, seq, d, ff);
        gemmFn(enc, g, scratch, hoff, upw, upoff, seq, d, ff);
        graphSwiglu(enc, g, scratch, gateoff, upoff, gateoff, seq * ff);
        gemmFn(enc, g, scratch, gateoff, downw, tmpoff, seq, ff, d);
        graphElement(enc, g.pipeline_add, scratch, xoff, tmpoff, seq, d, seq * d);
    }
    enc.endEncoding();
    cb.commit();
    cb.waitUntilCompleted();
    if (cb.status() != MTLCommandBufferStatusCompleted) return false;
    @memcpy(std.mem.sliceAsBytes(x), scratch.mapped[xoff .. xoff + x.len * 4]);
    for (0..layers.len) |li| {
        const elem_off = li * max_pos * kv_dim;
        const byte_off = elem_off * 4;
        const elems = seq * kv_dim;
        @memcpy(std.mem.sliceAsBytes(self_k_host[elem_off..][0..elems]), selfkb.mapped[byte_off .. byte_off + elems * 4]);
        @memcpy(std.mem.sliceAsBytes(self_v_host[elem_off..][0..elems]), selfvb.mapped[byte_off .. byte_off + elems * 4]);
    }
    return true;
}

/// Run one Qwen-style decoder token step as a single Metal command graph.
/// Weights are BF16 row-major [out,in]; activations and KV cache are f32.
pub fn qwenDecoderStepGraph(
    alloc: std.mem.Allocator,
    x_input: []const f32,
    layers: []const QwenDecoderGraphLayer,
    final_ln_w: []const u8,
    head_w: []const u8,
    gpu_buffers: KvBuffers,
    self_k_host: []f32,
    self_v_host: []f32,
    max_pos: usize,
    pos: usize,
    d: usize,
    q_heads: usize,
    kv_heads: usize,
    hd: usize,
    ff: usize,
    cos_bytes: []const u8,
    sin_bytes: []const u8,
    eps: f32,
    logits: []f32,    wkind: u32,
) bool {
    if (!supported or layers.len == 0 or x_input.len != d or pos >= max_pos or q_heads == 0 or kv_heads == 0 or q_heads % kv_heads != 0) return false;
    if (hd == 0 or hd > 256 or hd % 2 != 0 or q_heads * hd == 0) return false;
    const q_dim = q_heads * hd;
    const kv_dim = kv_heads * hd;
    const vocab = logits.len;
    if (vocab == 0 or head_w.len != vocab * d * (if (wkind == 0) @as(usize, 4) else 2)) return false;
    if (self_k_host.len != layers.len * max_pos * kv_dim or self_v_host.len != self_k_host.len) return false;
    if (gpu_buffers.self_k.size != self_k_host.len * 4 or gpu_buffers.self_v.size != self_k_host.len * 4) return false;
    const half = hd / 2;
    if (cos_bytes.len <= pos * half * 4 or sin_bytes.len <= pos * half * 4) return false;
    const g = getGpu(alloc) orelse return false;
    lockGpu();
    defer unlockGpu();
    var off: [11]usize = undefined;
    var cursor: usize = 0;
    off[0] = cursor;
    cursor += align256(d * 4);
    off[1] = cursor;
    cursor += align256(d * 4);
    off[2] = cursor;
    cursor += align256(q_dim * 4);
    off[3] = cursor;
    cursor += align256(kv_dim * 4);
    off[4] = cursor;
    cursor += align256(kv_dim * 4);
    off[5] = cursor;
    cursor += align256(q_dim * 4);
    off[6] = cursor;
    cursor += align256(ff * 4);
    off[7] = cursor;
    cursor += align256(ff * 4);
    off[8] = cursor;
    cursor += align256(ff * 4);
    off[9] = cursor;
    cursor += align256(max_pos * 4);
    off[10] = cursor;
    cursor += align256(vocab * 4);
    const xoff = off[0];
    const hoff = off[1];
    const qoff = off[2];
    const attoff = off[5];
    const gateoff = off[6];
    const upoff = off[7];
    const actoff = off[8];
    const scoreoff = off[9];
    const logitoff = off[10];
    const scratch = getGraphScratch(g, cursor) orelse return false;
    const selfkb = handleMetalBuf(gpu_buffers.self_k);
    const selfvb = handleMetalBuf(gpu_buffers.self_v);
    @memcpy(scratch.mapped[xoff .. xoff + d * 4], std.mem.sliceAsBytes(x_input));

    const max_width = @max(@max(vocab, ff), @max(q_dim, d));
    const zero = getBiasBuffer(g, &.{}, max_width) orelse return false;
    const cosb = getWeightBuffer(g, cos_bytes) orelse return false;
    const sinb = getWeightBuffer(g, sin_bytes) orelse return false;
    const finalw = getWeightBuffer(g, final_ln_w) orelse return false;
    const headb = getWeightBuffer(g, head_w) orelse return false;

    const token = poolPush();
    defer poolPop(token);
    const cb = g.queue.commandBuffer() orelse return false;
    const enc = cb.computeCommandEncoder() orelse return false;
    var npc = GraphParams{ .rows = 1, .cols = @intCast(d), .heads = 0, .dh = 0, .scale = 0, .eps = eps };
    for (layers, 0..) |layer, li| {
        const lin = getWeightBuffer(g, layer.input_ln_w) orelse return false;
        const qw = getWeightBuffer(g, layer.q_w) orelse return false;
        const kw = getWeightBuffer(g, layer.k_w) orelse return false;
        const vw = getWeightBuffer(g, layer.v_w) orelse return false;
        const ow = getWeightBuffer(g, layer.o_w) orelse return false;
        const qnw = getWeightBuffer(g, layer.q_norm_w) orelse return false;
        const knw = getWeightBuffer(g, layer.k_norm_w) orelse return false;
        const lpw = getWeightBuffer(g, layer.post_ln_w) orelse return false;
        const gatew = getWeightBuffer(g, layer.gate_w) orelse return false;
        const upw = getWeightBuffer(g, layer.up_w) orelse return false;
        const downw = getWeightBuffer(g, layer.down_w) orelse return false;

        const layer_selfk = li * max_pos * kv_dim * 4;
        const layer_selfv = li * max_pos * kv_dim * 4;
        const cur_selfk = layer_selfk + pos * kv_dim * 4;
        const cur_selfv = layer_selfv + pos * kv_dim * 4;
        graphRmsNorm(enc, g, scratch, xoff, hoff, lin, &npc);
        graphGemvQkvBf16(enc, g, scratch, hoff, qw, kw, vw, qoff, selfkb, cur_selfk, selfvb, cur_selfv, q_dim, kv_dim, kv_dim, d, wkind);
        graphQkRmsRope(enc, g, scratch, qoff, selfkb, cur_selfk, qnw, knw, cosb, sinb, q_heads, kv_heads, hd, pos, eps);
        graphAttn1Gqa(enc, g, scratch, qoff, selfkb, layer_selfk, selfvb, layer_selfv, scoreoff, attoff, pos + 1, kv_dim, q_heads, hd);
        graphGemvBf16Fused(enc, g, scratch, attoff, ow, xoff, zero, xoff, d, q_dim, 2, wkind);

        graphRmsNorm(enc, g, scratch, xoff, hoff, lpw, &npc);
        graphGemv2Bf16(enc, g, scratch, hoff, gatew, upw, gateoff, upoff, ff, d, wkind);
        graphSwiglu(enc, g, scratch, gateoff, upoff, actoff, ff);
        graphGemvBf16Fused(enc, g, scratch, actoff, downw, xoff, zero, xoff, d, ff, 2, wkind);
    }
    graphRmsNorm(enc, g, scratch, xoff, hoff, finalw, &npc);
    graphGemvBf16Fused(enc, g, scratch, hoff, headb, logitoff, zero, logitoff, vocab, d, 0, wkind);
    enc.endEncoding();
    cb.commit();
    cb.waitUntilCompleted();
    if (cb.status() != MTLCommandBufferStatusCompleted) return false;
    for (0..layers.len) |li| {
        const off_elems = (li * max_pos + pos) * kv_dim;
        const off_bytes = off_elems * 4;
        @memcpy(std.mem.sliceAsBytes(self_k_host[off_elems..][0..kv_dim]), selfkb.mapped[off_bytes .. off_bytes + kv_dim * 4]);
        @memcpy(std.mem.sliceAsBytes(self_v_host[off_elems..][0..kv_dim]), selfvb.mapped[off_bytes .. off_bytes + kv_dim * 4]);
    }
    @memcpy(std.mem.sliceAsBytes(logits), scratch.mapped[logitoff .. logitoff + vocab * 4]);
    return true;
}

pub const NemotronEncoderGraphLayer = struct {
    norm_ff1_w: []const u8,
    norm_ff1_b: []const u8,
    ff1_w1: []const u8,
    ff1_b1: []const u8,
    ff1_w2: []const u8,
    ff1_b2: []const u8,
    norm_att_w: []const u8,
    norm_att_b: []const u8,
    q_w: []const u8,
    q_b: []const u8,
    k_w: []const u8,
    k_b: []const u8,
    v_w: []const u8,
    v_b: []const u8,
    o_w: []const u8,
    o_b: []const u8,
    relk_w: []const u8,
    bias_u: []const u8,
    bias_v: []const u8,
    norm_conv_w: []const u8,
    norm_conv_b: []const u8,
    conv_pw1_w: []const u8,
    conv_dw_w: []const u8,
    conv_dw_b: []const u8,
    conv_norm_w: []const u8,
    conv_norm_b: []const u8,
    conv_pw2_w: []const u8,
    norm_ff2_w: []const u8,
    norm_ff2_b: []const u8,
    ff2_w1: []const u8,
    ff2_b1: []const u8,
    ff2_w2: []const u8,
    ff2_b2: []const u8,
    norm_out_w: []const u8,
    norm_out_b: []const u8,
};

fn graphSiluFfn(
    enc: *MTLComputeCommandEncoder,
    g: *Gpu,
    scratch: MetalBuf,
    xoff: usize,
    hoff: usize,
    midoff: usize,
    tmpoff: usize,
    lnw: MetalBuf,
    lnb: MetalBuf,
    w1: MetalBuf,
    b1: MetalBuf,
    w2: MetalBuf,
    b2: MetalBuf,
    tokens: usize,
    d: usize,
    ff: usize,
    wkind: u32,
) void {
    var npc = GraphParams{ .rows = @intCast(tokens), .cols = @intCast(d), .heads = 0, .dh = 0, .scale = 0, .eps = 1e-5 };
    const gemmFn: *const fn (*MTLComputeCommandEncoder, *Gpu, MetalBuf, usize, MetalBuf, usize, usize, usize, usize) void = switch (wkind) {
        0 => graphGemm,
        1 => graphGemmBf16,
        else => graphGemmF16,
    };
    graphLn(enc, g, scratch, xoff, hoff, lnw, lnb, &npc);
    gemmFn(enc, g, scratch, hoff, w1, midoff, tokens, d, ff);
    graphBias(enc, g, scratch, midoff, b1, tokens, ff);
    graphSilu(enc, g, scratch, midoff, tokens * ff);
    gemmFn(enc, g, scratch, midoff, w2, tmpoff, tokens, ff, d);
    graphBias(enc, g, scratch, tmpoff, b2, tokens, d);
    graphAddScaled(enc, g, scratch, xoff, tmpoff, tokens * d, 0.5);
}

/// Run the Nemotron streaming FastConformer encoder transformer as one Metal
/// command graph. Subsampling and RNNT/prompt projection remain outside the
/// graph. `pe` is the sinusoidal relative-position table with 2*tokens-1 rows.
pub fn nemotronEncoderGraph(
    alloc: std.mem.Allocator,
    x: []const f32,
    pe: []const f32,
    layers: []const NemotronEncoderGraphLayer,
    tokens: usize,
    d: usize,
    heads: usize,
    ff: usize,
    conv_kernel: usize,
    chunk: usize,
    left_chunks: usize,
    wkind: u32,
    conv_ln: bool,
    conv_pad: usize,
    out: []f32,
) bool {
    if (!supported or layers.len == 0 or tokens == 0 or x.len != tokens * d or out.len != tokens * d) return false;
    if (d == 0 or heads == 0 or d % heads != 0 or ff == 0 or conv_kernel == 0 or chunk == 0) return false;
    const dh = d / heads;
    if (dh == 0 or dh > 256) return false;
    const pe_rows = 2 * tokens - 1;
    if (pe.len != pe_rows * d) return false;
    const blk: usize = @min(512, @max(32, (64 * 1024 * 1024) / @max(heads * tokens * 4, 1)));
    const g = getGpu(alloc) orelse return false;
    lockGpu();
    defer unlockGpu();

    var off: [15]usize = undefined;
    var cursor: usize = 0;
    const elems = [15]usize{
        tokens * d, // x
        tokens * d, // h
        tokens * d, // q
        tokens * d, // k
        tokens * d, // v
        tokens * d, // attention output
        tokens * d, // tmp / norm output
        tokens * ff, // feed-forward hidden
        pe_rows * d, // relative-position input table
        pe_rows * d, // projected relative K
        tokens * 2 * d, // conv pointwise output
        tokens * d, // GLU depthwise input, channel-major
        tokens * d, // depthwise output, channel-major
        tokens * d, // conv projection output
        heads * blk * tokens, // attention scores (query-block tiled)
    };
    for (0..15) |i| {
        off[i] = cursor;
        cursor += align256(elems[i] * 4);
    }
    const xoff = off[0];
    const hoff = off[1];
    const qoff = off[2];
    const koff = off[3];
    const voff = off[4];
    const attoff = off[5];
    const tmpoff = off[6];
    const ffmidoff = off[7];
    const peoff = off[8];
    const relkoff = off[9];
    const pw1off = off[10];
    const gluoff = off[11];
    const dwoutoff = off[12];
    const convoutoff = off[13];
    const scoreoff = off[14];
    const scratch = getGraphScratch(g, cursor) orelse return false;
    @memcpy(scratch.mapped[xoff .. xoff + x.len * 4], std.mem.sliceAsBytes(x));
    @memcpy(scratch.mapped[peoff .. peoff + pe.len * 4], std.mem.sliceAsBytes(pe));

    const zero = getBiasBuffer(g, &.{}, @max(d, ff)) orelse return false;
    const biasBuf = struct {
        fn f(gg: *Gpu, bytes: []const u8, width: usize, z: MetalBuf) ?MetalBuf {
            if (bytes.len == width * 4) return getWeightBuffer(gg, bytes);
            if (bytes.len == 0) return z;
            return null;
        }
    }.f;

    const token = poolPush();
    defer poolPop(token);
    const cb = g.queue.commandBuffer() orelse return false;
    const enc = cb.computeCommandEncoder() orelse return false;
    var npc = GraphParams{ .rows = @intCast(tokens), .cols = @intCast(d), .heads = 0, .dh = 0, .scale = 0, .eps = 1e-5 };
    for (layers) |layer| {
        const nf1w = getWeightBuffer(g, layer.norm_ff1_w) orelse return false;
        const nf1b = biasBuf(g, layer.norm_ff1_b, d, zero) orelse return false;
        const f1w1 = getWeightBuffer(g, layer.ff1_w1) orelse return false;
        const f1b1 = biasBuf(g, layer.ff1_b1, ff, zero) orelse return false;
        const f1w2 = getWeightBuffer(g, layer.ff1_w2) orelse return false;
        const f1b2 = biasBuf(g, layer.ff1_b2, d, zero) orelse return false;
        const natw = getWeightBuffer(g, layer.norm_att_w) orelse return false;
        const natb = biasBuf(g, layer.norm_att_b, d, zero) orelse return false;
        const qw = getWeightBuffer(g, layer.q_w) orelse return false;
        const qb = biasBuf(g, layer.q_b, d, zero) orelse return false;
        const kw = getWeightBuffer(g, layer.k_w) orelse return false;
        const kb = biasBuf(g, layer.k_b, d, zero) orelse return false;
        const vw = getWeightBuffer(g, layer.v_w) orelse return false;
        const vb = biasBuf(g, layer.v_b, d, zero) orelse return false;
        const ow = getWeightBuffer(g, layer.o_w) orelse return false;
        const ob = biasBuf(g, layer.o_b, d, zero) orelse return false;
        const relkw = getWeightBuffer(g, layer.relk_w) orelse return false;
        const biasu = getWeightBuffer(g, layer.bias_u) orelse return false;
        const biasv = getWeightBuffer(g, layer.bias_v) orelse return false;
        const ncw = getWeightBuffer(g, layer.norm_conv_w) orelse return false;
        const ncb = biasBuf(g, layer.norm_conv_b, d, zero) orelse return false;
        const pw1w = getWeightBuffer(g, layer.conv_pw1_w) orelse return false;
        const dww = getWeightBuffer(g, layer.conv_dw_w) orelse return false;
        const dwb = biasBuf(g, layer.conv_dw_b, d, zero) orelse return false;
        const cnw = getWeightBuffer(g, layer.conv_norm_w) orelse return false;
        const cnb = biasBuf(g, layer.conv_norm_b, d, zero) orelse return false;
        const pw2w = getWeightBuffer(g, layer.conv_pw2_w) orelse return false;
        const nf2w = getWeightBuffer(g, layer.norm_ff2_w) orelse return false;
        const nf2b = biasBuf(g, layer.norm_ff2_b, d, zero) orelse return false;
        const f2w1 = getWeightBuffer(g, layer.ff2_w1) orelse return false;
        const f2b1 = biasBuf(g, layer.ff2_b1, ff, zero) orelse return false;
        const f2w2 = getWeightBuffer(g, layer.ff2_w2) orelse return false;
        const f2b2 = biasBuf(g, layer.ff2_b2, d, zero) orelse return false;
        const now = getWeightBuffer(g, layer.norm_out_w) orelse return false;
        const nob = biasBuf(g, layer.norm_out_b, d, zero) orelse return false;

        const gemmFn: *const fn (*MTLComputeCommandEncoder, *Gpu, MetalBuf, usize, MetalBuf, usize, usize, usize, usize) void = switch (wkind) {
            0 => graphGemm,
            1 => graphGemmBf16,
            else => graphGemmF16,
        };
        graphSiluFfn(enc, g, scratch, xoff, hoff, ffmidoff, tmpoff, nf1w, nf1b, f1w1, f1b1, f1w2, f1b2, tokens, d, ff, wkind);

        graphLn(enc, g, scratch, xoff, hoff, natw, natb, &npc);
        gemmFn(enc, g, scratch, hoff, qw, qoff, tokens, d, d);
        graphBias(enc, g, scratch, qoff, qb, tokens, d);
        gemmFn(enc, g, scratch, hoff, kw, koff, tokens, d, d);
        graphBias(enc, g, scratch, koff, kb, tokens, d);
        gemmFn(enc, g, scratch, hoff, vw, voff, tokens, d, d);
        graphBias(enc, g, scratch, voff, vb, tokens, d);
        gemmFn(enc, g, scratch, peoff, relkw, relkoff, pe_rows, d, d);
        {
            var qs: usize = 0;
            while (qs < tokens) : (qs += blk) {
                const bl = @min(blk, tokens - qs);
                graphAttnRelChunk(enc, g, scratch, qoff + qs * d * 4, koff, voff, relkoff, biasu, biasv, scoreoff, attoff + qs * d * 4, tokens, d, heads, dh, chunk, left_chunks, qs, blk, bl);
            }
        }
        gemmFn(enc, g, scratch, attoff, ow, tmpoff, tokens, d, d);
        graphBias(enc, g, scratch, tmpoff, ob, tokens, d);
        graphAddScaled(enc, g, scratch, xoff, tmpoff, tokens * d, 1.0);

        graphLn(enc, g, scratch, xoff, hoff, ncw, ncb, &npc);
        gemmFn(enc, g, scratch, hoff, pw1w, pw1off, tokens, d, 2 * d);
        graphGluTransposeCt(enc, g, scratch, pw1off, gluoff, tokens, d);
        graphDwConv1d(enc, g, scratch, gluoff, dww, dwoutoff, dwb, d, tokens, conv_kernel, 1, conv_pad, tokens);
        graphTransposeCt(enc, g, scratch, dwoutoff, hoff, tokens, d);
        if (conv_ln) {
            graphLn(enc, g, scratch, hoff, tmpoff, cnw, cnb, &npc);
            graphSilu(enc, g, scratch, tmpoff, tokens * d);
            gemmFn(enc, g, scratch, tmpoff, pw2w, convoutoff, tokens, d, d);
        } else {
            graphSilu(enc, g, scratch, hoff, tokens * d);
            gemmFn(enc, g, scratch, hoff, pw2w, convoutoff, tokens, d, d);
        }
        graphAddScaled(enc, g, scratch, xoff, convoutoff, tokens * d, 1.0);

        graphSiluFfn(enc, g, scratch, xoff, hoff, ffmidoff, tmpoff, nf2w, nf2b, f2w1, f2b1, f2w2, f2b2, tokens, d, ff, wkind);
        graphLn(enc, g, scratch, xoff, tmpoff, now, nob, &npc);
        graphCopy(enc, g, scratch, tmpoff, xoff, tokens * d);
    }
    enc.endEncoding();
    cb.commit();
    cb.waitUntilCompleted();
    if (cb.status() != MTLCommandBufferStatusCompleted) return false;
    @memcpy(std.mem.sliceAsBytes(out), scratch.mapped[xoff .. xoff + out.len * 4]);
    return true;
}

pub const CohereDecoderGraphLayer = struct {
    self_norm_w: []const u8,
    q_w: []const u8,
    k_w: []const u8,
    v_w: []const u8,
    o_w: []const u8,
    q_norm_w: []const u8,
    k_norm_w: []const u8,
    cross_norm_w: []const u8,
    cq_w: []const u8,
    co_w: []const u8,
    cq_norm_w: []const u8,
    ffn_norm_w: []const u8,
    gate_w: []const u8,
    up_w: []const u8,
    down_w: []const u8,
};

fn graphAttnRelChunk(enc: *MTLComputeCommandEncoder, g: *Gpu, scratch: MetalBuf, qoff: usize, koff: usize, voff: usize, relkoff: usize, biasu: MetalBuf, biasv: MetalBuf, scoreoff: usize, outoff: usize, seq: usize, d: usize, heads: usize, dh: usize, chunk: usize, left_chunks: usize, q_start: usize, block: usize, blen: usize) void {
    var pc = RelAttnParams{ .seq = @intCast(seq), .d = @intCast(d), .heads = @intCast(heads), .dh = @intCast(dh), .chunk = @intCast(chunk), .left_chunks = @intCast(left_chunks), .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(dh))), .q_start = @intCast(q_start), .block = @intCast(block) };
    enc.setComputePipelineState(g.pipeline_attn_rel_chunk);
    enc.setBuffer(scratch.buffer, qoff, 0);
    enc.setBuffer(scratch.buffer, koff, 1);
    enc.setBuffer(scratch.buffer, voff, 2);
    enc.setBytes(&pc, @sizeOf(RelAttnParams), 3);
    enc.setBuffer(scratch.buffer, scoreoff, 4);
    enc.setBuffer(scratch.buffer, outoff, 5);
    enc.setBuffer(scratch.buffer, relkoff, 6);
    enc.setBuffer(biasu.buffer, 0, 7);
    enc.setBuffer(biasv.buffer, 0, 8);
    enc.dispatchThreadgroups(MTLSize.init(blen, heads, 1), MTLSize.init(256, 1, 1));
    barrier(enc);
}

pub const CohereEncoderGraphLayer = struct {
    ln_ff1_w: []const u8,
    ff1_gate_w: []const u8,
    ff1_gate_b: []const u8,
    ff1_up_w: []const u8,
    ff1_up_b: []const u8,
    ff1_down_w: []const u8,
    ff1_down_b: []const u8,
    ln_att_w: []const u8,
    q_w: []const u8,
    k_w: []const u8,
    v_w: []const u8,
    o_w: []const u8,
    o_b: []const u8,
    q_norm_w: []const u8,
    k_norm_w: []const u8,
    ln_conv_w: []const u8,
    pw1_w: []const u8,
    pw1_b: []const u8,
    dw_w: []const u8,
    dw_b: []const u8,
    pw2_w: []const u8,
    pw2_b: []const u8,
    ln_ff2_w: []const u8,
    ff2_gate_w: []const u8,
    ff2_gate_b: []const u8,
    ff2_up_w: []const u8,
    ff2_up_b: []const u8,
    ff2_down_w: []const u8,
    ff2_down_b: []const u8,
};

fn graphCohereFfn(
    enc: *MTLComputeCommandEncoder,
    g: *Gpu,
    scratch: MetalBuf,
    xoff: usize,
    hoff: usize,
    gateoff: usize,
    upoff: usize,
    actoff: usize,
    tmpoff: usize,
    lnw: MetalBuf,
    gatew: MetalBuf,
    gateb: MetalBuf,
    upw: MetalBuf,
    upb: MetalBuf,
    downw: MetalBuf,
    downb: MetalBuf,
    tokens: usize,
    d: usize,
    ff: usize,
    eps: f32,
    residual_scale: f32,
    wkind: u32,
) void {
    var npc = GraphParams{ .rows = @intCast(tokens), .cols = @intCast(d), .heads = 0, .dh = 0, .scale = 0, .eps = eps };
    const gemmFn: *const fn (*MTLComputeCommandEncoder, *Gpu, MetalBuf, usize, MetalBuf, usize, usize, usize, usize) void = switch (wkind) {
        0 => graphGemm,
        1 => graphGemmBf16,
        else => graphGemmF16,
    };
    graphRmsNorm(enc, g, scratch, xoff, hoff, lnw, &npc);
    gemmFn(enc, g, scratch, hoff, gatew, gateoff, tokens, d, ff);
    graphBias(enc, g, scratch, gateoff, gateb, tokens, ff);
    gemmFn(enc, g, scratch, hoff, upw, upoff, tokens, d, ff);
    graphBias(enc, g, scratch, upoff, upb, tokens, ff);
    graphSwiglu(enc, g, scratch, gateoff, upoff, actoff, tokens * ff);
    gemmFn(enc, g, scratch, actoff, downw, tmpoff, tokens, ff, d);
    graphBias(enc, g, scratch, tmpoff, downb, tokens, d);
    graphAddScaled(enc, g, scratch, xoff, tmpoff, tokens * d, residual_scale);
}

/// Run the Cohere Conformer encoder transformer as one Metal command graph.
/// The convolutional subsampling frontend remains outside this graph; `x` is
/// already projected to d_model. Weights are BF16 row-major [out,in], while
/// norms/biases/activations are f32.

pub const NemotronLstmGraphLayer = struct {
    w_ih: []const u8,
    b_ih: []const u8,
    w_hh: []const u8,
    b_hh: []const u8,
};

fn graphLstmGates(enc: *MTLComputeCommandEncoder, g: *Gpu, scratch: MetalBuf, gatesoff: usize, coff: usize, hoff: usize, hd: usize) void {
    var pc = GemvParams{ .n = @intCast(hd), .k = 0 };
    enc.setComputePipelineState(g.pipeline_lstm_gates);
    enc.setBuffer(scratch.buffer, gatesoff, 0);
    enc.setBuffer(scratch.buffer, coff, 1);
    enc.setBuffer(scratch.buffer, hoff, 2);
    enc.setBytes(&pc, @sizeOf(GemvParams), 3);
    enc.dispatchThreadgroups(MTLSize.init((hd + 255) / 256, 1, 1), MTLSize.init(256, 1, 1));
    barrier(enc);
}

fn graphAddRelu(enc: *MTLComputeCommandEncoder, g: *Gpu, scratch: MetalBuf, aoff: usize, boff: usize, outoff: usize, n: usize) void {
    var pc = GemvParams{ .n = @intCast(n), .k = 0 };
    enc.setComputePipelineState(g.pipeline_add_relu);
    enc.setBuffer(scratch.buffer, aoff, 0);
    enc.setBuffer(scratch.buffer, boff, 1);
    enc.setBuffer(scratch.buffer, outoff, 2);
    enc.setBytes(&pc, @sizeOf(GemvParams), 3);
    enc.dispatchThreadgroups(MTLSize.init((n + 255) / 256, 1, 1), MTLSize.init(256, 1, 1));
    barrier(enc);
}

/// One RNNT prediction-network (LSTM) step as a Metal graph. State h/c are
/// copied in from and back to host buffers each step (they are tiny).
pub fn nemotronLstmStepGraph(
    alloc: std.mem.Allocator,
    input: []const f32,
    layers: []const NemotronLstmGraphLayer,
    proj_w: []const u8,
    proj_b: []const u8,
    h_host: []f32,
    c_host: []f32,
    hd: usize,
    wkind: u32,
    out: []f32,
) bool {
    if (!supported or layers.len == 0 or hd == 0 or input.len != hd or out.len != hd) return false;
    if (h_host.len != layers.len * hd or c_host.len != h_host.len) return false;
    const g = getGpu(alloc) orelse return false;
    lockGpu();
    defer unlockGpu();
    const elems = [5]usize{ hd, 4 * hd, layers.len * hd, layers.len * hd, hd };
    var off: [5]usize = undefined;
    var cursor: usize = 0;
    for (0..5) |i| {
        off[i] = cursor;
        cursor += align256(elems[i] * 4);
    }
    const inoff = off[0];
    const gatesoff = off[1];
    const hoff = off[2];
    const coff = off[3];
    const outoff = off[4];
    const scratch = getGraphScratch(g, cursor) orelse return false;
    @memcpy(scratch.mapped[inoff..][0..hd * 4], std.mem.sliceAsBytes(input));
    @memcpy(scratch.mapped[hoff..][0..h_host.len * 4], std.mem.sliceAsBytes(h_host));
    @memcpy(scratch.mapped[coff..][0..c_host.len * 4], std.mem.sliceAsBytes(c_host));
    const projb = getBiasBuffer(g, proj_b, hd) orelse return false;
    const projw = getWeightBuffer(g, proj_w) orelse return false;
    const token = poolPush();
    defer poolPop(token);
    const cb = g.queue.commandBuffer() orelse return false;
    const enc = cb.computeCommandEncoder() orelse return false;
    for (layers, 0..) |layer, li| {
        const wih = getWeightBuffer(g, layer.w_ih) orelse return false;
        const bih = getBiasBuffer(g, layer.b_ih, 4 * hd) orelse return false;
        const whh = getWeightBuffer(g, layer.w_hh) orelse return false;
        const bhh = getBiasBuffer(g, layer.b_hh, 4 * hd) orelse return false;
        const xoff = if (li == 0) inoff else hoff + (li - 1) * hd * 4;
        graphGemvFused(enc, g, scratch, xoff, wih, gatesoff, bih, gatesoff, 4 * hd, hd, 0, wkind);
        graphGemvFused(enc, g, scratch, hoff + li * hd * 4, whh, gatesoff, bhh, gatesoff, 4 * hd, hd, 2, wkind);
        graphLstmGates(enc, g, scratch, gatesoff, coff + li * hd * 4, hoff + li * hd * 4, hd);
    }
    graphGemvFused(enc, g, scratch, hoff + (layers.len - 1) * hd * 4, projw, outoff, projb, outoff, hd, hd, 0, wkind);
    enc.endEncoding();
    cb.commit();
    cb.waitUntilCompleted();
    if (cb.status() != MTLCommandBufferStatusCompleted) return false;
    @memcpy(std.mem.sliceAsBytes(h_host), scratch.mapped[hoff..][0..h_host.len * 4]);
    @memcpy(std.mem.sliceAsBytes(c_host), scratch.mapped[coff..][0..c_host.len * 4]);
    @memcpy(std.mem.sliceAsBytes(out), scratch.mapped[outoff..][0..out.len * 4]);
    return true;
}

/// RNNT joint network for one encoder frame: relu(enc + dec) then the joint
/// projection to vocab logits, as one Metal graph.
pub fn nemotronJointGraph(
    alloc: std.mem.Allocator,
    enc_row: []const f32,
    dec: []const f32,
    joint_w: []const u8,
    joint_b: []const u8,
    hd: usize,
    wkind: u32,
    logits: []f32,
) bool {
    if (!supported or hd == 0 or enc_row.len != hd or dec.len != hd or logits.len == 0) return false;
    const vocab = logits.len;
    const g = getGpu(alloc) orelse return false;
    lockGpu();
    defer unlockGpu();
    const elems = [4]usize{ hd, hd, hd, vocab };
    var off: [4]usize = undefined;
    var cursor: usize = 0;
    for (0..4) |i| {
        off[i] = cursor;
        cursor += align256(elems[i] * 4);
    }
    const encoff = off[0];
    const decoff = off[1];
    const jinoff = off[2];
    const logitoff = off[3];
    const scratch = getGraphScratch(g, cursor) orelse return false;
    @memcpy(scratch.mapped[encoff..][0..hd * 4], std.mem.sliceAsBytes(enc_row));
    @memcpy(scratch.mapped[decoff..][0..hd * 4], std.mem.sliceAsBytes(dec));
    const jw = getWeightBuffer(g, joint_w) orelse return false;
    const jb = getBiasBuffer(g, joint_b, vocab) orelse return false;
    const token = poolPush();
    defer poolPop(token);
    const cb = g.queue.commandBuffer() orelse return false;
    const enc = cb.computeCommandEncoder() orelse return false;
    graphAddRelu(enc, g, scratch, encoff, decoff, jinoff, hd);
    graphGemvFused(enc, g, scratch, jinoff, jw, logitoff, jb, logitoff, vocab, hd, 0, wkind);
    enc.endEncoding();
    cb.commit();
    cb.waitUntilCompleted();
    if (cb.status() != MTLCommandBufferStatusCompleted) return false;
    @memcpy(std.mem.sliceAsBytes(logits), scratch.mapped[logitoff..][0..logits.len * 4]);
    return true;
}



pub const OmniasrGraphLayer = struct {
    ln1_w: []const u8,
    ln1_b: []const u8,
    q_w: []const u8,
    q_b: []const u8,
    k_w: []const u8,
    k_b: []const u8,
    v_w: []const u8,
    v_b: []const u8,
    o_w: []const u8,
    o_b: []const u8,
    ln2_w: []const u8,
    ln2_b: []const u8,
    fc1_w: []const u8,
    fc1_b: []const u8,
    fc2_w: []const u8,
    fc2_b: []const u8,
};

/// OmniASR audio transformer encoder (pre-norm layers) as one Metal graph.
/// Input `x` is the projected waveform frontend output [tokens][d] with the
/// convolutional positional embedding already added.
pub fn omniasrEncoderGraph(
    alloc: std.mem.Allocator,
    x: []const f32,
    layers: []const OmniasrGraphLayer,
    final_ln_w: []const u8,
    final_ln_b: []const u8,
    tokens: usize,
    d: usize,
    heads: usize,
    ff: usize,
    eps: f32,
    wkind: u32,
    out: []f32,
) bool {
    const gemmFn: *const fn (*MTLComputeCommandEncoder, *Gpu, MetalBuf, usize, MetalBuf, usize, usize, usize, usize) void = switch (wkind) {
        0 => graphGemm,
        1 => graphGemmBf16,
        else => graphGemmF16,
    };
    if (!supported or layers.len == 0 or tokens == 0 or x.len != tokens * d or out.len != tokens * d) return false;
    if (d == 0 or heads == 0 or d % heads != 0) return false;
    const dh = d / heads;
    if (dh == 0 or dh > 256 or dh % 2 != 0) return false;
    const blk: usize = @min(512, @max(32, (64 * 1024 * 1024) / @max(heads * tokens * 4, 1)));
    const g = getGpu(alloc) orelse return false;
    lockGpu();
    defer unlockGpu();
    const elems = [9]usize{
        tokens * d,
        tokens * d,
        tokens * d,
        tokens * d,
        tokens * d,
        tokens * d,
        tokens * d,
        tokens * ff,
        heads * blk * tokens,
    };
    var off: [9]usize = undefined;
    var cursor: usize = 0;
    for (0..9) |i| {
        off[i] = cursor;
        cursor += align256(elems[i] * 4);
    }
    const xoff = off[0];
    const hoff = off[1];
    const qoff = off[2];
    const koff = off[3];
    const voff = off[4];
    const attoff = off[5];
    const tmpoff = off[6];
    const ffoff = off[7];
    const scoreoff = off[8];
    const scratch = getGraphScratch(g, cursor) orelse return false;
    @memcpy(scratch.mapped[xoff..][0..x.len * 4], std.mem.sliceAsBytes(x));

    const token = poolPush();
    defer poolPop(token);
    const cb = g.queue.commandBuffer() orelse return false;
    const enc = cb.computeCommandEncoder() orelse return false;
    var npc = GraphParams{ .rows = @intCast(tokens), .cols = @intCast(d), .heads = 0, .dh = 0, .scale = 0, .eps = eps };
    for (layers) |layer| {
        const ln1w = getWeightBuffer(g, layer.ln1_w) orelse return false;
        const ln1b = getBiasBuffer(g, layer.ln1_b, d) orelse return false;
        const qw = getWeightBuffer(g, layer.q_w) orelse return false;
        const qb = getBiasBuffer(g, layer.q_b, d) orelse return false;
        const kw = getWeightBuffer(g, layer.k_w) orelse return false;
        const kb = getBiasBuffer(g, layer.k_b, d) orelse return false;
        const vw = getWeightBuffer(g, layer.v_w) orelse return false;
        const vb = getBiasBuffer(g, layer.v_b, d) orelse return false;
        const ow = getWeightBuffer(g, layer.o_w) orelse return false;
        const ob = getBiasBuffer(g, layer.o_b, d) orelse return false;
        const ln2w = getWeightBuffer(g, layer.ln2_w) orelse return false;
        const ln2b = getBiasBuffer(g, layer.ln2_b, d) orelse return false;
        const fc1 = getWeightBuffer(g, layer.fc1_w) orelse return false;
        const b1 = getBiasBuffer(g, layer.fc1_b, ff) orelse return false;
        const fc2 = getWeightBuffer(g, layer.fc2_w) orelse return false;
        const b2 = getBiasBuffer(g, layer.fc2_b, d) orelse return false;
        graphLn(enc, g, scratch, xoff, hoff, ln1w, ln1b, &npc);
        gemmFn(enc, g, scratch, hoff, qw, qoff, tokens, d, d);
        graphBias(enc, g, scratch, qoff, qb, tokens, d);
        gemmFn(enc, g, scratch, hoff, kw, koff, tokens, d, d);
        graphBias(enc, g, scratch, koff, kb, tokens, d);
        gemmFn(enc, g, scratch, hoff, vw, voff, tokens, d, d);
        graphBias(enc, g, scratch, voff, vb, tokens, d);
        {
            var qs: usize = 0;
            while (qs < tokens) : (qs += blk) {
                const bl = @min(blk, tokens - qs);
                graphAttnFullGqaTiled(enc, g, scratch, qoff + qs * d * 4, koff, voff, scoreoff, attoff + qs * d * 4, tokens, d, heads, dh, blk, bl);
            }
        }
        gemmFn(enc, g, scratch, attoff, ow, tmpoff, tokens, d, d);
        graphBias(enc, g, scratch, tmpoff, ob, tokens, d);
        graphAddScaled(enc, g, scratch, xoff, tmpoff, tokens * d, 1.0);
        graphLn(enc, g, scratch, xoff, hoff, ln2w, ln2b, &npc);
        gemmFn(enc, g, scratch, hoff, fc1, ffoff, tokens, d, ff);
        graphBias(enc, g, scratch, ffoff, b1, tokens, ff);
        graphElement(enc, g.pipeline_gelu, scratch, ffoff, ffoff, tokens, ff, tokens * ff);
        gemmFn(enc, g, scratch, ffoff, fc2, tmpoff, tokens, ff, d);
        graphBias(enc, g, scratch, tmpoff, b2, tokens, d);
        graphAddScaled(enc, g, scratch, xoff, tmpoff, tokens * d, 1.0);
    }
    const flw = getWeightBuffer(g, final_ln_w) orelse return false;
    const flb = getBiasBuffer(g, final_ln_b, d) orelse return false;
    graphLn(enc, g, scratch, xoff, hoff, flw, flb, &npc);
    enc.endEncoding();
    cb.commit();
    cb.waitUntilCompleted();
    if (cb.status() != MTLCommandBufferStatusCompleted) return false;
    @memcpy(std.mem.sliceAsBytes(out), scratch.mapped[hoff..][0..out.len * 4]);
    return true;
}

fn graphGemmSS(enc: *MTLComputeCommandEncoder, g: *Gpu, scratch: MetalBuf, aoff: usize, boff: usize, coff: usize, m: usize, k: usize, n: usize) void {
    var pc = GemmParams{ .m = @intCast(m), .n = @intCast(n), .k = @intCast(k) };
    enc.setComputePipelineState(g.pipeline_f32);
    enc.setBuffer(scratch.buffer, aoff, 0);
    enc.setBuffer(scratch.buffer, boff, 1);
    enc.setBuffer(scratch.buffer, coff, 2);
    enc.setBytes(&pc, @sizeOf(GemmParams), 3);
    enc.dispatchThreadgroups(MTLSize.init((n + 63) / 64, (m + 63) / 64, 1), MTLSize.init(16, 16, 1));
    barrier(enc);
}

fn graph1dZip(enc: *MTLComputeCommandEncoder, pipeline: *MTLComputePipelineState, scratch: MetalBuf, bufs: []const usize, pc: *const anyopaque, pcsize: usize, total: usize) void {
    enc.setComputePipelineState(pipeline);
    for (bufs, 0..) |off, i| enc.setBuffer(scratch.buffer, off, @intCast(i));
    enc.setBytes(pc, pcsize, @intCast(bufs.len));
    enc.dispatchThreadgroups(MTLSize.init((total + 255) / 256, 1, 1), MTLSize.init(256, 1, 1));
    barrier(enc);
}

fn graphGluTransposePad(enc: *MTLComputeCommandEncoder, g: *Gpu, scratch: MetalBuf, inoff: usize, outoff: usize, t: usize, c: usize, len: usize, left_pad: usize) void {
    var pc = ZipConvPadParams{ .t = @intCast(t), .c = @intCast(c), .len = @intCast(len), .left_pad = @intCast(left_pad) };
    graph1dZip(enc, g.pipeline_glu_transpose_pad, scratch, &.{ inoff, outoff }, &pc, @sizeOf(ZipConvPadParams), c * len);
}

fn graphDwConvFusedZip(enc: *MTLComputeCommandEncoder, g: *Gpu, scratch: MetalBuf, xcoff: usize, causal_w: MetalBuf, causal_b: MetalBuf, chunk_w: MetalBuf, chunk_b: MetalBuf, chunk_scale: MetalBuf, outoff: usize, c: usize, t: usize, len: usize, left_pad: usize, chunk: usize, kernel: usize, causal_k: usize) void {
    var pc = ZipDwParams{ .c = @intCast(c), .t = @intCast(t), .len = @intCast(len), .left_pad = @intCast(left_pad), .chunk = @intCast(chunk), .ksz = @intCast(kernel), .causal_k = @intCast(causal_k) };
    enc.setComputePipelineState(g.pipeline_dwconv_fused_zip);
    enc.setBuffer(scratch.buffer, xcoff, 0);
    enc.setBuffer(causal_w.buffer, 0, 1);
    enc.setBuffer(causal_b.buffer, 0, 2);
    enc.setBuffer(chunk_w.buffer, 0, 3);
    enc.setBuffer(chunk_b.buffer, 0, 4);
    enc.setBuffer(chunk_scale.buffer, 0, 5);
    enc.setBuffer(scratch.buffer, outoff, 6);
    enc.setBytes(&pc, @sizeOf(ZipDwParams), 7);
    enc.dispatchThreadgroups(MTLSize.init((c * t + 255) / 256, 1, 1), MTLSize.init(256, 1, 1));
    barrier(enc);
}

fn graphUnpackQkPos(enc: *MTLComputeCommandEncoder, g: *Gpu, scratch: MetalBuf, projoff: usize, qoff: usize, koff: usize, qposoff: usize, t: usize, heads: usize, q: usize, p: usize, in_dim: usize) void {
    var pc = ZipAttnParams{ .t = @intCast(t), .heads = @intCast(heads), .q = @intCast(q), .p = @intCast(p), .phd = @intCast(p / heads), .in_dim = @intCast(in_dim), .pos_len = 0 };
    graph1dZip(enc, g.pipeline_unpack_qk_pos, scratch, &.{ projoff, qoff, koff, qposoff }, &pc, @sizeOf(ZipAttnParams), t * in_dim);
}

fn graphAttnPosAdd(enc: *MTLComputeCommandEncoder, g: *Gpu, scratch: MetalBuf, qposoff: usize, peprojoff: usize, scoreoff: usize, t: usize, heads: usize, p: usize, phd: usize) void {
    var pc = ZipAttnParams{ .t = @intCast(t), .heads = @intCast(heads), .q = 0, .p = @intCast(p), .phd = @intCast(phd), .in_dim = 0, .pos_len = 0 };
    graph1dZip(enc, g.pipeline_attn_pos_add, scratch, &.{ qposoff, peprojoff, scoreoff }, &pc, @sizeOf(ZipAttnParams), heads * t * t);
}

fn graphAttnMaskSoftmax(enc: *MTLComputeCommandEncoder, g: *Gpu, scratch: MetalBuf, scoreoff: usize, t: usize, heads: usize, chunk: usize, left_chunks: usize) void {
    var pc = ZipMaskParams{ .t = @intCast(t), .chunk = @intCast(chunk), .left_chunks = @intCast(left_chunks) };
    enc.setComputePipelineState(g.pipeline_attn_mask_softmax);
    enc.setBuffer(scratch.buffer, scoreoff, 0);
    enc.setBytes(&pc, @sizeOf(ZipMaskParams), 1);
    enc.dispatchThreadgroups(MTLSize.init(t, heads, 1), MTLSize.init(256, 1, 1));
    barrier(enc);
}

fn graphUnpackHeads(enc: *MTLComputeCommandEncoder, g: *Gpu, scratch: MetalBuf, inoff: usize, outoff: usize, t: usize, cols: usize, heads: usize, hd: usize) void {
    var pc = ZipHeadsParams{ .t = @intCast(t), .cols = @intCast(cols), .heads = @intCast(heads), .hd = @intCast(hd) };
    graph1dZip(enc, g.pipeline_unpack_heads, scratch, &.{ inoff, outoff }, &pc, @sizeOf(ZipHeadsParams), heads * t * hd);
}

fn graphUnpackHeadsT(enc: *MTLComputeCommandEncoder, g: *Gpu, scratch: MetalBuf, inoff: usize, outoff: usize, t: usize, cols: usize, heads: usize, hd: usize) void {
    var pc = ZipHeadsParams{ .t = @intCast(t), .cols = @intCast(cols), .heads = @intCast(heads), .hd = @intCast(hd) };
    graph1dZip(enc, g.pipeline_unpack_heads_t, scratch, &.{ inoff, outoff }, &pc, @sizeOf(ZipHeadsParams), heads * t * hd);
}

fn graphPackHeads(enc: *MTLComputeCommandEncoder, g: *Gpu, scratch: MetalBuf, inoff: usize, outoff: usize, t: usize, cols: usize, heads: usize, hd: usize) void {
    var pc = ZipHeadsParams{ .t = @intCast(t), .cols = @intCast(cols), .heads = @intCast(heads), .hd = @intCast(hd) };
    graph1dZip(enc, g.pipeline_pack_heads, scratch, &.{ inoff, outoff }, &pc, @sizeOf(ZipHeadsParams), heads * t * hd);
}

fn graphPackHeadsMul(enc: *MTLComputeCommandEncoder, g: *Gpu, scratch: MetalBuf, inoff: usize, gateoff: usize, outoff: usize, t: usize, cols: usize, heads: usize, hd: usize) void {
    var pc = ZipHeadsParams{ .t = @intCast(t), .cols = @intCast(cols), .heads = @intCast(heads), .hd = @intCast(hd) };
    graph1dZip(enc, g.pipeline_pack_heads_mul, scratch, &.{ inoff, gateoff, outoff }, &pc, @sizeOf(ZipHeadsParams), heads * t * hd);
}

fn graphNonlinSplit(enc: *MTLComputeCommandEncoder, g: *Gpu, scratch: MetalBuf, yoff: usize, zoff: usize, goff: usize, t: usize, hidden: usize) void {
    var pc = ZipHeadsParams{ .t = @intCast(t), .cols = @intCast(hidden), .heads = 0, .hd = @intCast(hidden) };
    graph1dZip(enc, g.pipeline_nonlin_split, scratch, &.{ yoff, zoff, goff }, &pc, @sizeOf(ZipHeadsParams), t * hidden);
}

fn graphBypassBlend(enc: *MTLComputeCommandEncoder, g: *Gpu, scratch: MetalBuf, dstoff: usize, origoff: usize, scale: MetalBuf, t: usize, dim: usize) void {
    var pc = ZipHeadsParams{ .t = @intCast(t), .cols = @intCast(dim), .heads = 0, .hd = 0 };
    enc.setComputePipelineState(g.pipeline_bypass_blend);
    enc.setBuffer(scratch.buffer, dstoff, 0);
    enc.setBuffer(scratch.buffer, origoff, 1);
    enc.setBuffer(scale.buffer, 0, 2);
    enc.setBytes(&pc, @sizeOf(ZipHeadsParams), 3);
    enc.dispatchThreadgroups(MTLSize.init((t * dim + 255) / 256, 1, 1), MTLSize.init(256, 1, 1));
    barrier(enc);
}

fn graphBiasNorm(enc: *MTLComputeCommandEncoder, g: *Gpu, scratch: MetalBuf, xoff: usize, bias: MetalBuf, rows: usize, dim: usize, log_scale: f32) void {
    var pc = ZipBiasNormParams{ .rows = @intCast(rows), .dim = @intCast(dim), .log_scale = log_scale };
    enc.setComputePipelineState(g.pipeline_bias_norm);
    enc.setBuffer(scratch.buffer, xoff, 0);
    enc.setBuffer(bias.buffer, 0, 1);
    enc.setBytes(&pc, @sizeOf(ZipBiasNormParams), 2);
    enc.dispatchThreadgroups(MTLSize.init(rows, 1, 1), MTLSize.init(256, 1, 1));
    barrier(enc);
}

fn graphSwoosh(enc: *MTLComputeCommandEncoder, g: *Gpu, scratch: MetalBuf, xoff: usize, n: usize, shift: f32, sub: f32) void {
    var pc = ZipSwooshParams{ .n = @intCast(n), .shift = shift, .sub = sub };
    graph1dZip(enc, g.pipeline_swoosh, scratch, &.{xoff}, &pc, @sizeOf(ZipSwooshParams), n);
}

pub const ZipformerGraphLayer = struct {
    aw_in_w: []const u8,
    aw_in_b: []const u8,
    linpos_w: []const u8,
    sa1_in_w: []const u8,
    sa1_in_b: []const u8,
    sa1_out_w: []const u8,
    sa1_out_b: []const u8,
    sa2_in_w: []const u8,
    sa2_in_b: []const u8,
    sa2_out_w: []const u8,
    sa2_out_b: []const u8,
    nonlin_in_w: []const u8,
    nonlin_in_b: []const u8,
    nonlin_out_w: []const u8,
    nonlin_out_b: []const u8,
    ff1_in_w: []const u8,
    ff1_in_b: []const u8,
    ff1_out_w: []const u8,
    ff1_out_b: []const u8,
    ff2_in_w: []const u8,
    ff2_in_b: []const u8,
    ff2_out_w: []const u8,
    ff2_out_b: []const u8,
    ff3_in_w: []const u8,
    ff3_in_b: []const u8,
    ff3_out_w: []const u8,
    ff3_out_b: []const u8,
    conv1_in_w: []const u8,
    conv1_in_b: []const u8,
    conv1_out_w: []const u8,
    conv1_out_b: []const u8,
    conv1_causal_w: []const u8,
    conv1_causal_b: []const u8,
    conv1_chunk_w: []const u8,
    conv1_chunk_b: []const u8,
    conv1_chunk_scale: []const u8,
    conv2_in_w: []const u8,
    conv2_in_b: []const u8,
    conv2_out_w: []const u8,
    conv2_out_b: []const u8,
    conv2_causal_w: []const u8,
    conv2_causal_b: []const u8,
    conv2_chunk_w: []const u8,
    conv2_chunk_b: []const u8,
    conv2_chunk_scale: []const u8,
    norm_bias: []const u8,
    norm_log_scale: f32,
    bypass_scale: []const u8,
    bypass_mid_scale: []const u8,
};

/// One Zipformer2 encoder stack as a Metal graph. `x` is the stack input
/// after channel conversion and downsampling [t][dim]; `pe` is the compact
/// sinusoidal positional table [(2t-1)][pos_dim] for this stack's t.
pub fn zipformerStackGraph(
    alloc: std.mem.Allocator,
    x: []const f32,
    pe: []const f32,
    layers: []const ZipformerGraphLayer,
    t: usize,
    dim: usize,
    heads: usize,
    qhd: usize,
    phd: usize,
    vhd: usize,
    ff1: usize,
    ff2: usize,
    ff3: usize,
    chunk: usize,
    left: usize,
    pos_dim: usize,
    wkind: u32,
    out: []f32,
) bool {
    const gemmFn: *const fn (*MTLComputeCommandEncoder, *Gpu, MetalBuf, usize, MetalBuf, usize, usize, usize, usize) void = switch (wkind) {
        0 => graphGemm,
        1 => graphGemmBf16,
        else => graphGemmF16,
    };
    if (!supported or layers.len == 0 or t == 0 or x.len != t * dim or out.len != t * dim) return false;
    if (dim == 0 or heads == 0 or chunk == 0) return false;
    const Q = heads * qhd;
    const P = heads * phd;
    const V = heads * vhd;
    const in_dim = 2 * Q + P;
    const hidden = 3 * dim / 4;
    if (hidden == 0 or hidden % heads != 0) return false;
    const hd_nl = hidden / heads;
    const kernel: usize = layers[0].conv1_chunk_w.len / (4 * dim);
    if (kernel == 0 or kernel % 2 == 0) return false;
    const left_pad = kernel / 2;
    const causal_k = left_pad + 1;
    const right_pad = (chunk - (t % chunk)) % chunk;
    const len = left_pad + t + right_pad;
    const pos_len = 2 * t - 1;
    if (pe.len != pos_len * pos_dim) return false;
    if (t > 4096) return false;
    const g = getGpu(alloc) orelse return false;
    lockGpu();
    defer unlockGpu();
    const pack_elems = @max(t * V, t * hidden);
    const elems = [21]usize{
        t * dim, // x
        t * dim, // orig
        t * in_dim, // proj
        pos_len * pos_dim, // pe input copy
        pos_len * P, // pe_proj
        Q * t, // qpack
        Q * t, // kpack
        t * P, // qpos
        heads * t * t, // aw scores
        t * 3 * hidden, // nonlin y
        t * hidden, // nonlin z
        t * hidden, // nonlin gate
        pack_elems, // packed heads (v or z)
        pack_elems, // packed attn out
        t * @max(V, hidden), // res
        t * dim, // tmp
        t * @max(ff1, @max(ff2, ff3)), // ffmid
        t * 2 * dim, // conv proj
        dim * len, // conv xc padded
        dim * t, // conv dw out
        t * dim, // conv comb
    };
    var off: [21]usize = undefined;
    var cursor: usize = 0;
    for (0..21) |i| {
        off[i] = cursor;
        cursor += align256(elems[i] * 4);
    }
    const xoff = off[0];
    const origoff = off[1];
    const projoff = off[2];
    const peoff = off[3];
    const peprojoff = off[4];
    const qpackoff = off[5];
    const kpackoff = off[6];
    const qposoff = off[7];
    const awoff = off[8];
    const yoff = off[9];
    const zoff = off[10];
    const goff = off[11];
    const packoff = off[12];
    const respackoff = off[13];
    const resoff = off[14];
    const tmpoff = off[15];
    const ffmidoff = off[16];
    const convprojoff = off[17];
    const xcoff = off[18];
    const dwoutoff = off[19];
    const comboff = off[20];
    const scratch = getGraphScratch(g, cursor) orelse return false;
    @memcpy(scratch.mapped[xoff..][0..x.len * 4], std.mem.sliceAsBytes(x));
    @memcpy(scratch.mapped[peoff..][0..pe.len * 4], std.mem.sliceAsBytes(pe));

    const token = poolPush();
    defer poolPop(token);
    const cb = g.queue.commandBuffer() orelse return false;
    const enc = cb.computeCommandEncoder() orelse return false;
    for (layers) |layer| {
        graphCopy(enc, g, scratch, xoff, origoff, t * dim);
        // --- attention weights (shared by nonlin + both self-attentions) ---
        {
            const awiw = getWeightBuffer(g, layer.aw_in_w) orelse return false;
            const awib = getBiasBuffer(g, layer.aw_in_b, in_dim) orelse return false;
            const linposw = getWeightBuffer(g, layer.linpos_w) orelse return false;
            gemmFn(enc, g, scratch, xoff, awiw, projoff, t, dim, in_dim);
            graphBias(enc, g, scratch, projoff, awib, t, in_dim);
            gemmFn(enc, g, scratch, peoff, linposw, peprojoff, pos_len, pos_dim, P);
            graphUnpackQkPos(enc, g, scratch, projoff, qpackoff, kpackoff, qposoff, t, heads, Q, P, in_dim);
            for (0..heads) |h| {
                graphGemmSS(enc, g, scratch, qpackoff + h * t * qhd * 4, kpackoff + h * t * qhd * 4, awoff + h * t * t * 4, t, qhd, t);
            }
            graphAttnPosAdd(enc, g, scratch, qposoff, peprojoff, awoff, t, heads, P, phd);
            graphAttnMaskSoftmax(enc, g, scratch, awoff, t, heads, chunk, left / chunk);
        }
        // --- ff1 ---
        {
            const w1 = getWeightBuffer(g, layer.ff1_in_w) orelse return false;
            const b1 = getBiasBuffer(g, layer.ff1_in_b, ff1) orelse return false;
            const w2 = getWeightBuffer(g, layer.ff1_out_w) orelse return false;
            const b2 = getBiasBuffer(g, layer.ff1_out_b, dim) orelse return false;
            gemmFn(enc, g, scratch, xoff, w1, ffmidoff, t, dim, ff1);
            graphBias(enc, g, scratch, ffmidoff, b1, t, ff1);
            graphSwoosh(enc, g, scratch, ffmidoff, t * ff1, 4.0, 0.035);
            gemmFn(enc, g, scratch, ffmidoff, w2, tmpoff, t, ff1, dim);
            graphBias(enc, g, scratch, tmpoff, b2, t, dim);
            graphAddScaled(enc, g, scratch, xoff, tmpoff, t * dim, 1.0);
        }
        // --- nonlinear attention ---
        {
            const wi = getWeightBuffer(g, layer.nonlin_in_w) orelse return false;
            const bi = getBiasBuffer(g, layer.nonlin_in_b, 3 * hidden) orelse return false;
            const wo = getWeightBuffer(g, layer.nonlin_out_w) orelse return false;
            const bo = getBiasBuffer(g, layer.nonlin_out_b, dim) orelse return false;
            gemmFn(enc, g, scratch, xoff, wi, yoff, t, dim, 3 * hidden);
            graphBias(enc, g, scratch, yoff, bi, t, 3 * hidden);
            graphNonlinSplit(enc, g, scratch, yoff, zoff, goff, t, hidden);
            graphUnpackHeadsT(enc, g, scratch, zoff, packoff, t, hidden, heads, hd_nl);
            for (0..heads) |h| {
                graphGemmSS(enc, g, scratch, awoff, packoff + h * t * hd_nl * 4, respackoff + h * t * hd_nl * 4, t, t, hd_nl);
            }
            graphPackHeadsMul(enc, g, scratch, respackoff, goff, resoff, t, hidden, heads, hd_nl);
            gemmFn(enc, g, scratch, resoff, wo, tmpoff, t, hidden, dim);
            graphBias(enc, g, scratch, tmpoff, bo, t, dim);
            graphAddScaled(enc, g, scratch, xoff, tmpoff, t * dim, 1.0);
        }
        // --- self-attention 1 ---
        {
            const wi = getWeightBuffer(g, layer.sa1_in_w) orelse return false;
            const bi = getBiasBuffer(g, layer.sa1_in_b, V) orelse return false;
            const wo = getWeightBuffer(g, layer.sa1_out_w) orelse return false;
            const bo = getBiasBuffer(g, layer.sa1_out_b, dim) orelse return false;
            gemmFn(enc, g, scratch, xoff, wi, resoff, t, dim, V);
            graphBias(enc, g, scratch, resoff, bi, t, V);
            graphUnpackHeadsT(enc, g, scratch, resoff, packoff, t, V, heads, vhd);
            for (0..heads) |h| {
                graphGemmSS(enc, g, scratch, awoff + h * t * t * 4, packoff + h * t * vhd * 4, respackoff + h * t * vhd * 4, t, t, vhd);
            }
            graphPackHeads(enc, g, scratch, respackoff, resoff, t, V, heads, vhd);
            gemmFn(enc, g, scratch, resoff, wo, tmpoff, t, V, dim);
            graphBias(enc, g, scratch, tmpoff, bo, t, dim);
            graphAddScaled(enc, g, scratch, xoff, tmpoff, t * dim, 1.0);
        }
        // --- conv module 1 ---
        {
            const wi = getWeightBuffer(g, layer.conv1_in_w) orelse return false;
            const bi = getBiasBuffer(g, layer.conv1_in_b, 2 * dim) orelse return false;
            const wo = getWeightBuffer(g, layer.conv1_out_w) orelse return false;
            const bo = getBiasBuffer(g, layer.conv1_out_b, dim) orelse return false;
            const cww = getWeightBuffer(g, layer.conv1_causal_w) orelse return false;
            const cbb = getBiasBuffer(g, layer.conv1_causal_b, dim) orelse return false;
            const kww = getWeightBuffer(g, layer.conv1_chunk_w) orelse return false;
            const kbb = getBiasBuffer(g, layer.conv1_chunk_b, dim) orelse return false;
            const ksb = getWeightBuffer(g, layer.conv1_chunk_scale) orelse return false;
            gemmFn(enc, g, scratch, xoff, wi, convprojoff, t, dim, 2 * dim);
            graphBias(enc, g, scratch, convprojoff, bi, t, 2 * dim);
            graphGluTransposePad(enc, g, scratch, convprojoff, xcoff, t, dim, len, left_pad);
            graphDwConvFusedZip(enc, g, scratch, xcoff, cww, cbb, kww, kbb, ksb, dwoutoff, dim, t, len, left_pad, chunk, kernel, causal_k);
            graphSwoosh(enc, g, scratch, dwoutoff, dim * t, 1.0, 0.313261687);
            graphTransposeCt(enc, g, scratch, dwoutoff, comboff, t, dim);
            gemmFn(enc, g, scratch, comboff, wo, tmpoff, t, dim, dim);
            graphBias(enc, g, scratch, tmpoff, bo, t, dim);
            graphAddScaled(enc, g, scratch, xoff, tmpoff, t * dim, 1.0);
        }
        // --- ff2 ---
        {
            const w1 = getWeightBuffer(g, layer.ff2_in_w) orelse return false;
            const b1 = getBiasBuffer(g, layer.ff2_in_b, ff2) orelse return false;
            const w2 = getWeightBuffer(g, layer.ff2_out_w) orelse return false;
            const b2 = getBiasBuffer(g, layer.ff2_out_b, dim) orelse return false;
            gemmFn(enc, g, scratch, xoff, w1, ffmidoff, t, dim, ff2);
            graphBias(enc, g, scratch, ffmidoff, b1, t, ff2);
            graphSwoosh(enc, g, scratch, ffmidoff, t * ff2, 4.0, 0.035);
            gemmFn(enc, g, scratch, ffmidoff, w2, tmpoff, t, ff2, dim);
            graphBias(enc, g, scratch, tmpoff, b2, t, dim);
            graphAddScaled(enc, g, scratch, xoff, tmpoff, t * dim, 1.0);
        }
        // --- bypass_mid ---
        {
            const smid = getWeightBuffer(g, layer.bypass_mid_scale) orelse return false;
            graphBypassBlend(enc, g, scratch, xoff, origoff, smid, t, dim);
        }
        // --- self-attention 2 ---
        {
            const wi = getWeightBuffer(g, layer.sa2_in_w) orelse return false;
            const bi = getBiasBuffer(g, layer.sa2_in_b, V) orelse return false;
            const wo = getWeightBuffer(g, layer.sa2_out_w) orelse return false;
            const bo = getBiasBuffer(g, layer.sa2_out_b, dim) orelse return false;
            gemmFn(enc, g, scratch, xoff, wi, resoff, t, dim, V);
            graphBias(enc, g, scratch, resoff, bi, t, V);
            graphUnpackHeadsT(enc, g, scratch, resoff, packoff, t, V, heads, vhd);
            for (0..heads) |h| {
                graphGemmSS(enc, g, scratch, awoff + h * t * t * 4, packoff + h * t * vhd * 4, respackoff + h * t * vhd * 4, t, t, vhd);
            }
            graphPackHeads(enc, g, scratch, respackoff, resoff, t, V, heads, vhd);
            gemmFn(enc, g, scratch, resoff, wo, tmpoff, t, V, dim);
            graphBias(enc, g, scratch, tmpoff, bo, t, dim);
            graphAddScaled(enc, g, scratch, xoff, tmpoff, t * dim, 1.0);
        }
        // --- conv module 2 ---
        {
            const wi = getWeightBuffer(g, layer.conv2_in_w) orelse return false;
            const bi = getBiasBuffer(g, layer.conv2_in_b, 2 * dim) orelse return false;
            const wo = getWeightBuffer(g, layer.conv2_out_w) orelse return false;
            const bo = getBiasBuffer(g, layer.conv2_out_b, dim) orelse return false;
            const cww = getWeightBuffer(g, layer.conv2_causal_w) orelse return false;
            const cbb = getBiasBuffer(g, layer.conv2_causal_b, dim) orelse return false;
            const kww = getWeightBuffer(g, layer.conv2_chunk_w) orelse return false;
            const kbb = getBiasBuffer(g, layer.conv2_chunk_b, dim) orelse return false;
            const ksb = getWeightBuffer(g, layer.conv2_chunk_scale) orelse return false;
            gemmFn(enc, g, scratch, xoff, wi, convprojoff, t, dim, 2 * dim);
            graphBias(enc, g, scratch, convprojoff, bi, t, 2 * dim);
            graphGluTransposePad(enc, g, scratch, convprojoff, xcoff, t, dim, len, left_pad);
            graphDwConvFusedZip(enc, g, scratch, xcoff, cww, cbb, kww, kbb, ksb, dwoutoff, dim, t, len, left_pad, chunk, kernel, causal_k);
            graphSwoosh(enc, g, scratch, dwoutoff, dim * t, 1.0, 0.313261687);
            graphTransposeCt(enc, g, scratch, dwoutoff, comboff, t, dim);
            gemmFn(enc, g, scratch, comboff, wo, tmpoff, t, dim, dim);
            graphBias(enc, g, scratch, tmpoff, bo, t, dim);
            graphAddScaled(enc, g, scratch, xoff, tmpoff, t * dim, 1.0);
        }
        // --- ff3 ---
        {
            const w1 = getWeightBuffer(g, layer.ff3_in_w) orelse return false;
            const b1 = getBiasBuffer(g, layer.ff3_in_b, ff3) orelse return false;
            const w2 = getWeightBuffer(g, layer.ff3_out_w) orelse return false;
            const b2 = getBiasBuffer(g, layer.ff3_out_b, dim) orelse return false;
            gemmFn(enc, g, scratch, xoff, w1, ffmidoff, t, dim, ff3);
            graphBias(enc, g, scratch, ffmidoff, b1, t, ff3);
            graphSwoosh(enc, g, scratch, ffmidoff, t * ff3, 4.0, 0.035);
            gemmFn(enc, g, scratch, ffmidoff, w2, tmpoff, t, ff3, dim);
            graphBias(enc, g, scratch, tmpoff, b2, t, dim);
            graphAddScaled(enc, g, scratch, xoff, tmpoff, t * dim, 1.0);
        }
        // --- bias norm + bypass ---
        {
            const nb = getWeightBuffer(g, layer.norm_bias) orelse return false;
            graphBiasNorm(enc, g, scratch, xoff, nb, t, dim, layer.norm_log_scale);
            const sb = getWeightBuffer(g, layer.bypass_scale) orelse return false;
            graphBypassBlend(enc, g, scratch, xoff, origoff, sb, t, dim);
        }
    }
    enc.endEncoding();
    cb.commit();
    cb.waitUntilCompleted();
    if (cb.status() != MTLCommandBufferStatusCompleted) return false;
    @memcpy(std.mem.sliceAsBytes(out), scratch.mapped[xoff..][0..out.len * 4]);
    return true;
}

pub fn cohereEncoderGraph(
    alloc: std.mem.Allocator,
    x: []const f32,
    layers: []const CohereEncoderGraphLayer,
    final_norm_w: []const u8,
    cos_bytes: []const u8,
    sin_bytes: []const u8,
    tokens: usize,
    d: usize,
    heads: usize,
    ff: usize,
    conv_kernel: usize,
    eps: f32,
    out: []f32,    wkind: u32,
) bool {
    const gemmFn: *const fn (*MTLComputeCommandEncoder, *Gpu, MetalBuf, usize, MetalBuf, usize, usize, usize, usize) void = switch (wkind) {
        0 => graphGemm,
        1 => graphGemmBf16,
        else => graphGemmF16,
    };
    if (!supported or layers.len == 0 or tokens == 0 or x.len != tokens * d or out.len != tokens * d) return false;
    if (d == 0 or heads == 0 or d % heads != 0 or ff == 0 or conv_kernel == 0) return false;
    const dh = d / heads;
    if (dh == 0 or dh > 256 or dh % 2 != 0) return false;
    const half = dh / 2;
    if (cos_bytes.len < tokens * half * 4 or sin_bytes.len < tokens * half * 4) return false;
    if (tokens > 16384) return false;
    const blk: usize = @min(512, @max(32, (64 * 1024 * 1024) / @max(heads * tokens * 4, 1)));
    const g = getGpu(alloc) orelse return false;
    lockGpu();
    defer unlockGpu();

    var off: [14]usize = undefined;
    var cursor: usize = 0;
    const elems = [14]usize{
        tokens * d, // x
        tokens * d, // h / normalized input
        tokens * d, // q
        tokens * d, // k
        tokens * d, // v
        tokens * d, // attention output
        tokens * d, // projection/down output
        tokens * ff, // gate
        tokens * ff, // up
        tokens * ff, // swiglu activation
        tokens * 2 * d, // pointwise conv1 output
        tokens * d, // depthwise input, channel-major
        tokens * d, // depthwise output, channel-major
        heads * blk * tokens, // attention scores (query-block tiled)
    };
    for (0..14) |i| {
        off[i] = cursor;
        cursor += align256(elems[i] * 4);
    }
    const xoff = off[0];
    const hoff = off[1];
    const qoff = off[2];
    const koff = off[3];
    const voff = off[4];
    const attoff = off[5];
    const tmpoff = off[6];
    const gateoff = off[7];
    const upoff = off[8];
    const actoff = off[9];
    const pw1off = off[10];
    const dwinoff = off[11];
    const dwoutoff = off[12];
    const scoreoff = off[13];
    const scratch = getGraphScratch(g, cursor) orelse return false;
    @memcpy(scratch.mapped[xoff .. xoff + x.len * 4], std.mem.sliceAsBytes(x));

    const zero = getBiasBuffer(g, &.{}, @max(d, ff)) orelse return false;
    const cosb = getWeightBuffer(g, cos_bytes) orelse return false;
    const sinb = getWeightBuffer(g, sin_bytes) orelse return false;
    const finalw = getWeightBuffer(g, final_norm_w) orelse return false;
    const biasBuf = struct {
        fn f(gg: *Gpu, bytes: []const u8, width: usize, z: MetalBuf) ?MetalBuf {
            if (bytes.len == width * 4) return getWeightBuffer(gg, bytes);
            if (bytes.len == 0) return z;
            return null;
        }
    }.f;

    const token = poolPush();
    defer poolPop(token);
    const cb = g.queue.commandBuffer() orelse return false;
    const enc = cb.computeCommandEncoder() orelse return false;
    var npc = GraphParams{ .rows = @intCast(tokens), .cols = @intCast(d), .heads = 0, .dh = 0, .scale = 0, .eps = eps };
    var head_pc = GraphParams{ .rows = @intCast(tokens * heads), .cols = @intCast(dh), .heads = 0, .dh = 0, .scale = 0, .eps = eps };
    for (layers) |layer| {
        const lnff1 = getWeightBuffer(g, layer.ln_ff1_w) orelse return false;
        const f1gw = getWeightBuffer(g, layer.ff1_gate_w) orelse return false;
        const f1gb = biasBuf(g, layer.ff1_gate_b, ff, zero) orelse return false;
        const f1uw = getWeightBuffer(g, layer.ff1_up_w) orelse return false;
        const f1ub = biasBuf(g, layer.ff1_up_b, ff, zero) orelse return false;
        const f1dw = getWeightBuffer(g, layer.ff1_down_w) orelse return false;
        const f1db = biasBuf(g, layer.ff1_down_b, d, zero) orelse return false;
        const lnatt = getWeightBuffer(g, layer.ln_att_w) orelse return false;
        const qw = getWeightBuffer(g, layer.q_w) orelse return false;
        const kw = getWeightBuffer(g, layer.k_w) orelse return false;
        const vw = getWeightBuffer(g, layer.v_w) orelse return false;
        const ow = getWeightBuffer(g, layer.o_w) orelse return false;
        const ob = biasBuf(g, layer.o_b, d, zero) orelse return false;
        const qnw = getWeightBuffer(g, layer.q_norm_w) orelse return false;
        const knw = getWeightBuffer(g, layer.k_norm_w) orelse return false;
        const lnconv = getWeightBuffer(g, layer.ln_conv_w) orelse return false;
        const pw1w = getWeightBuffer(g, layer.pw1_w) orelse return false;
        const pw1b = biasBuf(g, layer.pw1_b, 2 * d, zero) orelse return false;
        const dww = getWeightBuffer(g, layer.dw_w) orelse return false;
        const dwb = biasBuf(g, layer.dw_b, d, zero) orelse return false;
        const pw2w = getWeightBuffer(g, layer.pw2_w) orelse return false;
        const pw2b = biasBuf(g, layer.pw2_b, d, zero) orelse return false;
        const lnff2 = getWeightBuffer(g, layer.ln_ff2_w) orelse return false;
        const f2gw = getWeightBuffer(g, layer.ff2_gate_w) orelse return false;
        const f2gb = biasBuf(g, layer.ff2_gate_b, ff, zero) orelse return false;
        const f2uw = getWeightBuffer(g, layer.ff2_up_w) orelse return false;
        const f2ub = biasBuf(g, layer.ff2_up_b, ff, zero) orelse return false;
        const f2dw = getWeightBuffer(g, layer.ff2_down_w) orelse return false;
        const f2db = biasBuf(g, layer.ff2_down_b, d, zero) orelse return false;

        graphCohereFfn(enc, g, scratch, xoff, hoff, gateoff, upoff, actoff, tmpoff, lnff1, f1gw, f1gb, f1uw, f1ub, f1dw, f1db, tokens, d, ff, eps, 0.5, wkind);

        graphRmsNorm(enc, g, scratch, xoff, hoff, lnatt, &npc);
        gemmFn(enc, g, scratch, hoff, qw, qoff, tokens, d, d);
        gemmFn(enc, g, scratch, hoff, kw, koff, tokens, d, d);
        gemmFn(enc, g, scratch, hoff, vw, voff, tokens, d, d);
        graphRmsNorm(enc, g, scratch, qoff, qoff, qnw, &head_pc);
        graphRmsNorm(enc, g, scratch, koff, koff, knw, &head_pc);
        graphRopeNeoX(enc, g, scratch, qoff, cosb, sinb, tokens, d, heads, dh, dh, 0);
        graphRopeNeoX(enc, g, scratch, koff, cosb, sinb, tokens, d, heads, dh, dh, 0);
        {
            var qs: usize = 0;
            while (qs < tokens) : (qs += blk) {
                const bl = @min(blk, tokens - qs);
                graphAttnFullGqaTiled(enc, g, scratch, qoff + qs * d * 4, koff, voff, scoreoff, attoff + qs * d * 4, tokens, d, heads, dh, blk, bl);
            }
        }
        gemmFn(enc, g, scratch, attoff, ow, tmpoff, tokens, d, d);
        graphBias(enc, g, scratch, tmpoff, ob, tokens, d);
        graphAddScaled(enc, g, scratch, xoff, tmpoff, tokens * d, 1.0);

        graphRmsNorm(enc, g, scratch, xoff, hoff, lnconv, &npc);
        gemmFn(enc, g, scratch, hoff, pw1w, pw1off, tokens, d, 2 * d);
        graphBias(enc, g, scratch, pw1off, pw1b, tokens, 2 * d);
        graphGluTransposeCt(enc, g, scratch, pw1off, dwinoff, tokens, d);
        graphDwConv1d(enc, g, scratch, dwinoff, dww, dwoutoff, dwb, d, tokens, conv_kernel, 1, conv_kernel / 2, tokens);
        graphSilu(enc, g, scratch, dwoutoff, tokens * d);
        graphTransposeCt(enc, g, scratch, dwoutoff, hoff, tokens, d);
        gemmFn(enc, g, scratch, hoff, pw2w, tmpoff, tokens, d, d);
        graphBias(enc, g, scratch, tmpoff, pw2b, tokens, d);
        graphAddScaled(enc, g, scratch, xoff, tmpoff, tokens * d, 1.0);

        graphCohereFfn(enc, g, scratch, xoff, hoff, gateoff, upoff, actoff, tmpoff, lnff2, f2gw, f2gb, f2uw, f2ub, f2dw, f2db, tokens, d, ff, eps, 0.5, wkind);
    }
    graphRmsNorm(enc, g, scratch, xoff, hoff, finalw, &npc);
    enc.endEncoding();
    cb.commit();
    cb.waitUntilCompleted();
    if (cb.status() != MTLCommandBufferStatusCompleted) return false;
    @memcpy(std.mem.sliceAsBytes(out), scratch.mapped[hoff .. hoff + out.len * 4]);
    return true;
}

/// Run one Cohere decoder token step as a single Metal command graph.
/// Cross-K/V are precomputed once per transcription and live in gpu_buffers;
/// self-K/V are appended in-place at the current position. Weights are BF16
/// row-major [out,in], activations and caches are f32.
pub fn cohereDecoderStepGraph(
    alloc: std.mem.Allocator,
    x_input: []const f32,
    layers: []const CohereDecoderGraphLayer,
    final_norm_w: []const u8,
    head_w: []const u8,
    gpu_buffers: DecoderBuffers,
    self_k_host: []f32,
    self_v_host: []f32,
    cross_len: usize,
    max_pos: usize,
    pos: usize,
    d: usize,
    q_heads: usize,
    kv_heads: usize,
    hd: usize,
    ff: usize,
    cos_bytes: []const u8,
    sin_bytes: []const u8,
    eps: f32,
    logits: []f32,    wkind: u32,
) bool {
    if (!supported or layers.len == 0 or x_input.len != d or pos >= max_pos or cross_len == 0) return false;
    if (q_heads == 0 or kv_heads == 0 or q_heads % kv_heads != 0 or hd == 0 or hd > 256 or hd % 2 != 0) return false;
    const q_dim = q_heads * hd;
    const kv_dim = kv_heads * hd;
    const vocab = logits.len;
    if (vocab == 0 or head_w.len != vocab * d * (if (wkind == 0) @as(usize, 4) else 2)) return false;
    if (self_k_host.len != layers.len * max_pos * kv_dim or self_v_host.len != self_k_host.len) return false;
    if (gpu_buffers.self_k.size != self_k_host.len * 4 or gpu_buffers.self_v.size != self_k_host.len * 4) return false;
    if (gpu_buffers.cross_k.size != layers.len * cross_len * q_dim * 4 or gpu_buffers.cross_v.size != gpu_buffers.cross_k.size) return false;
    const half = hd / 2;
    if (cos_bytes.len <= pos * half * 4 or sin_bytes.len <= pos * half * 4) return false;
    const g = getGpu(alloc) orelse return false;
    lockGpu();
    defer unlockGpu();

    const score_len = @max(max_pos, cross_len);
    var off: [10]usize = undefined;
    var cursor: usize = 0;
    off[0] = cursor;
    cursor += align256(d * 4); // x
    off[1] = cursor;
    cursor += align256(d * 4); // h
    off[2] = cursor;
    cursor += align256(q_dim * 4); // q / attention input
    off[3] = cursor;
    cursor += align256(q_dim * 4); // attention output
    off[4] = cursor;
    cursor += align256(ff * 4); // gate
    off[5] = cursor;
    cursor += align256(ff * 4); // up
    off[6] = cursor;
    cursor += align256(ff * 4); // activation
    off[7] = cursor;
    cursor += align256(score_len * 4); // scores
    off[8] = cursor;
    cursor += align256(vocab * 4); // logits
    off[9] = cursor;
    cursor += align256(d * 4); // spare output row
    const xoff = off[0];
    const hoff = off[1];
    const qoff = off[2];
    const attoff = off[3];
    const gateoff = off[4];
    const upoff = off[5];
    const actoff = off[6];
    const scoreoff = off[7];
    const logitoff = off[8];
    const scratch = getGraphScratch(g, cursor) orelse return false;
    const selfkb = handleMetalBuf(gpu_buffers.self_k);
    const selfvb = handleMetalBuf(gpu_buffers.self_v);
    const crosskb = handleMetalBuf(gpu_buffers.cross_k);
    const crossvb = handleMetalBuf(gpu_buffers.cross_v);
    @memcpy(scratch.mapped[xoff .. xoff + d * 4], std.mem.sliceAsBytes(x_input));

    const max_width = @max(@max(vocab, ff), @max(q_dim, d));
    const zero = getBiasBuffer(g, &.{}, max_width) orelse return false;
    const cosb = getWeightBuffer(g, cos_bytes) orelse return false;
    const sinb = getWeightBuffer(g, sin_bytes) orelse return false;
    const finalw = getWeightBuffer(g, final_norm_w) orelse return false;
    const headb = getWeightBuffer(g, head_w) orelse return false;

    const token = poolPush();
    defer poolPop(token);
    const cb = g.queue.commandBuffer() orelse return false;
    const enc = cb.computeCommandEncoder() orelse return false;
    var npc = GraphParams{ .rows = 1, .cols = @intCast(d), .heads = 0, .dh = 0, .scale = 0, .eps = eps };
    var head_pc = GraphParams{ .rows = @intCast(q_heads), .cols = @intCast(hd), .heads = 0, .dh = 0, .scale = 0, .eps = eps };
    for (layers, 0..) |layer, li| {
        const snw = getWeightBuffer(g, layer.self_norm_w) orelse return false;
        const qw = getWeightBuffer(g, layer.q_w) orelse return false;
        const kw = getWeightBuffer(g, layer.k_w) orelse return false;
        const vw = getWeightBuffer(g, layer.v_w) orelse return false;
        const ow = getWeightBuffer(g, layer.o_w) orelse return false;
        const qnw = getWeightBuffer(g, layer.q_norm_w) orelse return false;
        const knw = getWeightBuffer(g, layer.k_norm_w) orelse return false;
        const cnw = getWeightBuffer(g, layer.cross_norm_w) orelse return false;
        const cqw = getWeightBuffer(g, layer.cq_w) orelse return false;
        const cow = getWeightBuffer(g, layer.co_w) orelse return false;
        const cqnw = getWeightBuffer(g, layer.cq_norm_w) orelse return false;
        const fnw = getWeightBuffer(g, layer.ffn_norm_w) orelse return false;
        const gatew = getWeightBuffer(g, layer.gate_w) orelse return false;
        const upw = getWeightBuffer(g, layer.up_w) orelse return false;
        const downw = getWeightBuffer(g, layer.down_w) orelse return false;

        const layer_selfk = li * max_pos * kv_dim * 4;
        const layer_selfv = li * max_pos * kv_dim * 4;
        const cur_selfk = layer_selfk + pos * kv_dim * 4;
        const cur_selfv = layer_selfv + pos * kv_dim * 4;
        const layer_crossk = li * cross_len * q_dim * 4;
        const layer_crossv = li * cross_len * q_dim * 4;

        graphRmsNorm(enc, g, scratch, xoff, hoff, snw, &npc);
        graphGemvQkvBf16(enc, g, scratch, hoff, qw, kw, vw, qoff, selfkb, cur_selfk, selfvb, cur_selfv, q_dim, kv_dim, kv_dim, d, wkind);
        graphQkRmsRope(enc, g, scratch, qoff, selfkb, cur_selfk, qnw, knw, cosb, sinb, q_heads, kv_heads, hd, pos, eps);
        graphAttn1Gqa(enc, g, scratch, qoff, selfkb, layer_selfk, selfvb, layer_selfv, scoreoff, attoff, pos + 1, kv_dim, q_heads, hd);
        graphGemvBf16Fused(enc, g, scratch, attoff, ow, xoff, zero, xoff, d, q_dim, 2, wkind);

        graphRmsNorm(enc, g, scratch, xoff, hoff, cnw, &npc);
        graphGemvBf16Fused(enc, g, scratch, hoff, cqw, qoff, zero, qoff, q_dim, d, 0, wkind);
        graphRmsNorm(enc, g, scratch, qoff, qoff, cqnw, &head_pc);
        graphAttn1Gqa(enc, g, scratch, qoff, crosskb, layer_crossk, crossvb, layer_crossv, scoreoff, attoff, cross_len, q_dim, q_heads, hd);
        graphGemvBf16Fused(enc, g, scratch, attoff, cow, xoff, zero, xoff, d, q_dim, 2, wkind);

        graphRmsNorm(enc, g, scratch, xoff, hoff, fnw, &npc);
        graphGemv2Bf16(enc, g, scratch, hoff, gatew, upw, gateoff, upoff, ff, d, wkind);
        graphSwiglu(enc, g, scratch, gateoff, upoff, actoff, ff);
        graphGemvBf16Fused(enc, g, scratch, actoff, downw, xoff, zero, xoff, d, ff, 2, wkind);
    }
    graphRmsNorm(enc, g, scratch, xoff, hoff, finalw, &npc);
    graphGemvBf16Fused(enc, g, scratch, hoff, headb, logitoff, zero, logitoff, vocab, d, 0, wkind);
    enc.endEncoding();
    cb.commit();
    cb.waitUntilCompleted();
    if (cb.status() != MTLCommandBufferStatusCompleted) return false;
    for (0..layers.len) |li| {
        const off_elems = (li * max_pos + pos) * kv_dim;
        const off_bytes = off_elems * 4;
        @memcpy(std.mem.sliceAsBytes(self_k_host[off_elems..][0..kv_dim]), selfkb.mapped[off_bytes .. off_bytes + kv_dim * 4]);
        @memcpy(std.mem.sliceAsBytes(self_v_host[off_elems..][0..kv_dim]), selfvb.mapped[off_bytes .. off_bytes + kv_dim * 4]);
    }
    @memcpy(std.mem.sliceAsBytes(logits), scratch.mapped[logitoff .. logitoff + vocab * 4]);
    return true;
}

pub const MoonshineDecoderGraphLayer = struct {
    ln1_w: []const u8,
    qkv_w: []const u8,
    o_w: []const u8,
    ln2_w: []const u8,
    cross_q_w: []const u8,
    cross_o_w: []const u8,
    ln3_w: []const u8,
    fc1_w: []const u8,
    fc1_b: []const u8,
    fc2_w: []const u8,
    fc2_b: []const u8,
};

/// Run one Moonshine decoder token step as a single Metal command graph.
/// GPU self-KV is [layer][pos][head*dh], independent of the CPU mirror's
/// head-packed layout. GPU cross-KV must use the same row-major layout.
pub fn moonshineDecoderStepGraph(
    alloc: std.mem.Allocator,
    x_input: []const f32,
    layers: []const MoonshineDecoderGraphLayer,
    final_ln_w: []const u8,
    head_w: []const u8,
    gpu_buffers: DecoderBuffers,
    self_k_host: []f32,
    self_v_host: []f32,
    enc_len: usize,
    max_pos: usize,
    pos: usize,
    d: usize,
    heads: usize,
    ff: usize,
    rot_dim: usize,
    cos_bytes: []const u8,
    sin_bytes: []const u8,
    eps: f32,
    logits: []f32,
    wkind: u32,
) bool {
    if (!supported or layers.len == 0 or x_input.len != d or pos >= max_pos or d % heads != 0 or rot_dim == 0 or rot_dim % 2 != 0) return false;
    const dh = d / heads;
    if (dh == 0 or dh > 256) return false;
    const vocab = logits.len;
    if (vocab == 0 or head_w.len != vocab * d * (if (wkind == 0) @as(usize, 4) else 2)) return false;
    const cross_bytes_len = layers.len * enc_len * d * 4;
    if (gpu_buffers.cross_k.size != cross_bytes_len or gpu_buffers.cross_v.size != cross_bytes_len) return false;
    if (self_k_host.len != layers.len * max_pos * d or self_v_host.len != self_k_host.len) return false;
    if (gpu_buffers.self_k.size != self_k_host.len * 4 or gpu_buffers.self_v.size != self_k_host.len * 4) return false;
    const half_rot = rot_dim / 2;
    if (cos_bytes.len <= pos * half_rot * 4 or sin_bytes.len <= pos * half_rot * 4) return false;
    const g = getGpu(alloc) orelse return false;
    lockGpu();
    defer unlockGpu();
    const max_len = @max(max_pos, enc_len);
    var off: [7]usize = undefined;
    var cursor: usize = 0;
    off[0] = cursor;
    cursor += align256(d * 4);
    off[1] = cursor;
    cursor += align256(d * 4);
    off[2] = cursor;
    cursor += align256(3 * d * 4);
    off[3] = cursor;
    cursor += align256(d * 4);
    off[4] = cursor;
    cursor += align256(2 * ff * 4);
    off[5] = cursor;
    cursor += align256(max_len * 4);
    off[6] = cursor;
    cursor += align256(vocab * 4);
    const xoff = off[0];
    const hoff = off[1];
    const qkvoff = off[2];
    const attoff = off[3];
    const ffoff = off[4];
    const scoreoff = off[5];
    const logitoff = off[6];
    const scratch = getGraphScratch(g, cursor) orelse return false;
    const cross_kb = handleMetalBuf(gpu_buffers.cross_k);
    const cross_vb = handleMetalBuf(gpu_buffers.cross_v);
    const selfkb = handleMetalBuf(gpu_buffers.self_k);
    const selfvb = handleMetalBuf(gpu_buffers.self_v);
    @memcpy(scratch.mapped[xoff .. xoff + d * 4], std.mem.sliceAsBytes(x_input));

    const zero_d = getBiasBuffer(g, &.{}, d) orelse return false;
    const zero_3d = getBiasBuffer(g, &.{}, 3 * d) orelse return false;
    const zero_vocab = getBiasBuffer(g, &.{}, vocab) orelse return false;
    const cosb = getWeightBuffer(g, cos_bytes) orelse return false;
    const sinb = getWeightBuffer(g, sin_bytes) orelse return false;
    const finalw = getWeightBuffer(g, final_ln_w) orelse return false;
    const headb = getWeightBuffer(g, head_w) orelse return false;

    const token = poolPush();
    defer poolPop(token);
    const cb = g.queue.commandBuffer() orelse return false;
    const enc = cb.computeCommandEncoder() orelse return false;
    var lnpc = GraphParams{ .rows = 1, .cols = @intCast(d), .heads = 0, .dh = 0, .scale = 0, .eps = eps };
    for (layers, 0..) |layer, li| {
        const lw1 = getWeightBuffer(g, layer.ln1_w) orelse return false;
        const qkvw = getWeightBuffer(g, layer.qkv_w) orelse return false;
        const ow = getWeightBuffer(g, layer.o_w) orelse return false;
        const lw2 = getWeightBuffer(g, layer.ln2_w) orelse return false;
        const cqw = getWeightBuffer(g, layer.cross_q_w) orelse return false;
        const cow = getWeightBuffer(g, layer.cross_o_w) orelse return false;
        const lw3 = getWeightBuffer(g, layer.ln3_w) orelse return false;
        const fc1 = getWeightBuffer(g, layer.fc1_w) orelse return false;
        const b1 = getBiasBuffer(g, layer.fc1_b, 2 * ff) orelse return false;
        const fc2 = getWeightBuffer(g, layer.fc2_w) orelse return false;
        const b2 = getBiasBuffer(g, layer.fc2_b, d) orelse return false;

        const layer_selfk = li * max_pos * d * 4;
        const layer_selfv = li * max_pos * d * 4;
        const cur_selfk = layer_selfk + pos * d * 4;
        const cur_selfv = layer_selfv + pos * d * 4;
        graphLn(enc, g, scratch, xoff, hoff, lw1, zero_d, &lnpc);
        graphGemvFused(enc, g, scratch, hoff, qkvw, qkvoff, zero_3d, qkvoff, 3 * d, d, 0, wkind);
        graphRope(enc, g, scratch, qkvoff, cosb, sinb, 1, 3 * d, heads, dh, rot_dim, pos);
        graphRope(enc, g, scratch, qkvoff + d * 4, cosb, sinb, 1, 3 * d, heads, dh, rot_dim, pos);
        graphCopyToBuffer(enc, g, scratch, qkvoff + d * 4, selfkb, cur_selfk, d);
        graphCopyToBuffer(enc, g, scratch, qkvoff + 2 * d * 4, selfvb, cur_selfv, d);
        graphAttn1Fused(enc, g, scratch, qkvoff, selfkb, layer_selfk, selfvb, layer_selfv, scoreoff, attoff, pos + 1, d, heads, dh);
        graphGemvFused(enc, g, scratch, attoff, ow, xoff, zero_d, xoff, d, d, 2, wkind);

        graphLn(enc, g, scratch, xoff, hoff, lw2, zero_d, &lnpc);
        graphGemvFused(enc, g, scratch, hoff, cqw, qkvoff, zero_d, qkvoff, d, d, 0, wkind);
        const cross_off = li * enc_len * d * 4;
        graphAttn1Fused(enc, g, scratch, qkvoff, cross_kb, cross_off, cross_vb, cross_off, scoreoff, attoff, enc_len, d, heads, dh);
        graphGemvFused(enc, g, scratch, attoff, cow, xoff, zero_d, xoff, d, d, 2, wkind);

        graphLn(enc, g, scratch, xoff, hoff, lw3, zero_d, &lnpc);
        graphGemvFused(enc, g, scratch, hoff, fc1, ffoff, b1, ffoff, 2 * ff, d, 0, wkind);
        graphElement(enc, g.pipeline_silu_gate, scratch, ffoff, ffoff, 1, ff, ff);
        graphGemvFused(enc, g, scratch, ffoff, fc2, xoff, b2, xoff, d, ff, 2, wkind);
    }
    graphLn(enc, g, scratch, xoff, hoff, finalw, zero_d, &lnpc);
    graphGemvFused(enc, g, scratch, hoff, headb, logitoff, zero_vocab, logitoff, vocab, d, 0, wkind);
    enc.endEncoding();
    cb.commit();
    cb.waitUntilCompleted();
    if (cb.status() != MTLCommandBufferStatusCompleted) return false;
    for (0..layers.len) |li| {
        for (0..heads) |h| {
            const gpu_off = (li * max_pos + pos) * d * 4 + h * dh * 4;
            const host_off = ((li * heads + h) * max_pos + pos) * dh;
            @memcpy(std.mem.sliceAsBytes(self_k_host[host_off..][0..dh]), selfkb.mapped[gpu_off .. gpu_off + dh * 4]);
            @memcpy(std.mem.sliceAsBytes(self_v_host[host_off..][0..dh]), selfvb.mapped[gpu_off .. gpu_off + dh * 4]);
        }
    }
    @memcpy(std.mem.sliceAsBytes(logits), scratch.mapped[logitoff .. logitoff + vocab * 4]);
    return true;
}

pub const WhisperDecoderGraphLayer = struct {
    ln1_w: []const u8,
    ln1_b: []const u8,
    q_w: []const u8,
    q_b: []const u8,
    k_w: []const u8,
    k_b: []const u8,
    v_w: []const u8,
    v_b: []const u8,
    o_w: []const u8,
    o_b: []const u8,
    ln_cross_w: []const u8,
    ln_cross_b: []const u8,
    cross_q_w: []const u8,
    cross_q_b: []const u8,
    cross_o_w: []const u8,
    cross_o_b: []const u8,
    ln2_w: []const u8,
    ln2_b: []const u8,
    fc1_w: []const u8,
    fc1_b: []const u8,
    fc2_w: []const u8,
    fc2_b: []const u8,
};

fn graphMatvecBias(enc: *MTLComputeCommandEncoder, g: *Gpu, scratch: MetalBuf, xoff: usize, weight: MetalBuf, outoff: usize, bias: MetalBuf, rows: usize, cols: usize) void {
    graphGemv(enc, g, scratch, xoff, weight, 0, outoff, rows, cols);
    graphBias(enc, g, scratch, outoff, bias, 1, rows);
}

/// Run one Whisper decoder token step as a single Metal command graph.
/// Self KV cache is GPU-resident in the graph scratch allocation; the current
/// token K/V vectors are copied back to host slices as a CPU fallback mirror.
pub fn whisperDecoderStepGraph(
    alloc: std.mem.Allocator,
    x_input: []const f32,
    layers: []const WhisperDecoderGraphLayer,
    final_ln_w: []const u8,
    final_ln_b: []const u8,
    head_w: []const u8,
    gpu_buffers: DecoderBuffers,
    self_k_host: []f32,
    self_v_host: []f32,
    enc_len: usize,
    max_pos: usize,
    pos: usize,
    d: usize,
    heads: usize,
    ff: usize,
    kk_host: []f32,
    vv_host: []f32,
    logits: []f32,
    wkind: u32,
) bool {
    if (!supported or layers.len == 0 or x_input.len != d or kk_host.len != d or vv_host.len != d or pos >= max_pos or d % heads != 0) return false;
    if (self_k_host.len != layers.len * max_pos * d or self_v_host.len != self_k_host.len) return false;
    if (gpu_buffers.self_k.size != self_k_host.len * 4 or gpu_buffers.self_v.size != self_k_host.len * 4) return false;
    const cross_bytes_len = layers.len * enc_len * d * 4;
    if (gpu_buffers.cross_k.size != cross_bytes_len or gpu_buffers.cross_v.size != cross_bytes_len) return false;
    const vocab = logits.len;
    if (vocab == 0 or head_w.len != vocab * d * (if (wkind == 0) @as(usize, 4) else 2)) return false;
    const g = getGpu(alloc) orelse return false;
    lockGpu();
    defer unlockGpu();
    const dh = d / heads;
    if (dh == 0 or dh > 256 or (256 % dh) != 0 or (dh & (dh - 1)) != 0) return false;
    const max_len = @max(max_pos, enc_len);
    var off: [12]usize = undefined;
    var cursor: usize = 0;
    inline for (0..7) |i| {
        off[i] = cursor;
        cursor += align256(d * 4);
    }
    off[7] = cursor;
    cursor += align256(ff * 4);
    off[8] = cursor;
    cursor += align256(max_len * 4);
    off[9] = cursor;
    cursor += align256(vocab * 4);
    const xoff = off[0];
    const hoff = off[1];
    const qoff = off[2];
    const attoff = off[5];
    const ffoff = off[7];
    const scoreoff = off[8];
    const logitoff = off[9];
    const scratch = getGraphScratch(g, cursor) orelse return false;
    const selfkb = handleMetalBuf(gpu_buffers.self_k);
    const selfvb = handleMetalBuf(gpu_buffers.self_v);
    @memcpy(scratch.mapped[xoff .. xoff + d * 4], std.mem.sliceAsBytes(x_input));

    const cross_kb = handleMetalBuf(gpu_buffers.cross_k);
    const cross_vb = handleMetalBuf(gpu_buffers.cross_v);
    const finalw = getWeightBuffer(g, final_ln_w) orelse return false;
    const finalb = getBiasBuffer(g, final_ln_b, d) orelse return false;
    const headb = getWeightBuffer(g, head_w) orelse return false;

    const token = poolPush();
    defer poolPop(token);
    const cb = g.queue.commandBuffer() orelse return false;
    const enc = cb.computeCommandEncoder() orelse return false;
    var lnpc = GraphParams{ .rows = 1, .cols = @intCast(d), .heads = 0, .dh = 0, .scale = 0, .eps = 1e-5 };
    for (layers, 0..) |layer, li| {
        const lw1 = getWeightBuffer(g, layer.ln1_w) orelse return false;
        const lb1 = getBiasBuffer(g, layer.ln1_b, d) orelse return false;
        const qw = getWeightBuffer(g, layer.q_w) orelse return false;
        const qb = getBiasBuffer(g, layer.q_b, d) orelse return false;
        const kw = getWeightBuffer(g, layer.k_w) orelse return false;
        const kb = getBiasBuffer(g, layer.k_b, d) orelse return false;
        const vw = getWeightBuffer(g, layer.v_w) orelse return false;
        const vb = getBiasBuffer(g, layer.v_b, d) orelse return false;
        const ow = getWeightBuffer(g, layer.o_w) orelse return false;
        const ob = getBiasBuffer(g, layer.o_b, d) orelse return false;
        const lcw = getWeightBuffer(g, layer.ln_cross_w) orelse return false;
        const lcb = getBiasBuffer(g, layer.ln_cross_b, d) orelse return false;
        const cqw = getWeightBuffer(g, layer.cross_q_w) orelse return false;
        const cqb = getBiasBuffer(g, layer.cross_q_b, d) orelse return false;
        const cow = getWeightBuffer(g, layer.cross_o_w) orelse return false;
        const cob = getBiasBuffer(g, layer.cross_o_b, d) orelse return false;
        const lw2 = getWeightBuffer(g, layer.ln2_w) orelse return false;
        const lb2 = getBiasBuffer(g, layer.ln2_b, d) orelse return false;
        const fc1 = getWeightBuffer(g, layer.fc1_w) orelse return false;
        const b1 = getBiasBuffer(g, layer.fc1_b, ff) orelse return false;
        const fc2 = getWeightBuffer(g, layer.fc2_w) orelse return false;
        const b2 = getBiasBuffer(g, layer.fc2_b, d) orelse return false;

        const layer_selfk = li * max_pos * d * 4;
        const layer_selfv = li * max_pos * d * 4;
        const cur_selfk = layer_selfk + pos * d * 4;
        const cur_selfv = layer_selfv + pos * d * 4;
        graphLn(enc, g, scratch, xoff, hoff, lw1, lb1, &lnpc);
        graphQkv(enc, g, scratch, hoff, qw, kw, vw, qoff, selfkb, cur_selfk, selfvb, cur_selfv, qb, kb, vb, d, wkind);
        graphAttn1Fused(enc, g, scratch, qoff, selfkb, layer_selfk, selfvb, layer_selfv, scoreoff, attoff, pos + 1, d, heads, dh);
        graphGemvFused(enc, g, scratch, attoff, ow, xoff, ob, xoff, d, d, 2, wkind);

        graphLn(enc, g, scratch, xoff, hoff, lcw, lcb, &lnpc);
        graphGemvFused(enc, g, scratch, hoff, cqw, qoff, cqb, qoff, d, d, 0, wkind);
        const cross_off = li * enc_len * d * 4;
        graphAttn1Fused(enc, g, scratch, qoff, cross_kb, cross_off, cross_vb, cross_off, scoreoff, attoff, enc_len, d, heads, dh);
        graphGemvFused(enc, g, scratch, attoff, cow, xoff, cob, xoff, d, d, 2, wkind);

        graphLn(enc, g, scratch, xoff, hoff, lw2, lb2, &lnpc);
        graphGemvFused(enc, g, scratch, hoff, fc1, ffoff, b1, ffoff, ff, d, 1, wkind);
        graphGemvFused(enc, g, scratch, ffoff, fc2, xoff, b2, xoff, d, ff, 2, wkind);
    }
    graphLn(enc, g, scratch, xoff, hoff, finalw, finalb, &lnpc);
    const zero_logits = getBiasBuffer(g, &.{}, vocab) orelse return false;
    graphGemvFused(enc, g, scratch, hoff, headb, logitoff, zero_logits, logitoff, vocab, d, 0, wkind);
    enc.endEncoding();
    cb.commit();
    cb.waitUntilCompleted();
    if (cb.status() != MTLCommandBufferStatusCompleted) return false;
    for (0..layers.len) |li| {
        const host_off = (li * max_pos + pos) * d;
        const gpu_off = (li * max_pos + pos) * d * 4;
        @memcpy(std.mem.sliceAsBytes(self_k_host[host_off..][0..d]), selfkb.mapped[gpu_off .. gpu_off + d * 4]);
        @memcpy(std.mem.sliceAsBytes(self_v_host[host_off..][0..d]), selfvb.mapped[gpu_off .. gpu_off + d * 4]);
    }
    @memcpy(std.mem.sliceAsBytes(logits), scratch.mapped[logitoff .. logitoff + vocab * 4]);
    return true;
}

pub fn shouldUseGemv(rows: usize, cols: usize) bool {
    if (!supported) return false;
    return @as(u128, rows) * @as(u128, cols) >= (1 << 24);
}

pub fn shouldUse(m: usize, k: usize, n: usize) bool {
    if (!supported) return false;
    const work = @as(u128, m) * @as(u128, k) * @as(u128, n);
    return work >= (1 << 27);
}

pub fn available(alloc: std.mem.Allocator) bool {
    return getGpu(alloc) != null;
}

fn bf16Rnd(seed: *u32) f32 {
    seed.* = seed.* *% 1664525 +% 1013904223;
    return @as(f32, @floatFromInt(seed.* >> 8)) / 16777216.0 - 0.5;
}

fn bf16Dec(f: f32) f32 {
    const u: u16 = @truncate(@as(u32, @bitCast(f)) >> 16);
    return @bitCast(@as(u32, u) << 16);
}

fn bf16Enc(dst: []u8, src: []const f32) void {
    for (src, 0..) |f, i| {
        const u: u16 = @truncate(@as(u32, @bitCast(f)) >> 16);
        std.mem.writeInt(u16, dst[i * 2 ..][0..2], u, .little);
    }
}

fn gpuReady(alloc: std.mem.Allocator) bool {
    if (!supported) return false;
    return available(alloc);
}

test "metal f32 gemm matches cpu reference" {
    const alloc = std.testing.allocator;
    if (!gpuReady(alloc)) return;
    var seed: u32 = 99;
    const m: usize = 64;
    const k: usize = 512;
    const n: usize = 128;
    const a = try alloc.alloc(f32, m * k);
    defer alloc.free(a);
    const w = try alloc.alloc(f32, n * k);
    defer alloc.free(w);
    const c = try alloc.alloc(f32, m * n);
    defer alloc.free(c);
    for (a) |*v| v.* = bf16Rnd(&seed);
    for (w) |*v| v.* = bf16Rnd(&seed) * 0.04;
    @memset(c, 0);
    try std.testing.expect(gemm(alloc, a, w, c, m, k, n));
    for (0..m) |r| {
        for (0..n) |col| {
            var acc: f32 = 0;
            for (0..k) |j| acc += a[r * k + j] * w[col * k + j];
            try std.testing.expectApproxEqAbs(acc, c[r * n + col], 1e-3 + 1e-3 * @abs(acc));
        }
    }
}

test "metal bf16 gemm matches cpu reference" {
    const alloc = std.testing.allocator;
    if (!gpuReady(alloc)) return;
    var seed: u32 = 42;
    const shapes = [_][3]usize{
        .{ 64, 512, 128 },
        .{ 16, 16, 128 },
        .{ 17, 23, 19 },
        .{ 128, 32, 64 },
    };
    for (shapes) |s| {
        const m = s[0];
        const k = s[1];
        const n = s[2];
        const a = try alloc.alloc(f32, m * k);
        defer alloc.free(a);
        const braw = try alloc.alloc(f32, n * k);
        defer alloc.free(braw);
        const bb = try alloc.alloc(u8, n * k * 2);
        defer alloc.free(bb);
        const c = try alloc.alloc(f32, m * n);
        defer alloc.free(c);
        for (a) |*v| v.* = bf16Rnd(&seed);
        for (braw) |*v| v.* = bf16Rnd(&seed) * 0.04;
        bf16Enc(bb, braw);
        @memset(c, 0);
        try std.testing.expect(gemmBf16(alloc, a, bb, c, m, k, n));
        for (0..m) |r| {
            for (0..n) |col| {
                var acc: f32 = 0;
                for (0..k) |j| acc += a[r * k + j] * bf16Dec(braw[col * k + j]);
                try std.testing.expectApproxEqAbs(acc, c[r * n + col], 1e-3 + 1e-3 * @abs(acc));
            }
        }
    }
}

test "metal bf16 gemv and batch match cpu reference" {
    const alloc = std.testing.allocator;
    if (!gpuReady(alloc)) return;
    var seed: u32 = 7;
    {
        const n: usize = 256;
        const k: usize = 4096;
        const x = try alloc.alloc(f32, k);
        defer alloc.free(x);
        const braw = try alloc.alloc(f32, n * k);
        defer alloc.free(braw);
        const bb = try alloc.alloc(u8, n * k * 2);
        defer alloc.free(bb);
        const out = try alloc.alloc(f32, n);
        defer alloc.free(out);
        for (x) |*v| v.* = bf16Rnd(&seed);
        for (braw) |*v| v.* = bf16Rnd(&seed) * 0.04;
        bf16Enc(bb, braw);
        @memset(out, 0);
        try std.testing.expect(gemvBf16(alloc, x, bb, out));
        for (0..n) |r| {
            var acc: f32 = 0;
            for (0..k) |j| acc += x[j] * bf16Dec(braw[r * k + j]);
            try std.testing.expectApproxEqAbs(acc, out[r], 1e-3 + 1e-3 * @abs(acc));
        }
    }
    {
        const k: usize = 1024;
        const ns = [_]usize{ 128, 256, 64 };
        const x = try alloc.alloc(f32, k);
        defer alloc.free(x);
        for (x) |*v| v.* = bf16Rnd(&seed);
        var jobs: [3]GemvJob = undefined;
        var raws: [3][]f32 = undefined;
        var bbs: [3][]u8 = undefined;
        var outs: [3][]f32 = undefined;
        for (ns, 0..) |n, i| {
            const braw = try alloc.alloc(f32, n * k);
            const bb = try alloc.alloc(u8, n * k * 2);
            const out = try alloc.alloc(f32, n);
            for (braw) |*v| v.* = bf16Rnd(&seed) * 0.04;
            bf16Enc(bb, braw);
            @memset(out, 0);
            raws[i] = braw;
            bbs[i] = bb;
            outs[i] = out;
            jobs[i] = .{ .x = x, .w_bf16 = bb, .out = out };
        }
        defer for (raws) |r| alloc.free(r);
        defer for (bbs) |b| alloc.free(b);
        defer for (outs) |o| alloc.free(o);
        try std.testing.expect(gemvBf16Batch(alloc, &jobs));
        for (ns, 0..) |n, i| {
            for (0..n) |r| {
                var acc: f32 = 0;
                for (0..k) |j| acc += x[j] * bf16Dec(raws[i][r * k + j]);
                try std.testing.expectApproxEqAbs(acc, jobs[i].out[r], 1e-3 + 1e-3 * @abs(acc));
            }
        }
    }
}


test "metal f16 gemm small-n matches cpu reference" {
    const alloc = std.testing.allocator;
    if (!gpuReady(alloc)) return;
    const dt = struct {
        fn f32ToF16(f: f32) u16 {
            const bits: u32 = @bitCast(f);
            const sign: u16 = @as(u16, @intCast((bits >> 16) & 0x8000));
            const exp = @as(i32, @intCast((bits >> 23) & 0xFF)) - 112;
            const frac = bits & 0x7FFFFF;
            if (exp >= 31) return sign | 0x7C00;
            if (exp <= 0) {
                if (exp < -10) return sign;
                var m = frac | 0x800000;
                const shift: u5 = @intCast(14 - exp);
                const lsb = (m >> shift) & 1;
                const rem = m & ((@as(u32, 1) << shift) - 1);
                const half: u32 = @as(u32, 1) << (shift - 1);
                m >>= shift;
                if (rem > half or (rem == half and lsb != 0)) m += 1;
                return sign | @as(u16, @intCast(m));
            }
            var m = frac >> 13;
            const rem = frac & 0x1FFF;
            if (rem > 0x1000 or (rem == 0x1000 and (m & 1) != 0)) m += 1;
            if (m >= 0x400) {
                if (exp + 1 >= 31) return sign | 0x7C00;
                return sign | @as(u16, @intCast(@as(u16, @intCast(exp + 1)) << 10));
            }
            return sign | (@as(u16, @intCast(exp)) << 10) | @as(u16, @intCast(m));
        }
        fn f16ToF32(h: u16) f32 {
            const sign: u32 = @as(u32, h & 0x8000) << 16;
            const exp = (h >> 10) & 0x1F;
            const frac: u32 = h & 0x03FF;
            var bits: u32 = undefined;
            if (exp == 0) {
                if (frac == 0) {
                    bits = sign;
                } else {
                    var e: i32 = 1;
                    var f: u32 = frac;
                    while ((f & 0x0400) == 0) {
                        f <<= 1;
                        e -= 1;
                    }
                    f &= 0x03FF;
                    bits = sign | @as(u32, @intCast(127 - 15 + e)) << 23 | (f << 13);
                }
            } else if (exp == 31) {
                bits = sign | 0x7F800000 | (frac << 13);
            } else {
                bits = sign | (@as(u32, @intCast(@as(i32, exp) - 15 + 127))) << 23 | (frac << 13);
            }
            return @bitCast(bits);
        }
    };
    const m: usize = 749;
    const k: usize = 144;
    const n: usize = 192;
    const a = try alloc.alloc(f32, m * k);
    defer alloc.free(a);
    for (a, 0..) |*v, idx| v.* = @sin(@as(f32, @floatFromInt(idx % 977)) * 0.37) * 0.7;
    const wf = try alloc.alloc(f32, n * k);
    defer alloc.free(wf);
    for (wf, 0..) |*v, idx| v.* = @cos(@as(f32, @floatFromInt(idx % 613)) * 0.19) * 0.3;
    const wb = try alloc.alloc(u16, n * k);
    defer alloc.free(wb);
    for (wf, 0..) |*v, idx| wb[idx] = dt.f32ToF16(v.*);
    const got = try alloc.alloc(f32, m * n);
    defer alloc.free(got);
    @memset(got, 0);
    const g = getGpu(alloc) orelse return error.SkipZigTest;
    lockGpu();
    defer unlockGpu();
    const bw = getWeightBuffer(g, std.mem.sliceAsBytes(wb)) orelse return error.SkipZigTest;
    const ba = getBuffer(g, &g.cache_a, a.len * 4) orelse return error.SkipZigTest;
    const bc = getBuffer(g, &g.cache_c, got.len * 4) orelse return error.SkipZigTest;
    @memcpy(ba.mapped[0 .. a.len * 4], std.mem.sliceAsBytes(a));
    var pc = GemmParams{ .m = @intCast(m), .n = @intCast(n), .k = @intCast(k) };
    try std.testing.expect(runCompute(g, g.pipeline_f16, ba, bw, bc, std.mem.asBytes(&pc), (n + 63) / 64, (m + 63) / 64, 16, 16));
    @memcpy(std.mem.sliceAsBytes(got), bc.mapped[0 .. got.len * 4]);
    for (0..m) |i| {
        for (0..n) |j| {
            var acc: f32 = 0;
            for (0..k) |kk| acc += a[i * k + kk] * dt.f16ToF32(wb[j * k + kk]);
            try std.testing.expectApproxEqAbs(acc, got[i * n + j], 1e-3 + 1e-3 * @abs(acc));
        }
    }
}
