const std = @import("std");
const dt = @import("../loader/dtype.zig");
const st = @import("../loader/safetensors.zig");
const cfgmod = @import("../loader/config.zig");
const melmod = @import("../frontend/mel.zig");
const dispatch = @import("../kernels/dispatch.zig");
const metal = @import("../platform/metal.zig");
const pool = @import("../kernels/pool.zig");
const common = @import("common.zig");

const LoadError = dt.LoadError;
const Cfg = cfgmod.ZipCfg;
const MAX_STACKS = 8;

const Linear = struct { w: dt.TensorView, b: ?[]const f32 };

const AttnWeights = struct {
    in_proj: Linear,
    linear_pos: dt.TensorView,
};

const SelfAttn = struct { in_proj: Linear, out_proj: Linear };
const FeedForward = struct { in_proj: Linear, out_proj: Linear };
const NonlinAttn = struct { in_proj: Linear, out_proj: Linear };

const ConvModule = struct {
    in_proj: Linear,
    out_proj: Linear,
    causal_w: []const f32,
    causal_b: []const f32,
    chunk_w: []const f32,
    chunk_b: []const f32,
    chunk_scale: []const f32,
    /// GGUF exports store the already-folded per-position scale [c][chunk];
    /// expanded to the two-half icefall layout at load time. The unfold is
    /// exact at the matching runtime chunk (the fused kernel only reads
    /// the written regions), which is the GGUF preset configuration.
    scale_folded: bool = false,
};

const Layer = struct {
    attn_weights: AttnWeights,
    self_attn1: SelfAttn,
    self_attn2: SelfAttn,
    ff1: FeedForward,
    ff2: FeedForward,
    ff3: FeedForward,
    nonlin: NonlinAttn,
    conv1: ConvModule,
    conv2: ConvModule,
    bypass_scale: []const f32,
    bypass_mid_scale: []const f32,
    norm_bias: []const f32,
    norm_log_scale: f32,
};

const Stack = struct {
    layers: []const Layer,
    dim: usize,
    ds: usize,
    heads: usize,
    chunk: usize,
    left: usize,
    ds_w: []const f32,
    out_bypass: []const f32,
    conv_scratch: usize = 0,
};

pub const ZipformerModel = struct {
    cfg: Cfg,
    // Conv2dSubsampling + ConvNeXt
    conv0_w: []const f32,
    conv0_b: []const f32,
    conv1_w: []const f32,
    conv1_b: []const f32,
    conv2_w: []const f32,
    conv2_b: []const f32,
    cn_dw_w: []const f32,
    cn_dw_b: []const f32,
    cn_pw1_w: []const f32,
    cn_pw1_b: []const f32,
    cn_pw2_w: []const f32,
    cn_pw2_b: []const f32,
    embed_out_w: dt.TensorView,
    embed_out_b: []const f32,
    embed_norm_bias: []const f32,
    embed_norm_log_scale: f32,
    stacks: []const Stack,
    final_ds_w: []const f32,
    ctc_w: ?dt.TensorView = null,
    ctc_b: ?[]const f32 = null,
    encoder_proj_w: ?dt.TensorView = null,
    encoder_proj_b: ?[]const f32 = null,
    dec_embed: ?dt.TensorView = null,
    dec_conv_w: ?[]const f32 = null,
    dec_proj_w: ?dt.TensorView = null,
    dec_proj_b: ?[]const f32 = null,
    join_out_w: ?dt.TensorView = null,
    join_out_b: ?[]const f32 = null,
};

// ---------------------------------------------------------------------------
// Elementwise helpers
// ---------------------------------------------------------------------------

fn logaddexp(a: f32, b: f32) f32 {
    const m = @max(a, b);
    if (m == -std.math.inf(f32)) return m;
    return m + @log(1.0 + @exp(@min(a, b) - m));
}

fn swooshR(x: f32) f32 {
    return logaddexp(0.0, x - 1.0) - 0.08 * x - 0.313261687;
}

fn swooshL(x: f32) f32 {
    return logaddexp(0.0, x - 4.0) - 0.08 * x - 0.035;
}

/// Vector exp via range reduction (same polynomial as kernels.expVec8,
/// used there for softmax/silu). @exp/@log on @Vector(8,f32) scalarize to
/// per-lane libm calls in this codegen, which made swoosh the top serial
/// cost after the GEMM routing; max rel err ~1e-6 over [-87,87].
fn expVec8(x: @Vector(8, f32)) @Vector(8, f32) {
    const V = @Vector(8, f32);
    const c87: V = @splat(87.0);
    const xc = @min(@max(x, -c87), c87);
    const log2e: V = @splat(1.4426950408889634);
    const kf = @floor(xc * log2e + @as(V, @splat(0.5)));
    const ln2: V = @splat(0.6931471805599453);
    const r = xc - kf * ln2;
    var p: V = @splat(1.0 / 720.0);
    p = p * r + @as(V, @splat(1.0 / 120.0));
    p = p * r + @as(V, @splat(1.0 / 24.0));
    p = p * r + @as(V, @splat(1.0 / 6.0));
    p = p * r + @as(V, @splat(0.5));
    p = p * r + @as(V, @splat(1.0));
    p = p * r + @as(V, @splat(1.0));
    const Vi = @Vector(8, i32);
    const ki: Vi = @intFromFloat(kf);
    const bits: Vi = (ki + @as(Vi, @splat(127))) << @as(Vi, @splat(23));
    const scale: V = @bitCast(bits);
    return p * scale;
}

/// log(1+u) for u in [0,1] via atanh series: z=u/(2+u) in [0,1/3],
/// log(1+u) = 2z(1 + z^2/3 + z^4/5 + ... + z^16/17). Abs err ~1e-7.
fn log1pVec8(u: @Vector(8, f32)) @Vector(8, f32) {
    const V = @Vector(8, f32);
    const z = u / (@as(V, @splat(2.0)) + u);
    const z2 = z * z;
    var p: V = @splat(1.0 / 17.0);
    p = p * z2 + @as(V, @splat(1.0 / 15.0));
    p = p * z2 + @as(V, @splat(1.0 / 13.0));
    p = p * z2 + @as(V, @splat(1.0 / 11.0));
    p = p * z2 + @as(V, @splat(1.0 / 9.0));
    p = p * z2 + @as(V, @splat(1.0 / 7.0));
    p = p * z2 + @as(V, @splat(1.0 / 5.0));
    p = p * z2 + @as(V, @splat(1.0 / 3.0));
    p = p * z2 + @as(V, @splat(1.0));
    return @as(V, @splat(2.0)) * z * p;
}

fn applySwooshR(x: []f32) void {
    const V = @Vector(8, f32);
    const one: V = @splat(1.0);
    const zero: V = @splat(0.0);
    var i: usize = 0;
    while (i + 8 <= x.len) : (i += 8) {
        const v: V = x[i..][0..8].*;
        const q = v - one;
        const m = @max(q, zero);
        x[i..][0..8].* = m + log1pVec8(expVec8(-@abs(q))) - v * @as(V, @splat(0.08)) - @as(V, @splat(0.313261687));
    }
    while (i < x.len) : (i += 1) x[i] = swooshR(x[i]);
}

fn applySwooshL(x: []f32) void {
    const V = @Vector(8, f32);
    const four: V = @splat(4.0);
    const zero: V = @splat(0.0);
    var i: usize = 0;
    while (i + 8 <= x.len) : (i += 8) {
        const v: V = x[i..][0..8].*;
        const q = v - four;
        const m = @max(q, zero);
        x[i..][0..8].* = m + log1pVec8(expVec8(-@abs(q))) - v * @as(V, @splat(0.08)) - @as(V, @splat(0.035));
    }
    while (i < x.len) : (i += 1) x[i] = swooshL(x[i]);
}

fn biasNorm(x: []f32, bias: []const f32, log_scale: f32, dim: usize, threads: usize) void {
    const Ctx = struct {
        x: []f32,
        bias: []const f32,
        log_scale: f32,
        dim: usize,
        fn row(ctx: *@This(), r: usize) void {
            const v = ctx.x[r * ctx.dim ..][0..ctx.dim];
            const V = @Vector(8, f32);
            var vacc: V = @splat(0.0);
            var j: usize = 0;
            while (j + 8 <= ctx.dim) : (j += 8) {
                const va: V = v[j..][0..8].*;
                const vb: V = ctx.bias[j..][0..8].*;
                const dv: V = va - vb;
                vacc += dv * dv;
            }
            var mean: f32 = @reduce(.Add, vacc);
            while (j < ctx.dim) : (j += 1) {
                const dv = v[j] - ctx.bias[j];
                mean += dv * dv;
            }
            mean /= @as(f32, @floatFromInt(ctx.dim));
            const scale = 1.0 / @sqrt(mean + 1e-20) * @exp(ctx.log_scale);
            const sv: V = @splat(scale);
            j = 0;
            while (j + 8 <= ctx.dim) : (j += 8) {
                const vv: V = v[j..][0..8].*;
                v[j..][0..8].* = vv * sv;
            }
            while (j < ctx.dim) : (j += 1) v[j] *= scale;
        }
    };
    var ctx = Ctx{ .x = x, .bias = bias, .log_scale = log_scale, .dim = dim };
    pool.parRows(Ctx, &ctx, x.len / dim, threads, Ctx.row);
}

fn glu(x: []f32, t: usize, c: usize) void {
    const V = @Vector(8, f32);
    const one: V = @splat(1.0);
    for (0..t) |i| {
        const row = x[i * 2 * c ..][0 .. 2 * c];
        var j: usize = 0;
        while (j + 8 <= c) : (j += 8) {
            const a: V = row[j..][0..8].*;
            const g: V = row[c + j ..][0..8].*;
            row[j..][0..8].* = a / (one + expVec8(-g));
        }
        while (j < c) : (j += 1) {
            const a = row[j];
            const g = row[c + j];
            row[j] = a / (1.0 + @exp(-g));
        }
    }
    // compact in place
    for (0..t) |i| {
        std.mem.copyForwards(f32, x[i * c ..][0..c], x[i * 2 * c ..][0..c]);
    }
}

fn bypass(dst: []f32, orig: []const f32, scale: []const f32, dim: usize) void {
    for (0..dst.len / dim) |t| {
        for (0..dim) |j| {
            const o = orig[t * dim + j];
            dst[t * dim + j] = o + (dst[t * dim + j] - o) * scale[j];
        }
    }
}

fn addInPlace(dst: []f32, src: []const f32) void {
    for (dst, src) |*a, b| a.* += b;
}

fn linear(x: []const f32, rows: usize, l: Linear, out: []f32, threads: usize) void {
    dispatch.matMulPar(x, l.w.dim(1), l.w.dim(0), l.w, l.b, out[0 .. rows * l.w.dim(0)], threads);
}

// ---------------------------------------------------------------------------
// Weight loading
// ---------------------------------------------------------------------------

const Loader = struct {
    alloc: std.mem.Allocator,
    table: st.TensorTable,
    prefix: []const u8,

    fn full(self: Loader, suffix: []const u8) LoadError![]const u8 {
        return std.fmt.allocPrint(self.alloc, "{s}{s}", .{ self.prefix, suffix }) catch return error.OutOfMemory;
    }

    fn view(self: Loader, suffix: []const u8) LoadError!dt.TensorView {
        return self.table.get(try self.full(suffix)) orelse return error.MissingTensor;
    }

    fn flt(self: Loader, suffix: []const u8) LoadError![]const f32 {
        return (try self.view(suffix)).materializeF32(self.alloc);
    }

    fn linear(self: Loader, prefix: []const u8) LoadError!Linear {
        const wn = std.fmt.allocPrint(self.alloc, "{s}.weight", .{prefix}) catch return error.OutOfMemory;
        const bn = std.fmt.allocPrint(self.alloc, "{s}.bias", .{prefix}) catch return error.OutOfMemory;
        return .{ .w = try self.view(wn), .b = try self.flt(bn) };
    }

    fn linearOptBias(self: Loader, prefix: []const u8) LoadError!Linear {
        const wn = std.fmt.allocPrint(self.alloc, "{s}.weight", .{prefix}) catch return error.OutOfMemory;
        const bn = std.fmt.allocPrint(self.alloc, "{s}.bias", .{prefix}) catch return error.OutOfMemory;
        return .{ .w = try self.view(wn), .b = if (self.table.get(bn) != null) try self.flt(bn) else null };
    }
};

/// Expand a folded per-position chunk scale (GGUF export form, already
/// including the leading 1.0) into the two-half icefall layout
/// [2][c][kernel] used by convDepthwiseFused. The GGUF payload is stored
/// [chunk][c] (GGUF dim0 = channel is the fastest axis), so element (c, i)
/// lives at folded[i * c + c] — reading it as [c][chunk] would scramble
/// channels and positions.
fn unfoldChunkScale(alloc: std.mem.Allocator, folded: []const f32, c: usize, chunk: usize, kernel: usize) LoadError![]const f32 {
    if (folded.len != c * chunk) return error.DimensionMismatch;
    const out = try alloc.alloc(f32, 2 * c * kernel);
    @memset(out, 0);
    for (0..c) |ch| {
        const a_off = ch * kernel;
        const b_off = (c + ch) * kernel;
        if (chunk < kernel) {
            for (0..chunk) |i| out[a_off + i] = folded[i * c + ch] - 1.0;
        } else {
            for (0..chunk) |i| {
                if (i < kernel) out[a_off + i] = folded[i * c + ch] - 1.0;
                if (i >= kernel and i >= chunk - kernel) out[b_off + (i - (chunk - kernel))] = folded[i * c + ch] - 1.0;
            }
        }
    }
    return out;
}

fn loadConv(ld: Loader, prefix: []const u8) LoadError!ConvModule {
    const cs_name = try std.fmt.allocPrint(ld.alloc, "{s}.depthwise_conv.chunkwise_conv_scale", .{prefix});
    const cs_folded_name = try std.fmt.allocPrint(ld.alloc, "{s}.depthwise_conv.chunk_scale", .{prefix});
    const use_folded = ld.table.get(cs_name) == null and ld.table.get(cs_folded_name) != null;
    return .{
        .in_proj = try ld.linear(try std.fmt.allocPrint(ld.alloc, "{s}.in_proj", .{prefix})),
        .out_proj = try ld.linear(try std.fmt.allocPrint(ld.alloc, "{s}.out_proj", .{prefix})),
        .causal_w = try ld.flt(try std.fmt.allocPrint(ld.alloc, "{s}.depthwise_conv.causal_conv.weight", .{prefix})),
        .causal_b = try ld.flt(try std.fmt.allocPrint(ld.alloc, "{s}.depthwise_conv.causal_conv.bias", .{prefix})),
        .chunk_w = try ld.flt(try std.fmt.allocPrint(ld.alloc, "{s}.depthwise_conv.chunkwise_conv.weight", .{prefix})),
        .chunk_b = try ld.flt(try std.fmt.allocPrint(ld.alloc, "{s}.depthwise_conv.chunkwise_conv.bias", .{prefix})),
        .chunk_scale = try ld.flt(if (use_folded) cs_folded_name else cs_name),
        .scale_folded = use_folded,
    };
}

fn loadLayer(ld: Loader, base: []const u8) LoadError!Layer {
    const cat = struct {
        fn f(a: std.mem.Allocator, x: []const u8, y: []const u8) LoadError![]const u8 {
            return std.fmt.allocPrint(a, "{s}.{s}", .{ x, y }) catch return error.OutOfMemory;
        }
    }.f;
    const norm_log = try ld.flt(try cat(ld.alloc, base, "norm.log_scale"));
    return .{
        .attn_weights = .{
            .in_proj = try ld.linear(try cat(ld.alloc, base, "self_attn_weights.in_proj")),
            .linear_pos = try ld.view(try cat(ld.alloc, base, "self_attn_weights.linear_pos.weight")),
        },
        .self_attn1 = .{
            .in_proj = try ld.linear(try cat(ld.alloc, base, "self_attn1.in_proj")),
            .out_proj = try ld.linear(try cat(ld.alloc, base, "self_attn1.out_proj")),
        },
        .self_attn2 = .{
            .in_proj = try ld.linear(try cat(ld.alloc, base, "self_attn2.in_proj")),
            .out_proj = try ld.linear(try cat(ld.alloc, base, "self_attn2.out_proj")),
        },
        .ff1 = .{
            .in_proj = try ld.linear(try cat(ld.alloc, base, "feed_forward1.in_proj")),
            .out_proj = try ld.linear(try cat(ld.alloc, base, "feed_forward1.out_proj")),
        },
        .ff2 = .{
            .in_proj = try ld.linear(try cat(ld.alloc, base, "feed_forward2.in_proj")),
            .out_proj = try ld.linear(try cat(ld.alloc, base, "feed_forward2.out_proj")),
        },
        .ff3 = .{
            .in_proj = try ld.linear(try cat(ld.alloc, base, "feed_forward3.in_proj")),
            .out_proj = try ld.linear(try cat(ld.alloc, base, "feed_forward3.out_proj")),
        },
        .nonlin = .{
            .in_proj = try ld.linear(try cat(ld.alloc, base, "nonlin_attention.in_proj")),
            .out_proj = try ld.linear(try cat(ld.alloc, base, "nonlin_attention.out_proj")),
        },
        .conv1 = try loadConv(ld, try cat(ld.alloc, base, "conv_module1")),
        .conv2 = try loadConv(ld, try cat(ld.alloc, base, "conv_module2")),
        .bypass_scale = try ld.flt(try cat(ld.alloc, base, "bypass.bypass_scale")),
        .bypass_mid_scale = try ld.flt(try cat(ld.alloc, base, "bypass_mid.bypass_scale")),
        .norm_bias = try ld.flt(try cat(ld.alloc, base, "norm.bias")),
        .norm_log_scale = if (norm_log.len > 0) norm_log[0] else 0,
    };
}

pub fn load(alloc: std.mem.Allocator, table: st.TensorTable, cfg: Cfg) LoadError!ZipformerModel {
    if (cfg.num_stacks == 0 or cfg.num_stacks > MAX_STACKS) return error.InvalidConfig;
    const want_avg = cfg.use_model_avg and table.get("model_avg.encoder_embed.conv.0.weight") != null;
    const prefix: []const u8 = if (want_avg)
        "model_avg."
    else if (table.get("model.encoder_embed.conv.0.weight") != null)
        "model."
    else if (table.get("model_avg.encoder_embed.conv.0.weight") != null)
        "model_avg."
    else if (table.get("encoder_embed.conv.0.weight") != null)
        ""
    else
        return error.MissingTensor;
    const ld = Loader{ .alloc = alloc, .table = table, .prefix = prefix };
    const stacks = alloc.alloc(Stack, cfg.num_stacks) catch return error.OutOfMemory;
    for (0..cfg.num_stacks) |i| {
        const n_layers = cfg.num_layers[i];
        if (n_layers == 0 or cfg.encoder_dim[i] == 0 or cfg.num_heads[i] == 0) return error.InvalidConfig;
        const layers = alloc.alloc(Layer, n_layers) catch return error.OutOfMemory;
        const ds: usize = cfg.downsampling_factor[i];
        for (0..n_layers) |j| {
            const base = if (ds > 1)
                std.fmt.allocPrint(alloc, "encoder.encoders.{d}.encoder.layers.{d}", .{ i, j }) catch return error.OutOfMemory
            else
                std.fmt.allocPrint(alloc, "encoder.encoders.{d}.layers.{d}", .{ i, j }) catch return error.OutOfMemory;
            layers[j] = try loadLayer(ld, base);
        }
        const ds_w = alloc.alloc(f32, ds) catch return error.OutOfMemory;
        if (ds > 1) {
            const bias_name = std.fmt.allocPrint(alloc, "encoder.encoders.{d}.downsample.bias", .{i}) catch return error.OutOfMemory;
            if (table.get(try ld.full(bias_name)) != null) {
                const ds_bias = try ld.flt(bias_name);
                var sum: f32 = 0;
                for (ds_bias) |v| sum += @exp(v);
                for (0..ds) |g| ds_w[g] = @exp(ds_bias[g]) / sum;
            } else {
                // GGUF exports store post-softmax downsample weights directly.
                const wts = try ld.flt(std.fmt.allocPrint(alloc, "encoder.encoders.{d}.downsample.weights", .{i}) catch return error.OutOfMemory);
                if (wts.len < ds) return error.DimensionMismatch;
                @memcpy(ds_w, wts[0..ds]);
            }
        } else ds_w[0] = 1;
        stacks[i] = .{
            .layers = layers,
            .dim = cfg.encoder_dim[i],
            .ds = ds,
            .heads = cfg.num_heads[i],
            .chunk = cfg.chunk_frames / ds,
            .left = cfg.left_context_frames / ds,
            .ds_w = ds_w,
            .out_bypass = if (ds > 1) try ld.flt(std.fmt.allocPrint(alloc, "encoder.encoders.{d}.out_combiner.bypass_scale", .{i}) catch return error.OutOfMemory) else &.{},
        };
        // chunk==0 is the dynamic-full sentinel (see effChunk), not an error.
    }
    const final_w = alloc.alloc(f32, 2) catch return error.OutOfMemory;
    if (table.get(try ld.full("encoder.downsample_output.bias")) != null) {
        const final_bias = try ld.flt("encoder.downsample_output.bias");
        var sum: f32 = 0;
        for (final_bias[0..2]) |v| sum += @exp(v);
        for (0..2) |g| final_w[g] = @exp(final_bias[g]) / sum;
    } else {
        const wts = try ld.flt("encoder.downsample_output.weights");
        if (wts.len < 2) return error.DimensionMismatch;
        @memcpy(final_w, wts[0..2]);
    }
    const norm_log = try ld.flt("encoder_embed.out_norm.log_scale");
    var m = ZipformerModel{
        .cfg = cfg,
        .conv0_w = try ld.flt("encoder_embed.conv.0.weight"),
        .conv0_b = try ld.flt("encoder_embed.conv.0.bias"),
        .conv1_w = try ld.flt("encoder_embed.conv.4.weight"),
        .conv1_b = try ld.flt("encoder_embed.conv.4.bias"),
        .conv2_w = try ld.flt("encoder_embed.conv.7.weight"),
        .conv2_b = try ld.flt("encoder_embed.conv.7.bias"),
        .cn_dw_w = try ld.flt("encoder_embed.convnext.depthwise_conv.weight"),
        .cn_dw_b = try ld.flt("encoder_embed.convnext.depthwise_conv.bias"),
        .cn_pw1_w = try ld.flt("encoder_embed.convnext.pointwise_conv1.weight"),
        .cn_pw1_b = try ld.flt("encoder_embed.convnext.pointwise_conv1.bias"),
        .cn_pw2_w = try ld.flt("encoder_embed.convnext.pointwise_conv2.weight"),
        .cn_pw2_b = try ld.flt("encoder_embed.convnext.pointwise_conv2.bias"),
        .embed_out_w = try ld.view("encoder_embed.out.weight"),
        .embed_out_b = try ld.flt("encoder_embed.out.bias"),
        .embed_norm_bias = try ld.flt("encoder_embed.out_norm.bias"),
        .embed_norm_log_scale = if (norm_log.len > 0) norm_log[0] else 0,
        .stacks = stacks,
        .final_ds_w = final_w,
        .ctc_w = if (cfg.is_ctc) try ld.view("ctc_output.1.weight") else null,
        .ctc_b = if (cfg.is_ctc) try ld.flt("ctc_output.1.bias") else null,
    };
    {
        const stacks_mut: []Stack = @constCast(m.stacks);
        for (stacks_mut) |*stack| {
            const layers_mut: []Layer = @constCast(stack.layers);
            for (layers_mut) |*layer| {
                if (layer.conv1.scale_folded) layer.conv1.chunk_scale = try unfoldChunkScale(alloc, layer.conv1.chunk_scale, stack.dim, stack.chunk, layer.conv1.chunk_w.len / stack.dim);
                if (layer.conv2.scale_folded) layer.conv2.chunk_scale = try unfoldChunkScale(alloc, layer.conv2.chunk_scale, stack.dim, stack.chunk, layer.conv2.chunk_w.len / stack.dim);
            }
        }
    }
    if (cfg.has_encoder_proj) {
        if (table.get(try ld.full("encoder_proj.weight")) != null) {
            m.encoder_proj_w = try ld.view("encoder_proj.weight");
            m.encoder_proj_b = try ld.flt("encoder_proj.bias");
        } else {
            m.encoder_proj_w = try ld.view("joiner.encoder_proj.weight");
            m.encoder_proj_b = try ld.flt("joiner.encoder_proj.bias");
        }
    }
    if (!cfg.is_ctc) {
        if (cfg.decoder_dim == 0 or cfg.joiner_dim == 0 or cfg.context_size == 0) return error.InvalidConfig;
        m.dec_embed = try ld.view("decoder.embedding.weight");
        m.dec_conv_w = try ld.flt("decoder.conv.weight");
        if (table.get(try ld.full("joiner.decoder_proj.weight")) != null) {
            m.dec_proj_w = try ld.view("joiner.decoder_proj.weight");
            m.dec_proj_b = try ld.flt("joiner.decoder_proj.bias");
        } else if (table.get(try ld.full("decoder_proj.weight")) != null) {
            // X-ASR GGUF export stores the projection at the top level.
            m.dec_proj_w = try ld.view("decoder_proj.weight");
            m.dec_proj_b = try ld.flt("decoder_proj.bias");
        } else if (cfg.decoder_dim == cfg.joiner_dim and cfg.decoder_dim > 0) {
            // No decoder projection stored (dims already match).
            const jd: usize = cfg.joiner_dim;
            const ident = try alloc.alloc(f32, jd * jd);
            @memset(ident, 0);
            for (0..jd) |j| ident[j * jd + j] = 1.0;
            m.dec_proj_w = .{ .bytes = std.mem.sliceAsBytes(ident), .dtype = .f32, .shape = .{ jd, jd, 0, 0 }, .ndim = 2 };
            const zb = try alloc.alloc(f32, jd);
            @memset(zb, 0);
            m.dec_proj_b = zb;
        } else return error.MissingTensor;
        m.join_out_w = try ld.view("joiner.output_linear.weight");
        m.join_out_b = try ld.flt("joiner.output_linear.bias");
    }
    return m;
}

// ---------------------------------------------------------------------------
// Conv2d helpers (batch 1, layouts [cin][h][w] -> [cout][ho][wo])
// ---------------------------------------------------------------------------

/// Blocked [chans][hw] -> [hw][chans] transpose (32x32 tiles keep both
/// sides cache-resident; naive strided loops thrash on the pw convs).
fn transposeCMToRows(out: []f32, inp: []const f32, chans: usize, hw: usize) void {
    const B: usize = 32;
    var pb: usize = 0;
    while (pb < hw) : (pb += B) {
        const pend = @min(pb + B, hw);
        var cb: usize = 0;
        while (cb < chans) : (cb += B) {
            const cend = @min(cb + B, chans);
            for (pb..pend) |p| {
                for (cb..cend) |c| out[p * chans + c] = inp[c * hw + p];
            }
        }
    }
}

/// Blocked [rows][cols] -> [cols][rows] transpose.
fn transposeRowsToCM(out: []f32, inp: []const f32, rows: usize, cols: usize) void {
    const B: usize = 32;
    var pb: usize = 0;
    while (pb < rows) : (pb += B) {
        const pend = @min(pb + B, rows);
        var cb: usize = 0;
        while (cb < cols) : (cb += B) {
            const cend = @min(cb + B, cols);
            for (pb..pend) |p| {
                for (cb..cend) |c| out[c * rows + p] = inp[p * cols + c];
            }
        }
    }
}

fn conv2dInPlace(
    alloc: std.mem.Allocator,
    out: []f32,
    inp: []const f32,
    w: []const f32,
    b: ?[]const f32,
    cin: usize,
    cout: usize,
    h: usize,
    wd: usize,
    kt: usize,
    kf: usize,
    stride_t: usize,
    sf: usize,
    pt: usize,
    pf: usize,
    ho: usize,
    wo: usize,
    threads: usize,
) LoadError!void {
    const pos = ho * wo;
    const kk = cin * kt * kf;
    const work = @as(u128, pos) * @as(u128, cout) * @as(u128, kk);
    if (work < (1 << 23)) {
        // Small convs: direct scalar loop (GEMM dispatch + im2col would dominate).
        for (0..cout) |co| {
            for (0..ho) |to| {
                for (0..wo) |fo| {
                    var acc: f32 = if (b) |bb| bb[co] else 0;
                    for (0..cin) |ci| {
                        for (0..kt) |kti| {
                            const ti = @as(i64, @intCast(to * stride_t + kti)) - @as(i64, @intCast(pt));
                            if (ti < 0 or ti >= @as(i64, @intCast(h))) continue;
                            for (0..kf) |kfi| {
                                const fi = @as(i64, @intCast(fo * sf + kfi)) - @as(i64, @intCast(pf));
                                if (fi < 0 or fi >= @as(i64, @intCast(wd))) continue;
                                const wv = w[((co * cin + ci) * kt + kti) * kf + kfi];
                                acc += wv * inp[(ci * h + @as(usize, @intCast(ti))) * wd + @as(usize, @intCast(fi))];
                            }
                        }
                    }
                    out[(co * ho + to) * wo + fo] = acc;
                }
            }
        }
        return;
    }
    // Large convs: im2col + the (already optimized) GEMM. Weight layout
    // w[((co*cin+ci)*kt+kti)*kf+kfi] is exactly [cout][kk] row-major with
    // kk index ((ci*kt)+kti)*kf+kfi, matching the col buffer built below.
    const col = alloc.alloc(f32, pos * kk) catch return error.OutOfMemory;
    for (0..ho) |to| {
        for (0..wo) |fo| {
            const crow = col[(to * wo + fo) * kk ..][0..kk];
            var idx: usize = 0;
            for (0..cin) |ci| {
                for (0..kt) |kti| {
                    const ti = @as(i64, @intCast(to * stride_t + kti)) - @as(i64, @intCast(pt));
                    const t_ok = ti >= 0 and ti < @as(i64, @intCast(h));
                    for (0..kf) |kfi| {
                        const fi = @as(i64, @intCast(fo * sf + kfi)) - @as(i64, @intCast(pf));
                        if (t_ok and fi >= 0 and fi < @as(i64, @intCast(wd))) {
                            crow[idx] = inp[(ci * h + @as(usize, @intCast(ti))) * wd + @as(usize, @intCast(fi))];
                        } else {
                            crow[idx] = 0;
                        }
                        idx += 1;
                    }
                }
            }
        }
    }
    const orows = alloc.alloc(f32, pos * cout) catch return error.OutOfMemory;
    const wv = dt.TensorView{ .bytes = std.mem.sliceAsBytes(w[0 .. cout * kk]), .dtype = .f32, .shape = .{ cout, kk, 0, 0 }, .ndim = 2 };
    dispatch.matMulPar(col, kk, cout, wv, b, orows, threads);
    transposeRowsToCM(out, orows, pos, cout);
}

fn depthwiseConv2d(out: []f32, inp: []const f32, w: []const f32, b: []const f32, ch: usize, h: usize, wd: usize, k: usize, pad_t: usize, pad_f: usize, ho: usize, wo: usize, threads: usize) void {
    const Ctx = struct {
        out: []f32,
        inp: []const f32,
        w: []const f32,
        b: []const f32,
        h: usize,
        wd: usize,
        k: usize,
        pad_t: usize,
        pad_f: usize,
        ho: usize,
        wo: usize,
        fn row(ctx: *@This(), c: usize) void {
            const out_c = ctx.out[c * ctx.ho * ctx.wo ..][0 .. ctx.ho * ctx.wo];
            const inp_c = ctx.inp[c * ctx.h * ctx.wd ..][0 .. ctx.h * ctx.wd];
            const wc = ctx.w[c * ctx.k * ctx.k ..][0 .. ctx.k * ctx.k];
            for (out_c) |*o| o.* = ctx.b[c];
            // Interior columns [f_lo, f_hi): every freq tap in-bounds, so
            // accumulate tap-by-tap over contiguous columns (vectorizes,
            // and each output still adds taps in the original order).
            const f_lo = ctx.pad_f;
            const f_hi: usize = if (ctx.wd + ctx.pad_f + 1 >= ctx.k) @min(ctx.wo, ctx.wd + ctx.pad_f + 1 - ctx.k) else 0;
            const has_interior = f_hi > f_lo;
            for (0..ctx.ho) |to| {
                const dst = out_c[to * ctx.wo ..][0..ctx.wo];
                const t_full = to >= ctx.pad_t and to + ctx.k <= ctx.h + ctx.pad_t;
                if (t_full and has_interior) {
                    for (0..ctx.k) |kti| {
                        const src_row = inp_c[(to + kti - ctx.pad_t) * ctx.wd ..][0..ctx.wd];
                        for (0..ctx.k) |kfi| {
                            const wv = wc[kti * ctx.k + kfi];
                            for (f_lo..f_hi) |fo| dst[fo] += wv * src_row[fo + kfi - ctx.pad_f];
                        }
                    }
                    // Edge columns on full rows: all time taps valid.
                    for ([_][2]usize{ .{ 0, f_lo }, .{ f_hi, ctx.wo } }) |r| {
                        for (r[0]..r[1]) |fo| {
                            var acc: f32 = dst[fo];
                            for (0..ctx.k) |kti| {
                                const src_row = inp_c[(to + kti - ctx.pad_t) * ctx.wd ..][0..ctx.wd];
                                for (0..ctx.k) |kfi| {
                                    const fi = @as(i64, @intCast(fo + kfi)) - @as(i64, @intCast(ctx.pad_f));
                                    if (fi < 0 or fi >= @as(i64, @intCast(ctx.wd))) continue;
                                    acc += wc[kti * ctx.k + kfi] * src_row[@as(usize, @intCast(fi))];
                                }
                            }
                            dst[fo] = acc;
                        }
                    }
                } else {
                    for (0..ctx.wo) |fo| {
                        var acc: f32 = dst[fo];
                        for (0..ctx.k) |kti| {
                            const ti = @as(i64, @intCast(to + kti)) - @as(i64, @intCast(ctx.pad_t));
                            if (ti < 0 or ti >= @as(i64, @intCast(ctx.h))) continue;
                            for (0..ctx.k) |kfi| {
                                const fi = @as(i64, @intCast(fo + kfi)) - @as(i64, @intCast(ctx.pad_f));
                                if (fi < 0 or fi >= @as(i64, @intCast(ctx.wd))) continue;
                                acc += wc[kti * ctx.k + kfi] * inp_c[@as(usize, @intCast(ti)) * ctx.wd + @as(usize, @intCast(fi))];
                            }
                        }
                        dst[fo] = acc;
                    }
                }
            }
        }
    };
    var ctx = Ctx{ .out = out, .inp = inp, .w = w, .b = b, .h = h, .wd = wd, .k = k, .pad_t = pad_t, .pad_f = pad_f, .ho = ho, .wo = wo };
    pool.parRows(Ctx, &ctx, ch, threads, Ctx.row);
}

/// 1x1 conv (pointwise) on rows-major activations [nrows][cin] via GEMM.
/// w is [cout][cin] f32 row-major (the on-disk layout); b is its bias.
fn pointwiseRowsGEMM(alloc: std.mem.Allocator, inp_rows: []const f32, cin: usize, w: []const f32, b: []const f32, cout: usize, nrows: usize, threads: usize) LoadError![]f32 {
    const out = alloc.alloc(f32, nrows * cout) catch return error.OutOfMemory;
    const wv = dt.TensorView{ .bytes = std.mem.sliceAsBytes(w[0 .. cout * cin]), .dtype = .f32, .shape = .{ cout, cin, 0, 0 }, .ndim = 2 };
    dispatch.matMulPar(inp_rows, cin, cout, wv, b, out, threads);
    return out;
}

// ---------------------------------------------------------------------------
// Embedding (Conv2dSubsampling + ConvNeXt + BiasNorm)
// ---------------------------------------------------------------------------

const SubsampleOut = struct { data: []const f32, len: usize };

/// Streaming Conv2dSubsampling: process fbank frames in chunks of
/// cfg.stream_T (step cfg.stream_shift, overlapping) exactly like sherpa's
/// streaming export — the 3-conv stack runs per chunk without cache, and
/// ConvNeXt carries a 3-frame left-pad cache across chunks (dropping the
/// last 3 conv frames of each chunk from its output). Models trained with
/// simulated streaming (e.g. X-ASR GGUF) require this framing; the
/// resulting embed sequence feeds the regular offline encoder.
fn subsampleStreaming(self: *const ZipformerModel, alloc: std.mem.Allocator, feats: []const f32, t_in: usize, threads: usize) LoadError!SubsampleOut {
    const cfg = self.cfg;
    const fdim: usize = cfg.feature_dim;
    const T: usize = cfg.stream_T;
    const shift: usize = cfg.stream_shift;
    if (T < 16 or shift == 0 or shift > T or fdim < 7) return error.DimensionMismatch;
    const f1 = (fdim - 3) / 2 + 1;
    const f2 = (f1 - 3) / 2 + 1;
    const flatten = 128 * f2;
    const d: usize = cfg.encoder_dim[0];
    if (self.embed_out_w.dim(1) != flatten) return error.DimensionMismatch;
    // conv stack output sizes for a full chunk
    const t0 = T - 2;
    const t1 = (t0 - 3) / 2 + 1;
    const t2 = t1 - 2;
    const t_out = t2 - 3;
    if (t_out == 0) return error.DimensionMismatch;
    var cache = alloc.alloc(f32, 128 * 3 * f2) catch return error.OutOfMemory;
    @memset(cache, 0);
    var out: std.ArrayList(f32) = .empty;
    var out_len: usize = 0;
    var start: usize = 0;
    while (start < t_in) : (start += shift) {
        const avail = @min(T, t_in - start);
        const inp = alloc.alloc(f32, T * fdim) catch return error.OutOfMemory;
        @memcpy(inp[0 .. avail * fdim], feats[start * fdim ..][0 .. avail * fdim]);
        if (avail < T) {
            const last = inp[(avail - 1) * fdim ..][0..fdim];
            for (avail..T) |t| @memcpy(inp[t * fdim ..][0..fdim], last);
        }
        const c0 = alloc.alloc(f32, 8 * t0 * fdim) catch return error.OutOfMemory;
        try conv2dInPlace(alloc, c0, inp, self.conv0_w, self.conv0_b, 1, 8, T, fdim, 3, 3, 1, 1, 0, 1, t0, fdim, threads);
        applySwooshR(c0);
        const c1 = alloc.alloc(f32, 32 * t1 * f1) catch return error.OutOfMemory;
        try conv2dInPlace(alloc, c1, c0, self.conv1_w, self.conv1_b, 8, 32, t0, fdim, 3, 3, 2, 2, 0, 0, t1, f1, threads);
        applySwooshR(c1);
        const c2 = alloc.alloc(f32, 128 * t2 * f2) catch return error.OutOfMemory;
        try conv2dInPlace(alloc, c2, c1, self.conv2_w, self.conv2_b, 32, 128, t1, f1, 3, 3, 1, 2, 0, 0, t2, f2, threads);
        applySwooshR(c2);
        // ConvNeXt streaming: input = cache(3) ++ c2; cache <- last 3 frames of c2.
        const cin = alloc.alloc(f32, 128 * (t2 + 3) * f2) catch return error.OutOfMemory;
        for (0..128) |c| {
            @memcpy(cin[c * (t2 + 3) * f2 ..][0 .. 3 * f2], cache[c * 3 * f2 ..][0 .. 3 * f2]);
            @memcpy(cin[(c * (t2 + 3) + 3) * f2 ..][0 .. t2 * f2], c2[c * t2 * f2 ..][0 .. t2 * f2]);
            @memcpy(cache[c * 3 * f2 ..][0 .. 3 * f2], c2[(c * t2 + t2 - 3) * f2 ..][0 .. 3 * f2]);
        }
        const pos2 = t_out * f2;
        const dw = alloc.alloc(f32, 128 * pos2) catch return error.OutOfMemory;
        depthwiseConv2d(dw, cin, self.cn_dw_w, self.cn_dw_b, 128, t2 + 3, f2, 7, 0, 3, t_out, f2, threads);
        const hidden = 384;
        const dw_rows = alloc.alloc(f32, 128 * pos2) catch return error.OutOfMemory;
        transposeCMToRows(dw_rows, dw, 128, pos2);
        const p1 = try pointwiseRowsGEMM(alloc, dw_rows, 128, self.cn_pw1_w, self.cn_pw1_b, hidden, pos2, threads);
        applySwooshL(p1);
        const p2 = try pointwiseRowsGEMM(alloc, p1, hidden, self.cn_pw2_w, self.cn_pw2_b, 128, pos2, threads);
        const rows = alloc.alloc(f32, t_out * flatten) catch return error.OutOfMemory;
        for (0..t_out) |t| {
            for (0..128) |c| {
                const dst = rows[(t * flatten + c * f2)..][0..f2];
                const src = c2[(c * t2 + t) * f2 ..][0..f2];
                for (0..f2) |f| dst[f] = src[f] + p2[(t * f2 + f) * 128 + c];
            }
        }
        const emb = alloc.alloc(f32, t_out * d) catch return error.OutOfMemory;
        dispatch.matMulPar(rows, flatten, d, self.embed_out_w, self.embed_out_b, emb, threads);
        biasNorm(emb, self.embed_norm_bias, self.embed_norm_log_scale, d, threads);
        out.appendSlice(alloc, emb) catch return error.OutOfMemory;
        out_len += t_out;
    }
    return .{ .data = out.toOwnedSlice(alloc) catch return error.OutOfMemory, .len = out_len };
}

fn subsample(self: *const ZipformerModel, alloc: std.mem.Allocator, feats: []const f32, t_in: usize, threads: usize) LoadError!SubsampleOut {
    const cfg = self.cfg;
    if (cfg.stream_T > 0) return subsampleStreaming(self, alloc, feats, t_in, threads);
    const fdim: usize = cfg.feature_dim;
    if (t_in < 7 or fdim < 7) return error.DimensionMismatch;
    // conv0: k=3, pad (0,1) on (time, freq) -> time shrinks by 2
    const t0 = t_in - 2;
    const f0 = fdim;
    const c0 = alloc.alloc(f32, 8 * t0 * f0) catch return error.OutOfMemory;
    // input layout: [1][t_in][fdim]
    {
        const inp = alloc.alloc(f32, t_in * fdim) catch return error.OutOfMemory;
        @memcpy(inp, feats[0 .. t_in * fdim]);
        try conv2dInPlace(alloc, c0, inp, self.conv0_w, self.conv0_b, 1, 8, t_in, fdim, 3, 3, 1, 1, 0, 1, t0, f0, threads);
    }
    applySwooshR(c0);
    // conv1: k=3, stride 2 both
    const t1 = (t0 - 3) / 2 + 1;
    const f1 = (f0 - 3) / 2 + 1;
    const c1 = alloc.alloc(f32, 32 * t1 * f1) catch return error.OutOfMemory;
    try conv2dInPlace(alloc, c1, c0, self.conv1_w, self.conv1_b, 8, 32, t0, f0, 3, 3, 2, 2, 0, 0, t1, f1, threads);
    applySwooshR(c1);
    // conv2: k=3, stride (1,2)
    const t2 = t1 - 2;
    const f2 = (f1 - 3) / 2 + 1;
    const c2 = alloc.alloc(f32, 128 * t2 * f2) catch return error.OutOfMemory;
    try conv2dInPlace(alloc, c2, c1, self.conv2_w, self.conv2_b, 32, 128, t1, f1, 3, 3, 1, 2, 0, 0, t2, f2, threads);
    applySwooshR(c2);
    // ConvNeXt: depthwise k=7 pad 3, pw1, swooshL, pw2, residual add.
    // The 1x1 convs are GEMMs: run them rows-major ([pos][chan]) through
    // matMulPar instead of the old scalar channel-major loops, and fuse
    // the residual add into the final (T,C,F) transpose that feeds the
    // embed GEMM (rows[t][c*f2+f] = c2[c][t*f2+f] + p2row[t*f2+f][c]).
    const t_out = t2;
    const flatten = 128 * f2;
    const rows = alloc.alloc(f32, t_out * flatten) catch return error.OutOfMemory;
    {
        const pos2 = t2 * f2;
        const dw = alloc.alloc(f32, 128 * pos2) catch return error.OutOfMemory;
        depthwiseConv2d(dw, c2, self.cn_dw_w, self.cn_dw_b, 128, t2, f2, 7, 3, 3, t2, f2, threads);
        const hidden = 384;
        const dw_rows = alloc.alloc(f32, 128 * pos2) catch return error.OutOfMemory;
        transposeCMToRows(dw_rows, dw, 128, pos2);
        const p1 = try pointwiseRowsGEMM(alloc, dw_rows, 128, self.cn_pw1_w, self.cn_pw1_b, hidden, pos2, threads);
        applySwooshL(p1);
        const p2 = try pointwiseRowsGEMM(alloc, p1, hidden, self.cn_pw2_w, self.cn_pw2_b, 128, pos2, threads);
        for (0..t2) |t| {
            for (0..128) |c| {
                const dst = rows[(t * flatten + c * f2)..][0..f2];
                const src = c2[(c * t2 + t) * f2 ..][0..f2];
                for (0..f2) |f| dst[f] = src[f] + p2[(t * f2 + f) * 128 + c];
            }
        }
    }
    const d: usize = cfg.encoder_dim[0];
    const emb = alloc.alloc(f32, t_out * d) catch return error.OutOfMemory;
    if (self.embed_out_w.dim(1) != flatten) return error.DimensionMismatch;
    dispatch.matMulPar(rows, flatten, d, self.embed_out_w, self.embed_out_b, emb, threads);
    biasNorm(emb, self.embed_norm_bias, self.embed_norm_log_scale, d, threads);
    return .{ .data = emb, .len = t_out };
}

// ---------------------------------------------------------------------------
// SimpleDownsample / Upsample
// ---------------------------------------------------------------------------

fn downsample(x: []const f32, t: usize, c: usize, w: []const f32, ds: usize, out: []f32) usize {
    const t_out = (t + ds - 1) / ds;
    for (0..t_out) |to| {
        for (0..c) |ch| {
            var acc: f32 = 0;
            for (0..ds) |g| {
                const src = @min(to * ds + g, t - 1);
                acc += w[g] * x[src * c + ch];
            }
            out[to * c + ch] = acc;
        }
    }
    return t_out;
}

fn dumpStats(tag: []const u8, x: []const f32) void {
    if (x.len == 0) return;
    var sum: f32 = 0;
    var mx: f32 = 0;
    for (x) |v| {
        sum += v;
        mx = @max(mx, @abs(v));
    }
    common.dbgPrint("[zipformer] {s} n={d} mean={d:.6} absmax={d:.6} first4={d:.4},{d:.4},{d:.4},{d:.4}\n", .{ tag, x.len, sum / @as(f32, @floatFromInt(x.len)), mx, x[0], x[@min(1, x.len - 1)], x[@min(2, x.len - 1)], x[@min(3, x.len - 1)] });
}

// ---------------------------------------------------------------------------
// Layer modules
// ---------------------------------------------------------------------------

const LayerDims = struct {
    t: usize,
    c: usize,
    heads: usize,
    qhd: usize,
    phd: usize,
    vhd: usize,
    chunk: usize,
    left: usize,
    threads: usize,
    debug: bool = false,
};

/// Icefall chunk semantics: chunk_size -1 (here: 0) or any size >= seq_len
/// means the whole sequence is a single chunk. Fixed oversized constants
/// must not leak into the chunkwise-conv scale computation, whose right-edge
/// corrections are aligned to the true sequence length.
fn effChunk(chunk: usize, t: usize) usize {
    return if (chunk == 0 or chunk > t) t else chunk;
}

/// Relative-position attention weights, shape [heads][t][t].
fn attentionWeights(
    alloc: std.mem.Allocator,
    layer: *const Layer,
    x: []const f32,
    pe: []const f32,
    dims: LayerDims,
    aw: []f32,
) LoadError!void {
    const t = dims.t;
    const c = dims.c;
    const H = dims.heads;
    const qhd = dims.qhd;
    const phd = dims.phd;
    const Q = qhd * H;
    const P = phd * H;
    const in_dim = 2 * Q + P;
    if (layer.attn_weights.in_proj.w.dim(0) != in_dim or layer.attn_weights.in_proj.w.dim(1) != c) return error.DimensionMismatch;

    const proj = alloc.alloc(f32, t * in_dim) catch return error.OutOfMemory;
    linear(x, t, layer.attn_weights.in_proj, proj, dims.threads);
    // pos projection: (2t-1, pos_dim) -> (2t-1, P)
    const pos_dim: usize = if (layer.attn_weights.linear_pos.ndim == 2) layer.attn_weights.linear_pos.dim(1) else 0;
    if (pos_dim == 0) return error.DimensionMismatch;
    const pe_proj = alloc.alloc(f32, (2 * t - 1) * P) catch return error.OutOfMemory;
    dispatch.matMulPar(pe, pos_dim, P, layer.attn_weights.linear_pos, null, pe_proj, dims.threads);
    // Transpose to [head][pos_dim_per_head][2t-1] so each relative score adds
    // a contiguous vector instead of a scalar per key.
    const pos_len = 2 * t - 1;
    const pos_t = alloc.alloc(f32, P * pos_len) catch return error.OutOfMemory;
    for (0..pos_len) |r| {
        for (0..P) |ch| pos_t[ch * pos_len + r] = pe_proj[r * P + ch];
    }

    // q.k^T per head
    for (0..H) |h| {
        const qh = alloc.alloc(f32, t * qhd) catch return error.OutOfMemory;
        const kh = alloc.alloc(f32, t * qhd) catch return error.OutOfMemory;
        for (0..t) |i| {
            for (0..qhd) |j| {
                qh[i * qhd + j] = proj[i * in_dim + h * qhd + j];
                kh[i * qhd + j] = proj[i * in_dim + Q + h * qhd + j];
            }
        }
        const kv = dt.TensorView{ .bytes = std.mem.sliceAsBytes(kh), .dtype = .f32, .shape = .{ t, qhd, 0, 0 }, .ndim = 2 };
        const sc = aw[h * t * t ..][0 .. t * t];
        dispatch.matMulParDynamic(qh, qhd, t, kv, null, sc, dims.threads);
        // add relative position scores
        const chunk = effChunk(dims.chunk, t);
        const left_chunks = dims.left / chunk;

        for (0..t) |ti| {
            const row = sc[ti * t ..][0..t];
            const base = (t - 1) - ti;
            for (0..phd) |pd| {
                const scale = proj[ti * in_dim + 2 * Q + h * phd + pd];
                const pv = pos_t[(h * phd + pd) * pos_len + base ..][0..t];
                for (row, pv) |*rv, pvv| rv.* += scale * pvv;
            }
            // Mask outside the [cq-left_chunks, cq] chunk window (same set
            // as the per-key ck test, without a division per key).
            const cq = ti / chunk;
            const lo: usize = if (cq > left_chunks) (cq - left_chunks) * chunk else 0;
            const hi: usize = @min(t, (cq + 1) * chunk);
            for (row[0..lo]) |*v| v.* = -1000;
            for (row[hi..t]) |*v| v.* = -1000;
            dispatch.softmaxInPlace(row);
        }
    }
}

fn selfAttention(
    alloc: std.mem.Allocator,
    module: *const SelfAttn,
    x: []const f32,
    aw: []const f32,
    dims: LayerDims,
    out: []f32,
) LoadError!void {
    const t = dims.t;
    const H = dims.heads;
    const vhd = dims.vhd;
    const V = H * vhd;
    const v = alloc.alloc(f32, t * V) catch return error.OutOfMemory;
    linear(x, t, module.in_proj, v, dims.threads);
    const res = alloc.alloc(f32, t * V) catch return error.OutOfMemory;
    const vh = alloc.alloc(f32, vhd * t) catch return error.OutOfMemory;
    const oh = alloc.alloc(f32, t * vhd) catch return error.OutOfMemory;
    for (0..H) |h| {
        for (0..t) |j| {
            for (0..vhd) |d| vh[d * t + j] = v[j * V + h * vhd + d];
        }
        const wv = dt.TensorView{ .bytes = std.mem.sliceAsBytes(vh), .dtype = .f32, .shape = .{ vhd, t, 0, 0 }, .ndim = 2 };
        dispatch.matMulParDynamic(aw[h * t * t ..][0 .. t * t], t, vhd, wv, null, oh, dims.threads);
        for (0..t) |i| {
            for (0..vhd) |d| res[i * V + h * vhd + d] = oh[i * vhd + d];
        }
    }
    linear(res, t, module.out_proj, out, dims.threads);
}

fn nonlinAttention(
    alloc: std.mem.Allocator,
    layer: *const Layer,
    x: []const f32,
    aw0: []const f32,
    dims: LayerDims,
    out: []f32,
) LoadError!void {
    const t = dims.t;
    const c = dims.c;
    const H = dims.heads;
    const hidden = 3 * c / 4;
    if (hidden % H != 0) return error.DimensionMismatch;
    const hd = hidden / H;
    const y = alloc.alloc(f32, t * 3 * hidden) catch return error.OutOfMemory;
    linear(x, t, layer.nonlin.in_proj, y, dims.threads);
    const z = alloc.alloc(f32, t * hidden) catch return error.OutOfMemory;
    const g = alloc.alloc(f32, t * hidden) catch return error.OutOfMemory;
    {
        const V = @Vector(8, f32);
        const one: V = @splat(1.0);
        const zero: V = @splat(0.0);
        const two: V = @splat(2.0);
        for (0..t) |i| {
            const yrow = y[i * 3 * hidden ..][0 .. 3 * hidden];
            const zrow = z[i * hidden ..][0..hidden];
            const grow = g[i * hidden ..][0..hidden];
            var j: usize = 0;
            while (j + 8 <= hidden) : (j += 8) {
                const v: V = yrow[j..][0..8].*;
                // tanh(v) = sign(v) * (1-e)/(1+e), e = exp(-2|v|) in (0,1]
                const e = expVec8(-two * @abs(v));
                const th0 = (one - e) / (one + e);
                const th = @select(f32, v < zero, -th0, th0);
                const mid: V = yrow[hidden + j ..][0..8].*;
                zrow[j..][0..8].* = mid * th;
                grow[j..][0..8].* = yrow[2 * hidden + j ..][0..8].*;
            }
            while (j < hidden) : (j += 1) {
                const s = std.math.tanh(yrow[j]);
                zrow[j] = yrow[hidden + j] * s;
                grow[j] = yrow[2 * hidden + j];
            }
        }
    }
    const zh = alloc.alloc(f32, hd * t) catch return error.OutOfMemory;
    const oh = alloc.alloc(f32, t * hd) catch return error.OutOfMemory;
    const res = alloc.alloc(f32, t * hidden) catch return error.OutOfMemory;
    for (0..H) |h| {
        for (0..t) |j| {
            for (0..hd) |d| zh[d * t + j] = z[j * hidden + h * hd + d];
        }
        const wz = dt.TensorView{ .bytes = std.mem.sliceAsBytes(zh), .dtype = .f32, .shape = .{ hd, t, 0, 0 }, .ndim = 2 };
        dispatch.matMulParDynamic(aw0, t, hd, wz, null, oh, dims.threads);
        for (0..t) |i| {
            for (0..hd) |d| res[i * hidden + h * hd + d] = oh[i * hd + d] * g[i * hidden + h * hd + d];
        }
    }
    linear(res, t, layer.nonlin.out_proj, out, dims.threads);
}

/// Fused causal + chunkwise depthwise convs of a ConvModule, one parallel
/// dispatch per module (previously: 1 dispatch for causal plus one per
/// time-chunk — with chunk=8 that was ~25 thread spawn/join cycles per
/// module, which dominated the conv modules' wall time). Each channel is
/// independent, so one row per channel computes both outputs; accumulation
/// order over kernel taps is identical to the unfused version.
/// `xc` is channel-major [c][len] with `left_pad` zeros before position 0.
fn convDepthwiseFused(
    causal_out: []f32,
    chunk_out: []f32,
    xc: []const f32,
    causal_w: []const f32,
    causal_b: []const f32,
    chunk_w: []const f32,
    chunk_b: []const f32,
    chunk_scale: []const f32,
    c: usize,
    t: usize,
    len: usize,
    left_pad: usize,
    chunk: usize,
    kernel: usize,
    causal_k: usize,
    threads: usize,
) void {
    const Ctx = struct {
        causal_out: []f32,
        chunk_out: []f32,
        xc: []const f32,
        causal_w: []const f32,
        causal_b: []const f32,
        chunk_w: []const f32,
        chunk_b: []const f32,
        chunk_scale: []const f32,
        c: usize,
        t: usize,
        len: usize,
        left_pad: usize,
        chunk: usize,
        kernel: usize,
        causal_k: usize,
        fn row(ctx: *@This(), ch: usize) void {
            const xrow = ctx.xc[ch * ctx.len ..][0..ctx.len];
            const crow = ctx.causal_out[ch * ctx.t ..][0..ctx.t];
            const krow = ctx.chunk_out[ch * ctx.t ..][0..ctx.t];
            // Causal: src = i+ki, always < len (= left_pad+t+right_pad)
            // for i < t, ki < causal_k = left_pad+1, so no bounds checks.
            const cw = ctx.causal_w[ch * ctx.causal_k ..][0..ctx.causal_k];
            const cb = ctx.causal_b[ch];
            for (0..ctx.t) |i| {
                var acc: f32 = cb;
                for (0..ctx.causal_k) |ki| acc += cw[ki] * xrow[i + ki];
                crow[i] = acc;
            }
            // Chunkwise: window clamped to the position's own chunk.
            const kw = ctx.chunk_w[ch * ctx.kernel ..][0..ctx.kernel];
            const kb = ctx.chunk_b[ch];
            const cs_base0 = ch * ctx.kernel;
            const cs_base1 = (ctx.c + ch) * ctx.kernel;
            var base: usize = 0;
            while (base < ctx.t) : (base += ctx.chunk) {
                const i_end = @min(ctx.chunk, ctx.t - base);
                const xbase = ctx.left_pad + base;
                for (0..i_end) |i| {
                    var acc: f32 = kb;
                    const ki_lo: usize = if (ctx.left_pad > i) ctx.left_pad - i else 0;
                    const v: i64 = @as(i64, @intCast(ctx.left_pad)) + @as(i64, @intCast(ctx.chunk)) - @as(i64, @intCast(i));
                    const ki_hi: usize = @min(ctx.kernel, @as(usize, @intCast(@max(v, 0))));
                    for (ki_lo..ki_hi) |ki| acc += kw[ki] * xrow[xbase + (i + ki - ctx.left_pad)];
                    var sc: f32 = 1.0;
                    if (ctx.chunk < ctx.kernel) {
                        sc += ctx.chunk_scale[cs_base0 + i];
                        sc += ctx.chunk_scale[cs_base1 + (ctx.kernel - ctx.chunk + i)];
                    } else {
                        if (i < ctx.kernel) sc += ctx.chunk_scale[cs_base0 + i];
                        if (i >= ctx.chunk - ctx.kernel) sc += ctx.chunk_scale[cs_base1 + (i - (ctx.chunk - ctx.kernel))];
                    }
                    krow[base + i] = acc * sc;
                }
            }
        }
    };
    var ctx = Ctx{ .causal_out = causal_out, .chunk_out = chunk_out, .xc = xc, .causal_w = causal_w, .causal_b = causal_b, .chunk_w = chunk_w, .chunk_b = chunk_b, .chunk_scale = chunk_scale, .c = c, .t = t, .len = len, .left_pad = left_pad, .chunk = chunk, .kernel = kernel, .causal_k = causal_k };
    pool.parRows(Ctx, &ctx, c, threads, Ctx.row);
}

fn convModule(
    alloc: std.mem.Allocator,
    module: *const ConvModule,
    x: []const f32,
    dims: LayerDims,
    out: []f32,
) LoadError!void {
    const t = dims.t;
    const c = dims.c;
    const threads = dims.threads;
    const half_k: usize = module.chunk_w.len / c; // kernel
    const kernel = half_k;
    const left_pad = kernel / 2;
    const causal_k = left_pad + 1;
    const proj = alloc.alloc(f32, t * 2 * c) catch return error.OutOfMemory;
    linear(x, t, module.in_proj, proj, threads);
    if (dims.debug) dumpStats("conv_in", proj);
    glu(proj, t, c);
    if (dims.debug) dumpStats("conv_glu", proj[0 .. t * c]);
    // to channel-major with left/right padding
    const chunk = effChunk(dims.chunk, t);
    const right_pad = (chunk - (t % chunk)) % chunk;
    const len = left_pad + t + right_pad;
    const xc = alloc.alloc(f32, c * len) catch return error.OutOfMemory;
    @memset(xc, 0);
    // Blocked [t][c] -> [c][len] scatter (32x32 tiles; both sides contiguous
    // within a tile instead of one cache line per element).
    {
        const B: usize = 32;
        var ib: usize = 0;
        while (ib < t) : (ib += B) {
            const iend = @min(ib + B, t);
            var cb: usize = 0;
            while (cb < c) : (cb += B) {
                const cend = @min(cb + B, c);
                for (ib..iend) |i| {
                    for (cb..cend) |ch| xc[ch * len + left_pad + i] = proj[i * c + ch];
                }
            }
        }
    }
    const causal = alloc.alloc(f32, c * t) catch return error.OutOfMemory;
    const chunk_out = alloc.alloc(f32, c * t) catch return error.OutOfMemory;
    convDepthwiseFused(causal, chunk_out, xc, module.causal_w, module.causal_b, module.chunk_w, module.chunk_b, module.chunk_scale, c, t, len, left_pad, chunk, kernel, causal_k, threads);
    if (dims.debug) {
        dumpStats("conv_causal", causal);
        dumpStats("conv_chunk", chunk_out);
    }
    // combine + back to time-major (blocked like the scatter above)
    const comb = alloc.alloc(f32, t * c) catch return error.OutOfMemory;
    {
        const B: usize = 32;
        var ib: usize = 0;
        while (ib < t) : (ib += B) {
            const iend = @min(ib + B, t);
            var cb: usize = 0;
            while (cb < c) : (cb += B) {
                const cend = @min(cb + B, c);
                for (ib..iend) |i| {
                    for (cb..cend) |ch| comb[i * c + ch] = chunk_out[ch * t + i] + causal[ch * t + i];
                }
            }
        }
    }
    if (dims.debug) dumpStats("conv_sum", comb);
    applySwooshR(comb);
    linear(comb, t, module.out_proj, out, threads);
}

fn feedForward(
    alloc: std.mem.Allocator,
    module: *const FeedForward,
    x: []const f32,
    dims: LayerDims,
    out: []f32,
) LoadError!void {
    const mid = alloc.alloc(f32, dims.t * module.in_proj.w.dim(0)) catch return error.OutOfMemory;
    linear(x, dims.t, module.in_proj, mid, dims.threads);
    applySwooshL(mid);
    linear(mid, dims.t, module.out_proj, out, dims.threads);
}


fn validGraphWeight(w: dt.TensorView, rows: usize, cols: usize, want: dt.DType) bool {
    const esz: usize = switch (want) {
        .f32 => 4,
        .f16, .bf16 => 2,
        else => return false,
    };
    return w.dtype == want and w.ndim >= 2 and w.dim(0) == rows and w.dim(1) == cols and w.bytes.len == rows * cols * esz;
}

/// Graph weight kind: 0 = f32, 1 = bf16, 2 = f16.
fn graphWeightKind(w: dt.TensorView) ?struct { kind: u32, want: dt.DType } {
    return switch (w.dtype) {
        .f32 => .{ .kind = 0, .want = .f32 },
        .bf16 => .{ .kind = 1, .want = .bf16 },
        .f16 => .{ .kind = 2, .want = .f16 },
        else => null,
    };
}

fn linBytes(w: dt.TensorView) []const u8 {
    return w.bytes;
}

fn biasBytes(b: ?[]const f32) []const u8 {
    return if (b) |v| std.mem.sliceAsBytes(v) else &.{};
}

fn tryMetalStack(self: *const ZipformerModel, alloc: std.mem.Allocator, stack: *const Stack, cur: []const f32, pe_in: []const f32, ct: usize, out: []f32) bool {
    if (!metal.supported or stack.layers.len == 0 or ct == 0 or ct > 4096) { metal.logFallback("zipformer.stack", "unsupported"); return false; }
    const cfg = self.cfg;
    const dim: usize = stack.dim;
    const heads: usize = stack.heads;
    const wk = graphWeightKind(stack.layers[0].ff1.in_proj.w) orelse {
        metal.logFallback("zipformer.stack", "weight-dtype");
        return false;
    };
    const Q = heads * cfg.query_head_dim;
    const P = heads * cfg.pos_head_dim;
    const V = heads * cfg.value_head_dim;
    const hidden = 3 * dim / 4;
    const glayers = alloc.alloc(metal.ZipformerGraphLayer, stack.layers.len) catch return false;
    var ff1_0: usize = 0;
    var ff2_0: usize = 0;
    var ff3_0: usize = 0;
    for (stack.layers, 0..) |*layer, i| {
        const ff1 = layer.ff1.in_proj.w.dim(0);
        const ff2 = layer.ff2.in_proj.w.dim(0);
        const ff3 = layer.ff3.in_proj.w.dim(0);
        if (i == 0) {
            ff1_0 = ff1;
            ff2_0 = ff2;
            ff3_0 = ff3;
        } else if (ff1 != ff1_0 or ff2 != ff2_0 or ff3 != ff3_0) {
            metal.logFallback("zipformer.stack", "ff-mismatch");
            return false;
        }
        if (!validGraphWeight(layer.attn_weights.in_proj.w, 2 * Q + P, dim, wk.want)) { metal.logFallback("zipformer.stack", "aw-weight"); return false; }
        if (!validGraphWeight(layer.attn_weights.linear_pos, P, cfg.pos_dim, wk.want)) { metal.logFallback("zipformer.stack", "linpos-weight"); return false; }
        if (!validGraphWeight(layer.ff1.in_proj.w, ff1, dim, wk.want) or !validGraphWeight(layer.ff1.out_proj.w, dim, ff1, wk.want)) { metal.logFallback("zipformer.stack", "ff1-weight"); return false; }
        if (!validGraphWeight(layer.ff2.in_proj.w, ff2, dim, wk.want) or !validGraphWeight(layer.ff2.out_proj.w, dim, ff2, wk.want)) { metal.logFallback("zipformer.stack", "ff2-weight"); return false; }
        if (!validGraphWeight(layer.ff3.in_proj.w, ff3, dim, wk.want) or !validGraphWeight(layer.ff3.out_proj.w, dim, ff3, wk.want)) { metal.logFallback("zipformer.stack", "ff3-weight"); return false; }
        if (!validGraphWeight(layer.self_attn1.in_proj.w, V, dim, wk.want) or !validGraphWeight(layer.self_attn1.out_proj.w, dim, V, wk.want)) { metal.logFallback("zipformer.stack", "sa1-weight"); return false; }
        if (!validGraphWeight(layer.self_attn2.in_proj.w, V, dim, wk.want) or !validGraphWeight(layer.self_attn2.out_proj.w, dim, V, wk.want)) { metal.logFallback("zipformer.stack", "sa2-weight"); return false; }
        if (!validGraphWeight(layer.nonlin.in_proj.w, 3 * hidden, dim, wk.want) or !validGraphWeight(layer.nonlin.out_proj.w, dim, hidden, wk.want)) { metal.logFallback("zipformer.stack", "nonlin-weight"); return false; }
        if (!validGraphWeight(layer.conv1.in_proj.w, 2 * dim, dim, wk.want) or !validGraphWeight(layer.conv1.out_proj.w, dim, dim, wk.want)) { metal.logFallback("zipformer.stack", "conv1-weight"); return false; }
        if (!validGraphWeight(layer.conv2.in_proj.w, 2 * dim, dim, wk.want) or !validGraphWeight(layer.conv2.out_proj.w, dim, dim, wk.want)) { metal.logFallback("zipformer.stack", "conv2-weight"); return false; }
        glayers[i] = .{
            .aw_in_w = linBytes(layer.attn_weights.in_proj.w),
            .aw_in_b = biasBytes(layer.attn_weights.in_proj.b),
            .linpos_w = linBytes(layer.attn_weights.linear_pos),
            .sa1_in_w = linBytes(layer.self_attn1.in_proj.w),
            .sa1_in_b = biasBytes(layer.self_attn1.in_proj.b),
            .sa1_out_w = linBytes(layer.self_attn1.out_proj.w),
            .sa1_out_b = biasBytes(layer.self_attn1.out_proj.b),
            .sa2_in_w = linBytes(layer.self_attn2.in_proj.w),
            .sa2_in_b = biasBytes(layer.self_attn2.in_proj.b),
            .sa2_out_w = linBytes(layer.self_attn2.out_proj.w),
            .sa2_out_b = biasBytes(layer.self_attn2.out_proj.b),
            .nonlin_in_w = linBytes(layer.nonlin.in_proj.w),
            .nonlin_in_b = biasBytes(layer.nonlin.in_proj.b),
            .nonlin_out_w = linBytes(layer.nonlin.out_proj.w),
            .nonlin_out_b = biasBytes(layer.nonlin.out_proj.b),
            .ff1_in_w = linBytes(layer.ff1.in_proj.w),
            .ff1_in_b = biasBytes(layer.ff1.in_proj.b),
            .ff1_out_w = linBytes(layer.ff1.out_proj.w),
            .ff1_out_b = biasBytes(layer.ff1.out_proj.b),
            .ff2_in_w = linBytes(layer.ff2.in_proj.w),
            .ff2_in_b = biasBytes(layer.ff2.in_proj.b),
            .ff2_out_w = linBytes(layer.ff2.out_proj.w),
            .ff2_out_b = biasBytes(layer.ff2.out_proj.b),
            .ff3_in_w = linBytes(layer.ff3.in_proj.w),
            .ff3_in_b = biasBytes(layer.ff3.in_proj.b),
            .ff3_out_w = linBytes(layer.ff3.out_proj.w),
            .ff3_out_b = biasBytes(layer.ff3.out_proj.b),
            .conv1_in_w = linBytes(layer.conv1.in_proj.w),
            .conv1_in_b = biasBytes(layer.conv1.in_proj.b),
            .conv1_out_w = linBytes(layer.conv1.out_proj.w),
            .conv1_out_b = biasBytes(layer.conv1.out_proj.b),
            .conv1_causal_w = std.mem.sliceAsBytes(layer.conv1.causal_w),
            .conv1_causal_b = std.mem.sliceAsBytes(layer.conv1.causal_b),
            .conv1_chunk_w = std.mem.sliceAsBytes(layer.conv1.chunk_w),
            .conv1_chunk_b = std.mem.sliceAsBytes(layer.conv1.chunk_b),
            .conv1_chunk_scale = std.mem.sliceAsBytes(layer.conv1.chunk_scale),
            .conv2_in_w = linBytes(layer.conv2.in_proj.w),
            .conv2_in_b = biasBytes(layer.conv2.in_proj.b),
            .conv2_out_w = linBytes(layer.conv2.out_proj.w),
            .conv2_out_b = biasBytes(layer.conv2.out_proj.b),
            .conv2_causal_w = std.mem.sliceAsBytes(layer.conv2.causal_w),
            .conv2_causal_b = std.mem.sliceAsBytes(layer.conv2.causal_b),
            .conv2_chunk_w = std.mem.sliceAsBytes(layer.conv2.chunk_w),
            .conv2_chunk_b = std.mem.sliceAsBytes(layer.conv2.chunk_b),
            .conv2_chunk_scale = std.mem.sliceAsBytes(layer.conv2.chunk_scale),
            .norm_bias = std.mem.sliceAsBytes(layer.norm_bias),
            .norm_log_scale = layer.norm_log_scale,
            .bypass_scale = std.mem.sliceAsBytes(layer.bypass_scale),
            .bypass_mid_scale = std.mem.sliceAsBytes(layer.bypass_mid_scale),
        };
    }
    const ff1 = stack.layers[0].ff1.in_proj.w.dim(0);
    const ff2 = stack.layers[0].ff2.in_proj.w.dim(0);
    const ff3 = stack.layers[0].ff3.in_proj.w.dim(0);
    const ok = metal.zipformerStackGraph(
        alloc,
        cur,
        pe_in,
        glayers,
        ct,
        dim,
        heads,
        cfg.query_head_dim,
        cfg.pos_head_dim,
        cfg.value_head_dim,
        ff1,
        ff2,
        ff3,
        effChunk(stack.chunk, ct),
        stack.left,
        cfg.pos_dim,
        wk.kind,
        out,
    );
    if (!ok) metal.logFallback("zipformer.stack", "graph-failed");
    return ok;
}

fn encoderLayer(
    alloc: std.mem.Allocator,
    layer: *const Layer,
    x: []const f32,
    pe: []const f32,
    dims: LayerDims,
) LoadError![]const f32 {
    const t = dims.t;
    const c = dims.c;
    const dbg = dims.debug;
    const aw = alloc.alloc(f32, dims.heads * t * t) catch return error.OutOfMemory;
    try attentionWeights(alloc, layer, x, pe, dims, aw);
    if (dbg) {
        dumpStats("aw", aw[0 .. dims.heads * t * t]);
    }

    const src = alloc.alloc(f32, t * c) catch return error.OutOfMemory;
    @memcpy(src, x);
    const orig = alloc.alloc(f32, t * c) catch return error.OutOfMemory;
    @memcpy(orig, x);
    const tmp = alloc.alloc(f32, t * c) catch return error.OutOfMemory;

    try feedForward(alloc, &layer.ff1, src, dims, tmp);
    addInPlace(src, tmp);
    if (dbg) dumpStats("ff1", src);

    try nonlinAttention(alloc, layer, src, aw[0 .. t * t], dims, tmp);
    addInPlace(src, tmp);
    if (dbg) dumpStats("na", src);

    try selfAttention(alloc, &layer.self_attn1, src, aw, dims, tmp);
    addInPlace(src, tmp);
    if (dbg) dumpStats("sa1", src);

    try convModule(alloc, &layer.conv1, src, dims, tmp);
    addInPlace(src, tmp);
    if (dbg) dumpStats("conv1", src);

    try feedForward(alloc, &layer.ff2, src, dims, tmp);
    addInPlace(src, tmp);
    if (dbg) dumpStats("ff2", src);

    bypass(src, orig, layer.bypass_mid_scale, c);
    if (dbg) dumpStats("bmid", src);

    try selfAttention(alloc, &layer.self_attn2, src, aw, dims, tmp);
    addInPlace(src, tmp);
    if (dbg) dumpStats("sa2", src);

    try convModule(alloc, &layer.conv2, src, dims, tmp);
    addInPlace(src, tmp);
    if (dbg) dumpStats("conv2", src);

    try feedForward(alloc, &layer.ff3, src, dims, tmp);
    addInPlace(src, tmp);
    if (dbg) dumpStats("ff3", src);

    biasNorm(src, layer.norm_bias, layer.norm_log_scale, c, dims.threads);
    if (dbg) dumpStats("norm", src);

    bypass(src, orig, layer.bypass_scale, c);
    if (dbg) dumpStats("byp", src);
    return src;
}

// ---------------------------------------------------------------------------
// Encoder orchestration
// ---------------------------------------------------------------------------

fn compactPosEncoding(alloc: std.mem.Allocator, t: usize, pos_dim: usize) LoadError![]const f32 {
    const ttot = t; // offline: left_context_len = 0
    const n_rows = 2 * ttot - 1;
    const pe = alloc.alloc(f32, n_rows * pos_dim) catch return error.OutOfMemory;
    const compression: f64 = @sqrt(@as(f64, @floatFromInt(pos_dim)));
    const length_scale: f64 = 1.0 * @as(f64, @floatFromInt(pos_dim)) / (2.0 * std.math.pi);
    const half = pos_dim / 2;
    for (0..n_rows) |r| {
        const off: f64 = @floatFromInt(@as(i64, @intCast(r)) - @as(i64, @intCast(ttot - 1)));
        const sign: f64 = if (off > 0) 1.0 else if (off < 0) -1.0 else 0.0;
        const xc = compression * sign * (@log(@abs(off) + compression) - @log(compression));
        const xa = std.math.atan(xc / length_scale);
        for (0..half) |i| {
            const freq: f64 = @floatFromInt(1 + i);
            pe[r * pos_dim + 2 * i] = @floatCast(@cos(xa * freq));
            pe[r * pos_dim + 2 * i + 1] = @floatCast(@sin(xa * freq));
        }
        pe[r * pos_dim + pos_dim - 1] = 1.0;
    }
    return pe;
}

pub const EncOut = struct { data: []const f32, len: usize };

pub fn encode(self: *const ZipformerModel, alloc: std.mem.Allocator, feats: []const f32, t_in: usize, threads: u32) LoadError!EncOut {
    return encodeDebug(self, alloc, feats, t_in, threads, false);
}

pub fn encodeDebug(self: *const ZipformerModel, alloc: std.mem.Allocator, feats: []const f32, t_in: usize, threads: u32, debug: bool) LoadError!EncOut {
    const cfg = self.cfg;
    const th: usize = threads;
    const sub = try subsample(self, alloc, feats, t_in, th);
    if (debug) dumpStats("embed", sub.data);
    var x = sub.data;
    var t = sub.len;

    const n = cfg.num_stacks;
    const outputs = alloc.alloc([]const f32, n) catch return error.OutOfMemory;
    const out_lens = alloc.alloc(usize, n) catch return error.OutOfMemory;
    var max_dim: usize = 0;
    for (0..n) |i| max_dim = @max(max_dim, cfg.encoder_dim[i]);

    for (0..n) |si| {
        const stack = &self.stacks[si];
        // convert channels
        const dim = stack.dim;
        const xc = alloc.alloc(f32, t * dim) catch return error.OutOfMemory;
        if (dim <= x.len / t) {
            for (0..t) |i| @memcpy(xc[i * dim ..][0..dim], x[i * (x.len / t) ..][0..dim]);
        } else {
            const c_in = x.len / t;
            for (0..t) |i| {
                @memcpy(xc[i * dim ..][0..c_in], x[i * c_in ..][0..c_in]);
                @memset(xc[i * dim + c_in ..][0 .. dim - c_in], 0);
            }
        }
        const orig_t = t;
        const orig = xc;
        var cur: []const f32 = xc;
        var ct = t;
        if (stack.ds > 1) {
            const ds_t = (ct + stack.ds - 1) / stack.ds;
            const dsbuf = alloc.alloc(f32, ds_t * dim) catch return error.OutOfMemory;
            ct = downsample(cur, ct, dim, stack.ds_w, stack.ds, dsbuf);
            cur = dsbuf;
        }
        const pe = try compactPosEncoding(alloc, ct, cfg.pos_dim);
        const dims = LayerDims{
            .t = ct,
            .c = dim,
            .heads = stack.heads,
            .qhd = cfg.query_head_dim,
            .phd = cfg.pos_head_dim,
            .vhd = cfg.value_head_dim,
            .chunk = stack.chunk,
            .left = stack.left,
            .threads = th,
            .debug = debug and si == 0,
        };
        var used_metal = false;
        {
            const mout = try alloc.alloc(f32, ct * dim);
            if (tryMetalStack(self, alloc, stack, cur, pe, ct, mout)) {
                cur = mout;
                used_metal = true;
            }
        }
        if (!used_metal) for (stack.layers, 0..) |*layer, li| {
            var ldims = dims;
            ldims.debug = dims.debug and li == 0;
            cur = try encoderLayer(alloc, layer, cur, pe, ldims);
            if (debug) {
                var tag_buf: [32]u8 = undefined;
                const tag = std.fmt.bufPrint(&tag_buf, "s{d}l{d}", .{ si, li }) catch "s?l?";
                dumpStats(tag, cur);
            }
        };
        if (debug) {
            var tag_buf: [32]u8 = undefined;
            const tag = std.fmt.bufPrint(&tag_buf, "stack{d}", .{si}) catch "stack?";
            dumpStats(tag, cur);
        }
        if (stack.ds > 1) {
            const up = alloc.alloc(f32, ct * stack.ds * dim) catch return error.OutOfMemory;
            for (0..ct) |i| {
                for (0..stack.ds) |r| {
                    @memcpy(up[(i * stack.ds + r) * dim ..][0..dim], cur[i * dim ..][0..dim]);
                }
            }
            const comb = alloc.alloc(f32, orig_t * dim) catch return error.OutOfMemory;
            // out_combiner: src_orig + (upsampled - src_orig) * bypass_scale
            for (0..orig_t) |i| {
                for (0..dim) |j| {
                    const o = orig[i * dim + j];
                    comb[i * dim + j] = o + (up[i * dim + j] - o) * stack.out_bypass[j];
                }
            }
            outputs[si] = comb;
            out_lens[si] = orig_t;
            t = orig_t;
            x = comb;
        } else {
            outputs[si] = cur;
            out_lens[si] = ct;
            x = cur;
        }
    }

    // Full-dim output: start from the last stack, take channel ranges from the
    // most recent earlier stack that has a larger dimension.
    const max_dimv = max_dim;
    const full = alloc.alloc(f32, out_lens[n - 1] * max_dimv) catch return error.OutOfMemory;
    const t_out = out_lens[n - 1];
    var cur_dim: usize = cfg.encoder_dim[n - 1];
    for (0..t_out) |i| {
        @memcpy(full[i * max_dimv ..][0..cur_dim], outputs[n - 1][i * cur_dim ..][0..cur_dim]);
    }
    var oi: usize = n - 1;
    while (oi > 0) {
        oi -= 1;
        const dd = cfg.encoder_dim[oi];
        if (dd > cur_dim) {
            for (0..t_out) |i| {
                @memcpy(full[i * max_dimv + cur_dim ..][0 .. dd - cur_dim], outputs[oi][i * dd + cur_dim ..][0 .. dd - cur_dim]);
            }
            cur_dim = dd;
        }
    }
    // final downsample /2
    const t_final = (t_out + 1) / 2;
    const final = alloc.alloc(f32, t_final * max_dimv) catch return error.OutOfMemory;
    _ = downsample(full, t_out, max_dimv, self.final_ds_w, 2, final);

    if (debug) dumpStats("final", final);
    if (self.encoder_proj_w) |pw| {
        const pd = pw.dim(0);
        const proj = alloc.alloc(f32, t_final * pd) catch return error.OutOfMemory;
        dispatch.matMulPar(final, max_dimv, pd, pw, self.encoder_proj_b, proj, th);
        return .{ .data = proj, .len = t_final };
    }
    return .{ .data = final, .len = t_final };
}

// ---------------------------------------------------------------------------
// CTC decode
// ---------------------------------------------------------------------------

pub fn ctcGreedy(alloc: std.mem.Allocator, ids: []const u32) LoadError![]const u32 {
    var out: std.ArrayList(u32) = .empty;
    errdefer out.deinit(alloc);
    var prev: ?u32 = null;
    for (ids) |id| {
        if (id == prev) continue;
        if (id != 0) out.append(alloc, id) catch return error.OutOfMemory;
        prev = id;
    }
    return out.toOwnedSlice(alloc) catch return error.OutOfMemory;
}

// ---------------------------------------------------------------------------
// Transducer (RNNT) decode
// ---------------------------------------------------------------------------

fn decoderStep(self: *const ZipformerModel, ctx: []const i32, out: []f32, tmp: []f32, threads: usize, debug: bool) LoadError!void {
    const cfg = self.cfg;
    const dd: usize = cfg.decoder_dim;
    const C: usize = cfg.context_size;
    const emb = self.dec_embed orelse return error.UnsupportedFormat;
    const cw = self.dec_conv_w orelse return error.UnsupportedFormat;
    if (tmp.len < dd * C or out.len < dd) return error.DimensionMismatch;
    const e = tmp[0 .. dd * C];
    // Negative context ids are left-padding at utterance start: icefall
    // embeds them as zero vectors (embedding clamp + (y>=0) mask).
    for (0..C) |k| {
        if (ctx[k] < 0) {
            @memset(e[k * dd ..][0..dd], 0);
        } else {
            dispatch.copyRow(e[k * dd ..][0..dd], emb, @intCast(ctx[k]));
        }
    }
    for (0..dd) |o| {
        const g = o / 4;
        var acc: f32 = 0;
        for (0..4) |j| {
            const in_ch = g * 4 + j;
            for (0..C) |k| acc += cw[(o * 4 + j) * C + k] * e[k * dd + in_ch];
        }
        out[o] = @max(acc, 0);
    }
    _ = threads;
    _ = debug;
}

fn joinerStep(self: *const ZipformerModel, enc: []const f32, dec: []const f32, logits: []f32, tmp: []f32, threads: usize) LoadError!void {
    const jd: usize = self.cfg.joiner_dim;
    if (enc.len < jd or dec.len < self.cfg.decoder_dim) return error.DimensionMismatch;
    dispatch.matVec(self.dec_proj_w.?, dec, self.dec_proj_b, tmp[0..jd], threads);
    for (0..jd) |j| tmp[j] = std.math.tanh(tmp[j] + enc[j]);
    dispatch.matVec(self.join_out_w.?, tmp[0..jd], self.join_out_b, logits, threads);
}

fn transducer(self: *const ZipformerModel, alloc: std.mem.Allocator, enc: EncOut, params: common.DecodeParams) LoadError![]const u32 {
    const cfg = self.cfg;
    const C: usize = cfg.context_size;
    const dd: usize = cfg.decoder_dim;
    const jd: usize = cfg.joiner_dim;
    const vocab: usize = cfg.vocab_size;
    const th: usize = params.threads;
    const edim = enc.data.len / enc.len;
    if (edim < jd) return error.DimensionMismatch;
    const ctx = alloc.alloc(i32, C) catch return error.OutOfMemory;
    // Icefall initial context: [-1]*(C-1) + [blank] (beam_search.py).
    for (ctx) |*v| v.* = -1;
    if (C > 0) ctx[C - 1] = @intCast(cfg.blank_id);
    const dec_tmp = alloc.alloc(f32, dd * C) catch return error.OutOfMemory;
    const dec_out = alloc.alloc(f32, dd) catch return error.OutOfMemory;
    try decoderStep(self, ctx, dec_out, dec_tmp, th, params.debug_dump);
    const logits = alloc.alloc(f32, vocab) catch return error.OutOfMemory;
    const jtmp = alloc.alloc(f32, jd) catch return error.OutOfMemory;
    var ids: std.ArrayList(u32) = .empty;
    errdefer ids.deinit(alloc);
    const hot_trie: ?common.HotwordTrie = if (params.hotword_seqs.len > 0 and params.hotword_boost != 0)
        try common.HotwordTrie.build(alloc, params.hotword_seqs)
    else
        null;
    var active_buf: [256]u32 = undefined;
    var next_buf: [256]u32 = undefined;
    var active_len: usize = 1;
    active_buf[0] = 0;
    for (0..enc.len) |t| {
        var sym: u32 = 0;
        while (sym < 1) : (sym += 1) {
            try joinerStep(self, enc.data[t * edim ..][0..jd], dec_out, logits, jtmp, th);
            if (hot_trie) |trie| trie.boost(active_buf[0..active_len], logits, params.hotword_boost);
            var best: u32 = 0;
            var best_v: f32 = logits[0];
            for (logits[1..], 1..) |v, j| {
                if (v > best_v) {
                    best_v = v;
                    best = @intCast(j);
                }
            }
            if (best == cfg.blank_id) break;
            ids.append(alloc, best) catch return error.OutOfMemory;
            if (hot_trie) |trie| {
                const nl = trie.advance(active_buf[0..active_len], best, next_buf[0..]);
                @memcpy(active_buf[0..nl], next_buf[0..nl]);
                active_len = nl;
            }
            for (1..C) |i| ctx[i - 1] = ctx[i];
            ctx[C - 1] = @intCast(best);
            try decoderStep(self, ctx, dec_out, dec_tmp, th, false);
        }
    }
    return ids.toOwnedSlice(alloc) catch return error.OutOfMemory;
}

/// Kaldi fbank setup shared by the native and ONNX Zipformer paths.
pub fn kaldiMelParams(feature_dim: u32) melmod.Params {
    return .{
        .sample_rate = 16000,
        .n_fft = 512,
        .hop = 160,
        .n_mels = feature_dim,
        .fmin = 20,
        .fmax = 7600,
        .win_length = 400,
        .window_periodic = false,
        .window_povey = true,
        .kaldi_mel = true,
        .snip_edges = false,
        .pad_mode = .reflect_both,
        .remove_dc_frame = true,
        .preemphasis = 0.97,
        .input_scale = 1.0,
        .log_kind = .ln_clamp,
        .normalize = false,
    };
}

/// Whisper-style log-mel setup (OpenAI/knf whisper features): hann periodic
/// window, no pre-emphasis or DC removal, librosa mel, log10 with the
/// max-8 clamp and (x+4)/4 normalization (`normalize=true`).
pub fn whisperMelParams(feature_dim: u32) melmod.Params {
    return .{
        .sample_rate = 16000,
        .n_fft = 400,
        .hop = 160,
        .n_mels = feature_dim,
        .fmin = 0,
        .fmax = 8000,
        .win_length = 400,
        .window_periodic = true,
        .window_povey = false,
        .window_hamming = false,
        .kaldi_mel = false,
        .snip_edges = false,
        .pad_mode = .reflect_both,
        .remove_dc_frame = false,
        .preemphasis = 0,
        .input_scale = 1.0,
        .log_kind = .log10,
        .normalize = true,
    };
}

pub fn transcribe(
    self: *const ZipformerModel,
    alloc: std.mem.Allocator,
    samples: []const f32,
    params: common.DecodeParams,
) LoadError![]const u32 {
    const cfg = self.cfg;
    const p = if (cfg.use_whisper_features) whisperMelParams(cfg.feature_dim) else kaldiMelParams(cfg.feature_dim);
    const nowNs = struct {
        fn f(io: std.Io) i128 {
            return std.Io.Clock.Timestamp.now(io, .awake).raw.nanoseconds;
        }
    }.f;
    var t_prev: i128 = if (params.debug_dump and params.io != null) nowNs(params.io.?) else 0;
    const mel = try melmod.computeLogMel(alloc, samples, p);
    if (params.debug_dump and params.io != null) {
        const tn = nowNs(params.io.?);
        common.dbgPrint("[timing] zipformer fbank {d:.2}ms ({d} frames)\n", .{ @as(f64, @floatFromInt(tn - t_prev)) / 1e6, mel.frames });
        t_prev = tn;
    }
    const enc = try encodeDebug(self, alloc, mel.data, mel.frames, params.threads, params.debug_dump);
    if (params.debug_dump and params.io != null) {
        const tn = nowNs(params.io.?);
        common.dbgPrint("[timing] zipformer encode {d:.2}ms ({d} frames)\n", .{ @as(f64, @floatFromInt(tn - t_prev)) / 1e6, enc.len });
        t_prev = tn;
    }
    if (!cfg.is_ctc) {
        const ids0 = try transducer(self, alloc, enc, params);
        if (params.debug_dump and params.io != null) {
            const tn = nowNs(params.io.?);
            common.dbgPrint("[timing] zipformer transducer {d:.2}ms ({d} tokens)\n", .{ @as(f64, @floatFromInt(tn - t_prev)) / 1e6, ids0.len });
        }
        return ids0;
    }
    const vocab: usize = cfg.vocab_size;
    const logits = alloc.alloc(f32, enc.len * vocab) catch return error.OutOfMemory;
    dispatch.matMulPar(enc.data, enc.data.len / enc.len, vocab, self.ctc_w.?, self.ctc_b, logits, params.threads);
    const ids = alloc.alloc(u32, enc.len) catch return error.OutOfMemory;
    for (0..enc.len) |i| {
        const row = logits[i * vocab ..][0..vocab];
        var best: u32 = 0;
        var best_v: f32 = row[0];
        for (row[1..], 1..) |v, j| {
            if (v > best_v) {
                best_v = v;
                best = @intCast(j);
            }
        }
        ids[i] = best;
    }
    if (params.debug_dump) {
        var nonblank: usize = 0;
        for (ids) |id| {
            if (id != 0) nonblank += 1;
        }
        common.dbgPrint("[zipformer] out_frames={d} nonblank={d} first16=", .{ enc.len, nonblank });
        for (ids[0..@min(16, ids.len)]) |id| common.dbgPrint("{d},", .{id});
        common.dbgPrint("\n", .{});
    }
    return ctcGreedy(alloc, ids);
}
