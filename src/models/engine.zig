const std = @import("std");
const builtin = @import("builtin");
const dt = @import("../loader/dtype.zig");
const st = @import("../loader/safetensors.zig");
const onnx = @import("../loader/onnx.zig");
const gguf = @import("../loader/gguf.zig");
const onnxpack = @import("../loader/onnxpack.zig");
const zpack = @import("../loader/zpack.zig");
const cfgmod = @import("../loader/config.zig");
const json = @import("../loader/json.zig");
const wav = @import("../frontend/wav.zig");
const melmod = @import("../frontend/mel.zig");
const dispatch = @import("../kernels/dispatch.zig");
const common = @import("common.zig");
const whisper = @import("whisper.zig");
const wa = @import("whisper_align.zig");
const cohere = @import("cohere_v2.zig");
const qwen = @import("qwen3_asr.zig");
const nemotron = @import("nemotron_asr.zig");
const parakeet = @import("parakeet.zig");
const omniasr = @import("omniasr.zig");
const sensevoice = @import("sensevoice.zig");
const funasr_nano = @import("funasr_nano.zig");
const moonshine = @import("moonshine.zig");
const moonshine_stream = @import("moonshine_stream.zig");
const zipformer = @import("zipformer.zig");
const xasr_onnx = @import("xasr_onnx.zig");
const torchzip = @import("../loader/torchzip.zig");
const tokenizer_mod = @import("../tokenizer/tokenizer.zig");
const platform = @import("../platform/platform.zig");
const vulkan = @import("../platform/vulkan.zig");
const metal = @import("../platform/metal.zig");
const pool = @import("../kernels/pool.zig");

pub const LoadError = dt.LoadError;

pub const Options = struct {
    threads: u32 = 0,
    hotwords: []const []const u8 = &.{},
    hotword_boost: f32 = 0,
    max_new_tokens: i32 = 0,
    repetition_penalty: f32 = 1.0,
    debug_dump: bool = false,
    trim_padding: bool = false,
    use_gpu: bool = true,
    cohere_mode: []const u8 = "verbatim",
};

pub const COptions = extern struct {
    threads: u32,
    max_new_tokens: i32,
    repetition_penalty: f32,
};

pub const Engine = struct {
    io: std.Io,
    alloc: std.mem.Allocator,
    table: st.TensorTable,
    config: cfgmod.ModelConfig,
    tokenizer: tokenizer_mod.Tokenizer,
    mapped: []platform.Mapped,
    whisper_model: ?whisper.WhisperModel = null,
    cohere_model: ?cohere.CohereModel = null,
    qwen_model: ?qwen.QwenModel = null,
    nemotron_model: ?nemotron.NemotronModel = null,
    parakeet_model: ?parakeet.ParakeetModel = null,
    omniasr_model: ?omniasr.OmniasrModel = null,
    sensevoice_model: ?sensevoice.SenseVoiceModel = null,
    fun_model: ?funasr_nano.FunAsrNanoModel = null,
    moonshine_model: ?moonshine.MoonshineModel = null,
    zipformer_model: ?zipformer.ZipformerModel = null,
    xasr_onnx_model: ?xasr_onnx.XasrOnnx = null,
    options: Options = .{},
    /// Loaded from GGUF or zpack (no safetensors config); the C stream API
    /// refuses these.
    packed_source: bool = false,
    last_text: ?[]u8 = null,
    lang_mode: []const u8 = "verbatim",
};

pub const CEngine = Engine;

fn pathJoin(alloc: std.mem.Allocator, base: []const u8, name: []const u8) LoadError![]const u8 {
    if (base.len > 0 and base[base.len - 1] == '/') return std.fmt.allocPrint(alloc, "{s}{s}", .{ base, name }) catch return error.OutOfMemory;
    return std.fmt.allocPrint(alloc, "{s}/{s}", .{ base, name }) catch return error.OutOfMemory;
}

fn tryReadFile(io: std.Io, alloc: std.mem.Allocator, path: []const u8) ?[]u8 {
    return platform.readFileAlloc(io, alloc, path) catch null;
}
fn tryMapFile(io: std.Io, alloc: std.mem.Allocator, path: []const u8) ?platform.Mapped {
    return platform.mapFile(io, alloc, path) catch null;
}

fn findOnnxFile(io: std.Io, alloc: std.mem.Allocator, dir: []const u8, candidates: []const []const u8) LoadError!?platform.Mapped {
    for (candidates) |name| {
        const p = try pathJoin(alloc, dir, name);
        if (tryMapFile(io, alloc, p)) |m| return m;
    }
    return null;
}

const NamedOnnxFile = struct { name: []const u8, mapped: platform.Mapped };

fn findOnnxFileNamed(io: std.Io, alloc: std.mem.Allocator, dir: []const u8, candidates: []const []const u8) LoadError!?NamedOnnxFile {
    for (candidates) |name| {
        const p = try pathJoin(alloc, dir, name);
        if (tryMapFile(io, alloc, p)) |m| return .{ .name = name, .mapped = m };
    }
    return null;
}

fn applyPreprocessor(cfg: *cfgmod.ModelConfig, src: []const u8, alloc: std.mem.Allocator) void {
    const root = json.parse(alloc, src) catch return;
    if (root.get("sampling_rate")) |v| if (v.asInt()) |x| if (x > 0) {
        cfg.frontend.sample_rate = @intCast(x);
    };
    if (root.get("n_fft")) |v| if (v.asInt()) |x| if (x > 0) {
        cfg.frontend.n_fft = @intCast(x);
    };
    if (root.get("hop_length")) |v| if (v.asInt()) |x| if (x > 0) {
        cfg.frontend.hop = @intCast(x);
    };
    if (root.get("nb_max_frames")) |v| if (v.asInt()) |x| if (x > 0) {
        cfg.frontend.max_frames = @intCast(x);
    };
    if (root.get("feature_size")) |v| if (v.asInt()) |x| if (x > 0 and x < 512) {
        cfg.frontend.n_mels = @intCast(x);
        if (cfg.family == .whisper and cfg.whisper.n_mels == 80 and cfg.frontend.n_mels != 80) {
            cfg.whisper.n_mels = cfg.frontend.n_mels;
        }
    };
}

fn applyGenerationLists(cfg: *cfgmod.ModelConfig, gl: cfgmod.GenerationLists) void {
    cfg.eos_ids = gl.eos;
    cfg.suppress_ids = gl.suppress;
    cfg.begin_suppress_ids = gl.begin_suppress;
    if (gl.max_new_tokens > 0) {
        cfg.max_new_tokens = gl.max_new_tokens;
        cfg.max_new_tokens_explicit = true;
    }
    if (gl.max_length > 0) cfg.max_length = gl.max_length;
    if (gl.no_repeat_ngram) |n| cfg.no_repeat_ngram = n;
    if (cfg.family == .whisper) {
        if (gl.decoder_start_token_id) |v| cfg.whisper.decoder_start_token_id = v;
        if (gl.default_language_token_id) |v| cfg.whisper.default_language_token_id = v;
        if (gl.task_token_id) |v| cfg.whisper.task_token_id = v;
        if (gl.no_timestamps_token_id) |v| cfg.whisper.no_timestamps_token_id = v;
        if (gl.return_timestamps) |v| cfg.whisper.return_timestamps = v;
        cfg.whisper.alignment_heads = gl.alignment_heads;
    }
}

fn loadModelStructs(eng: *Engine) LoadError!void {
    switch (eng.config.family) {
        .whisper => eng.whisper_model = try whisper.load(eng.alloc, eng.table, eng.config.whisper),
        .cohere_asr_v2 => eng.cohere_model = try cohere.load(eng.alloc, eng.table, eng.config.cohere),
        .qwen3_asr => eng.qwen_model = try qwen.load(eng.alloc, eng.table, eng.config.qwen),
        .nemotron_asr => eng.nemotron_model = try nemotron.load(eng.alloc, eng.table, eng.config.nemotron),
        .parakeet_asr => eng.parakeet_model = try parakeet.load(eng.alloc, eng.table, eng.config.parakeet),
        .omniasr_ctc => eng.omniasr_model = try omniasr.load(eng.alloc, eng.table, eng.config.omniasr),
        .sensevoice => {
            if (eng.config.sensevoice.vocab_size == 0) {
                eng.config.sensevoice.vocab_size = @intCast(eng.tokenizer.vocabSize());
            }
            eng.sensevoice_model = try sensevoice.load(eng.alloc, eng.table, eng.config.sensevoice);
        },
        .fun_asr_nano => eng.fun_model = try funasr_nano.load(eng.alloc, eng.table),
        .moonshine => eng.moonshine_model = try moonshine.load(eng.alloc, eng.table, eng.config.moonshine),
        .zipformer => eng.zipformer_model = try zipformer.load(eng.alloc, eng.table, eng.config.zipformer),
        .xasr_onnx => return error.UnsupportedFormat,
        .unknown => return error.UnsupportedFormat,
    }
    if (eng.config.eos_ids.len == 0) {
        if (eng.tokenizer.findSpecialOpt("<|endoftext|>")) |eid| {
            const one = eng.alloc.alloc(u32, 1) catch return error.OutOfMemory;
            one[0] = eid;
            eng.config.eos_ids = one;
        }
    }
}

fn loadDirWeights(io: std.Io, alloc: std.mem.Allocator, dir: []const u8, table: *st.TensorTable, mapped: *std.ArrayList(platform.Mapped)) LoadError!void {
    const index_path = try pathJoin(alloc, dir, "model.safetensors.index.json");
    if (tryReadFile(io, alloc, index_path)) |index_bytes| {
        var weight_map = try st.parseIndexWeightMap(alloc, index_bytes);
        defer weight_map.deinit();
        var seen = std.StringHashMap(void).init(alloc);
        defer seen.deinit();
        var it = weight_map.valueIterator();
        while (it.next()) |fname| {
            if (seen.contains(fname.*)) continue;
            seen.put(fname.*, {}) catch return error.OutOfMemory;
            const shard_path = try pathJoin(alloc, dir, fname.*);
            const m = tryMapFile(io, alloc, shard_path) orelse return error.InvalidHeader;
            try mapped.append(alloc, m);
            try st.loadSafetensorsFile(alloc, mapped.items[mapped.items.len - 1].bytes, table);
        }
        return;
    }
    const single = try pathJoin(alloc, dir, "model.safetensors");
    if (tryMapFile(io, alloc, single)) |m| {
        try mapped.append(alloc, m);
        try st.loadSafetensorsFile(alloc, mapped.items[mapped.items.len - 1].bytes, table);
        return;
    }
    const pt_candidates = [_][]const u8{ "pretrained.pt", "model.pt", "omniASR-CTC-300M-v2.pt", "omniASR-CTC-1B-v2.pt", "omniASR-CTC-3B-v2.pt", "omniASR-CTC-7B-v2.pt", "omniASR-CTC-300M.pt", "omniASR-CTC-1B.pt", "omniASR-CTC-3B.pt", "omniASR-CTC-7B.pt" };
    for (pt_candidates) |fname| {
        const pp = try pathJoin(alloc, dir, fname);
        if (tryMapFile(io, alloc, pp)) |m| {
            try mapped.append(alloc, m);
            try torchzip.loadTorchZip(alloc, mapped.items[mapped.items.len - 1].bytes, table);
            return;
        }
    }
    return error.InvalidHeader;
}

/// Preset inference for icefall Zipformer checkpoints that ship
/// without a `config.json` (public training/export `pretrained.pt`
/// directories): derive every structural field from tensor shapes.
///
/// Stack dims, layer counts, downsampling factors, FF dims and conv
/// kernels come straight from tensor shapes. Head counts are solved
/// from the shared-attention shapes (`in_proj` rows = 2*Q+P,
/// `linear_pos` rows = P, `self_attn1.in_proj` rows = H*vhd) trying
/// the standard Zipformer2 head dims (32/4) first. `chunk_frames` /
/// `left_context_frames` are runtime masking parameters not present
/// in weights at all; the preset uses 32/256 (the ZipCfg defaults,
/// matching the sherpa streaming CTC export) validated exact on
/// both the CTC-small and X-ASR checkpoints. Raw `model.*` weights are preferred over a
/// training checkpoint's `model_avg.*` (which can be a degraded
/// mid-training average); averaged-only exports still load via the
/// loader's prefix fallback. A user-supplied `config.json` always
/// takes precedence over this preset.
pub fn inferOmniAsrCtcConfig(alloc: std.mem.Allocator, table: st.TensorTable) LoadError!cfgmod.ModelConfig {
    const prefix: []const u8 = if (table.get("model.final_proj.weight") != null) "model." else if (table.get("final_proj.weight") != null) "" else return error.MissingTensor;
    const Helper = struct {
        alloc: std.mem.Allocator,
        table: st.TensorTable,
        prefix: []const u8,
        fn view(self: @This(), suffix: []const u8) ?dt.TensorView {
            const nm = std.fmt.allocPrint(self.alloc, "{s}{s}", .{ self.prefix, suffix }) catch return null;
            return self.table.get(nm);
        }
    };
    const ld = Helper{ .alloc = alloc, .table = table, .prefix = prefix };
    const head = ld.view("final_proj.weight") orelse return error.MissingTensor;
    if (head.ndim != 2) return error.DimensionMismatch;
    var oc = cfgmod.OmniasrCfg{
        .vocab_size = @intCast(head.dim(0)),
        .hidden = @intCast(head.dim(1)),
        .blank_id = 0,
    };
    const d = head.dim(1);
    if (d == 0 or d % 64 != 0) return error.DimensionMismatch;
    oc.heads = @intCast(d / 64);
    var nconv: usize = 0;
    var expect_in: usize = 1;
    while (nconv < 8) : (nconv += 1) {
        const nm = std.fmt.allocPrint(alloc, "encoder_frontend.feature_extractor.layers.{d}.conv.weight", .{nconv}) catch return error.OutOfMemory;
        const cv = ld.view(nm) orelse break;
        if (cv.ndim != 3 or cv.dim(1) != expect_in) return error.DimensionMismatch;
        oc.conv_dim[nconv] = @intCast(cv.dim(0));
        oc.conv_kernel[nconv] = @intCast(cv.dim(2));
        expect_in = cv.dim(0);
    }
    if (nconv == 0) return error.MissingTensor;
    // The Omnilingual CTC frontend family uses the fixed wav2vec2-style
    // stride layout: first layer 5, all remaining layers 2.
    oc.conv_stages = @intCast(nconv);
    for (0..nconv) |i| oc.conv_stride[i] = if (i == 0) 5 else 2;
    var nenc: usize = 0;
    while (nenc < 128) : (nenc += 1) {
        const nm = std.fmt.allocPrint(alloc, "encoder.layers.{d}.self_attn.q_proj.weight", .{nenc}) catch return error.OutOfMemory;
        if (ld.view(nm) == null) break;
    }
    if (nenc == 0) return error.MissingTensor;
    oc.layers = @intCast(nenc);
    const fc1n = std.fmt.allocPrint(alloc, "encoder.layers.0.ffn.inner_proj.weight", .{}) catch return error.OutOfMemory;
    const fc1 = ld.view(fc1n) orelse return error.MissingTensor;
    if (fc1.ndim != 2 or fc1.dim(1) != d) return error.DimensionMismatch;
    oc.intermediate = @intCast(fc1.dim(0));
    if (ld.view("encoder_frontend.pos_encoder.conv.weight_v")) |pv| {
        if (pv.ndim != 3 or pv.dim(0) != d or pv.dim(1) == 0 or d % pv.dim(1) != 0) return error.DimensionMismatch;
        oc.pos_kernel = @intCast(pv.dim(2));
        oc.pos_groups = @intCast(d / pv.dim(1));
    } else if (ld.view("encoder_frontend.pos_encoder.conv.weight")) |pv| {
        if (pv.ndim != 3 or pv.dim(0) != d or pv.dim(1) == 0 or d % pv.dim(1) != 0) return error.DimensionMismatch;
        oc.pos_kernel = @intCast(pv.dim(2));
        oc.pos_groups = @intCast(d / pv.dim(1));
    } else return error.MissingTensor;
    var cfg = cfgmod.ModelConfig{ .family = .omniasr_ctc, .frontend = .{} };
    cfg.omniasr = oc;
    cfg.frontend.n_mels = 1;
    cfg.frontend.sample_rate = 16000;
    return cfg;
}

pub fn inferZipformerConfig(alloc: std.mem.Allocator, table: st.TensorTable) LoadError!cfgmod.ModelConfig {
    const prefix: []const u8 = blk: {
        if (table.get("model.encoder_embed.conv.0.weight") != null) break :blk "model.";
        if (table.get("model_avg.encoder_embed.conv.0.weight") != null) break :blk "model_avg.";
        if (table.get("encoder_embed.conv.0.weight") != null) break :blk "";
        return error.MissingTensor;
    };
    const Helper = struct {
        alloc: std.mem.Allocator,
        table: st.TensorTable,
        prefix: []const u8,
        fn view(self: @This(), suffix: []const u8) ?dt.TensorView {
            const name = std.fmt.allocPrint(self.alloc, "{s}{s}", .{ self.prefix, suffix }) catch return null;
            return self.table.get(name);
        }
        fn named(self: @This(), full: []const u8) ?dt.TensorView {
            return self.table.get(full);
        }
    };
    const ld = Helper{ .alloc = alloc, .table = table, .prefix = prefix };
    var zc = cfgmod.ZipCfg{
        // Icefall offline decode uses chunk_size=-1 (whole sequence); 0 is
        // the dynamic-full sentinel resolved per stack at encode time.
        .chunk_frames = 0,
        .left_context_frames = 256,
        .feature_dim = 80,
        .blank_id = 0,
        .context_size = 2,
        .use_model_avg = false,
        // Frontend default resolved from vocab size below (see there).
        .use_whisper_features = false,
    };
    var p_rows: [8]usize = @splat(0);
    var q_rows: [8]usize = @splat(0);
    var sa1_rows: [8]usize = @splat(0);
    var stacks: usize = 0;
    while (stacks < 8) : (stacks += 1) {
        const i = stacks;
        // Layer path: stack 0 uses `.layers.`, downsampled stacks use
        // `.encoder.layers.` (mirrors zipformer.load naming).
        var base: []const u8 = undefined;
        var ds: usize = 1;
        const lay_a = std.fmt.allocPrint(alloc, "{s}encoder.encoders.{d}.layers.0.self_attn_weights.in_proj.weight", .{ prefix, i }) catch return error.OutOfMemory;
        const lay_b = std.fmt.allocPrint(alloc, "{s}encoder.encoders.{d}.encoder.layers.0.self_attn_weights.in_proj.weight", .{ prefix, i }) catch return error.OutOfMemory;
        if (ld.named(lay_a) != null) {
            base = try std.fmt.allocPrint(alloc, "encoder.encoders.{d}.layers.", .{i});
        } else if (ld.named(lay_b) != null) {
            base = try std.fmt.allocPrint(alloc, "encoder.encoders.{d}.encoder.layers.", .{i});
            const ds_name = std.fmt.allocPrint(alloc, "{s}encoder.encoders.{d}.downsample.bias", .{ prefix, i }) catch return error.OutOfMemory;
            const ds_wname = std.fmt.allocPrint(alloc, "{s}encoder.encoders.{d}.downsample.weights", .{ prefix, i }) catch return error.OutOfMemory;
            const ds_view = table.get(ds_name) orelse table.get(ds_wname) orelse return error.MissingTensor;
            ds = ds_view.dim(0);
            if (ds == 0) return error.DimensionMismatch;
        } else break;
        // Layer count.
        var n_layers: usize = 0;
        while (n_layers < 64) : (n_layers += 1) {
            const nm = std.fmt.allocPrint(alloc, "{s}{s}{d}.self_attn_weights.in_proj.weight", .{ prefix, base, n_layers }) catch return error.OutOfMemory;
            if (table.get(nm) == null) break;
        }
        if (n_layers == 0) break;
        const l0 = std.fmt.allocPrint(alloc, "{s}{s}0.", .{ prefix, base }) catch return error.OutOfMemory;
        const ff2 = ld.view(try std.fmt.allocPrint(alloc, "{s}feed_forward2.in_proj.weight", .{l0[prefix.len..]})) orelse return error.MissingTensor;
        const attn = ld.view(try std.fmt.allocPrint(alloc, "{s}self_attn_weights.in_proj.weight", .{l0[prefix.len..]})) orelse return error.MissingTensor;
        const linpos = ld.view(try std.fmt.allocPrint(alloc, "{s}self_attn_weights.linear_pos.weight", .{l0[prefix.len..]})) orelse return error.MissingTensor;
        const sa1 = ld.view(try std.fmt.allocPrint(alloc, "{s}self_attn1.in_proj.weight", .{l0[prefix.len..]})) orelse return error.MissingTensor;
        const convw = ld.view(try std.fmt.allocPrint(alloc, "{s}conv_module1.depthwise_conv.chunkwise_conv.weight", .{l0[prefix.len..]})) orelse return error.MissingTensor;
        if (ff2.ndim != 2 or attn.ndim != 2 or linpos.ndim != 2 or sa1.ndim != 2 or convw.ndim < 3) return error.DimensionMismatch;
        const dim = ff2.dim(1);
        if (dim == 0 or attn.dim(1) != dim) return error.DimensionMismatch;
        zc.encoder_dim[i] = @intCast(dim);
        zc.num_layers[i] = @intCast(n_layers);
        zc.ff_dim[i] = @intCast(ff2.dim(0));
        zc.downsampling_factor[i] = @intCast(ds);
        zc.cnn_kernel[i] = @intCast(convw.dim(2));
        p_rows[i] = linpos.dim(0);
        if (attn.dim(0) <= p_rows[i] or (attn.dim(0) - p_rows[i]) % 2 != 0) return error.DimensionMismatch;
        q_rows[i] = (attn.dim(0) - p_rows[i]) / 2;
        sa1_rows[i] = sa1.dim(0);
        if (i == 0) {
            zc.pos_dim = @intCast(linpos.dim(1));
        } else if (linpos.dim(1) != zc.pos_dim) {
            return error.DimensionMismatch;
        }
    }
    if (stacks == 0) return error.MissingTensor;
    zc.num_stacks = @intCast(stacks);
    // Solve head counts: try standard Zipformer2 head dims first.
    const candidates = [_][2]u32{ .{ 32, 4 }, .{ 32, 2 }, .{ 16, 4 }, .{ 16, 2 }, .{ 8, 4 }, .{ 8, 2 }, .{ 4, 4 }, .{ 4, 2 }, .{ 32, 1 }, .{ 16, 1 }, .{ 8, 1 }, .{ 4, 1 }, .{ 48, 4 }, .{ 48, 2 }, .{ 64, 4 }, .{ 32, 8 }, .{ 48, 8 }, .{ 64, 8 }, .{ 64, 2 }, .{ 64, 1 }, .{ 48, 1 } };
    var solved = false;
    for (candidates) |cand| {
        var ok = true;
        var vhd: usize = 0;
        var heads_tmp: [8]u32 = @splat(0);
        for (0..stacks) |i| {
            if (p_rows[i] % cand[1] != 0) {
                ok = false;
                break;
            }
            const h = p_rows[i] / cand[1];
            if (h == 0 or q_rows[i] % h != 0 or q_rows[i] / h != cand[0] or sa1_rows[i] % h != 0) {
                ok = false;
                break;
            }
            const v = sa1_rows[i] / h;
            if (v == 0) {
                ok = false;
                break;
            }
            if (vhd == 0) vhd = v;
            if (v != vhd) {
                ok = false;
                break;
            }
            heads_tmp[i] = @intCast(h);
        }
        if (ok) {
            zc.query_head_dim = cand[0];
            zc.pos_head_dim = cand[1];
            zc.value_head_dim = @intCast(vhd);
            zc.num_heads = heads_tmp;
            solved = true;
            break;
        }
    }
    if (!solved) return error.DimensionMismatch;
    // Heads: transducer iff joiner tensors present, else CTC. (Dual-head
    // checkpoints carry both; the transducer head is the intended decode.)
    const has_transducer = ld.view("decoder.embedding.weight") != null and ld.view("joiner.output_linear.weight") != null;
    if (!has_transducer) {
        if (ld.view("ctc_output.1.weight")) |cw| {
            zc.is_ctc = true;
            zc.vocab_size = @intCast(cw.dim(0));
            zc.has_encoder_proj = ld.view("encoder_proj.weight") != null;
        } else return error.MissingTensor;
    } else {
        const emb = ld.view("decoder.embedding.weight") orelse return error.MissingTensor;
        const conv = ld.view("decoder.conv.weight") orelse return error.MissingTensor;
        const jout = ld.view("joiner.output_linear.weight") orelse return error.MissingTensor;
        if (emb.ndim < 2 or conv.ndim != 3 or jout.ndim != 2) return error.DimensionMismatch;
        zc.is_ctc = false;
        zc.vocab_size = @intCast(emb.dim(0));
        zc.decoder_dim = @intCast(emb.dim(1));
        zc.context_size = @intCast(conv.dim(2));
        zc.joiner_dim = @intCast(jout.dim(1));
        if (jout.dim(0) != zc.vocab_size) return error.DimensionMismatch;
        zc.has_encoder_proj = ld.view("joiner.encoder_proj.weight") != null or ld.view("encoder_proj.weight") != null;
    }
    if (zc.vocab_size == 0) return error.DimensionMismatch;
    // Frontend heuristic for raw .pt/safetensors dumps (no config): the
    // multi-zh whisper-feature models (XL family, vocab 2000) vs Kaldi
    // librispeech-style models (vocab 500). Explicit config/meta overrides.
    zc.use_whisper_features = zc.vocab_size >= 1000;
    var cfg = cfgmod.ModelConfig{ .family = .zipformer, .frontend = .{} };
    cfg.zipformer = zc;
    cfg.frontend.n_mels = zc.feature_dim;
    return cfg;
}

fn loadSentencePieceForDir(io: std.Io, alloc: std.mem.Allocator, dir: []const u8) LoadError!?tokenizer_mod.Tokenizer {
    const candidates = [_][]const u8{ "chn_jpn_yue_eng_ko_spectok.bpe.model", "sensevoice.bpe.model", "tokens.bpe.model", "omniASR_tokenizer_written_v2.model", "omniASR_tokenizer.model" };
    for (candidates) |name| {
        const p = try pathJoin(alloc, dir, name);
        if (tryReadFile(io, alloc, p)) |bytes| {
            const tok_sp = try tokenizer_mod.loadSentencePiece(alloc, bytes);
            return tok_sp;
        }
    }
    const conf_path = try pathJoin(alloc, dir, "configuration.json");
    if (tryReadFile(io, alloc, conf_path)) |conf| {
        if (std.mem.indexOf(u8, conf, ".bpe.model")) |end| {
            var start = end;
            while (start > 0) {
                const c = conf[start - 1];
                if (std.ascii.isAlphanumeric(c) or c == '_' or c == '-' or c == '.') {
                    start -= 1;
                } else break;
            }
            const name = conf[start .. end + ".bpe.model".len];
            const p = try pathJoin(alloc, dir, name);
            if (tryReadFile(io, alloc, p)) |bytes| {
                const tok_sp = try tokenizer_mod.loadSentencePiece(alloc, bytes);
                return tok_sp;
            }
        }
    }
    return null;
}

fn loadTokenizerForDir(io: std.Io, alloc: std.mem.Allocator, dir: []const u8) LoadError!tokenizer_mod.Tokenizer {
    const tj = try pathJoin(alloc, dir, "tokenizer.json");
    if (tryReadFile(io, alloc, tj)) |bytes| {
        var tok = try tokenizer_mod.loadTokenizerJson(alloc, bytes);
        const tc = try pathJoin(alloc, dir, "tokenizer_config.json");
        if (tryReadFile(io, alloc, tc)) |cbytes| try tokenizer_mod.mergeAddedTokens(&tok, cbytes);
        const aj = try pathJoin(alloc, dir, "added_tokens.json");
        if (tryReadFile(io, alloc, aj)) |abytes| try tokenizer_mod.mergeAddedTokens(&tok, abytes);
        return tok;
    }
    if (try loadSentencePieceForDir(io, alloc, dir)) |tok| return tok;
    const tt = try pathJoin(alloc, dir, "tokens.txt");
    if (tryReadFile(io, alloc, tt)) |bytes| return tokenizer_mod.loadTokensTxt(alloc, bytes);
    const vj = try pathJoin(alloc, dir, "vocab.json");
    const mt = try pathJoin(alloc, dir, "merges.txt");
    const vb = tryReadFile(io, alloc, vj) orelse return error.MissingTensor;
    const mb = tryReadFile(io, alloc, mt) orelse return error.MissingTensor;
    var tok = try tokenizer_mod.loadVocabMerges(alloc, vb, mb);
    const tc = try pathJoin(alloc, dir, "tokenizer_config.json");
    if (tryReadFile(io, alloc, tc)) |cbytes| try tokenizer_mod.mergeAddedTokens(&tok, cbytes);
    const aj = try pathJoin(alloc, dir, "added_tokens.json");
    if (tryReadFile(io, alloc, aj)) |abytes| try tokenizer_mod.mergeAddedTokens(&tok, abytes);
    return tok;
}

fn loadFunAsrNanoTokenizer(io: std.Io, alloc: std.mem.Allocator, dir: []const u8) LoadError!tokenizer_mod.Tokenizer {
    const sub_tj = try pathJoin(alloc, dir, "Qwen3-0.6B/tokenizer.json");
    if (tryReadFile(io, alloc, sub_tj)) |bytes| {
        return tokenizer_mod.loadTokenizerJson(alloc, bytes);
    }
    const tj = try pathJoin(alloc, dir, "tokenizer.json");
    if (tryReadFile(io, alloc, tj)) |bytes| {
        return tokenizer_mod.loadTokenizerJson(alloc, bytes);
    }
    std.debug.print("[fun_asr_nano] missing tokenizer: tried {s} and {s}\n", .{ sub_tj, tj });
    return error.MissingTensor;
}

fn zpackBlobAny(parsed: *const zpack.Parsed, names: []const []const u8) ?[]const u8 {
    for (names) |name| {
        if (parsed.blob(name)) |bytes| return bytes;
    }
    return null;
}

fn tokenizerFromZpack(alloc: std.mem.Allocator, parsed: *const zpack.Parsed, family: cfgmod.Family) LoadError!tokenizer_mod.Tokenizer {
    if (family == .fun_asr_nano) {
        if (parsed.blob("Qwen3-0.6B/tokenizer.json")) |bytes| {
            return tokenizer_mod.loadTokenizerJson(alloc, bytes);
        }
    }
    if (parsed.blob("tokenizer.json")) |bytes| {
        var tok = try tokenizer_mod.loadTokenizerJson(alloc, bytes);
        if (parsed.blob("tokenizer_config.json")) |cbytes| try tokenizer_mod.mergeAddedTokens(&tok, cbytes);
        return tok;
    }
    for (parsed.blobs) |b| {
        if (std.mem.endsWith(u8, b.name, ".bpe.model")) {
            return tokenizer_mod.loadSentencePiece(alloc, b.bytes);
        }
    }
    if (parsed.blob("tokens.txt")) |bytes| return tokenizer_mod.loadTokensTxt(alloc, bytes);
    const vb = parsed.blob("vocab.json") orelse return error.MissingTensor;
    const mb = parsed.blob("merges.txt") orelse return error.MissingTensor;
    var tok = try tokenizer_mod.loadVocabMerges(alloc, vb, mb);
    if (parsed.blob("tokenizer_config.json")) |cbytes| try tokenizer_mod.mergeAddedTokens(&tok, cbytes);
    return tok;
}

fn configFromZpack(alloc: std.mem.Allocator, parsed: *const zpack.Parsed) LoadError!cfgmod.ModelConfig {
    var cfg: cfgmod.ModelConfig = undefined;
    if (parsed.blob("config.json")) |bytes| {
        cfg = try cfgmod.parseConfig(alloc, bytes);
    } else if (parsed.blob("config.yaml")) |bytes| {
        cfg = if (std.mem.indexOf(u8, bytes, "FunASRNano") != null)
            try cfgmod.parseFunAsrNanoYaml(alloc, bytes)
        else
            try cfgmod.parseSenseVoiceYaml(alloc, bytes);
    } else {
        return error.InvalidConfig;
    }
    if (cfg.family == .nemotron_asr) {
        if (parsed.blob("processor_config.json")) |pb| {
            if (cfgmod.parsePromptDictionary(alloc, pb)) |dict| {
                cfg.nemotron.prompt_dict = dict;
            } else |_| {}
        }
    }
    if (parsed.blob("preprocessor_config.json")) |pp| applyPreprocessor(&cfg, pp, alloc);
    if (parsed.blob("generation_config.json")) |gb| {
        if (cfgmod.parseGenerationLists(alloc, gb)) |gl| {
            cfg.eos_ids = gl.eos;
            cfg.suppress_ids = gl.suppress;
            cfg.begin_suppress_ids = gl.begin_suppress;
            if (gl.max_new_tokens > 0) {
                cfg.max_new_tokens = gl.max_new_tokens;
                cfg.max_new_tokens_explicit = true;
            }
            if (gl.max_length > 0) cfg.max_length = gl.max_length;
            if (gl.no_repeat_ngram) |n| cfg.no_repeat_ngram = n;
        } else |_| {}
    }
    return cfg;
}

pub fn loadFromPath(io: std.Io, alloc: std.mem.Allocator, path: []const u8, options: Options) LoadError!Engine {
    metal.setEnabled(options.use_gpu);
    metal.setDebugEnabled(options.debug_dump);
    vulkan.setEnabled(options.use_gpu);
    var mapped: std.ArrayList(platform.Mapped) = .empty;
    errdefer {
        for (mapped.items) |*m| m.deinit(alloc);
        mapped.deinit(alloc);
    }
    var table = st.TensorTable.init(alloc);
    errdefer table.deinit();

    if (std.mem.endsWith(u8, path, ".zpack")) {
        var m = tryMapFile(io, alloc, path) orelse return error.InvalidHeader;
        try mapped.append(alloc, m);
        m = mapped.items[mapped.items.len - 1];
        const parsed = try zpack.parseIntoTable(alloc, m.bytes, &table);
        const cfg = configFromZpack(alloc, &parsed) catch |e| switch (e) {
            error.InvalidConfig => try inferZipformerConfig(alloc, table),
            else => return e,
        };
        const tok = try tokenizerFromZpack(alloc, &parsed, cfg.family);
        var eng = Engine{
            .io = io,
            .alloc = alloc,
            .table = table,
            .config = cfg,
            .tokenizer = tok,
            .mapped = try mapped.toOwnedSlice(alloc),
            .options = options,
            .packed_source = true,
        };
        if (cfg.family == .xasr_onnx) {
            const is_ctc = cfg.xasr_onnx.is_ctc;
            const enc_bytes = if (is_ctc)
                zpackBlobAny(&parsed, &.{"model.onnx"}) orelse return error.InvalidHeader
            else
                zpackBlobAny(&parsed, &.{ "encoder.onnx", "encoder-160ms.onnx" }) orelse return error.InvalidHeader;
            var dec_bytes: []const u8 = "";
            var join_bytes: []const u8 = "";
            if (!is_ctc) {
                dec_bytes = zpackBlobAny(&parsed, &.{ "decoder.onnx", "decoder-160ms.onnx" }) orelse return error.InvalidHeader;
                join_bytes = zpackBlobAny(&parsed, &.{ "joiner.onnx", "joiner-160ms.onnx" }) orelse return error.InvalidHeader;
            }
            eng.xasr_onnx_model = try xasr_onnx.XasrOnnx.loadWithExternal(eng.alloc, enc_bytes, dec_bytes, join_bytes, .{
                .chunk_frames = cfg.xasr_onnx.chunk_frames,
                .left_context_frames = cfg.xasr_onnx.left_context_frames,
                .blank_id = cfg.xasr_onnx.blank_id,
                .context_size = cfg.xasr_onnx.context_size,
                .vocab_size = cfg.xasr_onnx.vocab_size,
                .feature_dim = cfg.xasr_onnx.feature_dim,
                .tail_padding = cfg.xasr_onnx.tail_padding,
                .is_ctc = is_ctc,
            }, eng.table);
            return eng;
        }
        try loadModelStructs(&eng);
        return eng;
    }
    if (std.mem.endsWith(u8, path, ".gguf")) {
        var m = tryMapFile(io, alloc, path) orelse return error.InvalidHeader;
        try mapped.append(alloc, m);
        m = mapped.items[mapped.items.len - 1];
        var parsed: gguf.Parsed = undefined;
        try gguf.loadGguf(alloc, m.bytes, &table, &parsed);
        const cfg = try inferConfigFromGguf(alloc, &table, &parsed);
        const tok = try tokenizerFromGguf(alloc, &parsed);
        var eng = Engine{
            .io = io,
            .alloc = alloc,
            .table = table,
            .config = cfg,
            .tokenizer = tok,
            .mapped = try mapped.toOwnedSlice(alloc),
            .options = options,
            .packed_source = true,
        };
        try loadModelStructs(&eng);
        return eng;
    }

    const cfg_path = try pathJoin(alloc, path, "config.json");
    const cfg_bytes_opt = tryReadFile(io, alloc, cfg_path);
    if (cfg_bytes_opt == null) {
        // Native FunASR SenseVoice directory: config.yaml + model.pt + SentencePiece model.
        const yaml_path = try pathJoin(alloc, path, "config.yaml");
        const yaml_bytes_opt = tryReadFile(io, alloc, yaml_path);
        if (yaml_bytes_opt) |yaml_bytes| {
            if (std.mem.indexOf(u8, yaml_bytes, "FunASRNano") != null) {
                // Native Fun-ASR-Nano directory: config.yaml + model.pt + Qwen3-0.6B/tokenizer.json.
                const fcfg = try cfgmod.parseFunAsrNanoYaml(alloc, yaml_bytes);
                const pt_path = try pathJoin(alloc, path, "model.pt");
                const pt_map = tryMapFile(io, alloc, pt_path) orelse return error.InvalidHeader;
                try mapped.append(alloc, pt_map);
                try torchzip.loadTorchZip(alloc, mapped.items[mapped.items.len - 1].bytes, &table);
                const tok2 = try loadFunAsrNanoTokenizer(io, alloc, path);
                var eng2 = Engine{
                    .io = io,
                    .alloc = alloc,
                    .table = table,
                    .config = fcfg,
                    .tokenizer = tok2,
                    .mapped = try mapped.toOwnedSlice(alloc),
                    .options = options,
                };
                try loadModelStructs(&eng2);
                return eng2;
            }
            const ncfg = try cfgmod.parseSenseVoiceYaml(alloc, yaml_bytes);
            const pt_path = try pathJoin(alloc, path, "model.pt");
            const pt_map = tryMapFile(io, alloc, pt_path) orelse return error.InvalidHeader;
            try mapped.append(alloc, pt_map);
            try torchzip.loadTorchZip(alloc, mapped.items[mapped.items.len - 1].bytes, &table);
            const tok2 = (try loadSentencePieceForDir(io, alloc, path)) orelse return error.MissingTensor;
            var eng2 = Engine{
                .io = io,
                .alloc = alloc,
                .table = table,
                .config = ncfg,
                .tokenizer = tok2,
                .mapped = try mapped.toOwnedSlice(alloc),
                .options = options,
            };
            try loadModelStructs(&eng2);
            return eng2;
        }
        // Preset inference for icefall Zipformer `.pt` directories
        // shipped without config.json (see inferZipformerConfig).
        try loadDirWeights(io, alloc, path, &table, &mapped);
        const pcfg = inferOmniAsrCtcConfig(alloc, table) catch inferZipformerConfig(alloc, table) catch return error.InvalidHeader;
        const ptok = try loadTokenizerForDir(io, alloc, path);
        var peng = Engine{
            .io = io,
            .alloc = alloc,
            .table = table,
            .config = pcfg,
            .tokenizer = ptok,
            .mapped = try mapped.toOwnedSlice(alloc),
            .options = options,
        };
        try loadModelStructs(&peng);
        return peng;
    }
    const cfg_bytes = cfg_bytes_opt.?;
    var cfg = try cfgmod.parseConfig(alloc, cfg_bytes);
    if (cfg.family == .nemotron_asr) {
        const proc_path = try pathJoin(alloc, path, "processor_config.json");
        if (tryReadFile(io, alloc, proc_path)) |pb| {
            if (cfgmod.parsePromptDictionary(alloc, pb)) |dict| {
                cfg.nemotron.prompt_dict = dict;
            } else |_| {}
        }
    }
    const pp_path = try pathJoin(alloc, path, "preprocessor_config.json");
    if (tryReadFile(io, alloc, pp_path)) |pp| applyPreprocessor(&cfg, pp, alloc);
    const gen_path = try pathJoin(alloc, path, "generation_config.json");
    if (tryReadFile(io, alloc, gen_path)) |gb| {
        if (cfgmod.parseGenerationLists(alloc, gb)) |gl| {
            applyGenerationLists(&cfg, gl);
        } else |_| {}
    }
    if (cfg.family == .xasr_onnx) {
        const is_ctc = cfg.xasr_onnx.is_ctc;
        const enc = if (is_ctc)
            (try findOnnxFile(io, alloc, path, &.{"model.onnx"})) orelse return error.InvalidHeader
        else
            (try findOnnxFile(io, alloc, path, &.{ "encoder.onnx", "encoder-160ms.onnx" })) orelse return error.InvalidHeader;
        try mapped.append(alloc, enc);
        var dec_bytes: []const u8 = "";
        var join_bytes: []const u8 = "";
        if (!is_ctc) {
            const dec = (try findOnnxFile(io, alloc, path, &.{ "decoder.onnx", "decoder-160ms.onnx" })) orelse return error.InvalidHeader;
            try mapped.append(alloc, dec);
            const joi = (try findOnnxFile(io, alloc, path, &.{ "joiner.onnx", "joiner-160ms.onnx" })) orelse return error.InvalidHeader;
            try mapped.append(alloc, joi);
        }
        const enc_bytes = mapped.items[mapped.items.len - 1 - (if (is_ctc) @as(usize, 0) else 2)].bytes;
        if (!is_ctc) {
            dec_bytes = mapped.items[mapped.items.len - 2].bytes;
            join_bytes = mapped.items[mapped.items.len - 1].bytes;
        }
        const tok1 = try loadTokenizerForDir(io, alloc, path);
        var eng1 = Engine{
            .io = io,
            .alloc = alloc,
            .table = table,
            .config = cfg,
            .tokenizer = tok1,
            .mapped = try mapped.toOwnedSlice(alloc),
            .options = options,
        };
        eng1.xasr_onnx_model = try xasr_onnx.XasrOnnx.load(alloc, enc_bytes, dec_bytes, join_bytes, .{
            .chunk_frames = cfg.xasr_onnx.chunk_frames,
            .left_context_frames = cfg.xasr_onnx.left_context_frames,
            .blank_id = cfg.xasr_onnx.blank_id,
            .context_size = cfg.xasr_onnx.context_size,
            .vocab_size = cfg.xasr_onnx.vocab_size,
            .feature_dim = cfg.xasr_onnx.feature_dim,
            .tail_padding = cfg.xasr_onnx.tail_padding,
            .is_ctc = is_ctc,
        });
        return eng1;
    }
    try loadDirWeights(io, alloc, path, &table, &mapped);
    const tok_t0 = std.Io.Clock.Timestamp.now(io, .awake).raw.nanoseconds;
    const tok = try loadTokenizerForDir(io, alloc, path);
    if (options.debug_dump) {
        const t1 = std.Io.Clock.Timestamp.now(io, .awake).raw.nanoseconds;
        std.debug.print("[timing] tokenizer load {d:.1}ms\n", .{@as(f64, @floatFromInt(t1 - tok_t0)) / 1e6});
    }
    var eng = Engine{
        .io = io,
        .alloc = alloc,
        .table = table,
        .config = cfg,
        .tokenizer = tok,
        .mapped = try mapped.toOwnedSlice(alloc),
        .options = options,
    };
    try loadModelStructs(&eng);
    return eng;
}

pub fn loadFromMemory(alloc: std.mem.Allocator, config_bytes: []const u8, weights_bytes: []const u8, tokenizer_bytes: []const u8, options: Options) LoadError!Engine {
    metal.setEnabled(options.use_gpu);
    metal.setDebugEnabled(options.debug_dump);
    vulkan.setEnabled(options.use_gpu);
    var table = st.TensorTable.init(alloc);
    errdefer table.deinit();
    const cfg = try cfgmod.parseConfig(alloc, config_bytes);
    try st.loadSafetensorsFile(alloc, weights_bytes, &table);
    const tok = try tokenizer_mod.loadTokenizerJson(alloc, tokenizer_bytes);
    var eng = Engine{
        .io = memoryIo(),
        .alloc = alloc,
        .table = table,
        .config = cfg,
        .tokenizer = tok,
        .mapped = &.{},
        .options = options,
    };
    try loadModelStructs(&eng);
    return eng;
}

fn ggufInt(parsed: *gguf.Parsed, k: []const u8) ?i64 {
    const v = parsed.getMeta(k) orelse return null;
    const iv = v.asInt() orelse return null;
    if (iv < 0 or iv > std.math.maxInt(u32)) return null;
    return iv;
}

fn ggufFloat(parsed: *gguf.Parsed, k: []const u8) ?f64 {
    const v = parsed.getMeta(k) orelse return null;
    if (v.asFloat()) |f| return f;
    if (v.asString()) |str| return std.fmt.parseFloat(f64, str) catch null;
    return null;
}

fn ggufIdList(alloc: std.mem.Allocator, parsed: *gguf.Parsed, k: []const u8) ?[]u32 {
    const v = parsed.getMeta(k) orelse return null;
    const str = v.asString() orelse return null;
    if (str.len == 0) return null;
    var list: std.ArrayList(u32) = .empty;
    errdefer list.deinit(alloc);
    var it = std.mem.splitScalar(u8, str, ',');
    while (it.next()) |part| {
        if (part.len == 0) continue;
        const n = std.fmt.parseInt(u32, part, 10) catch return null;
        list.append(alloc, n) catch return null;
    }
    return list.toOwnedSlice(alloc) catch return null;
}

fn applyGgufGenMetas(alloc: std.mem.Allocator, parsed: *gguf.Parsed, cfg: *cfgmod.ModelConfig) void {
    if (ggufIdList(alloc, parsed, "zstt.eos_ids")) |v| cfg.eos_ids = v;
    if (ggufIdList(alloc, parsed, "zstt.suppress_ids")) |v| cfg.suppress_ids = v;
    if (ggufIdList(alloc, parsed, "zstt.begin_suppress_ids")) |v| cfg.begin_suppress_ids = v;
    if (ggufInt(parsed, "zstt.no_repeat_ngram")) |v| if (v >= 0) {
        cfg.no_repeat_ngram = @intCast(v);
    };
    if (ggufInt(parsed, "zstt.max_new_tokens")) |v| if (v > 0) {
        cfg.max_new_tokens = @intCast(v);
        cfg.max_new_tokens_explicit = (ggufInt(parsed, "zstt.max_new_tokens_explicit") orelse 1) != 0;
    };
    if (ggufInt(parsed, "zstt.max_length")) |v| if (v > 0 and v <= std.math.maxInt(i32)) {
        cfg.max_length = @intCast(v);
    };
}

fn inferConfigFromGguf(alloc: std.mem.Allocator, table: *st.TensorTable, parsed: *gguf.Parsed) LoadError!cfgmod.ModelConfig {
    const arch = (parsed.getMeta("general.architecture") orelse return error.UnsupportedFormat).asString() orelse return error.UnsupportedFormat;
    const getI = ggufInt;
    if (std.mem.eql(u8, arch, "whisper")) {
        var cfg = cfgmod.ModelConfig{ .family = .whisper, .frontend = .{} };
        if (getI(parsed, "zstt.d_model")) |d| {
            cfg.whisper = .{
                .d_model = @intCast(d),
                .encoder_layers = @intCast(getI(parsed, "zstt.encoder_layers") orelse 0),
                .decoder_layers = @intCast(getI(parsed, "zstt.decoder_layers") orelse 0),
                .encoder_heads = @intCast(getI(parsed, "zstt.encoder_heads") orelse 0),
                .decoder_heads = @intCast(getI(parsed, "zstt.decoder_heads") orelse 0),
                .n_mels = @intCast(getI(parsed, "zstt.n_mels") orelse 80),
                .vocab_size = @intCast(getI(parsed, "zstt.vocab_size") orelse 0),
                .max_source_positions = @intCast(getI(parsed, "zstt.max_source_positions") orelse 1500),
                .max_target_positions = @intCast(getI(parsed, "zstt.max_target_positions") orelse 448),
                .d_ff = @intCast(getI(parsed, "zstt.d_ff") orelse 0),
                .decoder_d_ff = @intCast(getI(parsed, "zstt.decoder_d_ff") orelse getI(parsed, "zstt.d_ff") orelse 0),
            };
            if (getI(parsed, "zstt.decoder_start_token_id")) |v| cfg.whisper.decoder_start_token_id = @intCast(v);
            if (getI(parsed, "zstt.default_language_token_id")) |v| cfg.whisper.default_language_token_id = @intCast(v);
            if (getI(parsed, "zstt.task_token_id")) |v| cfg.whisper.task_token_id = @intCast(v);
            if (getI(parsed, "zstt.no_timestamps_token_id")) |v| cfg.whisper.no_timestamps_token_id = @intCast(v);
            if (getI(parsed, "zstt.return_timestamps")) |v| cfg.whisper.return_timestamps = v != 0;
            if (cfg.whisper.encoder_heads == 0 or cfg.whisper.decoder_heads == 0 or cfg.whisper.vocab_size == 0) {
                var shaped = try inferWhisperShapes(alloc, table);
                applyGgufGenMetas(alloc, parsed, &shaped);
                return shaped;
            }
            cfg.frontend.n_mels = cfg.whisper.n_mels;
            applyGgufGenMetas(alloc, parsed, &cfg);
            return cfg;
        }
        var shaped = try inferWhisperShapes(alloc, table);
        applyGgufGenMetas(alloc, parsed, &shaped);
        return shaped;
    }
    if (std.mem.eql(u8, arch, "cohere_asr_v2")) {
        var cfg = cfgmod.ModelConfig{ .family = .cohere_asr_v2, .frontend = .{} };
        const ui = struct {
            fn f(p: *gguf.Parsed, k: []const u8) u32 {
                const v = ggufInt(p, k) orelse return 0;
                return if (v < 0) 0 else @intCast(v);
            }
        }.f;
        cfg.cohere = .{
            .d_model = ui(parsed, "zstt.d_model"),
            .encoder_layers = ui(parsed, "zstt.encoder_layers"),
            .decoder_layers = ui(parsed, "zstt.decoder_layers"),
            .encoder_heads = ui(parsed, "zstt.encoder_heads"),
            .decoder_heads = ui(parsed, "zstt.decoder_heads"),
            .decoder_kv_heads = ui(parsed, "zstt.decoder_kv_heads"),
            .head_dim = ui(parsed, "zstt.head_dim"),
            .enc_head_dim = ui(parsed, "zstt.enc_head_dim"),
            .dec_d_model = ui(parsed, "zstt.dec_d_model"),
            .conv_kernel = if (ggufInt(parsed, "zstt.conv_kernel")) |v| @intCast(v) else 9,
            .subsample_channels = if (ggufInt(parsed, "zstt.subsample_channels")) |v| @intCast(v) else 256,
            .n_mels = if (ggufInt(parsed, "zstt.n_mels")) |v| @intCast(v) else 128,
            .vocab_size = ui(parsed, "zstt.vocab_size"),
            .max_position_embeddings = if (ggufInt(parsed, "zstt.max_position_embeddings")) |v| @intCast(v) else 4096,
            .rope_theta = ggufFloat(parsed, "zstt.rope_theta") orelse 10000,
            .enc_eps = ggufFloat(parsed, "zstt.enc_eps") orelse 1e-6,
            .dec_eps = ggufFloat(parsed, "zstt.dec_eps") orelse 1e-6,
        };
        if (cfg.cohere.d_model == 0 or cfg.cohere.vocab_size == 0) return error.UnsupportedFormat;
        if (cfg.cohere.head_dim == 0 and cfg.cohere.decoder_heads != 0 and cfg.cohere.dec_d_model != 0) {
            cfg.cohere.head_dim = cfg.cohere.dec_d_model / cfg.cohere.decoder_heads;
        }
        if (cfg.cohere.enc_head_dim == 0 and cfg.cohere.encoder_heads != 0 and cfg.cohere.d_model != 0) {
            cfg.cohere.enc_head_dim = cfg.cohere.d_model / cfg.cohere.encoder_heads;
        }
        cfg.frontend.n_mels = cfg.cohere.n_mels;
        applyGgufGenMetas(alloc, parsed, &cfg);
        return cfg;
    }
    if (std.mem.eql(u8, arch, "qwen3_asr")) {
        var cfg = cfgmod.ModelConfig{ .family = .qwen3_asr, .frontend = .{} };
        const ui = struct {
            fn f(p: *gguf.Parsed, k: []const u8) u32 {
                const v = ggufInt(p, k) orelse return 0;
                return if (v < 0) 0 else @intCast(v);
            }
        }.f;
        cfg.qwen = .{
            .audio_d_model = ui(parsed, "zstt.audio_d_model"),
            .audio_layers = ui(parsed, "zstt.audio_layers"),
            .audio_heads = ui(parsed, "zstt.audio_heads"),
            .conv_channels = if (ggufInt(parsed, "zstt.conv_channels")) |v| @intCast(v) else 480,
            .chunk_frames = if (ggufInt(parsed, "zstt.chunk_frames")) |v| @intCast(v) else 100,
            .window_tokens = if (ggufInt(parsed, "zstt.window_tokens")) |v| @intCast(v) else 104,
            .hidden_size = ui(parsed, "zstt.hidden_size"),
            .text_layers = ui(parsed, "zstt.text_layers"),
            .text_heads = ui(parsed, "zstt.text_heads"),
            .text_kv_heads = ui(parsed, "zstt.text_kv_heads"),
            .head_dim = ui(parsed, "zstt.head_dim"),
            .vocab_size = ui(parsed, "zstt.vocab_size"),
            .rope_theta = ggufFloat(parsed, "zstt.rope_theta") orelse 1000000,
            .rms_eps = ggufFloat(parsed, "zstt.rms_eps") orelse 1e-6,
        };
        if (cfg.qwen.audio_d_model == 0 or cfg.qwen.hidden_size == 0 or cfg.qwen.chunk_frames == 0 or cfg.qwen.window_tokens == 0) return error.UnsupportedFormat;
        cfg.frontend.n_mels = 128;
        applyGgufGenMetas(alloc, parsed, &cfg);
        return cfg;
    }
    if (std.mem.eql(u8, arch, "nemotron_asr")) {
        var cfg = cfgmod.ModelConfig{ .family = .nemotron_asr, .frontend = .{} };
        const ui = struct {
            fn f(p: *gguf.Parsed, k: []const u8) u32 {
                const v = ggufInt(p, k) orelse return 0;
                return if (v < 0) 0 else @intCast(v);
            }
        }.f;
        cfg.nemotron = .{
            .d_model = ui(parsed, "zstt.d_model"),
            .encoder_layers = ui(parsed, "zstt.encoder_layers"),
            .encoder_heads = ui(parsed, "zstt.encoder_heads"),
            .encoder_kv_heads = ui(parsed, "zstt.encoder_kv_heads"),
            .intermediate = ui(parsed, "zstt.intermediate"),
            .conv_kernel = if (ggufInt(parsed, "zstt.conv_kernel")) |v| @intCast(v) else 9,
            .subsample_channels = if (ggufInt(parsed, "zstt.subsample_channels")) |v| @intCast(v) else 256,
            .subsample_kernel = if (ggufInt(parsed, "zstt.subsample_kernel")) |v| @intCast(v) else 3,
            .subsample_stride = if (ggufInt(parsed, "zstt.subsample_stride")) |v| @intCast(v) else 2,
            .subsampling_factor = if (ggufInt(parsed, "zstt.subsampling_factor")) |v| @intCast(v) else 8,
            .n_mels = if (ggufInt(parsed, "zstt.n_mels")) |v| @intCast(v) else 128,
            .vocab_size = ui(parsed, "zstt.vocab_size"),
            .blank_id = ui(parsed, "zstt.blank_id"),
            .decoder_hidden = ui(parsed, "zstt.decoder_hidden"),
            .decoder_layers = ui(parsed, "zstt.decoder_layers"),
            .max_symbols_per_step = if (ggufInt(parsed, "zstt.max_symbols_per_step")) |v| @intCast(v) else 10,
            .num_prompts = if (ggufInt(parsed, "zstt.num_prompts")) |v| @intCast(v) else 128,
            .prompt_intermediate = ui(parsed, "zstt.prompt_intermediate"),
            .default_prompt_id = if (ggufInt(parsed, "zstt.default_prompt_id")) |v| @intCast(v) else 101,
            .sliding_window = if (ggufInt(parsed, "zstt.sliding_window")) |v| @intCast(v) else 57,
            .default_lookahead = if (ggufInt(parsed, "zstt.default_lookahead")) |v| @intCast(v) else 3,
        };
        if (parsed.getMeta("zstt.prompt_dict")) |v| {
            if (v.asString()) |s| {
                var entries: std.ArrayList(cfgmod.PromptEntry) = .empty;
                errdefer entries.deinit(alloc);
                var it = std.mem.splitScalar(u8, s, ';');
                while (it.next()) |part| {
                    if (part.len == 0) continue;
                    const eq = std.mem.indexOfScalar(u8, part, '=') orelse continue;
                    const idv = std.fmt.parseInt(u32, part[eq + 1 ..], 10) catch continue;
                    entries.append(alloc, .{ .code = alloc.dupe(u8, part[0..eq]) catch return error.OutOfMemory, .id = idv }) catch return error.OutOfMemory;
                }
                cfg.nemotron.prompt_dict = entries.toOwnedSlice(alloc) catch return error.OutOfMemory;
            }
        }
        if (cfg.nemotron.d_model == 0 or cfg.nemotron.vocab_size == 0 or cfg.nemotron.decoder_hidden == 0) return error.UnsupportedFormat;
        cfg.frontend.n_mels = cfg.nemotron.n_mels;
        applyGgufGenMetas(alloc, parsed, &cfg);
        return cfg;
    }
        if (std.mem.eql(u8, arch, "parakeet_asr")) {
        var cfg = cfgmod.ModelConfig{ .family = .parakeet_asr, .frontend = .{} };
        const ui = struct {
            fn f(p: *gguf.Parsed, k: []const u8) u32 {
                const v = ggufInt(p, k) orelse return 0;
                return if (v < 0) 0 else @intCast(v);
            }
        }.f;
        cfg.parakeet = .{
            .d_model = ui(parsed, "zstt.d_model"),
            .encoder_layers = ui(parsed, "zstt.encoder_layers"),
            .encoder_heads = ui(parsed, "zstt.encoder_heads"),
            .intermediate = ui(parsed, "zstt.intermediate"),
            .conv_kernel = if (ggufInt(parsed, "zstt.conv_kernel")) |v| @intCast(v) else 9,
            .subsample_channels = if (ggufInt(parsed, "zstt.subsample_channels")) |v| @intCast(v) else 256,
            .n_mels = if (ggufInt(parsed, "zstt.n_mels")) |v| @intCast(v) else 128,
            .vocab_size = ui(parsed, "zstt.vocab_size"),
            .blank_id = if (ggufInt(parsed, "zstt.blank_id")) |v| @intCast(@max(v, 0)) else 8192,
            .decoder_hidden = ui(parsed, "zstt.decoder_hidden"),
            .decoder_layers = ui(parsed, "zstt.decoder_layers"),
        };
        if (ggufIdList(alloc, parsed, "zstt.durations")) |durs| {
            if (durs.len > 0 and durs.len <= cfg.parakeet.durations.len) {
                @memcpy(cfg.parakeet.durations[0..durs.len], durs);
                cfg.parakeet.durations_len = @intCast(durs.len);
            }
        }
        if (cfg.parakeet.d_model == 0 or cfg.parakeet.vocab_size == 0 or cfg.parakeet.decoder_hidden == 0) return error.UnsupportedFormat;
        cfg.frontend.n_mels = cfg.parakeet.n_mels;
        applyGgufGenMetas(alloc, parsed, &cfg);
        return cfg;
    }
    if (std.mem.eql(u8, arch, "omniasr_ctc")) {
        var cfg = cfgmod.ModelConfig{ .family = .omniasr_ctc, .frontend = .{} };
        const ui = struct {
            fn f(p: *gguf.Parsed, k: []const u8) u32 {
                const v = ggufInt(p, k) orelse return 0;
                return if (v < 0) 0 else @intCast(v);
            }
        }.f;
        cfg.omniasr = .{
            .hidden = ui(parsed, "zstt.hidden"),
            .layers = ui(parsed, "zstt.encoder_layers"),
            .heads = ui(parsed, "zstt.encoder_heads"),
            .intermediate = ui(parsed, "zstt.intermediate"),
            .conv_stages = if (ggufInt(parsed, "zstt.conv_stages")) |v| @intCast(@max(v, 0)) else 0,
            .pos_groups = if (ggufInt(parsed, "zstt.pos_groups")) |v| @intCast(@max(v, 0)) else 16,
            .pos_kernel = if (ggufInt(parsed, "zstt.pos_kernel")) |v| @intCast(@max(v, 0)) else 128,
            .vocab_size = ui(parsed, "zstt.vocab_size"),
            .blank_id = if (ggufInt(parsed, "zstt.blank_id")) |v| @intCast(@max(v, 0)) else 1,
        };
        if (ggufIdList(alloc, parsed, "zstt.conv_dim")) |v| @memcpy(cfg.omniasr.conv_dim[0..@min(v.len, cfg.omniasr.conv_dim.len)], v[0..@min(v.len, cfg.omniasr.conv_dim.len)]);
        if (ggufIdList(alloc, parsed, "zstt.conv_kernel")) |v| @memcpy(cfg.omniasr.conv_kernel[0..@min(v.len, cfg.omniasr.conv_kernel.len)], v[0..@min(v.len, cfg.omniasr.conv_kernel.len)]);
        if (ggufIdList(alloc, parsed, "zstt.conv_stride")) |v| @memcpy(cfg.omniasr.conv_stride[0..@min(v.len, cfg.omniasr.conv_stride.len)], v[0..@min(v.len, cfg.omniasr.conv_stride.len)]);
        if (cfg.omniasr.hidden == 0 or cfg.omniasr.vocab_size == 0 or cfg.omniasr.conv_stages == 0) return error.UnsupportedFormat;
        applyGgufGenMetas(alloc, parsed, &cfg);
        return cfg;
    }
if (std.mem.eql(u8, arch, "asr")) {
        // NeMo-Speech.cpp Nemotron GGUF (general.architecture=asr, asr.* metas).
        var cfg = cfgmod.ModelConfig{ .family = .nemotron_asr, .frontend = .{} };
        const ui = struct {
            fn f(p: *gguf.Parsed, k: []const u8) u32 {
                const v = ggufInt(p, k) orelse return 0;
                return if (v < 0) 0 else @intCast(v);
            }
        }.f;
        cfg.nemotron = .{
            .d_model = ui(parsed, "asr.encoder.d_model"),
            .encoder_layers = ui(parsed, "asr.encoder.n_layers"),
            .encoder_heads = ui(parsed, "asr.encoder.n_heads"),
            .encoder_kv_heads = ui(parsed, "asr.encoder.n_heads"),
            .intermediate = ui(parsed, "asr.encoder.d_ff"),
            .conv_kernel = if (ggufInt(parsed, "asr.encoder.conv_kernel_size")) |v| @intCast(v) else 9,
            .subsample_channels = if (ggufInt(parsed, "asr.encoder.subsampling_conv_channels")) |v| @intCast(v) else 256,
            .subsampling_factor = if (ggufInt(parsed, "asr.encoder.subsampling_factor")) |v| @intCast(v) else 8,
            .n_mels = if (ggufInt(parsed, "asr.encoder.feat_in")) |v| @intCast(v) else 128,
            .vocab_size = ui(parsed, "asr.rnnt.vocab_size"),
            .blank_id = ui(parsed, "asr.rnnt.blank_id"),
            .decoder_hidden = ui(parsed, "asr.rnnt.pred_hidden"),
            .decoder_layers = ui(parsed, "asr.rnnt.pred_num_layers"),
            .max_symbols_per_step = if (ggufInt(parsed, "asr.rnnt.max_symbols_per_step")) |v| @intCast(v) else 10,
            .num_prompts = if (ggufInt(parsed, "asr.rnnt.num_prompts")) |v| @intCast(v) else 128,
            .prompt_intermediate = if (table.get("prompt_kernel.0.weight")) |w| @intCast(w.dim(0)) else 2048,
            .default_prompt_id = 101,
            .sliding_window = if (ggufInt(parsed, "asr.encoder.train_left_ctx")) |v| @as(u32, @intCast(v)) + 1 else 57,
            .default_lookahead = if (ggufInt(parsed, "asr.encoder.train_right_ctx")) |v| @intCast(v) else 3,
        };
        if (parsed.getMeta("asr.prompt_dictionary")) |v| {
            if (v == .array and v.array.elem_type == 8) {
                var entries: std.ArrayList(cfgmod.PromptEntry) = .empty;
                errdefer entries.deinit(alloc);
                for (v.array.strings) |s| {
                    const colon = std.mem.indexOfScalar(u8, s, ':') orelse continue;
                    const idv = std.fmt.parseInt(u32, s[colon + 1 ..], 10) catch continue;
                    const code = alloc.dupe(u8, s[0..colon]) catch return error.OutOfMemory;
                    entries.append(alloc, .{ .code = code, .id = idv }) catch return error.OutOfMemory;
                    if (std.mem.eql(u8, code, "auto")) cfg.nemotron.default_prompt_id = idv;
                }
                cfg.nemotron.prompt_dict = entries.toOwnedSlice(alloc) catch return error.OutOfMemory;
            }
        }
        if (cfg.nemotron.d_model == 0 or cfg.nemotron.vocab_size == 0 or cfg.nemotron.decoder_hidden == 0) return error.UnsupportedFormat;
        cfg.frontend.n_mels = cfg.nemotron.n_mels;
        applyGgufGenMetas(alloc, parsed, &cfg);
        return cfg;
    }
    if (std.mem.eql(u8, arch, "sensevoice") or std.mem.eql(u8, arch, "sense_voice") or std.mem.eql(u8, arch, "sensevoice-small")) {
        var cfg = cfgmod.ModelConfig{ .family = .sensevoice, .frontend = .{} };
        const ui = struct {
            fn f(p: *gguf.Parsed, k: []const u8) u32 {
                const v = ggufInt(p, k) orelse return 0;
                return if (v < 0) 0 else @intCast(v);
            }
        }.f;
        const f2 = struct {
            fn f2(p: *gguf.Parsed, zk: []const u8, sk: []const u8) u32 {
                const a = ui(p, zk);
                return if (a != 0) a else ui(p, sk);
            }
        }.f2;
        cfg.sensevoice = .{
            .input_size = if (ggufInt(parsed, "zstt.input_size")) |v| @intCast(v) else if (ggufInt(parsed, "sv.input_size")) |v| @intCast(v) else 560,
            .output_size = f2(parsed, "zstt.output_size", "sv.output_size"),
            .attention_heads = f2(parsed, "zstt.attention_heads", "sv.attention_heads"),
            .linear_units = f2(parsed, "zstt.linear_units", "sv.linear_units"),
            .num_blocks = f2(parsed, "zstt.num_blocks", "sv.num_blocks"),
            .tp_blocks = f2(parsed, "zstt.tp_blocks", "sv.tp_blocks"),
            .kernel_size = if (ggufInt(parsed, "zstt.kernel_size")) |v| @intCast(v) else if (ggufInt(parsed, "sv.kernel_size")) |v| @intCast(v) else 11,
            .n_mels = if (ggufInt(parsed, "zstt.n_mels")) |v| @intCast(v) else 80,
            .lfr_m = if (ggufInt(parsed, "zstt.lfr_m")) |v| @intCast(v) else 7,
            .lfr_n = if (ggufInt(parsed, "zstt.lfr_n")) |v| @intCast(v) else 6,
            .vocab_size = f2(parsed, "zstt.vocab_size", "sv.vocab_size"),
            .blank_id = f2(parsed, "zstt.blank_id", "sv.blank_id"),
            .win_length = if (ggufInt(parsed, "zstt.win_length")) |v| @intCast(v) else 400,
            .textnorm_query = if (ggufInt(parsed, "zstt.textnorm_query")) |v| @intCast(v) else 15,
        };
        if (cfg.sensevoice.linear_units == 0) {
            if (table.get("encoder.encoders.0.feed_forward.w_1.weight")) |w| {
                cfg.sensevoice.linear_units = @intCast(w.dim(0));
            }
        }
        if (parsed.getMeta("sv.query_tokens")) |v| {
            if (v == .array and v.array.ints.len >= 4 and v.array.ints[3] >= 0) {
                cfg.sensevoice.textnorm_query = @intCast(v.array.ints[3]);
            }
        }
        if (cfg.sensevoice.output_size == 0 or cfg.sensevoice.num_blocks == 0) return error.UnsupportedFormat;
        cfg.frontend.n_mels = cfg.sensevoice.n_mels;
        applyGgufGenMetas(alloc, parsed, &cfg);
        return cfg;
    }
    if (std.mem.eql(u8, arch, "funasr_nano") or std.mem.eql(u8, arch, "fun_asr_nano")) {
        // Fun-ASR-Nano-2512: the model (`funasr_nano.load`) infers every
        // tensor-shape-derivable dim itself, so only the frontend fields
        // that shapes cannot expose need metas (mirroring the yaml parse
        // in `parseFunAsrNanoYaml` and the sensevoice metas above).
        var cfg = cfgmod.ModelConfig{ .family = .fun_asr_nano, .frontend = .{} };
        cfg.fun_asr = .{
            .input_size = if (getI(parsed, "zstt.input_size")) |v| @intCast(v) else 560,
            .n_mels = if (getI(parsed, "zstt.n_mels")) |v| @intCast(v) else 80,
            .lfr_m = if (getI(parsed, "zstt.lfr_m")) |v| @intCast(v) else 7,
            .lfr_n = if (getI(parsed, "zstt.lfr_n")) |v| @intCast(v) else 6,
            .win_length = if (getI(parsed, "zstt.win_length")) |v| @intCast(v) else 400,
        };
        cfg.frontend = .{
            .sample_rate = @intCast(getI(parsed, "zstt.sample_rate") orelse 16000),
            .n_fft = @intCast(getI(parsed, "zstt.n_fft") orelse 512),
            .hop = @intCast(getI(parsed, "zstt.hop") orelse 160),
            .n_mels = cfg.fun_asr.n_mels,
        };
        if (cfg.fun_asr.n_mels == 0 or cfg.fun_asr.lfr_m == 0 or cfg.fun_asr.lfr_n == 0 or cfg.fun_asr.win_length == 0) return error.UnsupportedFormat;
        applyGgufGenMetas(alloc, parsed, &cfg);
        return cfg;
    }
    if (std.mem.eql(u8, arch, "moonshine")) {
        var cfg = cfgmod.ModelConfig{ .family = .moonshine, .frontend = .{} };
        cfg.moonshine = .{
            .d_model = @intCast(getI(parsed, "zstt.d_model") orelse 0),
            .encoder_layers = @intCast(getI(parsed, "zstt.encoder_layers") orelse 0),
            .decoder_layers = @intCast(getI(parsed, "zstt.decoder_layers") orelse 0),
            .encoder_heads = @intCast(getI(parsed, "zstt.encoder_heads") orelse 0),
            .decoder_heads = @intCast(getI(parsed, "zstt.decoder_heads") orelse 0),
            .encoder_kv_heads = @intCast(getI(parsed, "zstt.encoder_heads") orelse 0),
            .decoder_kv_heads = @intCast(getI(parsed, "zstt.decoder_heads") orelse 0),
            .intermediate = @intCast(getI(parsed, "zstt.intermediate") orelse 0),
            .vocab_size = @intCast(getI(parsed, "zstt.vocab_size") orelse 0),
            .max_position_embeddings = @intCast(getI(parsed, "zstt.max_position_embeddings") orelse 194),
            .bos_id = @intCast(getI(parsed, "zstt.bos_id") orelse 1),
            .eos_id = @intCast(getI(parsed, "zstt.eos_id") orelse 2),
            .pad_id = @intCast(getI(parsed, "zstt.pad_id") orelse 2),
            .rope_theta = ggufFloat(parsed, "zstt.rope_theta") orelse 10000,
            .partial_rotary_factor = ggufFloat(parsed, "zstt.partial_rotary_factor") orelse 1.0,
            .streaming = (getI(parsed, "zstt.streaming") orelse 0) != 0,
            .frame_len = @intCast(@max(0, getI(parsed, "zstt.frame_len") orelse 0)),
        };
        if (cfg.moonshine.streaming) {
            if (ggufIdList(alloc, parsed, "zstt.enc_sliding")) |wins| {
                var i: usize = 0;
                while (i + 1 < wins.len and i / 2 < cfg.moonshine.enc_window_left.len) : (i += 2) {
                    cfg.moonshine.enc_window_left[i / 2] = wins[i];
                    cfg.moonshine.enc_window_right[i / 2] = wins[i + 1];
                }
            }
        }
        if (cfg.moonshine.d_model == 0 or cfg.moonshine.encoder_layers == 0 or cfg.moonshine.decoder_layers == 0 or cfg.moonshine.vocab_size == 0 or cfg.moonshine.intermediate == 0) return error.UnsupportedFormat;
        applyGgufGenMetas(alloc, parsed, &cfg);
        return cfg;
    }
    if (std.mem.eql(u8, arch, "XAsrZipformer2")) {
        // sherpa-onnx X-ASR Zipformer2 GGUF: dims preset-inferred from shapes
        // (same tensor naming as icefall checkpoints); decode_chunk_len is in
        // fbank frames, zstt chunk_frames are 50 Hz frames (half rate).
        var cfg = try inferZipformerConfig(alloc, table.*);
        // X-ASR GGUFs use the Kaldi frontend (verified: Whisper features
        // produce degenerate loops); keep the preset's Whisper default off.
        cfg.zipformer.use_whisper_features = false;
        if (ggufInt(parsed, "xasr.encoder.decode_chunk_len")) |v| {
            if (v >= 2) cfg.zipformer.chunk_frames = @intCast(@divTrunc(v, 2));
        }
        // Streaming embed framing from the export metadata (T = fbank frames
        // per encoder run, decode_chunk_len = shift).
        if (ggufInt(parsed, "xasr.encoder.T")) |v| cfg.zipformer.stream_T = @intCast(@max(0, v));
        if (ggufInt(parsed, "xasr.encoder.decode_chunk_len")) |v| cfg.zipformer.stream_shift = @intCast(@max(0, v));
        applyGgufGenMetas(alloc, parsed, &cfg);
        return cfg;
    }
    if (std.mem.eql(u8, arch, "zipformer")) {
        var cfg = cfgmod.ModelConfig{ .family = .zipformer, .frontend = .{} };
        var zc = cfgmod.ZipCfg{};
        zc.num_stacks = @intCast(@max(0, getI(parsed, "zstt.num_stacks") orelse 0));
        if (zc.num_stacks == 0 or zc.num_stacks > 8) return error.UnsupportedFormat;
        const fill = struct {
            fn f(a: std.mem.Allocator, pp: *gguf.Parsed, key: []const u8, dst: *[8]u32) void {
                if (ggufIdList(a, pp, key)) |list| {
                    for (list, 0..) |v, i| {
                        if (i < dst.len) dst[i] = v;
                    }
                }
            }
        }.f;
        fill(alloc, parsed, "zstt.encoder_dim", &zc.encoder_dim);
        fill(alloc, parsed, "zstt.num_encoder_layers", &zc.num_layers);
        fill(alloc, parsed, "zstt.downsampling_factor", &zc.downsampling_factor);
        fill(alloc, parsed, "zstt.num_heads", &zc.num_heads);
        fill(alloc, parsed, "zstt.feedforward_dim", &zc.ff_dim);
        fill(alloc, parsed, "zstt.cnn_module_kernel", &zc.cnn_kernel);
        zc.query_head_dim = @intCast(@max(1, getI(parsed, "zstt.query_head_dim") orelse 32));
        zc.value_head_dim = @intCast(@max(1, getI(parsed, "zstt.value_head_dim") orelse 12));
        zc.pos_head_dim = @intCast(@max(1, getI(parsed, "zstt.pos_head_dim") orelse 4));
        zc.pos_dim = @intCast(@max(2, getI(parsed, "zstt.pos_dim") orelse 48));
        zc.output_downsampling_factor = @intCast(@max(1, getI(parsed, "zstt.output_downsampling_factor") orelse 2));
        zc.feature_dim = @intCast(@max(1, getI(parsed, "zstt.feature_dim") orelse 80));
        zc.vocab_size = @intCast(@max(0, getI(parsed, "zstt.vocab_size") orelse 0));
        zc.blank_id = @intCast(@max(0, getI(parsed, "zstt.blank_id") orelse 0));
        zc.chunk_frames = @intCast(@max(0, getI(parsed, "zstt.chunk_frames") orelse 0));
        zc.left_context_frames = @intCast(@max(0, getI(parsed, "zstt.left_context_frames") orelse 256));
        zc.has_encoder_proj = (getI(parsed, "zstt.has_encoder_proj") orelse 0) != 0;
        zc.use_whisper_features = (getI(parsed, "zstt.use_whisper_features") orelse 0) != 0;
        zc.stream_T = @intCast(@max(0, getI(parsed, "zstt.stream_T") orelse 0));
        zc.stream_shift = @intCast(@max(0, getI(parsed, "zstt.stream_shift") orelse 0));
        zc.is_ctc = (getI(parsed, "zstt.is_ctc") orelse 1) != 0;
        zc.decoder_dim = @intCast(@max(0, getI(parsed, "zstt.decoder_dim") orelse 0));
        zc.joiner_dim = @intCast(@max(0, getI(parsed, "zstt.joiner_dim") orelse 0));
        zc.context_size = @intCast(@max(1, getI(parsed, "zstt.context_size") orelse 2));
        if (zc.vocab_size == 0) return error.UnsupportedFormat;
        cfg.zipformer = zc;
        cfg.frontend.n_mels = zc.feature_dim;
        applyGgufGenMetas(alloc, parsed, &cfg);
        return cfg;
    }
    return error.UnsupportedFormat;
}

fn inferWhisperShapes(_: std.mem.Allocator, table: *st.TensorTable) LoadError!cfgmod.ModelConfig {
    const conv1 = table.get("model.encoder.conv1.weight") orelse return error.UnsupportedFormat;
    const d: u32 = @intCast(conv1.dim(0));
    const embed = table.get("model.decoder.embed_tokens.weight") orelse return error.UnsupportedFormat;
    const vocab: u32 = @intCast(embed.dim(0));
    const enc_pos = table.get("model.encoder.embed_positions.weight");
    const n_mels: u32 = if (table.get("model.encoder.conv1.weight")) |v| @intCast(v.dim(1)) else 80;
    const countLayers = struct {
        fn f(t: st.TensorTable, marker: []const u8) u32 {
            var maxn: u32 = 0;
            var found = false;
            var it = t.map.keyIterator();
            while (it.next()) |k| {
                const idx = std.mem.indexOf(u8, k.*, marker) orelse continue;
                const rest = k.*[idx + marker.len ..];
                var num: u32 = 0;
                var digits: usize = 0;
                for (rest) |c| {
                    if (c < '0' or c > '9') break;
                    num = num * 10 + (c - '0');
                    digits += 1;
                }
                if (digits == 0) continue;
                found = true;
                if (num + 1 > maxn) maxn = num + 1;
            }
            return if (found) maxn else 0;
        }
    }.f;
    const enc_layers = countLayers(table.*, "model.encoder.layers.");
    const dec_layers = countLayers(table.*, "model.decoder.layers.");
    const heads: u32 = @max(1, d / 64);
    var cfg = cfgmod.ModelConfig{ .family = .whisper, .frontend = .{} };
    cfg.whisper = .{
        .d_model = d,
        .encoder_layers = enc_layers,
        .decoder_layers = dec_layers,
        .encoder_heads = heads,
        .decoder_heads = heads,
        .n_mels = n_mels,
        .vocab_size = vocab,
        .max_source_positions = if (enc_pos) |p| @intCast(p.dim(0)) else 1500,
    };
    cfg.frontend.n_mels = n_mels;
    return cfg;
}

fn tokenizerFromGguf(alloc: std.mem.Allocator, parsed: *gguf.Parsed) LoadError!tokenizer_mod.Tokenizer {
    const toks_meta = parsed.getMeta("tokenizer.ggml.tokens") orelse {
        // External GGUFs carry the piece table in `sv.vocab` (SenseVoice)
        // or `asr.tokenizer.vocab` (NeMo-Speech.cpp Nemotron).
        if (parsed.getMeta("asr.tokenizer.vocab")) |svv| {
            if (svv == .array and svv.array.elem_type == 8) {
                var tok = try tokenizer_mod.fromTokenList(alloc, svv.array.strings, &.{});
                tok.sentencepiece = true;
                if (tok.vocab.get("<unk>")) |uid| tok.specials.put("<unk>", uid) catch return error.OutOfMemory;
                return tok;
            }
        }
        if (parsed.getMeta("sv.vocab")) |svv| {
            if (svv == .array and svv.array.elem_type == 8) {
                var tok = try tokenizer_mod.fromTokenList(alloc, svv.array.strings, &.{});
                tok.sentencepiece = true;
                if (tok.vocab.get("<unk>")) |uid| tok.specials.put("<unk>", uid) catch return error.OutOfMemory;
                return tok;
            }
        }
        return error.MissingTensor;
    };
    if (toks_meta != .array) return error.MissingTensor;
    const arr = toks_meta.array;
    if (arr.elem_type != 8) return error.MissingTensor;
    var merges_strs: []const []const u8 = &.{};
    if (parsed.getMeta("tokenizer.ggml.merges")) |mm| {
        if (mm == .array and mm.array.elem_type == 8) merges_strs = mm.array.strings;
    }
    var tok = try tokenizer_mod.fromTokenList(alloc, arr.strings, merges_strs);
    if (ggufIdList(alloc, parsed, "zstt.tokenizer_special_ids")) |special_ids| {
        tok.specials.clearRetainingCapacity();
        for (special_ids) |id| {
            if (id < tok.tokens_by_id.len) {
                if (tok.tokens_by_id[id]) |text| tok.specials.put(text, id) catch return error.OutOfMemory;
            }
        }
    }
    if (parsed.getMeta("zstt.tokenizer_byte_level")) |v| {
        if (v.asInt()) |x| tok.byte_level = x != 0;
    }
    if (parsed.getMeta("zstt.tokenizer_sentencepiece")) |v| {
        if (v.asInt()) |x| tok.sentencepiece = x != 0;
    }
    if (parsed.getMeta("zstt.tokenizer_byte_bpe")) |v| {
        if (v.asInt()) |x| tok.byte_bpe = x != 0;
    }
    return tok;
}

fn melParamsFor(self: *Engine) melmod.Params {
    var p = melmod.Params{
        .sample_rate = self.config.frontend.sample_rate,
        .n_fft = self.config.frontend.n_fft,
        .hop = self.config.frontend.hop,
    };
    switch (self.config.family) {
        .whisper => {
            p.n_mels = self.config.whisper.n_mels;
            const arch_frames = self.config.whisper.max_source_positions * 2;
            const max_frames = if (self.config.frontend.max_frames != 0) self.config.frontend.max_frames else arch_frames;
            p.target_frames = if (self.options.trim_padding) 0 else max_frames;
            p.pad_mode = .reflect_start;
        },
        .cohere_asr_v2 => {
            p.n_mels = self.config.cohere.n_mels;
            p.drop_last_frame = true;
            p.pad_mode = .zero;
            p.n_fft = 512;
            p.win_length = 400;
            p.window_periodic = false;
            p.preemphasis = 0.97;
            p.dither = 0.00001;
            p.log_kind = .ln;
            p.normalize = false;
            p.per_bin_normalize = true;
        },
        .qwen3_asr => {
            p.n_mels = 128;
            p.drop_last_frame = true;
            p.pad_mode = .reflect_both;
        },
        .nemotron_asr => {
            p.n_mels = self.config.nemotron.n_mels;
            p.drop_last_frame = true;
            p.pad_mode = .zero;
            p.n_fft = 512;
            p.win_length = 400;
            p.window_periodic = false;
            p.preemphasis = 0.97;
            p.log_kind = .ln;
            p.normalize = false;
            p.per_bin_normalize = false;
        },
        .omniasr_ctc => {},
        .parakeet_asr => {
            p.n_mels = self.config.parakeet.n_mels;
            p.drop_last_frame = true;
            p.pad_mode = .zero;
            p.n_fft = 512;
            p.win_length = 400;
            p.window_periodic = false;
            p.preemphasis = 0.97;
            p.log_kind = .ln;
            p.normalize = false;
            p.per_bin_normalize = true;
        },
        .sensevoice => {
            p.n_mels = self.config.sensevoice.n_mels;
            p.n_fft = 512;
            p.win_length = self.config.sensevoice.win_length;
            p.window_periodic = false;
            p.window_hamming = true;
            p.kaldi_mel = true;
            p.fmin = 20;
            p.fmax = 8000;
            p.preemphasis = 0.97;
            p.remove_dc_frame = true;
            p.snip_edges = true;
            p.input_scale = 32768.0;
            p.log_kind = .ln_clamp;
            p.normalize = false;
            p.pad_mode = .zero;
        },
        .fun_asr_nano => {
            p.n_mels = self.config.fun_asr.n_mels;
            p.n_fft = 512;
            p.win_length = self.config.fun_asr.win_length;
            p.window_periodic = false;
            p.window_hamming = true;
            p.kaldi_mel = true;
            p.fmin = 20;
            p.fmax = 8000;
            p.preemphasis = 0.97;
            p.remove_dc_frame = true;
            p.snip_edges = true;
            p.input_scale = 32768.0;
            p.log_kind = .ln_clamp;
            p.normalize = false;
            p.pad_mode = .zero;
        },
        .moonshine => {},
        .zipformer => {},
        .xasr_onnx => {},
        .unknown => {},
    }
    return p;
}

fn decodeParamsFor(self: *Engine, alloc: std.mem.Allocator, tok: *tokenizer_mod.Tokenizer) common.DecodeParams {
    var max_new: u32 = self.config.max_new_tokens;
    var max_new_explicit = self.config.max_new_tokens_explicit;
    if (self.options.max_new_tokens > 0) {
        max_new = @intCast(self.options.max_new_tokens);
        max_new_explicit = true;
    }
    var params = common.DecodeParams{
        .max_new_tokens = max_new,
        .max_length = self.config.max_length,
        .max_new_tokens_explicit = max_new_explicit,
        .eos_ids = self.config.eos_ids,
        .suppress_ids = self.config.suppress_ids,
        .begin_suppress_ids = self.config.begin_suppress_ids,
        .no_repeat_ngram = self.config.no_repeat_ngram,
        .repetition_penalty = self.options.repetition_penalty,
        .threads = self.options.threads,
        .cohere_mode = self.options.cohere_mode,
        .debug_dump = self.options.debug_dump,
        .io = self.io,
    };
    if (self.options.hotwords.len > 0 and self.options.hotword_boost != 0) {
        var seqs: std.ArrayList([]const u32) = .empty;
        for (self.options.hotwords) |hw| {
            const ids = tok.encodeGreedy(hw) catch continue;
            seqs.append(alloc, ids) catch break;
        }
        params.hotword_seqs = seqs.items;
        params.hotword_boost = self.options.hotword_boost;
    }
    return params;
}

pub fn decodeSkippingSpecials(alloc: std.mem.Allocator, tok: *tokenizer_mod.Tokenizer, ids: []const u32) LoadError![]u8 {
    var kept: std.ArrayList(u32) = .empty;
    defer kept.deinit(alloc);
    for (ids) |id| {
        if (tok.isSpecial(id)) continue;
        kept.append(alloc, id) catch return error.OutOfMemory;
    }
    return tok.decode(kept.items);
}

fn trimText(alloc: std.mem.Allocator, s: []const u8) LoadError![]u8 {
    const t = std.mem.trim(u8, s, " \t\r\n");
    return alloc.dupe(u8, t) catch return error.OutOfMemory;
}

/// Release memory not owned by the load-time allocator. ONNX execution
/// keeps per-run tensor arenas outside the model arena, so they must be
/// dropped before that arena is bulk-freed (cDestroy does this).
pub fn deinit(self: *Engine) void {
    if (self.xasr_onnx_model) |*m| m.deinitRuntime();
    // GPU weight uploads are keyed by this engine's host addresses.
    metal.dropCachedBuffers();
}

/// Transcribe and return text owned by the engine's load-time arena: it lives
/// until the engine is deinitialized, so every call grows the engine's memory.
/// Long-running callers (servers, the C ABI) should use `transcribeAlloc`.
pub fn transcribe(self: *Engine, samples_in: []const f32, sample_rate: u32, lang: []const u8) LoadError![]const u8 {
    return transcribeAlloc(self, self.alloc, samples_in, sample_rate, lang);
}

/// Transcribe and return text allocated with `result_alloc`; the caller frees it.
pub fn transcribeAlloc(self: *Engine, result_alloc: std.mem.Allocator, samples_in: []const f32, sample_rate: u32, lang: []const u8) LoadError![]const u8 {
    return transcribeInternal(self, result_alloc, samples_in, sample_rate, lang) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return e,
    };
}

/// Maximum chunk length (in samples at the model rate) the family decodes
/// in one pass; null when `n` samples fit in a single pass.
fn segmentLimit(self: *Engine, n: usize) ?usize {
    if (self.config.family == .cohere_asr_v2 and n > 35 * 16000) return 35 * 16000;
    if (self.config.family == .whisper and n > 480000) return 480000;
    if (self.config.family == .sensevoice and n > 30 * 16000) return 30 * 16000;
    if (self.config.family == .fun_asr_nano and n > 30 * 16000) return 30 * 16000;
    if (self.config.family == .nemotron_asr and n > 240 * 16000) return 240 * 16000;
    if (self.config.family == .moonshine and n > 30 * 16000) return 30 * 16000;
    if (self.config.family == .zipformer and n > 30 * 16000) return 30 * 16000;
    return null;
}

fn transcribeInternal(self: *Engine, result_alloc: std.mem.Allocator, samples_in: []const f32, sample_rate: u32, lang: []const u8) ![]const u8 {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var samples = samples_in;
    if (sample_rate != 16000) {
        samples = try wav.resample(alloc, samples_in, sample_rate, 16000);
    }
    const srate: u32 = @intCast(self.config.frontend.sample_rate);
    if (srate != 16000) {
        samples = try wav.resample(alloc, samples, 16000, srate);
    }
    const seg_len = segmentLimit(self, samples.len);
    if (seg_len) |sl| {
        const search_span: usize = if (self.config.family == .cohere_asr_v2) 5 * 16000 else sl / 3;
        // Moonshine avoids a tiny trailing chunk after the last cut; the C
        // stream applies the same rule (`stream_min_tail`).
        const min_tail: usize = if (self.config.family == .moonshine) stream_min_tail else 0;
        const ranges = try splitSegments(alloc, samples, sl, search_span, min_tail);
        return transcribeChunksParallel(self, alloc, result_alloc, samples, ranges, lang);
    }
    const text = try transcribeSegment(self, alloc, samples, lang, alloc, 0);
    return try result_alloc.dupe(u8, text);
}

// ---------------------------------------------------------------------------
// Timestamped transcription (segments for every chunked family, words for
// Whisper). Chunks are decoded independently and their times are shifted by
// the chunk start, so the result is one monotonic timeline.
// ---------------------------------------------------------------------------

pub const Timed = struct {
    text: []const u8,
    /// One entry per decoded chunk (a single entry for short audio).
    segments: []const wa.Segment,
    /// Word-level timings; empty unless requested and supported (Whisper).
    words: []const wa.Word,
};

const TimedPiece = struct {
    text: []const u8 = "",
    words: []const wa.Word = &.{},
};

/// Decode one token list into units that are valid UTF-8 on their own
/// (byte-level BPE can split a character across tokens).
fn tokenUnits(alloc: std.mem.Allocator, tok: *tokenizer_mod.Tokenizer, ids: []const u32) ![]wa.Unit {
    var units: std.ArrayList(wa.Unit) = .empty;
    var start: usize = 0;
    var i: usize = 0;
    while (i < ids.len) : (i += 1) {
        if (tok.isSpecial(ids[i])) {
            try units.append(alloc, .{ .text = "", .n_tokens = 1 });
            start = i + 1;
            continue;
        }
        const text = try tok.decode(ids[start .. i + 1]);
        const incomplete = std.mem.indexOf(u8, text, "\xEF\xBF\xBD") != null and i + 1 < ids.len;
        if (incomplete) continue;
        try units.append(alloc, .{ .text = text, .n_tokens = @intCast(i + 1 - start) });
        start = i + 1;
    }
    if (start < ids.len) try units.append(alloc, .{ .text = "", .n_tokens = @intCast(ids.len - start) });
    return units.toOwnedSlice(alloc);
}

fn transcribeSegmentTimed(self: *Engine, alloc: std.mem.Allocator, samples: []const f32, lang: []const u8, inner_threads: u32, offset: f32, want_words: bool) !TimedPiece {
    if (!want_words or self.config.family != .whisper) {
        return .{ .text = try transcribeSegment(self, alloc, samples, lang, alloc, inner_threads) };
    }
    var tok = self.tokenizer;
    tok.alloc = alloc;
    var params = decodeParamsFor(self, alloc, &tok);
    if (inner_threads != 0) params.threads = inner_threads;
    const m = &(self.whisper_model orelse return error.UnsupportedFormat);
    const mel = try melmod.computeLogMel(alloc, samples, melParamsFor(self));
    const hop: usize = @max(self.config.frontend.hop, 1);
    const al = try whisper.transcribeAligned(m, alloc, mel, samples.len / hop, &tok, lang, params);
    const text = try trimText(alloc, try decodeSkippingSpecials(alloc, &tok, al.ids));
    if (al.rows == 0 or al.ids.len == 0) return .{ .text = text };
    const units = try tokenUnits(alloc, &tok, al.ids);
    const spans = try wa.groupWords(alloc, units);
    const starts = try wa.rowStartTimes(alloc, al.att, al.heads, al.rows, al.cols);
    const words = try wa.timedWords(alloc, spans, starts, offset);
    // Drop words that carry no text (only special tokens).
    var kept: std.ArrayList(wa.Word) = .empty;
    for (words) |w| if (w.text.len > 0) try kept.append(alloc, w);
    return .{ .text = text, .words = kept.items };
}

const TimedCtx = struct {
    eng: *Engine,
    samples: []const f32,
    ranges: []const Range,
    lang: []const u8,
    inner_threads: u32,
    want_words: bool,
    sample_rate: usize,
    results: []TimedPiece,
    errs: []?LoadError,
    arenas: []*std.heap.ArenaAllocator,

    fn run(ctx: *TimedCtx, idx: usize) void {
        const r = ctx.ranges[idx];
        const offset: f32 = @as(f32, @floatFromInt(r.start)) / @as(f32, @floatFromInt(ctx.sample_rate));
        ctx.results[idx] = transcribeSegmentTimed(ctx.eng, ctx.arenas[idx].allocator(), ctx.samples[r.start..r.end], ctx.lang, ctx.inner_threads, offset, ctx.want_words) catch |e| {
            ctx.errs[idx] = e;
            return;
        };
    }
};

/// Transcribe with timestamps. All returned slices are allocated with
/// `result_alloc` (use an arena; there is no per-field free).
pub fn transcribeTimedAlloc(self: *Engine, result_alloc: std.mem.Allocator, samples_in: []const f32, sample_rate: u32, lang: []const u8, want_words: bool) !Timed {
    if (want_words and self.config.family != .whisper) return error.UnsupportedFormat;
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var samples = samples_in;
    if (sample_rate != 16000) samples = try wav.resample(alloc, samples_in, sample_rate, 16000);
    const srate: u32 = @intCast(self.config.frontend.sample_rate);
    if (srate != 16000) samples = try wav.resample(alloc, samples, 16000, srate);
    var ranges: []Range = undefined;
    if (segmentLimit(self, samples.len)) |sl| {
        const search_span: usize = if (self.config.family == .cohere_asr_v2) 5 * 16000 else sl / 3;
        const min_tail: usize = if (self.config.family == .moonshine) stream_min_tail else 0;
        ranges = try splitSegments(alloc, samples, sl, search_span, min_tail);
    } else {
        ranges = try alloc.alloc(Range, 1);
        ranges[0] = .{ .start = 0, .end = samples.len };
    }
    const total = totalThreads(self);
    const workers: u32 = @intCast(@max(@as(usize, 1), @min(ranges.len, total)));
    const results = try alloc.alloc(TimedPiece, ranges.len);
    const errs = try alloc.alloc(?LoadError, ranges.len);
    const arenas = try alloc.alloc(*std.heap.ArenaAllocator, ranges.len);
    for (0..ranges.len) |i| {
        const ap = try alloc.create(std.heap.ArenaAllocator);
        ap.* = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        arenas[i] = ap;
        results[i] = .{};
        errs[i] = null;
    }
    defer for (arenas) |ap| ap.deinit();
    var ctx = TimedCtx{
        .eng = self,
        .samples = samples,
        .ranges = ranges,
        .lang = lang,
        .inner_threads = @max(1, total / workers),
        .want_words = want_words,
        .sample_rate = srate,
        .results = results,
        .errs = errs,
        .arenas = arenas,
    };
    pool.parRows(TimedCtx, &ctx, ranges.len, workers, TimedCtx.run);
    for (errs) |e| if (e) |err| return err;

    var text: std.ArrayList(u8) = .empty;
    var segs: std.ArrayList(wa.Segment) = .empty;
    var chunk_words = try alloc.alloc([]const wa.Word, ranges.len);
    for (results, ranges, 0..) |piece, r, i| {
        const t = std.mem.trim(u8, piece.text, " \t\r\n");
        chunk_words[i] = piece.words;
        if (t.len == 0) continue;
        if (text.items.len > 0 and needsAsciiJoinSpace(text.items, t)) try text.append(result_alloc, ' ');
        try text.appendSlice(result_alloc, t);
        var s0 = @as(f32, @floatFromInt(r.start)) / @as(f32, @floatFromInt(srate));
        var s1 = @as(f32, @floatFromInt(r.end)) / @as(f32, @floatFromInt(srate));
        if (piece.words.len > 0) {
            s0 = piece.words[0].start;
            s1 = piece.words[piece.words.len - 1].end;
        }
        try segs.append(result_alloc, .{ .text = try result_alloc.dupe(u8, t), .start = s0, .end = s1 });
    }
    const merged = try wa.concatWords(alloc, chunk_words);
    const out_words = try result_alloc.alloc(wa.Word, merged.len);
    for (merged, 0..) |w, i| out_words[i] = .{ .text = try result_alloc.dupe(u8, w.text), .start = w.start, .end = w.end };
    return .{
        .text = try text.toOwnedSlice(result_alloc),
        .segments = try segs.toOwnedSlice(result_alloc),
        .words = out_words,
    };
}

const Range = struct { start: usize, end: usize };

fn splitSegments(alloc: std.mem.Allocator, samples: []const f32, max_len: usize, search_span: usize, min_tail: usize) ![]Range {
    var ranges: std.ArrayList(Range) = .empty;
    defer ranges.deinit(alloc);
    var start: usize = 0;
    while (start < samples.len) {
        var end = @min(start + max_len, samples.len);
        if (end < samples.len) {
            // Do not leave a final piece shorter than `min_tail`: move the
            // cut early enough that the remainder can stand on its own.
            if (min_tail != 0 and samples.len - end < min_tail and samples.len > min_tail) {
                const latest_allowed = samples.len - min_tail;
                if (latest_allowed > start) end = @min(end, latest_allowed);
            }
            const search_start = @max(start + 1, end -| search_span);
            var best = end;
            var best_rms: f32 = std.math.inf(f32);
            var pos = search_start;
            while (pos + 1600 <= end) : (pos += 1600) {
                var ss: f32 = 0;
                for (samples[pos .. pos + 1600]) |v| ss += v * v;
                const rms = @sqrt(ss / 1600.0);
                if (rms < best_rms) {
                    best_rms = rms;
                    best = pos;
                }
            }
            end = @max(best, start + 1);
        }
        try ranges.append(alloc, .{ .start = start, .end = end });
        start = end;
    }
    return ranges.toOwnedSlice(alloc);
}

const ChunkCtx = struct {
    eng: *Engine,
    samples: []const f32,
    ranges: []const Range,
    lang: []const u8,
    inner_threads: u32,
    results: [][]const u8,
    errs: []?LoadError,
    arenas: []*std.heap.ArenaAllocator,

    fn run(ctx: *ChunkCtx, idx: usize) void {
        const arena_ptr = ctx.arenas[idx];
        const piece = transcribeSegment(ctx.eng, arena_ptr.allocator(), ctx.samples[ctx.ranges[idx].start..ctx.ranges[idx].end], ctx.lang, arena_ptr.allocator(), ctx.inner_threads) catch |e| {
            ctx.errs[idx] = e;
            ctx.results[idx] = "";
            return;
        };
        ctx.results[idx] = piece;
        ctx.errs[idx] = null;
    }
};

fn totalThreads(self: *Engine) u32 {
    if (self.options.threads != 0) return self.options.threads;
    if (comptime @import("builtin").cpu.arch == .wasm32) return 1;
    return @intCast(@max(pool.defaultThreads(), 1));
}

fn transcribeChunksParallel(self: *Engine, alloc: std.mem.Allocator, result_alloc: std.mem.Allocator, samples: []const f32, ranges: []const Range, lang: []const u8) ![]const u8 {
    const total = totalThreads(self);
    const workers_u: u32 = @intCast(@min(ranges.len, total));
    const inner: u32 = @max(1, total / @max(workers_u, 1));
    const results = try alloc.alloc([]const u8, ranges.len);
    const errs = try alloc.alloc(?LoadError, ranges.len);
    const arenas = try alloc.alloc(*std.heap.ArenaAllocator, ranges.len);
    for (0..ranges.len) |i| {
        const ap = try alloc.create(std.heap.ArenaAllocator);
        ap.* = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        arenas[i] = ap;
        results[i] = "";
        errs[i] = null;
    }
    defer {
        for (arenas) |ap| {
            ap.deinit();
            alloc.destroy(ap);
        }
    }
    var ctx = ChunkCtx{
        .eng = self,
        .samples = samples,
        .ranges = ranges,
        .lang = lang,
        .inner_threads = inner,
        .results = results,
        .errs = errs,
        .arenas = arenas,
    };
    pool.parRows(ChunkCtx, &ctx, ranges.len, workers_u, ChunkCtx.run);
    for (errs) |e| {
        if (e) |err| return err;
    }
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(alloc);
    for (results) |piece| {
        const t = std.mem.trim(u8, piece, " \t\r\n");
        if (t.len == 0) continue;
        if (out.items.len > 0 and needsAsciiJoinSpace(out.items, t)) try out.append(alloc, ' ');
        try out.appendSlice(alloc, t);
    }
    return try trimText(result_alloc, out.items);
}


fn isCjkByteSequenceEnd(text: []const u8) bool {
    if (text.len < 3) return false;
    const b0 = text[text.len - 3];
    return b0 >= 0xE3 and b0 <= 0xE9;
}

fn isCjkByteSequenceStart(text: []const u8) bool {
    if (text.len < 3) return false;
    const b0 = text[0];
    return b0 >= 0xE3 and b0 <= 0xE9;
}

fn needsAsciiJoinSpace(left: []const u8, right: []const u8) bool {
    return !isCjkByteSequenceEnd(left) and !isCjkByteSequenceStart(right);
}

fn transcribeSegment(self: *Engine, alloc: std.mem.Allocator, samples: []const f32, lang: []const u8, result_alloc: std.mem.Allocator, inner_threads: u32) ![]const u8 {
    // Encode/decode scratch goes through the tokenizer's allocator, which
    // the engine wires to the load-time arena. Parallel chunk workers share
    // one engine but must never allocate from one unsynchronized arena, so
    // every segment tokenizes through a copy rebound to this chunk's arena.
    // The vocab/merge tables are immutable after load, so sharing them
    // read-only across workers is safe.
    var tok = self.tokenizer;
    tok.alloc = alloc;
    var params = decodeParamsFor(self, alloc, &tok);
    if (inner_threads != 0) params.threads = inner_threads;
    if (self.config.family == .moonshine) {
        const m = &(self.moonshine_model orelse return error.UnsupportedFormat);
        const ids = try moonshine.transcribe(m, alloc, samples, params);
        const text = try decodeSkippingSpecials(alloc, &tok, ids);
        return try trimText(result_alloc, text);
    }
    if (self.config.family == .omniasr_ctc) {
        const m = &(self.omniasr_model orelse return error.UnsupportedFormat);
        const ids = try omniasr.transcribe(m, alloc, samples, params.threads);
        const text = try decodeSkippingSpecials(alloc, &tok, ids);
        return try trimText(result_alloc, text);
    }
    if (self.config.family == .zipformer) {
        const m = &(self.zipformer_model orelse return error.UnsupportedFormat);
        const ids = try zipformer.transcribe(m, alloc, samples, params);
        const text = try decodeSkippingSpecials(alloc, &tok, ids);
        return try trimText(result_alloc, text);
    }
    if (self.config.family == .xasr_onnx) {
        const m = &(self.xasr_onnx_model orelse return error.UnsupportedFormat);
        const ids = try m.transcribe(alloc, samples, &tok, params);
        const text = try decodeSkippingSpecials(alloc, &tok, ids);
        return try trimText(result_alloc, text);
    }
    const p = melParamsFor(self);
    const mel = try melmod.computeLogMel(alloc, samples, p);
    var ids: []const u32 = &.{};
    switch (self.config.family) {
        .omniasr_ctc => return error.UnsupportedFormat, // handled by the waveform branch above
        .whisper => {
            const m = &(self.whisper_model orelse return error.UnsupportedFormat);
            ids = try whisper.transcribe(m, alloc, mel, &tok, lang, params);
            const text = try decodeSkippingSpecials(alloc, &tok, ids);
            return try trimText(result_alloc, text);
        },
        .cohere_asr_v2 => {
            const m = &(self.cohere_model orelse return error.UnsupportedFormat);
            ids = try cohere.transcribe(m, alloc, mel, &tok, lang, params);
            const text = try decodeSkippingSpecials(alloc, &tok, ids);
            var cleaned: std.ArrayList(u8) = .empty;
            defer cleaned.deinit(alloc);
            var i: usize = 0;
            while (i < text.len) {
                if (i + 2 < text.len and text[i] == 0xE2 and text[i + 1] == 0x96 and text[i + 2] == 0x81) {
                    try cleaned.append(alloc, ' ');
                    i += 3;
                } else {
                    try cleaned.append(alloc, text[i]);
                    i += 1;
                }
            }
            var trimmed = cleaned.items;
            while (trimmed.len > 0 and trimmed[0] == ' ') trimmed = trimmed[1..];
            return try trimText(result_alloc, trimmed);
        },
        .qwen3_asr => {
            const m = &(self.qwen_model orelse return error.UnsupportedFormat);
            const text = try transcribeQwen(self, alloc, m, mel, lang, params, &tok);
            return try trimText(result_alloc, text);
        },
        .nemotron_asr => {
            const m = &(self.nemotron_model orelse return error.UnsupportedFormat);
            ids = try nemotron.transcribe(m, alloc, mel, lang, params.threads, params.debug_dump);
            const text = try decodeSkippingSpecials(alloc, &tok, ids);
            return try trimText(result_alloc, text);
        },
        .parakeet_asr => {
            const m = &(self.parakeet_model orelse return error.UnsupportedFormat);
            ids = try parakeet.transcribe(m, alloc, mel, params.threads, params.debug_dump);
            const text = try decodeSkippingSpecials(alloc, &tok, ids);
            return try trimText(result_alloc, text);
        },
        .sensevoice => {
            const m = &(self.sensevoice_model orelse return error.UnsupportedFormat);
            ids = try sensevoice.transcribe(m, alloc, mel, lang, params.threads);
            const text = try decodeSkippingSpecials(alloc, &tok, ids);
            return try trimText(result_alloc, text);
        },
        .fun_asr_nano => {
            const m = &(self.fun_model orelse return error.UnsupportedFormat);
            // Hotwords act as LLM prompt context (FunASR get_prompt);
            // hotword_boost is intentionally ignored for this model.
            const text = try funasr_nano.transcribe(m, alloc, mel, &tok, lang, self.options.hotwords, params.threads);
            return try trimText(result_alloc, text);
        },
        .moonshine => return error.UnsupportedFormat,
        .zipformer => return error.UnsupportedFormat,
        .xasr_onnx => return error.UnsupportedFormat,
        .unknown => return error.UnsupportedFormat,
    }
}

fn qwenLangName(code: []const u8) []const u8 {
    const table = [_]struct { code: []const u8, name: []const u8 }{
        .{ .code = "en", .name = "English" },    .{ .code = "zh", .name = "Chinese" },
        .{ .code = "yue", .name = "Cantonese" }, .{ .code = "ar", .name = "Arabic" },
        .{ .code = "de", .name = "German" },     .{ .code = "fr", .name = "French" },
        .{ .code = "es", .name = "Spanish" },    .{ .code = "pt", .name = "Portuguese" },
        .{ .code = "id", .name = "Indonesian" }, .{ .code = "it", .name = "Italian" },
        .{ .code = "ko", .name = "Korean" },     .{ .code = "ru", .name = "Russian" },
        .{ .code = "th", .name = "Thai" },       .{ .code = "vi", .name = "Vietnamese" },
        .{ .code = "ja", .name = "Japanese" },   .{ .code = "tr", .name = "Turkish" },
        .{ .code = "hi", .name = "Hindi" },      .{ .code = "ms", .name = "Malay" },
        .{ .code = "nl", .name = "Dutch" },      .{ .code = "sv", .name = "Swedish" },
        .{ .code = "da", .name = "Danish" },     .{ .code = "fi", .name = "Finnish" },
        .{ .code = "pl", .name = "Polish" },     .{ .code = "cs", .name = "Czech" },
        .{ .code = "fil", .name = "Filipino" },  .{ .code = "fa", .name = "Persian" },
        .{ .code = "el", .name = "Greek" },      .{ .code = "ro", .name = "Romanian" },
        .{ .code = "hu", .name = "Hungarian" },  .{ .code = "mk", .name = "Macedonian" },
    };
    for (table) |row| {
        if (std.mem.eql(u8, code, row.code)) return row.name;
    }
    return code;
}

fn transcribeQwen(self: *Engine, alloc: std.mem.Allocator, m: *const qwen.QwenModel, mel: melmod.Mel, lang: []const u8, params: common.DecodeParams, tok: *tokenizer_mod.Tokenizer) ![]const u8 {
    const encode_t0 = if (params.debug_dump and params.io != null) std.Io.Clock.Timestamp.now(params.io.?, .awake).raw.nanoseconds else 0;
    const enc = try qwen.encodeAudio(m, alloc, mel, params.threads);
    if (params.debug_dump and params.io != null) {
        const encode_t1 = std.Io.Clock.Timestamp.now(params.io.?, .awake).raw.nanoseconds;
        common.dbgPrint("[timing] qwen audio encode {d:.2}ms\n", .{@as(f64, @floatFromInt(encode_t1 - encode_t0)) / 1e6});
    }
    const hidden: usize = self.config.qwen.hidden_size;
    if (enc.data.len != enc.len * hidden) return error.DimensionMismatch;
    const pad_id = try qwen.audioPadId(tok);
    var seq: std.ArrayList(u32) = .empty;
    errdefer seq.deinit(alloc);
    const pushText = struct {
        fn f(list: *std.ArrayList(u32), t: *tokenizer_mod.Tokenizer, a: std.mem.Allocator, s: []const u8) !void {
            const e = try t.encode(s);
            try list.appendSlice(a, e);
            a.free(e);
        }
    }.f;
    const pushSpecial = struct {
        fn f(list: *std.ArrayList(u32), t: *tokenizer_mod.Tokenizer, a: std.mem.Allocator, name: []const u8) !void {
            if (t.findSpecialOpt(name)) |id| try list.append(a, id);
        }
    }.f;
    try pushSpecial(&seq, tok, alloc, "<|im_start|>");
    try pushText(&seq, tok, alloc, "system\n");
    try pushSpecial(&seq, tok, alloc, "<|im_end|>");
    try pushText(&seq, tok, alloc, "\n");
    try pushSpecial(&seq, tok, alloc, "<|im_start|>");
    try pushText(&seq, tok, alloc, "user\n");
    try pushSpecial(&seq, tok, alloc, "<|audio_start|>");
    var pi: usize = 0;
    while (pi < enc.len) : (pi += 1) try seq.append(alloc, pad_id);
    try pushSpecial(&seq, tok, alloc, "<|audio_end|>");
    try pushSpecial(&seq, tok, alloc, "<|im_end|>");
    try pushText(&seq, tok, alloc, "\n");
    try pushSpecial(&seq, tok, alloc, "<|im_start|>");
    try pushText(&seq, tok, alloc, "assistant\n");
    if (!std.mem.eql(u8, lang, "auto") and lang.len > 0) {
        var lang_buf: [256]u8 = undefined;
        const prefill = std.fmt.bufPrint(&lang_buf, "language {s}", .{qwenLangName(lang)}) catch return error.InvalidConfig;
        try pushText(&seq, tok, alloc, prefill);
        if (tok.findSpecialOpt("<asr_text>")) |aid| {
            try seq.append(alloc, aid);
        } else {
            try pushText(&seq, tok, alloc, "<asr_text>");
        }
    }
    const max_pos: usize = seq.items.len + params.max_new_tokens + 16;
    var stt = try qwen.newState(alloc, self.config.qwen, max_pos);
    defer qwen.releaseState(&stt);
    const vocab: usize = if (self.config.qwen.vocab_size != 0) self.config.qwen.vocab_size else m.embed.dim(0);
    const logits = try alloc.alloc(f32, vocab);
    const xmat = try alloc.alloc(f32, seq.items.len * hidden);
    var audio_idx: usize = 0;
    for (seq.items, 0..) |tid, si| {
        const row = xmat[si * hidden ..][0..hidden];
        if (tid == pad_id and audio_idx < enc.len) {
            @memcpy(row, enc.data[audio_idx * hidden ..][0..hidden]);
            audio_idx += 1;
        } else {
            dispatch.copyRow(row, m.embed, tid);
        }
    }
    const nowNs = struct {
        fn f(io: std.Io) i128 {
            return std.Io.Clock.Timestamp.now(io, .awake).raw.nanoseconds;
        }
    }.f;
    var t_prev: i128 = 0;
    if (params.debug_dump and params.io != null) t_prev = nowNs(params.io.?);
    try qwen.llmPrefill(m, alloc, &stt, xmat, params.threads);
    qwen.syncGpuCacheAfterPrefill(&stt, self.config.qwen);
    if (params.debug_dump and params.io != null) {
        const tn = nowNs(params.io.?);
        common.dbgPrint("[timing] qwen prefill {d:.2}ms\n", .{@as(f64, @floatFromInt(tn - t_prev)) / 1e6});
        t_prev = tn;
    }
    {
        const eps: f32 = @floatCast(self.config.qwen.rms_eps);
        const hlast = try alloc.alloc(f32, hidden);
        dispatch.rmsNorm(hlast, xmat[(seq.items.len - 1) * hidden ..][0..hidden], m.llm_final_w, eps);
        dispatch.matVec(m.lm_head orelse m.embed, hlast, null, logits, params.threads);
    }
    var history: std.ArrayList(u32) = .empty;
    errdefer history.deinit(alloc);
    try history.appendSlice(alloc, seq.items);
    var out_ids: std.ArrayList(u32) = .empty;
    errdefer out_ids.deinit(alloc);
    // Sized by the model's hidden dim (1024 for Qwen3-ASR-0.6B, 2048 for
    // the 1.7B): one reused embedding row per decode step.
    const xbuf = try alloc.alloc(f32, hidden);
    var step: u32 = 0;
    while (step < params.max_new_tokens) : (step += 1) {
        common.applySuppress(logits, params, step == 0);
        common.applyNoRepeatNgram(logits, history.items, params.no_repeat_ngram);
        const next = common.argmaxPenalty(logits, history.items, params.repetition_penalty);
        if (common.isEos(params.eos_ids, next)) break;
        try out_ids.append(alloc, next);
        try history.append(alloc, next);
        if (common.isDegenerateLoop(history.items)) break;
        dispatch.copyRow(xbuf, m.embed, next);
        try qwen.llmStep(m, alloc, &stt, xbuf, logits, params.threads);
        if (params.debug_dump and params.io != null and step < 8) {
            const tn = nowNs(params.io.?);
            common.dbgPrint("[timing] qwen step{d} {d:.2}ms\n", .{ step, @as(f64, @floatFromInt(tn - t_prev)) / 1e6 });
            t_prev = tn;
        }
    }
    const full = try tok.decode(out_ids.items);
    if (std.mem.indexOf(u8, full, "<asr_text>")) |idx| {
        var after = full[idx + "<asr_text>".len ..];
        if (std.mem.indexOf(u8, after, "<|im_end|>")) |eidx| after = after[0..eidx];
        return try alloc.dupe(u8, after);
    }
    return full;
}

pub fn verifyZpackPath(io: std.Io, alloc: std.mem.Allocator, path: []const u8) LoadError!bool {
    var mapped_file = tryMapFile(io, alloc, path) orelse return error.InvalidHeader;
    defer mapped_file.deinit(alloc);
    var table = st.TensorTable.init(alloc);
    defer table.deinit();
    const parsed = try zpack.parseIntoTable(alloc, mapped_file.bytes, &table);
    return zpack.verifyPayloads(&parsed);
}

pub fn inspectPath(io: std.Io, alloc: std.mem.Allocator, path: []const u8, out: *std.Io.Writer, verify_checksums: bool) !void {
    if (std.mem.endsWith(u8, path, ".zpack")) {
        var mapped_file = tryMapFile(io, alloc, path) orelse return error.InvalidHeader;
        defer mapped_file.deinit(alloc);
        const bytes = mapped_file.bytes;
        var table = st.TensorTable.init(alloc);
        defer table.deinit();
        const parsed = zpack.parseIntoTable(alloc, bytes, &table) catch |e| {
            try out.print("zpack: parse error {s}\n", .{@errorName(e)});
            return;
        };
        var payload_bytes: u64 = 0;
        var q4_bytes: u64 = 0;
        var q8_bytes: u64 = 0;
        var dense_bytes: u64 = 0;
        for (parsed.tensors) |t| {
            payload_bytes += t.bytes.len;
            switch (t.dtype) {
                .q4_0 => q4_bytes += t.bytes.len,
                .q8_0 => q8_bytes += t.bytes.len,
                else => dense_bytes += t.bytes.len,
            }
        }
        try out.print("format: zpack v{d}\n", .{zpack.version});
        try out.print("tensors: {d}\n", .{parsed.tensors.len});
        try out.print("blobs: {d}\n", .{parsed.blobs.len});
        try out.print("payload: {d} bytes (q4={d} q8={d} dense={d})\n", .{ payload_bytes, q4_bytes, q8_bytes, dense_bytes });
        if (verify_checksums) {
            try out.print("integrity: {s}\n", .{if (zpack.verifyPayloads(&parsed)) "ok" else "crc mismatch"});
        } else {
            try out.writeAll("integrity: not checked (use `zstt verify`)\n");
        }
        if (parsed.blob("config.json") != null or parsed.blob("config.yaml") != null) {
            const cfg = configFromZpack(alloc, &parsed) catch return;
            try out.print("family: {s}\n", .{@tagName(cfg.family)});
        }
        return;
    }
    if (std.mem.endsWith(u8, path, ".gguf")) {
        const bytes = try platform.readFileAlloc(io, alloc, path);
        var table = st.TensorTable.init(alloc);
        defer table.deinit();
        var parsed: gguf.Parsed = undefined;
        gguf.loadGguf(alloc, bytes, &table, &parsed) catch |e| {
            try out.print("gguf: parse error {s}\n", .{@errorName(e)});
            return;
        };
        try out.print("format: gguf v{d}\n", .{parsed.version});
        if (parsed.getMeta("general.architecture")) |a| {
            if (a.asString()) |s| try out.print("architecture: {s}\n", .{s});
        }
        try out.print("tensors: {d}\n", .{table.count()});
        return;
    }
    const cfg_path = try pathJoin(alloc, path, "config.json");
    const cfg_bytes = tryReadFile(io, alloc, cfg_path) orelse {
        const yaml_path = try pathJoin(alloc, path, "config.yaml");
        if (tryReadFile(io, alloc, yaml_path)) |yb| {
            if (std.mem.indexOf(u8, yb, "FunASRNano") != null) {
                const ycfg = try cfgmod.parseFunAsrNanoYaml(alloc, yb);
                try out.print("family: {s}\n", .{@tagName(ycfg.family)});
                try out.print("n_mels={d} lfr={d}/{d} input={d} win_length={d}\n", .{
                    ycfg.fun_asr.n_mels, ycfg.fun_asr.lfr_m, ycfg.fun_asr.lfr_n, ycfg.fun_asr.input_size, ycfg.fun_asr.win_length,
                });
                try out.print("kernels: {s}\n", .{dispatch.selectedName()});
                return;
            }
            const ycfg = try cfgmod.parseSenseVoiceYaml(alloc, yb);
            try out.print("family: {s}\n", .{@tagName(ycfg.family)});
            try out.print("input={d} output={d} blocks={d} tp_blocks={d} heads={d} linear={d} vocab={d}\n", .{
                ycfg.sensevoice.input_size, ycfg.sensevoice.output_size, ycfg.sensevoice.num_blocks, ycfg.sensevoice.tp_blocks, ycfg.sensevoice.attention_heads, ycfg.sensevoice.linear_units, ycfg.sensevoice.vocab_size,
            });
            try out.print("kernels: {s}\n", .{dispatch.selectedName()});
            return;
        }
        // Preset inference for Zipformer `.pt` dirs without config.json.
        {
            var table0 = st.TensorTable.init(alloc);
            defer table0.deinit();
            var mapped0: std.ArrayList(platform.Mapped) = .empty;
            defer {
                for (mapped0.items) |*mm| mm.deinit(alloc);
                mapped0.deinit(alloc);
            }
            loadDirWeights(io, alloc, path, &table0, &mapped0) catch {
                try out.writeAll("error: config.json not found\n");
                return;
            };
            const pcfg = inferOmniAsrCtcConfig(alloc, table0) catch inferZipformerConfig(alloc, table0) catch {
                try out.writeAll("error: config.json not found\n");
                return;
            };
            if (pcfg.family == .omniasr_ctc) {
                try out.print("family: omniasr_ctc (preset inferred)\n", .{});
                try out.print("d={d} layers={d} heads={d} vocab={d} conv_layers={d}\n", .{ pcfg.omniasr.hidden, pcfg.omniasr.layers, pcfg.omniasr.heads, pcfg.omniasr.vocab_size, pcfg.omniasr.conv_stages });
                try out.print("kernels: {s}\n", .{dispatch.selectedName()});
                return;
            }
            try out.print("family: zipformer (preset inferred)\n", .{});
            try out.print("stacks={d} dims=", .{pcfg.zipformer.num_stacks});
            for (0..pcfg.zipformer.num_stacks) |i| {
                if (i > 0) try out.writeAll(",");
                try out.print("{d}", .{pcfg.zipformer.encoder_dim[i]});
            }
            try out.print(" heads={d} vocab={d} chunk={d} left={d}\n", .{
                pcfg.zipformer.num_heads[0], pcfg.zipformer.vocab_size, pcfg.zipformer.chunk_frames, pcfg.zipformer.left_context_frames,
            });
            try out.print("kernels: {s}\n", .{dispatch.selectedName()});
            return;
        }
    };
    const cfg = try cfgmod.parseConfig(alloc, cfg_bytes);
    try out.print("family: {s}\n", .{@tagName(cfg.family)});
    switch (cfg.family) {
        .whisper => try out.print("d_model={d} enc_layers={d} dec_layers={d} heads={d}/{d} n_mels={d} vocab={d}\n", .{
            cfg.whisper.d_model,       cfg.whisper.encoder_layers, cfg.whisper.decoder_layers,
            cfg.whisper.encoder_heads, cfg.whisper.decoder_heads,  cfg.whisper.n_mels,
            cfg.whisper.vocab_size,
        }),
        .cohere_asr_v2 => try out.print("d_model={d} enc={d} dec={d} n_mels={d} vocab={d}\n", .{
            cfg.cohere.d_model, cfg.cohere.encoder_layers, cfg.cohere.decoder_layers, cfg.cohere.n_mels, cfg.cohere.vocab_size,
        }),
        .qwen3_asr => try out.print("audio_d={d} audio_layers={d} text_layers={d} hidden={d} vocab={d}\n", .{
            cfg.qwen.audio_d_model, cfg.qwen.audio_layers, cfg.qwen.text_layers, cfg.qwen.hidden_size, cfg.qwen.vocab_size,
        }),
        .nemotron_asr => try out.print("d_model={d} enc_layers={d} heads={d} dec_hidden={d} dec_layers={d} blank={d} vocab={d} prompts={d}\n", .{
            cfg.nemotron.d_model, cfg.nemotron.encoder_layers, cfg.nemotron.encoder_heads, cfg.nemotron.decoder_hidden, cfg.nemotron.decoder_layers, cfg.nemotron.blank_id, cfg.nemotron.vocab_size, cfg.nemotron.num_prompts,
        }),
        .sensevoice => try out.print("input={d} output={d} blocks={d} tp_blocks={d} heads={d} linear={d} vocab={d}\n", .{
            cfg.sensevoice.input_size, cfg.sensevoice.output_size, cfg.sensevoice.num_blocks, cfg.sensevoice.tp_blocks, cfg.sensevoice.attention_heads, cfg.sensevoice.linear_units, cfg.sensevoice.vocab_size,
        }),
        .fun_asr_nano => try out.print("n_mels={d} lfr={d}/{d} input={d} win_length={d}\n", .{
            cfg.fun_asr.n_mels, cfg.fun_asr.lfr_m, cfg.fun_asr.lfr_n, cfg.fun_asr.input_size, cfg.fun_asr.win_length,
        }),
        .omniasr_ctc => try out.print("hidden={d} enc_layers={d} heads={d} ff={d} conv_stages={d} blank={d} vocab={d}\n", .{
            cfg.omniasr.hidden, cfg.omniasr.layers, cfg.omniasr.heads, cfg.omniasr.intermediate, cfg.omniasr.conv_stages, cfg.omniasr.blank_id, cfg.omniasr.vocab_size,
        }),
        .parakeet_asr => try out.print("d_model={d} enc_layers={d} heads={d} dec_hidden={d} dec_layers={d} blank={d} vocab={d} durations={d}\n", .{
            cfg.parakeet.d_model, cfg.parakeet.encoder_layers, cfg.parakeet.encoder_heads, cfg.parakeet.decoder_hidden, cfg.parakeet.decoder_layers, cfg.parakeet.blank_id, cfg.parakeet.vocab_size, cfg.parakeet.durations_len,
        }),
        .moonshine => try out.print("d_model={d} enc_layers={d} dec_layers={d} heads={d}/{d} ff={d} vocab={d}\n", .{
            cfg.moonshine.d_model, cfg.moonshine.encoder_layers, cfg.moonshine.decoder_layers, cfg.moonshine.encoder_heads, cfg.moonshine.decoder_heads, cfg.moonshine.intermediate, cfg.moonshine.vocab_size,
        }),
        .zipformer => try out.print("stacks={d} dims={d},{d},{d},{d},{d},{d} heads={d} vocab={d} chunk={d} left={d}\n", .{
            cfg.zipformer.num_stacks,
            cfg.zipformer.encoder_dim[0],
            cfg.zipformer.encoder_dim[1],
            cfg.zipformer.encoder_dim[2],
            cfg.zipformer.encoder_dim[3],
            cfg.zipformer.encoder_dim[4],
            cfg.zipformer.encoder_dim[5],
            cfg.zipformer.num_heads[0],
            cfg.zipformer.vocab_size,
            cfg.zipformer.chunk_frames,
            cfg.zipformer.left_context_frames,
        }),
        .xasr_onnx => try out.print("onnx {s} chunk={d} left={d} vocab={d} context={d}\n", .{
            if (cfg.xasr_onnx.is_ctc) "ctc" else "transducer",
            cfg.xasr_onnx.chunk_frames,
            cfg.xasr_onnx.left_context_frames,
            cfg.xasr_onnx.vocab_size,
            cfg.xasr_onnx.context_size,
        }),
        .unknown => {},
    }
    try out.print("kernels: {s}\n", .{dispatch.selectedName()});
}

fn appendIdListStr(alloc: std.mem.Allocator, list: *std.ArrayList(gguf.MetaStr), key: []const u8, ids: []const u32) LoadError!void {
    if (ids.len == 0) return;
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(alloc);
    for (ids, 0..) |id, idx| {
        if (idx > 0) buf.append(alloc, ',') catch return error.OutOfMemory;
        const tmp = std.fmt.allocPrint(alloc, "{d}", .{id}) catch return error.OutOfMemory;
        defer alloc.free(tmp);
        buf.appendSlice(alloc, tmp) catch return error.OutOfMemory;
    }
    try list.append(alloc, .{ .k = key, .v = try alloc.dupe(u8, buf.items) });
}

fn appendFloatStr(alloc: std.mem.Allocator, list: *std.ArrayList(gguf.MetaStr), key: []const u8, v: f64) LoadError!void {
    try list.append(alloc, .{ .k = key, .v = std.fmt.allocPrint(alloc, "{d}", .{v}) catch return error.OutOfMemory });
}

fn appendZpackBlobIfExists(io: std.Io, alloc: std.mem.Allocator, list: *std.ArrayList(zpack.BlobWrite), dir: []const u8, name: []const u8) LoadError!void {
    const p = try pathJoin(alloc, dir, name);
    if (tryReadFile(io, alloc, p)) |bytes| {
        if (bytes.len > 0 and name.len <= zpack.blob_name_max) {
            for (list.items) |existing| if (std.mem.eql(u8, existing.name, name)) return;
            try list.append(alloc, .{ .name = name, .bytes = bytes });
        }
    }
}

fn zpackTensorLess(_: void, a: zpack.TensorWrite, b: zpack.TensorWrite) bool {
    return std.mem.lessThan(u8, a.name, b.name);
}

pub const PackOptions = struct {
    mode: zpack.QuantMode,
    /// Glob patterns for tensors that should use q8_0 instead of q4_0.
    keep_q8: []const []const u8 = &.{},
    /// Glob patterns for tensors that should remain dense f32.  This takes
    /// precedence over keep_q8 when both match.
    keep_f32: []const []const u8 = &.{},
};

fn zpackTargetDtypeBase(v: dt.TensorView, mode: zpack.QuantMode) dt.DType {
    switch (mode) {
        .q8_0, .q4_0 => {
            if (v.ndim == 2 and v.dim(1) % 32 == 0) return mode.targetDtype();
            // Unlike the GGUF exporter, do not inflate small fp16/bf16
            // tensors to f32.  Keeping their source width preserves accuracy
            // and avoids needlessly growing norms, biases and frontend tables.
            if (v.dtype == .f16 or v.dtype == .bf16) return v.dtype;
            return .f32;
        },
        else => return mode.targetDtype(),
    }
}

fn zpackTargetDtype(name: []const u8, v: dt.TensorView, options: PackOptions) dt.DType {
    const base = zpackTargetDtypeBase(v, options.mode);
    if (base != .q4_0 and base != .q8_0) return base;
    if (zpack.matchesAnyGlob(options.keep_f32, name)) return .f32;
    if (base == .q4_0 and zpack.matchesAnyGlob(options.keep_q8, name)) return .q8_0;
    return base;
}

fn appendOnnxExtractedTensor(
    alloc: std.mem.Allocator,
    tensors: *std.ArrayList(zpack.TensorWrite),
    extracted_names: *std.ArrayList([]const u8),
    component: []const u8,
    tp: onnx.TensorProto,
    options: PackOptions,
) LoadError!void {
    if (tp.dtype != 1 or tp.dims.len == 0 or tp.dims.len > zpack.max_ndim) return;
    const raw = tp.raw orelse return;
    if (raw.len < 4096) return;
    var n: usize = 1;
    var shape4: [4]usize = .{ 0, 0, 0, 0 };
    for (tp.dims, 0..) |d, i| {
        if (d == 0) return;
        const product = @mulWithOverflow(n, d);
        if (product[1] != 0) return error.ShapeOverflow;
        n = product[0];
        shape4[i] = d;
    }
    const bytes_need = @mulWithOverflow(n, @as(usize, 4));
    if (bytes_need[1] != 0) return error.ShapeOverflow;
    if (raw.len != bytes_need[0]) return error.InvalidHeader;
    const full_name = std.fmt.allocPrint(alloc, "xasr/{s}/{s}", .{ component, tp.name }) catch return error.OutOfMemory;
    if (full_name.len > zpack.tensor_name_max) return error.InvalidHeader;
    const shape = alloc.dupe(usize, tp.dims) catch return error.OutOfMemory;
    const view = dt.TensorView{ .bytes = raw, .dtype = .f32, .shape = shape4, .ndim = @intCast(tp.dims.len) };
    try tensors.append(alloc, .{
        .name = full_name,
        .shape = shape,
        .view = view,
        .dtype = zpackTargetDtype(full_name, view, options),
    });
    try extracted_names.append(alloc, tp.name);
}

fn packXasrOnnxPart(
    alloc: std.mem.Allocator,
    tensors: *std.ArrayList(zpack.TensorWrite),
    blobs: *std.ArrayList(zpack.BlobWrite),
    component: []const u8,
    file: NamedOnnxFile,
    options: PackOptions,
) LoadError!void {
    const graph = try onnx.parse(alloc, file.mapped.bytes);
    var extracted: std.ArrayList([]const u8) = .empty;
    for (graph.initializers) |tp| {
        try appendOnnxExtractedTensor(alloc, tensors, &extracted, component, tp, options);
    }
    const slim = try onnxpack.slimModel(alloc, file.mapped.bytes, extracted.items);
    // Conversion-time validation: the slimmed protobuf must still expose the
    // same executable graph structure to the existing ONNX parser.
    const slim_graph = try onnx.parse(alloc, slim);
    if (slim_graph.nodes.len != graph.nodes.len or slim_graph.initializers.len != graph.initializers.len or
        slim_graph.inputs.len != graph.inputs.len or slim_graph.outputs.len != graph.outputs.len) return error.InvalidHeader;
    try blobs.append(alloc, .{ .name = file.name, .bytes = slim });
}

fn appendXasrConfigBlobs(io: std.Io, alloc: std.mem.Allocator, blobs: *std.ArrayList(zpack.BlobWrite), in_dir: []const u8) LoadError!void {
    const names = [_][]const u8{
        "config.json",
        "generation_config.json",
        "preprocessor_config.json",
        "processor_config.json",
        "configuration.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "tokens.txt",
    };
    for (names) |name| try appendZpackBlobIfExists(io, alloc, blobs, in_dir, name);
}

fn packXasrOnnx(io: std.Io, alloc: std.mem.Allocator, in_dir: []const u8, out_path: []const u8, options: PackOptions, cfg: cfgmod.ModelConfig) LoadError!void {
    var mapped: std.ArrayList(platform.Mapped) = .empty;
    defer {
        for (mapped.items) |*mm| mm.deinit(alloc);
        mapped.deinit(alloc);
    }
    var tensors: std.ArrayList(zpack.TensorWrite) = .empty;
    var blobs: std.ArrayList(zpack.BlobWrite) = .empty;

    if (cfg.xasr_onnx.is_ctc) {
        const model = (try findOnnxFileNamed(io, alloc, in_dir, &.{"model.onnx"})) orelse return error.InvalidHeader;
        try mapped.append(alloc, model.mapped);
        try packXasrOnnxPart(alloc, &tensors, &blobs, "model", model, options);
    } else {
        const enc = (try findOnnxFileNamed(io, alloc, in_dir, &.{ "encoder.onnx", "encoder-160ms.onnx" })) orelse return error.InvalidHeader;
        const dec = (try findOnnxFileNamed(io, alloc, in_dir, &.{ "decoder.onnx", "decoder-160ms.onnx" })) orelse return error.InvalidHeader;
        const join = (try findOnnxFileNamed(io, alloc, in_dir, &.{ "joiner.onnx", "joiner-160ms.onnx" })) orelse return error.InvalidHeader;
        try mapped.append(alloc, enc.mapped);
        try mapped.append(alloc, dec.mapped);
        try mapped.append(alloc, join.mapped);
        try packXasrOnnxPart(alloc, &tensors, &blobs, "encoder", enc, options);
        try packXasrOnnxPart(alloc, &tensors, &blobs, "decoder", dec, options);
        try packXasrOnnxPart(alloc, &tensors, &blobs, "joiner", join, options);
    }
    std.mem.sort(zpack.TensorWrite, tensors.items, {}, zpackTensorLess);
    try appendXasrConfigBlobs(io, alloc, &blobs, in_dir);
    const scratch = try std.heap.page_allocator.alloc(f32, 65536);
    defer std.heap.page_allocator.free(scratch);
    try zpack.writeFile(io, alloc, out_path, tensors.items, blobs.items, scratch);
}

/// Export a supported tensor-model directory as a `.zpack` single-file
/// artifact.  This is deliberately separate from GGUF export: the container is
/// simpler, stores original config/tokenizer files as verifiable blobs, and
/// defaults to q4_0/q8_0 payloads that remain directly mmap-able at runtime.
pub fn packPath(io: std.Io, alloc: std.mem.Allocator, in_dir: []const u8, out_path: []const u8, mode: zpack.QuantMode) LoadError!void {
    return packPathWithOptions(io, alloc, in_dir, out_path, .{ .mode = mode });
}

/// Export with optional tensor-name precision overrides.  Override patterns
/// use the small `*`/`?` glob language implemented by `zpack.globMatch` and
/// are matched against complete tensor names.
pub fn packPathWithOptions(io: std.Io, _: std.mem.Allocator, in_dir: []const u8, out_path: []const u8, options: PackOptions) LoadError!void {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const aalloc = arena.allocator();

    const cfg_path = try pathJoin(aalloc, in_dir, "config.json");
    var cfg_bytes = tryReadFile(io, aalloc, cfg_path);
    var native_sensevoice = false;
    var native_funasr = false;
    if (cfg_bytes == null) {
        const yaml_path = try pathJoin(aalloc, in_dir, "config.yaml");
        if (tryReadFile(io, aalloc, yaml_path)) |yb| {
            cfg_bytes = yb;
            if (std.mem.indexOf(u8, yb, "FunASRNano") != null) {
                native_funasr = true;
            } else {
                native_sensevoice = true;
            }
        }
    }
    var cfg_opt: ?cfgmod.ModelConfig = null;
    if (cfg_bytes) |cb| {
        cfg_opt = if (native_funasr)
            try cfgmod.parseFunAsrNanoYaml(aalloc, cb)
        else if (native_sensevoice)
            try cfgmod.parseSenseVoiceYaml(aalloc, cb)
        else
            try cfgmod.parseConfig(aalloc, cb);
    }

    if (cfg_opt) |cfg0| {
        if (cfg0.family == .xasr_onnx) return packXasrOnnx(io, aalloc, in_dir, out_path, options, cfg0);
    }

    var table = st.TensorTable.init(aalloc);
    defer table.deinit();
    var mapped: std.ArrayList(platform.Mapped) = .empty;
    defer {
        for (mapped.items) |*mm| mm.deinit(aalloc);
        mapped.deinit(aalloc);
    }
    if (native_sensevoice or native_funasr) {
        const pt_path = try pathJoin(aalloc, in_dir, "model.pt");
        const pt_map = tryMapFile(io, aalloc, pt_path) orelse return error.InvalidHeader;
        try mapped.append(aalloc, pt_map);
        try torchzip.loadTorchZip(aalloc, mapped.items[mapped.items.len - 1].bytes, &table);
    } else {
        try loadDirWeights(io, aalloc, in_dir, &table, &mapped);
    }
    var tensors: std.ArrayList(zpack.TensorWrite) = .empty;
    var it = table.map.iterator();
    while (it.next()) |e| {
        var v = e.value_ptr.*;
        const shape = if (v.ndim == 0)
            try aalloc.dupe(usize, &.{1})
        else
            try aalloc.dupe(usize, v.shape[0..v.ndim]);
        if (v.ndim == 0) {
            v.shape = .{ 1, 0, 0, 0 };
            v.ndim = 1;
        }
        try tensors.append(aalloc, .{
            .name = e.key_ptr.*,
            .shape = shape,
            .view = v,
            .dtype = zpackTargetDtype(e.key_ptr.*, v, options),
        });
    }
    std.mem.sort(zpack.TensorWrite, tensors.items, {}, zpackTensorLess);

    var blobs: std.ArrayList(zpack.BlobWrite) = .empty;
    const blob_names = [_][]const u8{
        "config.json",
        "config.yaml",
        "generation_config.json",
        "preprocessor_config.json",
        "processor_config.json",
        "configuration.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "tokens.txt",
        "chn_jpn_yue_eng_ko_spectok.bpe.model",
        "sensevoice.bpe.model",
        "tokens.bpe.model",
        "Qwen3-0.6B/tokenizer.json",
        "Qwen3-0.6B/tokenizer_config.json",
    };
    for (blob_names) |name| try appendZpackBlobIfExists(io, aalloc, &blobs, in_dir, name);
    // Native SenseVoice packages may name their SentencePiece model through
    // configuration.json rather than using one of the conventional filenames.
    // Mirror the directory loader's discovery rule so the single file remains
    // self-contained for those packages too.
    const configuration_path = try pathJoin(aalloc, in_dir, "configuration.json");
    if (tryReadFile(io, aalloc, configuration_path)) |conf| {
        if (std.mem.indexOf(u8, conf, ".bpe.model")) |end| {
            var start = end;
            while (start > 0) {
                const c = conf[start - 1];
                if (std.ascii.isAlphanumeric(c) or c == '_' or c == '-' or c == '.') {
                    start -= 1;
                } else break;
            }
            const sp_name = conf[start .. end + ".bpe.model".len];
            try appendZpackBlobIfExists(io, aalloc, &blobs, in_dir, sp_name);
        }
    }

    const scratch = try std.heap.page_allocator.alloc(f32, 65536);
    defer std.heap.page_allocator.free(scratch);
    try zpack.writeFile(io, aalloc, out_path, tensors.items, blobs.items, scratch);
}

pub fn quantizePath(io: std.Io, _: std.mem.Allocator, in_dir: []const u8, out_path: []const u8, quantize_q8: bool) LoadError!void {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const aalloc = arena.allocator();
    const cfg_path = try pathJoin(aalloc, in_dir, "config.json");
    var cfg_bytes = tryReadFile(io, aalloc, cfg_path);
    var native_sensevoice = false;
    var native_funasr = false;
    var preset_cfg: ?cfgmod.ModelConfig = null;
    if (cfg_bytes == null) {
        const yaml_path = try pathJoin(aalloc, in_dir, "config.yaml");
        if (tryReadFile(io, aalloc, yaml_path)) |yb| {
            cfg_bytes = yb;
            if (std.mem.indexOf(u8, yb, "FunASRNano") != null) {
                native_funasr = true;
            } else {
                native_sensevoice = true;
            }
        } else {
            // Preset inference for Zipformer `.pt` dirs without config.json.
            var ttable = st.TensorTable.init(aalloc);
            defer ttable.deinit();
            var tmapped: std.ArrayList(platform.Mapped) = .empty;
            defer {
                for (tmapped.items) |*mm| mm.deinit(aalloc);
                tmapped.deinit(aalloc);
            }
            try loadDirWeights(io, aalloc, in_dir, &ttable, &tmapped);
            preset_cfg = inferZipformerConfig(aalloc, ttable) catch return error.InvalidHeader;
        }
    }
    var cfg = if (preset_cfg) |pc|
        pc
    else if (native_funasr)
        try cfgmod.parseFunAsrNanoYaml(aalloc, cfg_bytes.?)
    else if (native_sensevoice)
        try cfgmod.parseSenseVoiceYaml(aalloc, cfg_bytes.?)
    else
        try cfgmod.parseConfig(aalloc, cfg_bytes.?);
    if (cfg.family == .nemotron_asr) {
        const proc_path = try pathJoin(aalloc, in_dir, "processor_config.json");
        if (tryReadFile(io, aalloc, proc_path)) |pb| {
            if (cfgmod.parsePromptDictionary(aalloc, pb)) |dict| cfg.nemotron.prompt_dict = dict else |_| {}
        }
    }
    const gen_path = try pathJoin(aalloc, in_dir, "generation_config.json");
    if (tryReadFile(io, aalloc, gen_path)) |gb| {
        if (cfgmod.parseGenerationLists(aalloc, gb)) |gl| {
            applyGenerationLists(&cfg, gl);
        } else |_| {}
    }
    var table = st.TensorTable.init(aalloc);
    var mapped: std.ArrayList(platform.Mapped) = .empty;
    defer {
        for (mapped.items) |*mm| mm.deinit(aalloc);
        mapped.deinit(aalloc);
    }
    var native_pt_path: ?[]const u8 = null;
    if (native_sensevoice or native_funasr) {
        const pt_path = try pathJoin(aalloc, in_dir, "model.pt");
        native_pt_path = pt_path;
        const pt_map = tryMapFile(io, aalloc, pt_path) orelse return error.InvalidHeader;
        try mapped.append(aalloc, pt_map);
        try torchzip.loadTorchZip(aalloc, mapped.items[mapped.items.len - 1].bytes, &table);
        if (native_sensevoice and cfg.sensevoice.vocab_size == 0) {
            if (try loadSentencePieceForDir(io, aalloc, in_dir)) |tok0| {
                cfg.sensevoice.vocab_size = @intCast(tok0.vocabSize());
            }
        }
    } else {
        try loadDirWeights(io, aalloc, in_dir, &table, &mapped);
    }
    // Positional-read source for tensor payloads. The table views point
    // into mmap'd weight files; reading payload chunks through those
    // views faults every source page into the process RSS (on macOS
    // `ru_maxrss` counts the clean file pages and no madvise advice
    // drops them, measured). Re-reading each chunk with pread into a
    // bounded buffer keeps source bytes in the kernel page cache
    // instead, so export RSS stays at the anonymous working set.
    // `source_paths` mirrors `loadDirWeights` discovery (same order as
    // `mapped` was built) and is verified per file (size + leading
    // bytes) before use; on any mismatch the export falls back to
    // reading through the mmap views, which is always correct.
    const SourceDiscovery = struct {
        fn canOpen(io_: std.Io, path: []const u8) bool {
            const f = std.Io.Dir.cwd().openFile(io_, path, .{}) catch return false;
            f.close(io_);
            return true;
        }
        fn discover(io_: std.Io, alloc: std.mem.Allocator, in_dir_: []const u8) ?[][]const u8 {
            const index_path = pathJoin(alloc, in_dir_, "model.safetensors.index.json") catch return null;
            if (tryReadFile(io_, alloc, index_path)) |index_bytes| {
                var weight_map = st.parseIndexWeightMap(alloc, index_bytes) catch return null;
                defer weight_map.deinit();
                var seen = std.StringHashMap(void).init(alloc);
                defer seen.deinit();
                var paths: std.ArrayList([]const u8) = .empty;
                var wit = weight_map.valueIterator();
                while (wit.next()) |fname| {
                    if (seen.contains(fname.*)) continue;
                    seen.put(fname.*, {}) catch return null;
                    const shard_path = pathJoin(alloc, in_dir_, fname.*) catch return null;
                    paths.append(alloc, shard_path) catch return null;
                }
                return paths.toOwnedSlice(alloc) catch return null;
            }
            const single = pathJoin(alloc, in_dir_, "model.safetensors") catch return null;
            if (canOpen(io_, single)) {
                const one = alloc.alloc([]const u8, 1) catch return null;
                one[0] = single;
                return one;
            }
            for ([_][]const u8{ "pretrained.pt", "model.pt" }) |fname| {
                const cand = pathJoin(alloc, in_dir_, fname) catch return null;
                if (canOpen(io_, cand)) {
                    const one = alloc.alloc([]const u8, 1) catch return null;
                    one[0] = cand;
                    return one;
                }
            }
            return null;
        }
    };
    const SourcedReader = struct {
        io: std.Io,
        files: []const std.Io.File,
        mapped_items: []const platform.Mapped,

        const Loc = struct { file_idx: usize, base_offset: usize };
        const RawChunk = struct { got: usize, raw_len: usize };

        fn locate(self: @This(), view: dt.TensorView) ?Loc {
            if (view.bytes.len == 0 or self.files.len != self.mapped_items.len) return null;
            const start = @intFromPtr(view.bytes.ptr);
            const end = start +| view.bytes.len;
            if (end < start) return null;
            for (self.mapped_items, 0..) |m, idx| {
                const base = @intFromPtr(m.bytes.ptr);
                const limit = base + m.bytes.len;
                if (start >= base and end <= limit) {
                    return .{ .file_idx = idx, .base_offset = start - base };
                }
            }
            return null;
        }

        fn readRaw(self: @This(), loc: Loc, view: dt.TensorView, start_elem: usize, want: usize, raw: []u8) LoadError!RawChunk {
            const total = try view.numel();
            if (start_elem >= total) return .{ .got = 0, .raw_len = 0 };
            const got = @min(want, total - start_elem);
            const raw_len: usize = blk: {
                if (view.dtype.blockInfo()) |bi| {
                    if (got % bi.elems != 0 or start_elem % bi.elems != 0) return error.DimensionMismatch;
                    const r = @mulWithOverflow(got / bi.elems, bi.bytes);
                    if (r[1] != 0) return error.ShapeOverflow;
                    break :blk r[0];
                }
                const es = view.dtype.elemSize() orelse return error.UnsupportedDtype;
                const r = @mulWithOverflow(got, es);
                if (r[1] != 0) return error.ShapeOverflow;
                break :blk r[0];
            };
            if (raw_len > raw.len) return error.DimensionMismatch;
            const in_tensor: usize = blk: {
                if (view.dtype.blockInfo()) |bi| {
                    const r = @mulWithOverflow(start_elem / bi.elems, bi.bytes);
                    if (r[1] != 0) return error.ShapeOverflow;
                    break :blk r[0];
                }
                const es = view.dtype.elemSize() orelse return error.UnsupportedDtype;
                const r = @mulWithOverflow(start_elem, es);
                if (r[1] != 0) return error.ShapeOverflow;
                break :blk r[0];
            };
            const off = @addWithOverflow(loc.base_offset, in_tensor);
            if (off[1] != 0) return error.ShapeOverflow;
            _ = self.files[loc.file_idx].readPositionalAll(self.io, raw[0..raw_len], off[0]) catch return error.InvalidHeader;
            return .{ .got = got, .raw_len = raw_len };
        }

        fn fillChunk(self: @This(), view: dt.TensorView, start_elem: usize, dst: []f32, raw: []u8) LoadError!usize {
            const loc = self.locate(view) orelse return error.DimensionMismatch;
            const rc = try self.readRaw(loc, view, start_elem, dst.len, raw);
            if (rc.got == 0) return 0;
            var wv = view;
            wv.bytes = raw[0..rc.raw_len];
            wv.shape = .{ rc.got, 0, 0, 0 };
            wv.ndim = 1;
            const filled = try gguf.fillF32Chunk(wv, 0, dst[0..rc.got]);
            if (filled != rc.got) return error.DimensionMismatch;
            return rc.got;
        }
    };
    var source_files: std.ArrayList(std.Io.File) = .empty;
    defer {
        for (source_files.items) |sf| sf.close(io);
        source_files.deinit(aalloc);
    }
    var sourced_ok = false;
    {
        const source_paths: ?[][]const u8 = if (native_pt_path) |pp| blk: {
            const one = aalloc.alloc([]const u8, 1) catch break :blk null;
            one[0] = pp;
            break :blk one;
        } else SourceDiscovery.discover(io, aalloc, in_dir);
        if (source_paths) |paths| {
            if (paths.len == mapped.items.len) {
                sourced_ok = true;
                for (paths, 0..) |path, idx| {
                    const f = std.Io.Dir.cwd().openFile(io, path, .{}) catch {
                        sourced_ok = false;
                        break;
                    };
                    source_files.append(aalloc, f) catch {
                        f.close(io);
                        sourced_ok = false;
                        break;
                    };
                    const fst = f.stat(io) catch {
                        sourced_ok = false;
                        break;
                    };
                    if (fst.size != mapped.items[idx].bytes.len) {
                        sourced_ok = false;
                        break;
                    }
                    var probe: [64]u8 = undefined;
                    const pn = @min(probe.len, mapped.items[idx].bytes.len);
                    _ = f.readPositionalAll(io, probe[0..pn], 0) catch {
                        sourced_ok = false;
                        break;
                    };
                    if (!std.mem.eql(u8, probe[0..pn], mapped.items[idx].bytes[0..pn])) {
                        sourced_ok = false;
                        break;
                    }
                }
                if (sourced_ok and source_files.items.len != mapped.items.len) sourced_ok = false;
            }
        }
        if (!sourced_ok) {
            for (source_files.items) |sf| sf.close(io);
            source_files.clearRetainingCapacity();
        }
    }
    const sourced = SourcedReader{ .io = io, .files = source_files.items, .mapped_items = mapped.items };
    // Streaming export: keep only per-tensor descriptors (name, exported
    // shape, source view, quantize flag) here. Payloads are converted
    // and quantized in bounded chunks straight from the source views at
    // write time (below), so no whole-model f32 image is ever held.
    const Desc = struct {
        name: []const u8,
        shape: []const usize,
        view: dt.TensorView,
        header: gguf.HeaderEntry,
    };
    var descs: std.ArrayList(Desc) = .empty;
    defer descs.deinit(aalloc);
    var it = table.map.iterator();
    while (it.next()) |e| {
        const v = e.value_ptr.*;
        // GGUF has no 0-dim tensors: export scalars as length-1 vectors.
        const shape = if (v.ndim == 0) try aalloc.dupe(usize, &.{1}) else try aalloc.dupe(usize, v.shape[0..v.ndim]);
        const do_q = quantize_q8 and v.ndim == 2 and v.dim(1) % 32 == 0;
        const numel = try v.numel();
        try descs.append(aalloc, .{
            .name = e.key_ptr.*,
            .shape = shape,
            .view = v,
            .header = .{ .name = e.key_ptr.*, .shape = shape, .numel = numel, .quantize_q8_0 = do_q },
        });
    }
    // Sequential-access hint for the mmap'd source: once a tensor's
    // bytes have been consumed, drop its page-aligned interior pages so
    // file-backed pages do not accumulate in RSS for the rest of the
    // export. Only whole pages strictly inside the byte range are
    // released (boundary pages shared with neighbouring tensors are
    // left alone), and only for ranges inside a real mmap mapping
    // (`mmap_ptr`, never heap copies). Linux uses MADV_DONTNEED and
    // Darwin MADV_FREE; on both, re-accessing a released file-backed
    // page faults it back from the file, so correctness never depends
    // on the hint. Other targets simply skip it. Best-effort: failures
    // are ignored.
    const SourceReleaser = struct {
        fn release(mapped_items: []const platform.Mapped, bytes: []const u8) void {
            if (comptime builtin.os.tag == .linux or builtin.os.tag == .macos or builtin.os.tag == .ios or builtin.os.tag == .tvos or builtin.os.tag == .watchos or builtin.os.tag == .visionos or builtin.os.tag == .maccatalyst) {
                if (bytes.len == 0) return;
                const page = std.heap.pageSize();
                if (page == 0) return;
                const start_addr = @intFromPtr(bytes.ptr);
                const raw_end = start_addr +| bytes.len;
                if (raw_end < start_addr) return;
                const aligned_start = std.mem.alignForward(usize, start_addr, page);
                const aligned_end = std.mem.alignBackward(usize, raw_end, page);
                if (aligned_end <= aligned_start) return;
                for (mapped_items) |m| {
                    if (m.mmap_ptr == null) continue;
                    const base = @intFromPtr(m.bytes.ptr);
                    const limit = base + m.bytes.len;
                    if (aligned_start >= base and aligned_end <= limit) {
                        const ptr: [*]align(std.heap.page_size_min) u8 = @ptrFromInt(aligned_start);
                        const is_darwin = builtin.os.tag == .macos or builtin.os.tag == .ios or builtin.os.tag == .tvos or builtin.os.tag == .watchos or builtin.os.tag == .visionos or builtin.os.tag == .maccatalyst;
                        const advice: u32 = if (is_darwin) @as(u32, std.posix.MADV.FREE) else @as(u32, std.posix.MADV.DONTNEED);
                        std.posix.madvise(ptr, aligned_end - aligned_start, advice) catch {};
                        return;
                    }
                }
            }
        }
    };
    // Reused conversion scratch: 64K elements (256KiB), a multiple of
    // the 32-element q8_0 block, shared by the dedup comparison and by
    // every tensor payload (released at function exit, never per-tensor
    // reallocation).
    const scratch = try std.heap.page_allocator.alloc(f32, 65536);
    defer std.heap.page_allocator.free(scratch);
    // Raw chunk buffer for positional source reads: 65536 f32 elements
    // are 256KiB, the largest raw chunk the sourced reader can request
    // (bf16/f16 chunks are 128KiB, blocked chunks smaller).
    const raw = try std.heap.page_allocator.alloc(u8, 262144);
    defer std.heap.page_allocator.free(raw);
    if (cfg.family == .fun_asr_nano or cfg.family == .qwen3_asr) {
        // `lm_head.weight` is tied to `embed_tokens.weight` in these
        // checkpoints (verified byte-identical in both Qwen3-ASR
        // safetensors exports). Skip exporting it only when the
        // materialized f32 data is bit-identical (same shape, same
        // bytes); the loader then falls back to embed_tokens for the
        // logits projection (`lm_head orelse embed` in the LLM paths).
        // An untied checkpoint keeps its distinct lm_head entry. The
        // comparison streams both views through chunk scratch instead of
        // materializing either tensor.
        var lm_idx: ?usize = null;
        var emb_idx: ?usize = null;
        for (descs.items, 0..) |desc, idx| {
            if (std.mem.endsWith(u8, desc.name, "lm_head.weight")) lm_idx = idx;
            if (std.mem.endsWith(u8, desc.name, "embed_tokens.weight")) emb_idx = idx;
        }
        if (lm_idx != null and emb_idx != null) {
            const lm = descs.items[lm_idx.?];
            const emb = descs.items[emb_idx.?];
            if (std.mem.eql(usize, lm.shape, emb.shape)) {
                const scratch2 = try std.heap.page_allocator.alloc(f32, scratch.len);
                defer std.heap.page_allocator.free(scratch2);
                // Prefer the positional source (no mmap pages faulted):
                // identical raw chunks under the same dtype are equal
                // without conversion; any differing chunk falls back to
                // comparing the converted f32 chunk bit-for-bit, which
                // preserves the materialized-equality semantics exactly
                // (including cross-dtype pairs). Without a verified
                // positional source, compare through the mmap views.
                var equal: bool = false;
                var compared = false;
                if (sourced_ok) {
                    if (sourced.locate(lm.view)) |loc_lm| {
                        if (sourced.locate(emb.view)) |loc_emb| {
                            const raw2 = try std.heap.page_allocator.alloc(u8, raw.len);
                            defer std.heap.page_allocator.free(raw2);
                            equal = true;
                            compared = true;
                            const total = try lm.view.numel();
                            if ((try emb.view.numel()) != total) {
                                equal = false;
                            } else {
                                var start: usize = 0;
                                while (start < total) {
                                    const ra = try sourced.readRaw(loc_lm, lm.view, start, scratch.len, raw);
                                    const rb = try sourced.readRaw(loc_emb, emb.view, start, scratch.len, raw2);
                                    if (ra.got != rb.got or ra.got == 0) {
                                        equal = false;
                                        break;
                                    }
                                    if (lm.view.dtype == emb.view.dtype and ra.raw_len == rb.raw_len and
                                        std.mem.eql(u8, raw[0..ra.raw_len], raw2[0..rb.raw_len]))
                                    {
                                        start += ra.got;
                                        continue;
                                    }
                                    const ga = try sourced.fillChunk(lm.view, start, scratch, raw);
                                    const gb = try sourced.fillChunk(emb.view, start, scratch2, raw2);
                                    if (ga != gb or !std.mem.eql(u8, std.mem.sliceAsBytes(scratch[0..ga]), std.mem.sliceAsBytes(scratch2[0..gb]))) {
                                        equal = false;
                                        break;
                                    }
                                    start += ga;
                                }
                            }
                        }
                    }
                }
                if (!compared) {
                    equal = try gguf.tensorViewsEqualF32(lm.view, emb.view, scratch, scratch2);
                    SourceReleaser.release(mapped.items, lm.view.bytes);
                    SourceReleaser.release(mapped.items, emb.view.bytes);
                }
                if (equal) {
                    _ = descs.swapRemove(lm_idx.?);
                }
            }
        }
    }
    const arch_name: []const u8 = switch (cfg.family) {
        .whisper => "whisper",
        .cohere_asr_v2 => "cohere_asr_v2",
        .qwen3_asr => "qwen3_asr",
        .nemotron_asr => "nemotron_asr",
        .parakeet_asr => "parakeet_asr",
        .omniasr_ctc => "omniasr_ctc",
        .sensevoice => "sensevoice",
        .fun_asr_nano => "funasr_nano",
        .moonshine => "moonshine",
        .zipformer => "zipformer",
        .xasr_onnx => return error.UnsupportedFormat,
        .unknown => return error.UnsupportedFormat,
    };
    var metas: std.ArrayList(gguf.MetaKV) = .empty;
    defer metas.deinit(aalloc);
    var str_metas: std.ArrayList(gguf.MetaStr) = .empty;
    defer str_metas.deinit(aalloc);
    if (cfg.family == .whisper) {
        try metas.append(aalloc, .{ .k = "zstt.d_model", .v = cfg.whisper.d_model });
        try metas.append(aalloc, .{ .k = "zstt.encoder_layers", .v = cfg.whisper.encoder_layers });
        try metas.append(aalloc, .{ .k = "zstt.decoder_layers", .v = cfg.whisper.decoder_layers });
        try metas.append(aalloc, .{ .k = "zstt.encoder_heads", .v = cfg.whisper.encoder_heads });
        try metas.append(aalloc, .{ .k = "zstt.decoder_heads", .v = cfg.whisper.decoder_heads });
        try metas.append(aalloc, .{ .k = "zstt.n_mels", .v = cfg.whisper.n_mels });
        try metas.append(aalloc, .{ .k = "zstt.vocab_size", .v = cfg.whisper.vocab_size });
        try metas.append(aalloc, .{ .k = "zstt.max_source_positions", .v = cfg.whisper.max_source_positions });
        try metas.append(aalloc, .{ .k = "zstt.max_target_positions", .v = cfg.whisper.max_target_positions });
        try metas.append(aalloc, .{ .k = "zstt.d_ff", .v = cfg.whisper.d_ff });
        try metas.append(aalloc, .{ .k = "zstt.decoder_d_ff", .v = cfg.whisper.decoder_d_ff });
        if (cfg.whisper.decoder_start_token_id) |v| try metas.append(aalloc, .{ .k = "zstt.decoder_start_token_id", .v = v });
        if (cfg.whisper.default_language_token_id) |v| try metas.append(aalloc, .{ .k = "zstt.default_language_token_id", .v = v });
        if (cfg.whisper.task_token_id) |v| try metas.append(aalloc, .{ .k = "zstt.task_token_id", .v = v });
        if (cfg.whisper.no_timestamps_token_id) |v| try metas.append(aalloc, .{ .k = "zstt.no_timestamps_token_id", .v = v });
        if (cfg.whisper.return_timestamps) try metas.append(aalloc, .{ .k = "zstt.return_timestamps", .v = 1 });
    }
    if (cfg.family == .cohere_asr_v2) {
        try metas.append(aalloc, .{ .k = "zstt.d_model", .v = cfg.cohere.d_model });
        try metas.append(aalloc, .{ .k = "zstt.encoder_layers", .v = cfg.cohere.encoder_layers });
        try metas.append(aalloc, .{ .k = "zstt.decoder_layers", .v = cfg.cohere.decoder_layers });
        try metas.append(aalloc, .{ .k = "zstt.encoder_heads", .v = cfg.cohere.encoder_heads });
        try metas.append(aalloc, .{ .k = "zstt.decoder_heads", .v = cfg.cohere.decoder_heads });
        try metas.append(aalloc, .{ .k = "zstt.decoder_kv_heads", .v = cfg.cohere.decoder_kv_heads });
        try metas.append(aalloc, .{ .k = "zstt.head_dim", .v = cfg.cohere.head_dim });
        try metas.append(aalloc, .{ .k = "zstt.enc_head_dim", .v = cfg.cohere.enc_head_dim });
        try metas.append(aalloc, .{ .k = "zstt.dec_d_model", .v = cfg.cohere.dec_d_model });
        try metas.append(aalloc, .{ .k = "zstt.conv_kernel", .v = cfg.cohere.conv_kernel });
        try metas.append(aalloc, .{ .k = "zstt.subsample_channels", .v = cfg.cohere.subsample_channels });
        try metas.append(aalloc, .{ .k = "zstt.n_mels", .v = cfg.cohere.n_mels });
        try metas.append(aalloc, .{ .k = "zstt.max_position_embeddings", .v = cfg.cohere.max_position_embeddings });
        try metas.append(aalloc, .{ .k = "zstt.vocab_size", .v = cfg.cohere.vocab_size });
        try appendFloatStr(aalloc, &str_metas, "zstt.rope_theta", cfg.cohere.rope_theta);
        try appendFloatStr(aalloc, &str_metas, "zstt.enc_eps", cfg.cohere.enc_eps);
        try appendFloatStr(aalloc, &str_metas, "zstt.dec_eps", cfg.cohere.dec_eps);
    }
    if (cfg.family == .qwen3_asr) {
        try metas.append(aalloc, .{ .k = "zstt.audio_d_model", .v = cfg.qwen.audio_d_model });
        try metas.append(aalloc, .{ .k = "zstt.audio_layers", .v = cfg.qwen.audio_layers });
        try metas.append(aalloc, .{ .k = "zstt.audio_heads", .v = cfg.qwen.audio_heads });
        try metas.append(aalloc, .{ .k = "zstt.conv_channels", .v = cfg.qwen.conv_channels });
        try metas.append(aalloc, .{ .k = "zstt.chunk_frames", .v = cfg.qwen.chunk_frames });
        try metas.append(aalloc, .{ .k = "zstt.window_tokens", .v = cfg.qwen.window_tokens });
        try metas.append(aalloc, .{ .k = "zstt.hidden_size", .v = cfg.qwen.hidden_size });
        try metas.append(aalloc, .{ .k = "zstt.text_layers", .v = cfg.qwen.text_layers });
        try metas.append(aalloc, .{ .k = "zstt.text_heads", .v = cfg.qwen.text_heads });
        try metas.append(aalloc, .{ .k = "zstt.text_kv_heads", .v = cfg.qwen.text_kv_heads });
        try metas.append(aalloc, .{ .k = "zstt.head_dim", .v = cfg.qwen.head_dim });
        try metas.append(aalloc, .{ .k = "zstt.vocab_size", .v = cfg.qwen.vocab_size });
        try appendFloatStr(aalloc, &str_metas, "zstt.rope_theta", cfg.qwen.rope_theta);
        try appendFloatStr(aalloc, &str_metas, "zstt.rms_eps", cfg.qwen.rms_eps);
    }
    if (cfg.family == .nemotron_asr) {
        try metas.append(aalloc, .{ .k = "zstt.d_model", .v = cfg.nemotron.d_model });
        try metas.append(aalloc, .{ .k = "zstt.encoder_layers", .v = cfg.nemotron.encoder_layers });
        try metas.append(aalloc, .{ .k = "zstt.encoder_heads", .v = cfg.nemotron.encoder_heads });
        try metas.append(aalloc, .{ .k = "zstt.encoder_kv_heads", .v = cfg.nemotron.encoder_kv_heads });
        try metas.append(aalloc, .{ .k = "zstt.intermediate", .v = cfg.nemotron.intermediate });
        try metas.append(aalloc, .{ .k = "zstt.conv_kernel", .v = cfg.nemotron.conv_kernel });
        try metas.append(aalloc, .{ .k = "zstt.subsample_channels", .v = cfg.nemotron.subsample_channels });
        try metas.append(aalloc, .{ .k = "zstt.subsample_kernel", .v = cfg.nemotron.subsample_kernel });
        try metas.append(aalloc, .{ .k = "zstt.subsample_stride", .v = cfg.nemotron.subsample_stride });
        try metas.append(aalloc, .{ .k = "zstt.subsampling_factor", .v = cfg.nemotron.subsampling_factor });
        try metas.append(aalloc, .{ .k = "zstt.n_mels", .v = cfg.nemotron.n_mels });
        try metas.append(aalloc, .{ .k = "zstt.vocab_size", .v = cfg.nemotron.vocab_size });
        try metas.append(aalloc, .{ .k = "zstt.blank_id", .v = cfg.nemotron.blank_id });
        try metas.append(aalloc, .{ .k = "zstt.decoder_hidden", .v = cfg.nemotron.decoder_hidden });
        try metas.append(aalloc, .{ .k = "zstt.decoder_layers", .v = cfg.nemotron.decoder_layers });
        try metas.append(aalloc, .{ .k = "zstt.max_symbols_per_step", .v = cfg.nemotron.max_symbols_per_step });
        try metas.append(aalloc, .{ .k = "zstt.num_prompts", .v = cfg.nemotron.num_prompts });
        try metas.append(aalloc, .{ .k = "zstt.prompt_intermediate", .v = cfg.nemotron.prompt_intermediate });
        try metas.append(aalloc, .{ .k = "zstt.default_prompt_id", .v = cfg.nemotron.default_prompt_id });
        try metas.append(aalloc, .{ .k = "zstt.sliding_window", .v = cfg.nemotron.sliding_window });
        try metas.append(aalloc, .{ .k = "zstt.default_lookahead", .v = cfg.nemotron.default_lookahead });
        if (cfg.nemotron.prompt_dict.len > 0) {
            var buf: std.ArrayList(u8) = .empty;
            defer buf.deinit(aalloc);
            for (cfg.nemotron.prompt_dict, 0..) |e, idx| {
                if (idx > 0) try buf.append(aalloc, ';');
                const part = try std.fmt.allocPrint(aalloc, "{s}={d}", .{ e.code, e.id });
                defer aalloc.free(part);
                try buf.appendSlice(aalloc, part);
            }
            try str_metas.append(aalloc, .{ .k = "zstt.prompt_dict", .v = try aalloc.dupe(u8, buf.items) });
        }
    }
    if (cfg.family == .parakeet_asr) {
        try metas.append(aalloc, .{ .k = "zstt.d_model", .v = cfg.parakeet.d_model });
        try metas.append(aalloc, .{ .k = "zstt.encoder_layers", .v = cfg.parakeet.encoder_layers });
        try metas.append(aalloc, .{ .k = "zstt.encoder_heads", .v = cfg.parakeet.encoder_heads });
        try metas.append(aalloc, .{ .k = "zstt.intermediate", .v = cfg.parakeet.intermediate });
        try metas.append(aalloc, .{ .k = "zstt.conv_kernel", .v = cfg.parakeet.conv_kernel });
        try metas.append(aalloc, .{ .k = "zstt.subsample_channels", .v = cfg.parakeet.subsample_channels });
        try metas.append(aalloc, .{ .k = "zstt.n_mels", .v = cfg.parakeet.n_mels });
        try metas.append(aalloc, .{ .k = "zstt.vocab_size", .v = cfg.parakeet.vocab_size });
        try metas.append(aalloc, .{ .k = "zstt.blank_id", .v = cfg.parakeet.blank_id });
        try metas.append(aalloc, .{ .k = "zstt.decoder_hidden", .v = cfg.parakeet.decoder_hidden });
        try metas.append(aalloc, .{ .k = "zstt.decoder_layers", .v = cfg.parakeet.decoder_layers });
        try appendIdListStr(aalloc, &str_metas, "zstt.durations", cfg.parakeet.durations[0..cfg.parakeet.durations_len]);
    }
    if (cfg.family == .omniasr_ctc) {
        try metas.append(aalloc, .{ .k = "zstt.hidden", .v = cfg.omniasr.hidden });
        try metas.append(aalloc, .{ .k = "zstt.encoder_layers", .v = cfg.omniasr.layers });
        try metas.append(aalloc, .{ .k = "zstt.encoder_heads", .v = cfg.omniasr.heads });
        try metas.append(aalloc, .{ .k = "zstt.intermediate", .v = cfg.omniasr.intermediate });
        try metas.append(aalloc, .{ .k = "zstt.conv_stages", .v = cfg.omniasr.conv_stages });
        try metas.append(aalloc, .{ .k = "zstt.pos_groups", .v = cfg.omniasr.pos_groups });
        try metas.append(aalloc, .{ .k = "zstt.pos_kernel", .v = cfg.omniasr.pos_kernel });
        try metas.append(aalloc, .{ .k = "zstt.vocab_size", .v = cfg.omniasr.vocab_size });
        try metas.append(aalloc, .{ .k = "zstt.blank_id", .v = cfg.omniasr.blank_id });
        try appendIdListStr(aalloc, &str_metas, "zstt.conv_dim", cfg.omniasr.conv_dim[0..cfg.omniasr.conv_stages]);
        try appendIdListStr(aalloc, &str_metas, "zstt.conv_kernel", cfg.omniasr.conv_kernel[0..cfg.omniasr.conv_stages]);
        try appendIdListStr(aalloc, &str_metas, "zstt.conv_stride", cfg.omniasr.conv_stride[0..cfg.omniasr.conv_stages]);
    }
    if (cfg.family == .sensevoice) {
        try metas.append(aalloc, .{ .k = "zstt.input_size", .v = cfg.sensevoice.input_size });
        try metas.append(aalloc, .{ .k = "zstt.output_size", .v = cfg.sensevoice.output_size });
        try metas.append(aalloc, .{ .k = "zstt.attention_heads", .v = cfg.sensevoice.attention_heads });
        try metas.append(aalloc, .{ .k = "zstt.linear_units", .v = cfg.sensevoice.linear_units });
        try metas.append(aalloc, .{ .k = "zstt.num_blocks", .v = cfg.sensevoice.num_blocks });
        try metas.append(aalloc, .{ .k = "zstt.tp_blocks", .v = cfg.sensevoice.tp_blocks });
        try metas.append(aalloc, .{ .k = "zstt.kernel_size", .v = cfg.sensevoice.kernel_size });
        try metas.append(aalloc, .{ .k = "zstt.n_mels", .v = cfg.sensevoice.n_mels });
        try metas.append(aalloc, .{ .k = "zstt.lfr_m", .v = cfg.sensevoice.lfr_m });
        try metas.append(aalloc, .{ .k = "zstt.lfr_n", .v = cfg.sensevoice.lfr_n });
        try metas.append(aalloc, .{ .k = "zstt.vocab_size", .v = cfg.sensevoice.vocab_size });
        try metas.append(aalloc, .{ .k = "zstt.blank_id", .v = cfg.sensevoice.blank_id });
        try metas.append(aalloc, .{ .k = "zstt.win_length", .v = cfg.sensevoice.win_length });
        try metas.append(aalloc, .{ .k = "zstt.textnorm_query", .v = cfg.sensevoice.textnorm_query });
    }
    if (cfg.family == .fun_asr_nano) {
        // Frontend-only metas: `funasr_nano.load` infers all other dims
        // from tensor shapes (see `inferConfigFromGguf`).
        try metas.append(aalloc, .{ .k = "zstt.input_size", .v = cfg.fun_asr.input_size });
        try metas.append(aalloc, .{ .k = "zstt.n_mels", .v = cfg.fun_asr.n_mels });
        try metas.append(aalloc, .{ .k = "zstt.lfr_m", .v = cfg.fun_asr.lfr_m });
        try metas.append(aalloc, .{ .k = "zstt.lfr_n", .v = cfg.fun_asr.lfr_n });
        try metas.append(aalloc, .{ .k = "zstt.win_length", .v = cfg.fun_asr.win_length });
        try metas.append(aalloc, .{ .k = "zstt.sample_rate", .v = cfg.frontend.sample_rate });
        try metas.append(aalloc, .{ .k = "zstt.n_fft", .v = cfg.frontend.n_fft });
        try metas.append(aalloc, .{ .k = "zstt.hop", .v = cfg.frontend.hop });
    }
    if (cfg.family == .moonshine) {
        try metas.append(aalloc, .{ .k = "zstt.d_model", .v = cfg.moonshine.d_model });
        try metas.append(aalloc, .{ .k = "zstt.encoder_layers", .v = cfg.moonshine.encoder_layers });
        try metas.append(aalloc, .{ .k = "zstt.decoder_layers", .v = cfg.moonshine.decoder_layers });
        try metas.append(aalloc, .{ .k = "zstt.encoder_heads", .v = cfg.moonshine.encoder_heads });
        try metas.append(aalloc, .{ .k = "zstt.decoder_heads", .v = cfg.moonshine.decoder_heads });
        try metas.append(aalloc, .{ .k = "zstt.intermediate", .v = cfg.moonshine.intermediate });
        try metas.append(aalloc, .{ .k = "zstt.vocab_size", .v = cfg.moonshine.vocab_size });
        try metas.append(aalloc, .{ .k = "zstt.max_position_embeddings", .v = cfg.moonshine.max_position_embeddings });
        try metas.append(aalloc, .{ .k = "zstt.bos_id", .v = cfg.moonshine.bos_id });
        try metas.append(aalloc, .{ .k = "zstt.eos_id", .v = cfg.moonshine.eos_id });
        try metas.append(aalloc, .{ .k = "zstt.pad_id", .v = cfg.moonshine.pad_id });
        if (cfg.moonshine.streaming) {
            try metas.append(aalloc, .{ .k = "zstt.streaming", .v = @as(u32, 1) });
            try metas.append(aalloc, .{ .k = "zstt.frame_len", .v = cfg.moonshine.frame_len });
            var wins: [48]u32 = @splat(0);
            const nw = @min(@as(usize, cfg.moonshine.encoder_layers), 24);
            for (0..nw) |i| {
                wins[2 * i] = cfg.moonshine.enc_window_left[i];
                wins[2 * i + 1] = cfg.moonshine.enc_window_right[i];
            }
            try appendIdListStr(aalloc, &str_metas, "zstt.enc_sliding", wins[0 .. nw * 2]);
        }
        try appendFloatStr(aalloc, &str_metas, "zstt.rope_theta", cfg.moonshine.rope_theta);
        try appendFloatStr(aalloc, &str_metas, "zstt.partial_rotary_factor", cfg.moonshine.partial_rotary_factor);
    }
    if (cfg.family == .zipformer) {
        const z = cfg.zipformer;
        const n = z.num_stacks;
        try metas.append(aalloc, .{ .k = "zstt.num_stacks", .v = n });
        try appendIdListStr(aalloc, &str_metas, "zstt.encoder_dim", z.encoder_dim[0..n]);
        try appendIdListStr(aalloc, &str_metas, "zstt.num_encoder_layers", z.num_layers[0..n]);
        try appendIdListStr(aalloc, &str_metas, "zstt.downsampling_factor", z.downsampling_factor[0..n]);
        try appendIdListStr(aalloc, &str_metas, "zstt.num_heads", z.num_heads[0..n]);
        try appendIdListStr(aalloc, &str_metas, "zstt.feedforward_dim", z.ff_dim[0..n]);
        try appendIdListStr(aalloc, &str_metas, "zstt.cnn_module_kernel", z.cnn_kernel[0..n]);
        try metas.append(aalloc, .{ .k = "zstt.query_head_dim", .v = z.query_head_dim });
        try metas.append(aalloc, .{ .k = "zstt.value_head_dim", .v = z.value_head_dim });
        try metas.append(aalloc, .{ .k = "zstt.pos_head_dim", .v = z.pos_head_dim });
        try metas.append(aalloc, .{ .k = "zstt.pos_dim", .v = z.pos_dim });
        try metas.append(aalloc, .{ .k = "zstt.output_downsampling_factor", .v = z.output_downsampling_factor });
        try metas.append(aalloc, .{ .k = "zstt.feature_dim", .v = z.feature_dim });
        try metas.append(aalloc, .{ .k = "zstt.vocab_size", .v = z.vocab_size });
        try metas.append(aalloc, .{ .k = "zstt.blank_id", .v = z.blank_id });
        try metas.append(aalloc, .{ .k = "zstt.chunk_frames", .v = z.chunk_frames });
        try metas.append(aalloc, .{ .k = "zstt.left_context_frames", .v = z.left_context_frames });
        try metas.append(aalloc, .{ .k = "zstt.has_encoder_proj", .v = if (z.has_encoder_proj) 1 else 0 });
        try metas.append(aalloc, .{ .k = "zstt.use_whisper_features", .v = if (z.use_whisper_features) 1 else 0 });
        try metas.append(aalloc, .{ .k = "zstt.stream_T", .v = z.stream_T });
        try metas.append(aalloc, .{ .k = "zstt.stream_shift", .v = z.stream_shift });
        try metas.append(aalloc, .{ .k = "zstt.is_ctc", .v = if (z.is_ctc) 1 else 0 });
        try metas.append(aalloc, .{ .k = "zstt.decoder_dim", .v = z.decoder_dim });
        try metas.append(aalloc, .{ .k = "zstt.joiner_dim", .v = z.joiner_dim });
        try metas.append(aalloc, .{ .k = "zstt.context_size", .v = z.context_size });
    }
    try metas.append(aalloc, .{ .k = "zstt.no_repeat_ngram", .v = cfg.no_repeat_ngram });
    try metas.append(aalloc, .{ .k = "zstt.max_new_tokens", .v = cfg.max_new_tokens });
    try metas.append(aalloc, .{ .k = "zstt.max_new_tokens_explicit", .v = if (cfg.max_new_tokens_explicit) 1 else 0 });
    try metas.append(aalloc, .{ .k = "zstt.max_length", .v = cfg.max_length });
    try appendIdListStr(aalloc, &str_metas, "zstt.eos_ids", cfg.eos_ids);
    try appendIdListStr(aalloc, &str_metas, "zstt.suppress_ids", cfg.suppress_ids);
    try appendIdListStr(aalloc, &str_metas, "zstt.begin_suppress_ids", cfg.begin_suppress_ids);
    var str_arrays: std.ArrayList(gguf.MetaStrArray) = .empty;
    defer str_arrays.deinit(aalloc);
    // Fun-ASR-Nano ships its Qwen3 tokenizer under `Qwen3-0.6B/`, which
    // the generic dir loader cannot find; use the Fun-specific loader
    // for it (it writes the same tokens/merges + byte_level flags).
    const tok_opt = if (cfg.family == .fun_asr_nano)
        (loadFunAsrNanoTokenizer(io, aalloc, in_dir) catch null)
    else
        (loadTokenizerForDir(io, aalloc, in_dir) catch null);
    if (tok_opt) |tok| {
        try metas.append(aalloc, .{ .k = "zstt.tokenizer_byte_level", .v = if (tok.byte_level) 1 else 0 });
        try metas.append(aalloc, .{ .k = "zstt.tokenizer_sentencepiece", .v = if (tok.sentencepiece) 1 else 0 });
        try metas.append(aalloc, .{ .k = "zstt.tokenizer_byte_bpe", .v = if (tok.byte_bpe) 1 else 0 });
        var tok_mut = tok;
        const tokens = try aalloc.alloc([]const u8, tok_mut.tokens_by_id.len);
        for (tok_mut.tokens_by_id, 0..) |t, idx| tokens[idx] = t orelse "";
        const merges_list = try aalloc.alloc([]const u8, tok_mut.merges.count());
        for (merges_list) |*s| s.* = "";
        var mit = tok_mut.merges.iterator();
        while (mit.next()) |me| {
            const key = me.key_ptr.*;
            const sep = std.mem.indexOfScalar(u8, key, 0) orelse continue;
            const rendered = try std.fmt.allocPrint(aalloc, "{s} {s}", .{ key[0..sep], key[sep + 1 ..] });
            if (me.value_ptr.* < merges_list.len) merges_list[me.value_ptr.*] = rendered;
        }
        var special_ids: std.ArrayList(u32) = .empty;
        defer special_ids.deinit(aalloc);
        for (tok_mut.tokens_by_id, 0..) |t, idx| {
            if (t != null and tok_mut.isSpecial(@intCast(idx))) special_ids.append(aalloc, @intCast(idx)) catch return error.OutOfMemory;
        }
        try appendIdListStr(aalloc, &str_metas, "zstt.tokenizer_special_ids", special_ids.items);
        try str_arrays.append(aalloc, .{ .k = "tokenizer.ggml.tokens", .values = tokens });
        try str_arrays.append(aalloc, .{ .k = "tokenizer.ggml.merges", .values = merges_list });
    }
    // Two-pass streaming write: header (with all tensor offsets computed
    // from metadata alone) first, then one tensor payload at a time,
    // each converted/quantized in bounded chunks from its source view.
    // Payload writes stay bounded (<=1MiB direct slices, 256KiB scratch
    // conversions), so multi-GB f32 exports never need a whole-file
    // in-memory image or a single huge write.
    const headers = try aalloc.alloc(gguf.HeaderEntry, descs.items.len);
    for (descs.items, 0..) |desc, idx| headers[idx] = desc.header;
    const offsets = try gguf.computeOffsets(aalloc, headers);
    const f = std.Io.Dir.cwd().createFile(io, out_path, .{}) catch return error.InvalidHeader;
    defer f.close(io);
    var wbuf: [65536]u8 = undefined;
    var fw = f.writer(io, &wbuf);
    var sw = gguf.StreamWriter{ .w = &fw.interface };
    try gguf.writeHeader(&sw, arch_name, metas.items, str_metas.items, str_arrays.items, headers, offsets);
    for (descs.items) |desc| {
        try sw.beginTensor();
        var wrote_sourced = false;
        if (sourced_ok) {
            if (sourced.locate(desc.view) != null) {
                // Positional-read chunks (see SourcedReader): raw source
                // bytes are pread into `raw`, converted into `scratch`
                // through the same chunk filler the mmap path uses, then
                // written f32 or q8_0-quantized from scratch. The mmap
                // view itself is never dereferenced on this path.
                var start: usize = 0;
                while (start < desc.header.numel) {
                    const got = try sourced.fillChunk(desc.view, start, scratch, raw);
                    if (got == 0) break;
                    if (desc.header.isQuantized()) {
                        try gguf.writeQ8_0Slice(&sw, scratch[0..got]);
                    } else {
                        try gguf.writeF32Slice(&sw, scratch[0..got]);
                    }
                    start += got;
                }
                wrote_sourced = true;
            }
        }
        if (!wrote_sourced) {
            try gguf.writeTensorViewPayload(&sw, desc.view, desc.header, scratch);
            SourceReleaser.release(mapped.items, desc.view.bytes);
        }
    }
    try sw.flush();
}

pub const ERR_OK: i32 = 0;
fn errCode(e: anyerror) i32 {
    return switch (e) {
        error.OutOfMemory => 6,
        error.InvalidWav, error.DimensionMismatch, error.InvalidConfig => 1,
        error.MissingSpecialToken => 7,
        error.MissingTensor => 4,
        error.UnsupportedDtype, error.UnsupportedFormat => 3,
        error.InvalidHeader, error.Truncated, error.OffsetOutOfBounds, error.ShapeOverflow => 4,
        else => 8,
    };
}

var c_threaded: std.Io.Threaded = undefined;
var c_threaded_init = false;

fn memoryIo() std.Io {
    if (comptime builtin.os.tag == .freestanding) return .{ .userdata = null, .vtable = undefined };
    return cIo();
}

var c_threaded_once = std.atomic.Value(u8).init(0);

fn cIo() std.Io {
    // 0 = uninitialized, 1 = initializing, 2 = ready. Concurrent first calls
    // from several host threads must not initialize the runtime twice.
    if (c_threaded_once.load(.acquire) != 2) {
        if (c_threaded_once.cmpxchgStrong(0, 1, .acquire, .monotonic) == null) {
            c_threaded = std.Io.Threaded.init(std.heap.page_allocator, .{});
            c_threaded_init = true;
            c_threaded_once.store(2, .release);
        } else {
            while (c_threaded_once.load(.acquire) != 2) std.atomic.spinLoopHint();
        }
    }
    return c_threaded.io();
}

pub fn cCreate(model_path: [*:0]const u8, options: ?*const COptions, out_engine: *?*CEngine) i32 {
    if (comptime builtin.os.tag == .freestanding) return 3;
    const path = std.mem.span(model_path);
    var arena_ptr = std.heap.page_allocator.create(std.heap.ArenaAllocator) catch return ERR_OK + 6;
    arena_ptr.* = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    const alloc = arena_ptr.allocator();
    var opts = Options{};
    if (options) |o| {
        opts.threads = o.threads;
        opts.max_new_tokens = o.max_new_tokens;
        opts.repetition_penalty = o.repetition_penalty;
    }
    const eng = loadFromPath(cIo(), alloc, path, opts) catch |e| {
        arena_ptr.deinit();
        std.heap.page_allocator.destroy(arena_ptr);
        return errCode(e);
    };
    const ptr = std.heap.page_allocator.create(Engine) catch {
        var e = eng;
        releaseEngine(&e, arena_ptr);
        return 6;
    };
    ptr.* = eng;
    registerOwned(ptr, arena_ptr) catch {
        releaseEngine(ptr, arena_ptr);
        std.heap.page_allocator.destroy(ptr);
        return 6;
    };
    out_engine.* = ptr;
    return 0;
}

var owned_spin = std.atomic.Value(bool).init(false);
var owned_map: std.AutoHashMap(usize, *std.heap.ArenaAllocator) = undefined;
var owned_map_init = false;

fn lockOwned() void {
    while (owned_spin.cmpxchgStrong(false, true, .acquire, .monotonic) != null) {
        std.atomic.spinLoopHint();
    }
}
fn unlockOwned() void {
    owned_spin.store(false, .release);
}

fn registerOwned(ptr: *Engine, arena_ptr: *std.heap.ArenaAllocator) error{OutOfMemory}!void {
    lockOwned();
    defer unlockOwned();
    if (!owned_map_init) {
        owned_map = std.AutoHashMap(usize, *std.heap.ArenaAllocator).init(std.heap.page_allocator);
        owned_map_init = true;
    }
    try owned_map.put(@intFromPtr(ptr), arena_ptr);
}

/// Free everything an engine created through the C ABI owns, except the
/// `Engine` struct itself.
fn releaseEngine(e: *Engine, arena_ptr: *std.heap.ArenaAllocator) void {
    deinit(e);
    for (e.mapped) |*m| m.deinit(std.heap.page_allocator);
    e.table.map.deinit();
    arena_ptr.deinit();
    std.heap.page_allocator.destroy(arena_ptr);
}

pub fn cDestroy(eng: ?*CEngine) void {
    const e = eng orelse return;
    lockOwned();
    defer unlockOwned();
    if (owned_map_init) {
        if (owned_map.get(@intFromPtr(e))) |arena_ptr| {
            _ = owned_map.remove(@intFromPtr(e));
            releaseEngine(e, arena_ptr);
            std.heap.page_allocator.destroy(e);
            return;
        }
    }
    // Not an engine this library created (or already destroyed): freeing it
    // would corrupt the host's heap, so ignore it.
}

pub fn cTranscribePcm(eng: ?*CEngine, samples: [*]const f32, sample_count: usize, sample_rate: u32, out_text: *?[*:0]u8) i32 {
    const e = eng orelse return 1;
    const slice = samples[0..sample_count];
    var scratch = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer scratch.deinit();
    const text = transcribeAlloc(e, scratch.allocator(), slice, sample_rate, "auto") catch |err| return errCode(err);
    out_text.* = allocCText(text) orelse return 6;
    return 0;
}

/// C strings handed to the host carry their allocation length in a header
/// just before the text, so `cFreeText` frees exactly what was allocated even
/// if the text contains an interior NUL.
const c_text_header = @sizeOf(usize);

fn allocCText(text: []const u8) ?[*:0]u8 {
    const buf = std.heap.page_allocator.alignedAlloc(u8, .of(usize), c_text_header + text.len + 1) catch return null;
    std.mem.writeInt(usize, buf[0..c_text_header], buf.len, .little);
    @memcpy(buf[c_text_header..][0..text.len], text);
    buf[c_text_header + text.len] = 0;
    return @ptrCast(buf[c_text_header..].ptr);
}

/// Offline Moonshine segment length (`transcribeInternal`).
const stream_seg_len: usize = 30 * 16000;
/// Offline never leaves a final piece shorter than `stream_min_tail` after a
/// cut, which depends on the total length. The stream therefore buffers
/// `stream_seg_len + stream_min_tail` before cutting mid-stream (the rule
/// cannot bind then) and applies the rule at finalize.
const stream_min_tail: usize = stream_seg_len / 6;
const stream_seg_max: usize = stream_seg_len + stream_min_tail;

/// Incremental C stream over the Moonshine Streaming encoder session.
///
/// Audio is split into segments of at most 30 s at the quietest point of the
/// last 10 s, as offline transcription does. Each segment runs on its own
/// encoder session, so decoder memory and redecode cost stay bounded by one
/// segment however long the stream runs. When a segment is cut, its text is
/// committed and later partial results no longer revise it.
pub const CStream = struct {
    eng: *Engine,
    model: *const moonshine.MoonshineModel,
    /// Owns the current segment's encoder session; reset at every cut.
    seg_arena: std.heap.ArenaAllocator,
    /// Per-decode scratch (decoder state, tokenizer output); reset after use.
    scratch: std.heap.ArenaAllocator,
    session: *moonshine_stream.Session,
    /// Raw samples of the current segment, for re-encoding at a cut.
    seg_buf: []f32,
    seg_len: usize = 0,
    /// Text of finished segments; grows with the stream.
    committed: std.ArrayList(u8) = .empty,
    /// Decode cache: `cached_text` is the hypothesis for the session's
    /// memory when it held `cached_mem` rows.
    cached_text: std.ArrayList(u8) = .empty,
    cached_mem: ?usize = null,
    /// Set when feed or finalize failed partway; the session state may no
    /// longer match the audio fed so far, so every later call is refused.
    failed: bool = false,
};

fn cStreamNewSession(cs: *CStream) LoadError!void {
    _ = cs.seg_arena.reset(.retain_capacity);
    cs.cached_mem = null;
    cs.session = try moonshine_stream.create(cs.model, cs.seg_arena.allocator(), 1);
}

/// Greedy-decode the current segment (cached while no encoder rows were
/// added) and return its trimmed text. Valid until the next call.
fn cStreamPiece(cs: *CStream) LoadError![]const u8 {
    const mem = cs.session.memory_len;
    if (cs.cached_mem) |cm| {
        if (cm == mem) return cs.cached_text.items;
    }
    defer _ = cs.scratch.reset(.retain_capacity);
    const alloc = cs.scratch.allocator();
    var tok = cs.eng.tokenizer;
    tok.alloc = alloc;
    const params = decodeParamsFor(cs.eng, alloc, &tok);
    const ids = try moonshine.decodeEnc(cs.model, alloc, cs.session.encOut(), params, 0);
    const raw = try decodeSkippingSpecials(alloc, &tok, ids);
    const t = std.mem.trim(u8, raw, " \t\r\n");
    cs.cached_text.clearRetainingCapacity();
    cs.cached_text.appendSlice(std.heap.page_allocator, t) catch return error.OutOfMemory;
    cs.cached_mem = mem;
    return cs.cached_text.items;
}

/// Append `piece` the way offline joins segment texts.
fn cStreamJoin(out: *std.ArrayList(u8), alloc: std.mem.Allocator, piece: []const u8) LoadError!void {
    if (piece.len == 0) return;
    if (out.items.len > 0 and needsAsciiJoinSpace(out.items, piece)) out.append(alloc, ' ') catch return error.OutOfMemory;
    out.appendSlice(alloc, piece) catch return error.OutOfMemory;
}

/// Offline cut point for a segment buffer of known length: the first range
/// end of `splitSegments`, so the min-tail rule matches offline.
fn cStreamCutPoint(buf: []const f32) LoadError!usize {
    const alloc = std.heap.page_allocator;
    const ranges = splitSegments(alloc, buf, stream_seg_len, stream_seg_len / 3, stream_min_tail) catch return error.OutOfMemory;
    defer alloc.free(ranges);
    return ranges[0].end;
}

/// Commit the text of `seg_buf[0..cut]` and restart the encoder on the rest.
fn cStreamCutSegment(cs: *CStream) LoadError!void {
    const cut = try cStreamCutPoint(cs.seg_buf[0..cs.seg_len]);
    try cStreamNewSession(cs);
    try moonshine_stream.feed(cs.session, cs.seg_buf[0..cut]);
    try moonshine_stream.finalize(cs.session);
    try cStreamJoin(&cs.committed, std.heap.page_allocator, try cStreamPiece(cs));
    const rest = cs.seg_len - cut;
    std.mem.copyForwards(f32, cs.seg_buf[0..rest], cs.seg_buf[cut..cs.seg_len]);
    cs.seg_len = rest;
    try cStreamNewSession(cs);
    try moonshine_stream.feed(cs.session, cs.seg_buf[0..rest]);
}

/// Returns 0 on success, 1 invalid argument, 3 unsupported format (GGUF/zpack
/// engines, non-Moonshine-Streaming models and layouts moonshine.zig's
/// streaming session cannot describe), 6 out of memory.
pub fn cStreamCreate(eng: ?*CEngine, out_stream_opt: ?*?*CStream) i32 {
    const e = eng orelse return 1;
    const out_stream = out_stream_opt orelse return 1;
    if (e.config.family != .moonshine or e.packed_source) return 3;
    const model = &(e.moonshine_model orelse return 3);
    if (!moonshine_stream.supported(model)) return 3;
    const cs = std.heap.page_allocator.create(CStream) catch return 6;
    const seg_buf = std.heap.page_allocator.alloc(f32, stream_seg_max) catch {
        std.heap.page_allocator.destroy(cs);
        return 6;
    };
    cs.* = .{
        .eng = e,
        .model = model,
        .seg_arena = std.heap.ArenaAllocator.init(std.heap.page_allocator),
        .scratch = std.heap.ArenaAllocator.init(std.heap.page_allocator),
        .session = undefined,
        .seg_buf = seg_buf,
    };
    cStreamNewSession(cs) catch |er| {
        cStreamFree(cs);
        return errCode(er);
    };
    out_stream.* = cs;
    return 0;
}

fn cStreamFree(cs: *CStream) void {
    cs.seg_arena.deinit();
    cs.scratch.deinit();
    cs.committed.deinit(std.heap.page_allocator);
    cs.cached_text.deinit(std.heap.page_allocator);
    std.heap.page_allocator.free(cs.seg_buf);
    std.heap.page_allocator.destroy(cs);
}

pub fn cStreamDestroy(stream: ?*CStream) void {
    const cs = stream orelse return;
    cStreamFree(cs);
}

fn cStreamFeedSlice(cs: *CStream, samples: []const f32) LoadError!void {
    var off: usize = 0;
    while (off < samples.len) {
        // Cut only once audio continues past a full buffer, so a stream of
        // exactly 35 s stays one buffered segment until finalize.
        if (cs.seg_len == cs.seg_buf.len) try cStreamCutSegment(cs);
        const n = @min(cs.seg_buf.len - cs.seg_len, samples.len - off);
        @memcpy(cs.seg_buf[cs.seg_len..][0..n], samples[off..][0..n]);
        try moonshine_stream.feed(cs.session, samples[off..][0..n]);
        cs.seg_len += n;
        off += n;
    }
}

pub fn cStreamFeed(stream: ?*CStream, samples_opt: ?[*]const f32, sample_count: usize, sample_rate: u32) i32 {
    const cs = stream orelse return 1;
    if (cs.failed) return 1;
    if (sample_rate != 16000) return 3;
    if (sample_count != 0 and samples_opt == null) return 1;
    if (cs.session.finalized) return 1;
    const samples = if (sample_count == 0) &[_]f32{} else samples_opt.?[0..sample_count];
    cStreamFeedSlice(cs, samples) catch |e| {
        cs.failed = true;
        return errCode(e);
    };
    return 0;
}

fn cStreamDecodeText(cs: *CStream, final: bool, out_text_opt: ?*?[*:0]u8) i32 {
    const out_text = out_text_opt orelse return 1;
    if (cs.failed) return 1;
    if (final and !cs.session.finalized) {
        // A buffer past 30 s still needs the offline cut (with its min-tail
        // rule, now that the total length is known).
        if (cs.seg_len > stream_seg_len) cStreamCutSegment(cs) catch |e| {
            cs.failed = true;
            return errCode(e);
        };
        moonshine_stream.finalize(cs.session) catch |e| {
            cs.failed = true;
            return errCode(e);
        };
    }
    const piece = cStreamPiece(cs) catch |er| return errCode(er);
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(std.heap.page_allocator);
    text.appendSlice(std.heap.page_allocator, cs.committed.items) catch return 6;
    cStreamJoin(&text, std.heap.page_allocator, piece) catch return 6;
    out_text.* = allocCText(std.mem.trim(u8, text.items, " \t\r\n")) orelse return 6;
    return 0;
}

pub fn cStreamPartial(stream: ?*CStream, out_text: ?*?[*:0]u8) i32 {
    const cs = stream orelse return 1;
    return cStreamDecodeText(cs, false, out_text);
}

pub fn cStreamFinalize(stream: ?*CStream, out_text: ?*?[*:0]u8) i32 {
    const cs = stream orelse return 1;
    return cStreamDecodeText(cs, true, out_text);
}

pub fn cFreeText(text: ?[*:0]u8) void {
    const t = text orelse return;
    const base: [*]align(@alignOf(usize)) u8 = @alignCast(@as([*]u8, @ptrCast(t)) - c_text_header);
    const len = std.mem.readInt(usize, base[0..c_text_header], .little);
    std.heap.page_allocator.free(base[0..len]);
}

test "C text frees its whole allocation even with an interior NUL" {
    const t = allocCText("ab\x00cd").?;
    try std.testing.expectEqualStrings("ab", std.mem.span(t));
    cFreeText(t);
    cFreeText(null);
}

test "cDestroy ignores pointers it did not create" {
    var fake: Engine = undefined;
    cDestroy(&fake);
}

export fn zstt_alloc(n: usize) ?[*]u8 {
    const b = std.heap.page_allocator.alloc(u8, n) catch return null;
    return b.ptr;
}
export fn zstt_free(ptr_: [*]u8, n: usize) void {
    std.heap.page_allocator.free(ptr_[0..n]);
}

export fn zstt_engine_create_from_memory(
    cfg_ptr: [*]const u8,
    cfg_len: usize,
    w_ptr: [*]const u8,
    w_len: usize,
    tok_ptr: [*]const u8,
    tok_len: usize,
    out_engine: *?*CEngine,
) i32 {
    var arena_ptr = std.heap.page_allocator.create(std.heap.ArenaAllocator) catch return 6;
    arena_ptr.* = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    const alloc = arena_ptr.allocator();
    const eng = loadFromMemory(alloc, cfg_ptr[0..cfg_len], w_ptr[0..w_len], tok_ptr[0..tok_len], .{}) catch |e| {
        arena_ptr.deinit();
        std.heap.page_allocator.destroy(arena_ptr);
        return errCode(e);
    };
    const ptr = std.heap.page_allocator.create(Engine) catch {
        var e = eng;
        releaseEngine(&e, arena_ptr);
        return 6;
    };
    ptr.* = eng;
    registerOwned(ptr, arena_ptr) catch {
        releaseEngine(ptr, arena_ptr);
        std.heap.page_allocator.destroy(ptr);
        return 6;
    };
    out_engine.* = ptr;
    return 0;
}

pub fn cCreateFromMemory(
    cfg_ptr: [*]const u8,
    cfg_len: usize,
    w_ptr: [*]const u8,
    w_len: usize,
    tok_ptr: [*]const u8,
    tok_len: usize,
    out_engine: *?*CEngine,
) i32 {
    return zstt_engine_create_from_memory(cfg_ptr, cfg_len, w_ptr, w_len, tok_ptr, tok_len, out_engine);
}

test "splitSegments cuts long audio inside silence gaps" {
    const a = std.testing.allocator;
    const sr: usize = 16000;
    const speech = 10 * sr;
    const gap = sr;
    const total = 6 * speech + 5 * gap;
    const samples = try a.alloc(f32, total);
    defer a.free(samples);
    for (samples, 0..) |*v, i| {
        const in_gap = (i % (speech + gap)) >= speech;
        v.* = if (in_gap) 0 else 0.5 * @sin(@as(f32, @floatFromInt(i)) * 0.3);
    }
    const ranges = try splitSegments(a, samples, 30 * sr, 10 * sr, 0);
    defer a.free(ranges);
    try std.testing.expect(ranges.len >= 3);
    try std.testing.expectEqual(@as(usize, total), ranges[ranges.len - 1].end);
    for (ranges[0 .. ranges.len - 1]) |r| {
        try std.testing.expect(r.end - r.start <= 30 * sr);
        try std.testing.expect((r.end % (speech + gap)) >= speech);
    }
}

test "splitSegments cuts long audio at the quietest point and covers every sample" {
    const a = std.testing.allocator;
    const n: usize = 70 * 16000;
    const samples = try a.alloc(f32, n);
    defer a.free(samples);
    for (samples, 0..) |*v, i| v.* = if (i % 2 == 0) 0.3 else -0.3;
    // quiet gaps inside the search window of the first two 30 s chunks
    @memset(samples[25 * 16000 ..][0..8000], 0);
    @memset(samples[52 * 16000 ..][0..8000], 0);
    const ranges = try splitSegments(a, samples, 30 * 16000, 10 * 16000, 0);
    defer a.free(ranges);
    try std.testing.expectEqual(@as(usize, 3), ranges.len);
    try std.testing.expectEqual(@as(usize, 0), ranges[0].start);
    try std.testing.expectEqual(n, ranges[ranges.len - 1].end);
    for (ranges, 0..) |r, i| {
        try std.testing.expect(r.end > r.start);
        try std.testing.expect(r.end - r.start <= 30 * 16000);
        if (i > 0) try std.testing.expectEqual(ranges[i - 1].end, r.start);
    }
    // the cut lands inside the silent gap, not mid-speech
    try std.testing.expect(ranges[0].end >= 25 * 16000 and ranges[0].end <= 25 * 16000 + 8000);
}

test "chunk offsets turn per-chunk word times into one timeline" {
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    const ranges = [_]Range{ .{ .start = 0, .end = 25 * 16000 }, .{ .start = 25 * 16000, .end = 46 * 16000 } };
    const spans = [_]wa.WordSpan{.{ .text = "hi", .tok_start = 0, .tok_end = 1 }};
    const starts = [_]f32{ 0.5, 1.0 };
    var chunks: [2][]const wa.Word = undefined;
    for (ranges, 0..) |r, i| {
        const off = @as(f32, @floatFromInt(r.start)) / 16000.0;
        chunks[i] = try wa.timedWords(aa, &spans, &starts, off);
    }
    const all = try wa.concatWords(aa, &chunks);
    try std.testing.expectEqual(@as(usize, 2), all.len);
    try std.testing.expectApproxEqAbs(@as(f32, 25.5), all[1].start, 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 26.0), all[1].end, 1e-4);
}
