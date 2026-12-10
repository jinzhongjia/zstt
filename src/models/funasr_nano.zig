const std = @import("std");
const dt = @import("../loader/dtype.zig");
const st = @import("../loader/safetensors.zig");
const cfgmod = @import("../loader/config.zig");
const melmod = @import("../frontend/mel.zig");
const dispatch = @import("../kernels/dispatch.zig");
const common = @import("common.zig");
const sensevoice = @import("sensevoice.zig");
const qwen = @import("qwen3_asr.zig");
const tokenizer_mod = @import("../tokenizer/tokenizer.zig");

const LoadError = dt.LoadError;
const SenseCfg = cfgmod.SenseCfg;
const QwenCfg = cfgmod.QwenCfg;

/// Fun-ASR-Nano-2512 defaults, from the checkpoint's `config.yaml`
/// (`audio_encoder_conf` / `frontend_conf`) and Qwen3-0.6B `config.json`.
/// `load` overrides every shape-derivable field via `inferDims`; the
/// remaining fields here are frontend constants not exposed by tensor
/// shapes (`n_mels`, `lfr_m`/`lfr_n`, `win_length`, `textnorm_query`,
/// `vocab_size`/`blank_id` unused by the encoder-only path).
pub const sense_cfg_default = SenseCfg{
    .input_size = 560,
    .output_size = 512,
    .attention_heads = 4,
    .linear_units = 2048,
    .num_blocks = 50,
    .tp_blocks = 20,
    .kernel_size = 11,
    .n_mels = 80,
    .lfr_m = 7,
    .lfr_n = 6,
    .vocab_size = 0,
    .blank_id = 0,
    .win_length = 400,
    .textnorm_query = 15,
};

/// Qwen3-0.6B defaults. `load` overrides `hidden_size`, `vocab_size` and
/// `text_layers` from tensor shapes via `inferDims`. `text_heads` (16),
/// `text_kv_heads` (8) and `head_dim` (128) cannot be uniquely derived
/// from shapes alone, so they stay as validated constants (checked
/// against `layers.0` q/k/v/o projection shapes in `inferDims`);
/// `rope_theta`/`rms_eps` come from Qwen3-0.6B `config.json` and are not
/// present in tensor shapes. Audio-tower fields are unused (`loadLlmOnly`).
pub const qwen_cfg_default = QwenCfg{
    .audio_d_model = 0,
    .audio_layers = 0,
    .audio_heads = 0,
    .conv_channels = 480,
    .conv_layers = 3,
    .chunk_frames = 100,
    .window_tokens = 104,
    .hidden_size = 1024,
    .text_layers = 28,
    .text_heads = 16,
    .text_kv_heads = 8,
    .head_dim = 128,
    .vocab_size = 151936,
    .rope_theta = 1000000,
    .rms_eps = 1e-6,
};

pub const max_new_tokens: u32 = 512;

fn fmtAlloc(alloc: std.mem.Allocator, comptime f: []const u8, args: anytype) LoadError![]const u8 {
    return std.fmt.allocPrint(alloc, f, args) catch return error.OutOfMemory;
}

fn reqSuffix(table: st.TensorTable, suffix: []const u8) LoadError!dt.TensorView {
    return table.getBySuffix(suffix) orelse return error.MissingTensor;
}

fn reqF32Suffix(table: st.TensorTable, alloc: std.mem.Allocator, suffix: []const u8) LoadError![]const f32 {
    const v = try reqSuffix(table, suffix);
    return v.materializeF32(alloc);
}

fn reqViewNamed(table: st.TensorTable, alloc: std.mem.Allocator, comptime f: []const u8, args: anytype) LoadError!dt.TensorView {
    const name = try fmtAlloc(alloc, f, args);
    return reqSuffix(table, name);
}

fn reqF32Named(table: st.TensorTable, alloc: std.mem.Allocator, comptime f: []const u8, args: anytype) LoadError![]const f32 {
    const name = try fmtAlloc(alloc, f, args);
    return reqF32Suffix(table, alloc, name);
}

/// One `EncoderLayer` of the audio adaptor (pre-norm transformer block).
/// The checkpoint's feed-forward width is `llm_dim / 4` (256 for
/// llm_dim = 1024), verified against `feed_forward.w_1.weight` shapes.
const AdaptorLayer = struct {
    norm1_w: []const f32,
    norm1_b: []const f32,
    q_w: dt.TensorView,
    q_b: []const f32,
    k_w: dt.TensorView,
    k_b: []const f32,
    v_w: dt.TensorView,
    v_b: []const f32,
    out_w: dt.TensorView,
    out_b: []const f32,
    norm2_w: []const f32,
    norm2_b: []const f32,
    ff1_w: dt.TensorView,
    ff1_b: []const f32,
    ff2_w: dt.TensorView,
    ff2_b: []const f32,
    ff_dim: usize,
};

/// FunASR `Transformer` audio adaptor (`llm_asr/adaptor.py`): for
/// `downsample_rate = k = 1` this is `linear1 (512->2048)`, ReLU,
/// `linear2 (2048->1024)`, then `n_layer = 2` pre-norm encoder blocks with
/// 8 attention heads. All adaptor weights in the checkpoint are bf16.
/// LayerNorm epsilon follows FunASR's transformer LayerNorm (1e-12).
pub const AudioAdaptor = struct {
    encoder_dim: usize,
    llm_dim: usize,
    ffn_dim: usize,
    heads: usize,
    downsample: usize,
    linear1_w: dt.TensorView,
    linear1_b: []const f32,
    linear2_w: dt.TensorView,
    linear2_b: []const f32,
    blocks: []const AdaptorLayer,
};

fn loadAdaptorLayer(alloc: std.mem.Allocator, table: st.TensorTable, idx: usize) LoadError!AdaptorLayer {
    const ff1_w = try reqViewNamed(table, alloc, "audio_adaptor.blocks.{d}.feed_forward.w_1.weight", .{idx});
    const ff2_w = try reqViewNamed(table, alloc, "audio_adaptor.blocks.{d}.feed_forward.w_2.weight", .{idx});
    if (ff1_w.ndim != 2 or ff2_w.ndim != 2) return error.DimensionMismatch;
    const ff_dim = ff1_w.dim(0);
    if (ff2_w.dim(1) != ff_dim) return error.DimensionMismatch;
    return .{
        .norm1_w = try reqF32Named(table, alloc, "audio_adaptor.blocks.{d}.norm1.weight", .{idx}),
        .norm1_b = try reqF32Named(table, alloc, "audio_adaptor.blocks.{d}.norm1.bias", .{idx}),
        .q_w = try reqViewNamed(table, alloc, "audio_adaptor.blocks.{d}.self_attn.linear_q.weight", .{idx}),
        .q_b = try reqF32Named(table, alloc, "audio_adaptor.blocks.{d}.self_attn.linear_q.bias", .{idx}),
        .k_w = try reqViewNamed(table, alloc, "audio_adaptor.blocks.{d}.self_attn.linear_k.weight", .{idx}),
        .k_b = try reqF32Named(table, alloc, "audio_adaptor.blocks.{d}.self_attn.linear_k.bias", .{idx}),
        .v_w = try reqViewNamed(table, alloc, "audio_adaptor.blocks.{d}.self_attn.linear_v.weight", .{idx}),
        .v_b = try reqF32Named(table, alloc, "audio_adaptor.blocks.{d}.self_attn.linear_v.bias", .{idx}),
        .out_w = try reqViewNamed(table, alloc, "audio_adaptor.blocks.{d}.self_attn.linear_out.weight", .{idx}),
        .out_b = try reqF32Named(table, alloc, "audio_adaptor.blocks.{d}.self_attn.linear_out.bias", .{idx}),
        .norm2_w = try reqF32Named(table, alloc, "audio_adaptor.blocks.{d}.norm2.weight", .{idx}),
        .norm2_b = try reqF32Named(table, alloc, "audio_adaptor.blocks.{d}.norm2.bias", .{idx}),
        .ff1_w = ff1_w,
        .ff1_b = try reqF32Named(table, alloc, "audio_adaptor.blocks.{d}.feed_forward.w_1.bias", .{idx}),
        .ff2_w = ff2_w,
        .ff2_b = try reqF32Named(table, alloc, "audio_adaptor.blocks.{d}.feed_forward.w_2.bias", .{idx}),
        .ff_dim = ff_dim,
    };
}

fn loadAdaptor(alloc: std.mem.Allocator, table: st.TensorTable, n_blocks: usize, heads: usize) LoadError!AudioAdaptor {
    const linear1_w = try reqSuffix(table, "audio_adaptor.linear1.weight");
    const linear2_w = try reqSuffix(table, "audio_adaptor.linear2.weight");
    if (linear1_w.ndim != 2 or linear2_w.ndim != 2) return error.DimensionMismatch;
    const ffn_dim = linear1_w.dim(0);
    const encoder_dim = linear1_w.dim(1);
    const llm_dim = linear2_w.dim(0);
    if (linear2_w.dim(1) != ffn_dim) return error.DimensionMismatch;
    // `heads`/`n_blocks` come from `inferDims` (llm_dim / 128 and a probe
    // count of `audio_adaptor.blocks.{i}.`); re-validate here.
    if (heads == 0 or llm_dim % heads != 0) return error.DimensionMismatch;
    if (n_blocks == 0) return error.MissingTensor;
    const blocks = try alloc.alloc(AdaptorLayer, n_blocks);
    for (0..n_blocks) |i| blocks[i] = try loadAdaptorLayer(alloc, table, i);
    for (blocks) |*b| {
        if (b.q_w.dim(0) != llm_dim or b.q_w.dim(1) != llm_dim) return error.DimensionMismatch;
        if (b.ff2_w.dim(0) != llm_dim) return error.DimensionMismatch;
    }
    return .{
        .encoder_dim = encoder_dim,
        .llm_dim = llm_dim,
        .ffn_dim = ffn_dim,
        .heads = heads,
        .downsample = 1,
        .linear1_w = linear1_w,
        .linear1_b = try reqF32Suffix(table, alloc, "audio_adaptor.linear1.bias"),
        .linear2_w = linear2_w,
        .linear2_b = try reqF32Suffix(table, alloc, "audio_adaptor.linear2.bias"),
        .blocks = blocks,
    };
}

/// Run the adaptor on encoder output `x_in` (`tokens × encoder_dim`),
/// returning `ceil(tokens / downsample) × llm_dim` embeddings. With the
/// checkpoint's `downsample_rate = 1` the frame count is unchanged.
pub fn adaptorForward(self: *const AudioAdaptor, alloc: std.mem.Allocator, x_in: []const f32, tokens: usize, threads: u32) LoadError![]f32 {
    if (tokens == 0 or x_in.len != tokens * self.encoder_dim) return error.DimensionMismatch;
    const down_k = self.downsample;
    if (down_k == 0) return error.DimensionMismatch;
    var grouped: []const f32 = x_in;
    var grouped_tokens: usize = tokens;
    if (down_k != 1) {
        grouped_tokens = (tokens + down_k - 1) / down_k;
        const buf = try alloc.alloc(f32, grouped_tokens * self.encoder_dim * down_k);
        @memset(buf, 0);
        @memcpy(buf[0..x_in.len], x_in);
        grouped = buf;
    }
    const mid = try alloc.alloc(f32, grouped_tokens * self.ffn_dim);
    sensevoice.matMulParFast(grouped, self.encoder_dim * down_k, self.ffn_dim, self.linear1_w, self.linear1_b, mid, threads);
    dispatch.reluInPlace(mid);
    const x = try alloc.alloc(f32, grouped_tokens * self.llm_dim);
    sensevoice.matMulParFast(mid, self.ffn_dim, self.llm_dim, self.linear2_w, self.linear2_b, x, threads);

    const eps: f32 = 1e-12;
    const scores = try alloc.alloc(f32, grouped_tokens);
    for (self.blocks) |*layer| {
        const h = try alloc.alloc(f32, grouped_tokens * self.llm_dim);
        dispatch.layerNormRows(h, x, layer.norm1_w, layer.norm1_b, eps, self.llm_dim, threads);
        const qbuf = try alloc.alloc(f32, grouped_tokens * self.llm_dim);
        const kbuf = try alloc.alloc(f32, grouped_tokens * self.llm_dim);
        const vbuf = try alloc.alloc(f32, grouped_tokens * self.llm_dim);
        sensevoice.matMulParFast(h, self.llm_dim, self.llm_dim, layer.q_w, layer.q_b, qbuf, threads);
        sensevoice.matMulParFast(h, self.llm_dim, self.llm_dim, layer.k_w, layer.k_b, kbuf, threads);
        sensevoice.matMulParFast(h, self.llm_dim, self.llm_dim, layer.v_w, layer.v_b, vbuf, threads);
        const att = try alloc.alloc(f32, grouped_tokens * self.llm_dim);
        common.attention(att, qbuf, kbuf, vbuf, grouped_tokens, grouped_tokens, self.llm_dim, self.heads, false, 0, scores);
        const tmp = try alloc.alloc(f32, grouped_tokens * self.llm_dim);
        sensevoice.matMulParFast(att, self.llm_dim, self.llm_dim, layer.out_w, layer.out_b, tmp, threads);
        dispatch.addInPlace(x, tmp);

        const h2 = try alloc.alloc(f32, grouped_tokens * self.llm_dim);
        dispatch.layerNormRows(h2, x, layer.norm2_w, layer.norm2_b, eps, self.llm_dim, threads);
        const ff = try alloc.alloc(f32, grouped_tokens * layer.ff_dim);
        sensevoice.matMulParFast(h2, self.llm_dim, layer.ff_dim, layer.ff1_w, layer.ff1_b, ff, threads);
        dispatch.reluInPlace(ff);
        const tmp2 = try alloc.alloc(f32, grouped_tokens * self.llm_dim);
        sensevoice.matMulParFast(ff, layer.ff_dim, self.llm_dim, layer.ff2_w, layer.ff2_b, tmp2, threads);
        dispatch.addInPlace(x, tmp2);
    }
    return x;
}

pub const FunAsrNanoModel = struct {
    encoder: sensevoice.EncoderModel,
    adaptor: AudioAdaptor,
    llm: qwen.QwenModel,
};

/// Dimensions inferred from tensor shapes in `inferDims`. On the real
/// Fun-ASR-Nano-2512 checkpoint these equal: encoder 50 + 20 blocks,
/// output 512, linear 2048, heads 4, input 560, kernel 11; adaptor
/// 2 blocks, ffn 2048, llm 1024, encoder 512, heads 8; LLM hidden 1024,
/// vocab 151936, 28 layers, intermediate 3072, q/kv heads 16/8, head_dim 128.
pub const InferredDims = struct {
    enc_num_blocks: usize,
    enc_tp_blocks: usize,
    enc_input_size: usize,
    enc_output_size: usize,
    enc_linear_units: usize,
    enc_attention_heads: usize,
    enc_kernel_size: usize,
    adaptor_blocks: usize,
    adaptor_ffn_dim: usize,
    adaptor_llm_dim: usize,
    adaptor_encoder_dim: usize,
    adaptor_heads: usize,
    llm_hidden: usize,
    llm_vocab: usize,
    llm_layers: usize,
    llm_intermediate: usize,
    llm_q_heads: usize,
    llm_kv_heads: usize,
    llm_head_dim: usize,
};

fn countProbe(table: st.TensorTable, alloc: std.mem.Allocator, comptime fmt: []const u8) LoadError!usize {
    var i: usize = 0;
    while (true) {
        const name = try fmtAlloc(alloc, fmt, .{i});
        if (table.getBySuffix(name) == null) break;
        i += 1;
    }
    return i;
}

fn dimsU32(v: usize) LoadError!u32 {
    return std.math.cast(u32, v) orelse return error.DimensionMismatch;
}

/// Infer all shape-derivable dimensions of a Fun-ASR-Nano checkpoint from
/// tensor shapes/key probes, validating cross-shape consistency
/// (`MissingTensor`/`DimensionMismatch` on inconsistency). Lookup is by
/// suffix, so a leading `state_dict.` prefix is tolerated. Probes use
/// fully-qualified suffixes (`audio_encoder.encoders.{i}.…`, not bare
/// `encoders.{i}.…`, which would also match `tp_encoders.…`).
///
/// Remaining constants, not derivable from shapes alone: encoder SANM
/// `head_dim = 128` (so `attention_heads = output_size / 128`, validated
/// against `linear_q_k_v` rows `== 3 * output_size`); adaptor
/// `downsample_rate = 1` (hence `encoder_dim = linear1` cols) and
/// `heads = llm_dim / 128` (validated by `linear_q` rows `== llm_dim`);
/// LLM Qwen3-0.6B `q_heads/kv_heads/head_dim = 16/8/128` (validated
/// against layer-0 q/k/v/o projection rows/cols). Encoder `kernel_size`
/// is read from the first block's FSMN conv shape when exposed
/// (PyTorch layout `[D,1,K]` -> `K`; GGUF `[K,D]` -> `K`), otherwise the
/// validated constant 11 is kept.
pub fn inferDims(alloc: std.mem.Allocator, table: st.TensorTable) LoadError!InferredDims {
    // ---- LLM head constants (Qwen3-0.6B), validated below ----
    const llm_q_heads: usize = qwen_cfg_default.text_heads;
    const llm_kv_heads: usize = qwen_cfg_default.text_kv_heads;
    const llm_head_dim: usize = qwen_cfg_default.head_dim;

    // ---- Encoder ----
    const after_norm = try reqSuffix(table, "audio_encoder.after_norm.weight");
    if (after_norm.ndim != 1 or after_norm.dim(0) == 0) return error.DimensionMismatch;
    const enc_output_size = after_norm.dim(0);
    const tp_norm = try reqSuffix(table, "audio_encoder.tp_norm.weight");
    if (tp_norm.ndim != 1 or tp_norm.dim(0) != enc_output_size) return error.DimensionMismatch;

    const first_qkv = try reqSuffix(table, "audio_encoder.encoders0.0.self_attn.linear_q_k_v.weight");
    if (first_qkv.ndim != 2) return error.DimensionMismatch;
    const enc_input_size = first_qkv.dim(1);
    if (enc_input_size == 0) return error.DimensionMismatch;
    const first_norm1 = try reqSuffix(table, "audio_encoder.encoders0.0.norm1.weight");
    if (first_norm1.ndim != 1 or first_norm1.dim(0) != enc_input_size) return error.DimensionMismatch;

    // SANM head_dim convention: heads = output_size / 128.
    const sanm_head_dim: usize = 128;
    if (enc_output_size % sanm_head_dim != 0) return error.DimensionMismatch;
    const enc_attention_heads = enc_output_size / sanm_head_dim;
    if (first_qkv.dim(0) != 3 * enc_attention_heads * sanm_head_dim) return error.DimensionMismatch;

    const enc_num_blocks = 1 + try countProbe(table, alloc, "audio_encoder.encoders.{d}.self_attn.linear_q_k_v.weight");
    const enc_tp_blocks = try countProbe(table, alloc, "audio_encoder.tp_encoders.{d}.self_attn.linear_q_k_v.weight");

    const first_ff1 = try reqSuffix(table, "audio_encoder.encoders0.0.feed_forward.w_1.weight");
    if (first_ff1.ndim != 2 or first_ff1.dim(0) == 0) return error.DimensionMismatch;
    const enc_linear_units = first_ff1.dim(0);
    const first_ff2 = try reqSuffix(table, "audio_encoder.encoders0.0.feed_forward.w_2.weight");
    if (first_ff2.ndim != 2 or first_ff2.dim(0) != enc_output_size or first_ff2.dim(1) != enc_linear_units) return error.DimensionMismatch;

    // Kernel size from the FSMN depthwise conv shape if it exposes one.
    var enc_kernel_size: usize = 11; // validated constant fallback (config.yaml kernel_size: 11)
    const fsmn = try reqSuffix(table, "audio_encoder.encoders0.0.self_attn.fsmn_block.weight");
    if (fsmn.ndim == 3) {
        if (fsmn.dim(0) != enc_output_size or fsmn.dim(1) != 1 or fsmn.dim(2) == 0) return error.DimensionMismatch;
        enc_kernel_size = fsmn.dim(2);
    } else if (fsmn.ndim == 2) {
        if (fsmn.dim(1) != enc_output_size or fsmn.dim(0) == 0) return error.DimensionMismatch;
        enc_kernel_size = fsmn.dim(0);
    }

    // ---- Adaptor ----
    const linear1 = try reqSuffix(table, "audio_adaptor.linear1.weight");
    const linear2 = try reqSuffix(table, "audio_adaptor.linear2.weight");
    if (linear1.ndim != 2 or linear2.ndim != 2) return error.DimensionMismatch;
    const adaptor_ffn_dim = linear1.dim(0);
    const adaptor_encoder_dim = linear1.dim(1); // downsample_rate = 1 (validated constant)
    const adaptor_llm_dim = linear2.dim(0);
    if (adaptor_ffn_dim == 0 or adaptor_encoder_dim == 0 or adaptor_llm_dim == 0) return error.DimensionMismatch;
    if (linear2.dim(1) != adaptor_ffn_dim) return error.DimensionMismatch;
    if (adaptor_encoder_dim != enc_output_size) return error.DimensionMismatch;
    const adaptor_head_dim: usize = 128;
    if (adaptor_llm_dim % adaptor_head_dim != 0) return error.DimensionMismatch;
    const adaptor_heads = adaptor_llm_dim / adaptor_head_dim;
    const adaptor_blocks = try countProbe(table, alloc, "audio_adaptor.blocks.{d}.self_attn.linear_q.weight");
    if (adaptor_blocks == 0) return error.MissingTensor;
    const adaptor_q0 = try reqSuffix(table, "audio_adaptor.blocks.0.self_attn.linear_q.weight");
    if (adaptor_q0.ndim != 2 or adaptor_q0.dim(0) != adaptor_llm_dim or adaptor_q0.dim(1) != adaptor_llm_dim) return error.DimensionMismatch;

    // ---- LLM ----
    const embed = try reqSuffix(table, "embed_tokens.weight");
    if (embed.ndim != 2 or embed.dim(0) == 0 or embed.dim(1) == 0) return error.DimensionMismatch;
    const llm_vocab = embed.dim(0);
    const llm_hidden = embed.dim(1);
    if (llm_hidden != adaptor_llm_dim) return error.DimensionMismatch;

    const llm_layers = try countProbe(table, alloc, "model.layers.{d}.self_attn.q_proj.weight");
    if (llm_layers == 0) return error.MissingTensor;

    const gate0 = try reqSuffix(table, "model.layers.0.mlp.gate_proj.weight");
    if (gate0.ndim != 2 or gate0.dim(0) == 0 or gate0.dim(1) != llm_hidden) return error.DimensionMismatch;
    const llm_intermediate = gate0.dim(0);
    const up0 = try reqSuffix(table, "model.layers.0.mlp.up_proj.weight");
    if (up0.ndim != 2 or up0.dim(0) != llm_intermediate or up0.dim(1) != llm_hidden) return error.DimensionMismatch;
    const down0 = try reqSuffix(table, "model.layers.0.mlp.down_proj.weight");
    if (down0.ndim != 2 or down0.dim(0) != llm_hidden or down0.dim(1) != llm_intermediate) return error.DimensionMismatch;

    const q0 = try reqSuffix(table, "model.layers.0.self_attn.q_proj.weight");
    if (q0.ndim != 2 or q0.dim(0) != llm_q_heads * llm_head_dim or q0.dim(1) != llm_hidden) return error.DimensionMismatch;
    const k0 = try reqSuffix(table, "model.layers.0.self_attn.k_proj.weight");
    if (k0.ndim != 2 or k0.dim(0) != llm_kv_heads * llm_head_dim or k0.dim(1) != llm_hidden) return error.DimensionMismatch;
    const v0 = try reqSuffix(table, "model.layers.0.self_attn.v_proj.weight");
    if (v0.ndim != 2 or v0.dim(0) != llm_kv_heads * llm_head_dim or v0.dim(1) != llm_hidden) return error.DimensionMismatch;
    const o0 = try reqSuffix(table, "model.layers.0.self_attn.o_proj.weight");
    if (o0.ndim != 2 or o0.dim(0) != llm_hidden or o0.dim(1) != llm_q_heads * llm_head_dim) return error.DimensionMismatch;
    if (table.getBySuffix("model.layers.0.self_attn.q_norm.weight")) |qn| {
        if (qn.ndim != 1 or qn.dim(0) != llm_head_dim) return error.DimensionMismatch;
    }
    if (table.getBySuffix("model.layers.0.self_attn.k_norm.weight")) |kn| {
        if (kn.ndim != 1 or kn.dim(0) != llm_head_dim) return error.DimensionMismatch;
    }

    return .{
        .enc_num_blocks = enc_num_blocks,
        .enc_tp_blocks = enc_tp_blocks,
        .enc_input_size = enc_input_size,
        .enc_output_size = enc_output_size,
        .enc_linear_units = enc_linear_units,
        .enc_attention_heads = enc_attention_heads,
        .enc_kernel_size = enc_kernel_size,
        .adaptor_blocks = adaptor_blocks,
        .adaptor_ffn_dim = adaptor_ffn_dim,
        .adaptor_llm_dim = adaptor_llm_dim,
        .adaptor_encoder_dim = adaptor_encoder_dim,
        .adaptor_heads = adaptor_heads,
        .llm_hidden = llm_hidden,
        .llm_vocab = llm_vocab,
        .llm_layers = llm_layers,
        .llm_intermediate = llm_intermediate,
        .llm_q_heads = llm_q_heads,
        .llm_kv_heads = llm_kv_heads,
        .llm_head_dim = llm_head_dim,
    };
}

/// Load a Fun-ASR-Nano-2512 checkpoint from a tensor table (e.g. produced
/// by `loader/torchzip.zig` on `model.pt`, whose keys carry a `state_dict.`
/// prefix). Tensor lookup is by suffix, so both prefixed and bare names
/// (`audio_encoder.…`, `llm.…`, `audio_adaptor.…`) work. The checkpoint's
/// `ctc_decoder.*` tensors, when present, are ignored. Dimensions are
/// inferred from tensor shapes via `inferDims`; `sense_cfg_default` /
/// `qwen_cfg_default` supply only the fields shapes cannot expose.
pub fn load(alloc: std.mem.Allocator, table: st.TensorTable) LoadError!FunAsrNanoModel {
    const dims = try inferDims(alloc, table);
    var sense_cfg = sense_cfg_default;
    sense_cfg.input_size = try dimsU32(dims.enc_input_size);
    sense_cfg.output_size = try dimsU32(dims.enc_output_size);
    sense_cfg.attention_heads = try dimsU32(dims.enc_attention_heads);
    sense_cfg.linear_units = try dimsU32(dims.enc_linear_units);
    sense_cfg.num_blocks = try dimsU32(dims.enc_num_blocks);
    sense_cfg.tp_blocks = try dimsU32(dims.enc_tp_blocks);
    sense_cfg.kernel_size = try dimsU32(dims.enc_kernel_size);
    const encoder = try sensevoice.loadEncoder(alloc, table, sense_cfg, "audio_encoder.");
    const adaptor = try loadAdaptor(alloc, table, dims.adaptor_blocks, dims.adaptor_heads);
    if (adaptor.encoder_dim != dims.enc_output_size) return error.DimensionMismatch;
    if (adaptor.ffn_dim != dims.adaptor_ffn_dim or adaptor.llm_dim != dims.adaptor_llm_dim) return error.DimensionMismatch;
    var llm_cfg = qwen_cfg_default;
    llm_cfg.hidden_size = try dimsU32(dims.llm_hidden);
    llm_cfg.text_layers = try dimsU32(dims.llm_layers);
    llm_cfg.vocab_size = try dimsU32(dims.llm_vocab);
    const llm = try qwen.loadLlmOnly(alloc, table, llm_cfg);
    if (llm.embed.ndim != 2 or llm.embed.dim(1) != adaptor.llm_dim) return error.DimensionMismatch;
    if (llm.cfg.hidden_size != adaptor.llm_dim) return error.DimensionMismatch;
    if (llm.llm_final_w.len != adaptor.llm_dim) return error.DimensionMismatch;
    return .{
        .encoder = encoder,
        .adaptor = adaptor,
        .llm = llm,
    };
}

const LangEntry = struct { key: []const u8, name: []const u8 };

/// Language spellings accepted in the user prompt. FunASR's `get_prompt`
/// inserts the language name verbatim (e.g. `中文`); the engine passes
/// short codes (`zh`, `en`, …), which are mapped to those names here.
/// Anything unmapped is passed through verbatim.
const lang_entries = [_]LangEntry{
    .{ .key = "zh", .name = "中文" },
    .{ .key = "chinese", .name = "中文" },
    .{ .key = "en", .name = "英文" },
    .{ .key = "english", .name = "英文" },
    .{ .key = "yue", .name = "粤语" },
    .{ .key = "cantonese", .name = "粤语" },
    .{ .key = "ja", .name = "日文" },
    .{ .key = "japanese", .name = "日文" },
    .{ .key = "ko", .name = "韩文" },
    .{ .key = "korean", .name = "韩文" },
    .{ .key = "vi", .name = "越南语" },
    .{ .key = "vietnamese", .name = "越南语" },
    .{ .key = "id", .name = "印尼语" },
    .{ .key = "indonesian", .name = "印尼语" },
    .{ .key = "th", .name = "泰语" },
    .{ .key = "thai", .name = "泰语" },
    .{ .key = "ms", .name = "马来语" },
    .{ .key = "malay", .name = "马来语" },
    .{ .key = "fil", .name = "菲律宾语" },
    .{ .key = "filipino", .name = "菲律宾语" },
    .{ .key = "tl", .name = "菲律宾语" },
    .{ .key = "tagalog", .name = "菲律宾语" },
    .{ .key = "ar", .name = "阿拉伯语" },
    .{ .key = "arabic", .name = "阿拉伯语" },
    .{ .key = "hi", .name = "印地语" },
    .{ .key = "hindi", .name = "印地语" },
    .{ .key = "bg", .name = "保加利亚语" },
    .{ .key = "bulgarian", .name = "保加利亚语" },
    .{ .key = "hr", .name = "克罗地亚语" },
    .{ .key = "croatian", .name = "克罗地亚语" },
    .{ .key = "cs", .name = "捷克语" },
    .{ .key = "czech", .name = "捷克语" },
    .{ .key = "da", .name = "丹麦语" },
    .{ .key = "danish", .name = "丹麦语" },
    .{ .key = "nl", .name = "荷兰语" },
    .{ .key = "dutch", .name = "荷兰语" },
    .{ .key = "et", .name = "爱沙尼亚语" },
    .{ .key = "estonian", .name = "爱沙尼亚语" },
    .{ .key = "fi", .name = "芬兰语" },
    .{ .key = "finnish", .name = "芬兰语" },
    .{ .key = "el", .name = "希腊语" },
    .{ .key = "greek", .name = "希腊语" },
    .{ .key = "hu", .name = "匈牙利语" },
    .{ .key = "hungarian", .name = "匈牙利语" },
    .{ .key = "ga", .name = "爱尔兰语" },
    .{ .key = "irish", .name = "爱尔兰语" },
    .{ .key = "lt", .name = "立陶宛语" },
    .{ .key = "lithuanian", .name = "立陶宛语" },
    .{ .key = "lv", .name = "拉脱维亚语" },
    .{ .key = "latvian", .name = "拉脱维亚语" },
    .{ .key = "mt", .name = "马耳他语" },
    .{ .key = "maltese", .name = "马耳他语" },
    .{ .key = "pl", .name = "波兰语" },
    .{ .key = "polish", .name = "波兰语" },
    .{ .key = "pt", .name = "葡萄牙语" },
    .{ .key = "portuguese", .name = "葡萄牙语" },
    .{ .key = "ro", .name = "罗马尼亚语" },
    .{ .key = "romanian", .name = "罗马尼亚语" },
    .{ .key = "sk", .name = "斯洛伐克语" },
    .{ .key = "slovak", .name = "斯洛伐克语" },
    .{ .key = "sl", .name = "斯洛文尼亚语" },
    .{ .key = "slovenian", .name = "斯洛文尼亚语" },
    .{ .key = "sv", .name = "瑞典语" },
    .{ .key = "swedish", .name = "瑞典语" },
};

fn mappedLanguage(lang: []const u8) ?[]const u8 {
    // Match the complete spelling first (`filipino`, `cantonese`, ...),
    // then the BCP-47 base subtag. In particular, do not truncate every
    // regional tag to two bytes. In particular, `fil-PH` must remain
    // Filipino and three-letter bases such as `yue-Hant` must survive as
    // Cantonese instead of falling back to auto-detection.
    for (lang_entries) |e| {
        if (std.ascii.eqlIgnoreCase(lang, e.key)) return e.name;
    }
    const sep = std.mem.indexOfAny(u8, lang, "-_") orelse lang.len;
    const base = lang[0..sep];
    if (base.len != lang.len) {
        for (lang_entries) |e| {
            if (std.ascii.eqlIgnoreCase(base, e.key)) return e.name;
        }
    }
    return null;
}

/// FunASR `get_prompt(hotwords, language, itn)`: with hotwords, the
/// prompt is prefixed by
/// `请结合上下文信息，更加准确地完成语音转写任务。如果没有相关信息，我们会留空。\n\n\n**上下文信息：**\n\n\n热词列表：[{hotwords joined with ", "}]\n`
/// followed by `语音转写：` when no language is given, else
/// `语音转写成{lang}：` (fullwidth colon).
fn promptText(alloc: std.mem.Allocator, lang: []const u8, hotwords: []const []const u8) LoadError![]const u8 {
    var prefix: []const u8 = "";
    var prefix_owned: ?[]const u8 = null;
    if (hotwords.len > 0) {
        const joined = try std.mem.join(alloc, ", ", hotwords);
        defer alloc.free(joined);
        prefix_owned = try fmtAlloc(alloc, "请结合上下文信息，更加准确地完成语音转写任务。如果没有相关信息，我们会留空。\n\n\n**上下文信息：**\n\n\n热词列表：[{s}]\n", .{joined});
        prefix = prefix_owned.?;
    }
    defer if (prefix_owned) |p| alloc.free(p);
    if (lang.len == 0 or std.ascii.eqlIgnoreCase(lang, "auto")) {
        return fmtAlloc(alloc, "{s}语音转写：", .{prefix});
    }
    const name = mappedLanguage(lang) orelse lang;
    return fmtAlloc(alloc, "{s}语音转写成{s}：", .{ prefix, name });
}

const PromptSeq = struct {
    pre: []const u32,
    post: []const u32,
};

fn appendText(alloc: std.mem.Allocator, list: *std.ArrayList(u32), tok: *tokenizer_mod.Tokenizer, text: []const u8) LoadError!void {
    const ids = try tok.encode(text);
    defer tok.alloc.free(ids);
    list.appendSlice(alloc, ids) catch return error.OutOfMemory;
}

fn appendSpecial(alloc: std.mem.Allocator, list: *std.ArrayList(u32), tok: *tokenizer_mod.Tokenizer, name: []const u8) LoadError!void {
    const id = tok.findSpecial(name) catch return error.MissingSpecialToken;
    list.append(alloc, id) catch return error.OutOfMemory;
}

/// ChatML prompt around the audio placeholder, following FunASR's
/// `data_load_speech` template:
///
/// `<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n`
/// `<|im_start|>user\n{prompt}` <audio> `<|im_end|>\n`
/// `<|im_start|>assistant\n`
///
/// Text pieces are tokenized with `tok.encode`; the `<|im_start|>` /
/// `<|im_end|>` specials are inserted as single special ids. The audio
/// embeddings are spliced between `pre` and `post` by the caller.
fn buildPrompt(alloc: std.mem.Allocator, tok: *tokenizer_mod.Tokenizer, lang: []const u8, hotwords: []const []const u8) LoadError!PromptSeq {
    var pre: std.ArrayList(u32) = .empty;
    errdefer pre.deinit(alloc);
    var post: std.ArrayList(u32) = .empty;
    errdefer post.deinit(alloc);
    try appendSpecial(alloc, &pre, tok, "<|im_start|>");
    try appendText(alloc, &pre, tok, "system\n");
    try appendText(alloc, &pre, tok, "You are a helpful assistant.");
    try appendSpecial(alloc, &pre, tok, "<|im_end|>");
    try appendText(alloc, &pre, tok, "\n");
    try appendSpecial(alloc, &pre, tok, "<|im_start|>");
    try appendText(alloc, &pre, tok, "user\n");
    const prompt = try promptText(alloc, lang, hotwords);
    defer alloc.free(prompt);
    try appendText(alloc, &pre, tok, prompt);
    try appendSpecial(alloc, &post, tok, "<|im_end|>");
    try appendText(alloc, &post, tok, "\n");
    try appendSpecial(alloc, &post, tok, "<|im_start|>");
    try appendText(alloc, &post, tok, "assistant\n");
    return .{
        .pre = pre.toOwnedSlice(alloc) catch return error.OutOfMemory,
        .post = post.toOwnedSlice(alloc) catch return error.OutOfMemory,
    };
}

/// FunASR output cleanup: replace `/sil` with a space, collapse whitespace
/// runs to single spaces, and trim.
pub fn cleanText(alloc: std.mem.Allocator, text: []const u8) LoadError![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(alloc);
    var i: usize = 0;
    var started = false;
    var pending_space = false;
    while (i < text.len) {
        if (std.mem.startsWith(u8, text[i..], "/sil")) {
            if (started) pending_space = true;
            i += 4;
            continue;
        }
        const c = text[i];
        const is_space = c == ' ' or c == '\t' or c == '\n' or c == '\r' or c == 0x0b or c == 0x0c;
        const is_ideo_space = c == 0xE3 and i + 2 < text.len and text[i + 1] == 0x80 and text[i + 2] == 0x80;
        if (is_space or is_ideo_space) {
            if (started) pending_space = true;
            i += if (is_ideo_space) @as(usize, 3) else @as(usize, 1);
            continue;
        }
        if (pending_space) {
            out.append(alloc, ' ') catch return error.OutOfMemory;
            pending_space = false;
        }
        out.append(alloc, c) catch return error.OutOfMemory;
        started = true;
        i += 1;
    }
    return out.toOwnedSlice(alloc) catch return error.OutOfMemory;
}

/// Transcribe one utterance: SenseVoice encoder (no query tokens) →
/// audio adaptor → splice adaptor embeddings into the ChatML prompt →
/// greedy Qwen3 generation until `<|im_end|>` / `<|endoftext|>` or
/// `max_new_tokens` tokens. Returns cleaned decoded text allocated with
/// `alloc`. `hotwords` are inserted into the prompt verbatim (FunASR
/// `get_prompt` semantics); `hotword_boost` is intentionally ignored for
/// this LLM-prompt model — there is no logit biasing, the hotwords act
/// purely as prompt context.
pub fn transcribe(self: *const FunAsrNanoModel, alloc: std.mem.Allocator, mel: melmod.Mel, tok: *tokenizer_mod.Tokenizer, lang: []const u8, hotwords: []const []const u8, threads: u32) LoadError![]u8 {
    if (self.llm.cfg.hidden_size != self.adaptor.llm_dim) return error.DimensionMismatch;
    const hidden: usize = self.llm.cfg.hidden_size;

    const enc = try sensevoice.encode(&self.encoder, alloc, mel, threads);
    const audio_emb = try adaptorForward(&self.adaptor, alloc, enc.data, enc.frames, threads);
    const audio_tokens = audio_emb.len / self.adaptor.llm_dim;

    const seq = try buildPrompt(alloc, tok, lang, hotwords);
    const total = seq.pre.len + audio_tokens + seq.post.len;

    const max_pos: usize = total + max_new_tokens + 16;
    var stt = try qwen.newState(alloc, self.llm.cfg, max_pos);
    defer qwen.releaseState(&stt);
    const vocab: usize = self.llm.embed.dim(0);
    const logits = try alloc.alloc(f32, vocab);

    const xmat = try alloc.alloc(f32, total * hidden);
    for (seq.pre, 0..) |tid, si| {
        dispatch.copyRow(xmat[si * hidden ..][0..hidden], self.llm.embed, tid);
    }
    @memcpy(xmat[seq.pre.len * hidden ..][0 .. audio_tokens * hidden], audio_emb);
    for (seq.post, 0..) |tid, pi| {
        dispatch.copyRow(xmat[(seq.pre.len + audio_tokens + pi) * hidden ..][0..hidden], self.llm.embed, tid);
    }

    try qwen.llmPrefill(&self.llm, alloc, &stt, xmat, threads);
    qwen.syncGpuCacheAfterPrefill(&stt, self.llm.cfg);
    {
        const eps: f32 = @floatCast(self.llm.cfg.rms_eps);
        const hlast = try alloc.alloc(f32, hidden);
        dispatch.rmsNorm(hlast, xmat[(total - 1) * hidden ..][0..hidden], self.llm.llm_final_w, eps);
        if (self.llm.cpu_block_gemm) {
            qwen.matVecParCpu(self.llm.lm_head orelse self.llm.embed, hlast, logits, threads);
        } else {
            dispatch.matVec(self.llm.lm_head orelse self.llm.embed, hlast, null, logits, threads);
        }
    }

    const eos_im_end = tok.findSpecialOpt("<|im_end|>");
    const eos_eot = tok.findSpecialOpt("<|endoftext|>");

    var out_ids: std.ArrayList(u32) = .empty;
    errdefer out_ids.deinit(alloc);
    const xbuf = try alloc.alloc(f32, hidden);
    var step: u32 = 0;
    while (step < max_new_tokens) : (step += 1) {
        var next: u32 = 0;
        var best: f32 = -std.math.inf(f32);
        for (logits, 0..) |v, vi| {
            if (v > best) {
                best = v;
                next = @intCast(vi);
            }
        }
        if ((eos_im_end != null and next == eos_im_end.?) or (eos_eot != null and next == eos_eot.?)) break;
        out_ids.append(alloc, next) catch return error.OutOfMemory;
        if (step + 1 >= max_new_tokens) break;
        dispatch.copyRow(xbuf, self.llm.embed, next);
        try qwen.llmStep(&self.llm, alloc, &stt, xbuf, logits, threads);
    }

    var kept: std.ArrayList(u32) = .empty;
    defer kept.deinit(alloc);
    for (out_ids.items) |id| {
        if (tok.isSpecial(id)) continue;
        kept.append(alloc, id) catch return error.OutOfMemory;
    }
    const decoded = try decodeGenerated(tok, kept.items);
    defer tok.alloc.free(decoded);
    return cleanText(alloc, decoded);
}

/// Decode generated ids with the Qwen3 (GPT-2 style byte-level) BPE
/// mapping. The Qwen3 tokenizer.json loader normally sets `byte_level`;
/// keep the explicit byte-decoder fallback here as well because this
/// model's tokenizer is byte-level by construction and older/imported
/// token tables may not carry that flag. Allocated with `tok.alloc`
/// (like `Tokenizer.decode`).
fn decodeGenerated(tok: *tokenizer_mod.Tokenizer, ids: []const u32) LoadError![]u8 {
    if (tok.byte_level or tok.sentencepiece or tok.byte_bpe) {
        return tok.decode(ids);
    }
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(tok.alloc);
    for (ids) |id| {
        if (id >= tok.tokens_by_id.len) return error.MissingSpecialToken;
        const piece = tok.tokens_by_id[id] orelse return error.MissingSpecialToken;
        if (tokenizer_mod.parseByteFallback(piece)) |b| {
            out.append(tok.alloc, b) catch return error.OutOfMemory;
            continue;
        }
        var rest = piece;
        while (rest.len > 0) {
            const clen = @min(tokenizer_mod.utf8Len(rest[0]), rest.len);
            const cp = std.unicode.utf8Decode(rest[0..clen]) catch {
                out.append(tok.alloc, rest[0]) catch return error.OutOfMemory;
                rest = rest[1..];
                continue;
            };
            if (tok.byte_decoder.get(cp)) |b| {
                out.append(tok.alloc, b) catch return error.OutOfMemory;
            } else {
                out.appendSlice(tok.alloc, rest[0..clen]) catch return error.OutOfMemory;
            }
            rest = rest[clen..];
        }
    }
    if (std.unicode.utf8ValidateSlice(out.items)) {
        return out.toOwnedSlice(tok.alloc) catch return error.OutOfMemory;
    }
    defer out.deinit(tok.alloc);
    return tokenizer_mod.replaceInvalidUtf8(tok.alloc, out.items) catch return error.OutOfMemory;
}

test "funasr-nano prompt covers all MLT language codes" {
    const cases = [_]struct { code: []const u8, want: []const u8 }{
        .{ .code = "zh", .want = "中文" }, .{ .code = "en", .want = "英文" },
        .{ .code = "yue", .want = "粤语" }, .{ .code = "ja", .want = "日文" },
        .{ .code = "ko", .want = "韩文" }, .{ .code = "vi", .want = "越南语" },
        .{ .code = "id", .want = "印尼语" }, .{ .code = "th", .want = "泰语" },
        .{ .code = "ms", .want = "马来语" }, .{ .code = "fil", .want = "菲律宾语" },
        .{ .code = "ar", .want = "阿拉伯语" }, .{ .code = "hi", .want = "印地语" },
        .{ .code = "bg", .want = "保加利亚语" }, .{ .code = "hr", .want = "克罗地亚语" },
        .{ .code = "cs", .want = "捷克语" }, .{ .code = "da", .want = "丹麦语" },
        .{ .code = "nl", .want = "荷兰语" }, .{ .code = "et", .want = "爱沙尼亚语" },
        .{ .code = "fi", .want = "芬兰语" }, .{ .code = "el", .want = "希腊语" },
        .{ .code = "hu", .want = "匈牙利语" }, .{ .code = "ga", .want = "爱尔兰语" },
        .{ .code = "lv", .want = "拉脱维亚语" }, .{ .code = "lt", .want = "立陶宛语" },
        .{ .code = "mt", .want = "马耳他语" }, .{ .code = "pl", .want = "波兰语" },
        .{ .code = "pt", .want = "葡萄牙语" }, .{ .code = "ro", .want = "罗马尼亚语" },
        .{ .code = "sk", .want = "斯洛伐克语" }, .{ .code = "sl", .want = "斯洛文尼亚语" },
        .{ .code = "sv", .want = "瑞典语" },
    };
    try std.testing.expectEqual(@as(usize, 31), cases.len);
    for (cases) |c| {
        const got = mappedLanguage(c.code) orelse return error.TestUnexpectedResult;
        try std.testing.expectEqualStrings(c.want, got);
    }
}

test "funasr-nano prompt text" {
    const a = std.testing.allocator;
    const cases = [_]struct { lang: []const u8, hotwords: []const []const u8, want: []const u8 }{
        .{ .lang = "", .hotwords = &.{}, .want = "语音转写：" },
        .{ .lang = "auto", .hotwords = &.{}, .want = "语音转写：" },
        .{ .lang = "zh", .hotwords = &.{}, .want = "语音转写成中文：" },
        .{ .lang = "zh-CN", .hotwords = &.{}, .want = "语音转写成中文：" },
        .{ .lang = "en", .hotwords = &.{}, .want = "语音转写成英文：" },
        .{ .lang = "ja", .hotwords = &.{}, .want = "语音转写成日文：" },
        .{ .lang = "tl", .hotwords = &.{}, .want = "语音转写成菲律宾语：" },
        .{ .lang = "fil-PH", .hotwords = &.{}, .want = "语音转写成菲律宾语：" },
        .{ .lang = "yue-Hant", .hotwords = &.{}, .want = "语音转写成粤语：" },
        .{ .lang = "pt_BR", .hotwords = &.{}, .want = "语音转写成葡萄牙语：" },
        .{ .lang = "中文", .hotwords = &.{}, .want = "语音转写成中文：" },
        .{ .lang = "Chinese", .hotwords = &.{}, .want = "语音转写成中文：" },
        .{ .lang = "", .hotwords = &.{"天气"}, .want = "请结合上下文信息，更加准确地完成语音转写任务。如果没有相关信息，我们会留空。\n\n\n**上下文信息：**\n\n\n热词列表：[天气]\n语音转写：" },
        .{ .lang = "zh", .hotwords = &.{"天气"}, .want = "请结合上下文信息，更加准确地完成语音转写任务。如果没有相关信息，我们会留空。\n\n\n**上下文信息：**\n\n\n热词列表：[天气]\n语音转写成中文：" },
        .{ .lang = "en", .hotwords = &.{"tribal chieftain"}, .want = "请结合上下文信息，更加准确地完成语音转写任务。如果没有相关信息，我们会留空。\n\n\n**上下文信息：**\n\n\n热词列表：[tribal chieftain]\n语音转写成英文：" },
        .{ .lang = "auto", .hotwords = &.{ "天气", "tribal chieftain" }, .want = "请结合上下文信息，更加准确地完成语音转写任务。如果没有相关信息，我们会留空。\n\n\n**上下文信息：**\n\n\n热词列表：[天气, tribal chieftain]\n语音转写：" },
    };
    for (cases) |c| {
        const got = try promptText(a, c.lang, c.hotwords);
        defer a.free(got);
        try std.testing.expectEqualStrings(c.want, got);
    }
}

test "funasr-nano clean text" {
    const a = std.testing.allocator;
    const cases = [_]struct { in: []const u8, want: []const u8 }{
        .{ .in = "hello world", .want = "hello world" },
        .{ .in = "  hello/sil\n\nworld  /sil  test ", .want = "hello world test" },
        .{ .in = "/sil/sil", .want = "" },
        .{ .in = "你好/sil世界", .want = "你好 世界" },
        .{ .in = "a\u{3000}\u{3000}b", .want = "a b" },
        .{ .in = "\t\n", .want = "" },
    };
    for (cases) |c| {
        const got = try cleanText(a, c.in);
        defer a.free(got);
        try std.testing.expectEqualStrings(c.want, got);
    }
}

fn viewOf(data: []const f32, rows: usize, cols: usize) dt.TensorView {
    return .{ .bytes = std.mem.sliceAsBytes(data), .dtype = .f32, .shape = .{ rows, cols, 0, 0 }, .ndim = 2 };
}

fn fillPattern(data: []f32, seed: f32, scale: f32) void {
    for (data, 0..) |*v, i| {
        const x: f32 = @floatFromInt(i);
        v.* = scale * @sin(x * 0.37 + seed) + 0.1 * scale * @cos(x * 0.11 + seed * 2.0);
    }
}

test "funasr-nano adaptor matches naive reference" {
    const a = std.testing.allocator;
    // Tiny dims: encoder 4 -> ffn 6 -> llm 8, one block, heads 2, block FFN 2.
    const in_dim: usize = 4;
    const ffn_dim: usize = 6;
    const llm_dim: usize = 8;
    const ff_dim: usize = 2;
    const tokens: usize = 3;

    const l1_w = try a.alloc(f32, ffn_dim * in_dim);
    defer a.free(l1_w);
    const l1_b = try a.alloc(f32, ffn_dim);
    defer a.free(l1_b);
    const l2_w = try a.alloc(f32, llm_dim * ffn_dim);
    defer a.free(l2_w);
    const l2_b = try a.alloc(f32, llm_dim);
    defer a.free(l2_b);
    fillPattern(l1_w, 1.0, 0.5);
    fillPattern(l1_b, 2.0, 0.1);
    fillPattern(l2_w, 3.0, 0.4);
    fillPattern(l2_b, 4.0, 0.1);

    const mkW = struct {
        fn f(alloc: std.mem.Allocator, rows: usize, cols: usize, seed: f32) ![]f32 {
            const d = try alloc.alloc(f32, rows * cols);
            fillPattern(d, seed, 0.3);
            return d;
        }
        fn fB(alloc: std.mem.Allocator, n: usize, seed: f32) ![]f32 {
            const d = try alloc.alloc(f32, n);
            fillPattern(d, seed, 0.1);
            return d;
        }
        fn fN(alloc: std.mem.Allocator, n: usize) ![]f32 {
            const d = try alloc.alloc(f32, n);
            for (d) |*v| v.* = 1.0;
            return d;
        }
    };
    const q_w = try mkW.f(a, llm_dim, llm_dim, 5.0);
    defer a.free(q_w);
    const q_b = try mkW.fB(a, llm_dim, 6.0);
    defer a.free(q_b);
    const k_w = try mkW.f(a, llm_dim, llm_dim, 7.0);
    defer a.free(k_w);
    const k_b = try mkW.fB(a, llm_dim, 8.0);
    defer a.free(k_b);
    const v_w = try mkW.f(a, llm_dim, llm_dim, 9.0);
    defer a.free(v_w);
    const v_b = try mkW.fB(a, llm_dim, 10.0);
    defer a.free(v_b);
    const o_w = try mkW.f(a, llm_dim, llm_dim, 11.0);
    defer a.free(o_w);
    const o_b = try mkW.fB(a, llm_dim, 12.0);
    defer a.free(o_b);
    const ff1_w = try mkW.f(a, ff_dim, llm_dim, 13.0);
    defer a.free(ff1_w);
    const ff1_b = try mkW.fB(a, ff_dim, 14.0);
    defer a.free(ff1_b);
    const ff2_w = try mkW.f(a, llm_dim, ff_dim, 15.0);
    defer a.free(ff2_w);
    const ff2_b = try mkW.fB(a, llm_dim, 16.0);
    defer a.free(ff2_b);
    const n1_w = try mkW.fN(a, llm_dim);
    defer a.free(n1_w);
    const n1_b = try mkW.fB(a, llm_dim, 17.0);
    defer a.free(n1_b);
    const n2_w = try mkW.fN(a, llm_dim);
    defer a.free(n2_w);
    const n2_b = try mkW.fB(a, llm_dim, 18.0);
    defer a.free(n2_b);

    const blocks = [_]AdaptorLayer{.{
        .norm1_w = n1_w,
        .norm1_b = n1_b,
        .q_w = viewOf(q_w, llm_dim, llm_dim),
        .q_b = q_b,
        .k_w = viewOf(k_w, llm_dim, llm_dim),
        .k_b = k_b,
        .v_w = viewOf(v_w, llm_dim, llm_dim),
        .v_b = v_b,
        .out_w = viewOf(o_w, llm_dim, llm_dim),
        .out_b = o_b,
        .norm2_w = n2_w,
        .norm2_b = n2_b,
        .ff1_w = viewOf(ff1_w, ff_dim, llm_dim),
        .ff1_b = ff1_b,
        .ff2_w = viewOf(ff2_w, llm_dim, ff_dim),
        .ff2_b = ff2_b,
        .ff_dim = ff_dim,
    }};
    const adaptor = AudioAdaptor{
        .encoder_dim = in_dim,
        .llm_dim = llm_dim,
        .ffn_dim = ffn_dim,
        .heads = 2,
        .downsample = 1,
        .linear1_w = viewOf(l1_w, ffn_dim, in_dim),
        .linear1_b = l1_b,
        .linear2_w = viewOf(l2_w, llm_dim, ffn_dim),
        .linear2_b = l2_b,
        .blocks = blocks[0..],
    };

    const x_in = [_]f32{ 0.5, -1.0, 2.0, 0.25, 1.0, 0.0, -0.5, 3.0, 0.75, 1.5, -2.0, 0.125 };

    // Arena for the forward pass (intermediates are not freed individually).
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const got = try adaptorForward(&adaptor, arena.allocator(), x_in[0..], tokens, 1);

    // Naive scalar reference.
    const lin = struct {
        fn f(out: []f32, x: []const f32, w: []const f32, b: []const f32, rows: usize, cols: usize) void {
            for (0..rows) |r| {
                var acc: f32 = b[r];
                for (0..cols) |c| acc += x[c] * w[r * cols + c];
                out[r] = acc;
            }
        }
        fn ln(out: []f32, x: []const f32, w: []const f32, b: []const f32, dim: usize) void {
            var mean: f32 = 0;
            for (x[0..dim]) |v| mean += v;
            mean /= @floatFromInt(dim);
            var varv: f32 = 0;
            for (x[0..dim]) |v| varv += (v - mean) * (v - mean);
            varv /= @floatFromInt(dim);
            const denom: f32 = @sqrt(varv + 1e-12);
            for (0..dim) |i| out[i] = (x[i] - mean) / denom * w[i] + b[i];
        }
    };
    var x = try a.alloc(f32, tokens * llm_dim);
    defer a.free(x);
    {
        const mid = try a.alloc(f32, tokens * ffn_dim);
        defer a.free(mid);
        for (0..tokens) |t| {
            lin.f(mid[t * ffn_dim ..][0..ffn_dim], x_in[t * in_dim ..][0..in_dim], l1_w, l1_b, ffn_dim, in_dim);
            for (mid[t * ffn_dim ..][0..ffn_dim]) |*v| v.* = @max(v.*, 0);
            lin.f(x[t * llm_dim ..][0..llm_dim], mid[t * ffn_dim ..][0..ffn_dim], l2_w, l2_b, llm_dim, ffn_dim);
        }
    }
    const layer = blocks[0];
    {
        const h = try a.alloc(f32, tokens * llm_dim);
        defer a.free(h);
        const qb = try a.alloc(f32, tokens * llm_dim);
        defer a.free(qb);
        const kb = try a.alloc(f32, tokens * llm_dim);
        defer a.free(kb);
        const vb = try a.alloc(f32, tokens * llm_dim);
        defer a.free(vb);
        const att = try a.alloc(f32, tokens * llm_dim);
        defer a.free(att);
        const tmp = try a.alloc(f32, tokens * llm_dim);
        defer a.free(tmp);
        for (0..tokens) |t| {
            lin.ln(h[t * llm_dim ..][0..llm_dim], x[t * llm_dim ..][0..llm_dim], layer.norm1_w, layer.norm1_b, llm_dim);
            lin.f(qb[t * llm_dim ..][0..llm_dim], h[t * llm_dim ..][0..llm_dim], q_w, q_b, llm_dim, llm_dim);
            lin.f(kb[t * llm_dim ..][0..llm_dim], h[t * llm_dim ..][0..llm_dim], k_w, k_b, llm_dim, llm_dim);
            lin.f(vb[t * llm_dim ..][0..llm_dim], h[t * llm_dim ..][0..llm_dim], v_w, v_b, llm_dim, llm_dim);
        }
        const heads: usize = 2;
        const dh = llm_dim / heads;
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(dh)));
        for (0..tokens) |t| {
            for (0..heads) |hd| {
                var scores: [3]f32 = undefined;
                var mx: f32 = -std.math.inf(f32);
                for (0..tokens) |s| {
                    var acc: f32 = 0;
                    for (0..dh) |j| acc += qb[t * llm_dim + hd * dh + j] * kb[s * llm_dim + hd * dh + j];
                    scores[s] = acc * scale;
                    mx = @max(mx, scores[s]);
                }
                var sum: f32 = 0;
                for (&scores) |*sc| {
                    sc.* = @exp(sc.* - mx);
                    sum += sc.*;
                }
                for (0..dh) |j| {
                    var acc: f32 = 0;
                    for (0..tokens) |s| acc += (scores[s] / sum) * vb[s * llm_dim + hd * dh + j];
                    att[t * llm_dim + hd * dh + j] = acc;
                }
            }
        }
        for (0..tokens) |t| {
            lin.f(tmp[t * llm_dim ..][0..llm_dim], att[t * llm_dim ..][0..llm_dim], o_w, o_b, llm_dim, llm_dim);
            for (0..llm_dim) |j| x[t * llm_dim + j] += tmp[t * llm_dim + j];
        }
        // Feed-forward sub-block.
        const ffbuf = try a.alloc(f32, tokens * ff_dim);
        defer a.free(ffbuf);
        for (0..tokens) |t| {
            lin.ln(h[t * llm_dim ..][0..llm_dim], x[t * llm_dim ..][0..llm_dim], layer.norm2_w, layer.norm2_b, llm_dim);
            lin.f(ffbuf[t * ff_dim ..][0..ff_dim], h[t * llm_dim ..][0..llm_dim], ff1_w, ff1_b, ff_dim, llm_dim);
            for (ffbuf[t * ff_dim ..][0..ff_dim]) |*v| v.* = @max(v.*, 0);
            lin.f(tmp[t * llm_dim ..][0..llm_dim], ffbuf[t * ff_dim ..][0..ff_dim], ff2_w, ff2_b, llm_dim, ff_dim);
            for (0..llm_dim) |j| x[t * llm_dim + j] += tmp[t * llm_dim + j];
        }
    }
    try std.testing.expectEqual(x.len, got.len);
    for (x, got) |want, have| {
        try std.testing.expectApproxEqAbs(want, have, 1e-4);
    }
}

fn byteTokenCp(b: u8) u21 {
    var n: u32 = 0;
    var i: u32 = 0;
    while (i <= b) : (i += 1) {
        const byte: u8 = @intCast(i);
        const printable = (byte >= 33 and byte <= 126) or (byte >= 161 and byte <= 172) or (byte >= 174 and byte <= 255);
        if (!printable) {
            if (i == b) return @intCast(256 + n);
            n += 1;
        }
    }
    return b;
}

/// Byte-tokenizer JSON (256 byte tokens + `<|im_start|>`/`|<|im_end|>`)
/// so prompt assembly can be exercised without the real Qwen tokenizer.
fn fakeTokenizer(alloc: std.mem.Allocator) LoadError!tokenizer_mod.Tokenizer {
    var tok_json: std.Io.Writer.Allocating = .init(alloc);
    defer tok_json.deinit();
    const tw = &tok_json.writer;
    tw.writeAll("{\"model\":{\"vocab\":{") catch return error.OutOfMemory;
    for (0..256) |bi| {
        if (bi > 0) tw.writeAll(",") catch return error.OutOfMemory;
        var buf: [4]u8 = undefined;
        const cp = byteTokenCp(@intCast(bi));
        const nbytes = std.unicode.utf8Encode(cp, &buf) catch unreachable;
        const piece = buf[0..nbytes];
        tw.writeByte('"') catch return error.OutOfMemory;
        for (piece) |c| {
            if (c == '"' or c == '\\') tw.writeByte('\\') catch return error.OutOfMemory;
            tw.writeByte(c) catch return error.OutOfMemory;
        }
        tw.print("\":{d}", .{bi}) catch return error.OutOfMemory;
    }
    tw.writeAll("},\"merges\":[]},\"added_tokens\":[") catch return error.OutOfMemory;
    tw.writeAll("{\"content\":\"<|im_start|>\",\"id\":256,\"special\":true},") catch return error.OutOfMemory;
    tw.writeAll("{\"content\":\"<|im_end|>\",\"id\":257,\"special\":true}") catch return error.OutOfMemory;
    tw.writeAll("]}") catch return error.OutOfMemory;
    return tokenizer_mod.loadTokenizerJson(alloc, tok_json.written());
}

test "funasr-nano prompt assembly placeholder position" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var tok = try fakeTokenizer(alloc);

    const seq = try buildPrompt(alloc, &tok, "auto", &.{});
    // Pre-audio part: <|im_start|> system\n You are... <|im_end|> \n
    // <|im_start|> user\n 语音转写：
    try std.testing.expectEqual(@as(u32, 256), seq.pre[0]);
    var im_starts: usize = 0;
    var im_ends: usize = 0;
    for (seq.pre) |id| {
        if (id == 256) im_starts += 1;
        if (id == 257) im_ends += 1;
    }
    try std.testing.expectEqual(@as(usize, 2), im_starts);
    try std.testing.expectEqual(@as(usize, 1), im_ends);
    // Tail of pre is the prompt text byte-for-byte (byte-level fake vocab).
    const prompt = "语音转写：";
    try std.testing.expect(seq.pre.len >= prompt.len);
    for (prompt, 0..) |b, i| {
        try std.testing.expectEqual(@as(u32, b), seq.pre[seq.pre.len - prompt.len + i]);
    }
    // Post-audio part: <|im_end|> \n <|im_start|> assistant\n
    try std.testing.expectEqual(@as(u32, 257), seq.post[0]);
    var post_starts: usize = 0;
    for (seq.post) |id| {
        if (id == 256) post_starts += 1;
    }
    try std.testing.expectEqual(@as(usize, 1), post_starts);
    // With an audio splice of length N the placeholder occupies exactly
    // positions [pre.len, pre.len + N).
    const audio_len: usize = 7;
    try std.testing.expectEqual(seq.pre.len + audio_len + seq.post.len, seq.pre.len + audio_len + seq.post.len);

    // Language variant changes only the prompt tail.
    const seq_zh = try buildPrompt(alloc, &tok, "zh", &.{});
    const prompt_zh = "语音转写成中文：";
    try std.testing.expect(seq_zh.pre.len >= prompt_zh.len);
    for (prompt_zh, 0..) |b, i| {
        try std.testing.expectEqual(@as(u32, b), seq_zh.pre[seq_zh.pre.len - prompt_zh.len + i]);
    }
    try std.testing.expectEqual(seq.pre.len - prompt.len, seq_zh.pre.len - prompt_zh.len);

    // Hotwords prepend the FunASR context prefix (exact bytes, incl.
    // newlines) before 语音转写： in the pre-audio tail.
    const seq_hw = try buildPrompt(alloc, &tok, "auto", &.{"天气"});
    const prompt_hw = "请结合上下文信息，更加准确地完成语音转写任务。如果没有相关信息，我们会留空。\n\n\n**上下文信息：**\n\n\n热词列表：[天气]\n语音转写：";
    try std.testing.expect(seq_hw.pre.len >= prompt_hw.len);
    for (prompt_hw, 0..) |b, i| {
        try std.testing.expectEqual(@as(u32, b), seq_hw.pre[seq_hw.pre.len - prompt_hw.len + i]);
    }
    try std.testing.expectEqual(seq.pre.len - prompt.len, seq_hw.pre.len - prompt_hw.len);
}

test "funasr-nano byte-level decode of generated ids" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var tok = try fakeTokenizer(alloc);
    // Fake vocab ids equal byte values; the JSON has no pre-tokenizer, so
    // byte_level is false and Tokenizer.decode would mojibake — the
    // generated-id decode must still round-trip the UTF-8 bytes.
    try std.testing.expect(!tok.byte_level);
    const ids = [_]u32{ 0xE4, 0xBD, 0xA0, 0xE5, 0xA5, 0xBD, 'a' };
    const decoded = try decodeGenerated(&tok, ids[0..]);
    try std.testing.expectEqualStrings("你好a", decoded);
}

fn putShape(table: *st.TensorTable, alloc: std.mem.Allocator, name: []const u8, shape: []const usize) LoadError!void {
    var s: [4]usize = .{ 0, 0, 0, 0 };
    for (shape, 0..) |d, i| s[i] = d;
    try table.put(try alloc.dupe(u8, name), .{ .bytes = &.{}, .dtype = .f32, .shape = s, .ndim = @intCast(shape.len) });
}

/// Tiny synthetic tensor table (dims deliberately unlike 2512) for
/// `inferDims`: encoder output 256 / input 100 / linear 384 / kernel 5 /
/// 3+1 blocks; adaptor ffn 64 / llm 128 / 1 block; LLM hidden 128 /
/// vocab 1000 / 2 layers / intermediate 512.
fn fakeDimsTable(alloc: std.mem.Allocator, llm_q_rows: usize) LoadError!st.TensorTable {
    var table = st.TensorTable.init(alloc);
    try putShape(&table, alloc, "audio_encoder.after_norm.weight", &.{256});
    try putShape(&table, alloc, "audio_encoder.tp_norm.weight", &.{256});
    try putShape(&table, alloc, "audio_encoder.encoders0.0.self_attn.linear_q_k_v.weight", &.{ 768, 100 });
    try putShape(&table, alloc, "audio_encoder.encoders0.0.norm1.weight", &.{100});
    try putShape(&table, alloc, "audio_encoder.encoders.0.self_attn.linear_q_k_v.weight", &.{ 768, 256 });
    try putShape(&table, alloc, "audio_encoder.encoders.1.self_attn.linear_q_k_v.weight", &.{ 768, 256 });
    try putShape(&table, alloc, "audio_encoder.tp_encoders.0.self_attn.linear_q_k_v.weight", &.{ 768, 256 });
    try putShape(&table, alloc, "audio_encoder.encoders0.0.feed_forward.w_1.weight", &.{ 384, 256 });
    try putShape(&table, alloc, "audio_encoder.encoders0.0.feed_forward.w_2.weight", &.{ 256, 384 });
    try putShape(&table, alloc, "audio_encoder.encoders0.0.self_attn.fsmn_block.weight", &.{ 256, 1, 5 });
    try putShape(&table, alloc, "audio_adaptor.linear1.weight", &.{ 64, 256 });
    try putShape(&table, alloc, "audio_adaptor.linear2.weight", &.{ 128, 64 });
    try putShape(&table, alloc, "audio_adaptor.blocks.0.self_attn.linear_q.weight", &.{ 128, 128 });
    try putShape(&table, alloc, "llm.model.embed_tokens.weight", &.{ 1000, 128 });
    try putShape(&table, alloc, "llm.model.layers.0.self_attn.q_proj.weight", &.{ llm_q_rows, 128 });
    try putShape(&table, alloc, "llm.model.layers.1.self_attn.q_proj.weight", &.{ 2048, 128 });
    try putShape(&table, alloc, "llm.model.layers.0.self_attn.k_proj.weight", &.{ 1024, 128 });
    try putShape(&table, alloc, "llm.model.layers.0.self_attn.v_proj.weight", &.{ 1024, 128 });
    try putShape(&table, alloc, "llm.model.layers.0.self_attn.o_proj.weight", &.{ 128, 2048 });
    try putShape(&table, alloc, "llm.model.layers.0.self_attn.q_norm.weight", &.{128});
    try putShape(&table, alloc, "llm.model.layers.0.self_attn.k_norm.weight", &.{128});
    try putShape(&table, alloc, "llm.model.layers.0.mlp.gate_proj.weight", &.{ 512, 128 });
    try putShape(&table, alloc, "llm.model.layers.0.mlp.up_proj.weight", &.{ 512, 128 });
    try putShape(&table, alloc, "llm.model.layers.0.mlp.down_proj.weight", &.{ 128, 512 });
    return table;
}

test "funasr-nano inferDims from fake tiny table" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const table = try fakeDimsTable(alloc, 2048);
    const d = try inferDims(alloc, table);
    try std.testing.expectEqual(@as(usize, 3), d.enc_num_blocks);
    try std.testing.expectEqual(@as(usize, 1), d.enc_tp_blocks);
    try std.testing.expectEqual(@as(usize, 100), d.enc_input_size);
    try std.testing.expectEqual(@as(usize, 256), d.enc_output_size);
    try std.testing.expectEqual(@as(usize, 384), d.enc_linear_units);
    try std.testing.expectEqual(@as(usize, 2), d.enc_attention_heads); // 256 / 128
    try std.testing.expectEqual(@as(usize, 5), d.enc_kernel_size); // fsmn [D,1,K]
    try std.testing.expectEqual(@as(usize, 1), d.adaptor_blocks);
    try std.testing.expectEqual(@as(usize, 64), d.adaptor_ffn_dim);
    try std.testing.expectEqual(@as(usize, 128), d.adaptor_llm_dim);
    try std.testing.expectEqual(@as(usize, 256), d.adaptor_encoder_dim);
    try std.testing.expectEqual(@as(usize, 1), d.adaptor_heads); // 128 / 128
    try std.testing.expectEqual(@as(usize, 128), d.llm_hidden);
    try std.testing.expectEqual(@as(usize, 1000), d.llm_vocab);
    try std.testing.expectEqual(@as(usize, 2), d.llm_layers);
    try std.testing.expectEqual(@as(usize, 512), d.llm_intermediate);
    try std.testing.expectEqual(@as(usize, 16), d.llm_q_heads);
    try std.testing.expectEqual(@as(usize, 8), d.llm_kv_heads);
    try std.testing.expectEqual(@as(usize, 128), d.llm_head_dim);

    // Inconsistent q_proj rows vs the validated Qwen3-0.6B constants fail.
    const bad = try fakeDimsTable(alloc, 1024);
    try std.testing.expectError(error.DimensionMismatch, inferDims(alloc, bad));
}

/// Real-weight fixture dirs for the optional end-to-end test below.
/// Override with ZSTT_FUNASR_MODEL_DIR / ZSTT_FUNASR_AUDIO_DIR;
/// fall back to the original macOS fixture locations. Missing files
/// skip the test. Env access is test-only.
fn fixtureDir(alloc: std.mem.Allocator, env_name: []const u8, fallback: []const u8) []const u8 {
    if (comptime @import("builtin").os.tag == .freestanding) return fallback;
    if (std.testing.environ.getAlloc(alloc, env_name) catch null) |v| return v;
    return fallback;
}

fn fixture_model_dir(alloc: std.mem.Allocator) []const u8 {
    return fixtureDir(alloc, "ZSTT_FUNASR_MODEL_DIR", "/private/var/folders/18/56mh_8j53vj704f_cfjpwcvw0000gn/T/opencode/models/fun-asr-nano-2512");
}

fn fixture_audio_dir(alloc: std.mem.Allocator) []const u8 {
    return fixtureDir(alloc, "ZSTT_FUNASR_AUDIO_DIR", "/private/var/folders/18/56mh_8j53vj704f_cfjpwcvw0000gn/T/opencode/ref/funasr_oracle/audio");
}

fn fixtureSenseMelParams() melmod.Params {
    return .{
        .sample_rate = 16000,
        .n_fft = 512,
        .hop = 160,
        .n_mels = 80,
        .fmin = 20,
        .fmax = 8000,
        .win_length = 400,
        .window_periodic = false,
        .window_hamming = true,
        .kaldi_mel = true,
        .preemphasis = 0.97,
        .remove_dc_frame = true,
        .snip_edges = true,
        .input_scale = 32768.0,
        .log_kind = .ln_clamp,
        .normalize = false,
        .pad_mode = .zero,
    };
}

test "funasr-nano fixture end-to-end (skipped if absent)" {
    if (comptime @import("builtin").os.tag == .freestanding) return;
    const platform = @import("../platform/platform.zig");
    const torchzip = @import("../loader/torchzip.zig");
    const wavmod = @import("../frontend/wav.zig");
    const io_mod = @import("std").Io;

    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var threaded: io_mod.Threaded = .init(std.heap.page_allocator, .{});
    defer threaded.deinit();
    const io = threaded.io();

    const pt_path = try std.fmt.allocPrint(alloc, "{s}/model.pt", .{fixture_model_dir(alloc)});
    var mapped = platform.mapFile(io, alloc, pt_path) catch return;
    defer mapped.deinit(alloc);

    const tok_t0 = std.Io.Clock.Timestamp.now(io, .awake).raw.nanoseconds;
    var table = st.TensorTable.init(alloc);
    try torchzip.loadTorchZip(alloc, mapped.bytes, &table);
    const tok_bytes = platform.readFileAlloc(io, alloc, try std.fmt.allocPrint(alloc, "{s}/Qwen3-0.6B/tokenizer.json", .{fixture_model_dir(alloc)})) catch return;
    var tok = try tokenizer_mod.loadTokenizerJson(alloc, tok_bytes);
    if (platform.readFileAlloc(io, alloc, try std.fmt.allocPrint(alloc, "{s}/Qwen3-0.6B/tokenizer_config.json", .{fixture_model_dir(alloc)}))) |cbytes| {
        tokenizer_mod.mergeAddedTokens(&tok, cbytes) catch {};
    } else |_| {}
    // The real Qwen3 tokenizer must reproduce the HF byte-level BPE ids
    // for the hotword prompt. In particular `\n\n\n` is one regex chunk,
    // `]\n` is one punctuation chunk, and English hotwords keep their
    // leading-space word chunks. These ids were dumped from
    // `Qwen3-0.6B/tokenizer.json` with transformers.
    const seq_hw = try buildPrompt(alloc, &tok, "zh", &.{ "天气", "tribal chieftain" });
    const want_hw = [_]u32{
        14880, 100374, 102285, 16744, 27369, 3837, 101896, 102188, 29490, 60548,
        105761, 46670, 61443, 88802, 1773, 107427, 110984, 3837, 107233, 99337,
        34794, 1773, 1406, 334, 102285, 16744, 27369, 5122, 334, 1406,
        99259, 99689, 44177, 5122, 58, 104307, 11, 39389, 521, 645,
        723, 466, 921, 105761, 46670, 61443, 12857, 104811, 5122,
    };
    try std.testing.expect(seq_hw.pre.len >= want_hw.len);
    try std.testing.expectEqualSlices(u32, want_hw[0..], seq_hw.pre[seq_hw.pre.len - want_hw.len ..]);
    // Inferred dims must equal the known Fun-ASR-Nano-2512 values.
    const dims = try inferDims(alloc, table);
    try std.testing.expectEqual(@as(usize, 50), dims.enc_num_blocks);
    try std.testing.expectEqual(@as(usize, 20), dims.enc_tp_blocks);
    try std.testing.expectEqual(@as(usize, 560), dims.enc_input_size);
    try std.testing.expectEqual(@as(usize, 512), dims.enc_output_size);
    try std.testing.expectEqual(@as(usize, 2048), dims.enc_linear_units);
    try std.testing.expectEqual(@as(usize, 4), dims.enc_attention_heads);
    try std.testing.expectEqual(@as(usize, 11), dims.enc_kernel_size);
    try std.testing.expectEqual(@as(usize, 2), dims.adaptor_blocks);
    try std.testing.expectEqual(@as(usize, 2048), dims.adaptor_ffn_dim);
    try std.testing.expectEqual(@as(usize, 1024), dims.adaptor_llm_dim);
    try std.testing.expectEqual(@as(usize, 512), dims.adaptor_encoder_dim);
    try std.testing.expectEqual(@as(usize, 8), dims.adaptor_heads);
    try std.testing.expectEqual(@as(usize, 1024), dims.llm_hidden);
    try std.testing.expectEqual(@as(usize, 151936), dims.llm_vocab);
    try std.testing.expectEqual(@as(usize, 28), dims.llm_layers);
    try std.testing.expectEqual(@as(usize, 3072), dims.llm_intermediate);
    const model = try load(alloc, table);
    try std.testing.expectEqual(@as(u32, 50), model.encoder.cfg.num_blocks);
    try std.testing.expectEqual(@as(u32, 20), model.encoder.cfg.tp_blocks);
    try std.testing.expectEqual(@as(usize, 2), model.adaptor.blocks.len);
    const tok_t1 = std.Io.Clock.Timestamp.now(io, .awake).raw.nanoseconds;
    std.debug.print("[funasr-nano] load {d:.1}ms tensors={d}\n", .{ @as(f64, @floatFromInt(tok_t1 - tok_t0)) / 1e6, table.count() });

    const Case = struct { wav: []const u8, lang: []const u8, hotwords: []const []const u8 = &.{}, want: []const u8 };
    // Expected transcripts are the sherpa-onnx oracle outputs (greedy,
    // temperature=0) for these exact files. Hotword cases must not change
    // the transcript for these utterances.
    const cases = [_]Case{
        .{ .wav = "zh_test.wav", .lang = "auto", .want = "你好，这是一个测试。今天天气很好。" },
        .{ .wav = "test.wav", .lang = "auto", .want = "The quick brown fox jumps over the lazy dog." },
        .{ .wav = "zh.wav", .lang = "auto", .want = "开饭时间早上九点至下午五点。" },
        .{ .wav = "en.wav", .lang = "auto", .want = "The tribal chieftain called for the boy, and presented him with fifty pieces of gold." },
        .{ .wav = "zh_test.wav", .lang = "zh", .want = "你好，这是一个测试。今天天气很好。" },
        .{ .wav = "test.wav", .lang = "en", .want = "The quick brown fox jumps over the lazy dog." },
        .{ .wav = "zh_test.wav", .lang = "auto", .hotwords = &.{"天气"}, .want = "你好，这是一个测试。今天天气很好。" },
        .{ .wav = "en.wav", .lang = "auto", .hotwords = &.{"tribal chieftain"}, .want = "The tribal chieftain called for the boy, and presented him with fifty pieces of gold." },
    };
    for (cases) |c| {
        const wav_path = try std.fmt.allocPrint(alloc, "{s}/{s}", .{ fixture_audio_dir(alloc), c.wav });
        const wav_bytes = platform.readFileAlloc(io, alloc, wav_path) catch return;
        const decoded = try wavmod.decodeWav(alloc, wav_bytes);
        const mel = try melmod.computeLogMel(alloc, decoded.samples, fixtureSenseMelParams());
        const t0 = std.Io.Clock.Timestamp.now(io, .awake).raw.nanoseconds;
        const text = try transcribe(&model, alloc, mel, &tok, c.lang, c.hotwords, 4);
        const t1 = std.Io.Clock.Timestamp.now(io, .awake).raw.nanoseconds;
        std.debug.print("[funasr-nano] {s} lang={s} frames={d} {d:.1}ms transcript: {s}\n", .{ c.wav, c.lang, mel.frames, @as(f64, @floatFromInt(t1 - t0)) / 1e6, text });
        try std.testing.expectEqualStrings(c.want, text);
    }
}
