const std = @import("std");
const json = @import("json.zig");
const dt = @import("dtype.zig");

pub const LoadError = dt.LoadError;

pub const Family = enum { whisper, cohere_asr_v2, qwen3_asr, nemotron_asr, parakeet_asr, omniasr_ctc, sensevoice, fun_asr_nano, moonshine, moonshine_streaming, zipformer, xasr_onnx, unknown };

pub const FrontendCfg = struct {
    sample_rate: u32 = 16000,
    n_fft: u32 = 400,
    hop: u32 = 160,
    n_mels: u32 = 80,
    max_frames: u32 = 0,
};

pub const WhisperCfg = struct {
    d_model: u32,
    encoder_layers: u32,
    decoder_layers: u32,
    encoder_heads: u32,
    decoder_heads: u32,
    n_mels: u32,
    vocab_size: u32,
    max_source_positions: u32 = 1500,
    max_target_positions: u32 = 448,
    d_ff: u32 = 0,
    decoder_d_ff: u32 = 0,
    decoder_start_token_id: ?u32 = null,
    default_language_token_id: ?u32 = null,
    task_token_id: ?u32 = null,
    no_timestamps_token_id: ?u32 = null,
    return_timestamps: bool = false,
};

pub const CohereCfg = struct {
    d_model: u32 = 0,
    encoder_layers: u32 = 0,
    decoder_layers: u32 = 0,
    encoder_heads: u32 = 0,
    decoder_heads: u32 = 0,
    decoder_kv_heads: u32 = 0,
    head_dim: u32 = 0,
    enc_head_dim: u32 = 0,
    dec_d_model: u32 = 0,
    enc_intermediate: u32 = 0,
    dec_intermediate: u32 = 0,
    enc_eps: f64 = 1e-6,
    dec_eps: f64 = 1e-6,
    conv_kernel: u32 = 9,
    max_position_embeddings: u32 = 4096,
    subsample_channels: u32 = 256,
    subsample_kernel: u32 = 3,
    subsample_stride: u32 = 2,
    n_mels: u32 = 128,
    vocab_size: u32 = 0,
    rope_theta: f64 = 10000,
    subsample_strides: []const u32 = &.{ 2, 2, 2 },
    num_languages: u32 = 14,
};

pub const QwenCfg = struct {
    audio_d_model: u32 = 0,
    audio_layers: u32 = 0,
    audio_heads: u32 = 0,
    conv_channels: u32 = 480,
    conv_layers: u32 = 3,
    chunk_frames: u32 = 100,
    window_tokens: u32 = 104,
    hidden_size: u32 = 0,
    text_layers: u32 = 0,
    text_heads: u32 = 0,
    text_kv_heads: u32 = 0,
    head_dim: u32 = 0,
    vocab_size: u32 = 0,
    rope_theta: f64 = 1000000,
    rms_eps: f64 = 1e-6,
};

pub const PromptEntry = struct { code: []const u8, id: u32 };

pub const NemotronCfg = struct {
    d_model: u32 = 0,
    encoder_layers: u32 = 0,
    encoder_heads: u32 = 0,
    encoder_kv_heads: u32 = 0,
    intermediate: u32 = 0,
    conv_kernel: u32 = 9,
    subsample_channels: u32 = 256,
    subsample_kernel: u32 = 3,
    subsample_stride: u32 = 2,
    subsampling_factor: u32 = 8,
    n_mels: u32 = 128,
    vocab_size: u32 = 0,
    blank_id: u32 = 0,
    decoder_hidden: u32 = 0,
    decoder_layers: u32 = 0,
    max_symbols_per_step: u32 = 10,
    num_prompts: u32 = 128,
    prompt_intermediate: u32 = 0,
    default_prompt_id: u32 = 101,
    sliding_window: u32 = 57,
    default_lookahead: u32 = 3,
    prompt_dict: []const PromptEntry = &.{},
};

/// Parakeet-TDT (NeMo FastConformer encoder + TDT decoder): same layer
/// skeleton as Nemotron but non-streaming (full attention, dw_striding
/// subsampling, BatchNorm conv modules) and duration-based decoding.
pub const ParakeetCfg = struct {
    d_model: u32 = 0,
    encoder_layers: u32 = 0,
    encoder_heads: u32 = 0,
    intermediate: u32 = 0,
    conv_kernel: u32 = 9,
    subsample_channels: u32 = 256,
    n_mels: u32 = 128,
    vocab_size: u32 = 0,
    blank_id: u32 = 8192,
    decoder_hidden: u32 = 0,
    decoder_layers: u32 = 0,
    durations: [8]u32 = .{ 0, 1, 2, 3, 4, 0, 0, 0 },
    durations_len: u32 = 5,
};

/// OmniASR CTC (wav2vec2-style conv frontend + transformer encoder + CTC head).
pub const OmniasrCfg = struct {
    hidden: u32 = 0,
    layers: u32 = 0,
    heads: u32 = 0,
    intermediate: u32 = 0,
    conv_dim: [8]u32 = @splat(0),
    conv_kernel: [8]u32 = @splat(0),
    conv_stride: [8]u32 = @splat(0),
    conv_stages: u32 = 0,
    pos_groups: u32 = 16,
    pos_kernel: u32 = 128,
    vocab_size: u32 = 0,
    blank_id: u32 = 1,
};

pub const SenseCfg = struct {
    input_size: u32 = 560,
    output_size: u32 = 512,
    attention_heads: u32 = 4,
    linear_units: u32 = 2048,
    num_blocks: u32 = 50,
    tp_blocks: u32 = 20,
    kernel_size: u32 = 11,
    n_mels: u32 = 80,
    lfr_m: u32 = 7,
    lfr_n: u32 = 6,
    vocab_size: u32 = 0,
    blank_id: u32 = 0,
    win_length: u32 = 400,
    textnorm_query: u32 = 15,
};

pub const FunAsrCfg = struct {
    input_size: u32 = 560,
    n_mels: u32 = 80,
    lfr_m: u32 = 7,
    lfr_n: u32 = 6,
    win_length: u32 = 400,
};

pub const MoonshineCfg = struct {
    d_model: u32 = 0,
    encoder_layers: u32 = 0,
    decoder_layers: u32 = 0,
    encoder_heads: u32 = 0,
    decoder_heads: u32 = 0,
    encoder_kv_heads: u32 = 0,
    decoder_kv_heads: u32 = 0,
    intermediate: u32 = 0,
    vocab_size: u32 = 0,
    max_position_embeddings: u32 = 194,
    rope_theta: f64 = 10000,
    partial_rotary_factor: f64 = 1.0,
    bos_id: u32 = 1,
    eos_id: u32 = 2,
    pad_id: u32 = 2,
    enc_eps: f64 = 1e-5,
    dec_eps: f64 = 1e-5,
    /// Streaming variant (transformers `moonshine_streaming`): waveform
    /// embedder frontend, sliding-window encoder attention without RoPE,
    /// learned decoder-side encoder pos_emb. Non-streaming models keep the
    /// waveform conv frontend + full attention with encoder RoPE.
    streaming: bool = false,
    /// Samples per encoder frame (sample_rate * frame_ms / 1000); 80 for
    /// the streaming-tiny model (16 kHz, 5 ms frames).
    frame_len: u32 = 0,
    /// Per-encoder-layer sliding window (left, right) distances: a query
    /// at position t may attend keys k with -(right-1) <= t-k < left when
    /// t >= k, resp. t-k > -right when t < k. Sized for tiny/small models.
    enc_window_left: [24]u32 = @splat(0),
    enc_window_right: [24]u32 = @splat(0),
};

pub const MoonshineStreamingCfg = struct {
    enc_d_model: u32 = 0,
    dec_d_model: u32 = 0,
    encoder_layers: u32 = 0,
    decoder_layers: u32 = 0,
    encoder_heads: u32 = 0,
    decoder_heads: u32 = 0,
    encoder_kv_heads: u32 = 0,
    decoder_kv_heads: u32 = 0,
    enc_head_dim: u32 = 0,
    dec_head_dim: u32 = 0,
    enc_intermediate: u32 = 0,
    dec_intermediate: u32 = 0,
    vocab_size: u32 = 0,
    max_position_embeddings: u32 = 4096,
    rope_theta: f64 = 10000,
    partial_rotary_factor: f64 = 0.8,
    bos_id: u32 = 1,
    eos_id: u32 = 2,
    pad_id: u32 = 0,
    frame_len: u32 = 80,
    tie_word_embeddings: bool = false,
    sliding_windows: [32][2]u32 = @splat(.{ 0, 0 }),
};

pub const ZipCfg = struct {
    num_stacks: u32 = 0,
    encoder_dim: [8]u32 = @splat(0),
    num_layers: [8]u32 = @splat(0),
    downsampling_factor: [8]u32 = @splat(0),
    num_heads: [8]u32 = @splat(0),
    ff_dim: [8]u32 = @splat(0),
    cnn_kernel: [8]u32 = @splat(0),
    query_head_dim: u32 = 32,
    value_head_dim: u32 = 12,
    pos_head_dim: u32 = 4,
    pos_dim: u32 = 48,
    output_downsampling_factor: u32 = 2,
    feature_dim: u32 = 80,
    vocab_size: u32 = 0,
    blank_id: u32 = 0,
    /// Frames per chunk in encoder-input frames (50 Hz, after the 2x frontend).
    chunk_frames: u32 = 32,
    /// Left context in encoder-input frames (50 Hz).
    left_context_frames: u32 = 256,
    has_encoder_proj: bool = false,
    is_ctc: bool = true,
    decoder_dim: u32 = 0,
    joiner_dim: u32 = 0,
    context_size: u32 = 2,
    /// Use the `model_avg` weights when a checkpoint contains both.
    use_model_avg: bool = false,
    /// Frontend trained on Whisper-style log-mel features (hann window, no
    /// pre-emphasis/DC removal, librosa mel, log10 clamp normalization)
    /// instead of Kaldi fbank.
    use_whisper_features: bool = false,
    /// Streaming embed framing (fbank frames): frontend chunk size T and
    /// shift for chunked Conv2dSubsampling (ConvNeXt left-pad cache). 0 = off.
    stream_T: u32 = 0,
    stream_shift: u32 = 0,
};

pub const XasrOnnxCfg = struct {
    chunk_frames: u32 = 8, // encoder-input frames (50 Hz)
    left_context_frames: u32 = 96,
    blank_id: u32 = 0,
    context_size: u32 = 2,
    vocab_size: u32 = 0,
    feature_dim: u32 = 80,
    tail_padding: f32 = 0.66,
    /// CTC head instead of transducer (single encoder ONNX file).
    is_ctc: bool = false,
};

pub const ModelConfig = struct {
    family: Family,
    frontend: FrontendCfg,
    whisper: WhisperCfg = undefined,
    cohere: CohereCfg = .{},
    qwen: QwenCfg = .{},
    nemotron: NemotronCfg = .{},
    parakeet: ParakeetCfg = .{},
    omniasr: OmniasrCfg = .{},
    sensevoice: SenseCfg = .{},
    fun_asr: FunAsrCfg = .{},
    moonshine: MoonshineCfg = .{},
    moonshine_streaming: MoonshineStreamingCfg = .{},
    zipformer: ZipCfg = .{},
    xasr_onnx: XasrOnnxCfg = .{},
    eos_ids: []const u32 = &.{},
    suppress_ids: []const u32 = &.{},
    begin_suppress_ids: []const u32 = &.{},
    max_new_tokens: u32 = 224,
    max_length: u32 = 0,
    max_new_tokens_explicit: bool = false,
    no_repeat_ngram: u32 = 0,
    num_beams_note: u32 = 1,
};

fn intField(root: json.Value, key: []const u8) ?i64 {
    const v = root.get(key) orelse return null;
    return v.asInt();
}
fn uintField(root: json.Value, key: []const u8, def: u32) LoadError!u32 {
    const v = intField(root, key) orelse return def;
    if (v < 0 or v > 1_000_000) return error.InvalidConfig;
    return @intCast(v);
}
fn floatField(root: json.Value, key: []const u8, def: f64) f64 {
    const v = root.get(key) orelse return def;
    return v.asFloat() orelse def;
}
fn subObj(root: json.Value, key: []const u8) ?json.Value {
    const v = root.get(key) orelse return null;
    return if (v.* == .object) v.* else null;
}
fn uintAny(root: json.Value, keys: []const []const u8, def: u32) LoadError!u32 {
    for (keys) |k| {
        if (intField(root, k)) |v| {
            if (v < 0 or v > 1_000_000) return error.InvalidConfig;
            return @intCast(v);
        }
    }
    return def;
}

fn uintOptField(root: json.Value, key: []const u8) LoadError!?u32 {
    const v = intField(root, key) orelse return null;
    if (v < 0 or v > 1_000_000) return error.InvalidConfig;
    return @intCast(v);
}

pub fn detectFamily(root: json.Value) Family {
    const mt = root.get("model_type");
    if (mt != null and mt.?.asString() != null) {
        const s = mt.?.asString().?;
        if (std.mem.eql(u8, s, "whisper")) return .whisper;
        if (std.mem.indexOf(u8, s, "cohere") != null) return .cohere_asr_v2;
        if (std.mem.indexOf(u8, s, "qwen3_asr") != null or std.mem.indexOf(u8, s, "Qwen3ASR") != null) return .qwen3_asr;
        if (std.mem.indexOf(u8, s, "nemotron") != null) return .nemotron_asr;
        if (std.mem.indexOf(u8, s, "parakeet") != null) return .parakeet_asr;
        if (std.mem.indexOf(u8, s, "omniasr") != null) return .omniasr_ctc;
        if (std.mem.eql(u8, s, "sensevoice")) return .sensevoice;
        if (std.mem.indexOf(u8, s, "FunASRNano") != null or std.mem.indexOf(u8, s, "fun_asr_nano") != null) return .fun_asr_nano;
        // Both `moonshine` and `moonshine_streaming` start on the Moonshine
        // path; parseConfigValue moves streaming configs that moonshine.zig
        // cannot describe over to `.moonshine_streaming`.
        if (std.mem.indexOf(u8, s, "moonshine") != null) return .moonshine;
        if (std.mem.indexOf(u8, s, "onnx") != null) return .xasr_onnx;
        if (std.mem.indexOf(u8, s, "x-asr") != null or std.mem.indexOf(u8, s, "x_asr") != null) return .xasr_onnx;
        if (std.mem.indexOf(u8, s, "zipformer") != null) return .zipformer;
    }
    if (root.get("architectures")) |arch| {
        if (arch.* == .array) {
            for (arch.array) |a| {
                if (a.asString()) |s| {
                    if (std.mem.indexOf(u8, s, "Whisper") != null) return .whisper;
                    if (std.mem.indexOf(u8, s, "Cohere") != null or std.mem.indexOf(u8, s, "cohere") != null) return .cohere_asr_v2;
                    if (std.mem.indexOf(u8, s, "Qwen3ASR") != null) return .qwen3_asr;
                    if (std.mem.indexOf(u8, s, "Nemotron") != null) return .nemotron_asr;
                    if (std.mem.indexOf(u8, s, "Parakeet") != null) return .parakeet_asr;
                    if (std.mem.indexOf(u8, s, "OmniASR") != null) return .omniasr_ctc;
                    if (std.mem.indexOf(u8, s, "FunASRNano") != null) return .fun_asr_nano;
                    if (std.mem.indexOf(u8, s, "Moonshine") != null) return .moonshine;
                    if (std.mem.indexOf(u8, s, "Zipformer") != null) return .zipformer;
                }
            }
        }
    }
    const has_audio = subObj(root, "audio_config") != null;
    if (has_audio) {
        const ac = subObj(root, "audio_config").?;
        if (ac.get("conv_dim") != null or ac.get("num_conv_layers") != null or ac.get("downsample_hidden_size") != null or intField(ac, "d_model") == null) {
            return .qwen3_asr;
        }
        return .cohere_asr_v2;
    }
    if (root.get("encoder_layers") != null and root.get("d_model") != null) return .whisper;
    return .unknown;
}

pub fn parseConfig(alloc: std.mem.Allocator, src: []const u8) LoadError!ModelConfig {
    const root = json.parse(alloc, src) catch |e| switch (e) {
        error.InvalidJson => return error.InvalidHeader,
        error.OutOfMemory => return error.OutOfMemory,
    };
    if (root != .object) return error.InvalidHeader;
    return parseConfigValue(alloc, root);
}

/// Parses the transformers `moonshine_streaming` layout (encoder knobs in
/// encoder_config, decoder knobs at the root) into the dedicated streaming
/// config used by moonshine_streaming.zig.
fn parseMoonshineStreamingCfg(root: json.Value) LoadError!MoonshineStreamingCfg {
    const ec = subObj(root, "encoder_config") orelse return error.InvalidConfig;
    var sw: [32][2]u32 = @splat(.{ 0, 0 });
    if (ec.get("sliding_windows")) |arrv| {
        if (arrv.* != .array) return error.InvalidConfig;
        if (arrv.array.len > sw.len) return error.InvalidConfig;
        for (arrv.array, 0..) |pair, i| {
            if (pair != .array or pair.array.len != 2) return error.InvalidConfig;
            const l = pair.array[0].asInt() orelse return error.InvalidConfig;
            const r = pair.array[1].asInt() orelse return error.InvalidConfig;
            if (l < 1 or l > 1024 or r < 0 or r > 1024) return error.InvalidConfig;
            sw[i] = .{ @intCast(l), @intCast(r) };
        }
    } else return error.InvalidConfig;
    var theta: f64 = 10000;
    var part: f64 = 0.8;
    if (subObj(root, "rope_parameters")) |rp| {
        theta = floatField(rp, "rope_theta", theta);
        part = floatField(rp, "partial_rotary_factor", part);
    }
    var out: MoonshineStreamingCfg = .{
        .enc_d_model = try uintAny(ec, &.{ "hidden_size", "d_model" }, 0),
        .dec_d_model = try uintAny(root, &.{ "hidden_size", "d_model" }, 0),
        .encoder_layers = try uintAny(ec, &.{ "num_hidden_layers", "encoder_layers" }, 0),
        .decoder_layers = try uintAny(root, &.{"num_hidden_layers"}, 0),
        .encoder_heads = try uintAny(ec, &.{"num_attention_heads"}, 0),
        .decoder_heads = try uintAny(root, &.{"num_attention_heads"}, 0),
        .encoder_kv_heads = try uintAny(ec, &.{"num_key_value_heads"}, 0),
        .decoder_kv_heads = try uintAny(root, &.{"num_key_value_heads"}, 0),
        .enc_head_dim = try uintAny(ec, &.{"head_dim"}, 0),
        .dec_head_dim = try uintAny(root, &.{"head_dim"}, 0),
        .enc_intermediate = try uintAny(ec, &.{"intermediate_size"}, 0),
        .dec_intermediate = try uintAny(root, &.{"intermediate_size"}, 0),
        .vocab_size = try uintField(root, "vocab_size", 0),
        .max_position_embeddings = try uintField(root, "max_position_embeddings", 4096),
        .rope_theta = theta,
        .partial_rotary_factor = part,
        .bos_id = try uintField(root, "bos_token_id", 1),
        .eos_id = try uintField(root, "eos_token_id", 2),
        .pad_id = try uintField(root, "pad_token_id", 0),
        .frame_len = @intFromFloat(@round(floatField(ec, "sample_rate", 16000) * floatField(ec, "frame_ms", 5.0) / 1000.0)),
        .tie_word_embeddings = if (root.get("tie_word_embeddings")) |v| (v.asBool() orelse false) else false,
        .sliding_windows = sw,
    };
    const mc = out;
    if (mc.enc_d_model == 0 or mc.dec_d_model == 0 or mc.encoder_layers == 0 or mc.decoder_layers == 0 or mc.encoder_layers > 32 or mc.encoder_heads == 0 or mc.decoder_heads == 0 or mc.enc_head_dim == 0 or mc.dec_head_dim == 0 or mc.enc_intermediate == 0 or mc.dec_intermediate == 0 or mc.vocab_size == 0 or mc.frame_len == 0) return error.InvalidConfig;
    if (mc.encoder_kv_heads == 0) out.encoder_kv_heads = mc.encoder_heads;
    if (mc.decoder_kv_heads == 0) out.decoder_kv_heads = mc.decoder_heads;
    for (0..mc.encoder_layers) |i| {
        if (mc.sliding_windows[i][0] == 0) return error.InvalidConfig;
    }
    return out;
}

/// True when the streaming config fits moonshine.zig's single-width layout
/// (shared d_model, MHA, d_model = heads * head_dim, one FFN width), so the
/// offline path, GGUF/zpack export and Metal graphs can keep handling it.
fn moonshineCanDescribe(sc: MoonshineStreamingCfg) bool {
    return sc.enc_d_model == sc.dec_d_model and
        sc.encoder_heads * sc.enc_head_dim == sc.enc_d_model and
        sc.decoder_heads * sc.dec_head_dim == sc.dec_d_model and
        sc.encoder_kv_heads == sc.encoder_heads and
        sc.decoder_kv_heads == sc.decoder_heads and
        sc.enc_intermediate == sc.dec_intermediate and
        sc.encoder_layers <= 24;
}

pub fn parseConfigValue(alloc: std.mem.Allocator, root: json.Value) LoadError!ModelConfig {
    const family = detectFamily(root);
    if (family == .unknown) return error.UnsupportedFormat;
    var cfg = ModelConfig{ .family = family, .frontend = .{} };

    if (subObj(root, "audio_config")) |ac| {
        if (intField(ac, "num_mel_bins")) |v| if (v > 0 and v < 512) {
            cfg.frontend.n_mels = @intCast(v);
        };
    }

    switch (family) {
        .whisper => {
            const d_model = try uintField(root, "d_model", 0);
            if (d_model == 0 or d_model > 8192) return error.InvalidConfig;
            cfg.whisper = .{
                .d_model = d_model,
                .encoder_layers = try uintField(root, "encoder_layers", 0),
                .decoder_layers = try uintField(root, "decoder_layers", 0),
                .encoder_heads = try uintField(root, "encoder_attention_heads", 0),
                .decoder_heads = try uintField(root, "decoder_attention_heads", 0),
                .n_mels = try uintAny(root, &.{ "n_mels", "num_mel_bins" }, 80),
                .vocab_size = try uintField(root, "vocab_size", 0),
                .max_source_positions = try uintField(root, "max_source_positions", 1500),
                .max_target_positions = try uintField(root, "max_target_positions", 448),
                .d_ff = try uintAny(root, &.{ "encoder_ffn_dim", "d_ff" }, 0),
                .decoder_d_ff = try uintAny(root, &.{ "decoder_ffn_dim", "encoder_ffn_dim", "d_ff" }, 0),
                .decoder_start_token_id = try uintOptField(root, "decoder_start_token_id"),
            };
            if (cfg.whisper.encoder_heads == 0 or cfg.whisper.decoder_heads == 0 or cfg.whisper.vocab_size == 0) return error.InvalidConfig;
            if (d_model % cfg.whisper.encoder_heads != 0) return error.InvalidConfig;
            cfg.frontend.n_mels = cfg.whisper.n_mels;
        },
        .cohere_asr_v2 => {
            const ac = subObj(root, "encoder_config") orelse subObj(root, "audio_config") orelse root;
            const tc = subObj(root, "decoder_config") orelse subObj(root, "text_config") orelse root;
            const rope_theta_enc = blk: {
                if (subObj(ac, "rope_parameters")) |rp| break :blk floatField(rp, "rope_theta", 10000);
                break :blk floatField(ac, "rope_theta", 10000);
            };
            cfg.cohere = .{
                .d_model = try uintAny(ac, &.{ "d_model", "hidden_size" }, 0),
                .encoder_layers = try uintAny(ac, &.{ "encoder_layers", "num_hidden_layers", "num_layers" }, 0),
                .decoder_layers = try uintAny(tc, &.{ "decoder_layers", "num_hidden_layers", "num_layers" }, 0),
                .encoder_heads = try uintAny(ac, &.{ "encoder_attention_heads", "num_attention_heads", "attention_heads" }, 0),
                .decoder_heads = try uintAny(tc, &.{ "decoder_attention_heads", "num_attention_heads", "attention_heads" }, 0),
                .decoder_kv_heads = try uintAny(tc, &.{"num_key_value_heads"}, 0),
                .head_dim = try uintAny(tc, &.{"head_dim"}, 0),
                .dec_d_model = try uintAny(tc, &.{ "hidden_size", "d_model" }, 0),
                .enc_intermediate = try uintAny(ac, &.{"intermediate_size"}, 0),
                .dec_intermediate = try uintAny(tc, &.{"intermediate_size"}, 0),
                .enc_eps = floatField(ac, "rms_norm_eps", 1e-6),
                .dec_eps = floatField(tc, "rms_norm_eps", 1e-6),
                .conv_kernel = try uintAny(ac, &.{"conv_kernel_size"}, 9),
                .subsample_channels = try uintAny(ac, &.{"subsampling_conv_channels"}, 256),
                .subsample_kernel = try uintAny(ac, &.{"subsampling_conv_kernel_size"}, 3),
                .subsample_stride = try uintAny(ac, &.{"subsampling_conv_stride"}, 2),
                .n_mels = try uintAny(ac, &.{"num_mel_bins"}, 128),
                .vocab_size = try uintAny(tc, &.{"vocab_size"}, try uintField(root, "vocab_size", 0)),
                .max_position_embeddings = try uintAny(tc, &.{"max_position_embeddings"}, 4096),
                .rope_theta = rope_theta_enc,
            };
            if (cfg.cohere.head_dim == 0 and cfg.cohere.decoder_heads != 0 and cfg.cohere.dec_d_model != 0) {
                cfg.cohere.head_dim = cfg.cohere.dec_d_model / cfg.cohere.decoder_heads;
            }
            if (cfg.cohere.encoder_heads != 0 and cfg.cohere.d_model != 0) {
                cfg.cohere.enc_head_dim = cfg.cohere.d_model / cfg.cohere.encoder_heads;
            }
            cfg.frontend.n_mels = cfg.cohere.n_mels;
        },
        .qwen3_asr => {
            const thinker = subObj(root, "thinker_config") orelse root;
            const ac = subObj(thinker, "audio_config") orelse subObj(root, "audio_config") orelse root;
            const tc = subObj(thinker, "text_config") orelse subObj(root, "text_config") orelse root;
            cfg.qwen = .{
                .audio_d_model = try uintAny(ac, &.{ "d_model", "hidden_size" }, 0),
                .audio_layers = try uintAny(ac, &.{ "encoder_layers", "num_hidden_layers", "num_layers" }, 0),
                .audio_heads = try uintAny(ac, &.{ "encoder_attention_heads", "num_attention_heads" }, 0),
                .conv_channels = try uintAny(ac, &.{ "downsample_hidden_size", "conv_dim", "conv_channels", "out_channels" }, 480),
                .vocab_size = try uintAny(tc, &.{"vocab_size"}, 0),
                .hidden_size = try uintAny(tc, &.{ "hidden_size", "d_model" }, 0),
            };
            cfg.qwen.text_layers = try uintAny(tc, &.{ "num_hidden_layers", "num_layers" }, 0);
            cfg.qwen.text_heads = try uintAny(tc, &.{"num_attention_heads"}, 0);
            cfg.qwen.text_kv_heads = try uintAny(tc, &.{"num_key_value_heads"}, 0);
            cfg.qwen.head_dim = try uintAny(tc, &.{"head_dim"}, 0);
            cfg.qwen.rope_theta = blk: {
                if (subObj(tc, "rope_parameters")) |rp| break :blk floatField(rp, "rope_theta", 1000000);
                break :blk floatField(tc, "rope_theta", 1000000);
            };
            cfg.qwen.rms_eps = floatField(tc, "rms_norm_eps", 1e-6);
            if (intField(tc, "no_repeat_ngram_size")) |v| if (v >= 0) {
                cfg.no_repeat_ngram = @intCast(v);
            };
            cfg.qwen.chunk_frames = try uintAny(ac, &.{"n_window"}, 50) * 2;
            // Encoder window attention spans n_window_infer raw frames,
            // i.e. (post-CNN length of one full chunk) x (n_window_infer /
            // chunk_frames) audio tokens: 13 x (800 / 100) = 104 for both
            // Qwen3-ASR checkpoints. Deriving it keeps models with other
            // window configurations correct.
            const n_window_infer = try uintAny(ac, &.{"n_window_infer"}, 800);
            if (cfg.qwen.chunk_frames == 0 or n_window_infer == 0) return error.InvalidConfig;
            var full: u32 = cfg.qwen.chunk_frames;
            for (0..3) |_| full = (full - 1) / 2 + 1;
            cfg.qwen.window_tokens = full * @max(1, n_window_infer / cfg.qwen.chunk_frames);
            if (cfg.qwen.window_tokens == 0) return error.InvalidConfig;
            cfg.frontend.n_mels = try uintAny(ac, &.{"num_mel_bins"}, 128);
        },
        .nemotron_asr => {
            const ec = subObj(root, "encoder_config") orelse root;
            cfg.nemotron = .{
                .d_model = try uintAny(ec, &.{ "hidden_size", "d_model" }, 0),
                .encoder_layers = try uintAny(ec, &.{ "num_hidden_layers", "encoder_layers", "num_layers" }, 0),
                .encoder_heads = try uintAny(ec, &.{ "num_attention_heads", "encoder_attention_heads" }, 0),
                .encoder_kv_heads = try uintAny(ec, &.{"num_key_value_heads"}, 0),
                .intermediate = try uintAny(ec, &.{"intermediate_size"}, 0),
                .conv_kernel = try uintAny(ec, &.{"conv_kernel_size"}, 9),
                .subsample_channels = try uintAny(ec, &.{"subsampling_conv_channels"}, 256),
                .subsample_kernel = try uintAny(ec, &.{"subsampling_conv_kernel_size"}, 3),
                .subsample_stride = try uintAny(ec, &.{"subsampling_conv_stride"}, 2),
                .subsampling_factor = try uintAny(ec, &.{"subsampling_factor"}, 8),
                .n_mels = try uintAny(ec, &.{"num_mel_bins"}, 128),
                .vocab_size = try uintField(root, "vocab_size", 0),
                .blank_id = try uintField(root, "blank_token_id", 0),
                .decoder_hidden = try uintField(root, "decoder_hidden_size", 0),
                .decoder_layers = try uintField(root, "num_decoder_layers", 0),
                .max_symbols_per_step = try uintField(root, "max_symbols_per_step", 10),
                .num_prompts = try uintField(root, "num_prompts", 128),
                .prompt_intermediate = try uintField(root, "prompt_intermediate_size", 0),
                .default_prompt_id = try uintField(root, "default_prompt_id", 101),
                .sliding_window = try uintAny(ec, &.{"sliding_window"}, 57),
                .default_lookahead = try uintAny(ec, &.{"default_num_lookahead_tokens"}, 3),
            };
            if (cfg.nemotron.d_model == 0 or cfg.nemotron.encoder_layers == 0 or cfg.nemotron.vocab_size == 0 or cfg.nemotron.decoder_hidden == 0) return error.InvalidConfig;
            cfg.frontend.n_mels = cfg.nemotron.n_mels;
        },
        .parakeet_asr => {
            const ec = subObj(root, "encoder_config") orelse root;
            cfg.parakeet = .{
                .d_model = try uintAny(ec, &.{"hidden_size"}, 0),
                .encoder_layers = try uintAny(ec, &.{"num_hidden_layers"}, 0),
                .encoder_heads = try uintAny(ec, &.{"num_attention_heads"}, 0),
                .intermediate = try uintAny(ec, &.{"intermediate_size"}, 0),
                .conv_kernel = try uintAny(ec, &.{"conv_kernel_size"}, 9),
                .subsample_channels = try uintAny(ec, &.{"subsampling_conv_channels"}, 256),
                .n_mels = try uintAny(ec, &.{"num_mel_bins"}, 128),
                .vocab_size = try uintField(root, "vocab_size", 0),
                .blank_id = try uintField(root, "blank_token_id", 8192),
                .decoder_hidden = try uintField(root, "decoder_hidden_size", 0),
                .decoder_layers = try uintField(root, "num_decoder_layers", 0),
            };
            if (root.get("durations")) |dv| {
                if (dv.* == .array) {
                    var n: u32 = 0;
                    for (dv.array) |e| {
                        if (n >= cfg.parakeet.durations.len) break;
                        const v = e.asInt() orelse continue;
                        if (v < 0 or v > 1_000_000) continue;
                        cfg.parakeet.durations[n] = @intCast(v);
                        n += 1;
                    }
                    if (n > 0) cfg.parakeet.durations_len = n;
                }
            }
            if (cfg.parakeet.d_model == 0 or cfg.parakeet.encoder_layers == 0 or cfg.parakeet.encoder_heads == 0 or cfg.parakeet.vocab_size == 0 or cfg.parakeet.decoder_hidden == 0) return error.InvalidConfig;
            cfg.frontend.n_mels = cfg.parakeet.n_mels;
        },
        .omniasr_ctc => {
            const ac = subObj(root, "audio_config") orelse root;
            var oc: OmniasrCfg = .{
                .hidden = try uintAny(ac, &.{"hidden_size"}, 0),
                .layers = try uintAny(ac, &.{"num_hidden_layers"}, 0),
                .heads = try uintAny(ac, &.{"num_attention_heads"}, 0),
                .intermediate = try uintAny(ac, &.{"intermediate_size"}, 0),
                .pos_groups = try uintAny(ac, &.{"num_conv_pos_embedding_groups"}, 16),
                .pos_kernel = try uintAny(ac, &.{"num_conv_pos_embeddings"}, 128),
                .vocab_size = try uintField(root, "vocab_size", 0),
                .blank_id = try uintField(root, "pad_token_id", 1),
            };
            const readArr = struct {
                fn f(v: json.Value, key: []const u8, out: []u32) u32 {
                    const arr = v.get(key) orelse return 0;
                    if (arr.* != .array) return 0;
                    var n: u32 = 0;
                    for (arr.array) |e| {
                        if (n >= out.len) break;
                        const x = e.asInt() orelse continue;
                        if (x < 0 or x > 1_000_000) continue;
                        out[n] = @intCast(x);
                        n += 1;
                    }
                    return n;
                }
            }.f;
            oc.conv_stages = readArr(ac, "conv_dim", &oc.conv_dim);
            _ = readArr(ac, "conv_kernel", &oc.conv_kernel);
            _ = readArr(ac, "conv_stride", &oc.conv_stride);
            cfg.omniasr = oc;
            if (oc.hidden == 0 or oc.layers == 0 or oc.heads == 0 or oc.vocab_size == 0 or oc.conv_stages == 0) return error.InvalidConfig;
        },
        .sensevoice => {
            const sc = subObj(root, "sensevoice_config") orelse root;
            cfg.sensevoice = .{
                .input_size = try uintAny(sc, &.{"input_size"}, 560),
                .output_size = try uintAny(sc, &.{ "output_size", "d_model" }, 512),
                .attention_heads = try uintAny(sc, &.{ "attention_heads", "num_attention_heads" }, 4),
                .linear_units = try uintAny(sc, &.{ "linear_units", "intermediate_size" }, 2048),
                .num_blocks = try uintAny(sc, &.{"num_blocks"}, 50),
                .tp_blocks = try uintAny(sc, &.{"tp_blocks"}, 20),
                .kernel_size = try uintAny(sc, &.{"kernel_size"}, 11),
                .n_mels = try uintAny(sc, &.{ "n_mels", "num_mel_bins" }, 80),
                .lfr_m = try uintAny(sc, &.{"lfr_m"}, 7),
                .lfr_n = try uintAny(sc, &.{"lfr_n"}, 6),
                .vocab_size = try uintAny(sc, &.{"vocab_size"}, 0),
                .blank_id = try uintAny(sc, &.{"blank_id"}, 0),
            };
            if (cfg.sensevoice.output_size == 0 or cfg.sensevoice.num_blocks == 0) return error.InvalidConfig;
            cfg.frontend.n_mels = cfg.sensevoice.n_mels;
        },
        .fun_asr_nano => {
            cfg.fun_asr = .{};
            cfg.frontend.n_mels = cfg.fun_asr.n_mels;
        },
        .moonshine => moonshine_blk: {
            if (subObj(root, "encoder_config") != null) {
                // Streaming checkpoints also get the dedicated config, which
                // the incremental stream API needs. Layouts moonshine.zig
                // cannot describe (small/medium: different encoder/decoder
                // widths, head_dim != d_model/heads) run fully on
                // moonshine_streaming.zig.
                if (parseMoonshineStreamingCfg(root)) |sc| {
                    cfg.moonshine_streaming = sc;
                    if (!moonshineCanDescribe(sc)) {
                        cfg.family = .moonshine_streaming;
                        cfg.frontend.n_mels = 1;
                        break :moonshine_blk;
                    }
                } else |_| {}
            }
            if (subObj(root, "encoder_config")) |ec| {
                // Streaming layout: encoder knobs live in encoder_config,
                // decoder knobs at the root, RoPE settings nested under
                // rope_parameters. frame_len derives from
                // sample_rate * frame_ms.
                var ms: MoonshineCfg = .{
                    .streaming = true,
                    .d_model = try uintAny(ec, &.{"hidden_size"}, try uintField(root, "hidden_size", 0)),
                    .encoder_layers = try uintAny(ec, &.{"num_hidden_layers"}, 0),
                    .decoder_layers = try uintField(root, "num_hidden_layers", 0),
                    .encoder_heads = try uintAny(ec, &.{"num_attention_heads"}, 0),
                    .decoder_heads = try uintField(root, "num_attention_heads", 0),
                    .encoder_kv_heads = try uintAny(ec, &.{"num_key_value_heads"}, 0),
                    .decoder_kv_heads = try uintField(root, "num_key_value_heads", 0),
                    .intermediate = try uintField(root, "intermediate_size", 0),
                    .vocab_size = try uintField(root, "vocab_size", 0),
                    .max_position_embeddings = try uintField(root, "max_position_embeddings", 4096),
                    .bos_id = try uintField(root, "bos_token_id", 1),
                    .eos_id = try uintField(root, "eos_token_id", 2),
                    .pad_id = try uintField(root, "pad_token_id", 0),
                };
                const rp = subObj(root, "rope_parameters") orelse root;
                ms.rope_theta = floatField(rp, "rope_theta", 10000);
                ms.partial_rotary_factor = floatField(rp, "partial_rotary_factor", 1.0);
                const sr = @max(floatField(ec, "sample_rate", 16000), 1);
                const frame_ms = floatField(ec, "frame_ms", 0);
                ms.frame_len = @intFromFloat(@round(sr * frame_ms / 1000.0));
                if (ms.frame_len == 0 or ms.encoder_layers > ms.enc_window_left.len) return error.InvalidConfig;
                if (ec.get("sliding_windows")) |sw| {
                    if (sw.* == .array) {
                        for (sw.array, 0..) |pair, i| {
                            if (i >= ms.enc_window_left.len) break;
                            if (pair == .array and pair.array.len >= 2) {
                                const l = pair.array[0].asInt() orelse 0;
                                const r = pair.array[1].asInt() orelse 0;
                                ms.enc_window_left[i] = @intCast(@max(l, 0));
                                ms.enc_window_right[i] = @intCast(@max(r, 0));
                            }
                        }
                    }
                }
                if (try uintAny(ec, &.{"head_dim"}, 0) != 0 or try uintField(root, "head_dim", 0) != 0) {
                    const hd = try uintAny(ec, &.{"head_dim"}, try uintField(root, "head_dim", 0));
                    if (ms.encoder_heads != 0 and ms.d_model / ms.encoder_heads != hd) return error.InvalidConfig;
                }
                cfg.moonshine = ms;
            } else {
                cfg.moonshine = .{
                    .d_model = try uintField(root, "hidden_size", 0),
                    .encoder_layers = try uintField(root, "encoder_num_hidden_layers", 0),
                    .decoder_layers = try uintField(root, "decoder_num_hidden_layers", 0),
                    .encoder_heads = try uintField(root, "encoder_num_attention_heads", 0),
                    .decoder_heads = try uintField(root, "decoder_num_attention_heads", 0),
                    .encoder_kv_heads = try uintField(root, "encoder_num_key_value_heads", 0),
                    .decoder_kv_heads = try uintField(root, "decoder_num_key_value_heads", 0),
                    .intermediate = try uintField(root, "intermediate_size", 0),
                    .vocab_size = try uintField(root, "vocab_size", 0),
                    .max_position_embeddings = try uintField(root, "max_position_embeddings", 194),
                    .rope_theta = floatField(root, "rope_theta", 10000),
                    .partial_rotary_factor = floatField(root, "partial_rotary_factor", 1.0),
                    .bos_id = try uintField(root, "bos_token_id", 1),
                    .eos_id = try uintField(root, "eos_token_id", 2),
                    .pad_id = try uintField(root, "pad_token_id", 2),
                };
            }
            if (cfg.moonshine.encoder_kv_heads == 0) cfg.moonshine.encoder_kv_heads = cfg.moonshine.encoder_heads;
            if (cfg.moonshine.decoder_kv_heads == 0) cfg.moonshine.decoder_kv_heads = cfg.moonshine.decoder_heads;
            if (cfg.moonshine.d_model == 0 or cfg.moonshine.encoder_layers == 0 or cfg.moonshine.decoder_layers == 0 or cfg.moonshine.encoder_heads == 0 or cfg.moonshine.decoder_heads == 0 or cfg.moonshine.vocab_size == 0 or cfg.moonshine.intermediate == 0) return error.InvalidConfig;
            if (cfg.moonshine.d_model % cfg.moonshine.encoder_heads != 0 or cfg.moonshine.d_model % cfg.moonshine.decoder_heads != 0) return error.InvalidConfig;
            cfg.frontend.n_mels = 1;
        },
        .moonshine_streaming => return error.InvalidConfig,
        .zipformer => {
            var zc = ZipCfg{};
            const readArr = struct {
                fn f(rootv: json.Value, key: []const u8, out: []u32) usize {
                    const v = rootv.get(key) orelse return 0;
                    if (v.* != .array) return 0;
                    var n: usize = 0;
                    for (v.array) |e| {
                        if (n >= out.len) break;
                        const x = e.asInt() orelse continue;
                        if (x < 0 or x > 1_000_000) continue;
                        out[n] = @intCast(x);
                        n += 1;
                    }
                    return n;
                }
            }.f;
            const ns = readArr(root, "encoder_dim", &zc.encoder_dim);
            if (ns == 0) return error.InvalidConfig;
            zc.num_stacks = @intCast(ns);
            if (readArr(root, "num_encoder_layers", &zc.num_layers) != ns) return error.InvalidConfig;
            if (readArr(root, "downsampling_factor", &zc.downsampling_factor) != ns) return error.InvalidConfig;
            if (readArr(root, "num_heads", &zc.num_heads) != ns) return error.InvalidConfig;
            if (readArr(root, "feedforward_dim", &zc.ff_dim) != ns) return error.InvalidConfig;
            if (readArr(root, "cnn_module_kernel", &zc.cnn_kernel) != ns) return error.InvalidConfig;
            zc.query_head_dim = try uintField(root, "query_head_dim", 32);
            zc.value_head_dim = try uintField(root, "value_head_dim", 12);
            zc.pos_head_dim = try uintField(root, "pos_head_dim", 4);
            zc.pos_dim = try uintField(root, "pos_dim", 48);
            zc.output_downsampling_factor = try uintField(root, "output_downsampling_factor", 2);
            zc.feature_dim = try uintAny(root, &.{ "feature_dim", "input_dim" }, 80);
            zc.vocab_size = try uintField(root, "vocab_size", 0);
            zc.blank_id = try uintField(root, "blank_id", 0);
            const dcl = try uintField(root, "decode_chunk_len", 0);
            zc.chunk_frames = if (dcl > 0) dcl / 2 else try uintField(root, "chunk_frames", 0);
            zc.left_context_frames = try uintField(root, "left_context_frames", 256);
            if (root.get("has_encoder_proj")) |v| if (v.asBool()) |b| {
                zc.has_encoder_proj = b;
            };
            if (root.get("is_ctc")) |v| if (v.asBool()) |b| {
                zc.is_ctc = b;
            };
            zc.decoder_dim = try uintField(root, "decoder_dim", 0);
            zc.joiner_dim = try uintField(root, "joiner_dim", 0);
            zc.context_size = try uintField(root, "context_size", 2);
            if (root.get("use_model_avg")) |v| if (v.asBool()) |b| {
                zc.use_model_avg = b;
            };
            if (root.get("use_whisper_features")) |v| if (v.asBool()) |b| {
                zc.use_whisper_features = b;
            };
            zc.stream_T = try uintField(root, "stream_T", 0);
            zc.stream_shift = try uintField(root, "stream_shift", 0);
            // chunk_frames==0 is the dynamic-full sentinel (whole sequence one chunk)
            if (zc.vocab_size == 0 or zc.output_downsampling_factor != 2) return error.InvalidConfig;
            cfg.zipformer = zc;
            cfg.frontend.n_mels = zc.feature_dim;
        },
        .xasr_onnx => {
            const dcl = try uintField(root, "decode_chunk_len", 0);
            cfg.xasr_onnx = .{
                .chunk_frames = if (dcl > 0) dcl / 2 else try uintField(root, "chunk_frames", 8),
                .left_context_frames = try uintField(root, "left_context_frames", 96),
                .blank_id = try uintField(root, "blank_id", 0),
                .context_size = try uintField(root, "context_size", 2),
                .vocab_size = try uintField(root, "vocab_size", 0),
                .feature_dim = try uintAny(root, &.{ "feature_dim", "input_dim" }, 80),
                .tail_padding = @floatCast(floatField(root, "tail_padding", 0.66)),
                .is_ctc = if (root.get("is_ctc")) |v| (v.asBool() orelse false) else false,
            };
            if (cfg.xasr_onnx.chunk_frames == 0) return error.InvalidConfig;
            cfg.frontend.n_mels = cfg.xasr_onnx.feature_dim;
        },
        .unknown => unreachable,
    }
    if (intField(root, "no_repeat_ngram_size")) |v| if (v >= 0) {
        cfg.no_repeat_ngram = @intCast(v);
    };
    _ = alloc;
    return cfg;
}

pub fn parseGenerationEos(alloc: std.mem.Allocator, src: []const u8) LoadError![]const u32 {
    const root = json.parse(alloc, src) catch |e| switch (e) {
        error.InvalidJson => return error.InvalidHeader,
        error.OutOfMemory => return error.OutOfMemory,
    };
    const v = root.get("eos_token_id") orelse return &.{};
    if (v.asInt()) |one| {
        if (one < 0) return &.{};
        const out = alloc.alloc(u32, 1) catch return error.OutOfMemory;
        out[0] = @intCast(one);
        return out;
    }
    if (v.* == .array) {
        var list: std.ArrayList(u32) = .empty;
        errdefer list.deinit(alloc);
        for (v.array) |e| {
            if (e.asInt()) |x| if (x >= 0) list.append(alloc, @intCast(x)) catch return error.OutOfMemory;
        }
        return list.toOwnedSlice(alloc) catch return error.OutOfMemory;
    }
    return &.{};
}

pub const GenerationLists = struct {
    eos: []const u32 = &.{},
    suppress: []const u32 = &.{},
    begin_suppress: []const u32 = &.{},
    max_new_tokens: u32 = 0,
    max_length: u32 = 0,
    max_new_tokens_explicit: bool = false,
    no_repeat_ngram: ?u32 = null,
    decoder_start_token_id: ?u32 = null,
    default_language_token_id: ?u32 = null,
    task_token_id: ?u32 = null,
    no_timestamps_token_id: ?u32 = null,
    return_timestamps: ?bool = null,
};

fn intListField(alloc: std.mem.Allocator, root: json.Value, key: []const u8) LoadError![]const u32 {
    const v = root.get(key) orelse return &.{};
    if (v.asInt()) |one| {
        if (one < 0) return &.{};
        const out = alloc.alloc(u32, 1) catch return error.OutOfMemory;
        out[0] = @intCast(one);
        return out;
    }
    if (v.* == .array) {
        var list: std.ArrayList(u32) = .empty;
        errdefer list.deinit(alloc);
        for (v.array) |e| {
            if (e.asInt()) |x| if (x >= 0) list.append(alloc, @intCast(x)) catch return error.OutOfMemory;
        }
        return list.toOwnedSlice(alloc) catch return error.OutOfMemory;
    }
    return &.{};
}

fn optionalTokenId(v: json.Value) ?u32 {
    const x = v.asInt() orelse return null;
    if (x < 0 or x > 1_000_000) return null;
    return @intCast(x);
}

/// Resolve Whisper generation-config indirection of the form
/// `language` + `lang_to_id` or `task` + `task_to_id`. Language map keys
/// are angle-bracketed (`<|fi|>`); task map keys are bare (`transcribe`).
fn mappedGenerationId(alloc: std.mem.Allocator, root: json.Value, scalar_key: []const u8, map_key: []const u8, angle_brackets: bool) LoadError!?u32 {
    const scalar_v = root.get(scalar_key) orelse return null;
    const scalar_raw = scalar_v.asString() orelse return null;
    const scalar = json.decodeString(alloc, scalar_raw) catch |e| switch (e) {
        error.InvalidJson => return error.InvalidHeader,
        error.OutOfMemory => return error.OutOfMemory,
    };
    const map = subObj(root, map_key) orelse return null;
    const lookup = if (angle_brackets)
        std.fmt.allocPrint(alloc, "<|{s}|>", .{scalar}) catch return error.OutOfMemory
    else
        scalar;
    const id_v = map.get(lookup) orelse return null;
    return optionalTokenId(id_v.*);
}

pub fn parseGenerationLists(alloc: std.mem.Allocator, src: []const u8) LoadError!GenerationLists {
    const root = json.parse(alloc, src) catch |e| switch (e) {
        error.InvalidJson => return error.InvalidHeader,
        error.OutOfMemory => return error.OutOfMemory,
    };
    var out = GenerationLists{};
    out.eos = try intListField(alloc, root, "eos_token_id");
    out.suppress = try intListField(alloc, root, "suppress_tokens");
    out.begin_suppress = try intListField(alloc, root, "begin_suppress_tokens");
    if (root.get("max_new_tokens")) |v| if (v.asInt()) |x| if (x > 0) {
        out.max_new_tokens = @intCast(x);
        out.max_new_tokens_explicit = true;
    };
    if (root.get("max_length")) |v| if (v.asInt()) |x| if (x > 0) {
        out.max_length = @intCast(x);
    };
    if (root.get("no_repeat_ngram_size")) |v| if (v.asInt()) |x| if (x >= 0) {
        out.no_repeat_ngram = @intCast(x);
    };
    if (root.get("decoder_start_token_id")) |v| out.decoder_start_token_id = optionalTokenId(v.*);
    if (root.get("no_timestamps_token_id")) |v| out.no_timestamps_token_id = optionalTokenId(v.*);
    if (root.get("return_timestamps")) |v| out.return_timestamps = v.asBool();
    out.default_language_token_id = try mappedGenerationId(alloc, root, "language", "lang_to_id", true);
    out.task_token_id = try mappedGenerationId(alloc, root, "task", "task_to_id", false);
    return out;
}

pub fn parsePromptDictionary(alloc: std.mem.Allocator, src: []const u8) LoadError![]const PromptEntry {
    const root = json.parse(alloc, src) catch |e| switch (e) {
        error.InvalidJson => return error.InvalidHeader,
        error.OutOfMemory => return error.OutOfMemory,
    };
    const dict = root.get("prompt_dictionary") orelse return &.{};
    if (dict.* != .object) return &.{};
    var list: std.ArrayList(PromptEntry) = .empty;
    errdefer list.deinit(alloc);
    for (dict.object) |f| {
        const idv = f.value.asInt() orelse continue;
        if (idv < 0) continue;
        const code = json.decodeString(alloc, f.key) catch |e| switch (e) {
            error.InvalidJson => return error.InvalidHeader,
            error.OutOfMemory => return error.OutOfMemory,
        };
        list.append(alloc, .{ .code = code, .id = @intCast(idv) }) catch return error.OutOfMemory;
    }
    return list.toOwnedSlice(alloc) catch return error.OutOfMemory;
}

pub fn promptIdFor(cfg: NemotronCfg, lang: []const u8) u32 {
    if (std.mem.eql(u8, lang, "auto") or lang.len == 0) return cfg.default_prompt_id;
    for (cfg.prompt_dict) |e| {
        if (std.mem.eql(u8, e.code, lang)) return e.id;
    }
    // Bare-code fallback against a few locale spellings present in the dictionary.
    var buf1: [16]u8 = undefined;
    var buf2: [16]u8 = undefined;
    if (std.mem.indexOfScalar(u8, lang, '-') == null and lang.len <= 6) {
        var up_buf: [8]u8 = undefined;
        for (lang, 0..) |c, idx| up_buf[idx] = std.ascii.toUpper(c);
        const up = up_buf[0..lang.len];
        if (std.fmt.bufPrint(&buf1, "{s}-{s}", .{ lang, up })) |cand| {
            for (cfg.prompt_dict) |e| {
                if (std.mem.eql(u8, e.code, cand)) return e.id;
            }
        } else |_| {}
        if (std.fmt.bufPrint(&buf2, "{s}-EN", .{lang})) |cand| {
            for (cfg.prompt_dict) |e| {
                if (std.mem.eql(u8, e.code, cand)) return e.id;
            }
        } else |_| {}
    }
    return cfg.default_prompt_id;
}

/// Minimal parser for the subset of FunASR `config.yaml` used by
/// SenseVoiceSmall checkpoints (`encoder_conf` / `frontend_conf` / `model_conf`
/// scalar `key: value` lines). Unknown keys are ignored.
pub fn parseSenseVoiceYaml(alloc: std.mem.Allocator, src: []const u8) LoadError!ModelConfig {
    _ = alloc;
    var cfg = ModelConfig{ .family = .sensevoice, .frontend = .{} };
    var sc = SenseCfg{};
    var section: []const u8 = "";
    var fs: u32 = 16000;
    var frame_ms: u32 = 25;
    var shift_ms: u32 = 10;
    var lines = std.mem.splitScalar(u8, src, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (line.len == 0 or line[0] == '#') continue;
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
        const key = std.mem.trim(u8, line[0..colon], " ");
        const val = std.mem.trim(u8, line[colon + 1 ..], " ");
        const indented = raw.len > 0 and (raw[0] == ' ' or raw[0] == '\t');
        if (!indented and val.len == 0) {
            section = key;
            continue;
        }
        const num = std.fmt.parseInt(i64, val, 10) catch continue;
        if (num < 0 or num > 1_000_000) continue;
        const u: u32 = @intCast(num);
        if (std.mem.eql(u8, section, "encoder_conf")) {
            if (std.mem.eql(u8, key, "output_size")) sc.output_size = u;
            if (std.mem.eql(u8, key, "attention_heads")) sc.attention_heads = u;
            if (std.mem.eql(u8, key, "linear_units")) sc.linear_units = u;
            if (std.mem.eql(u8, key, "num_blocks")) sc.num_blocks = u;
            if (std.mem.eql(u8, key, "tp_blocks")) sc.tp_blocks = u;
            if (std.mem.eql(u8, key, "kernel_size")) sc.kernel_size = u;
        } else if (std.mem.eql(u8, section, "frontend_conf")) {
            if (std.mem.eql(u8, key, "fs")) fs = u;
            if (std.mem.eql(u8, key, "n_mels")) sc.n_mels = u;
            if (std.mem.eql(u8, key, "frame_length")) frame_ms = u;
            if (std.mem.eql(u8, key, "frame_shift")) shift_ms = u;
            if (std.mem.eql(u8, key, "lfr_m")) sc.lfr_m = u;
            if (std.mem.eql(u8, key, "lfr_n")) sc.lfr_n = u;
        }
    }
    sc.input_size = sc.n_mels * sc.lfr_m;
    sc.win_length = frame_ms * fs / 1000;
    cfg.sensevoice = sc;
    cfg.frontend.sample_rate = fs;
    cfg.frontend.n_fft = 512;
    cfg.frontend.hop = shift_ms * fs / 1000;
    cfg.frontend.n_mels = sc.n_mels;
    if (sc.output_size == 0 or sc.num_blocks == 0) return error.InvalidConfig;
    return cfg;
}

/// Minimal parser for Fun-ASR-Nano-2512 `config.yaml` (`model: FunASRNano`).
/// Only `frontend_conf` scalars are extracted (mirroring
/// `parseSenseVoiceYaml`); audio/LLM dims are inferred from tensors by the
/// model implementation, so the config stays lean. `window: hamming` is
/// non-numeric and skipped by the integer parse; the engine's mel params for
/// this family hard-code the Hamming window.
pub fn parseFunAsrNanoYaml(alloc: std.mem.Allocator, src: []const u8) LoadError!ModelConfig {
    _ = alloc;
    var cfg = ModelConfig{ .family = .fun_asr_nano, .frontend = .{} };
    var fc = FunAsrCfg{};
    var section: []const u8 = "";
    var fs: u32 = 16000;
    var frame_ms: u32 = 25;
    var shift_ms: u32 = 10;
    var lines = std.mem.splitScalar(u8, src, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (line.len == 0 or line[0] == '#') continue;
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
        const key = std.mem.trim(u8, line[0..colon], " ");
        const val = std.mem.trim(u8, line[colon + 1 ..], " ");
        const indented = raw.len > 0 and (raw[0] == ' ' or raw[0] == '\t');
        if (!indented and val.len == 0) {
            section = key;
            continue;
        }
        const num = std.fmt.parseInt(i64, val, 10) catch continue;
        if (num < 0 or num > 1_000_000) continue;
        const u: u32 = @intCast(num);
        if (std.mem.eql(u8, section, "frontend_conf")) {
            if (std.mem.eql(u8, key, "fs")) fs = u;
            if (std.mem.eql(u8, key, "n_mels")) fc.n_mels = u;
            if (std.mem.eql(u8, key, "frame_length")) frame_ms = u;
            if (std.mem.eql(u8, key, "frame_shift")) shift_ms = u;
            if (std.mem.eql(u8, key, "lfr_m")) fc.lfr_m = u;
            if (std.mem.eql(u8, key, "lfr_n")) fc.lfr_n = u;
        }
    }
    fc.input_size = fc.n_mels * fc.lfr_m;
    fc.win_length = frame_ms * fs / 1000;
    cfg.fun_asr = fc;
    cfg.frontend.sample_rate = fs;
    cfg.frontend.n_fft = 512;
    cfg.frontend.hop = shift_ms * fs / 1000;
    cfg.frontend.n_mels = fc.n_mels;
    if (fc.n_mels == 0 or fc.lfr_m == 0 or fc.lfr_n == 0 or fs == 0 or shift_ms == 0) return error.InvalidConfig;
    return cfg;
}

test "detect families" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const w = try parseConfig(a,
        \\{"model_type":"whisper","d_model":384,"encoder_layers":6,"decoder_layers":6,"encoder_attention_heads":6,"decoder_attention_heads":6,"n_mels":80,"vocab_size":51865}
    );
    try std.testing.expectEqual(Family.whisper, w.family);
    try std.testing.expectEqual(@as(u32, 384), w.whisper.d_model);
    const q = try parseConfig(a,
        \\{"model_type":"qwen3_asr","audio_config":{"d_model":896,"num_hidden_layers":18,"num_attention_heads":14},"text_config":{"hidden_size":1024,"num_hidden_layers":28,"num_attention_heads":16,"num_key_value_heads":8,"head_dim":128,"vocab_size":151936,"rope_theta":1000000}}
    );
    try std.testing.expectEqual(Family.qwen3_asr, q.family);
    try std.testing.expectEqual(@as(u32, 896), q.qwen.audio_d_model);
    try std.testing.expectEqual(@as(u32, 151936), q.qwen.vocab_size);
    const q17 = try parseConfig(a,
        \\{"model_type":"qwen3_asr","thinker_config":{"audio_config":{"d_model":1024,"encoder_layers":24,"num_hidden_layers":24,"encoder_attention_heads":16,"num_attention_heads":16,"downsample_hidden_size":480,"n_window":50,"num_mel_bins":128},"text_config":{"hidden_size":2048,"num_hidden_layers":28,"num_attention_heads":16,"num_key_value_heads":8,"head_dim":128,"vocab_size":151936,"rope_theta":1000000,"rms_norm_eps":0.000001}}}
    );
    try std.testing.expectEqual(Family.qwen3_asr, q17.family);
    try std.testing.expectEqual(@as(u32, 1024), q17.qwen.audio_d_model);
    try std.testing.expectEqual(@as(u32, 24), q17.qwen.audio_layers);
    try std.testing.expectEqual(@as(u32, 16), q17.qwen.audio_heads);
    try std.testing.expectEqual(@as(u32, 2048), q17.qwen.hidden_size);
    try std.testing.expectEqual(@as(u32, 28), q17.qwen.text_layers);
    try std.testing.expectEqual(@as(u32, 16), q17.qwen.text_heads);
    try std.testing.expectEqual(@as(u32, 8), q17.qwen.text_kv_heads);
    try std.testing.expectEqual(@as(u32, 128), q17.qwen.head_dim);
    try std.testing.expectEqual(@as(u32, 151936), q17.qwen.vocab_size);
    try std.testing.expectError(error.InvalidConfig, parseConfig(a, "{\"model_type\":\"whisper\",\"d_model\":100,\"encoder_attention_heads\":3,\"decoder_attention_heads\":3,\"vocab_size\":100}"));
}

test "whisper large-v3 family and generation metadata parsing" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg = try parseConfig(a,
        \\{"model_type":"whisper","d_model":1280,"encoder_layers":32,"decoder_layers":4,"encoder_attention_heads":20,"decoder_attention_heads":20,"encoder_ffn_dim":5120,"decoder_ffn_dim":5120,"num_mel_bins":128,"vocab_size":51866,"max_source_positions":1500,"max_target_positions":448,"decoder_start_token_id":50258}
    );
    try std.testing.expectEqual(@as(u32, 1280), cfg.whisper.d_model);
    try std.testing.expectEqual(@as(u32, 32), cfg.whisper.encoder_layers);
    try std.testing.expectEqual(@as(u32, 4), cfg.whisper.decoder_layers);
    try std.testing.expectEqual(@as(u32, 128), cfg.whisper.n_mels);
    try std.testing.expectEqual(@as(u32, 5120), cfg.whisper.d_ff);
    try std.testing.expectEqual(@as(u32, 5120), cfg.whisper.decoder_d_ff);
    try std.testing.expectEqual(@as(?u32, 50258), cfg.whisper.decoder_start_token_id);

    const gl = try parseGenerationLists(a,
        \\{"eos_token_id":51865,"decoder_start_token_id":51866,"language":"fi","lang_to_id":{"<|fi|>":51885},"task":"transcribe","task_to_id":{"transcribe":51968,"translate":51967},"no_timestamps_token_id":51972,"suppress_tokens":[],"begin_suppress_tokens":[220,50257],"max_length":448}
    );
    try std.testing.expectEqualSlices(u32, &.{51865}, gl.eos);
    try std.testing.expectEqual(@as(usize, 0), gl.suppress.len);
    try std.testing.expectEqualSlices(u32, &.{ 220, 50257 }, gl.begin_suppress);
    try std.testing.expectEqual(@as(?u32, 51866), gl.decoder_start_token_id);
    try std.testing.expectEqual(@as(?u32, 51885), gl.default_language_token_id);
    try std.testing.expectEqual(@as(?u32, 51968), gl.task_token_id);
    try std.testing.expectEqual(@as(?u32, 51972), gl.no_timestamps_token_id);
}

test "no_repeat_ngram parsing" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const gl = try parseGenerationLists(a, "{\"eos_token_id\":1,\"no_repeat_ngram_size\":3}");
    try std.testing.expectEqual(@as(?u32, 3), gl.no_repeat_ngram);
    const gl2 = try parseGenerationLists(a, "{\"eos_token_id\":[1,2]}");
    try std.testing.expectEqual(@as(?u32, null), gl2.no_repeat_ngram);
    const w = try parseConfig(a,
        \\{"model_type":"whisper","d_model":384,"encoder_layers":6,"decoder_layers":6,"encoder_attention_heads":6,"decoder_attention_heads":6,"n_mels":80,"vocab_size":51865}
    );
    try std.testing.expectEqual(@as(u32, 0), w.no_repeat_ngram);
    const q = try parseConfig(a,
        \\{"model_type":"qwen3_asr","thinker_config":{"audio_config":{"d_model":896,"num_hidden_layers":18,"num_attention_heads":14},"text_config":{"hidden_size":1024,"num_hidden_layers":28,"num_attention_heads":16,"num_key_value_heads":8,"head_dim":128,"vocab_size":151936,"no_repeat_ngram_size":5}}}
    );
    try std.testing.expectEqual(@as(u32, 5), q.no_repeat_ngram);
}

test "nemotron and sensevoice config parsing" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const n = try parseConfig(a,
        \\{"model_type":"nemotron3_5_asr","vocab_size":13088,"blank_token_id":13087,"decoder_hidden_size":640,"num_decoder_layers":2,"max_symbols_per_step":10,"num_prompts":128,"prompt_intermediate_size":2048,"default_prompt_id":101,"encoder_config":{"hidden_size":1024,"num_hidden_layers":24,"num_attention_heads":8,"num_mel_bins":128,"sliding_window":57,"default_num_lookahead_tokens":3}}
    );
    try std.testing.expectEqual(Family.nemotron_asr, n.family);
    try std.testing.expectEqual(@as(u32, 1024), n.nemotron.d_model);
    try std.testing.expectEqual(@as(u32, 13087), n.nemotron.blank_id);
    try std.testing.expectEqual(@as(u32, 640), n.nemotron.decoder_hidden);
    try std.testing.expectEqual(@as(u32, 101), promptIdFor(n.nemotron, "auto"));
    const dict = try parsePromptDictionary(a, "{\"prompt_dictionary\":{\"en-US\":0,\"de\":9,\"zh-ZH\":4,\"auto\":101}}");
    var n2 = n;
    n2.nemotron.prompt_dict = dict;
    try std.testing.expectEqual(@as(u32, 0), promptIdFor(n2.nemotron, "en-US"));
    try std.testing.expectEqual(@as(u32, 9), promptIdFor(n2.nemotron, "de"));
    try std.testing.expectEqual(@as(u32, 4), promptIdFor(n2.nemotron, "zh"));
    try std.testing.expectEqual(@as(u32, 101), promptIdFor(n2.nemotron, "xx"));
    const sv = try parseConfig(a,
        \\{"model_type":"sensevoice","input_size":560,"output_size":512,"attention_heads":4,"linear_units":2048,"num_blocks":50,"tp_blocks":20,"kernel_size":11,"n_mels":80,"lfr_m":7,"lfr_n":6,"vocab_size":25055}
    );
    try std.testing.expectEqual(Family.sensevoice, sv.family);
    try std.testing.expectEqual(@as(u32, 560), sv.sensevoice.input_size);
    const y = try parseSenseVoiceYaml(a,
        \\encoder: SenseVoiceEncoderSmall
        \\encoder_conf:
        \\    output_size: 512
        \\    attention_heads: 4
        \\    linear_units: 2048
        \\    num_blocks: 50
        \\    tp_blocks: 20
        \\    kernel_size: 11
        \\frontend_conf:
        \\    fs: 16000
        \\    n_mels: 80
        \\    frame_length: 25
        \\    frame_shift: 10
        \\    lfr_m: 7
        \\    lfr_n: 6
    );
    try std.testing.expectEqual(Family.sensevoice, y.family);
    try std.testing.expectEqual(@as(u32, 512), y.sensevoice.output_size);
    try std.testing.expectEqual(@as(u32, 560), y.sensevoice.input_size);
    try std.testing.expectEqual(@as(u32, 160), y.frontend.hop);
}

test "moonshine streaming config parsing" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const m = try parseConfig(a,
        \\{"model_type":"moonshine_streaming","hidden_size":320,"num_hidden_layers":6,"num_attention_heads":8,"num_key_value_heads":8,"head_dim":40,"intermediate_size":1280,"vocab_size":32768,"max_position_embeddings":4096,"bos_token_id":1,"eos_token_id":2,"pad_token_id":0,"rope_parameters":{"partial_rotary_factor":0.8,"rope_theta":10000.0,"rope_type":"default"},"encoder_config":{"hidden_size":320,"intermediate_size":1280,"num_attention_heads":8,"num_hidden_layers":6,"num_key_value_heads":8,"head_dim":40,"frame_ms":5.0,"sample_rate":16000,"sliding_windows":[[16,4],[16,4],[16,0],[16,0],[16,4],[16,4]]}}
    );
    try std.testing.expectEqual(Family.moonshine, m.family);
    try std.testing.expectEqual(true, m.moonshine.streaming);
    try std.testing.expectEqual(@as(u32, 320), m.moonshine.d_model);
    try std.testing.expectEqual(@as(u32, 6), m.moonshine.encoder_layers);
    try std.testing.expectEqual(@as(u32, 6), m.moonshine.decoder_layers);
    try std.testing.expectEqual(@as(u32, 80), m.moonshine.frame_len);
    try std.testing.expectEqual(@as(u32, 0), m.moonshine.pad_id);
    try std.testing.expectEqual(@as(u32, 16), m.moonshine.enc_window_left[0]);
    try std.testing.expectEqual(@as(u32, 4), m.moonshine.enc_window_right[0]);
    try std.testing.expectEqual(@as(u32, 0), m.moonshine.enc_window_right[2]);
    try std.testing.expectEqual(@as(f64, 0.8), m.moonshine.partial_rotary_factor);
}

test "moonshine streaming small routes to the streaming module" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const m = try parseConfig(arena.allocator(),
        \\{"model_type":"moonshine_streaming","hidden_size":512,"num_hidden_layers":10,"num_attention_heads":8,"num_key_value_heads":8,"head_dim":64,"intermediate_size":2048,"vocab_size":32768,"max_position_embeddings":4096,"bos_token_id":1,"eos_token_id":2,"pad_token_id":0,"tie_word_embeddings":false,"rope_parameters":{"partial_rotary_factor":0.5,"rope_theta":10000.0,"rope_type":"default"},"encoder_config":{"hidden_size":620,"intermediate_size":2480,"num_attention_heads":8,"num_hidden_layers":10,"num_key_value_heads":8,"head_dim":64,"frame_ms":5.0,"sample_rate":16000,"sliding_windows":[[16,4],[16,4],[16,0],[16,0],[16,0],[16,0],[16,0],[16,0],[16,4],[16,4]]}}
    );
    try std.testing.expectEqual(Family.moonshine_streaming, m.family);
    try std.testing.expectEqual(@as(u32, 620), m.moonshine_streaming.enc_d_model);
    try std.testing.expectEqual(@as(u32, 512), m.moonshine_streaming.dec_d_model);
    try std.testing.expectEqual(@as(u32, 64), m.moonshine_streaming.enc_head_dim);
    try std.testing.expectEqual(@as(u32, 1), m.frontend.n_mels);
}

test "fun_asr_nano yaml parsing" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const y = try parseFunAsrNanoYaml(a,
        \\model: FunASRNano
        \\audio_encoder_conf:
        \\    output_size: 512
        \\    num_blocks: 50
        \\frontend_conf:
        \\    fs: 16000
        \\    window: hamming
        \\    n_mels: 80
        \\    frame_length: 25
        \\    frame_shift: 10
        \\    lfr_m: 7
        \\    lfr_n: 6
    );
    try std.testing.expectEqual(Family.fun_asr_nano, y.family);
    try std.testing.expectEqual(@as(u32, 80), y.fun_asr.n_mels);
    try std.testing.expectEqual(@as(u32, 7), y.fun_asr.lfr_m);
    try std.testing.expectEqual(@as(u32, 6), y.fun_asr.lfr_n);
    try std.testing.expectEqual(@as(u32, 560), y.fun_asr.input_size);
    try std.testing.expectEqual(@as(u32, 400), y.fun_asr.win_length);
    try std.testing.expectEqual(@as(u32, 16000), y.frontend.sample_rate);
    try std.testing.expectEqual(@as(u32, 512), y.frontend.n_fft);
    try std.testing.expectEqual(@as(u32, 160), y.frontend.hop);
    try std.testing.expectEqual(@as(u32, 80), y.frontend.n_mels);
}
