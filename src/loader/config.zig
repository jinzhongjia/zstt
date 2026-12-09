const std = @import("std");
const json = @import("json.zig");
const dt = @import("dtype.zig");

pub const LoadError = dt.LoadError;

pub const Family = enum { whisper, cohere_asr_v2, qwen3_asr, sensevoice, unknown };

pub const FrontendCfg = struct {
    sample_rate: u32 = 16000,
    n_fft: u32 = 400,
    hop: u32 = 160,
    n_mels: u32 = 80,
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

pub const ModelConfig = struct {
    family: Family,
    frontend: FrontendCfg,
    whisper: WhisperCfg = undefined,
    cohere: CohereCfg = .{},
    qwen: QwenCfg = .{},
    sensevoice: SenseCfg = .{},
    eos_ids: []const u32 = &.{},
    suppress_ids: []const u32 = &.{},
    begin_suppress_ids: []const u32 = &.{},
    max_new_tokens: u32 = 224,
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

pub fn detectFamily(root: json.Value) Family {
    const mt = root.get("model_type");
    if (mt != null and mt.?.asString() != null) {
        const s = mt.?.asString().?;
        if (std.mem.eql(u8, s, "whisper")) return .whisper;
        if (std.mem.indexOf(u8, s, "cohere") != null) return .cohere_asr_v2;
        if (std.mem.indexOf(u8, s, "qwen3_asr") != null or std.mem.indexOf(u8, s, "Qwen3ASR") != null) return .qwen3_asr;
        if (std.mem.eql(u8, s, "sensevoice")) return .sensevoice;
    }
    if (root.get("architectures")) |arch| {
        if (arch.* == .array) {
            for (arch.array) |a| {
                if (a.asString()) |s| {
                    if (std.mem.indexOf(u8, s, "Whisper") != null) return .whisper;
                    if (std.mem.indexOf(u8, s, "Cohere") != null or std.mem.indexOf(u8, s, "cohere") != null) return .cohere_asr_v2;
                    if (std.mem.indexOf(u8, s, "Qwen3ASR") != null) return .qwen3_asr;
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
            cfg.frontend.n_mels = try uintAny(ac, &.{"num_mel_bins"}, 128);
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
                .n_mels = try uintAny(sc, &.{"n_mels", "num_mel_bins"}, 80),
                .lfr_m = try uintAny(sc, &.{"lfr_m"}, 7),
                .lfr_n = try uintAny(sc, &.{"lfr_n"}, 6),
                .vocab_size = try uintAny(sc, &.{"vocab_size"}, 0),
                .blank_id = try uintAny(sc, &.{"blank_id"}, 0),
            };
            if (cfg.sensevoice.output_size == 0 or cfg.sensevoice.num_blocks == 0) return error.InvalidConfig;
            cfg.frontend.n_mels = cfg.sensevoice.n_mels;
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
    no_repeat_ngram: ?u32 = null,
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
    };
    if (root.get("no_repeat_ngram_size")) |v| if (v.asInt()) |x| if (x >= 0) {
        out.no_repeat_ngram = @intCast(x);
    };
    return out;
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
    try std.testing.expectError(error.InvalidConfig, parseConfig(a, "{\"model_type\":\"whisper\",\"d_model\":100,\"encoder_attention_heads\":3,\"decoder_attention_heads\":3,\"vocab_size\":100}"));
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

test "sensevoice config parsing" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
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
