//! 统一引擎：HF 目录 / GGUF 加载、前端调度、三家族转写、C ABI、量化与检查。
const std = @import("std");
const builtin = @import("builtin");
const dt = @import("../loader/dtype.zig");
const st = @import("../loader/safetensors.zig");
const gguf = @import("../loader/gguf.zig");
const cfgmod = @import("../loader/config.zig");
const json = @import("../loader/json.zig");
const wav = @import("../frontend/wav.zig");
const melmod = @import("../frontend/mel.zig");
const dispatch = @import("../kernels/dispatch.zig");
const common = @import("common.zig");
const whisper = @import("whisper.zig");
const cohere = @import("cohere_v2.zig");
const qwen = @import("qwen3_asr.zig");
const tokenizer_mod = @import("../tokenizer/tokenizer.zig");
const platform = @import("../platform/platform.zig");
const vulkan = @import("../platform/vulkan.zig");

pub const LoadError = dt.LoadError;

pub const Options = struct {
    threads: u32 = 0,
    max_new_tokens: i32 = 0, // ≤0 用模型默认
    repetition_penalty: f32 = 1.0,
    debug_dump: bool = false,
    trim_padding: bool = true, // Whisper: 只编码实际帧（与 sherpa-onnx 同策略）；false = HF 补齐 3000 帧
    use_gpu: bool = true,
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
    options: Options = .{},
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
}

fn loadModelStructs(eng: *Engine) LoadError!void {
    switch (eng.config.family) {
        .whisper => eng.whisper_model = try whisper.load(eng.alloc, eng.table, eng.config.whisper),
        .cohere_asr_v2 => eng.cohere_model = try cohere.load(eng.alloc, eng.table, eng.config.cohere),
        .qwen3_asr => eng.qwen_model = try qwen.load(eng.alloc, eng.table, eng.config.qwen),
        .unknown => return error.UnsupportedFormat,
    }
    // EOS：generation_config 已并入 cfg.eos_ids（engine 加载层）；缺失则补 endoftext。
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
    const m = tryMapFile(io, alloc, single) orelse return error.InvalidHeader;
    try mapped.append(alloc, m);
    try st.loadSafetensorsFile(alloc, mapped.items[mapped.items.len - 1].bytes, table);
}

fn loadTokenizerForDir(io: std.Io, alloc: std.mem.Allocator, dir: []const u8) LoadError!tokenizer_mod.Tokenizer {
    const tj = try pathJoin(alloc, dir, "tokenizer.json");
    if (tryReadFile(io, alloc, tj)) |bytes| {
        var tok = try tokenizer_mod.loadTokenizerJson(alloc, bytes);
        const tc = try pathJoin(alloc, dir, "tokenizer_config.json");
        if (tryReadFile(io, alloc, tc)) |cbytes| try tokenizer_mod.mergeAddedTokens(&tok, cbytes);
        return tok;
    }
    const vj = try pathJoin(alloc, dir, "vocab.json");
    const mt = try pathJoin(alloc, dir, "merges.txt");
    const vb = tryReadFile(io, alloc, vj) orelse return error.MissingTensor;
    const mb = tryReadFile(io, alloc, mt) orelse return error.MissingTensor;
    var tok = try tokenizer_mod.loadVocabMerges(alloc, vb, mb);
    const tc = try pathJoin(alloc, dir, "tokenizer_config.json");
    if (tryReadFile(io, alloc, tc)) |cbytes| try tokenizer_mod.mergeAddedTokens(&tok, cbytes);
    return tok;
}

pub fn loadFromPath(io: std.Io, alloc: std.mem.Allocator, path: []const u8, options: Options) LoadError!Engine {
    vulkan.setEnabled(options.use_gpu);
    var mapped: std.ArrayList(platform.Mapped) = .empty;
    errdefer {
        for (mapped.items) |*m| m.deinit(alloc);
        mapped.deinit(alloc);
    }
    var table = st.TensorTable.init(alloc);
    errdefer table.deinit();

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
        };
        try loadModelStructs(&eng);
        return eng;
    }

    const cfg_path = try pathJoin(alloc, path, "config.json");
    const cfg_bytes = tryReadFile(io, alloc, cfg_path) orelse return error.InvalidHeader;
    var cfg = try cfgmod.parseConfig(alloc, cfg_bytes);
    const pp_path = try pathJoin(alloc, path, "preprocessor_config.json");
    if (tryReadFile(io, alloc, pp_path)) |pp| applyPreprocessor(&cfg, pp, alloc);
    const gen_path = try pathJoin(alloc, path, "generation_config.json");
    if (tryReadFile(io, alloc, gen_path)) |gb| {
        if (cfgmod.parseGenerationLists(alloc, gb)) |gl| {
            cfg.eos_ids = gl.eos;
            cfg.suppress_ids = gl.suppress;
            cfg.begin_suppress_ids = gl.begin_suppress;
            if (gl.max_new_tokens > 0) cfg.max_new_tokens = gl.max_new_tokens;
        } else |_| {}
    }
    try loadDirWeights(io, alloc, path, &table, &mapped);
    const tok = try loadTokenizerForDir(io, alloc, path);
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

/// 内存路径（WASM/测试）：单文件 safetensors + config + tokenizer.json。
pub fn loadFromMemory(alloc: std.mem.Allocator, config_bytes: []const u8, weights_bytes: []const u8, tokenizer_bytes: []const u8, options: Options) LoadError!Engine {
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

fn inferConfigFromGguf(alloc: std.mem.Allocator, table: *st.TensorTable, parsed: *gguf.Parsed) LoadError!cfgmod.ModelConfig {
    const arch = (parsed.getMeta("general.architecture") orelse return error.UnsupportedFormat).asString() orelse return error.UnsupportedFormat;
    if (!std.mem.eql(u8, arch, "whisper")) return error.UnsupportedFormat;
    // 优先我们 quantize 写出的 zstt.* 元数据；否则由 HF 名张量形状回推。
    var cfg = cfgmod.ModelConfig{ .family = .whisper, .frontend = .{} };
    const getI = struct {
        fn f(p: *gguf.Parsed, k: []const u8) ?i64 {
            const v = p.getMeta(k) orelse return null;
            return v.asInt();
        }
    }.f;
    if (getI(parsed, "zstt.d_model")) |d| {
        cfg.whisper = .{
            .d_model = @intCast(d),
            .encoder_layers = @intCast(getI(parsed, "zstt.encoder_layers") orelse 0),
            .decoder_layers = @intCast(getI(parsed, "zstt.decoder_layers") orelse 0),
            .encoder_heads = @intCast(getI(parsed, "zstt.encoder_heads") orelse 0),
            .decoder_heads = @intCast(getI(parsed, "zstt.decoder_heads") orelse 0),
            .n_mels = @intCast(getI(parsed, "zstt.n_mels") orelse 80),
            .vocab_size = @intCast(getI(parsed, "zstt.vocab_size") orelse 0),
        };
        if (cfg.whisper.encoder_heads == 0 or cfg.whisper.decoder_heads == 0 or cfg.whisper.vocab_size == 0) {
            // 元数据不完整时回推
            return inferWhisperShapes(alloc, table);
        }
        cfg.frontend.n_mels = cfg.whisper.n_mels;
        return cfg;
    }
    return inferWhisperShapes(alloc, table);
}

fn inferWhisperShapes(_: std.mem.Allocator, table: *st.TensorTable) LoadError!cfgmod.ModelConfig {
    const conv1 = table.get("model.encoder.conv1.weight") orelse return error.UnsupportedFormat;
    const d: u32 = @intCast(conv1.dim(0));
    const embed = table.get("model.decoder.embed_tokens.weight") orelse return error.UnsupportedFormat;
    const vocab: u32 = @intCast(embed.dim(0));
    const enc_pos = table.get("model.encoder.embed_positions.weight");
    const n_mels: u32 = if (table.get("model.encoder.conv1.weight")) |v| @intCast(v.dim(1)) else 80;
    // 层数：数 layers.N 的最大 N+1（键扫描）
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
    // 头数由 encoder 首层 q_proj 形状 + d_model 不能唯一确定；用 config 习惯值需在 quantize 元数据补充。
    // 无元数据时默认按 d_model/64（tiny/base 惯例）并在返回配置中标记——调用方应优先走 zstt.* 路径。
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
    const toks_meta = parsed.getMeta("tokenizer.ggml.tokens") orelse return error.MissingTensor;
    if (toks_meta != .array) return error.MissingTensor;
    const arr = toks_meta.array;
    if (arr.elem_type != 8) return error.MissingTensor;
    var merges_strs: []const []const u8 = &.{};
    if (parsed.getMeta("tokenizer.ggml.merges")) |mm| {
        if (mm == .array and mm.array.elem_type == 8) merges_strs = mm.array.strings;
    }
    return tokenizer_mod.fromTokenList(alloc, arr.strings, merges_strs);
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
            p.target_frames = if (self.options.trim_padding) 0 else 3000;
            p.pad_mode = .reflect_start;
        },
        .cohere_asr_v2 => {
            // Kaldi 风格：512 FFT / 400 窗（对称）/ 预加重 0.97 / ln(mel+2^-24)，无归一化。
            p.n_mels = self.config.cohere.n_mels;
            p.pad_mode = .zero;
            p.n_fft = 512;
            p.win_length = 400;
            p.window_periodic = false;
            p.preemphasis = 0.97;
            p.log_kind = .ln;
            p.normalize = false;
            p.per_bin_normalize = true;
        },
        .qwen3_asr => {
            p.n_mels = 128;
            p.drop_last_frame = true;
            p.pad_mode = .reflect_both;
        },
        .unknown => {},
    }
    return p;
}

fn decodeParamsFor(self: *Engine) common.DecodeParams {
    var max_new: u32 = self.config.max_new_tokens;
    if (self.options.max_new_tokens > 0) max_new = @intCast(self.options.max_new_tokens);
    return .{
        .max_new_tokens = max_new,
        .eos_ids = self.config.eos_ids,
        .suppress_ids = self.config.suppress_ids,
        .begin_suppress_ids = self.config.begin_suppress_ids,
        .repetition_penalty = self.options.repetition_penalty,
        .threads = self.options.threads,
        .debug_dump = self.options.debug_dump,
        .io = self.io,
    };
}

fn decodeSkippingSpecials(alloc: std.mem.Allocator, tok: *tokenizer_mod.Tokenizer, ids: []const u32) LoadError![]u8 {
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

pub fn transcribe(self: *Engine, samples_in: []const f32, sample_rate: u32, lang: []const u8) LoadError![]const u8 {
    return transcribeInternal(self, samples_in, sample_rate, lang) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return e,
    };
}

fn transcribeInternal(self: *Engine, samples_in: []const f32, sample_rate: u32, lang: []const u8) ![]const u8 {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var samples = samples_in;
    if (sample_rate != 16000) {
        samples = try wav.resampleLinear(alloc, samples_in, sample_rate, 16000);
    }
    const srate: u32 = @intCast(self.config.frontend.sample_rate);
    if (srate != 16000) {
        samples = try wav.resampleLinear(alloc, samples, 16000, srate);
    }
    // Cohere 长音频按低能量点分段（>35s）
    if (self.config.family == .cohere_asr_v2 and samples.len > 35 * 16000) {
        const ranges = try splitSegments(alloc, samples, 35 * 16000);
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(alloc);
        for (ranges) |r| {
            if (out.items.len > 0) try out.append(alloc, ' ');
            const piece = try transcribeSegment(self, alloc, samples[r.start..r.end], lang, true);
            try out.appendSlice(alloc, piece);
        }
        return try trimText(self.alloc, out.items);
    }
    return transcribeSegment(self, alloc, samples, lang, false);
}

const Range = struct { start: usize, end: usize };

fn splitSegments(alloc: std.mem.Allocator, samples: []const f32, max_len: usize) ![]Range {
    var ranges: std.ArrayList(Range) = .empty;
    defer ranges.deinit(alloc);
    // errdefer 上方声明在 deinit 前；改为先收集后返回。
    var start: usize = 0;
    while (start < samples.len) {
        var end = @min(start + max_len, samples.len);
        if (end < samples.len) {
            // 与处理器一致：在 [end-5s, end] 内找最低 RMS 的 100ms 窗口起点。
            const search_start = @max(start + 1, end -| 5 * 16000);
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

fn transcribeSegment(self: *Engine, alloc: std.mem.Allocator, samples: []const f32, lang: []const u8, _: bool) ![]const u8 {
    const p = melParamsFor(self);
    const mel = try melmod.computeLogMel(alloc, samples, p);
    const params = decodeParamsFor(self);
    var ids: []const u32 = &.{};
    switch (self.config.family) {
        .whisper => {
            const m = &(self.whisper_model orelse return error.UnsupportedFormat);
            ids = try whisper.transcribe(m, alloc, mel, &self.tokenizer, lang, params);
            const text = try decodeSkippingSpecials(alloc, &self.tokenizer, ids);
            return try trimText(self.alloc, text);
        },
        .cohere_asr_v2 => {
            const m = &(self.cohere_model orelse return error.UnsupportedFormat);
            ids = try cohere.transcribe(m, alloc, mel, &self.tokenizer, lang, params);
            const text = try decodeSkippingSpecials(alloc, &self.tokenizer, ids);
            // SentencePiece 风格空格标记 ▁(U+2581) → 空格，并去掉开头的空格（Strip start=1）。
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
            return try trimText(self.alloc, trimmed);
        },
        .qwen3_asr => {
            const m = &(self.qwen_model orelse return error.UnsupportedFormat);
            const text = try transcribeQwen(self, alloc, m, mel, lang, params);
            return try trimText(self.alloc, text);
        },
        .unknown => return error.UnsupportedFormat,
    }
}

fn qwenLangName(code: []const u8) []const u8 {
    const table = [_]struct { code: []const u8, name: []const u8 }{
        .{ .code = "en", .name = "English" },   .{ .code = "zh", .name = "Chinese" },
        .{ .code = "yue", .name = "Cantonese" }, .{ .code = "ar", .name = "Arabic" },
        .{ .code = "de", .name = "German" },    .{ .code = "fr", .name = "French" },
        .{ .code = "es", .name = "Spanish" },   .{ .code = "pt", .name = "Portuguese" },
        .{ .code = "id", .name = "Indonesian" }, .{ .code = "it", .name = "Italian" },
        .{ .code = "ko", .name = "Korean" },    .{ .code = "ru", .name = "Russian" },
        .{ .code = "th", .name = "Thai" },      .{ .code = "vi", .name = "Vietnamese" },
        .{ .code = "ja", .name = "Japanese" },  .{ .code = "tr", .name = "Turkish" },
        .{ .code = "hi", .name = "Hindi" },     .{ .code = "ms", .name = "Malay" },
        .{ .code = "nl", .name = "Dutch" },     .{ .code = "sv", .name = "Swedish" },
        .{ .code = "da", .name = "Danish" },    .{ .code = "fi", .name = "Finnish" },
        .{ .code = "pl", .name = "Polish" },    .{ .code = "cs", .name = "Czech" },
        .{ .code = "fil", .name = "Filipino" }, .{ .code = "fa", .name = "Persian" },
        .{ .code = "el", .name = "Greek" },     .{ .code = "ro", .name = "Romanian" },
        .{ .code = "hu", .name = "Hungarian" }, .{ .code = "mk", .name = "Macedonian" },
    };
    for (table) |row| {
        if (std.mem.eql(u8, code, row.code)) return row.name;
    }
    return code;
}

fn transcribeQwen(self: *Engine, alloc: std.mem.Allocator, m: *const qwen.QwenModel, mel: melmod.Mel, lang: []const u8, params: common.DecodeParams) ![]const u8 {
    const tok = &self.tokenizer;
    const enc = try qwen.encodeAudio(m, alloc, mel, params.threads);
    const hidden: usize = self.config.qwen.hidden_size;
    if (enc.data.len != enc.len * hidden) return error.DimensionMismatch;
    const pad_id = try qwen.audioPadId(tok);
    // prompt 组装（特殊 token 按名查找；文本段走 encode）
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
    // HF chat_template 精确拼装（无 system 文本）：
    // <|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|audio_start|><|audio_pad|>×N<|audio_end|><|im_end|>\n<|im_start|>assistant\n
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
    // 强制语种时 prefill "language <NAME><asr_text>"；auto 时模型自行输出该前缀。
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
    // AuT 输出个数须与 pad 占位数一致（构造时即按 enc.len 填充）
    const max_pos: usize = @max(4096, seq.items.len + params.max_new_tokens + 16);
    var stt = try qwen.newState(alloc, self.config.qwen, max_pos);
    const vocab: usize = if (self.config.qwen.vocab_size != 0) self.config.qwen.vocab_size else m.embed.dim(0);
    const logits = try alloc.alloc(f32, vocab);
    var audio_idx: usize = 0;
    // prefill
    for (seq.items) |tid| {
        var xbuf: [2048]f32 = undefined;
        const xvec: []const f32 = if (tid == pad_id and audio_idx < enc.len) blk: {
            const v = enc.data[audio_idx * hidden ..][0..hidden];
            audio_idx += 1;
            break :blk v;
        } else blk: {
            if (hidden > xbuf.len) return error.DimensionMismatch;
            dispatch.copyRow(xbuf[0..hidden], m.embed, tid);
            break :blk xbuf[0..hidden];
        };
        try qwen.llmStep(m, alloc, &stt, xvec, logits, params.threads);
    }
    var history: std.ArrayList(u32) = .empty;
    errdefer history.deinit(alloc);
    try history.appendSlice(alloc, seq.items);
    var out_ids: std.ArrayList(u32) = .empty;
    errdefer out_ids.deinit(alloc);
    var step: u32 = 0;
    while (step < params.max_new_tokens) : (step += 1) {
        common.applySuppress(logits, params, step == 0);
        common.applyNoRepeatNgram(logits, history.items, params.no_repeat_ngram);
        const next = common.argmaxPenalty(logits, history.items, params.repetition_penalty);
        if (common.isEos(params.eos_ids, next)) break;
        try out_ids.append(alloc, next);
        try history.append(alloc, next);
        var xbuf: [2048]f32 = undefined;
        if (hidden > xbuf.len) return error.DimensionMismatch;
        dispatch.copyRow(xbuf[0..hidden], m.embed, next);
        try qwen.llmStep(m, alloc, &stt, xbuf[0..hidden], logits, params.threads);
    }
    const full = try tok.decode(out_ids.items);
    // 按 <asr_text> 切分提取
    if (std.mem.indexOf(u8, full, "<asr_text>")) |idx| {
        var after = full[idx + "<asr_text>".len ..];
        if (std.mem.indexOf(u8, after, "<|im_end|>")) |eidx| after = after[0..eidx];
        return try alloc.dupe(u8, after);
    }
    return full;
}

pub const predict = transcribeFree;

fn transcribeFree(self: *Engine, samples: []const f32, rate: u32, lang: []const u8) LoadError![]const u8 {
    return transcribe(self, samples, rate, lang);
}

/// 检查：打印家族与关键配置（不加载模型权重结构、不构造推理工作区）。
pub fn inspectPath(io: std.Io, alloc: std.mem.Allocator, path: []const u8, out: *std.Io.Writer) !void {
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
        try out.writeAll("error: config.json not found\n");
        return;
    };
    const cfg = try cfgmod.parseConfig(alloc, cfg_bytes);
    try out.print("family: {s}\n", .{@tagName(cfg.family)});
    switch (cfg.family) {
        .whisper => try out.print("d_model={d} enc_layers={d} dec_layers={d} heads={d}/{d} n_mels={d} vocab={d}\n", .{
            cfg.whisper.d_model, cfg.whisper.encoder_layers, cfg.whisper.decoder_layers,
            cfg.whisper.encoder_heads, cfg.whisper.decoder_heads, cfg.whisper.n_mels, cfg.whisper.vocab_size,
        }),
        .cohere_asr_v2 => try out.print("d_model={d} enc={d} dec={d} n_mels={d} vocab={d}\n", .{
            cfg.cohere.d_model, cfg.cohere.encoder_layers, cfg.cohere.decoder_layers, cfg.cohere.n_mels, cfg.cohere.vocab_size,
        }),
        .qwen3_asr => try out.print("audio_d={d} audio_layers={d} text_layers={d} hidden={d} vocab={d}\n", .{
            cfg.qwen.audio_d_model, cfg.qwen.audio_layers, cfg.qwen.text_layers, cfg.qwen.hidden_size, cfg.qwen.vocab_size,
        }),
        .unknown => {},
    }
    try out.print("kernels: {s}\n", .{dispatch.selectedName()});
}

/// safetensors 目录 → 标准 GGUF（纯 Zig quantize；F32→Q8_0 可选行块）。
pub fn quantizePath(io: std.Io, _: std.mem.Allocator, in_dir: []const u8, out_path: []const u8, quantize_q8: bool) LoadError!void {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const aalloc = arena.allocator();
    const cfg_path = try pathJoin(aalloc, in_dir, "config.json");
    const cfg_bytes = tryReadFile(io, aalloc, cfg_path) orelse return error.InvalidHeader;
    const cfg = try cfgmod.parseConfig(aalloc, cfg_bytes);
    var table = st.TensorTable.init(aalloc);
    var mapped: std.ArrayList(platform.Mapped) = .empty;
    defer {
        for (mapped.items) |*mm| mm.deinit(aalloc);
        mapped.deinit(aalloc);
    }
    try loadDirWeights(io, aalloc, in_dir, &table, &mapped);
    var entries: std.ArrayList(gguf.WriteEntry) = .empty;
    defer entries.deinit(aalloc);
    var it = table.map.iterator();
    while (it.next()) |e| {
        const v = e.value_ptr.*;
        const data = try v.materializeF32(aalloc);
        const shape = try aalloc.dupe(usize, v.shape[0..v.ndim]);
        const do_q = quantize_q8 and v.ndim == 2 and v.dim(1) % 32 == 0;
        try entries.append(aalloc, .{ .name = e.key_ptr.*, .shape = shape, .data = data, .quantize_q8_0 = do_q });
    }
    const arch_name: []const u8 = switch (cfg.family) {
        .whisper => "whisper",
        .cohere_asr_v2 => "cohere_asr_v2",
        .qwen3_asr => "qwen3_asr",
        .unknown => return error.UnsupportedFormat,
    };
    var metas: std.ArrayList(gguf.MetaKV) = .empty;
    defer metas.deinit(aalloc);
    if (cfg.family == .whisper) {
        try metas.append(aalloc, .{ .k = "zstt.d_model", .v = cfg.whisper.d_model });
        try metas.append(aalloc, .{ .k = "zstt.encoder_layers", .v = cfg.whisper.encoder_layers });
        try metas.append(aalloc, .{ .k = "zstt.decoder_layers", .v = cfg.whisper.decoder_layers });
        try metas.append(aalloc, .{ .k = "zstt.encoder_heads", .v = cfg.whisper.encoder_heads });
        try metas.append(aalloc, .{ .k = "zstt.decoder_heads", .v = cfg.whisper.decoder_heads });
        try metas.append(aalloc, .{ .k = "zstt.n_mels", .v = cfg.whisper.n_mels });
        try metas.append(aalloc, .{ .k = "zstt.vocab_size", .v = cfg.whisper.vocab_size });
    }
    // 分词器一并写入 GGUF 元数据，使单个 .gguf 文件可独立转写。
    var str_arrays: std.ArrayList(gguf.MetaStrArray) = .empty;
    defer str_arrays.deinit(aalloc);
    if (loadTokenizerForDir(io, aalloc, in_dir) catch null) |tok| {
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
        try str_arrays.append(aalloc, .{ .k = "tokenizer.ggml.tokens", .values = tokens });
        try str_arrays.append(aalloc, .{ .k = "tokenizer.ggml.merges", .values = merges_list });
    }
    const bytes = try gguf.writeGgufMeta(aalloc, arch_name, metas.items, str_arrays.items, entries.items);
    const f = std.Io.Dir.cwd().createFile(io, out_path, .{}) catch return error.InvalidHeader;
    defer f.close(io);
    var wbuf: [8192]u8 = undefined;
    var fw = f.writer(io, &wbuf);
    fw.interface.writeAll(bytes) catch return error.InvalidHeader;
    fw.interface.flush() catch return error.InvalidHeader;
}

// ---------- C ABI ----------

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

fn cIo() std.Io {
    if (!c_threaded_init) {
        c_threaded = std.Io.Threaded.init(std.heap.page_allocator, .{});
        c_threaded_init = true;
    }
    return c_threaded.io();
}

pub fn cCreate(model_path: [*:0]const u8, options: ?*const COptions, out_engine: *?*CEngine) i32 {
    // freestanding（浏览器 WASM）没有文件系统：走 zstt_engine_create_from_memory。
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
    var eng = loadFromPath(cIo(), alloc, path, opts) catch |e| {
        arena_ptr.deinit();
        std.heap.page_allocator.destroy(arena_ptr);
        return errCode(e);
    };
    const ptr = std.heap.page_allocator.create(Engine) catch {
        arena_ptr.deinit();
        std.heap.page_allocator.destroy(arena_ptr);
        return 6;
    };
    ptr.* = eng;
    // 记录 arena 所有权于 last_text 之外的字段：复用 mapped 尾标记——改为在独立全局表登记。
    registerOwned(ptr, arena_ptr);
    _ = &eng;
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

fn registerOwned(ptr: *Engine, arena_ptr: *std.heap.ArenaAllocator) void {
    lockOwned();
    defer unlockOwned();
    if (!owned_map_init) {
        owned_map = std.AutoHashMap(usize, *std.heap.ArenaAllocator).init(std.heap.page_allocator);
        owned_map_init = true;
    }
    owned_map.put(@intFromPtr(ptr), arena_ptr) catch {};
}

pub fn cDestroy(eng: ?*CEngine) void {
    const e = eng orelse return;
    // last_text 所有权已转移给调用方（见 cTranscribePcm），此处不释放，避免双重释放。
    lockOwned();
    defer unlockOwned();
    if (owned_map_init) {
        if (owned_map.get(@intFromPtr(e))) |arena_ptr| {
            _ = owned_map.remove(@intFromPtr(e));
            // 先释放 mapped（其 bytes 归 arena/mmap，deinit 需要 alloc）。
            for (e.mapped) |*m| m.deinit(std.heap.page_allocator);
            e.table.map.deinit();
            arena_ptr.deinit();
            std.heap.page_allocator.destroy(arena_ptr);
            std.heap.page_allocator.destroy(e);
            return;
        }
    }
    std.heap.page_allocator.destroy(e);
}

pub fn cTranscribePcm(eng: ?*CEngine, samples: [*]const f32, sample_count: usize, sample_rate: u32, out_text: *?[*:0]u8) i32 {
    const e = eng orelse return 1;
    const slice = samples[0..sample_count];
    const text = transcribe(e, slice, sample_rate, "auto") catch |err| return errCode(err);
    // 所有权转移给调用方：引擎不保留/不释放该缓冲，调用方以 zstt_free_text 释放恰一次。
    const sbuf = std.heap.page_allocator.allocSentinel(u8, text.len, 0) catch return 6;
    @memcpy(sbuf[0..text.len], text);
    e.last_text = sbuf[0 .. text.len + 1];
    out_text.* = sbuf.ptr;
    return 0;
}

pub fn cFreeText(text: ?[*:0]u8) void {
    const t = text orelse return;
    const span = std.mem.span(t);
    // 仅释放由 cTranscribePcm 分配的缓冲（长度 = span.len+1）；重复释放由调用方契约保证不发生。
    std.heap.page_allocator.free(@constCast(t[0 .. span.len + 1]));
}

export fn zstt_alloc(n: usize) ?[*]u8 {
    const b = std.heap.page_allocator.alloc(u8, n) catch return null;
    return b.ptr;
}
export fn zstt_free(ptr_: [*]u8, n: usize) void {
    std.heap.page_allocator.free(ptr_[0..n]);
}

/// WASM 内存路径：单文件 safetensors + config.json + tokenizer.json 的字节已写入 wasm 内存。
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
    const ptr = std.heap.page_allocator.create(Engine) catch return 6;
    ptr.* = eng;
    registerOwned(ptr, arena_ptr);
    out_engine.* = ptr;
    return 0;
}

/// Zig 侧包装（测试/嵌入式代码用；export fn 本身不可跨模块引用）。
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
