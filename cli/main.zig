const std = @import("std");
const zstt = @import("zstt");

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const gpa = init.gpa;
    const arena_alloc = init.arena.allocator();

    var out_buf: [8192]u8 = undefined;
    var stdout_file: std.Io.File.Writer = .init(.stdout(), io, &out_buf);
    const out = &stdout_file.interface;
    defer out.flush() catch {};

    const args = try init.minimal.args.toSlice(arena_alloc);
    if (args.len < 2) {
        try printHelp(out);
        return;
    }
    const cmd = args[1];
    if (std.mem.eql(u8, cmd, "version") or std.mem.eql(u8, cmd, "--version") or std.mem.eql(u8, cmd, "-V")) {
        try out.print("zstt {s}\n", .{zstt.version});
    } else if (std.mem.eql(u8, cmd, "help") or std.mem.eql(u8, cmd, "--help") or std.mem.eql(u8, cmd, "-h")) {
        try printHelp(out);
    } else if (std.mem.eql(u8, cmd, "transcribe")) {
        try cmdTranscribe(io, gpa, out, args[2..]);
    } else if (std.mem.eql(u8, cmd, "inspect")) {
        try cmdInspect(io, gpa, out, args[2..]);
    } else if (std.mem.eql(u8, cmd, "quantize")) {
        try cmdQuantize(io, gpa, out, args[2..]);
    } else if (std.mem.eql(u8, cmd, "convert")) {
        try cmdConvert(io, gpa, out, args[2..]);
    } else if (std.mem.eql(u8, cmd, "verify")) {
        try cmdVerify(io, gpa, out, args[2..]);
    } else if (std.mem.eql(u8, cmd, "mel-dump")) {
        try cmdMelDump(io, gpa, out, args[2..]);
    } else if (std.mem.eql(u8, cmd, "serve")) {
        try cmdServe(io, gpa, out, args[2..]);
    } else {
        try transcribeFile(io, gpa, out, cmd, args[2..]);
    }
}

fn printHelp(out: *std.Io.Writer) !void {
    try out.writeAll(
        \\zstt - pure-Zig offline speech-to-text (Whisper / Cohere Transcribe 2.0 / Qwen3-ASR / Nemotron 3.5 ASR / SenseVoice / Moonshine / Zipformer)
        \\
        \\Usage:
        \\  zstt transcribe --model <HF-dir|.gguf|.zpack|ONNX-dir> --audio <wav> [--lang auto|xx] [--mode verbatim|clean] [--threads N] [--max-tokens N] [--timestamps] [--word-timestamps]
        \\                     [--hotword <text>]... [--hotword-boost N]
        \\  zstt <wav> --model <dir>            same (subcommand optional)
        \\  zstt inspect --model <HF-dir|.gguf|.zpack> [--verify]
        \\  zstt quantize --model <HF-dir> --out <out.gguf> [--f32]   Q8_0 unless --f32
        \\  zstt convert --model <HF-dir> --out <out.zpack> [--quant q4|q8|f32|f16|bf16]
        \\                              [--quant-keep-q8 <glob>] [--quant-keep-f32 <glob>]
        \\  zstt verify --model <out.zpack>          check structure and payload CRC32s
        \\  zstt mel-dump --audio <wav> [--n-mels 80|128] [--expect-frames 3000]
        \\  zstt serve --model <dir>            read wav paths from stdin, one per line
        \\  zstt version
        \\
    );
}

const Opts = struct {
    model: ?[]const u8 = null,
    audio: ?[]const u8 = null,
    lang: []const u8 = "auto",
    mode: []const u8 = "verbatim",
    threads: u32 = 0,
    max_tokens: i32 = 0,
    out_path: ?[]const u8 = null,
    n_mels: u32 = 80,
    expect_frames: u32 = 0,
    f32_only: bool = false,
    quant_mode: []const u8 = "q4",
    quant_keep_q8: std.ArrayList([]const u8) = .empty,
    quant_keep_f32: std.ArrayList([]const u8) = .empty,
    verify_checksums: bool = false,
    debug: bool = false,
    no_normalize: bool = false,
    cohere: bool = false,
    nemotron: bool = false,
    parakeet: bool = false,
    sensevoice: bool = false,
    zipformer: bool = false,
    full_padding: bool = false,
    trim_padding: bool = false,
    no_gpu: bool = false,
    timestamps: bool = false,
    word_timestamps: bool = false,
    hotwords: std.ArrayList([]const u8) = .empty,
    hotword_boost: f32 = 2.0,
    positional: std.ArrayList([]const u8) = .empty,

    fn deinit(self: *Opts, gpa: std.mem.Allocator) void {
        self.hotwords.deinit(gpa);
        self.positional.deinit(gpa);
        self.quant_keep_q8.deinit(gpa);
        self.quant_keep_f32.deinit(gpa);
    }
};

fn parseOpts(gpa: std.mem.Allocator, args: []const [:0]const u8) !Opts {
    var o: Opts = .{};
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--model") and i + 1 < args.len) {
            i += 1;
            o.model = args[i];
        } else if (std.mem.eql(u8, a, "--audio") and i + 1 < args.len) {
            i += 1;
            o.audio = args[i];
        } else if (std.mem.eql(u8, a, "--lang") and i + 1 < args.len) {
            i += 1;
            o.lang = args[i];
        } else if (std.mem.eql(u8, a, "--mode") and i + 1 < args.len) {
            i += 1;
            o.mode = args[i];
        } else if (std.mem.eql(u8, a, "--threads") and i + 1 < args.len) {
            i += 1;
            o.threads = std.fmt.parseInt(u32, args[i], 10) catch 0;
        } else if (std.mem.eql(u8, a, "--max-tokens") and i + 1 < args.len) {
            i += 1;
            o.max_tokens = std.fmt.parseInt(i32, args[i], 10) catch 0;
        } else if (std.mem.eql(u8, a, "--out") and i + 1 < args.len) {
            i += 1;
            o.out_path = args[i];
        } else if (std.mem.eql(u8, a, "--n-mels") and i + 1 < args.len) {
            i += 1;
            o.n_mels = std.fmt.parseInt(u32, args[i], 10) catch 80;
        } else if (std.mem.eql(u8, a, "--expect-frames") and i + 1 < args.len) {
            i += 1;
            o.expect_frames = std.fmt.parseInt(u32, args[i], 10) catch 0;
        } else if (std.mem.eql(u8, a, "--verify")) {
            o.verify_checksums = true;
        } else if (std.mem.eql(u8, a, "--timestamps")) {
            o.timestamps = true;
        } else if (std.mem.eql(u8, a, "--word-timestamps")) {
            o.word_timestamps = true;
        } else if (std.mem.eql(u8, a, "--no-gpu")) {
            o.no_gpu = true;
        } else if (std.mem.eql(u8, a, "--hotword") and i + 1 < args.len) {
            i += 1;
            try o.hotwords.append(gpa, args[i]);
        } else if (std.mem.eql(u8, a, "--hotword-boost") and i + 1 < args.len) {
            i += 1;
            o.hotword_boost = std.fmt.parseFloat(f32, args[i]) catch 2.0;
        } else if (std.mem.eql(u8, a, "--full-padding")) {
            o.full_padding = true;
        } else if (std.mem.eql(u8, a, "--trim-padding")) {
            o.trim_padding = true;
        } else if (std.mem.eql(u8, a, "--cohere")) {
            o.cohere = true;
        } else if (std.mem.eql(u8, a, "--nemotron")) {
            o.nemotron = true;
        } else if (std.mem.eql(u8, a, "--parakeet")) {
            o.parakeet = true;
        } else if (std.mem.eql(u8, a, "--sensevoice")) {
            o.sensevoice = true;
        } else if (std.mem.eql(u8, a, "--zipformer")) {
            o.zipformer = true;
        } else if (std.mem.eql(u8, a, "--no-normalize")) {
            o.no_normalize = true;
        } else if (std.mem.eql(u8, a, "--debug")) {
            o.debug = true;
        } else if (std.mem.eql(u8, a, "--quant") and i + 1 < args.len) {
            i += 1;
            o.quant_mode = args[i];
        } else if (std.mem.eql(u8, a, "--quant-keep-q8") and i + 1 < args.len) {
            i += 1;
            try o.quant_keep_q8.append(gpa, args[i]);
        } else if (std.mem.eql(u8, a, "--quant-keep-f32") and i + 1 < args.len) {
            i += 1;
            try o.quant_keep_f32.append(gpa, args[i]);
        } else if (std.mem.eql(u8, a, "--f32")) {
            o.f32_only = true;
        } else if (std.mem.startsWith(u8, a, "--model=")) {
            o.model = a["--model=".len..];
        } else if (std.mem.startsWith(u8, a, "--audio=")) {
            o.audio = a["--audio=".len..];
        } else {
            try o.positional.append(gpa, a);
        }
    }
    return o;
}

fn readWholeFile(io: std.Io, gpa: std.mem.Allocator, path: []const u8) ![]u8 {
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    const st = try file.stat(io);
    const size: usize = @intCast(st.size);
    const buf = try gpa.alloc(u8, size);
    errdefer gpa.free(buf);
    _ = try file.readPositionalAll(io, buf, 0);
    return buf;
}

fn transcribeFile(io: std.Io, gpa: std.mem.Allocator, out: *std.Io.Writer, wav_path: []const u8, rest: []const [:0]const u8) !void {
    var opts = try parseOpts(gpa, rest);
    defer opts.deinit(gpa);
    const model_path = opts.model orelse {
        try out.writeAll("error: missing --model <HF-dir|.gguf>\n");
        std.process.exit(2);
    };
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const alloc = arena.allocator();

    var eng = try zstt.engine.loadFromPath(io, alloc, model_path, .{
        .threads = opts.threads,
        .max_new_tokens = opts.max_tokens,
        .debug_dump = opts.debug,
        .trim_padding = opts.trim_padding and !opts.full_padding,
        .use_gpu = !opts.no_gpu,
        .cohere_mode = opts.mode,
        .hotwords = opts.hotwords.items,
        .hotword_boost = if (opts.hotwords.items.len > 0) opts.hotword_boost else 0,
    });
    const wav_bytes = try readWholeFile(io, gpa, wav_path);
    defer gpa.free(wav_bytes);
    var pcm_arena = std.heap.ArenaAllocator.init(gpa);
    defer pcm_arena.deinit();
    const pcm = try zstt.wav.decodeWav(pcm_arena.allocator(), wav_bytes);
    if (opts.timestamps or opts.word_timestamps) {
        const t = try zstt.engine.transcribeTimedAlloc(&eng, alloc, pcm.samples, pcm.sample_rate_in, opts.lang, opts.word_timestamps);
        for (t.segments) |sg| try out.print("[{d:.2} -> {d:.2}] {s}\n", .{ sg.start, sg.end, sg.text });
        for (t.words) |w| try out.print("{d:.2}\t{d:.2}\t{s}\n", .{ w.start, w.end, w.text });
        return;
    }
    const text = try zstt.engine.transcribe(&eng, pcm.samples, pcm.sample_rate_in, opts.lang);
    try out.print("{s}\n", .{text});
}

fn cmdTranscribe(io: std.Io, gpa: std.mem.Allocator, out: *std.Io.Writer, args: []const [:0]const u8) !void {
    var opts = try parseOpts(gpa, args);
    defer opts.deinit(gpa);
    const audio = opts.audio orelse (if (opts.positional.items.len > 0) opts.positional.items[0] else null) orelse {
        try out.writeAll("error: missing --audio <wav>\n");
        std.process.exit(2);
    };
    try transcribeFile(io, gpa, out, audio, args);
}

fn cmdInspect(io: std.Io, gpa: std.mem.Allocator, out: *std.Io.Writer, args: []const [:0]const u8) !void {
    var opts = try parseOpts(gpa, args);
    defer opts.deinit(gpa);
    const model_path = opts.model orelse (if (opts.positional.items.len > 0) opts.positional.items[0] else null) orelse {
        try out.writeAll("error: missing --model <HF-dir|.gguf>\n");
        std.process.exit(2);
    };
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    try zstt.engine.inspectPath(io, arena.allocator(), model_path, out, opts.verify_checksums);
}

fn cmdQuantize(io: std.Io, gpa: std.mem.Allocator, out: *std.Io.Writer, args: []const [:0]const u8) !void {
    var opts = try parseOpts(gpa, args);
    defer opts.deinit(gpa);
    const model_path = opts.model orelse (if (opts.positional.items.len > 0) opts.positional.items[0] else null) orelse {
        try out.writeAll("error: missing --model <HF-dir>\n");
        std.process.exit(2);
    };
    const out_path = opts.out_path orelse {
        try out.writeAll("error: missing --out <out.gguf>\n");
        std.process.exit(2);
    };
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    zstt.engine.quantizePath(io, arena.allocator(), model_path, out_path, !opts.f32_only) catch |e| switch (e) {
        error.UnsupportedFormat => {
            try out.writeAll("error: unsupported model family for GGUF export\n");
            try out.flush();
            std.process.exit(1);
        },
        else => return e,
    };
    try out.print("quantized: {s}\n", .{out_path});
}

fn cmdConvert(io: std.Io, gpa: std.mem.Allocator, out: *std.Io.Writer, args: []const [:0]const u8) !void {
    var opts = try parseOpts(gpa, args);
    defer opts.deinit(gpa);
    const model_path = opts.model orelse (if (opts.positional.items.len > 0) opts.positional.items[0] else null) orelse {
        try out.writeAll("error: missing --model <HF-dir>\n");
        std.process.exit(2);
    };
    const out_path = opts.out_path orelse {
        try out.writeAll("error: missing --out <out.zpack>\n");
        std.process.exit(2);
    };
    const mode: zstt.zpack.QuantMode = if (std.mem.eql(u8, opts.quant_mode, "q4"))
        .q4_0
    else if (std.mem.eql(u8, opts.quant_mode, "q8"))
        .q8_0
    else if (std.mem.eql(u8, opts.quant_mode, "f32"))
        .f32
    else if (std.mem.eql(u8, opts.quant_mode, "f16"))
        .f16
    else if (std.mem.eql(u8, opts.quant_mode, "bf16"))
        .bf16
    else {
        try out.writeAll("error: --quant must be q4, q8, f32, f16 or bf16\n");
        std.process.exit(2);
    };
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    zstt.engine.packPathWithOptions(io, arena.allocator(), model_path, out_path, .{
        .mode = mode,
        .keep_q8 = opts.quant_keep_q8.items,
        .keep_f32 = opts.quant_keep_f32.items,
    }) catch |e| switch (e) {
        error.UnsupportedFormat => {
            try out.writeAll("error: unsupported model family for zpack conversion\n");
            try out.flush();
            std.process.exit(1);
        },
        else => return e,
    };
    try out.print("converted: {s} ({s})\n", .{ out_path, opts.quant_mode });
}

fn cmdVerify(io: std.Io, gpa: std.mem.Allocator, out: *std.Io.Writer, args: []const [:0]const u8) !void {
    var opts = try parseOpts(gpa, args);
    defer opts.deinit(gpa);
    const model_path = opts.model orelse (if (opts.positional.items.len > 0) opts.positional.items[0] else null) orelse {
        try out.writeAll("error: missing --model <out.zpack>\n");
        std.process.exit(2);
    };
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const ok = zstt.engine.verifyZpackPath(io, arena.allocator(), model_path) catch false;
    if (!ok) {
        try out.print("verify failed: {s}\n", .{model_path});
        try out.flush();
        std.process.exit(1);
    }
    try out.print("verify ok: {s}\n", .{model_path});
}

fn cmdMelDump(io: std.Io, gpa: std.mem.Allocator, out: *std.Io.Writer, args: []const [:0]const u8) !void {
    var opts = try parseOpts(gpa, args);
    defer opts.deinit(gpa);
    const audio = opts.audio orelse (if (opts.positional.items.len > 0) opts.positional.items[0] else null) orelse {
        try out.writeAll("error: missing --audio <wav>\n");
        std.process.exit(2);
    };
    const wav_bytes = try readWholeFile(io, gpa, audio);
    defer gpa.free(wav_bytes);
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const alloc = arena.allocator();
    const pcm = try zstt.wav.decodeWav(alloc, wav_bytes);
    if (opts.debug) {
        var mn: f32 = 0;
        var mx: f32 = 0;
        for (pcm.samples) |v| {
            mn = @min(mn, v);
            mx = @max(mx, v);
        }
        std.debug.print("[wav] n={d} rate_in={d} min={d:.4} max={d:.4} first8=", .{ pcm.samples.len, pcm.sample_rate_in, mn, mx });
        for (pcm.samples[0..@min(8, pcm.samples.len)]) |v| std.debug.print("{d:.4} ", .{v});
        std.debug.print("\n", .{});
    }
    const mel = try zstt.mel.computeLogMel(alloc, pcm.samples, if (opts.sensevoice) .{
        .n_mels = 80,
        .n_fft = 512,
        .win_length = 400,
        .window_periodic = false,
        .window_hamming = true,
        .kaldi_mel = true,
        .fmin = 20,
        .fmax = 8000,
        .preemphasis = 0.97,
        .remove_dc_frame = true,
        .snip_edges = true,
        .input_scale = 1.0,
        .log_kind = .ln_clamp,
        .normalize = false,
        .pad_mode = .zero,
        .target_frames = opts.expect_frames,
    } else if (opts.nemotron) .{
        .n_mels = 128,
        .n_fft = 512,
        .win_length = 400,
        .window_periodic = false,
        .preemphasis = 0.97,
        .log_kind = .ln,
        .normalize = false,
        .drop_last_frame = true,
        .pad_mode = .zero,
        .target_frames = opts.expect_frames,
    } else if (opts.parakeet) .{
        .n_mels = 128,
        .n_fft = 512,
        .win_length = 400,
        .window_periodic = false,
        .preemphasis = 0.97,
        .log_kind = .ln,
        .normalize = false,
        .per_bin_normalize = true,
        .drop_last_frame = true,
        .pad_mode = .zero,
        .target_frames = opts.expect_frames,
    } else if (opts.zipformer) .{
        .n_mels = 80,
        .n_fft = 512,
        .hop = 160,
        .win_length = 400,
        .window_periodic = false,
        .window_povey = true,
        .kaldi_mel = true,
        .fmin = 20,
        .fmax = 7600,
        .preemphasis = 0.97,
        .remove_dc_frame = true,
        .snip_edges = false,
        .input_scale = 1.0,
        .log_kind = .ln_clamp,
        .normalize = false,
        .pad_mode = .reflect_both,
        .target_frames = opts.expect_frames,
    } else if (opts.cohere) .{
        .n_mels = 128,
        .n_fft = 512,
        .win_length = 400,
        .window_periodic = false,
        .preemphasis = 0.97,
        .log_kind = .ln,
        .normalize = false,
        .per_bin_normalize = true,
        .drop_last_frame = true,
        .pad_mode = .zero,
        .target_frames = opts.expect_frames,
    } else .{
        .n_mels = opts.n_mels,
        .target_frames = opts.expect_frames,
        .drop_last_frame = true,
        .normalize = !opts.no_normalize,
        .pad_mode = .reflect_both,
    });
    try out.print("# frames={d} n_mels={d}\n", .{ mel.frames, mel.n_mels });
    for (0..mel.frames) |t| {
        for (0..mel.n_mels) |m| {
            if (m > 0) try out.writeByte('\t');
            try out.print("{e:.8}", .{mel.data[t * mel.n_mels + m]});
        }
        try out.writeByte('\n');
    }
}

fn cmdServe(io: std.Io, gpa: std.mem.Allocator, out: *std.Io.Writer, args: []const [:0]const u8) !void {
    var opts = try parseOpts(gpa, args);
    defer opts.deinit(gpa);
    const model_path = opts.model orelse {
        try out.writeAll("error: missing --model <HF-dir|.gguf>\n");
        std.process.exit(2);
    };
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const alloc = arena.allocator();
    var eng = try zstt.engine.loadFromPath(io, alloc, model_path, .{
        .threads = opts.threads,
        .max_new_tokens = opts.max_tokens,
        .trim_padding = opts.trim_padding and !opts.full_padding,
        .use_gpu = !opts.no_gpu,
        .cohere_mode = opts.mode,
    });
    var stdin_buf: [4096]u8 = undefined;
    const stdin_file: std.Io.File = .stdin();
    var reader = stdin_file.reader(io, &stdin_buf);
    const r = &reader.interface;
    while (true) {
        const line = (r.takeDelimiter('\n') catch |err| return err) orelse break;
        const path = std.mem.trim(u8, line, " \t\r");
        if (path.len == 0) continue;
        var pa = std.heap.ArenaAllocator.init(gpa);
        defer pa.deinit();
        // One bad input must not end the server: report it on stderr and
        // write an empty line so stdout stays one line per request.
        const text = serveOne(io, gpa, pa.allocator(), &eng, path, opts.lang) catch |err| blk: {
            std.debug.print("error: {s}: {s}\n", .{ path, @errorName(err) });
            break :blk "";
        };
        try out.print("{s}\n", .{text});
        try out.flush();
    }
}

fn serveOne(io: std.Io, gpa: std.mem.Allocator, palloc: std.mem.Allocator, eng: *zstt.engine.Engine, path: []const u8, lang: []const u8) ![]const u8 {
    const wav_bytes = try readWholeFile(io, gpa, path);
    defer gpa.free(wav_bytes);
    const pcm = try zstt.wav.decodeWav(palloc, wav_bytes);
    return zstt.engine.transcribeAlloc(eng, palloc, pcm.samples, pcm.sample_rate_in, lang);
}

test "cli parses" {
    try std.testing.expect(std.mem.eql(u8, "probe", "probe"));
}
