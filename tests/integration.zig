const std = @import("std");
const zstt = @import("zstt");

fn lcg(state: *u32) f32 {
    state.* = state.* *% 1664525 +% 1013904223;
    return @as(f32, @floatFromInt((state.* >> 8) & 0xFFFF)) / 32768.0 - 1.0;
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

const ToyBundle = struct {
    config: []const u8,
    weights: []const u8,
    tokenizer: []const u8,
};

fn buildToyWhisper(alloc: std.mem.Allocator) !ToyBundle {
    const d: usize = 16;
    const ff: usize = 64;
    const vocab: usize = 261;
    var entries: std.ArrayList(zstt.safetensors.TestEntry) = .empty;
    defer entries.deinit(alloc);
    var seed: u32 = 424242;
    const add = struct {
        fn f(list: *std.ArrayList(zstt.safetensors.TestEntry), a: std.mem.Allocator, name: []const u8, shape: []const usize, n: usize, seedp: *u32, scale: f32) !void {
            const data = try a.alloc(f32, n);
            for (data) |*v| v.* = lcg(seedp) * scale;
            const shape_copy = try a.dupe(usize, shape);
            try list.append(a, .{ .name = name, .shape = shape_copy, .data = data });
        }
    }.f;
    const ones = struct {
        fn f(list: *std.ArrayList(zstt.safetensors.TestEntry), a: std.mem.Allocator, name: []const u8, n: usize, seedp: *u32) !void {
            const data = try a.alloc(f32, n);
            for (data) |*v| v.* = 1.0 + lcg(seedp) * 0.01;
            try list.append(a, .{ .name = name, .shape = try a.dupe(usize, &.{n}), .data = data });
        }
    }.f;
    const lin = struct {
        fn f(list: *std.ArrayList(zstt.safetensors.TestEntry), a: std.mem.Allocator, nm: []const u8, rows: usize, cols: usize, seedp: *u32) !void {
            const shape = try a.alloc(usize, 2);
            shape[0] = rows;
            shape[1] = cols;
            try add(list, a, nm, shape, rows * cols, seedp, 0.05);
        }
    }.f;
    const bias = struct {
        fn f(list: *std.ArrayList(zstt.safetensors.TestEntry), a: std.mem.Allocator, nm: []const u8, n: usize, seedp: *u32) !void {
            try add(list, a, nm, &.{n}, n, seedp, 0.01);
        }
    }.f;

    try add(&entries, alloc, "model.encoder.conv1.weight", &.{ d, 80, 3 }, d * 80 * 3, &seed, 0.1);
    try bias(&entries, alloc, "model.encoder.conv1.bias", d, &seed);
    try add(&entries, alloc, "model.encoder.conv2.weight", &.{ d, d, 3 }, d * d * 3, &seed, 0.05);
    try bias(&entries, alloc, "model.encoder.conv2.bias", d, &seed);
    try add(&entries, alloc, "model.encoder.embed_positions.weight", &.{ 1500, d }, 1500 * d, &seed, 0.01);
    const ep = "model.encoder.layers.0.";
    inline for (.{ "q_proj", "k_proj", "v_proj", "out_proj" }) |pn| {
        try lin(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}self_attn.{s}.weight", .{ ep, pn }), d, d, &seed);
        try bias(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}self_attn.{s}.bias", .{ ep, pn }), d, &seed);
    }
    try ones(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}self_attn_layer_norm.weight", .{ep}), d, &seed);
    try bias(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}self_attn_layer_norm.bias", .{ep}), d, &seed);
    try ones(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}final_layer_norm.weight", .{ep}), d, &seed);
    try bias(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}final_layer_norm.bias", .{ep}), d, &seed);
    try lin(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}fc1.weight", .{ep}), ff, d, &seed);
    try bias(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}fc1.bias", .{ep}), ff, &seed);
    try lin(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}fc2.weight", .{ep}), d, ff, &seed);
    try bias(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}fc2.bias", .{ep}), d, &seed);
    try ones(&entries, alloc, "model.encoder.layer_norm.weight", d, &seed);
    try bias(&entries, alloc, "model.encoder.layer_norm.bias", d, &seed);
    try lin(&entries, alloc, "model.decoder.embed_tokens.weight", vocab, d, &seed);
    try add(&entries, alloc, "model.decoder.embed_positions.weight", &.{ 448, d }, 448 * d, &seed, 0.01);
    const dp = "model.decoder.layers.0.";
    inline for (.{ "q_proj", "k_proj", "v_proj", "out_proj" }) |pn| {
        try lin(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}self_attn.{s}.weight", .{ dp, pn }), d, d, &seed);
        try bias(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}self_attn.{s}.bias", .{ dp, pn }), d, &seed);
        try lin(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}encoder_attn.{s}.weight", .{ dp, pn }), d, d, &seed);
        try bias(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}encoder_attn.{s}.bias", .{ dp, pn }), d, &seed);
    }
    try ones(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}self_attn_layer_norm.weight", .{dp}), d, &seed);
    try bias(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}self_attn_layer_norm.bias", .{dp}), d, &seed);
    try ones(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}encoder_attn_layer_norm.weight", .{dp}), d, &seed);
    try bias(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}encoder_attn_layer_norm.bias", .{dp}), d, &seed);
    try ones(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}final_layer_norm.weight", .{dp}), d, &seed);
    try bias(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}final_layer_norm.bias", .{dp}), d, &seed);
    try lin(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}fc1.weight", .{dp}), ff, d, &seed);
    try bias(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}fc1.bias", .{dp}), ff, &seed);
    try lin(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}fc2.weight", .{dp}), d, ff, &seed);
    try bias(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}fc2.bias", .{dp}), d, &seed);
    try ones(&entries, alloc, "model.decoder.layer_norm.weight", d, &seed);
    try bias(&entries, alloc, "model.decoder.layer_norm.bias", d, &seed);

    const weights = try zstt.safetensors.writeSafetensorsForTest(alloc, entries.items);

    var tok: std.Io.Writer.Allocating = .init(alloc);
    defer tok.deinit();
    const tw = &tok.writer;
    try tw.writeAll("{\"model\":{\"vocab\":{");
    for (0..256) |bi| {
        if (bi > 0) try tw.writeAll(",");
        var buf: [4]u8 = undefined;
        const cp = byteTokenCp(@intCast(bi));
        const nbytes = std.unicode.utf8Encode(cp, &buf) catch unreachable;
        const piece = buf[0..nbytes];
        try tw.writeByte('"');
        for (piece) |c| {
            if (c == '"' or c == '\\') try tw.writeByte('\\');
            try tw.writeByte(c);
        }
        try tw.print("\":{d}", .{bi});
    }
    try tw.writeAll("},\"merges\":[]},\"added_tokens\":[");
    const Special = struct { name: []const u8, id: u32 };
    const specials = [_]Special{
        .{ .name = "<|startoftranscript|>", .id = 256 },
        .{ .name = "<|en|>", .id = 257 },
        .{ .name = "<|transcribe|>", .id = 258 },
        .{ .name = "<|notimestamps|>", .id = 259 },
        .{ .name = "<|endoftext|>", .id = 260 },
    };
    for (specials, 0..) |sp, idx| {
        if (idx > 0) try tw.writeAll(",");
        try tw.print("{{\"content\":\"{s}\",\"id\":{d},\"special\":true}}", .{ sp.name, sp.id });
    }
    try tw.writeAll("]}");
    const tokenizer_bytes = try alloc.dupe(u8, tok.written());

    return .{
        .config =
        \\{"model_type":"whisper","d_model":16,"encoder_layers":1,"decoder_layers":1,"encoder_attention_heads":2,"decoder_attention_heads":2,"n_mels":80,"vocab_size":261,"max_source_positions":1500,"max_target_positions":448}
        ,
        .weights = weights,
        .tokenizer = tokenizer_bytes,
    };
}

fn sineSamples(alloc: std.mem.Allocator) ![]f32 {
    const s = try alloc.alloc(f32, 16000);
    for (s, 0..) |*v, i| v.* = 0.5 * @sin(2.0 * std.math.pi * 440.0 * @as(f32, @floatFromInt(i)) / 16000.0);
    return s;
}

test "toy whisper end-to-end + determinism" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const toy = try buildToyWhisper(alloc);
    const samples = try sineSamples(alloc);

    var e1 = try zstt.engine.loadFromMemory(alloc, toy.config, toy.weights, toy.tokenizer, .{ .threads = 1, .max_new_tokens = 16 });
    const t1 = try zstt.engine.transcribe(&e1, samples, 16000, "auto");
    var e4 = try zstt.engine.loadFromMemory(alloc, toy.config, toy.weights, toy.tokenizer, .{ .threads = 4, .max_new_tokens = 16 });
    const t4 = try zstt.engine.transcribe(&e4, samples, 16000, "auto");
    try std.testing.expectEqualStrings(t1, t4);
}

test "malformed weights never panic" {
    var seed: u32 = 777;
    var i: usize = 0;
    while (i < 120) : (i += 1) {
        var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
        defer arena.deinit();
        const alloc = arena.allocator();
        const toy = try buildToyWhisper(alloc);
        const mutated = try alloc.dupe(u8, toy.weights);
        const flips: usize = 1 + @as(usize, @intFromFloat(@abs(lcg(&seed)) * 8.0));
        var f: usize = 0;
        while (f < flips) : (f += 1) {
            const pos_rand = @abs(lcg(&seed));
            const p: usize = @intFromFloat(pos_rand * @as(f32, @floatFromInt(mutated.len - 1)));
            mutated[p] ^= 0xFF;
        }
        var eng = zstt.engine.loadFromMemory(alloc, toy.config, mutated, toy.tokenizer, .{ .max_new_tokens = 4 }) catch {
            continue;
        };
        const samples = try sineSamples(alloc);
        _ = zstt.engine.transcribe(&eng, samples, 16000, "auto") catch |e| switch (e) {
            error.OutOfMemory => return error.OutOfMemory,
            else => {},
        };
    }
}

fn toyAdd(list: *std.ArrayList(zstt.safetensors.TestEntry), alloc: std.mem.Allocator, name: []const u8, shape: []const usize, n: usize, seedp: *u32, scale: f32) !void {
    const data = try alloc.alloc(f32, n);
    for (data) |*v| v.* = lcg(seedp) * scale;
    try list.append(alloc, .{ .name = name, .shape = try alloc.dupe(usize, shape), .data = data });
}
fn toyLin(list: *std.ArrayList(zstt.safetensors.TestEntry), alloc: std.mem.Allocator, name: []const u8, rows: usize, cols: usize, seedp: *u32) !void {
    try toyAdd(list, alloc, name, &.{ rows, cols }, rows * cols, seedp, 0.05);
}
fn toyVec(list: *std.ArrayList(zstt.safetensors.TestEntry), alloc: std.mem.Allocator, name: []const u8, n: usize, seedp: *u32, ones: bool) !void {
    const data = try alloc.alloc(f32, n);
    for (data) |*v| v.* = if (ones) 1.0 + lcg(seedp) * 0.01 else lcg(seedp) * 0.01;
    try list.append(alloc, .{ .name = name, .shape = try alloc.dupe(usize, &.{n}), .data = data });
}
fn toyTokenizer(alloc: std.mem.Allocator, n_special: usize) ![]u8 {
    var tok: std.Io.Writer.Allocating = .init(alloc);
    defer tok.deinit();
    const tw = &tok.writer;
    try tw.writeAll("{\"model\":{\"vocab\":{");
    for (0..256) |bi| {
        if (bi > 0) try tw.writeAll(",");
        var buf: [4]u8 = undefined;
        const cp = byteTokenCp(@intCast(bi));
        const nbytes = std.unicode.utf8Encode(cp, &buf) catch unreachable;
        const piece = buf[0..nbytes];
        try tw.writeByte('"');
        for (piece) |c| {
            if (c == '"' or c == '\\') try tw.writeByte('\\');
            try tw.writeByte(c);
        }
        try tw.print("\":{d}", .{bi});
    }
    try tw.writeAll("},\"merges\":[]},\"added_tokens\":[");
    for (0..n_special) |si| {
        if (si > 0) try tw.writeAll(",");
        try tw.print("{{\"content\":\"<|sp{d}|>\",\"id\":{d},\"special\":true}}", .{ si, 256 + si });
    }
    try tw.writeAll("]}");
    return alloc.dupe(u8, tok.written());
}

fn buildToySenseVoice(alloc: std.mem.Allocator) !ToyBundle {
    var entries: std.ArrayList(zstt.safetensors.TestEntry) = .empty;
    defer entries.deinit(alloc);
    var seed: u32 = 99;
    const layer = struct {
        fn f(list: *std.ArrayList(zstt.safetensors.TestEntry), al: std.mem.Allocator, p: []const u8, in_d: usize, seedp: *u32) !void {
            try toyVec(list, al, try std.fmt.allocPrint(al, "{s}norm1.weight", .{p}), in_d, seedp, true);
            try toyVec(list, al, try std.fmt.allocPrint(al, "{s}norm1.bias", .{p}), in_d, seedp, false);
            try toyLin(list, al, try std.fmt.allocPrint(al, "{s}self_attn.linear_q_k_v.weight", .{p}), 48, in_d, seedp);
            try toyVec(list, al, try std.fmt.allocPrint(al, "{s}self_attn.linear_q_k_v.bias", .{p}), 48, seedp, false);
            try toyLin(list, al, try std.fmt.allocPrint(al, "{s}self_attn.linear_out.weight", .{p}), 16, 16, seedp);
            try toyVec(list, al, try std.fmt.allocPrint(al, "{s}self_attn.linear_out.bias", .{p}), 16, seedp, false);
            try toyAdd(list, al, try std.fmt.allocPrint(al, "{s}self_attn.fsmn_block.weight", .{p}), &.{ 16, 1, 3 }, 48, seedp, 0.05);
            try toyVec(list, al, try std.fmt.allocPrint(al, "{s}norm2.weight", .{p}), 16, seedp, true);
            try toyVec(list, al, try std.fmt.allocPrint(al, "{s}norm2.bias", .{p}), 16, seedp, false);
            try toyLin(list, al, try std.fmt.allocPrint(al, "{s}feed_forward.w_1.weight", .{p}), 32, 16, seedp);
            try toyVec(list, al, try std.fmt.allocPrint(al, "{s}feed_forward.w_1.bias", .{p}), 32, seedp, false);
            try toyLin(list, al, try std.fmt.allocPrint(al, "{s}feed_forward.w_2.weight", .{p}), 16, 32, seedp);
            try toyVec(list, al, try std.fmt.allocPrint(al, "{s}feed_forward.w_2.bias", .{p}), 16, seedp, false);
        }
    }.f;
    try layer(&entries, alloc, "encoder.encoders0.0.", 24, &seed);
    try layer(&entries, alloc, "encoder.encoders.0.", 16, &seed);
    try layer(&entries, alloc, "encoder.tp_encoders.0.", 16, &seed);
    try toyVec(&entries, alloc, "encoder.after_norm.weight", 16, &seed, true);
    try toyVec(&entries, alloc, "encoder.after_norm.bias", 16, &seed, false);
    try toyVec(&entries, alloc, "encoder.tp_norm.weight", 16, &seed, true);
    try toyVec(&entries, alloc, "encoder.tp_norm.bias", 16, &seed, false);
    try toyLin(&entries, alloc, "embed.weight", 16, 24, &seed);
    try toyLin(&entries, alloc, "ctc.ctc_lo.weight", 261, 16, &seed);
    try toyVec(&entries, alloc, "ctc.ctc_lo.bias", 261, &seed, false);
    return .{
        .config = \\{"model_type":"sensevoice","input_size":24,"output_size":16,"attention_heads":2,"linear_units":32,"num_blocks":2,"tp_blocks":1,"kernel_size":3,"n_mels":8,"lfr_m":3,"lfr_n":2,"vocab_size":261,"blank_id":0,"win_length":400,"textnorm_query":15}
        ,
        .weights = try zstt.safetensors.writeSafetensorsForTest(alloc, entries.items),
        .tokenizer = try toyTokenizer(alloc, 5),
    };
}

test "c abi from memory" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const toy = try buildToyWhisper(alloc);
    var eng: ?*zstt.engine.CEngine = null;
    const rc = zstt.engine.cCreateFromMemory(
        toy.config.ptr, toy.config.len, toy.weights.ptr, toy.weights.len, toy.tokenizer.ptr, toy.tokenizer.len, &eng,
    );
    try std.testing.expectEqual(@as(i32, 0), rc);
    try std.testing.expect(eng != null);
    defer zstt.engine.cDestroy(eng);
    const samples = try sineSamples(alloc);
    var out_text: ?[*:0]u8 = null;
    const rc2 = zstt.engine.cTranscribePcm(eng, samples.ptr, samples.len, 16000, &out_text);
    try std.testing.expectEqual(@as(i32, 0), rc2);
    try std.testing.expect(out_text != null);
    zstt.engine.cFreeText(out_text);
    try std.testing.expectEqualStrings("0.1.0", zstt.version);
}
