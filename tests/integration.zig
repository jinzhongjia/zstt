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

/// Returns `entries` without the tensor named `drop` (all of them when null).
fn withoutTensor(alloc: std.mem.Allocator, entries: []const zstt.safetensors.TestEntry, drop: ?[]const u8) ![]const zstt.safetensors.TestEntry {
    var out: std.ArrayList(zstt.safetensors.TestEntry) = .empty;
    for (entries) |e| {
        if (drop) |d| if (std.mem.eql(u8, e.name, d)) continue;
        try out.append(alloc, e);
    }
    return out.toOwnedSlice(alloc);
}

/// Shared checks for a toy model: it loads, decodes deterministically across
/// thread counts, returns valid UTF-8, and loading fails with MissingTensor
/// when `missing` is removed from the weights.
fn expectToyModelBehaves(toy: ToyBundle, missing_toy: ToyBundle, lang: []const u8) !void {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const samples = try sineSamples(alloc);
    var e1 = try zstt.engine.loadFromMemory(alloc, toy.config, toy.weights, toy.tokenizer, .{ .threads = 1 });
    const t1 = try zstt.engine.transcribe(&e1, samples, 16000, lang);
    var e4 = try zstt.engine.loadFromMemory(alloc, toy.config, toy.weights, toy.tokenizer, .{ .threads = 4 });
    const t4 = try zstt.engine.transcribe(&e4, samples, 16000, lang);
    try std.testing.expectEqualStrings(t1, t4);
    try std.testing.expect(std.unicode.utf8ValidateSlice(t1));
    // Silence must not crash and must also decode to valid text.
    const silence = try alloc.alloc(f32, 16000);
    @memset(silence, 0);
    const ts = try zstt.engine.transcribe(&e1, silence, 16000, lang);
    try std.testing.expect(std.unicode.utf8ValidateSlice(ts));
    try std.testing.expectError(error.MissingTensor, zstt.engine.loadFromMemory(alloc, missing_toy.config, missing_toy.weights, missing_toy.tokenizer, .{ .threads = 1 }));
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
        .config =
        \\{"model_type":"sensevoice","input_size":24,"output_size":16,"attention_heads":2,"linear_units":32,"num_blocks":2,"tp_blocks":1,"kernel_size":3,"n_mels":8,"lfr_m":3,"lfr_n":2,"vocab_size":261,"blank_id":0,"win_length":400,"textnorm_query":15}
        ,
        .weights = try zstt.safetensors.writeSafetensorsForTest(alloc, entries.items),
        .tokenizer = try toyTokenizer(alloc, 5),
    };
}

fn buildToyNemotron(alloc: std.mem.Allocator) !ToyBundle {
    var entries: std.ArrayList(zstt.safetensors.TestEntry) = .empty;
    defer entries.deinit(alloc);
    var seed: u32 = 1234;
    try toyAdd(&entries, alloc, "encoder.subsampling.conv_in.weight", &.{ 8, 1, 3, 3 }, 72, &seed, 0.05);
    try toyVec(&entries, alloc, "encoder.subsampling.conv_in.bias", 8, &seed, false);
    for (0..2) |si| {
        try toyAdd(&entries, alloc, try std.fmt.allocPrint(alloc, "encoder.subsampling.layers.{d}.depthwise_conv.weight", .{si}), &.{ 8, 1, 3, 3 }, 72, &seed, 0.05);
        try toyVec(&entries, alloc, try std.fmt.allocPrint(alloc, "encoder.subsampling.layers.{d}.depthwise_conv.bias", .{si}), 8, &seed, false);
        try toyAdd(&entries, alloc, try std.fmt.allocPrint(alloc, "encoder.subsampling.layers.{d}.pointwise_conv.weight", .{si}), &.{ 8, 8, 1, 1 }, 64, &seed, 0.05);
        try toyVec(&entries, alloc, try std.fmt.allocPrint(alloc, "encoder.subsampling.layers.{d}.pointwise_conv.bias", .{si}), 8, &seed, false);
    }
    // mel 16 -> 9 -> 5 -> 3 freq bins; flat = 8*3 = 24.
    try toyLin(&entries, alloc, "encoder.subsampling.linear.weight", 32, 24, &seed);
    try toyVec(&entries, alloc, "encoder.subsampling.linear.bias", 32, &seed, false);
    const p = "encoder.layers.0.";
    inline for (.{ "norm_feed_forward1", "norm_self_att", "norm_conv", "norm_feed_forward2", "norm_out" }) |nm| {
        try toyVec(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}{s}.weight", .{ p, nm }), 32, &seed, true);
        try toyVec(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}{s}.bias", .{ p, nm }), 32, &seed, false);
    }
    inline for (.{ "feed_forward1", "feed_forward2" }) |nm| {
        try toyLin(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}{s}.linear1.weight", .{ p, nm }), 64, 32, &seed);
        try toyLin(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}{s}.linear2.weight", .{ p, nm }), 32, 64, &seed);
    }
    inline for (.{ "q_proj", "k_proj", "v_proj", "o_proj", "relative_k_proj" }) |nm| {
        try toyLin(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}self_attn.{s}.weight", .{ p, nm }), 32, 32, &seed);
    }
    try toyAdd(&entries, alloc, "encoder.layers.0.self_attn.bias_u", &.{ 2, 16 }, 32, &seed, 0.01);
    try toyAdd(&entries, alloc, "encoder.layers.0.self_attn.bias_v", &.{ 2, 16 }, 32, &seed, 0.01);
    try toyAdd(&entries, alloc, "encoder.layers.0.conv.pointwise_conv1.weight", &.{ 64, 32, 1 }, 2048, &seed, 0.05);
    try toyAdd(&entries, alloc, "encoder.layers.0.conv.depthwise_conv.weight", &.{ 32, 1, 3 }, 96, &seed, 0.05);
    try toyVec(&entries, alloc, "encoder.layers.0.conv.norm.weight", 32, &seed, true);
    try toyVec(&entries, alloc, "encoder.layers.0.conv.norm.bias", 32, &seed, false);
    try toyAdd(&entries, alloc, "encoder.layers.0.conv.pointwise_conv2.weight", &.{ 32, 32, 1 }, 1024, &seed, 0.05);
    try toyLin(&entries, alloc, "prompt_projector.linear_1.weight", 16, 36, &seed);
    try toyVec(&entries, alloc, "prompt_projector.linear_1.bias", 16, &seed, false);
    try toyLin(&entries, alloc, "prompt_projector.linear_2.weight", 32, 16, &seed);
    try toyVec(&entries, alloc, "prompt_projector.linear_2.bias", 32, &seed, false);
    try toyLin(&entries, alloc, "encoder_projector.weight", 16, 32, &seed);
    try toyVec(&entries, alloc, "encoder_projector.bias", 16, &seed, false);
    try toyLin(&entries, alloc, "decoder.embedding.weight", 18, 16, &seed);
    try toyLin(&entries, alloc, "decoder.lstm.weight_ih_l0", 64, 16, &seed);
    try toyLin(&entries, alloc, "decoder.lstm.weight_hh_l0", 64, 16, &seed);
    try toyVec(&entries, alloc, "decoder.lstm.bias_ih_l0", 64, &seed, false);
    try toyVec(&entries, alloc, "decoder.lstm.bias_hh_l0", 64, &seed, false);
    try toyLin(&entries, alloc, "decoder.decoder_projector.weight", 16, 16, &seed);
    try toyVec(&entries, alloc, "decoder.decoder_projector.bias", 16, &seed, false);
    try toyLin(&entries, alloc, "joint.head.weight", 18, 16, &seed);
    try toyVec(&entries, alloc, "joint.head.bias", 18, &seed, false);
    return .{
        .config =
        \\{"model_type":"nemotron3_5_asr","vocab_size":18,"blank_token_id":17,"decoder_hidden_size":16,"num_decoder_layers":1,"max_symbols_per_step":3,"num_prompts":4,"prompt_intermediate_size":16,"default_prompt_id":1,"encoder_config":{"hidden_size":32,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,"intermediate_size":64,"conv_kernel_size":3,"subsampling_conv_channels":8,"subsampling_conv_kernel_size":3,"subsampling_conv_stride":2,"subsampling_factor":8,"num_mel_bins":16,"sliding_window":57,"default_num_lookahead_tokens":3}}
        ,
        .weights = try zstt.safetensors.writeSafetensorsForTest(alloc, entries.items),
        .tokenizer = try toyTokenizer(alloc, 5),
    };
}

test "toy sensevoice end-to-end + determinism" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const toy = try buildToySenseVoice(alloc);
    const samples = try sineSamples(alloc);
    var e1 = try zstt.engine.loadFromMemory(alloc, toy.config, toy.weights, toy.tokenizer, .{ .threads = 1 });
    const t1 = try zstt.engine.transcribe(&e1, samples, 16000, "auto");
    var e4 = try zstt.engine.loadFromMemory(alloc, toy.config, toy.weights, toy.tokenizer, .{ .threads = 4 });
    const t4 = try zstt.engine.transcribe(&e4, samples, 16000, "auto");
    try std.testing.expectEqualStrings(t1, t4);
}

test "toy nemotron end-to-end + determinism" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const toy = try buildToyNemotron(alloc);
    const samples = try sineSamples(alloc);
    var e1 = try zstt.engine.loadFromMemory(alloc, toy.config, toy.weights, toy.tokenizer, .{ .threads = 1 });
    const t1 = try zstt.engine.transcribe(&e1, samples, 16000, "en");
    var e4 = try zstt.engine.loadFromMemory(alloc, toy.config, toy.weights, toy.tokenizer, .{ .threads = 4 });
    const t4 = try zstt.engine.transcribe(&e4, samples, 16000, "en");
    try std.testing.expectEqualStrings(t1, t4);
}

fn buildToyMoonshine(alloc: std.mem.Allocator) !ToyBundle {
    return buildToyMoonshineDrop(alloc, null);
}

fn buildToyMoonshineDrop(alloc: std.mem.Allocator, drop: ?[]const u8) !ToyBundle {
    var entries: std.ArrayList(zstt.safetensors.TestEntry) = .empty;
    defer entries.deinit(alloc);
    var seed: u32 = 4321;
    const d: usize = 16;
    const ff: usize = 32;
    const vocab: usize = 261;
    try toyAdd(&entries, alloc, "model.encoder.conv1.weight", &.{ d, 1, 127 }, d * 127, &seed, 0.05);
    try toyAdd(&entries, alloc, "model.encoder.conv2.weight", &.{ 2 * d, d, 7 }, 2 * d * d * 7, &seed, 0.05);
    try toyVec(&entries, alloc, "model.encoder.conv2.bias", 2 * d, &seed, false);
    try toyAdd(&entries, alloc, "model.encoder.conv3.weight", &.{ d, 2 * d, 3 }, d * 2 * d * 3, &seed, 0.05);
    try toyVec(&entries, alloc, "model.encoder.conv3.bias", d, &seed, false);
    try toyVec(&entries, alloc, "model.encoder.groupnorm.weight", d, &seed, true);
    try toyVec(&entries, alloc, "model.encoder.groupnorm.bias", d, &seed, false);
    const ep = "model.encoder.layers.0.";
    inline for (.{ "q_proj", "k_proj", "v_proj", "o_proj" }) |pn| {
        try toyLin(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}self_attn.{s}.weight", .{ ep, pn }), d, d, &seed);
    }
    try toyVec(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}input_layernorm.weight", .{ep}), d, &seed, true);
    try toyVec(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}post_attention_layernorm.weight", .{ep}), d, &seed, true);
    try toyLin(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}mlp.fc1.weight", .{ep}), ff, d, &seed);
    try toyVec(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}mlp.fc1.bias", .{ep}), ff, &seed, false);
    try toyLin(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}mlp.fc2.weight", .{ep}), d, ff, &seed);
    try toyVec(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}mlp.fc2.bias", .{ep}), d, &seed, false);
    try toyVec(&entries, alloc, "model.encoder.layer_norm.weight", d, &seed, true);
    const dp = "model.decoder.layers.0.";
    inline for (.{ "self_attn", "encoder_attn" }) |att| {
        inline for (.{ "q_proj", "k_proj", "v_proj", "o_proj" }) |pn| {
            try toyLin(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}{s}.{s}.weight", .{ dp, att, pn }), d, d, &seed);
        }
    }
    inline for (.{ "input_layernorm", "post_attention_layernorm", "final_layernorm" }) |nm| {
        try toyVec(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}{s}.weight", .{ dp, nm }), d, &seed, true);
    }
    try toyLin(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}mlp.fc1.weight", .{dp}), 2 * ff, d, &seed);
    try toyVec(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}mlp.fc1.bias", .{dp}), 2 * ff, &seed, false);
    try toyLin(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}mlp.fc2.weight", .{dp}), d, ff, &seed);
    try toyVec(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}mlp.fc2.bias", .{dp}), d, &seed, false);
    try toyVec(&entries, alloc, "model.decoder.norm.weight", d, &seed, true);
    try toyLin(&entries, alloc, "model.decoder.embed_tokens.weight", vocab, d, &seed);
    return .{
        .config =
        \\{"model_type":"moonshine","hidden_size":16,"encoder_num_hidden_layers":1,"decoder_num_hidden_layers":1,"encoder_num_attention_heads":2,"decoder_num_attention_heads":2,"encoder_num_key_value_heads":2,"decoder_num_key_value_heads":2,"intermediate_size":32,"vocab_size":261,"max_position_embeddings":32,"partial_rotary_factor":0.5,"rope_theta":10000,"bos_token_id":1,"eos_token_id":2,"pad_token_id":2}
        ,
        .weights = try zstt.safetensors.writeSafetensorsForTest(alloc, try withoutTensor(alloc, entries.items, drop)),
        .tokenizer = try toyTokenizer(alloc, 5),
    };
}

test "toy moonshine end-to-end + determinism" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const toy = try buildToyMoonshine(alloc);
    const samples = try sineSamples(alloc);
    var e1 = try zstt.engine.loadFromMemory(alloc, toy.config, toy.weights, toy.tokenizer, .{ .threads = 1 });
    const t1 = try zstt.engine.transcribe(&e1, samples, 16000, "auto");
    var e4 = try zstt.engine.loadFromMemory(alloc, toy.config, toy.weights, toy.tokenizer, .{ .threads = 4 });
    const t4 = try zstt.engine.transcribe(&e4, samples, 16000, "auto");
    try std.testing.expectEqualStrings(t1, t4);
}

fn buildToyMoonshineStreaming(alloc: std.mem.Allocator, with_proj_out: bool) !ToyBundle {
    return buildToyMoonshineStreamingSized(alloc, 8, 1024, with_proj_out);
}

/// `fl` samples per frame (frame_ms = fl / 16) and `maxpos` adapter positions.
fn buildToyMoonshineStreamingSized(alloc: std.mem.Allocator, fl: usize, maxpos: usize, with_proj_out: bool) !ToyBundle {
    var entries: std.ArrayList(zstt.safetensors.TestEntry) = .empty;
    defer entries.deinit(alloc);
    var seed: u32 = 99221;
    const d: usize = 16;
    const ff: usize = 32;
    const vocab: usize = 261;
    try toyLin(&entries, alloc, "model.encoder.embedder.linear.weight", d, fl, &seed);
    try toyVec(&entries, alloc, "model.encoder.embedder.comp.log_k", 1, &seed, false);
    try toyAdd(&entries, alloc, "model.encoder.embedder.conv1.weight", &.{ 2 * d, d, 5 }, 2 * d * d * 5, &seed, 0.03);
    try toyVec(&entries, alloc, "model.encoder.embedder.conv1.bias", 2 * d, &seed, false);
    try toyAdd(&entries, alloc, "model.encoder.embedder.conv2.weight", &.{ d, 2 * d, 5 }, d * 2 * d * 5, &seed, 0.03);
    try toyVec(&entries, alloc, "model.encoder.embedder.conv2.bias", d, &seed, false);
    const ep = "model.encoder.layers.0.";
    inline for (.{ "q_proj", "k_proj", "v_proj", "o_proj" }) |pn| {
        try toyLin(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}self_attn.{s}.weight", .{ ep, pn }), d, d, &seed);
    }
    // Streaming encoder norms use the upstream unit-offset parameterization;
    // values near zero therefore mean near-identity gains.
    try toyVec(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}input_layernorm.gamma", .{ep}), d, &seed, false);
    try toyVec(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}post_attention_layernorm.gamma", .{ep}), d, &seed, false);
    try toyLin(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}mlp.fc1.weight", .{ep}), ff, d, &seed);
    try toyVec(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}mlp.fc1.bias", .{ep}), ff, &seed, false);
    try toyLin(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}mlp.fc2.weight", .{ep}), d, ff, &seed);
    try toyVec(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}mlp.fc2.bias", .{ep}), d, &seed, false);
    try toyVec(&entries, alloc, "model.encoder.final_norm.gamma", d, &seed, false);
    const dp = "model.decoder.layers.0.";
    inline for (.{ "self_attn", "encoder_attn" }) |att| {
        inline for (.{ "q_proj", "k_proj", "v_proj", "o_proj" }) |pn| {
            try toyLin(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}{s}.{s}.weight", .{ dp, att, pn }), d, d, &seed);
        }
    }
    inline for (.{ "input_layernorm", "post_attention_layernorm", "final_layernorm" }) |nm| {
        try toyVec(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}{s}.weight", .{ dp, nm }), d, &seed, true);
    }
    try toyLin(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}mlp.fc1.weight", .{dp}), 2 * ff, d, &seed);
    try toyVec(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}mlp.fc1.bias", .{dp}), 2 * ff, &seed, false);
    try toyLin(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}mlp.fc2.weight", .{dp}), d, ff, &seed);
    try toyVec(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}mlp.fc2.bias", .{dp}), d, &seed, false);
    try toyVec(&entries, alloc, "model.decoder.norm.weight", d, &seed, true);
    try toyLin(&entries, alloc, "model.decoder.embed_tokens.weight", vocab, d, &seed);
    if (with_proj_out) try toyLin(&entries, alloc, "proj_out.weight", vocab, d, &seed);
    try toyAdd(&entries, alloc, "model.decoder.pos_emb.weight", &.{ maxpos, d }, maxpos * d, &seed, 0.01);
    return .{
        .config = try std.fmt.allocPrint(alloc,
            \\{{"model_type":"moonshine_streaming","hidden_size":16,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":8,"intermediate_size":32,"vocab_size":261,"max_position_embeddings":{d},"rope_parameters":{{"rope_type":"default","rope_theta":10000,"partial_rotary_factor":0.5}},"bos_token_id":1,"eos_token_id":2,"pad_token_id":0,"tie_word_embeddings":false,"encoder_config":{{"hidden_size":16,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":8,"intermediate_size":32,"sample_rate":16000,"frame_ms":{d:.1},"sliding_windows":[[3,2]]}}}}
        , .{ maxpos, @as(f64, @floatFromInt(fl)) / 16.0 }),
        .weights = try zstt.safetensors.writeSafetensorsForTest(alloc, entries.items),
        .tokenizer = try toyTokenizer(alloc, 5),
    };
}

test "toy moonshine streaming encoder masks the trailing partial frame" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const toy = try buildToyMoonshineStreaming(alloc, true);
    const sine = try sineSamples(alloc);
    var eng = try zstt.engine.loadFromMemory(alloc, toy.config, toy.weights, toy.tokenizer, .{ .threads = 1, .max_new_tokens = 16 });
    const m = &(eng.moonshine_model orelse return error.UnsupportedFormat);
    // A masked partial frame contributes a zero embedding, exactly like a
    // frame of digital silence, so both inputs must give the same encoder
    // output, including the last rows that the partial frame reaches.
    const partial = sine[0 .. 1996 * 8 + 5];
    const silent = try alloc.alloc(f32, 1997 * 8);
    @memcpy(silent[0 .. 1996 * 8], sine[0 .. 1996 * 8]);
    @memset(silent[1996 * 8 ..], 0);
    const a = try zstt.moonshine.encodeStreaming(m, alloc, partial, 1);
    const b = try zstt.moonshine.encodeStreaming(m, alloc, silent, 1);
    try std.testing.expectEqual(a.len, b.len);
    for (a.data, b.data) |x, y| try std.testing.expectApproxEqAbs(y, x, 1e-5);
}

test "toy moonshine streaming uses untied proj_out as LM head when present" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const untied = try buildToyMoonshineStreaming(alloc, true);
    var e1 = try zstt.engine.loadFromMemory(alloc, untied.config, untied.weights, untied.tokenizer, .{ .threads = 1, .max_new_tokens = 16 });
    const m1 = &(e1.moonshine_model orelse return error.UnsupportedFormat);
    try std.testing.expect(m1.lm_head.bytes.ptr != m1.embed.bytes.ptr);
    const tied = try buildToyMoonshineStreaming(alloc, false);
    var e2 = try zstt.engine.loadFromMemory(alloc, tied.config, tied.weights, tied.tokenizer, .{ .threads = 1, .max_new_tokens = 16 });
    const m2 = &(e2.moonshine_model orelse return error.UnsupportedFormat);
    try std.testing.expect(m2.lm_head.bytes.ptr == m2.embed.bytes.ptr);
}

fn streamAll(eng: *zstt.engine.Engine, samples: []const f32, chunk: usize, partial_every: usize) ![]u8 {
    var stream: ?*zstt.engine.CStream = null;
    try std.testing.expectEqual(@as(i32, 0), zstt.engine.cStreamCreate(eng, &stream));
    defer zstt.engine.cStreamDestroy(stream);
    var pos: usize = 0;
    var feeds: usize = 0;
    while (pos < samples.len) : (feeds += 1) {
        const take = @min(chunk, samples.len - pos);
        try std.testing.expectEqual(@as(i32, 0), zstt.engine.cStreamFeed(stream, samples.ptr + pos, take, 16000));
        pos += take;
        if (partial_every != 0 and feeds % partial_every == 0) {
            var part: ?[*:0]u8 = null;
            try std.testing.expectEqual(@as(i32, 0), zstt.engine.cStreamPartial(stream, &part));
            zstt.engine.cFreeText(part);
        }
    }
    var out: ?[*:0]u8 = null;
    try std.testing.expectEqual(@as(i32, 0), zstt.engine.cStreamFinalize(stream, &out));
    defer zstt.engine.cFreeText(out);
    return std.testing.allocator.dupe(u8, std.mem.span(out.?));
}

test "toy moonshine streaming batch equals chunked stream" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const toy = try buildToyMoonshineStreaming(alloc, true);
    // 1996 full 8-sample frames plus 5 samples: the partial 1997th frame is
    // masked and still reaches both strided convolutions.
    const samples = (try sineSamples(alloc))[0 .. 1996 * 8 + 5];
    var eng = try zstt.engine.loadFromMemory(alloc, toy.config, toy.weights, toy.tokenizer, .{ .threads = 1, .max_new_tokens = 16 });
    const offline = try zstt.engine.transcribe(&eng, samples, 16000, "auto");
    try std.testing.expect(offline.len > 0);
    const text = try streamAll(&eng, samples, 313, 3);
    defer std.testing.allocator.free(text);
    try std.testing.expectEqualStrings(offline, text);

    // The incremental encoder must also match the batch encoder row for row.
    const m = &(eng.moonshine_model orelse return error.UnsupportedFormat);
    const batch = try zstt.moonshine.encodeStreaming(m, alloc, samples, 1);
    const sess = try zstt.moonshine_stream.create(m, alloc, 1);
    var pos: usize = 0;
    while (pos < samples.len) : (pos += 7) try zstt.moonshine_stream.feed(sess, samples[pos..@min(pos + 7, samples.len)]);
    try zstt.moonshine_stream.finalize(sess);
    const inc = sess.encOut();
    try std.testing.expectEqual(batch.len, inc.len);
    for (batch.data, inc.data) |x, y| try std.testing.expectApproxEqAbs(x, y, 1e-4);
}

test "toy moonshine streaming result is independent of chunk size" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const toy = try buildToyMoonshineStreaming(alloc, true);
    const samples = (try sineSamples(alloc))[0 .. 1500 * 8 + 3];
    var eng = try zstt.engine.loadFromMemory(alloc, toy.config, toy.weights, toy.tokenizer, .{ .threads = 1, .max_new_tokens = 16 });
    const whole = try streamAll(&eng, samples, samples.len, 0);
    defer std.testing.allocator.free(whole);
    for ([_]usize{ 1, 7, 8, 159, 1000 }) |chunk| {
        const t = try streamAll(&eng, samples, chunk, if (chunk < 100) 997 else 1);
        defer std.testing.allocator.free(t);
        try std.testing.expectEqualStrings(whole, t);
    }
}

fn longStreamSamples(alloc: std.mem.Allocator, n: usize) ![]f32 {
    const s = try alloc.alloc(f32, n);
    var rng: u32 = 12345;
    for (s, 0..) |*v, i| {
        rng = rng *% 1664525 +% 1013904223;
        const noise = @as(f32, @floatFromInt(rng >> 9)) / @as(f32, 1 << 23) - 0.5;
        const t = @as(f32, @floatFromInt(i)) / 16000.0;
        // Quiet stretch around 25 s so the 30 s cut has a clear best point.
        const gain: f32 = if (t > 24.8 and t < 25.4) 0.01 else 0.4;
        v.* = gain * (noise + 0.5 * @sin(2.0 * std.math.pi * 220.0 * t));
    }
    return s;
}

fn expectToyStreamMatchesOffline(total: usize, midstream_cut: bool) !void {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const toy = try buildToyMoonshineStreamingSized(alloc, 80, 2048, true);
    const samples = try longStreamSamples(alloc, total);
    var eng = try zstt.engine.loadFromMemory(alloc, toy.config, toy.weights, toy.tokenizer, .{ .threads = 1, .max_new_tokens = 16 });
    const offline = try zstt.engine.transcribe(&eng, samples, 16000, "auto");
    try std.testing.expect(offline.len > 0);

    var stream: ?*zstt.engine.CStream = null;
    try std.testing.expectEqual(@as(i32, 0), zstt.engine.cStreamCreate(&eng, &stream));
    defer zstt.engine.cStreamDestroy(stream);
    var pos: usize = 0;
    var feeds: usize = 0;
    while (pos < samples.len) : (feeds += 1) {
        const take = @min(@as(usize, 16000 * 3 + 7), samples.len - pos);
        try std.testing.expectEqual(@as(i32, 0), zstt.engine.cStreamFeed(stream, samples.ptr + pos, take, 16000));
        pos += take;
        // One buffered segment's memory at most: 35 s of 20 ms encoder rows.
        try std.testing.expect(stream.?.session.memory_len <= 1750);
        if (feeds % 4 == 0) {
            var part: ?[*:0]u8 = null;
            try std.testing.expectEqual(@as(i32, 0), zstt.engine.cStreamPartial(stream, &part));
            zstt.engine.cFreeText(part);
        }
    }
    // Offline cuts mid-stream only past the 35 s buffer; below that the cut
    // happens at finalize.
    if (midstream_cut) try std.testing.expect(stream.?.seg_len < samples.len);
    var out: ?[*:0]u8 = null;
    try std.testing.expectEqual(@as(i32, 0), zstt.engine.cStreamFinalize(stream, &out));
    defer zstt.engine.cFreeText(out);
    try std.testing.expectEqualStrings(offline, std.mem.span(out.?));
    // A finalized stream takes no more audio, and finalize stays repeatable.
    try std.testing.expectEqual(@as(i32, 1), zstt.engine.cStreamFeed(stream, samples.ptr, 160, 16000));
    var again: ?[*:0]u8 = null;
    try std.testing.expectEqual(@as(i32, 0), zstt.engine.cStreamFinalize(stream, &again));
    defer zstt.engine.cFreeText(again);
    try std.testing.expectEqualStrings(offline, std.mem.span(again.?));
}

test "toy moonshine stream over 30 s segments like offline" {
    try expectToyStreamMatchesOffline(47 * 16000 + 31, true);
}

test "toy moonshine stream applies offline minimum-tail rule at 32 s" {
    // Offline cuts 32 s inside 17-27 s so no tail under 5 s remains.
    try expectToyStreamMatchesOffline(32 * 16000 + 11, false);
}

test "toy moonshine stream enters failed state after an error" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    // Only 16 encoder positions: feeding past them fails inside the session.
    const toy = try buildToyMoonshineStreamingSized(alloc, 8, 16, true);
    const samples = try sineSamples(alloc);
    var eng = try zstt.engine.loadFromMemory(alloc, toy.config, toy.weights, toy.tokenizer, .{ .threads = 1, .max_new_tokens = 16 });
    var stream: ?*zstt.engine.CStream = null;
    try std.testing.expectEqual(@as(i32, 0), zstt.engine.cStreamCreate(&eng, &stream));
    defer zstt.engine.cStreamDestroy(stream);
    try std.testing.expect(zstt.engine.cStreamFeed(stream, samples.ptr, samples.len, 16000) != 0);
    try std.testing.expect(stream.?.failed);
    try std.testing.expectEqual(@as(i32, 1), zstt.engine.cStreamFeed(stream, samples.ptr, 0, 16000));
    try std.testing.expectEqual(@as(i32, 1), zstt.engine.cStreamFeed(stream, samples.ptr, 160, 16000));
    var out: ?[*:0]u8 = null;
    try std.testing.expectEqual(@as(i32, 1), zstt.engine.cStreamPartial(stream, &out));
    try std.testing.expectEqual(@as(i32, 1), zstt.engine.cStreamFinalize(stream, &out));
    try std.testing.expect(out == null);
}

test "toy moonshine stream create rejects unsupported engines and arguments" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var stream: ?*zstt.engine.CStream = null;
    // Non-streaming Moonshine and other families are unsupported (3).
    const plain = try buildToyMoonshine(alloc);
    var e1 = try zstt.engine.loadFromMemory(alloc, plain.config, plain.weights, plain.tokenizer, .{ .threads = 1 });
    try std.testing.expectEqual(@as(i32, 3), zstt.engine.cStreamCreate(&e1, &stream));
    const wh = try buildToyWhisper(alloc);
    var e2 = try zstt.engine.loadFromMemory(alloc, wh.config, wh.weights, wh.tokenizer, .{ .threads = 1 });
    try std.testing.expectEqual(@as(i32, 3), zstt.engine.cStreamCreate(&e2, &stream));
    try std.testing.expect(stream == null);
    // GGUF/zpack-loaded engines are refused even for a streaming model.
    const toy = try buildToyMoonshineStreaming(alloc, true);
    var e3 = try zstt.engine.loadFromMemory(alloc, toy.config, toy.weights, toy.tokenizer, .{ .threads = 1 });
    e3.packed_source = true;
    try std.testing.expectEqual(@as(i32, 3), zstt.engine.cStreamCreate(&e3, &stream));
    e3.packed_source = false;
    try std.testing.expectEqual(@as(i32, 1), zstt.engine.cStreamCreate(null, &stream));
    try std.testing.expectEqual(@as(i32, 1), zstt.engine.cStreamCreate(&e3, null));
    try std.testing.expectEqual(@as(i32, 0), zstt.engine.cStreamCreate(&e3, &stream));
    defer zstt.engine.cStreamDestroy(stream);
    const s = try sineSamples(alloc);
    try std.testing.expectEqual(@as(i32, 3), zstt.engine.cStreamFeed(stream, s.ptr, s.len, 8000));
    try std.testing.expect(!stream.?.failed);
}

test "toy moonshine stream partials do not grow memory" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const toy = try buildToyMoonshineStreaming(alloc, true);
    const samples = try sineSamples(alloc);
    var eng = try zstt.engine.loadFromMemory(alloc, toy.config, toy.weights, toy.tokenizer, .{ .threads = 1, .max_new_tokens = 16 });
    var stream: ?*zstt.engine.CStream = null;
    try std.testing.expectEqual(@as(i32, 0), zstt.engine.cStreamCreate(&eng, &stream));
    defer zstt.engine.cStreamDestroy(stream);
    const cs = stream.?;
    try std.testing.expectEqual(@as(i32, 0), zstt.engine.cStreamFeed(stream, samples.ptr, samples.len, 16000));
    var out: ?[*:0]u8 = null;
    try std.testing.expectEqual(@as(i32, 0), zstt.engine.cStreamPartial(stream, &out));
    zstt.engine.cFreeText(out);
    const seg_cap = cs.seg_arena.queryCapacity();
    const scratch_cap = cs.scratch.queryCapacity();
    for (0..40) |_| {
        cs.cached_mem = null; // force a full re-decode
        try std.testing.expectEqual(@as(i32, 0), zstt.engine.cStreamPartial(stream, &out));
        zstt.engine.cFreeText(out);
    }
    try std.testing.expectEqual(seg_cap, cs.seg_arena.queryCapacity());
    try std.testing.expectEqual(scratch_cap, cs.scratch.queryCapacity());
}

fn buildToyZipformer(alloc: std.mem.Allocator) !ToyBundle {
    return buildToyZipformerDrop(alloc, null);
}

fn buildToyZipformerDrop(alloc: std.mem.Allocator, drop: ?[]const u8) !ToyBundle {
    var entries: std.ArrayList(zstt.safetensors.TestEntry) = .empty;
    defer entries.deinit(alloc);
    var seed: u32 = 7771;
    const d: usize = 8;
    const H: usize = 2;
    const qhd: usize = 4;
    const phd: usize = 2;
    const vhd: usize = 2;
    const ff: usize = 16;
    const hidden = 3 * d / 4;
    const vocab: usize = 261;
    try toyAdd(&entries, alloc, "model.encoder_embed.conv.0.weight", &.{ 8, 1, 3, 3 }, 72, &seed, 0.05);
    try toyVec(&entries, alloc, "model.encoder_embed.conv.0.bias", 8, &seed, false);
    try toyAdd(&entries, alloc, "model.encoder_embed.conv.4.weight", &.{ 32, 8, 3, 3 }, 2304, &seed, 0.05);
    try toyVec(&entries, alloc, "model.encoder_embed.conv.4.bias", 32, &seed, false);
    try toyAdd(&entries, alloc, "model.encoder_embed.conv.7.weight", &.{ 128, 32, 3, 3 }, 36864, &seed, 0.02);
    try toyVec(&entries, alloc, "model.encoder_embed.conv.7.bias", 128, &seed, false);
    try toyAdd(&entries, alloc, "model.encoder_embed.convnext.depthwise_conv.weight", &.{ 128, 1, 7, 7 }, 6272, &seed, 0.02);
    try toyVec(&entries, alloc, "model.encoder_embed.convnext.depthwise_conv.bias", 128, &seed, false);
    try toyAdd(&entries, alloc, "model.encoder_embed.convnext.pointwise_conv1.weight", &.{ 384, 128, 1, 1 }, 49152, &seed, 0.01);
    try toyVec(&entries, alloc, "model.encoder_embed.convnext.pointwise_conv1.bias", 384, &seed, false);
    try toyAdd(&entries, alloc, "model.encoder_embed.convnext.pointwise_conv2.weight", &.{ 128, 384, 1, 1 }, 49152, &seed, 0.01);
    try toyVec(&entries, alloc, "model.encoder_embed.convnext.pointwise_conv2.bias", 128, &seed, false);
    try toyLin(&entries, alloc, "model.encoder_embed.out.weight", d, 2432, &seed);
    try toyVec(&entries, alloc, "model.encoder_embed.out.bias", d, &seed, false);
    try toyVec(&entries, alloc, "model.encoder_embed.out_norm.log_scale", 1, &seed, true);
    try toyVec(&entries, alloc, "model.encoder_embed.out_norm.bias", d, &seed, false);
    const layer = struct {
        fn f(list: *std.ArrayList(zstt.safetensors.TestEntry), al: std.mem.Allocator, p: []const u8, d_: usize, H_: usize, qhd_: usize, phd_: usize, vhd_: usize, ff_: usize, hidden_: usize, seedp: *u32) !void {
            const Q = qhd_ * H_;
            const P = phd_ * H_;
            try toyLin(list, al, try std.fmt.allocPrint(al, "{s}self_attn_weights.in_proj.weight", .{p}), 2 * Q + P, d_, seedp);
            try toyVec(list, al, try std.fmt.allocPrint(al, "{s}self_attn_weights.in_proj.bias", .{p}), 2 * Q + P, seedp, false);
            try toyLin(list, al, try std.fmt.allocPrint(al, "{s}self_attn_weights.linear_pos.weight", .{p}), P, 8, seedp);
            inline for (.{ "self_attn1", "self_attn2" }) |sa| {
                try toyLin(list, al, try std.fmt.allocPrint(al, "{s}{s}.in_proj.weight", .{ p, sa }), H_ * vhd_, d_, seedp);
                try toyVec(list, al, try std.fmt.allocPrint(al, "{s}{s}.in_proj.bias", .{ p, sa }), H_ * vhd_, seedp, false);
                try toyLin(list, al, try std.fmt.allocPrint(al, "{s}{s}.out_proj.weight", .{ p, sa }), d_, H_ * vhd_, seedp);
                try toyVec(list, al, try std.fmt.allocPrint(al, "{s}{s}.out_proj.bias", .{ p, sa }), d_, seedp, false);
            }
            inline for (.{ "feed_forward1", "feed_forward2", "feed_forward3" }) |ffn| {
                const fd = if (std.mem.eql(u8, ffn, "feed_forward1")) ff_ * 3 / 4 else if (std.mem.eql(u8, ffn, "feed_forward3")) ff_ * 5 / 4 else ff_;
                try toyLin(list, al, try std.fmt.allocPrint(al, "{s}{s}.in_proj.weight", .{ p, ffn }), fd, d_, seedp);
                try toyVec(list, al, try std.fmt.allocPrint(al, "{s}{s}.in_proj.bias", .{ p, ffn }), fd, seedp, false);
                try toyLin(list, al, try std.fmt.allocPrint(al, "{s}{s}.out_proj.weight", .{ p, ffn }), d_, fd, seedp);
                try toyVec(list, al, try std.fmt.allocPrint(al, "{s}{s}.out_proj.bias", .{ p, ffn }), d_, seedp, false);
            }
            try toyLin(list, al, try std.fmt.allocPrint(al, "{s}nonlin_attention.in_proj.weight", .{p}), 3 * hidden_, d_, seedp);
            try toyVec(list, al, try std.fmt.allocPrint(al, "{s}nonlin_attention.in_proj.bias", .{p}), 3 * hidden_, seedp, false);
            try toyLin(list, al, try std.fmt.allocPrint(al, "{s}nonlin_attention.out_proj.weight", .{p}), d_, hidden_, seedp);
            try toyVec(list, al, try std.fmt.allocPrint(al, "{s}nonlin_attention.out_proj.bias", .{p}), d_, seedp, false);
            inline for (.{ "conv_module1", "conv_module2" }) |cm| {
                try toyLin(list, al, try std.fmt.allocPrint(al, "{s}{s}.in_proj.weight", .{ p, cm }), 2 * d_, d_, seedp);
                try toyVec(list, al, try std.fmt.allocPrint(al, "{s}{s}.in_proj.bias", .{ p, cm }), 2 * d_, seedp, false);
                try toyLin(list, al, try std.fmt.allocPrint(al, "{s}{s}.out_proj.weight", .{ p, cm }), d_, d_, seedp);
                try toyVec(list, al, try std.fmt.allocPrint(al, "{s}{s}.out_proj.bias", .{ p, cm }), d_, seedp, false);
                try toyAdd(list, al, try std.fmt.allocPrint(al, "{s}{s}.depthwise_conv.causal_conv.weight", .{ p, cm }), &.{ d_, 1, 2 }, d_ * 2, seedp, 0.05);
                try toyVec(list, al, try std.fmt.allocPrint(al, "{s}{s}.depthwise_conv.causal_conv.bias", .{ p, cm }), d_, seedp, false);
                try toyAdd(list, al, try std.fmt.allocPrint(al, "{s}{s}.depthwise_conv.chunkwise_conv.weight", .{ p, cm }), &.{ d_, 1, 3 }, d_ * 3, seedp, 0.05);
                try toyVec(list, al, try std.fmt.allocPrint(al, "{s}{s}.depthwise_conv.chunkwise_conv.bias", .{ p, cm }), d_, seedp, false);
                try toyAdd(list, al, try std.fmt.allocPrint(al, "{s}{s}.depthwise_conv.chunkwise_conv_scale", .{ p, cm }), &.{ 2, d_, 3 }, 2 * d_ * 3, seedp, 0.01);
            }
            try toyVec(list, al, try std.fmt.allocPrint(al, "{s}bypass.bypass_scale", .{p}), d_, seedp, true);
            try toyVec(list, al, try std.fmt.allocPrint(al, "{s}bypass_mid.bypass_scale", .{p}), d_, seedp, true);
            try toyVec(list, al, try std.fmt.allocPrint(al, "{s}norm.log_scale", .{p}), 1, seedp, false);
            try toyVec(list, al, try std.fmt.allocPrint(al, "{s}norm.bias", .{p}), d_, seedp, false);
        }
    }.f;
    try layer(&entries, alloc, "model.encoder.encoders.0.layers.0.", d, H, qhd, phd, vhd, ff, hidden, &seed);
    try layer(&entries, alloc, "model.encoder.encoders.1.encoder.layers.0.", d, H, qhd, phd, vhd, ff, hidden, &seed);
    try toyAdd(&entries, alloc, "model.encoder.encoders.1.downsample.bias", &.{2}, 2, &seed, 0.01);
    try toyVec(&entries, alloc, "model.encoder.encoders.1.out_combiner.bypass_scale", d, &seed, true);
    try toyAdd(&entries, alloc, "model.encoder.downsample_output.bias", &.{2}, 2, &seed, 0.01);
    try toyLin(&entries, alloc, "model.ctc_output.1.weight", vocab, d, &seed);
    try toyVec(&entries, alloc, "model.ctc_output.1.bias", vocab, &seed, false);
    return .{
        .config =
        \\{"model_type":"zipformer","encoder_dim":[8,8],"num_encoder_layers":[1,1],"downsampling_factor":[1,2],"num_heads":[2,2],"feedforward_dim":[16,16],"cnn_module_kernel":[3,3],"query_head_dim":4,"value_head_dim":2,"pos_head_dim":2,"pos_dim":8,"output_downsampling_factor":2,"feature_dim":80,"vocab_size":261,"blank_id":0,"chunk_frames":4,"left_context_frames":4,"is_ctc":true}
        ,
        .weights = try zstt.safetensors.writeSafetensorsForTest(alloc, try withoutTensor(alloc, entries.items, drop)),
        .tokenizer = try toyTokenizer(alloc, 5),
    };
}

test "toy zipformer end-to-end + determinism" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const toy = try buildToyZipformer(alloc);
    const samples = try sineSamples(alloc);
    var e1 = try zstt.engine.loadFromMemory(alloc, toy.config, toy.weights, toy.tokenizer, .{ .threads = 1 });
    const t1 = try zstt.engine.transcribe(&e1, samples, 16000, "auto");
    var e4 = try zstt.engine.loadFromMemory(alloc, toy.config, toy.weights, toy.tokenizer, .{ .threads = 4 });
    const t4 = try zstt.engine.transcribe(&e4, samples, 16000, "auto");
    try std.testing.expectEqualStrings(t1, t4);
}

test "zipformer preset inference from tensor shapes" {
    // Minimal standard-head-dim (qhd=32, phd=4, vhd=12) shape table:
    // only the tensors inferZipformerConfig reads, sized like a real
    // 2-stack Zipformer2 checkpoint (stack1 downsampled by 2).
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var entries: std.ArrayList(zstt.safetensors.TestEntry) = .empty;
    defer entries.deinit(alloc);
    var seed: u32 = 5150;
    try toyAdd(&entries, alloc, "model.encoder_embed.conv.0.weight", &.{ 8, 1, 3, 3 }, 72, &seed, 0.05);
    // Stack 0: ds=1 path, 2 layers, dim=192, ff=512, kernel=31.
    for (0..2) |j| {
        const b = try std.fmt.allocPrint(alloc, "model.encoder.encoders.0.layers.{d}.", .{j});
        try toyLin(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}self_attn_weights.in_proj.weight", .{b}), 272, 192, &seed);
        try toyAdd(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}self_attn_weights.linear_pos.weight", .{b}), &.{ 16, 48 }, 16 * 48, &seed, 0.05);
        try toyLin(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}self_attn1.in_proj.weight", .{b}), 48, 192, &seed);
        try toyLin(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}feed_forward2.in_proj.weight", .{b}), 512, 192, &seed);
        try toyAdd(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}conv_module1.depthwise_conv.chunkwise_conv.weight", .{b}), &.{ 192, 1, 31 }, 192 * 31, &seed, 0.05);
    }
    // Stack 1: ds=2 (.encoder.layers. path), 1 layer, dim=256, ff=768, kernel=15.
    try toyAdd(&entries, alloc, "model.encoder.encoders.1.downsample.bias", &.{2}, 2, &seed, 0.01);
    {
        const b = "model.encoder.encoders.1.encoder.layers.0.";
        try toyLin(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}self_attn_weights.in_proj.weight", .{b}), 272, 256, &seed);
        try toyAdd(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}self_attn_weights.linear_pos.weight", .{b}), &.{ 16, 48 }, 16 * 48, &seed, 0.05);
        try toyLin(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}self_attn1.in_proj.weight", .{b}), 48, 256, &seed);
        try toyLin(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}feed_forward2.in_proj.weight", .{b}), 768, 256, &seed);
        try toyAdd(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}conv_module1.depthwise_conv.chunkwise_conv.weight", .{b}), &.{ 256, 1, 15 }, 256 * 15, &seed, 0.05);
    }
    try toyLin(&entries, alloc, "model.ctc_output.1.weight", 1000, 256, &seed);
    const weights = try zstt.safetensors.writeSafetensorsForTest(alloc, entries.items);
    var table = zstt.safetensors.TensorTable.init(alloc);
    defer table.deinit();
    try zstt.safetensors.loadSafetensorsFile(alloc, weights, &table);
    const cfg = try zstt.engine.inferZipformerConfig(alloc, table);
    try std.testing.expectEqual(zstt.config_mod.Family.zipformer, cfg.family);
    try std.testing.expectEqual(@as(u32, 2), cfg.zipformer.num_stacks);
    try std.testing.expectEqual(@as(u32, 192), cfg.zipformer.encoder_dim[0]);
    try std.testing.expectEqual(@as(u32, 256), cfg.zipformer.encoder_dim[1]);
    try std.testing.expectEqual(@as(u32, 2), cfg.zipformer.num_layers[0]);
    try std.testing.expectEqual(@as(u32, 1), cfg.zipformer.num_layers[1]);
    try std.testing.expectEqual(@as(u32, 1), cfg.zipformer.downsampling_factor[0]);
    try std.testing.expectEqual(@as(u32, 2), cfg.zipformer.downsampling_factor[1]);
    try std.testing.expectEqual(@as(u32, 4), cfg.zipformer.num_heads[0]);
    try std.testing.expectEqual(@as(u32, 4), cfg.zipformer.num_heads[1]);
    try std.testing.expectEqual(@as(u32, 512), cfg.zipformer.ff_dim[0]);
    try std.testing.expectEqual(@as(u32, 768), cfg.zipformer.ff_dim[1]);
    try std.testing.expectEqual(@as(u32, 31), cfg.zipformer.cnn_kernel[0]);
    try std.testing.expectEqual(@as(u32, 15), cfg.zipformer.cnn_kernel[1]);
    try std.testing.expectEqual(@as(u32, 32), cfg.zipformer.query_head_dim);
    try std.testing.expectEqual(@as(u32, 4), cfg.zipformer.pos_head_dim);
    try std.testing.expectEqual(@as(u32, 12), cfg.zipformer.value_head_dim);
    try std.testing.expectEqual(@as(u32, 48), cfg.zipformer.pos_dim);
    // chunk_frames=0 is the dynamic-full sentinel (whole sequence one chunk).
    try std.testing.expectEqual(@as(u32, 0), cfg.zipformer.chunk_frames);
    try std.testing.expectEqual(@as(u32, 256), cfg.zipformer.left_context_frames);
    try std.testing.expectEqual(@as(u32, 1000), cfg.zipformer.vocab_size);
    try std.testing.expect(cfg.zipformer.is_ctc);
    try std.testing.expect(!cfg.zipformer.use_model_avg);
    try std.testing.expect(cfg.zipformer.use_whisper_features);
}

test "c abi from memory" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const toy = try buildToyWhisper(alloc);
    var eng: ?*zstt.engine.CEngine = null;
    const rc = zstt.engine.cCreateFromMemory(
        toy.config.ptr,
        toy.config.len,
        toy.weights.ptr,
        toy.weights.len,
        toy.tokenizer.ptr,
        toy.tokenizer.len,
        &eng,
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

fn appendPbVarint(out: *std.ArrayList(u8), alloc: std.mem.Allocator, value: u64) !void {
    var v = value;
    while (v >= 0x80) {
        try out.append(alloc, @as(u8, @intCast(v & 0x7f)) | 0x80);
        v >>= 7;
    }
    try out.append(alloc, @intCast(v));
}

fn appendPbLen(out: *std.ArrayList(u8), alloc: std.mem.Allocator, field: u32, payload: []const u8) !void {
    try appendPbVarint(out, alloc, (@as(u64, field) << 3) | 2);
    try appendPbVarint(out, alloc, payload.len);
    try out.appendSlice(alloc, payload);
}

fn buildTinyOnnxWithRawInit(alloc: std.mem.Allocator) ![]u8 {
    const raw = try alloc.alloc(u8, 32 * 128 * 4);
    for (raw, 0..) |*b, i| b.* = @intCast(i % 251);

    var tensor: std.ArrayList(u8) = .empty;
    // TensorProto dims=[32,128], data_type=f32, name="w", raw_data=raw.
    try appendPbVarint(&tensor, alloc, (1 << 3) | 0);
    try appendPbVarint(&tensor, alloc, 32);
    try appendPbVarint(&tensor, alloc, (1 << 3) | 0);
    try appendPbVarint(&tensor, alloc, 128);
    try appendPbVarint(&tensor, alloc, (2 << 3) | 0);
    try appendPbVarint(&tensor, alloc, 1);
    try appendPbLen(&tensor, alloc, 8, "w");
    try appendPbLen(&tensor, alloc, 9, raw);

    var graph: std.ArrayList(u8) = .empty;
    try appendPbLen(&graph, alloc, 5, tensor.items);
    var model: std.ArrayList(u8) = .empty;
    try appendPbLen(&model, alloc, 7, graph.items);
    return model.toOwnedSlice(alloc);
}

test "zpack toy model conversion, strict parse and transcription" {
    if (comptime @import("builtin").os.tag == .freestanding) return;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const toy = try buildToyWhisper(alloc);

    var threaded: std.Io.Threaded = .init(std.testing.allocator, .{});
    defer threaded.deinit();
    const io = threaded.io();
    const dir = ".zig-cache/zstt-zpack-toy-model";
    const out_path = ".zig-cache/zstt-zpack-toy.zpack";
    std.Io.Dir.cwd().createDirPath(io, dir) catch {};
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = dir ++ "/config.json", .data = toy.config });
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = dir ++ "/model.safetensors", .data = toy.weights });
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = dir ++ "/tokenizer.json", .data = toy.tokenizer });

    try zstt.engine.packPathWithOptions(io, alloc, dir, out_path, .{
        .mode = .q4_0,
        .keep_q8 = &.{"*.fc2.weight"},
        .keep_f32 = &.{"model.encoder.layers.*.fc2.weight"},
    });
    var eng = try zstt.engine.loadFromPath(io, alloc, out_path, .{ .threads = 1, .max_new_tokens = 8 });
    const samples = try sineSamples(alloc);
    _ = try zstt.engine.transcribe(&eng, samples, 16000, "auto");

    const packed_bytes = try zstt.platform.readFileAlloc(io, alloc, out_path);
    var table = zstt.safetensors.TensorTable.init(alloc);
    defer table.deinit();
    const parsed = try zstt.zpack.parseIntoTable(alloc, packed_bytes, &table);
    try std.testing.expect(zstt.zpack.verifyPayloads(&parsed));
    try std.testing.expect(parsed.blob("config.json") != null);
    try std.testing.expect(parsed.blob("tokenizer.json") != null);
    const enc_fc2 = table.get("model.encoder.layers.0.fc2.weight") orelse return error.MissingTensor;
    const dec_fc2 = table.get("model.decoder.layers.0.fc2.weight") orelse return error.MissingTensor;
    try std.testing.expectEqual(zstt.dtype.DType.f32, enc_fc2.dtype);
    try std.testing.expectEqual(zstt.dtype.DType.q8_0, dec_fc2.dtype);

    const bad_magic = try alloc.dupe(u8, packed_bytes);
    bad_magic[0] ^= 1;
    var bad_table = zstt.safetensors.TensorTable.init(alloc);
    defer bad_table.deinit();
    try std.testing.expectError(error.InvalidHeader, zstt.zpack.parseIntoTable(alloc, bad_magic, &bad_table));

    var trunc_table = zstt.safetensors.TensorTable.init(alloc);
    defer trunc_table.deinit();
    try std.testing.expectError(error.InvalidHeader, zstt.zpack.parseIntoTable(alloc, packed_bytes[0 .. packed_bytes.len - 1], &trunc_table));
}

test "zpack converts synthetic X-ASR ONNX external initializers" {
    if (comptime @import("builtin").os.tag == .freestanding) return;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var threaded: std.Io.Threaded = .init(std.testing.allocator, .{});
    defer threaded.deinit();
    const io = threaded.io();

    const dir = ".zig-cache/zstt-xasr-synth-model";
    const out_path = ".zig-cache/zstt-xasr-synth.zpack";
    std.Io.Dir.cwd().createDirPath(io, dir) catch {};
    const onnx_bytes = try buildTinyOnnxWithRawInit(alloc);
    for ([_][]const u8{ "encoder.onnx", "decoder.onnx", "joiner.onnx" }) |name| {
        const path = try std.fmt.allocPrint(alloc, "{s}/{s}", .{ dir, name });
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = onnx_bytes });
    }
    const cfg =
        \\{"model_type":"x-asr-zipformer-transducer","decode_chunk_len":16,"left_context_frames":96,"vocab_size":3,"blank_id":0,"context_size":2}
    ;
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = dir ++ "/config.json", .data = cfg });
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = dir ++ "/tokens.txt", .data = "<blk> 0\na 1\nb 2\n" });

    try zstt.engine.packPath(io, alloc, dir, out_path, .q4_0);
    const packed_bytes = try zstt.platform.readFileAlloc(io, alloc, out_path);
    var table = zstt.safetensors.TensorTable.init(alloc);
    const parsed = try zstt.zpack.parseIntoTable(alloc, packed_bytes, &table);
    try std.testing.expect(zstt.zpack.verifyPayloads(&parsed));

    const view = table.get("xasr/encoder/w") orelse return error.MissingTensor;
    try std.testing.expectEqual(zstt.dtype.DType.q4_0, view.dtype);
    try std.testing.expectEqual(@as(usize, 32), view.shape[0]);
    try std.testing.expectEqual(@as(usize, 128), view.shape[1]);
    const slim_enc = parsed.blob("encoder.onnx") orelse return error.InvalidHeader;
    const slim_graph = try zstt.onnx.parse(alloc, slim_enc);
    try std.testing.expectEqual(@as(usize, 1), slim_graph.initializers.len);
    try std.testing.expect(slim_graph.initializers[0].raw == null);
    try std.testing.expectEqualStrings("w", slim_graph.initializers[0].name);
}

test "zpack converts X-ASR ONNX graphs with external initializers" {
    if (comptime @import("builtin").os.tag == .freestanding) return;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const dir = std.testing.environ.getAlloc(alloc, "ZSTT_ONNX_DIR") catch "/private/var/folders/18/56mh_8j53vj704f_cfjpwcvw0000gn/T/opencode/models/x-asr/onnx";

    var threaded: std.Io.Threaded = .init(std.testing.allocator, .{});
    defer threaded.deinit();
    const io = threaded.io();
    const enc_path = try std.fmt.allocPrint(alloc, "{s}/encoder-160ms.onnx", .{dir});
    var probe = zstt.platform.mapFile(io, alloc, enc_path) catch return;
    probe.deinit(alloc);

    const out_path = ".zig-cache/zstt-xasr-test.zpack";
    try zstt.engine.packPath(io, alloc, dir, out_path, .q4_0);

    const packed_bytes = try zstt.platform.readFileAlloc(io, alloc, out_path);
    var table = zstt.safetensors.TensorTable.init(alloc);
    const parsed = try zstt.zpack.parseIntoTable(alloc, packed_bytes, &table);
    try std.testing.expect(zstt.zpack.verifyPayloads(&parsed));
    const slim_enc = parsed.blob("encoder-160ms.onnx") orelse return error.InvalidHeader;
    const slim_graph = try zstt.onnx.parse(alloc, slim_enc);
    var missing_raw: usize = 0;
    for (slim_graph.initializers) |tp| {
        if (tp.raw == null) missing_raw += 1;
    }
    try std.testing.expect(missing_raw > 100);
    var external_count: usize = 0;
    var it = table.map.keyIterator();
    while (it.next()) |key| {
        if (std.mem.startsWith(u8, key.*, "xasr/encoder/")) external_count += 1;
    }
    try std.testing.expect(external_count >= missing_raw);

    // The complete artifact still parses as an executable X-ASR engine: the
    // slim graph blobs, config and external tensor table all bind at load time.
    _ = try zstt.engine.loadFromPath(io, alloc, out_path, .{ .threads = 1 });
}

// ---------------------------------------------------------------------------
// Toy Parakeet-TDT / OmniASR-CTC / Moonshine / Zipformer: tiny synthetic
// weights, no files. Each test checks load, decode determinism across thread
// counts, valid UTF-8 output and a MissingTensor error on a dropped tensor.
// ---------------------------------------------------------------------------

fn buildToyParakeet(alloc: std.mem.Allocator, drop: ?[]const u8) !ToyBundle {
    var entries: std.ArrayList(zstt.safetensors.TestEntry) = .empty;
    defer entries.deinit(alloc);
    var seed: u32 = 5150;
    const d: usize = 32;
    const ff: usize = 64;
    const dh: usize = 16;
    const ch: usize = 8;
    const k: usize = 3;
    // Subsampling: n_mels 16 -> 8 -> 4 -> 2 freq bins; flat = ch * 2.
    try toyAdd(&entries, alloc, "encoder.subsampling.layers.0.weight", &.{ ch, 1, 3, 3 }, ch * 9, &seed, 0.05);
    try toyVec(&entries, alloc, "encoder.subsampling.layers.0.bias", ch, &seed, false);
    inline for (.{ 2, 5 }) |i| {
        try toyAdd(&entries, alloc, std.fmt.comptimePrint("encoder.subsampling.layers.{d}.weight", .{i}), &.{ ch, 1, 3, 3 }, ch * 9, &seed, 0.05);
        try toyVec(&entries, alloc, std.fmt.comptimePrint("encoder.subsampling.layers.{d}.bias", .{i}), ch, &seed, false);
    }
    inline for (.{ 3, 6 }) |i| {
        try toyAdd(&entries, alloc, std.fmt.comptimePrint("encoder.subsampling.layers.{d}.weight", .{i}), &.{ ch, ch, 1, 1 }, ch * ch, &seed, 0.05);
        try toyVec(&entries, alloc, std.fmt.comptimePrint("encoder.subsampling.layers.{d}.bias", .{i}), ch, &seed, false);
    }
    try toyLin(&entries, alloc, "encoder.subsampling.linear.weight", d, ch * 2, &seed);
    try toyVec(&entries, alloc, "encoder.subsampling.linear.bias", d, &seed, false);
    const p = "encoder.layers.0.";
    inline for (.{ "norm_feed_forward1", "norm_self_att", "norm_conv", "norm_feed_forward2", "norm_out" }) |nm| {
        try toyVec(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}{s}.weight", .{ p, nm }), d, &seed, true);
        try toyVec(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}{s}.bias", .{ p, nm }), d, &seed, false);
    }
    inline for (.{ "feed_forward1", "feed_forward2" }) |nm| {
        try toyLin(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}{s}.linear1.weight", .{ p, nm }), ff, d, &seed);
        try toyLin(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}{s}.linear2.weight", .{ p, nm }), d, ff, &seed);
    }
    inline for (.{ "q_proj", "k_proj", "v_proj", "o_proj", "relative_k_proj" }) |nm| {
        try toyLin(&entries, alloc, try std.fmt.allocPrint(alloc, "{s}self_attn.{s}.weight", .{ p, nm }), d, d, &seed);
    }
    try toyAdd(&entries, alloc, "encoder.layers.0.self_attn.bias_u", &.{ 2, 16 }, 32, &seed, 0.01);
    try toyAdd(&entries, alloc, "encoder.layers.0.self_attn.bias_v", &.{ 2, 16 }, 32, &seed, 0.01);
    try toyAdd(&entries, alloc, "encoder.layers.0.conv.pointwise_conv1.weight", &.{ 2 * d, d, 1 }, 2 * d * d, &seed, 0.05);
    try toyAdd(&entries, alloc, "encoder.layers.0.conv.depthwise_conv.weight", &.{ d, 1, k }, d * k, &seed, 0.05);
    try toyAdd(&entries, alloc, "encoder.layers.0.conv.pointwise_conv2.weight", &.{ d, d, 1 }, d * d, &seed, 0.05);
    try toyVec(&entries, alloc, "encoder.layers.0.conv.norm.weight", d, &seed, true);
    try toyVec(&entries, alloc, "encoder.layers.0.conv.norm.bias", d, &seed, false);
    try toyVec(&entries, alloc, "encoder.layers.0.conv.norm.running_mean", d, &seed, false);
    try toyVec(&entries, alloc, "encoder.layers.0.conv.norm.running_var", d, &seed, true);
    try toyLin(&entries, alloc, "encoder_projector.weight", dh, d, &seed);
    try toyVec(&entries, alloc, "encoder_projector.bias", dh, &seed, false);
    try toyLin(&entries, alloc, "decoder.embedding.weight", 18, dh, &seed);
    try toyLin(&entries, alloc, "decoder.lstm.weight_ih_l0", 4 * dh, dh, &seed);
    try toyLin(&entries, alloc, "decoder.lstm.weight_hh_l0", 4 * dh, dh, &seed);
    try toyVec(&entries, alloc, "decoder.lstm.bias_ih_l0", 4 * dh, &seed, false);
    try toyVec(&entries, alloc, "decoder.lstm.bias_hh_l0", 4 * dh, &seed, false);
    try toyLin(&entries, alloc, "decoder.decoder_projector.weight", dh, dh, &seed);
    try toyVec(&entries, alloc, "decoder.decoder_projector.bias", dh, &seed, false);
    // Joint head: vocab (18, blank = 17) + 5 TDT durations.
    try toyLin(&entries, alloc, "joint.head.weight", 18 + 5, dh, &seed);
    try toyVec(&entries, alloc, "joint.head.bias", 18 + 5, &seed, false);
    return .{
        .config =
        \\{"model_type":"parakeet_tdt","vocab_size":18,"blank_token_id":17,"decoder_hidden_size":16,"num_decoder_layers":1,"durations":[0,1,2,3,4],"encoder_config":{"hidden_size":32,"num_hidden_layers":1,"num_attention_heads":2,"intermediate_size":64,"conv_kernel_size":3,"subsampling_conv_channels":8,"num_mel_bins":16}}
        ,
        .weights = try zstt.safetensors.writeSafetensorsForTest(alloc, try withoutTensor(alloc, entries.items, drop)),
        .tokenizer = try toyTokenizer(alloc, 5),
    };
}

fn buildToyOmniasr(alloc: std.mem.Allocator, drop: ?[]const u8) !ToyBundle {
    var entries: std.ArrayList(zstt.safetensors.TestEntry) = .empty;
    defer entries.deinit(alloc);
    var seed: u32 = 8086;
    const d: usize = 16;
    const ff: usize = 32;
    const vocab: usize = 261;
    const groups: usize = 2;
    const pk: usize = 4;
    // Two conv stages (kernel 8 stride 4, kernel 4 stride 2) of 8 channels.
    try toyAdd(&entries, alloc, "model.audio_tower.subsampling.conv_layers.0.conv.weight", &.{ 8, 1, 8 }, 64, &seed, 0.1);
    try toyVec(&entries, alloc, "model.audio_tower.subsampling.conv_layers.0.conv.bias", 8, &seed, false);
    try toyVec(&entries, alloc, "model.audio_tower.subsampling.conv_layers.0.layer_norm.weight", 8, &seed, true);
    try toyVec(&entries, alloc, "model.audio_tower.subsampling.conv_layers.0.layer_norm.bias", 8, &seed, false);
    try toyAdd(&entries, alloc, "model.audio_tower.subsampling.conv_layers.1.conv.weight", &.{ 8, 8, 4 }, 256, &seed, 0.05);
    try toyVec(&entries, alloc, "model.audio_tower.subsampling.conv_layers.1.conv.bias", 8, &seed, false);
    try toyVec(&entries, alloc, "model.audio_tower.subsampling.conv_layers.1.layer_norm.weight", 8, &seed, true);
    try toyVec(&entries, alloc, "model.audio_tower.subsampling.conv_layers.1.layer_norm.bias", 8, &seed, false);
    try toyVec(&entries, alloc, "model.audio_tower.subsampling.layer_norm.weight", 8, &seed, true);
    try toyVec(&entries, alloc, "model.audio_tower.subsampling.layer_norm.bias", 8, &seed, false);
    try toyLin(&entries, alloc, "model.audio_tower.subsampling.projection.weight", d, 8, &seed);
    try toyVec(&entries, alloc, "model.audio_tower.subsampling.projection.bias", d, &seed, false);
    try toyAdd(&entries, alloc, "model.audio_tower.encode_positions.conv.weight", &.{ d, d / groups, pk }, d * (d / groups) * pk, &seed, 0.02);
    try toyVec(&entries, alloc, "model.audio_tower.encode_positions.conv.bias", d, &seed, false);
    const lp = "model.audio_tower.layers.0.";
    try toyVec(&entries, alloc, lp ++ "layer_norm.weight", d, &seed, true);
    try toyVec(&entries, alloc, lp ++ "layer_norm.bias", d, &seed, false);
    try toyVec(&entries, alloc, lp ++ "final_layer_norm.weight", d, &seed, true);
    try toyVec(&entries, alloc, lp ++ "final_layer_norm.bias", d, &seed, false);
    inline for (.{ "q_proj", "k_proj", "v_proj", "out_proj" }) |nm| {
        try toyLin(&entries, alloc, lp ++ "attention." ++ nm ++ ".weight", d, d, &seed);
        try toyVec(&entries, alloc, lp ++ "attention." ++ nm ++ ".bias", d, &seed, false);
    }
    try toyLin(&entries, alloc, lp ++ "feed_forward.intermediate_dense.weight", ff, d, &seed);
    try toyVec(&entries, alloc, lp ++ "feed_forward.intermediate_dense.bias", ff, &seed, false);
    try toyLin(&entries, alloc, lp ++ "feed_forward.output_dense.weight", d, ff, &seed);
    try toyVec(&entries, alloc, lp ++ "feed_forward.output_dense.bias", d, &seed, false);
    try toyVec(&entries, alloc, "model.audio_tower.layer_norm.weight", d, &seed, true);
    try toyVec(&entries, alloc, "model.audio_tower.layer_norm.bias", d, &seed, false);
    try toyLin(&entries, alloc, "ctc_head.weight", vocab, d, &seed);
    try toyVec(&entries, alloc, "ctc_head.bias", vocab, &seed, false);
    return .{
        .config =
        \\{"model_type":"omniasr_ctc","vocab_size":261,"pad_token_id":1,"audio_config":{"hidden_size":16,"num_hidden_layers":1,"num_attention_heads":2,"intermediate_size":32,"num_conv_pos_embedding_groups":2,"num_conv_pos_embeddings":4,"conv_dim":[8,8],"conv_kernel":[8,4],"conv_stride":[4,2]}}
        ,
        .weights = try zstt.safetensors.writeSafetensorsForTest(alloc, try withoutTensor(alloc, entries.items, drop)),
        .tokenizer = try toyTokenizer(alloc, 5),
    };
}

test "toy parakeet loads, decodes deterministically and reports missing tensors" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const toy = try buildToyParakeet(alloc, null);
    const missing = try buildToyParakeet(alloc, "joint.head.weight");
    const eng = try zstt.engine.loadFromMemory(alloc, toy.config, toy.weights, toy.tokenizer, .{ .threads = 1 });
    try std.testing.expect(eng.parakeet_model != null);
    try std.testing.expectEqual(@as(usize, 1), eng.parakeet_model.?.layers.len);
    try std.testing.expectEqual(@as(u32, 18), eng.config.parakeet.vocab_size);
    try expectToyModelBehaves(toy, missing, "en");
}

test "toy omniasr loads, decodes deterministically and reports missing tensors" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const toy = try buildToyOmniasr(alloc, null);
    const missing = try buildToyOmniasr(alloc, "ctc_head.weight");
    var eng = try zstt.engine.loadFromMemory(alloc, toy.config, toy.weights, toy.tokenizer, .{ .threads = 1 });
    try std.testing.expect(eng.omniasr_model != null);
    try std.testing.expectEqual(@as(usize, 2), eng.omniasr_model.?.convs.len);
    // Direct forward + CTC decode: every id is in-vocab, never blank, and no
    // adjacent repeats survive the CTC collapse.
    const samples = try sineSamples(alloc);
    const ids = try zstt.omniasr_transcribe(&eng.omniasr_model.?, alloc, samples, 1);
    var prev: u32 = std.math.maxInt(u32);
    for (ids) |id| {
        try std.testing.expect(id < 261 and id != 1);
        try std.testing.expect(id != prev);
        prev = id;
    }
    try expectToyModelBehaves(toy, missing, "auto");
}

test "toy moonshine loads, decodes deterministically and reports missing tensors" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const toy = try buildToyMoonshine(alloc);
    const missing = try buildToyMoonshineDrop(alloc, "model.decoder.embed_tokens.weight");
    const eng = try zstt.engine.loadFromMemory(alloc, toy.config, toy.weights, toy.tokenizer, .{ .threads = 1 });
    try std.testing.expect(eng.moonshine_model != null);
    try expectToyModelBehaves(toy, missing, "auto");
}

test "toy zipformer loads, decodes deterministically and reports missing tensors" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const toy = try buildToyZipformer(alloc);
    const missing = try buildToyZipformerDrop(alloc, "model.encoder_embed.out.weight");
    const eng = try zstt.engine.loadFromMemory(alloc, toy.config, toy.weights, toy.tokenizer, .{ .threads = 1 });
    try std.testing.expect(eng.zipformer_model != null);
    try expectToyModelBehaves(toy, missing, "auto");
}
