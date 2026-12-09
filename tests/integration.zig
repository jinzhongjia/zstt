//! 端到端集成测试：合成玩具 Whisper 权重（标准 safetensors + config + tokenizer.json）
//! 走完整 engine.loadFromMemory → 前端 → 前向 → 解码 路径；畸形字节变异不崩溃；
//! 线程确定性；C ABI 内存路径冒烟。真实大权重不入仓（见 docs/DESIGN.md）。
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
            // shape 必须复制（调用方常传本地数组切片，存条目会悬垂）。
            const shape_copy = try a.dupe(usize, shape);
            try list.append(a, .{ .name = name, .shape = shape_copy, .data = data });
        }
    }.f;
    const ones = struct {
        fn f(list: *std.ArrayList(zstt.safetensors.TestEntry), a: std.mem.Allocator, name: []const u8, n: usize, seedp: *u32) !void {
            const data = try a.alloc(f32, n);
            for (data) |*v| v.* = 1.0 + lcg(seedp) * 0.01;
            try list.append(a, .{ .name = name, .shape = &.{n}, .data = data });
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
    // encoder layer 0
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
    // decoder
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

    // tokenizer.json：字节 token id = 字节值（0..255），特殊 token 256..260。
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
    // 文本可为空或任意已解码字节序列；关键断言：无错误、结果确定。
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
    // 版本常量与头文件约定一致
    try std.testing.expectEqualStrings("0.1.0", zstt.version);
}
