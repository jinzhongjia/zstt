//! 最小 JSON 解析器（纯 Zig、零分配风格可控）：值以 Arena 中的切片树表示，
//! 字符串不做转义处理、保留源码切片，`decodeString` 按需解码。
//! 深度与长度上限防畸形输入；任何错误都返回 error，不 panic。
const std = @import("std");

pub const ParseError = error{ InvalidJson, OutOfMemory };

pub const Value = union(enum) {
    null,
    boolean: bool,
    int: i64,
    float: f64,
    string: []const u8,
    array: []Value,
    object: []Field,

    pub const Field = struct { key: []const u8, value: Value };

    pub fn get(self: Value, key: []const u8) ?*const Value {
        if (self != .object) return null;
        for (self.object) |*f| {
            if (std.mem.eql(u8, decodeKey(f.key), key)) return &f.value;
        }
        return null;
    }
    fn decodeKey(raw: []const u8) []const u8 {
        // 键通常无转义；含转义时做字面比较兜底（配置键均为 ASCII 无转义）。
        return raw;
    }
    pub fn asInt(self: Value) ?i64 {
        return switch (self) {
            .int => |v| v,
            .float => |v| if (v == @floor(v) and v >= -9.0e18 and v <= 9.0e18) @intFromFloat(v) else null,
            else => null,
        };
    }
    pub fn asFloat(self: Value) ?f64 {
        return switch (self) {
            .int => |v| @floatFromInt(v),
            .float => |v| v,
            else => null,
        };
    }
    pub fn asBool(self: Value) ?bool {
        return if (self == .boolean) self.boolean else null;
    }
    pub fn asString(self: Value) ?[]const u8 {
        return if (self == .string) self.string else null;
    }
};

pub const max_depth = 64;

/// 解析完整 JSON 文档（允许首尾空白）。字符串为源码切片（可能含转义序列）。
pub fn parse(alloc: std.mem.Allocator, src: []const u8) ParseError!Value {
    var p = Parser{ .src = src, .alloc = alloc };
    p.skipWs();
    const v = try p.parseValue(0);
    p.skipWs();
    if (p.pos != p.src.len) return error.InvalidJson;
    return v;
}

/// 解码 JSON 字符串内容（raw 为引号内切片）。无转义时零拷贝返回。
pub fn decodeString(alloc: std.mem.Allocator, raw: []const u8) ParseError![]const u8 {
    if (std.mem.indexOfScalar(u8, raw, '\\') == null) return raw;
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(alloc);
    var i: usize = 0;
    while (i < raw.len) {
        const c = raw[i];
        if (c != '\\') {
            try out.append(alloc, c);
            i += 1;
            continue;
        }
        i += 1;
        if (i >= raw.len) return error.InvalidJson;
        switch (raw[i]) {
            '"' => try out.append(alloc, '"'),
            '\\' => try out.append(alloc, '\\'),
            '/' => try out.append(alloc, '/'),
            'b' => try out.append(alloc, 0x08),
            'f' => try out.append(alloc, 0x0C),
            'n' => try out.append(alloc, '\n'),
            'r' => try out.append(alloc, '\r'),
            't' => try out.append(alloc, '\t'),
            'u' => {
                if (i + 4 >= raw.len + 1) return error.InvalidJson;
                const cp = try parseHex4(raw[i + 1 ..][0..4]);
                i += 4;
                var cpt: u32 = cp;
                if (cp >= 0xD800 and cp <= 0xDBFF) {
                    // 高代理：尝试读 \uXXXX 低代理
                    if (i + 6 < raw.len and raw[i + 1] == '\\' and raw[i + 2] == 'u') {
                        const lo = parseHex4(raw[i + 3 ..][0..4]) catch return error.InvalidJson;
                        if (lo >= 0xDC00 and lo <= 0xDFFF) {
                            cpt = 0x10000 + ((@as(u32, cp) - 0xD800) << 10) + (@as(u32, lo) - 0xDC00);
                            i += 6;
                        } else {
                            cpt = 0xFFFD;
                        }
                    } else cpt = 0xFFFD;
                } else if (cp >= 0xDC00 and cp <= 0xDFFF) {
                    cpt = 0xFFFD;
                }
                var buf: [4]u8 = undefined;
                const n = std.unicode.utf8Encode(@intCast(cpt), &buf) catch return error.InvalidJson;
                try out.appendSlice(alloc, buf[0..n]);
            },
            else => return error.InvalidJson,
        }
        i += 1;
    }
    return out.toOwnedSlice(alloc);
}

fn parseHex4(s: []const u8) ParseError!u16 {
    if (s.len != 4) return error.InvalidJson;
    var v: u16 = 0;
    for (s) |c| {
        const d: u16 = switch (c) {
            '0'...'9' => c - '0',
            'a'...'f' => c - 'a' + 10,
            'A'...'F' => c - 'A' + 10,
            else => return error.InvalidJson,
        };
        v = (v << 4) | d;
    }
    return v;
}

const Parser = struct {
    src: []const u8,
    pos: usize = 0,
    alloc: std.mem.Allocator,

    fn skipWs(self: *Parser) void {
        while (self.pos < self.src.len) {
            switch (self.src[self.pos]) {
                ' ', '\t', '\n', '\r' => self.pos += 1,
                else => return,
            }
        }
    }
    fn peek(self: *Parser) ParseError!u8 {
        if (self.pos >= self.src.len) return error.InvalidJson;
        return self.src[self.pos];
    }
    fn expect(self: *Parser, lit: []const u8) ParseError!void {
        if (self.pos + lit.len > self.src.len) return error.InvalidJson;
        if (!std.mem.eql(u8, self.src[self.pos..][0..lit.len], lit)) return error.InvalidJson;
        self.pos += lit.len;
    }
    fn parseValue(self: *Parser, depth: usize) ParseError!Value {
        if (depth > max_depth) return error.InvalidJson;
        self.skipWs();
        const c = try self.peek();
        return switch (c) {
            '{' => self.parseObject(depth),
            '[' => self.parseArray(depth),
            '"' => .{ .string = try self.parseStringRaw() },
            't' => blk: {
                try self.expect("true");
                break :blk .{ .boolean = true };
            },
            'f' => blk: {
                try self.expect("false");
                break :blk .{ .boolean = false };
            },
            'n' => blk: {
                try self.expect("null");
                break :blk .{ .null = {} };
            },
            '-', '0'...'9' => self.parseNumber(),
            else => error.InvalidJson,
        };
    }
    fn parseObject(self: *Parser, depth: usize) ParseError!Value {
        self.pos += 1; // {
        var fields: std.ArrayList(Value.Field) = .empty;
        errdefer fields.deinit(self.alloc);
        self.skipWs();
        if (try self.peek() == '}') {
            self.pos += 1;
            return .{ .object = try fields.toOwnedSlice(self.alloc) };
        }
        while (true) {
            self.skipWs();
            if (try self.peek() != '"') return error.InvalidJson;
            const key = try self.parseStringRaw();
            self.skipWs();
            if (try self.peek() != ':') return error.InvalidJson;
            self.pos += 1;
            const v = try self.parseValue(depth + 1);
            try fields.append(self.alloc, .{ .key = key, .value = v });
            self.skipWs();
            const c = try self.peek();
            if (c == '}') {
                self.pos += 1;
                break;
            }
            if (c != ',') return error.InvalidJson;
            self.pos += 1;
        }
        return .{ .object = try fields.toOwnedSlice(self.alloc) };
    }
    fn parseArray(self: *Parser, depth: usize) ParseError!Value {
        self.pos += 1; // [
        var items: std.ArrayList(Value) = .empty;
        errdefer items.deinit(self.alloc);
        self.skipWs();
        if (try self.peek() == ']') {
            self.pos += 1;
            return .{ .array = try items.toOwnedSlice(self.alloc) };
        }
        while (true) {
            const v = try self.parseValue(depth + 1);
            try items.append(self.alloc, v);
            self.skipWs();
            const c = try self.peek();
            if (c == ']') {
                self.pos += 1;
                break;
            }
            if (c != ',') return error.InvalidJson;
            self.pos += 1;
        }
        return .{ .array = try items.toOwnedSlice(self.alloc) };
    }
    fn parseStringRaw(self: *Parser) ParseError![]const u8 {
        // 调用方已确认当前是 '"'
        self.pos += 1;
        const start = self.pos;
        while (self.pos < self.src.len) {
            const c = self.src[self.pos];
            if (c == '\\') {
                self.pos += 2;
                continue;
            }
            if (c == '"') {
                const s = self.src[start..self.pos];
                self.pos += 1;
                return s;
            }
            if (c < 0x20) return error.InvalidJson;
            self.pos += 1;
        }
        return error.InvalidJson;
    }
    fn parseNumber(self: *Parser) ParseError!Value {
        const start = self.pos;
        if (self.src[self.pos] == '-') self.pos += 1;
        if (self.pos >= self.src.len) return error.InvalidJson;
        // int part
        if (self.src[self.pos] == '0') {
            self.pos += 1;
        } else if (self.src[self.pos] >= '1' and self.src[self.pos] <= '9') {
            while (self.pos < self.src.len and std.ascii.isDigit(self.src[self.pos])) self.pos += 1;
        } else return error.InvalidJson;
        var is_float = false;
        if (self.pos < self.src.len and self.src[self.pos] == '.') {
            is_float = true;
            self.pos += 1;
            if (self.pos >= self.src.len or !std.ascii.isDigit(self.src[self.pos])) return error.InvalidJson;
            while (self.pos < self.src.len and std.ascii.isDigit(self.src[self.pos])) self.pos += 1;
        }
        if (self.pos < self.src.len and (self.src[self.pos] == 'e' or self.src[self.pos] == 'E')) {
            is_float = true;
            self.pos += 1;
            if (self.pos < self.src.len and (self.src[self.pos] == '+' or self.src[self.pos] == '-')) self.pos += 1;
            if (self.pos >= self.src.len or !std.ascii.isDigit(self.src[self.pos])) return error.InvalidJson;
            while (self.pos < self.src.len and std.ascii.isDigit(self.src[self.pos])) self.pos += 1;
        }
        const text = self.src[start..self.pos];
        if (!is_float) {
            const v = std.fmt.parseInt(i64, text, 10) catch {
                const f = std.fmt.parseFloat(f64, text) catch return error.InvalidJson;
                return .{ .float = f };
            };
            return .{ .int = v };
        }
        const f = std.fmt.parseFloat(f64, text) catch return error.InvalidJson;
        return .{ .float = f };
    }
};

test "json basics" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const v = try parse(a, "{\"a\": 42, \"b\": [1, 2.5, true, null], \"c\": \"x\\u0041y\"}");
    try std.testing.expectEqual(@as(i64, 42), v.get("a").?.asInt().?);
    try std.testing.expectEqual(@as(f64, 2.5), v.get("b").?.array[1].asFloat().?);
    const s = try decodeString(a, v.get("c").?.string);
    try std.testing.expectEqualStrings("xAy", s);
    try std.testing.expectError(error.InvalidJson, parse(a, "{\"a\":}"));
    try std.testing.expectError(error.InvalidJson, parse(a, "[1,2"));
}
