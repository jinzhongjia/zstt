const std = @import("std");
const builtin = @import("builtin");
const json = @import("../loader/json.zig");
const dt = @import("../loader/dtype.zig");
const unicode_tables = @import("unicode_tables.zig");
const unicode_nfc = @import("unicode_nfc.zig");

pub const LoadError = dt.LoadError;

fn decStr(alloc: std.mem.Allocator, raw: []const u8) LoadError![]const u8 {
    return json.decodeString(alloc, raw) catch |e| switch (e) {
        error.InvalidJson => return error.InvalidHeader,
        error.OutOfMemory => return error.OutOfMemory,
    };
}

const SpecialMatch = struct { id: u32, len: usize };

pub const Tokenizer = struct {
    alloc: std.mem.Allocator,
    vocab: std.StringHashMap(u32),
    tokens_by_id: []?[]const u8,
    specials: std.StringHashMap(u32),
    merges: std.StringHashMap(u32),
    byte_encoder: [256][]const u8,
    byte_decoder: std.AutoHashMap(u21, u8),
    byte_level: bool = false,
    sentencepiece: bool = false,
    byte_bpe: bool = false,
    normalize_nfc: bool = false,

    pub fn deinit(self: *Tokenizer) void {
        self.vocab.deinit();
        self.specials.deinit();
        self.merges.deinit();
        self.byte_decoder.deinit();
    }

    pub fn vocabSize(self: Tokenizer) usize {
        return self.tokens_by_id.len;
    }

    pub fn findSpecial(self: Tokenizer, name: []const u8) LoadError!u32 {
        if (self.specials.get(name)) |id| return id;
        if (self.vocab.get(name)) |id| return id;
        return error.MissingSpecialToken;
    }
    pub fn findSpecialOpt(self: Tokenizer, name: []const u8) ?u32 {
        return self.specials.get(name) orelse self.vocab.get(name);
    }
    pub fn isSpecial(self: Tokenizer, id: u32) bool {
        if (id >= self.tokens_by_id.len) return false;
        const t = self.tokens_by_id[id] orelse return false;
        return self.specials.contains(t);
    }
    fn tokenOf(self: Tokenizer, id: u32) ?[]const u8 {
        if (id >= self.tokens_by_id.len) return null;
        return self.tokens_by_id[id];
    }

    pub fn encode(self: *Tokenizer, text: []const u8) LoadError![]const u32 {
        var input = text;
        var normalized: ?[]u8 = null;
        if (self.normalize_nfc) {
            normalized = unicode_nfc.normalizeNfc(self.alloc, text) catch return error.OutOfMemory;
            input = normalized.?;
        }
        defer if (normalized) |buf| self.alloc.free(buf);
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(self.alloc);
        var pos: usize = 0;
        var plain_start: usize = 0;
        while (pos < input.len) {
            if (self.matchSpecialAt(input, pos)) |special| {
                if (plain_start < pos) {
                    const ids = try self.encodePlain(input[plain_start..pos]);
                    defer self.alloc.free(ids);
                    try out.appendSlice(self.alloc, ids);
                }
                out.append(self.alloc, special.id) catch return error.OutOfMemory;
                pos += special.len;
                plain_start = pos;
            } else {
                pos += @min(utf8Len(input[pos]), input.len - pos);
            }
        }
        if (plain_start < input.len) {
            const ids = try self.encodePlain(input[plain_start..]);
            defer self.alloc.free(ids);
            try out.appendSlice(self.alloc, ids);
        }
        return out.toOwnedSlice(self.alloc) catch return error.OutOfMemory;
    }

    fn matchSpecialAt(self: *Tokenizer, text: []const u8, pos: usize) ?SpecialMatch {
        var best: ?SpecialMatch = null;
        var it = self.specials.iterator();
        while (it.next()) |entry| {
            const token = entry.key_ptr.*;
            if (token.len == 0 or pos + token.len > text.len) continue;
            if (!std.mem.eql(u8, text[pos..][0..token.len], token)) continue;
            if (best == null or token.len > best.?.len) best = .{ .id = entry.value_ptr.*, .len = token.len };
        }
        return best;
    }

    fn encodePlain(self: *Tokenizer, text: []const u8) LoadError![]const u32 {
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(self.alloc);
        const chunks = try pretokenize(self.alloc, text);
        defer {
            for (chunks) |c| self.alloc.free(c);
            self.alloc.free(chunks);
        }
        for (chunks) |chunk| {
            const ids = try self.encodeChunk(chunk);
            defer self.alloc.free(ids);
            try out.appendSlice(self.alloc, ids);
        }
        return out.toOwnedSlice(self.alloc) catch return error.OutOfMemory;
    }

    /// Greedy longest-match tokenization over the vocabulary. Used for
    /// hotwords and for token tables without merge rules (tokens.txt).
    pub fn encodeGreedy(self: *Tokenizer, text: []const u8) LoadError![]const u32 {
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(self.alloc);
        var pos: usize = 0;
        while (pos < text.len) {
            var best_len: usize = 0;
            var best_id: ?u32 = null;
            for (self.tokens_by_id, 0..) |maybe_tok, id| {
                const tok = maybe_tok orelse continue;
                if (tok.len == 0) continue;
                if (tok[0] == '<' and tok[tok.len - 1] == '>') continue;
                var cand: []const u8 = tok;
                if (std.mem.startsWith(u8, tok, "\u{2581}")) {
                    const at_word_start = pos == 0 or text[pos - 1] == ' ';
                    if (!at_word_start) continue;
                    cand = tok[3..];
                }
                if (cand.len == 0 or cand.len > text.len - pos) continue;
                if (cand.len > best_len and std.mem.eql(u8, text[pos..][0..cand.len], cand)) {
                    best_len = cand.len;
                    best_id = @intCast(id);
                }
            }
            if (best_id) |id| {
                out.append(self.alloc, id) catch return error.OutOfMemory;
                pos += best_len;
            } else {
                pos += @min(utf8Len(text[pos]), text.len - pos);
            }
        }
        return out.toOwnedSlice(self.alloc) catch return error.OutOfMemory;
    }

    fn encodeChunk(self: *Tokenizer, chunk: []const u8) LoadError![]u32 {
        var mapped: std.ArrayList([]const u8) = .empty;
        defer mapped.deinit(self.alloc);
        var i: usize = 0;
        while (i < chunk.len) : (i += 1) {
            mapped.append(self.alloc, self.byte_encoder[chunk[i]]) catch return error.OutOfMemory;
        }
        if (mapped.items.len == 0) return self.alloc.alloc(u32, 0) catch return error.OutOfMemory;
        while (mapped.items.len > 1) {
            var best_rank: u32 = std.math.maxInt(u32);
            var best_idx: usize = 0;
            var found = false;
            for (0..mapped.items.len - 1) |j| {
                const key = try self.pairKey(mapped.items[j], mapped.items[j + 1]);
                defer self.alloc.free(key);
                if (self.merges.get(key)) |rank| {
                    if (rank < best_rank) {
                        best_rank = rank;
                        best_idx = j;
                        found = true;
                    }
                }
            }
            if (!found) break;
            const merged = try self.alloc.alloc(u8, mapped.items[best_idx].len + mapped.items[best_idx + 1].len);
            @memcpy(merged[0..mapped.items[best_idx].len], mapped.items[best_idx]);
            @memcpy(merged[mapped.items[best_idx].len..], mapped.items[best_idx + 1]);
            mapped.items[best_idx] = merged;
            const removed = mapped.orderedRemove(best_idx + 1);
            _ = removed;
        }
        var ids = self.alloc.alloc(u32, mapped.items.len) catch return error.OutOfMemory;
        errdefer self.alloc.free(ids);
        for (mapped.items, 0..) |tok, idx| {
            if (self.vocab.get(tok)) |id| {
                ids[idx] = id;
            } else {
                const char_ids = try self.encodeChunkChars(chunk);
                self.alloc.free(ids);
                return char_ids;
            }
        }
        return ids;
    }

    fn encodeChunkChars(self: *Tokenizer, chunk: []const u8) LoadError![]u32 {
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(self.alloc);
        for (chunk) |byte| {
            const tok = self.byte_encoder[byte];
            const id = self.vocab.get(tok) orelse return error.MissingSpecialToken;
            out.append(self.alloc, id) catch return error.OutOfMemory;
        }
        return out.toOwnedSlice(self.alloc) catch return error.OutOfMemory;
    }

    fn pairKey(self: *Tokenizer, a: []const u8, b: []const u8) LoadError![]u8 {
        const key = self.alloc.alloc(u8, a.len + 1 + b.len) catch return error.OutOfMemory;
        @memcpy(key[0..a.len], a);
        key[a.len] = 0;
        @memcpy(key[a.len + 1 ..], b);
        return key;
    }

    pub fn decode(self: *Tokenizer, ids: []const u32) LoadError![]u8 {
        if (self.byte_bpe) return self.decodeByteBpe(ids);
        if (self.sentencepiece) return self.decodeSentencePiece(ids);
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(self.alloc);
        for (ids) |id| {
            const tok = self.tokenOf(id) orelse return error.MissingSpecialToken;
            if (parseByteFallback(tok)) |byte| {
                out.append(self.alloc, byte) catch return error.OutOfMemory;
                continue;
            }
            if (self.specials.contains(tok)) {
                try out.appendSlice(self.alloc, tok);
                continue;
            }
            var rest = tok;
            while (rest.len > 0) {
                const decoded = std.unicode.utf8Decode(rest[0..@min(utf8Len(rest[0]), rest.len)]) catch {
                    out.append(self.alloc, rest[0]) catch return error.OutOfMemory;
                    rest = rest[1..];
                    continue;
                };
                const clen = @min(utf8Len(rest[0]), rest.len);
                if (!self.byte_level and decoded == 0x2581) {
                    // Metaspace-style vocab (e.g. Parakeet/Nemotron): U+2581 marks a space.
                    out.append(self.alloc, ' ') catch return error.OutOfMemory;
                    rest = rest[clen..];
                    continue;
                }
                const mapped_byte: ?u8 = if (self.byte_level) self.byte_decoder.get(decoded) else null;
                if (mapped_byte) |byte| {
                    out.append(self.alloc, byte) catch return error.OutOfMemory;
                } else {
                    out.appendSlice(self.alloc, rest[0..clen]) catch return error.OutOfMemory;
                }
                rest = rest[clen..];
            }
        }
        if (std.unicode.utf8ValidateSlice(out.items)) {
            return out.toOwnedSlice(self.alloc) catch return error.OutOfMemory;
        }
        defer out.deinit(self.alloc);
        return replaceInvalidUtf8(self.alloc, out.items) catch return error.OutOfMemory;
    }

    fn decodeSentencePiece(self: *Tokenizer, ids: []const u32) LoadError![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(self.alloc);
        for (ids) |id| {
            const tok = self.tokenOf(id) orelse return error.MissingSpecialToken;
            if (parseByteFallback(tok)) |byte| {
                out.append(self.alloc, byte) catch return error.OutOfMemory;
                continue;
            }
            var i: usize = 0;
            while (i < tok.len) {
                if (i + 2 < tok.len and tok[i] == 0xE2 and tok[i + 1] == 0x96 and tok[i + 2] == 0x81) {
                    out.append(self.alloc, ' ') catch return error.OutOfMemory;
                    i += 3;
                } else {
                    out.append(self.alloc, tok[i]) catch return error.OutOfMemory;
                    i += 1;
                }
            }
        }
        var items = out.items;
        if (items.len > 0 and items[0] == ' ') items = items[1..];
        if (std.unicode.utf8ValidateSlice(items)) {
            return self.alloc.dupe(u8, items) catch return error.OutOfMemory;
        }
        return replaceInvalidUtf8(self.alloc, items) catch return error.OutOfMemory;
    }

    fn decodeByteBpe(self: *Tokenizer, ids: []const u32) LoadError![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(self.alloc);
        for (ids) |id| {
            const tok = self.tokenOf(id) orelse return error.MissingSpecialToken;
            var i: usize = 0;
            while (i < tok.len) {
                const l = @min(utf8Len(tok[i]), tok.len - i);
                const cp = std.unicode.utf8Decode(tok[i..][0..l]) catch {
                    out.append(self.alloc, tok[i]) catch return error.OutOfMemory;
                    i += 1;
                    continue;
                };
                i += l;
                if (cp == 0x2581) {
                    if (out.items.len > 0) {
                        const last = out.items[out.items.len - 1];
                        if (last != ' ' and last >= 32 and last < 127) out.append(self.alloc, ' ') catch return error.OutOfMemory;
                    }
                } else if (cp == 0x2047) {
                    out.append(self.alloc, ' ') catch return error.OutOfMemory;
                } else if (cp < byte_bpe_map.len and byte_bpe_map[cp] != null) {
                    out.append(self.alloc, byte_bpe_map[cp].?) catch return error.OutOfMemory;
                } else if (cp >= 32 and cp < 127) {
                    out.append(self.alloc, @intCast(cp)) catch return error.OutOfMemory;
                }
            }
        }
        const items = out.items;
        if (std.unicode.utf8ValidateSlice(items)) {
            return self.alloc.dupe(u8, items) catch return error.OutOfMemory;
        }
        return replaceInvalidUtf8(self.alloc, items) catch return error.OutOfMemory;
    }
};

/// icefall byte_utils.BYTE_TO_BCHAR alphabet (index = byte value).
const byte_bpe_alphabet =
    "ĀāĂăĄąĆćĈĉĊċČčĎďĐđĒēĔĕĖėĘęĚěĜĝĞğ" ++
    " !\"#$%&'()*+,-./0123456789:;<=>?@" ++
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`" ++
    "abcdefghijklmnopqrstuvwxyz{|}~" ++
    "ĠġĢģĤĥĦħĨĩĪīĬĭĮįİıĴĵĶķĸĹĺĻļĽľŁłŃńŅņŇňŊŋŌōŎŏŐőŒœŔŕŖŗŘřŚśŜŝŞşŠšŢţŤťŦŧŨũŪūŬŭŮůŰűŲųŴŵŶŷŸŹźŻżŽžƀƁƂƃƄƅƆƇƈƉƊƋƌƍƎƏƐƑƒƓƔƕƖƗƘƙƚƛƜƝƞƟƠơƢƣƤƥƦ";

const byte_bpe_map: [0x200]?u8 = blk: {
    @setEvalBranchQuota(20000);
    var map: [0x200]?u8 = @splat(null);
    var b: usize = 0;
    var i: usize = 0;
    while (i < byte_bpe_alphabet.len) : (b += 1) {
        const l = utf8Len(byte_bpe_alphabet[i]);
        const cp = std.unicode.utf8Decode(byte_bpe_alphabet[i..][0..l]) catch unreachable;
        map[cp] = @intCast(b);
        i += l;
    }
    break :blk map;
};

/// Matches sherpa-onnx SymbolTable::IsByteBPE for one token string.
pub fn isByteBpeToken(t: []const u8) bool {
    var s = t;
    while (std.mem.startsWith(u8, s, "\u{2581}")) s = s[3..];
    for (s) |b| if (b > 0xC6) return false;
    return true;
}

/// Matches Nemotron/Parakeet language-tag tokens such as `<en-US>`, `<zh-CN>`.
pub fn isLangTagToken(t: []const u8) bool {
    if (t.len < 6 or t[0] != '<' or t[t.len - 1] != '>') return false;
    const dash = std.mem.indexOfScalar(u8, t, '-') orelse return false;
    if (dash < 3 or dash > 4) return false;
    for (t[1..dash]) |c| {
        if (c < 'a' or c > 'z') return false;
    }
    const region = t[dash + 1 .. t.len - 1];
    if (region.len != 2) return false;
    for (region) |c| {
        if (c < 'A' or c > 'Z') return false;
    }
    return true;
}

pub fn replaceInvalidUtf8(alloc: std.mem.Allocator, bytes: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(alloc);
    var i: usize = 0;
    while (i < bytes.len) {
        const n = std.unicode.utf8ByteSequenceLength(bytes[i]) catch 0;
        if (n != 0 and i + n <= bytes.len) {
            if (std.unicode.utf8Decode(bytes[i..][0..n])) |_| {
                try out.appendSlice(alloc, bytes[i..][0..n]);
                i += n;
                continue;
            } else |_| {}
        }
        try out.appendSlice(alloc, "\u{FFFD}");
        i += 1;
    }
    return out.toOwnedSlice(alloc);
}

test "replaceInvalidUtf8 keeps valid text and replaces stray bytes" {
    const a = std.testing.allocator;
    const fixed = try replaceInvalidUtf8(a, "\xec\x97\xb0\x93\xa4 ok\xe4\xbd");
    defer a.free(fixed);
    try std.testing.expectEqualStrings("\u{C5F0}\u{FFFD}\u{FFFD} ok\u{FFFD}\u{FFFD}", fixed);
    try std.testing.expect(std.unicode.utf8ValidateSlice(fixed));
}

pub fn parseByteFallback(tok: []const u8) ?u8 {
    if (tok.len != 6) return null;
    if (tok[0] != '<' or tok[1] != '0' or tok[2] != 'x' or tok[5] != '>') return null;
    const hex = tok[3..5];
    const hi = hexDigit(hex[0]) orelse return null;
    const lo = hexDigit(hex[1]) orelse return null;
    return @as(u8, hi) * 16 + lo;
}
fn hexDigit(c: u8) ?u8 {
    return switch (c) {
        '0'...'9' => c - '0',
        'a'...'f' => c - 'a' + 10,
        'A'...'F' => c - 'A' + 10,
        else => null,
    };
}

pub fn utf8Len(first: u8) usize {
    if (first < 0x80) return 1;
    if (first & 0xE0 == 0xC0) return 2;
    if (first & 0xF0 == 0xE0) return 3;
    if (first & 0xF8 == 0xF0) return 4;
    return 1;
}

fn buildByteEncoder(alloc: std.mem.Allocator) LoadError![256][]const u8 {
    var encoder: [256][]const u8 = undefined;
    var direct: [256]u21 = undefined;
    var n: u32 = 0;
    for (0..256) |b| {
        const byte: u8 = @intCast(b);
        direct[b] = byte;
        const printable = (byte >= 33 and byte <= 126) or (byte >= 161 and byte <= 172) or (byte >= 174 and byte <= 255);
        if (!printable) {
            direct[b] = @intCast(256 + n);
            n += 1;
        }
    }
    for (0..256) |b| {
        var buf: [4]u8 = undefined;
        const len = std.unicode.utf8Encode(direct[b], &buf) catch return error.MissingSpecialToken;
        encoder[b] = alloc.dupe(u8, buf[0..len]) catch return error.OutOfMemory;
    }
    return encoder;
}

fn inUnicodeRanges(cp: u21, ranges: anytype) bool {
    var lo: usize = 0;
    var hi: usize = ranges.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        const r = ranges[mid];
        if (cp < r.lo) {
            hi = mid;
        } else if (cp > r.hi) {
            lo = mid + 1;
        } else {
            return true;
        }
    }
    return false;
}

fn isUnicodeLetter(cp: u21) bool {
    return inUnicodeRanges(cp, &unicode_tables.letter_ranges);
}

fn isUnicodeNumber(cp: u21) bool {
    return inUnicodeRanges(cp, &unicode_tables.number_ranges);
}

/// Unicode whitespace as matched by the regex `\s` class in HF's
/// tokenizers library (White_Space property).
fn isUnicodeWhitespace(cp: u21) bool {
    return switch (cp) {
        0x0009...0x000d,
        0x0020,
        0x0085,
        0x00a0,
        0x1680,
        0x2000...0x200a,
        0x2028,
        0x2029,
        0x202f,
        0x205f,
        0x3000,
        => true,
        else => false,
    };
}

fn isRegexOther(cp: u21) bool {
    return !isUnicodeWhitespace(cp) and !isUnicodeLetter(cp) and !isUnicodeNumber(cp);
}

fn nextCp(text: []const u8, pos: usize) struct { cp: u21, len: usize } {
    const l = @min(utf8Len(text[pos]), text.len - pos);
    const cp = std.unicode.utf8Decode(text[pos..][0..l]) catch @as(u21, text[pos]);
    return .{ .cp = cp, .len = l };
}

fn contractionLen(text: []const u8, pos: usize) usize {
    if (text[pos] != '\'' or pos + 1 >= text.len) return 0;
    const tails = [_][]const u8{ "re", "ve", "ll", "s", "t", "m", "d" };
    for (tails) |tail| {
        if (text.len - pos - 1 >= tail.len and std.ascii.eqlIgnoreCase(text[pos + 1 ..][0..tail.len], tail)) {
            return 1 + tail.len;
        }
    }
    return 0;
}

/// Match `[^\r\n\p{L}\p{N}]?\p{L}+` at byte offset `start`.
fn letterSequenceEnd(text: []const u8, start: usize) ?usize {
    const first = nextCp(text, start);
    var cursor = start;
    if (!isUnicodeLetter(first.cp)) {
        // The optional leading character may be punctuation, a symbol, or
        // whitespace other than CR/LF, but not a letter or number.
        if (first.cp == '\r' or first.cp == '\n' or isUnicodeNumber(first.cp)) return null;
        cursor = start + first.len;
        if (cursor >= text.len) return null;
        if (!isUnicodeLetter(nextCp(text, cursor).cp)) return null;
    }
    var end = cursor;
    while (end < text.len) {
        const c = nextCp(text, end);
        if (!isUnicodeLetter(c.cp)) break;
        end += c.len;
    }
    return if (end > start) end else null;
}

/// Match ` ?[^\s\p{L}\p{N}]+[\r\n]*` at byte offset `start`.
fn otherSequenceEnd(text: []const u8, start: usize) ?usize {
    var cursor = start;
    if (text[start] == ' ' and start + 1 < text.len and isRegexOther(nextCp(text, start + 1).cp)) {
        cursor = start + 1;
    }
    if (!isRegexOther(nextCp(text, cursor).cp)) return null;
    var end = cursor;
    while (end < text.len) {
        const c = nextCp(text, end);
        if (!isRegexOther(c.cp)) break;
        end += c.len;
    }
    while (end < text.len and (text[end] == '\r' or text[end] == '\n')) end += 1;
    return end;
}

/// Match the three whitespace alternatives `\s*[\r\n]+`, `\s+(?!\S)`,
/// `\s+` at byte offset `start`. The middle alternative is greedy but
/// backtracks: before non-whitespace it consumes all but the final
/// whitespace character, leaving that character available as the optional
/// prefix of a following word/punctuation token.
fn whitespaceSequenceEnd(text: []const u8, start: usize) ?usize {
    if (!isUnicodeWhitespace(nextCp(text, start).cp)) return null;
    var end = start;
    var last_start = start;
    var after_last_newline: ?usize = null;
    while (end < text.len) {
        const c = nextCp(text, end);
        if (!isUnicodeWhitespace(c.cp)) break;
        last_start = end;
        end += c.len;
        if (c.cp == '\r' or c.cp == '\n') after_last_newline = end;
    }
    if (after_last_newline) |nl_end| return nl_end;
    if (end == text.len) return end;
    if (last_start > start) return last_start;
    return end;
}

/// Pre-tokenize with the Qwen2/Qwen3 byte-level BPE regex:
///
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|`
/// ` ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
///
/// This is intentionally a direct implementation rather than a regex
/// dependency. Unicode letters/numbers use the general-category tables in
/// `unicode_tables.zig`; combining marks are therefore *not* letters (this
/// matters for scripts such as Devanagari and matches the upstream regex).
pub fn pretokenize(alloc: std.mem.Allocator, text: []const u8) LoadError![][]u8 {
    var chunks: std.ArrayList([]u8) = .empty;
    errdefer {
        for (chunks.items) |c| alloc.free(c);
        chunks.deinit(alloc);
    }
    var pos: usize = 0;
    while (pos < text.len) {
        const start = pos;
        var end: usize = 0;
        const contraction_len = contractionLen(text, start);
        if (contraction_len != 0) {
            end = start + contraction_len;
        } else if (letterSequenceEnd(text, start)) |e| {
            end = e;
        } else if (isUnicodeNumber(nextCp(text, start).cp)) {
            end = start + nextCp(text, start).len;
        } else if (otherSequenceEnd(text, start)) |e| {
            end = e;
        } else if (whitespaceSequenceEnd(text, start)) |e| {
            end = e;
        } else {
            // Every Unicode scalar value is covered by one of the classes
            // above. This is only a malformed-UTF-8/fallback path.
            end = start + nextCp(text, start).len;
        }
        try chunks.append(alloc, try alloc.dupe(u8, text[start..end]));
        pos = end;
    }
    return chunks.toOwnedSlice(alloc) catch return error.OutOfMemory;
}

fn emptyTokenizer(alloc: std.mem.Allocator) LoadError!Tokenizer {
    const enc = try buildByteEncoder(alloc);
    var dec = std.AutoHashMap(u21, u8).init(alloc);
    errdefer dec.deinit();
    for (0..256) |b| {
        const s = enc[b];
        const cp = std.unicode.utf8Decode(s) catch return error.MissingSpecialToken;
        dec.put(cp, @intCast(b)) catch return error.OutOfMemory;
    }
    return .{
        .alloc = alloc,
        .vocab = std.StringHashMap(u32).init(alloc),
        .tokens_by_id = &.{},
        .specials = std.StringHashMap(u32).init(alloc),
        .merges = std.StringHashMap(u32).init(alloc),
        .byte_encoder = enc,
        .byte_decoder = dec,
    };
}

fn finishByIdTable(alloc: std.mem.Allocator, tok: *Tokenizer, vocab: std.StringHashMap(u32)) LoadError!void {
    var max_id_plus: usize = 0;
    var it = vocab.iterator();
    while (it.next()) |e| {
        if (e.value_ptr.* + 1 > max_id_plus) max_id_plus = e.value_ptr.* + 1;
    }
    var sit = tok.specials.iterator();
    while (sit.next()) |e| {
        if (e.value_ptr.* + 1 > max_id_plus) max_id_plus = e.value_ptr.* + 1;
    }
    const by_id = alloc.alloc(?[]const u8, max_id_plus) catch return error.OutOfMemory;
    for (by_id) |*slot| slot.* = null;
    it = vocab.iterator();
    while (it.next()) |e| by_id[e.value_ptr.*] = e.key_ptr.*;
    sit = tok.specials.iterator();
    while (sit.next()) |e| by_id[e.value_ptr.*] = e.key_ptr.*;
    tok.tokens_by_id = by_id;
}

pub fn fromTokenList(alloc: std.mem.Allocator, tokens: []const []const u8, merges_strs: []const []const u8) LoadError!Tokenizer {
    var tok = try emptyTokenizer(alloc);
    errdefer tok.deinit();
    tok.byte_level = true;
    const token_copies = alloc.alloc([]const u8, tokens.len) catch return error.OutOfMemory;
    for (tokens, 0..) |t, idx| {
        const copy = try alloc.dupe(u8, t);
        token_copies[idx] = copy;
        tok.vocab.put(copy, @intCast(idx)) catch return error.OutOfMemory;
    }
    for (merges_strs, 0..) |m, idx| {
        const sp = std.mem.indexOfScalar(u8, m, ' ') orelse continue;
        const key = try tok.pairKey(m[0..sp], std.mem.trim(u8, m[sp + 1 ..], " "));
        tok.merges.put(key, @intCast(idx)) catch return error.OutOfMemory;
    }
    var it = tok.vocab.iterator();
    while (it.next()) |e| {
        const t = e.key_ptr.*;
        if ((t.len >= 3 and t[0] == '<' and t[1] == '|') or isLangTagToken(t)) {
            tok.specials.put(t, e.value_ptr.*) catch return error.OutOfMemory;
        }
    }
    try finishByIdTable(alloc, &tok, tok.vocab);
    if (tok.tokens_by_id.len == token_copies.len) {
        for (token_copies, 0..) |copy, idx| tok.tokens_by_id[idx] = copy;
    }
    return tok;
}

fn isNfcNormalizer(v: json.Value) bool {
    if (v.get("type")) |t| {
        if (t.asString()) |s| if (std.mem.eql(u8, s, "NFC")) return true;
    }
    return false;
}

fn isByteLevelPreTokenizer(v: json.Value) bool {
    if (v.get("type")) |t| {
        if (t.asString()) |s| if (std.mem.eql(u8, s, "ByteLevel")) return true;
    }
    // HF Sequence pre-tokenizers spell the inner key "pretokenizers"
    // (Qwen3 tokenizer.json); some exporters use "pre_tokenizers".
    for ([_][]const u8{ "pre_tokenizers", "pretokenizers" }) |key| {
        if (v.get(key)) |arr| {
            if (arr.* == .array) {
                for (arr.array) |el| if (isByteLevelPreTokenizer(el)) return true;
            }
        }
    }
    return false;
}

pub fn loadTokenizerJson(alloc: std.mem.Allocator, src: []const u8) LoadError!Tokenizer {
    const root = json.parse(alloc, src) catch |e| switch (e) {
        error.InvalidJson => return error.InvalidHeader,
        error.OutOfMemory => return error.OutOfMemory,
    };
    if (root != .object) return error.InvalidHeader;
    var tok = try emptyTokenizer(alloc);
    errdefer tok.deinit();
    if (root.get("normalizer")) |norm| tok.normalize_nfc = isNfcNormalizer(norm.*);
    if (root.get("pre_tokenizer")) |pre| tok.byte_level = isByteLevelPreTokenizer(pre.*);

    const model = root.get("model") orelse return error.InvalidHeader;
    const vocab_obj = model.get("vocab") orelse return error.InvalidHeader;
    if (vocab_obj.* == .array) {
        // Unigram model (e.g. OmniASR): vocab is [[piece, score], ...], id = index.
        for (vocab_obj.array, 0..) |entry, idx| {
            if (entry != .array or entry.array.len == 0) return error.InvalidHeader;
            const piece = entry.array[0].asString() orelse return error.InvalidHeader;
            const name = try decStr(alloc, piece);
            tok.vocab.put(name, @intCast(idx)) catch return error.OutOfMemory;
        }
    } else if (vocab_obj.* == .object) {
        for (vocab_obj.object) |f| {
            const idv = f.value.asInt() orelse return error.InvalidHeader;
            if (idv < 0) return error.InvalidHeader;
            const name = try decStr(alloc, f.key);
            tok.vocab.put(name, @intCast(idv)) catch return error.OutOfMemory;
        }
    } else return error.InvalidHeader;
    if (model.get("merges")) |merges| {
        if (merges.* == .array) {
            for (merges.array, 0..) |m, idx| {
                var a_str: []const u8 = "";
                var b_str: []const u8 = "";
                if (m.asString()) |s| {
                    const decoded = try decStr(alloc, s);
                    const sp = std.mem.indexOfScalar(u8, decoded, ' ') orelse return error.InvalidHeader;
                    a_str = decoded[0..sp];
                    b_str = decoded[sp + 1 ..];
                } else if (m == .array and m.array.len == 2) {
                    a_str = try decStr(alloc, m.array[0].asString() orelse return error.InvalidHeader);
                    b_str = try decStr(alloc, m.array[1].asString() orelse return error.InvalidHeader);
                } else return error.InvalidHeader;
                const key = try tok.pairKey(a_str, b_str);
                tok.merges.put(key, @intCast(idx)) catch return error.OutOfMemory;
            }
        }
    }
    if (root.get("added_tokens_decoder")) |atd| {
        if (atd.* == .object) {
            for (atd.object) |f| {
                const idv = f.value.asInt() orelse continue;
                if (idv < 0) continue;
                const name = try decStr(alloc, f.key);
                tok.specials.put(name, @intCast(idv)) catch return error.OutOfMemory;
            }
        }
    }
    if (root.get("added_tokens")) |at| {
        if (at.* == .array) {
            for (at.array) |e| {
                if (e.get("content")) |c| {
                    const name_raw = c.asString() orelse continue;
                    const idv = e.get("id");
                    if (idv != null and idv.?.asInt() != null and idv.?.asInt().? >= 0) {
                        const ncopy = try decStr(alloc, name_raw);
                        const id: u32 = @intCast(idv.?.asInt().?);
                        const special = if (e.get("special")) |sp| sp.asBool() orelse false else false;
                        if (special) {
                            tok.specials.put(ncopy, id) catch return error.OutOfMemory;
                        } else {
                            tok.vocab.put(ncopy, id) catch return error.OutOfMemory;
                        }
                    }
                }
            }
        }
    }
    try finishByIdTable(alloc, &tok, tok.vocab);
    return tok;
}

pub fn loadTokensTxt(alloc: std.mem.Allocator, bytes: []const u8) LoadError!Tokenizer {
    var max_id: usize = 0;
    var lines = std.mem.splitScalar(u8, bytes, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (line.len == 0) continue;
        const sp = std.mem.lastIndexOfScalar(u8, line, ' ') orelse continue;
        const id = std.fmt.parseInt(u32, line[sp + 1 ..], 10) catch continue;
        if (id + 1 > max_id) max_id = id + 1;
    }
    if (max_id == 0) return error.InvalidHeader;
    const tokens = alloc.alloc([]const u8, max_id) catch return error.OutOfMemory;
    for (tokens) |*t| t.* = "";
    lines = std.mem.splitScalar(u8, bytes, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (line.len == 0) continue;
        const sp = std.mem.lastIndexOfScalar(u8, line, ' ') orelse continue;
        const id = std.fmt.parseInt(u32, line[sp + 1 ..], 10) catch continue;
        tokens[id] = line[0..sp];
    }
    var tok = try fromTokenList(alloc, tokens, &.{});
    tok.byte_level = false;
    tok.sentencepiece = true;
    var all_byte_bpe = true;
    for (tokens) |t| {
        if (t.len == 0) continue;
        if (!isByteBpeToken(t)) {
            all_byte_bpe = false;
            break;
        }
    }
    tok.byte_bpe = all_byte_bpe;
    for (tokens) |t| {
        // Byte-fallback pieces (<0xXX>) are content, not specials: marking
        // them special makes decodeSkippingSpecials drop the bytes.
        if (t.len >= 2 and t[0] == '<' and t[t.len - 1] == '>' and parseByteFallback(t) == null) {
            const id = tok.vocab.get(t) orelse continue;
            tok.specials.put(t, id) catch return error.OutOfMemory;
        }
    }
    return tok;
}

pub fn loadVocabMerges(alloc: std.mem.Allocator, vocab_src: []const u8, merges_src: []const u8) LoadError!Tokenizer {
    const root = json.parse(alloc, vocab_src) catch |e| switch (e) {
        error.InvalidJson => return error.InvalidHeader,
        error.OutOfMemory => return error.OutOfMemory,
    };
    if (root != .object) return error.InvalidHeader;
    var tok = try emptyTokenizer(alloc);
    errdefer tok.deinit();
    tok.byte_level = true;
    for (root.object) |f| {
        const idv = f.value.asInt() orelse return error.InvalidHeader;
        if (idv < 0) return error.InvalidHeader;
        const name = try decStr(alloc, f.key);
        tok.vocab.put(name, @intCast(idv)) catch return error.OutOfMemory;
    }
    var rank: u32 = 0;
    var lines = std.mem.splitScalar(u8, merges_src, '\n');
    while (lines.next()) |line_raw| {
        const line = std.mem.trim(u8, line_raw, " \t\r");
        if (line.len == 0 or std.mem.startsWith(u8, line, "#")) continue;
        const sp = std.mem.indexOfScalar(u8, line, ' ') orelse continue;
        const a_str = line[0..sp];
        const b_str = std.mem.trim(u8, line[sp + 1 ..], " ");
        const key = try tok.pairKey(a_str, b_str);
        tok.merges.put(key, rank) catch return error.OutOfMemory;
        rank += 1;
    }
    try finishByIdTable(alloc, &tok, tok.vocab);
    return tok;
}

fn readVarint(src: []const u8, pos: *usize) LoadError!u64 {
    var result: u64 = 0;
    var shift: u6 = 0;
    while (pos.* < src.len and shift < 64) : (shift += 7) {
        const byte = src[pos.*];
        pos.* += 1;
        result |= @as(u64, byte & 0x7f) << shift;
        if (byte & 0x80 == 0) return result;
    }
    return error.InvalidHeader;
}

fn skipProtoField(src: []const u8, pos: *usize, wire: u64) LoadError!void {
    switch (wire) {
        0 => {
            _ = try readVarint(src, pos);
        },
        1 => {
            if (pos.* + 8 > src.len) return error.Truncated;
            pos.* += 8;
        },
        2 => {
            const len64 = try readVarint(src, pos);
            if (len64 > src.len - pos.*) return error.Truncated;
            pos.* += @intCast(len64);
        },
        5 => {
            if (pos.* + 4 > src.len) return error.Truncated;
            pos.* += 4;
        },
        else => return error.InvalidHeader,
    }
}

/// Minimal SentencePiece `.bpe.model` (ModelProto) parser: extracts the
/// `pieces` table (field 1, each a Piece message with piece=1/score=2/type=3).
/// Decode-only; types: 1 NORMAL, 2 UNKNOWN, 3 CONTROL, 4 USER_DEFINED, 6 BYTE.
pub fn loadSentencePiece(alloc: std.mem.Allocator, src: []const u8) LoadError!Tokenizer {
    var tok = try emptyTokenizer(alloc);
    errdefer tok.deinit();
    tok.sentencepiece = true;
    var pieces: std.ArrayList([]const u8) = .empty;
    errdefer pieces.deinit(alloc);
    var pos: usize = 0;
    var next_id: u32 = 0;
    while (pos < src.len) {
        const tag = try readVarint(src, &pos);
        const field = tag >> 3;
        const wire = tag & 7;
        if (field == 1 and wire == 2) {
            const len64 = try readVarint(src, &pos);
            if (len64 > src.len - pos) return error.Truncated;
            const sub = src[pos..][0..@intCast(len64)];
            pos += @intCast(len64);
            var piece: []const u8 = "";
            var ptype: u64 = 1;
            var sp: usize = 0;
            while (sp < sub.len) {
                const stag = try readVarint(sub, &sp);
                const sfield = stag >> 3;
                const swire = stag & 7;
                if (sfield == 1 and swire == 2) {
                    const plen = try readVarint(sub, &sp);
                    if (plen > sub.len - sp) return error.Truncated;
                    piece = sub[sp..][0..@intCast(plen)];
                    sp += @intCast(plen);
                } else if (sfield == 3 and swire == 0) {
                    ptype = try readVarint(sub, &sp);
                } else {
                    try skipProtoField(sub, &sp, swire);
                }
            }
            if (piece.len == 0) return error.InvalidHeader;
            const copy = alloc.dupe(u8, piece) catch return error.OutOfMemory;
            tok.vocab.put(copy, next_id) catch return error.OutOfMemory;
            const is_special = ptype == 2 or ptype == 3 or (piece.len >= 2 and piece[0] == '<' and piece[1] == '|');
            if (is_special) tok.specials.put(copy, next_id) catch return error.OutOfMemory;
            pieces.append(alloc, copy) catch return error.OutOfMemory;
            next_id += 1;
            if (next_id > 1_000_000) return error.InvalidHeader;
        } else {
            try skipProtoField(src, &pos, wire);
        }
    }
    if (pieces.items.len == 0) return error.InvalidHeader;
    const by_id = alloc.alloc(?[]const u8, pieces.items.len) catch return error.OutOfMemory;
    for (by_id, pieces.items) |*slot, p| slot.* = p;
    pieces.deinit(alloc);
    tok.tokens_by_id = by_id;
    return tok;
}

fn isWhisperTimestampTokenName(name: []const u8) bool {
    return name.len >= 8 and name[0] == '<' and name[1] == '|' and name[name.len - 2] == '|' and name[name.len - 1] == '>' and std.ascii.isDigit(name[2]);
}

fn putAddedToken(self: *Tokenizer, name: []const u8, id: u32, special: bool) LoadError!void {
    if (special) {
        self.specials.put(name, id) catch return error.OutOfMemory;
    } else {
        // Timestamp tokens are added tokens but deliberately are not marked
        // special in Whisper tokenizer configs. They still need vocab/table
        // entries so high-ID model outputs decode and round-trip correctly.
        self.vocab.put(name, id) catch return error.OutOfMemory;
    }
}

fn extendTokensById(self: *Tokenizer) LoadError!void {
    var max_id_plus: usize = self.tokens_by_id.len;
    var vit = self.vocab.iterator();
    while (vit.next()) |e| if (e.value_ptr.* + 1 > max_id_plus) {
        max_id_plus = e.value_ptr.* + 1;
    };
    var sit = self.specials.iterator();
    while (sit.next()) |e| if (e.value_ptr.* + 1 > max_id_plus) {
        max_id_plus = e.value_ptr.* + 1;
    };
    if (max_id_plus <= self.tokens_by_id.len) {
        vit = self.vocab.iterator();
        while (vit.next()) |e| self.tokens_by_id[e.value_ptr.*] = e.key_ptr.*;
        sit = self.specials.iterator();
        while (sit.next()) |e| self.tokens_by_id[e.value_ptr.*] = e.key_ptr.*;
        return;
    }
    const by_id = self.alloc.alloc(?[]const u8, max_id_plus) catch return error.OutOfMemory;
    for (by_id) |*slot| slot.* = null;
    const old_len = @min(self.tokens_by_id.len, by_id.len);
    @memcpy(by_id[0..old_len], self.tokens_by_id[0..old_len]);
    self.alloc.free(self.tokens_by_id);
    self.tokens_by_id = by_id;
    vit = self.vocab.iterator();
    while (vit.next()) |e| self.tokens_by_id[e.value_ptr.*] = e.key_ptr.*;
    sit = self.specials.iterator();
    while (sit.next()) |e| self.tokens_by_id[e.value_ptr.*] = e.key_ptr.*;
}

/// Merge tokenizer_config `added_tokens_decoder` entries or the standalone
/// Whisper `added_tokens.json` object. The `special` flag is significant:
/// language/control tokens are special, while timestamp tokens are decodable
/// non-special added tokens. Standalone added-token maps carry no flags, so
/// numeric Whisper timestamp spellings are classified as non-special and the
/// rest keep the historical control-token behavior.
pub fn mergeAddedTokens(self: *Tokenizer, config_src: []const u8) LoadError!void {
    const root = json.parse(self.alloc, config_src) catch |e| switch (e) {
        error.InvalidJson => return error.InvalidHeader,
        error.OutOfMemory => return error.OutOfMemory,
    };
    var merged = false;
    if (root.get("added_tokens_decoder")) |atd| {
        if (atd.* == .object) {
            for (atd.object) |f| {
                if (f.value.asInt()) |idv| {
                    if (idv < 0) continue;
                    const name = try decStr(self.alloc, f.key);
                    try putAddedToken(self, name, @intCast(idv), !isWhisperTimestampTokenName(name));
                    merged = true;
                    continue;
                }
                if (f.value.get("content")) |c| {
                    if (c.asString()) |content| {
                        const idv = std.fmt.parseInt(u32, f.key, 10) catch continue;
                        const name = try decStr(self.alloc, content);
                        const special = if (f.value.get("special")) |sp| sp.asBool() orelse false else false;
                        try putAddedToken(self, name, idv, special);
                        merged = true;
                    }
                }
            }
        }
    } else if (root == .object) {
        // Standalone added_tokens.json: {"<|endoftext|>": 51865, ...}.
        for (root.object) |f| {
            const idv = f.value.asInt() orelse continue;
            if (idv < 0 or idv > 1_000_000) continue;
            if (!std.mem.startsWith(u8, f.key, "<|")) continue;
            const name = try decStr(self.alloc, f.key);
            try putAddedToken(self, name, @intCast(idv), !isWhisperTimestampTokenName(name));
            merged = true;
        }
    }
    if (merged) try extendTokensById(self);
}

test "tokenizer.json Sequence ByteLevel pretokenizer sets byte_level" {
    // Qwen3 tokenizer.json wraps ByteLevel in a Sequence whose inner key
    // is spelled "pretokenizers" (no underscore). Arena allocator: the
    // byte-encoder tables built by emptyTokenizer are arena-owned.
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const src =
        \\{"pre_tokenizer":{"type":"Sequence","pretokenizers":[{"type":"Split"},{"type":"ByteLevel"}]},
        \\ "model":{"type":"BPE","vocab":{"a":0,"b":1}}}
    ;
    var tok = try loadTokenizerJson(alloc, src);
    defer tok.deinit();
    try std.testing.expect(tok.byte_level);

    const direct =
        \\{"pre_tokenizer":{"type":"ByteLevel"},
        \\ "model":{"type":"BPE","vocab":{"a":0,"b":1}}}
    ;
    var tok2 = try loadTokenizerJson(alloc, direct);
    defer tok2.deinit();
    try std.testing.expect(tok2.byte_level);

    const spaced =
        \\{"pre_tokenizer":{"type":"Sequence","pretokenizers":[{"type":"WhitespaceSplit"}]},
        \\ "model":{"type":"BPE","vocab":{"a":0,"b":1}}}
    ;
    var tok3 = try loadTokenizerJson(alloc, spaced);
    defer tok3.deinit();
    try std.testing.expect(!tok3.byte_level);
}

test "tokenizer.json decodes escaped merges and extracts added tokens" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const src =
        \\{"normalizer":{"type":"NFC"},"pre_tokenizer":{"type":"ByteLevel"},
        \\ "model":{"type":"BPE","vocab":{"\"":1,"\"\"":2,"x":3,"y":4,"<|im_start|>":5,"Ã":6,"©":7},"merges":["\" \""]},
        \\ "added_tokens":[{"content":"<|im_start|>","id":5,"special":true}]}
    ;
    var tok = try loadTokenizerJson(alloc, src);
    defer tok.deinit();
    try std.testing.expect(tok.normalize_nfc);
    const quoted = try tok.encode("\"\"");
    try std.testing.expectEqualSlices(u32, &.{2}, quoted);
    const embedded = try tok.encode("x<|im_start|>y");
    try std.testing.expectEqualSlices(u32, &.{ 3, 5, 4 }, embedded);
    const nfd = try tok.encode("e\u{301}");
    const nfc = try tok.encode("é");
    try std.testing.expectEqualSlices(u32, nfc, nfd);
}

test "qwen regex uses Unicode 16 categories" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const unicode16_letter = try pretokenize(alloc, "x\u{10570}y");
    try std.testing.expectEqual(@as(usize, 1), unicode16_letter.len);
    const unicode17_only = try pretokenize(alloc, "x\u{1CC00}y");
    try std.testing.expectEqual(@as(usize, 2), unicode17_only.len);
    const unicode16_number = try pretokenize(alloc, "x\u{116D0}y");
    try std.testing.expectEqual(@as(usize, 3), unicode16_number.len);
}

test "qwen regex pretokenizer segmentation" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const Case = struct { input: []const u8, want: []const []const u8 };
    const cases = [_]Case{
        .{ .input = "  hello", .want = &.{ " ", " hello" } },
        .{ .input = "hello  world", .want = &.{ "hello", " ", " world" } },
        .{ .input = "\n\n\n**", .want = &.{ "\n\n\n", "**" } },
        .{ .input = "abc\n\n  x", .want = &.{ "abc", "\n\n", " ", " x" } },
        .{ .input = "[天气, tribal chieftain]\n语音", .want = &.{ "[天气", ",", " tribal", " chieftain", "]\n", "语音" } },
        .{ .input = "hello\nworld", .want = &.{ "hello", "\n", "world" } },
        .{ .input = " \nhello", .want = &.{ " \n", "hello" } },
        .{ .input = "  \n\nhello", .want = &.{ "  \n\n", "hello" } },
        .{ .input = "a1b23", .want = &.{ "a", "1", "b", "2", "3" } },
        .{ .input = "１２3", .want = &.{ "１", "２", "3" } },
        .{ .input = "中文abc", .want = &.{"中文abc"} },
        .{ .input = "¿Cómo", .want = &.{"¿Cómo"} },
        // Combining vowel signs are category M, not L, so the upstream
        // regex splits Devanagari in this non-intuitive but exact way.
        .{ .input = "हिन्दी", .want = &.{ "ह", "िन", "्द", "ी" } },
        .{ .input = "ภาษาไทย", .want = &.{"ภาษาไทย"} },
        .{ .input = "العربية", .want = &.{"العربية"} },
        .{ .input = "Ελληνικά", .want = &.{"Ελληνικά"} },
        .{ .input = "  123", .want = &.{ " ", " ", "1", "2", "3" } },
        .{ .input = "  !", .want = &.{ " ", " !" } },
        .{ .input = "hello   ", .want = &.{ "hello", "   " } },
        .{ .input = "it's YOU'RE", .want = &.{ "it", "'s", " YOU", "'RE" } },
    };
    for (cases) |c| {
        const chunks = try pretokenize(alloc, c.input);
        try std.testing.expectEqual(c.want.len, chunks.len);
        for (c.want, chunks) |want, got| try std.testing.expectEqualStrings(want, got);
    }
}

test "bpe byte roundtrip" {
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const alloc = arena.allocator();
    var tok = try emptyTokenizer(alloc);
    tok.byte_level = true;
    const letters = "abcdefghijklmnopqrstuvwxyz ";
    for (letters) |c| {
        const mapped = tok.byte_encoder[c];
        try tok.vocab.put(mapped, @intCast(tok.vocab.count()));
    }
    try tok.vocab.put("wo", 27);
    try tok.vocab.put("wor", 28);
    try tok.vocab.put("worl", 29);
    try tok.vocab.put("world", 30);
    try tok.vocab.put("Ġworld", 100);
    const merge_pairs = [_][2][]const u8{ .{ "w", "o" }, .{ "wo", "r" }, .{ "wor", "l" }, .{ "worl", "d" }, .{ "Ġ", "world" } };
    for (merge_pairs, 0..) |pr, idx| {
        const key = try tok.pairKey(pr[0], pr[1]);
        try tok.merges.put(key, @intCast(idx));
    }
    try finishByIdTable(alloc, &tok, tok.vocab);
    const enc = try tok.encode("hello world");
    try std.testing.expectEqual(@as(usize, 6), enc.len);
    try std.testing.expectEqual(@as(u32, 100), enc[5]);
    const dec = try tok.decode(enc);
    try std.testing.expectEqualStrings("hello world", dec);
    try std.testing.expectEqual(@as(u8, 0xE4), parseByteFallback("<0xe4>").?);
    try std.testing.expect(parseByteFallback("<|x|>") == null);
}

test "decode literal unicode tokens vs byte-level tokens" {
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const alloc = arena.allocator();

    var lit = try emptyTokenizer(alloc);
    try lit.vocab.put("ä", 0);
    try lit.vocab.put("spät", 1);
    try lit.vocab.put("<0xe4>", 2);
    try finishByIdTable(alloc, &lit, lit.vocab);
    const d1 = try lit.decode(&[_]u32{ 1, 0 });
    try std.testing.expectEqualStrings("spät" ++ "ä", d1);
    const d2 = try lit.decode(&[_]u32{2});
    try std.testing.expectEqualStrings("\u{FFFD}", d2);

    var bl = try emptyTokenizer(alloc);
    bl.byte_level = true;
    try bl.vocab.put("\u{00c3}\u{00a4}", 0);
    try bl.vocab.put("sp", 1);
    try bl.vocab.put("\u{0120}ten", 2);
    try finishByIdTable(alloc, &bl, bl.vocab);
    const d3 = try bl.decode(&[_]u32{ 1, 0, 2 });
    try std.testing.expectEqualStrings("spä ten", d3);
}

test "sentencepiece protobuf load and decode" {
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const alloc = arena.allocator();
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(alloc);
    const putPiece = struct {
        fn f(list: *std.ArrayList(u8), al: std.mem.Allocator, piece: []const u8, ptype: u8) !void {
            var sub: std.ArrayList(u8) = .empty;
            defer sub.deinit(al);
            try sub.append(al, 0x0A);
            try sub.append(al, @intCast(piece.len));
            try sub.appendSlice(al, piece);
            if (ptype != 1) {
                try sub.appendSlice(al, &.{ 0x18, ptype });
            }
            try list.append(al, 0x0A);
            try list.append(al, @intCast(sub.items.len));
            try list.appendSlice(al, sub.items);
        }
    }.f;
    try putPiece(&buf, alloc, "<unk>", 2);
    try putPiece(&buf, alloc, "\u{2581}hello", 1);
    try putPiece(&buf, alloc, "\u{2581}world", 1);
    try putPiece(&buf, alloc, "<|en|>", 4);
    var tok = try loadSentencePiece(alloc, buf.items);
    try std.testing.expectEqual(@as(usize, 4), tok.vocabSize());
    try std.testing.expect(tok.isSpecial(0));
    try std.testing.expect(tok.isSpecial(3));
    try std.testing.expect(!tok.isSpecial(1));
    const dec = try tok.decode(&[_]u32{ 1, 2 });
    try std.testing.expectEqualStrings("hello world", dec);
    const dec_sp = try tok.decode(&[_]u32{ 3, 1 });
    try std.testing.expectEqualStrings("<|en|> hello", dec_sp);
}

test "whisper added token ids and special flags" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var tok = try loadVocabMerges(alloc,
        \\{"<|endoftext|>":0,"<|0.00|>":1,"!":2}
    ,
        "#version: 0.2\n"
    );
    try mergeAddedTokens(&tok,
        \\{"added_tokens_decoder":{
        \\ "51865":{"content":"<|endoftext|>","special":true},
        \\ "51866":{"content":"<|startoftranscript|>","special":true},
        \\ "51885":{"content":"<|fi|>","special":true},
        \\ "51968":{"content":"<|transcribe|>","special":true},
        \\ "51972":{"content":"<|notimestamps|>","special":true},
        \\ "51973":{"content":"<|0.00|>","special":false}
        \\}}
    );
    try std.testing.expectEqual(@as(u32,51865),try tok.findSpecial("<|endoftext|>"));
    try std.testing.expectEqual(@as(u32,51885),try tok.findSpecial("<|fi|>"));
    try std.testing.expectEqual(@as(u32,51968),try tok.findSpecial("<|transcribe|>"));
    try std.testing.expectEqual(@as(u32,51972),try tok.findSpecial("<|notimestamps|>"));
    try std.testing.expectEqual(@as(u32,51973),tok.vocab.get("<|0.00|>").?);
    try std.testing.expect(!tok.isSpecial(51973));
    try std.testing.expectEqualStrings("<|0.00|>",tok.tokens_by_id[51973].?);
    // Standalone added_tokens.json carries the same IDs without flags.
    try mergeAddedTokens(&tok,
        \\{"<|endoftext|>":51865,"<|0.00|>":51973}
    );
    try std.testing.expectEqual(@as(u32,51973),tok.vocab.get("<|0.00|>").?);
}

test "greedy tokenization for hotwords" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const tok = try fromTokenList(alloc, &.{ "▁天", "气", "▁天气", "很" }, &.{});
    var t = tok;
    const ids = try t.encodeGreedy("天气很好");
    try std.testing.expectEqual(@as(usize, 2), ids.len);
    try std.testing.expectEqual(@as(u32, 2), ids[0]); // ▁天气 wins (longest)
    try std.testing.expectEqual(@as(u32, 3), ids[1]); // 很
}

test "concurrent encode/decode/encodeGreedy via per-thread rebound copies over plain arenas" {
    // Port of the per-segment-view stress test onto the engine's actual
    // mechanism (engine.zig transcribeSegment): struct-copy the shared
    // tokenizer and rebind `alloc` to the caller's own arena
    // (`var tok = self.tokenizer; tok.alloc = alloc;`), then tokenize
    // through the copy. The vocab/merge/special tables are immutable
    // after load, so sharing them read-only across copies is safe;
    // encode/encodeGreedy/decode (incl. encodeChunk/pairKey and the
    // sentencepiece/byte-BPE decode helpers) allocate all scratch and
    // results through `self.alloc`, which the rebind makes private to
    // the calling thread.
    //
    // Contract this test does NOT change: concurrent use of the shared,
    // unrebound tokenizer itself remains unsafe. Its `alloc` is the
    // load-time arena (in the CLI a plain, non-thread-safe arena), so
    // calling encode/encodeGreedy/decode concurrently on it races that
    // allocator. Only read-only lookups (vocabSize, findSpecial,
    // findSpecialOpt, isSpecial) are safe on the shared tokenizer after
    // load; `mergeAddedTokens` and `deinit` are load-time-only (the
    // latter must never run on a rebound copy either).
    if (comptime builtin.single_threaded or builtin.os.tag == .freestanding or builtin.os.tag == .wasi) {
        return error.SkipZigTest;
    }
    var load_arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer load_arena.deinit();
    const load_alloc = load_arena.allocator();

    var tok = try emptyTokenizer(load_alloc);
    tok.byte_level = true;
    for (0..256) |b| {
        try tok.vocab.put(tok.byte_encoder[b], @intCast(b));
    }
    try tok.vocab.put("wo", 256);
    try tok.vocab.put("wor", 257);
    try tok.vocab.put("worl", 258);
    try tok.vocab.put("world", 259);
    try tok.vocab.put("Ġworld", 260);
    try tok.vocab.put("hello", 261);
    try tok.vocab.put("Ġhello", 262);
    const merge_pairs = [_][2][]const u8{
        .{ "w", "o" },       .{ "wo", "r" },    .{ "wor", "l" },
        .{ "worl", "d" },    .{ "Ġ", "world" }, .{ "h", "e" },
        .{ "he", "l" },      .{ "hel", "l" },   .{ "hell", "o" },
        .{ "Ġ", "hello" },
    };
    for (merge_pairs, 0..) |pr, idx| {
        const key = try tok.pairKey(pr[0], pr[1]);
        try tok.merges.put(key, @intCast(idx));
    }
    try finishByIdTable(load_alloc, &tok, tok.vocab);

    const texts = [_][]const u8{
        "hello world",
        "hello world hello world",
        "aaaa bbbb 12345 hello",
    };
    // Expected results, computed single-threaded (on rebound copies too,
    // so the shared tokenizer's own alloc is never exercised here).
    var sp_tok = tok;
    sp_tok.sentencepiece = true;
    var bpe_tok = tok;
    bpe_tok.byte_bpe = true;
    const expected_ids = try load_alloc.alloc([]const u32, texts.len);
    const expected_greedy = try load_alloc.alloc([]const u32, texts.len);
    const expected_dec = try load_alloc.alloc([]const u8, texts.len);
    const expected_sp = try load_alloc.alloc([]const u8, texts.len);
    const expected_bpe = try load_alloc.alloc([]const u8, texts.len);
    for (texts, 0..) |text, i| {
        expected_ids[i] = try load_alloc.dupe(u32, try tok.encode(text));
        expected_greedy[i] = try load_alloc.dupe(u32, try tok.encodeGreedy(text));
        expected_dec[i] = try load_alloc.dupe(u8, text);
        try std.testing.expectEqualStrings(text, try tok.decode(expected_ids[i]));
        expected_sp[i] = try load_alloc.dupe(u8, try sp_tok.decode(expected_ids[i]));
        expected_bpe[i] = try load_alloc.dupe(u8, try bpe_tok.decode(expected_ids[i]));
    }

    const Worker = struct {
        tok: *Tokenizer,
        texts: []const []const u8,
        expected_ids: []const []const u32,
        expected_greedy: []const []const u32,
        expected_sp: []const []const u8,
        expected_bpe: []const []const u8,
        failures: usize = 0,

        fn run(w: *@This()) void {
            var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
            defer arena.deinit();
            const alloc = arena.allocator();
            // Engine pattern, verbatim: copy the shared tokenizer and
            // rebind its allocator to this thread's own plain arena.
            var rebound = w.tok.*;
            rebound.alloc = alloc;
            var sp_rebound = rebound;
            sp_rebound.sentencepiece = true;
            var bpe_rebound = rebound;
            bpe_rebound.byte_bpe = true;
            var iter: usize = 0;
            while (iter < 1000) : (iter += 1) {
                const ti = iter % w.texts.len;
                const text = w.texts[ti];
                const ids = rebound.encode(text) catch {
                    w.failures += 1;
                    continue;
                };
                if (!std.mem.eql(u32, ids, w.expected_ids[ti])) w.failures += 1;
                const dec = rebound.decode(ids) catch {
                    w.failures += 1;
                    continue;
                };
                if (!std.mem.eql(u8, dec, text)) w.failures += 1;
                const greedy = rebound.encodeGreedy(text) catch {
                    w.failures += 1;
                    continue;
                };
                if (!std.mem.eql(u32, greedy, w.expected_greedy[ti])) w.failures += 1;
                // Also stress the sentencepiece and byte-BPE decode
                // helpers (decodeSentencePiece/decodeByteBpe), which
                // allocate through the same rebound `alloc`.
                const dec_sp = sp_rebound.decode(ids) catch {
                    w.failures += 1;
                    continue;
                };
                if (!std.mem.eql(u8, dec_sp, w.expected_sp[ti])) w.failures += 1;
                const dec_bpe = bpe_rebound.decode(ids) catch {
                    w.failures += 1;
                    continue;
                };
                if (!std.mem.eql(u8, dec_bpe, w.expected_bpe[ti])) w.failures += 1;
                // All `alloc` slices from this iteration are dead now;
                // reclaim the segment so 1000 iterations stay small.
                _ = arena.reset(.retain_capacity);
            }
        }
    };

    var workers: [4]Worker = undefined;
    for (&workers) |*w| {
        w.* = .{
            .tok = &tok,
            .texts = texts[0..],
            .expected_ids = expected_ids,
            .expected_greedy = expected_greedy,
            .expected_sp = expected_sp,
            .expected_bpe = expected_bpe,
        };
    }
    var threads: [4]std.Thread = undefined;
    for (&workers, &threads) |*w, *t| t.* = try std.Thread.spawn(.{}, Worker.run, .{w});
    for (threads) |t| t.join();
    var total_failures: usize = 0;
    for (workers) |w| total_failures += w.failures;
    try std.testing.expectEqual(@as(usize, 0), total_failures);
}
