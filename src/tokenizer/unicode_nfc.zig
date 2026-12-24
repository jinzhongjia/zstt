const std = @import("std");
const tables = @import("unicode_nfc_tables.zig");

const s_base: u21 = 0xAC00;
const l_base: u21 = 0x1100;
const v_base: u21 = 0x1161;
const t_base: u21 = 0x11A7;
const l_count: u21 = 19;
const v_count: u21 = 21;
const t_count: u21 = 28;
const n_count: u21 = v_count * t_count;
const s_count: u21 = 11172;

fn binarySearchCp(entries: anytype, cp: u21) ?usize {
    var lo: usize = 0;
    var hi: usize = entries.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (cp < entries[mid].cp) {
            hi = mid;
        } else if (cp > entries[mid].cp) {
            lo = mid + 1;
        } else {
            return mid;
        }
    }
    return null;
}

pub fn canonicalCombiningClass(cp: u21) u8 {
    const idx = binarySearchCp(&tables.ccc_entries, cp) orelse return 0;
    return tables.ccc_entries[idx].ccc;
}

fn canonicalDecomposition(cp: u21) ?[]const u21 {
    const idx = binarySearchCp(&tables.decomp_entries, cp) orelse return null;
    const entry = tables.decomp_entries[idx];
    return tables.decomp_data[entry.offset..][0..entry.len];
}

fn appendDecomposed(cp: u21, out: *std.ArrayList(u21), alloc: std.mem.Allocator) std.mem.Allocator.Error!void {
    const s_index = cp -% s_base;
    if (s_index < s_count) {
        const l = l_base + s_index / n_count;
        const v = v_base + (s_index % n_count) / t_count;
        const t = s_index % t_count;
        try out.append(alloc, l);
        try out.append(alloc, v);
        if (t != 0) try out.append(alloc, t_base + t);
        return;
    }
    if (canonicalDecomposition(cp)) |mapping| {
        for (mapping) |part| try appendDecomposed(part, out, alloc);
    } else {
        try out.append(alloc, cp);
    }
}

fn reorderCanonical(items: []u21) void {
    var i: usize = 1;
    while (i < items.len) : (i += 1) {
        const cc = canonicalCombiningClass(items[i]);
        if (cc == 0) continue;
        var j = i;
        while (j > 0) {
            const prev_cc = canonicalCombiningClass(items[j - 1]);
            if (prev_cc <= cc) break;
            const tmp = items[j - 1];
            items[j - 1] = items[j];
            items[j] = tmp;
            j -= 1;
        }
    }
}

fn composeKey(a: u21, b: u21) u64 {
    return (@as(u64, a) << 21) | @as(u64, b);
}

fn tableCompose(a: u21, b: u21) ?u21 {
    const key = composeKey(a, b);
    var lo: usize = 0;
    var hi: usize = tables.compose_entries.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        const entry = tables.compose_entries[mid];
        if (key < entry.key) {
            hi = mid;
        } else if (key > entry.key) {
            lo = mid + 1;
        } else {
            return entry.cp;
        }
    }
    return null;
}

fn hangulCompose(a: u21, b: u21) ?u21 {
    const l_index = a -% l_base;
    const v_index = b -% v_base;
    if (l_index < l_count and v_index < v_count) {
        return s_base + (l_index * v_count + v_index) * t_count;
    }
    const s_index = a -% s_base;
    const t_index = b -% t_base;
    if (s_index < s_count and s_index % t_count == 0 and t_index > 0 and t_index < t_count) {
        return a + t_index;
    }
    return null;
}

fn composePair(a: u21, b: u21) ?u21 {
    return hangulCompose(a, b) orelse tableCompose(a, b);
}

/// Normalize valid UTF-8 to NFC. Invalid byte strings are copied unchanged so
/// byte-oriented tokenizer fallbacks retain their previous behavior.
pub fn normalizeNfc(alloc: std.mem.Allocator, input: []const u8) std.mem.Allocator.Error![]u8 {
    if (!std.unicode.utf8ValidateSlice(input)) return alloc.dupe(u8, input);
    var decoded: std.ArrayList(u21) = .empty;
    defer decoded.deinit(alloc);
    var pos: usize = 0;
    while (pos < input.len) {
        const len = std.unicode.utf8ByteSequenceLength(input[pos]) catch unreachable;
        const cp = std.unicode.utf8Decode(input[pos..][0..len]) catch unreachable;
        try decoded.append(alloc, cp);
        pos += len;
    }

    var decomposed: std.ArrayList(u21) = .empty;
    defer decomposed.deinit(alloc);
    for (decoded.items) |cp| try appendDecomposed(cp, &decomposed, alloc);
    reorderCanonical(decomposed.items);

    var composed: std.ArrayList(u21) = .empty;
    defer composed.deinit(alloc);
    var starter_index: ?usize = null;
    var starter_cp: u21 = 0;
    var last_cc: u8 = 0;
    for (decomposed.items) |cp| {
        const cc = canonicalCombiningClass(cp);
        var did_compose = false;
        if (starter_index != null and (last_cc == 0 or last_cc < cc)) {
            if (composePair(starter_cp, cp)) |composite| {
                composed.items[starter_index.?] = composite;
                starter_cp = composite;
                did_compose = true;
            }
        }
        if (!did_compose) {
            try composed.append(alloc, cp);
            if (cc == 0) {
                starter_index = composed.items.len - 1;
                starter_cp = cp;
            }
            last_cc = cc;
        }
    }

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(alloc);
    for (composed.items) |cp| {
        var buf: [4]u8 = undefined;
        const len = std.unicode.utf8Encode(cp, &buf) catch unreachable;
        try out.appendSlice(alloc, buf[0..len]);
    }
    return out.toOwnedSlice(alloc);
}

test "nfc composes latin combining sequences" {
    const alloc = std.testing.allocator;
    const out = try normalizeNfc(alloc, "e\u{0301}");
    defer alloc.free(out);
    try std.testing.expectEqualStrings("é", out);
}

test "nfc reorders combining marks before composition" {
    const alloc = std.testing.allocator;
    // U+0315 (ccc=232) followed by U+0300 (ccc=230) reorders, then composes.
    const out = try normalizeNfc(alloc, "a\u{0315}\u{0300}");
    defer alloc.free(out);
    try std.testing.expectEqualStrings("à\u{0315}", out);
}

test "nfc decomposes and composes hangul algorithmically" {
    const alloc = std.testing.allocator;
    const decomposed = "\u{1100}\u{1161}\u{11A8}";
    const out = try normalizeNfc(alloc, decomposed);
    defer alloc.free(out);
    try std.testing.expectEqualStrings("각", out);
}
