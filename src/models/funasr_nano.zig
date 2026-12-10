const std = @import("std");
const dt = @import("../loader/dtype.zig");
const st = @import("../loader/safetensors.zig");
const melmod = @import("../frontend/mel.zig");
const tokenizer_mod = @import("../tokenizer/tokenizer.zig");

const LoadError = dt.LoadError;

/// PLACEHOLDER for the Fun-ASR-Nano model implementation, which is owned by
/// a parallel agent. The coordinator overwrites this file with the real
/// implementation during merge. Keep the load/transcribe signatures below:
/// engine.zig codes against exactly this contract.
pub const FunAsrNanoModel = struct {
    placeholder: bool = true,
};

pub fn load(alloc: std.mem.Allocator, table: st.TensorTable) LoadError!FunAsrNanoModel {
    _ = alloc;
    _ = table;
    return .{};
}

pub fn transcribe(self: *const FunAsrNanoModel, alloc: std.mem.Allocator, mel: melmod.Mel, tok: *tokenizer_mod.Tokenizer, lang: []const u8, threads: u32) LoadError![]u8 {
    _ = self;
    _ = alloc;
    _ = mel;
    _ = tok;
    _ = lang;
    _ = threads;
    return error.UnsupportedFormat;
}
