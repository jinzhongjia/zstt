//! X-ASR Zipformer transducer running directly from the official ONNX
//! exports (encoder/decoder/joiner) through the ONNX-subset interpreter.
const std = @import("std");
const onnx = @import("../loader/onnx.zig");
const onnx_run = @import("../loader/onnx_run.zig");
const melmod = @import("../frontend/mel.zig");
const tokenizer_mod = @import("../tokenizer/tokenizer.zig");
const common = @import("common.zig");
const dt = @import("../loader/dtype.zig");
const st = @import("../loader/safetensors.zig");
const zipformer = @import("zipformer.zig");

const LoadError = dt.LoadError;

pub const Cfg = struct {
    chunk_frames: u32 = 8, // encoder-input frames (50 Hz)
    left_context_frames: u32 = 96,
    blank_id: u32 = 0,
    context_size: u32 = 2,
    vocab_size: u32 = 0,
    feature_dim: u32 = 80,
    tail_padding: f32 = 0.66,
    is_ctc: bool = false,
};

const State = struct { shape: []usize, data: []f32 };

fn ctcGreedy(alloc: std.mem.Allocator, ids: []const u32, blank: u32) LoadError![]const u32 {
    var out: std.ArrayList(u32) = .empty;
    var prev: ?u32 = null;
    for (ids) |id| {
        if (id == prev) continue;
        if (id != blank) out.append(alloc, id) catch return error.OutOfMemory;
        prev = id;
    }
    return out.toOwnedSlice(alloc) catch return error.OutOfMemory;
}

pub const XasrOnnx = struct {
    cfg: Cfg,
    enc_graph: onnx.Graph,
    enc: onnx_run.Session,
    dec_graph: ?onnx.Graph = null,
    dec: ?onnx_run.Session = null,
    join_graph: ?onnx.Graph = null,
    join: ?onnx_run.Session = null,
    t_in: usize,
    /// Offline CTC exports (inputs x/x_lens, outputs log_probs/
    /// log_probs_len) run the whole utterance in one graph pass
    /// instead of the streaming chunk/state loop.
    offline_ctc: bool = false,
    enc_dim: usize,
    dec_dim: usize,
    join_dim: usize,
    enc_out_dim: usize,
    model_bytes: [3][]const u8,

    pub fn load(alloc: std.mem.Allocator, enc_bytes: []const u8, dec_bytes: []const u8, join_bytes: []const u8, cfg: Cfg) LoadError!XasrOnnx {
        return loadWithExternal(alloc, enc_bytes, dec_bytes, join_bytes, cfg, null);
    }

    pub fn loadWithExternal(alloc: std.mem.Allocator, enc_bytes: []const u8, dec_bytes: []const u8, join_bytes: []const u8, cfg: Cfg, external_table: ?st.TensorTable) LoadError!XasrOnnx {
        const eg = try onnx.parse(alloc, enc_bytes);
        var self = XasrOnnx{
            .cfg = cfg,
            .enc_graph = eg,
            .enc = try onnx_run.Session.init(alloc, eg),
            .t_in = 0,
            .enc_dim = 0,
            .dec_dim = 0,
            .join_dim = 0,
            .enc_out_dim = 0,
            .model_bytes = .{ enc_bytes, dec_bytes, join_bytes },
        };
        if (external_table) |table| {
            self.enc.setExternalInits(table, if (cfg.is_ctc) "xasr/model/" else "xasr/encoder/");
        }
        for (eg.inputs) |vi| {
            if (std.mem.eql(u8, vi.name, "x") and vi.dims.len == 3 and vi.dims[1] > 0) self.t_in = @intCast(vi.dims[1]);
        }
        if (self.t_in == 0) self.t_in = self.cfg.chunk_frames * 2 + 13;
        const eo_name = outputName(eg, if (cfg.is_ctc) "log_probs" else "encoder_out");
        for (eg.outputs) |vi| {
            if (std.mem.eql(u8, vi.name, eo_name) and vi.dims.len > 0 and vi.dims[vi.dims.len - 1] > 0) {
                self.enc_out_dim = @intCast(vi.dims[vi.dims.len - 1]);
            }
        }
        if (cfg.is_ctc) {
            if (self.enc_out_dim == 0) return error.InvalidConfig;
            // Offline exports take x/x_lens and produce log_probs in
            // one pass (no cached_* state inputs); streaming exports
            // take processed_lens plus cached state tensors.
            var has_x_lens = false;
            var has_stream_state = false;
            for (eg.inputs) |vi| {
                if (std.mem.eql(u8, vi.name, "x_lens")) has_x_lens = true;
                if (std.mem.startsWith(u8, vi.name, "cached_")) has_stream_state = true;
            }
            self.offline_ctc = has_x_lens and !has_stream_state;
            return self;
        }
        self.dec_graph = try onnx.parse(alloc, dec_bytes);
        self.join_graph = try onnx.parse(alloc, join_bytes);
        self.dec = try onnx_run.Session.init(alloc, self.dec_graph.?);
        self.join = try onnx_run.Session.init(alloc, self.join_graph.?);
        if (external_table) |table| {
            self.dec.?.setExternalInits(table, "xasr/decoder/");
            self.join.?.setExternalInits(table, "xasr/joiner/");
        }
        for (self.join_graph.?.inputs, 0..) |vi, i| {
            const d = if (vi.dims.len > 0 and vi.dims[vi.dims.len - 1] > 0) @as(usize, @intCast(vi.dims[vi.dims.len - 1])) else 0;
            if (i == 0) self.enc_dim = d else self.join_dim = d;
        }
        for (self.dec_graph.?.outputs) |vi| {
            if (vi.dims.len > 0 and vi.dims[vi.dims.len - 1] > 0) self.dec_dim = @intCast(vi.dims[vi.dims.len - 1]);
        }
        if (self.enc_dim == 0 or self.dec_dim == 0) return error.InvalidConfig;
        return self;
    }

    /// Release the encoder/decoder/joiner per-run tensor arenas. Call
    /// before the model allocator backing this instance is bulk-freed.
    pub fn deinitRuntime(self: *XasrOnnx) void {
        self.enc.deinitRuntime();
        if (self.dec) |*dec| dec.deinitRuntime();
        if (self.join) |*join| join.deinitRuntime();
    }

    fn encInput(self: *const XasrOnnx, name: []const u8) ?onnx.ValueInfo {
        for (self.enc_graph.inputs) |vi| if (std.mem.eql(u8, vi.name, name)) return vi;
        return null;
    }

    fn outputName(graph: onnx.Graph, preferred: []const u8) []const u8 {
        for (graph.outputs) |vi| if (std.mem.eql(u8, vi.name, preferred)) return vi.name;
        return if (graph.outputs.len > 0) graph.outputs[0].name else "";
    }

    fn setVecInput(sess: *onnx_run.Session, alloc: std.mem.Allocator, name: []const u8, shape: []const usize, data: []f32, owned_data: bool) LoadError!void {
        const sh = alloc.dupe(usize, shape) catch return error.OutOfMemory;
        try sess.setInput(name, .{ .shape = sh, .kind = .{ .f32 = data }, .owned = owned_data });
    }

    fn setI64Input(sess: *onnx_run.Session, alloc: std.mem.Allocator, name: []const u8, shape: []const usize, data: []i64, owned_data: bool) LoadError!void {
        const sh = alloc.dupe(usize, shape) catch return error.OutOfMemory;
        try sess.setInput(name, .{ .shape = sh, .kind = .{ .i64 = data }, .owned = owned_data });
    }

    fn runEncoderOffline(self: *XasrOnnx, alloc: std.mem.Allocator, feats: []const f32, n_frames: usize) LoadError![]const f32 {
        try self.enc.resetRun();
        try setVecInput(&self.enc, alloc, "x", &.{ 1, n_frames, self.cfg.feature_dim }, @constCast(feats[0 .. n_frames * self.cfg.feature_dim]), false);
        var lens: [1]i64 = .{@intCast(n_frames)};
        if (self.encInput("x_lens") != null) {
            try setI64Input(&self.enc, alloc, "x_lens", &.{1}, &lens, false);
        }
        for (self.enc_graph.inputs) |vi| {
            if (std.mem.eql(u8, vi.name, "x") or std.mem.eql(u8, vi.name, "x_lens")) continue;
            const shape = alloc.alloc(usize, vi.dims.len) catch return error.OutOfMemory;
            var n: usize = 1;
            for (vi.dims, 0..) |d, i| {
                shape[i] = if (d < 0) 1 else @intCast(d);
                n *= shape[i];
            }
            if (vi.dtype == 7) {
                const data = alloc.alloc(i64, n) catch return error.OutOfMemory;
                @memset(data, 0);
                try setI64Input(&self.enc, alloc, vi.name, shape, data, true);
            } else {
                const data = alloc.alloc(f32, n) catch return error.OutOfMemory;
                @memset(data, 0);
                try setVecInput(&self.enc, alloc, vi.name, shape, data, true);
            }
        }
        try self.enc.run();
        const eo_name = outputName(self.enc_graph, "log_probs");
        const eo = self.enc.get(eo_name) orelse return error.MissingTensor;
        if (eo.kind != .f32) return error.UnsupportedFormat;
        if (self.enc_out_dim == 0 or eo.kind.f32.len % self.enc_out_dim != 0) return error.DimensionMismatch;
        var rows: usize = eo.kind.f32.len / self.enc_out_dim;
        if (self.enc.get("log_probs_len")) |ll| {
            if (ll.kind == .i64 and ll.kind.i64.len >= 1 and ll.kind.i64[0] >= 0) {
                rows = @min(rows, @as(usize, @intCast(ll.kind.i64[0])));
            }
        }
        return alloc.dupe(f32, eo.kind.f32[0 .. rows * self.enc_out_dim]) catch return error.OutOfMemory;
    }

    fn runEncoderChunks(self: *XasrOnnx, alloc: std.mem.Allocator, feats: []const f32, n_frames: usize) LoadError![]const f32 {
        if (self.offline_ctc) return self.runEncoderOffline(alloc, feats, n_frames);
        var states: std.StringHashMap(State) = .init(alloc);
        var plens: [1]i64 = .{0};
        for (self.enc_graph.inputs) |vi| {
            if (std.mem.eql(u8, vi.name, "x") or std.mem.eql(u8, vi.name, "processed_lens")) continue;
            const shape = alloc.alloc(usize, vi.dims.len) catch return error.OutOfMemory;
            var n: usize = 1;
            for (vi.dims, 0..) |d, i| {
                shape[i] = if (d < 0) 1 else @intCast(d);
                n *= shape[i];
            }
            const data = alloc.alloc(f32, n) catch return error.OutOfMemory;
            @memset(data, 0);
            states.put(vi.name, .{ .shape = shape, .data = data }) catch return error.OutOfMemory;
        }
        var out: std.ArrayList(f32) = .empty;
        var start: usize = 0;
        while (start + self.t_in < n_frames) {
            try self.enc.resetRun();
            try setVecInput(&self.enc, alloc, "x", &.{ 1, self.t_in, self.cfg.feature_dim }, @constCast(feats[start * self.cfg.feature_dim ..][0 .. self.t_in * self.cfg.feature_dim]), false);
            var it = states.iterator();
            while (it.next()) |e| try setVecInput(&self.enc, alloc, e.key_ptr.*, e.value_ptr.shape, e.value_ptr.data, false);
            try setI64Input(&self.enc, alloc, "processed_lens", &.{1}, &plens, false);
            try self.enc.run();
            const eo_name = outputName(self.enc_graph, if (self.cfg.is_ctc) "log_probs" else "encoder_out");
            const eo = self.enc.get(eo_name) orelse return error.MissingTensor;
            if (eo.kind != .f32) return error.UnsupportedFormat;
            out.appendSlice(alloc, eo.kind.f32) catch return error.OutOfMemory;
            it = states.iterator();
            while (it.next()) |e| {
                var nb: [512]u8 = undefined;
                const nm = std.fmt.bufPrint(&nb, "new_{s}", .{e.key_ptr.*}) catch return error.InvalidHeader;
                const nt = self.enc.get(nm) orelse return error.MissingTensor;
                if (nt.kind != .f32 or nt.kind.f32.len != e.value_ptr.data.len) return error.DimensionMismatch;
                @memcpy(e.value_ptr.data, nt.kind.f32);
            }
            if (self.enc.get("new_processed_lens")) |npl| {
                if (npl.kind == .i64 and npl.kind.i64.len == 1) plens[0] = npl.kind.i64[0];
            }
            start += self.cfg.chunk_frames * 2;
        }
        return out.items;
    }

    fn runDecoder(self: *XasrOnnx, alloc: std.mem.Allocator, ctx: []const i64, out: []f32) LoadError!void {
        const dg = &(self.dec_graph orelse return error.UnsupportedFormat);
        const ds = &(self.dec orelse return error.UnsupportedFormat);
        try ds.resetRun();
        try setI64Input(ds, alloc, dg.inputs[0].name, &.{ 1, ctx.len }, @constCast(ctx), false);
        try ds.run();
        const name = outputName(dg.*, "decoder_out");
        const t = ds.get(name) orelse return error.MissingTensor;
        if (t.kind != .f32 or t.kind.f32.len < out.len) return error.DimensionMismatch;
        @memcpy(out, t.kind.f32[0..out.len]);
    }

    fn runJoiner(self: *XasrOnnx, alloc: std.mem.Allocator, enc: []const f32, dec: []const f32, logits: []f32) LoadError!void {
        const jg = &(self.join_graph orelse return error.UnsupportedFormat);
        const js = &(self.join orelse return error.UnsupportedFormat);
        try js.resetRun();
        try setVecInput(js, alloc, jg.inputs[0].name, &.{ 1, enc.len }, @constCast(enc), false);
        try setVecInput(js, alloc, jg.inputs[1].name, &.{ 1, dec.len }, @constCast(dec), false);
        try js.run();
        const name = outputName(jg.*, "logit");
        const t = js.get(name) orelse return error.MissingTensor;
        if (t.kind != .f32 or t.kind.f32.len < logits.len) return error.DimensionMismatch;
        @memcpy(logits, t.kind.f32[0..logits.len]);
    }

    pub fn transcribe(self: *XasrOnnx, alloc: std.mem.Allocator, samples: []const f32, tok: *tokenizer_mod.Tokenizer, params: common.DecodeParams) LoadError![]const u32 {
        _ = tok;
        const threads: usize = @intCast(params.threads);
        self.enc.threads = threads;
        if (self.dec) |*dec| dec.threads = threads;
        if (self.join) |*join| join.threads = threads;
        // Streaming exports need sherpa-onnx's 0.66 s tail silence so
        // the last chunk is emitted; offline exports take the exact
        // utterance length via x_lens and must not be padded.
        const pad: usize = if (self.offline_ctc) 0 else @intFromFloat(self.cfg.tail_padding * 16000.0);
        const padded = alloc.alloc(f32, samples.len + pad) catch return error.OutOfMemory;
        @memcpy(padded[0..samples.len], samples);
        @memset(padded[samples.len..], 0);
        const mel = melmod.computeLogMel(alloc, padded, zipformer.kaldiMelParams(self.cfg.feature_dim)) catch |e| return e;
        const enc = try self.runEncoderChunks(alloc, mel.data, mel.frames);
        if (self.cfg.is_ctc) {
            const fd: usize = self.enc_out_dim;
            const n = enc.len / fd;
            const ids = alloc.alloc(u32, n) catch return error.OutOfMemory;
            for (0..n) |t| {
                const row = enc[t * fd ..][0..fd];
                var best: u32 = 0;
                var best_v: f32 = row[0];
                for (row[1..], 1..) |v, j| {
                    if (v > best_v) {
                        best_v = v;
                        best = @intCast(j);
                    }
                }
                ids[t] = best;
            }
            return ctcGreedy(alloc, ids, self.cfg.blank_id);
        }
        const n_enc = enc.len / self.enc_dim;

        const ctx = alloc.alloc(i64, self.cfg.context_size) catch return error.OutOfMemory;
        for (ctx, 0..) |*v, i| v.* = if (i + 1 == ctx.len) self.cfg.blank_id else -1;
        const dec_buf = alloc.alloc(f32, self.dec_dim) catch return error.OutOfMemory;
        try self.runDecoder(alloc, ctx, dec_buf);
        const logits = alloc.alloc(f32, self.cfg.vocab_size) catch return error.OutOfMemory;
        var ids: std.ArrayList(u32) = .empty;
        const hot_trie: ?common.HotwordTrie = if (params.hotword_seqs.len > 0 and params.hotword_boost != 0)
            try common.HotwordTrie.build(alloc, params.hotword_seqs)
        else
            null;
        var active_buf: [256]u32 = undefined;
        var next_buf: [256]u32 = undefined;
        var active_len: usize = 1;
        active_buf[0] = 0;
        for (0..n_enc) |t| {
            try self.runJoiner(alloc, enc[t * self.enc_dim ..][0..self.enc_dim], dec_buf, logits);
            if (hot_trie) |trie| trie.boost(active_buf[0..active_len], logits, params.hotword_boost);
            var best: u32 = 0;
            var best_v: f32 = logits[0];
            for (logits[1..], 1..) |v, j| {
                if (v > best_v) {
                    best_v = v;
                    best = @intCast(j);
                }
            }
            if (best == self.cfg.blank_id) continue;
            ids.append(alloc, best) catch return error.OutOfMemory;
            if (hot_trie) |trie| {
                const nl = trie.advance(active_buf[0..active_len], best, next_buf[0..]);
                @memcpy(active_buf[0..nl], next_buf[0..nl]);
                active_len = nl;
            }
            for (1..ctx.len) |i| ctx[i - 1] = ctx[i];
            ctx[ctx.len - 1] = best;
            try self.runDecoder(alloc, ctx, dec_buf);
        }
        return ids.toOwnedSlice(alloc) catch return error.OutOfMemory;
    }
};
