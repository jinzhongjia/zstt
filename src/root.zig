const std = @import("std");
const build_options = @import("build_options");

pub const version = build_options.version;

pub const kernels = @import("kernels/kernels.zig");
pub const dispatch = @import("kernels/dispatch.zig");

pub const engine = @import("models/engine.zig");
pub const funasr_nano = @import("models/funasr_nano.zig");
pub const omniasr_transcribe = @import("models/omniasr.zig").transcribe;
pub const moonshine = @import("models/moonshine.zig");
pub const whisper_align = @import("models/whisper_align.zig");
pub const moonshine_stream = @import("models/moonshine_stream.zig");
pub const safetensors = @import("loader/safetensors.zig");
pub const torchzip = @import("loader/torchzip.zig");
pub const onnx = @import("loader/onnx.zig");
pub const onnx_run = @import("loader/onnx_run.zig");
pub const onnxpack = @import("loader/onnxpack.zig");
pub const gguf = @import("loader/gguf.zig");
pub const zpack = @import("loader/zpack.zig");
pub const config_mod = @import("loader/config.zig");
pub const json_mod = @import("loader/json.zig");
pub const dtype = @import("loader/dtype.zig");
pub const wav = @import("frontend/wav.zig");
pub const fft = @import("frontend/fft.zig");
pub const mel = @import("frontend/mel.zig");
pub const torch_rng = @import("frontend/torch_rng.zig");
pub const tokenizer_mod = @import("tokenizer/tokenizer.zig");
pub const platform = @import("platform/platform.zig");

export fn zstt_version() [*:0]const u8 {
    const s: [*:0]const u8 = "0.1.0";
    return s;
}

const CEngine = engine.CEngine;

export fn zstt_engine_create(model_path: [*:0]const u8, out_engine: *?*CEngine) i32 {
    return engine.cCreate(model_path, null, out_engine);
}

export fn zstt_engine_create_with_options(
    model_path: [*:0]const u8,
    options: ?*const engine.COptions,
    out_engine: *?*CEngine,
) i32 {
    return engine.cCreate(model_path, options, out_engine);
}

export fn zstt_engine_destroy(eng: ?*CEngine) void {
    engine.cDestroy(eng);
}

export fn zstt_transcribe_pcm(
    eng: ?*CEngine,
    samples: [*]const f32,
    sample_count: usize,
    sample_rate: u32,
    out_text: *?[*:0]u8,
) i32 {
    return engine.cTranscribePcm(eng, samples, sample_count, sample_rate, out_text);
}

export fn zstt_stream_create(eng: ?*CEngine, out_stream: ?*?*engine.CStream) i32 {
    return engine.cStreamCreate(eng, out_stream);
}

export fn zstt_stream_destroy(stream: ?*engine.CStream) void {
    engine.cStreamDestroy(stream);
}

export fn zstt_stream_feed_pcm(stream: ?*engine.CStream, samples: ?[*]const f32, sample_count: usize, sample_rate: u32) i32 {
    return engine.cStreamFeed(stream, samples, sample_count, sample_rate);
}

export fn zstt_stream_partial(stream: ?*engine.CStream, out_text: ?*?[*:0]u8) i32 {
    return engine.cStreamPartial(stream, out_text);
}

export fn zstt_stream_finalize(stream: ?*engine.CStream, out_text: ?*?[*:0]u8) i32 {
    return engine.cStreamFinalize(stream, out_text);
}

export fn zstt_free_text(text: ?[*:0]u8) void {
    engine.cFreeText(text);
}

test {
    std.testing.refAllDecls(@This());
}
