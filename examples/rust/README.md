# Rust FFI via the zstt C ABI

Hand-written `extern "C"` declarations matching `include/zstt.h`:

```rust
use std::ffi::{c_char, c_float, c_int, c_uint, c_void};

#[repr(C)]
pub struct Options {
    pub threads: u32,
    pub max_new_tokens: i32,
    pub repetition_penalty: f32,
}

extern "C" {
    fn zstt_version() *const c_char;
    fn zstt_engine_create_with_options(
        path: *const c_char,
        options: *const Options,
        out: *mut *mut c_void,
    ) -> c_int;
    fn zstt_engine_destroy(engine: *mut c_void);
    fn zstt_transcribe_pcm(
        engine: *mut c_void,
        samples: *const c_float,
        count: usize,
        sample_rate: u32,
        out_text: *mut *mut c_char,
    ) -> c_int;
    fn zstt_free_text(text: *mut c_char);
}
```

`build.rs`:

```rust
fn main() {
    println!("cargo:rustc-link-search=native=../../zig-out/lib");
    println!("cargo:rustc-link-lib=zstt");
}
```

Error codes match the header (`ZSTT_OK=0`, `4`=corrupt model,
`7`=missing special token). Release `*out_text` with `zstt_free_text`.
