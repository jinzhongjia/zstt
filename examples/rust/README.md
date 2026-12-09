# Rust 通过 FFI 引用 zstt C ABI

无需 bindgen 即可手写 `extern "C"` 声明（与 `include/zstt.h` 一一对应）：

```rust
use std::ffi::{c_char, c_float, c_int, c_uint, c_void, CString};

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

`build.rs` 输出链接路径：

```rust
fn main() {
    println!("cargo:rustc-link-search=native=../../zig-out/lib");
    println!("cargo:rustc-link-lib=zstt");
}
```

错误码常量与头文件一致（`ZSTT_OK=0`；`4`=权重损坏、`7`=缺少特殊 token 等）；
`*out_text` 由 `zstt_free_text` 释放。
