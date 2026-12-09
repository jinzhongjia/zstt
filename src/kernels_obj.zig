//! 按架构单独编译的内核对象入口：强制分析 kernels.zig 全部声明（逐 ISA 类型检查）。
comptime {
    _ = @import("kernels/kernels.zig");
}
