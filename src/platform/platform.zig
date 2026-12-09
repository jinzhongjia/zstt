//! 平台文件映射：POSIX mmap / Windows CreateFileMapping+MapViewOfFile /
//! WASI 读入缓冲 / freestanding 不支持（走外部传入内存 API）。
const std = @import("std");
const builtin = @import("builtin");

pub const cpu = @import("cpu.zig");

pub const Mapped = struct {
    bytes: []const u8,
    alloc_owned: ?[]u8 = null,
    mmap_ptr: ?[*]align(std.heap.page_size_min) u8 = null,
    win_view: ?*anyopaque = null,
    win_mapping: ?std.os.windows.HANDLE = null,

    pub fn deinit(self: *Mapped, alloc: std.mem.Allocator) void {
        if (builtin.os.tag == .windows) {
            if (self.win_view) |v| _ = UnmapViewOfFile(v);
            if (self.win_mapping) |h| _ = CloseHandle(h);
        } else if (comptime builtin.cpu.arch != .wasm32) {
            if (self.mmap_ptr) |p| {
                const slice: []align(std.heap.page_size_min) u8 = p[0..self.bytes.len];
                std.posix.munmap(slice);
            }
        }
        if (self.alloc_owned) |b| alloc.free(b);
        self.* = undefined;
    }
};

// freestanding/wasi 上 std.posix 不可用（无 errno 等），错误集不引用其类型。
const MMapErrSet = if (builtin.cpu.arch == .wasm32) error{} else std.posix.MMapError;
pub const MapError = error{
    FileNotFound,
    AccessDenied,
    UnsupportedPlatform,
    OutOfMemory,
    IoFailure,
} || std.Io.File.OpenError || std.Io.File.StatError || MMapErrSet;

pub fn mapFile(io: std.Io, alloc: std.mem.Allocator, path: []const u8) MapError!Mapped {
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    switch (builtin.os.tag) {
        .freestanding => return error.UnsupportedPlatform,
        .wasi => {
            const st = try file.stat(io);
            const size: usize = @intCast(st.size);
            const buf = try alloc.alloc(u8, size);
            errdefer alloc.free(buf);
            _ = file.readPositionalAll(io, buf, 0) catch return error.IoFailure;
            return .{ .bytes = buf, .alloc_owned = buf };
        },
        .windows => {
            const st = try file.stat(io);
            const size: usize = @intCast(st.size);
            if (size == 0) return .{ .bytes = &.{} };
            const mapping = CreateFileMappingW(file.handle, null, PAGE_READONLY, 0, 0, null) orelse return error.IoFailure;
            errdefer _ = CloseHandle(mapping);
            const view = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0) orelse return error.IoFailure;
            return .{
                .bytes = @as([*]const u8, @ptrCast(view))[0..size],
                .win_view = view,
                .win_mapping = mapping,
            };
        },
        else => {
            if (comptime builtin.cpu.arch == .wasm32) return error.UnsupportedPlatform;
            const st = try file.stat(io);
            const size: usize = @intCast(st.size);
            if (size == 0) return .{ .bytes = &.{} };
            const fd: std.posix.fd_t = @intCast(file.handle);
            const mapped = try std.posix.mmap(null, size, .{ .READ = true }, .{ .TYPE = .PRIVATE }, fd, 0);
            return .{ .bytes = mapped, .mmap_ptr = mapped.ptr };
        },
    }
}

pub fn readFileAlloc(io: std.Io, alloc: std.mem.Allocator, path: []const u8) MapError![]u8 {
    var m = try mapFile(io, alloc, path);
    defer m.deinit(alloc);
    return alloc.dupe(u8, m.bytes) catch return error.OutOfMemory;
}

// Windows extern（std 未提供这些绑定，平台层自备声明；仅 Windows 目标引用）。
extern "kernel32" fn CreateFileMappingW(
    h_file: std.os.windows.HANDLE,
    lp_attributes: ?*anyopaque,
    protect: u32,
    max_size_high: u32,
    max_size_low: u32,
    name: ?[*:0]const u16,
) callconv(.winapi) ?std.os.windows.HANDLE;
extern "kernel32" fn MapViewOfFile(
    h_mapping: std.os.windows.HANDLE,
    access: u32,
    offset_high: u32,
    offset_low: u32,
    num_bytes: usize,
) callconv(.winapi) ?*anyopaque;
extern "kernel32" fn UnmapViewOfFile(lp_base: *anyopaque) callconv(.winapi) std.os.windows.BOOL;
extern "kernel32" fn CloseHandle(h: std.os.windows.HANDLE) callconv(.winapi) std.os.windows.BOOL;

const PAGE_READONLY: u32 = 0x02;
const FILE_MAP_READ: u32 = 0x0004;

test "cpu detect runs" {
    const f = cpu.detect();
    _ = f;
    try std.testing.expect(true);
}
