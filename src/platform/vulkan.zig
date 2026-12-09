const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");

pub const supported: bool = build_options.enable_vulkan and blk: {
    break :blk switch (builtin.os.tag) {
        .linux => builtin.link_libc and builtin.link_mode == .dynamic,
        .macos, .windows => true,
        else => false,
    };
};

const VkResult = i32;
const VkInstance = *allowzero opaque {};
const VkPhysicalDevice = *allowzero opaque {};
const VkDevice = *allowzero opaque {};
const VkQueue = *allowzero opaque {};
const VkBuffer = *allowzero opaque {};
const VkDeviceMemory = *allowzero opaque {};
const VkShaderModule = *allowzero opaque {};
const VkPipeline = *allowzero opaque {};
const VkPipelineLayout = *allowzero opaque {};
const VkDescriptorSetLayout = *allowzero opaque {};
const VkDescriptorSet = *allowzero opaque {};
const VkDescriptorPool = *allowzero opaque {};
const VkCommandPool = *allowzero opaque {};
const VkCommandBuffer = *allowzero opaque {};

const ST_APPLICATION_INFO: u32 = 0;
const ST_INSTANCE_CREATE_INFO: u32 = 1;
const ST_DEVICE_QUEUE_CREATE_INFO: u32 = 2;
const ST_DEVICE_CREATE_INFO: u32 = 3;
const ST_SUBMIT_INFO: u32 = 4;
const ST_MEMORY_ALLOCATE_INFO: u32 = 5;
const ST_BUFFER_CREATE_INFO: u32 = 12;
const ST_SHADER_MODULE_CREATE_INFO: u32 = 16;
const ST_PIPELINE_SHADER_STAGE_CREATE_INFO: u32 = 18;
const ST_COMPUTE_PIPELINE_CREATE_INFO: u32 = 29;
const ST_PIPELINE_LAYOUT_CREATE_INFO: u32 = 30;
const ST_DESCRIPTOR_SET_LAYOUT_CREATE_INFO: u32 = 32;
const ST_DESCRIPTOR_POOL_CREATE_INFO: u32 = 33;
const ST_DESCRIPTOR_SET_ALLOCATE_INFO: u32 = 34;
const ST_WRITE_DESCRIPTOR_SET: u32 = 35;
const ST_COMMAND_POOL_CREATE_INFO: u32 = 39;
const ST_COMMAND_BUFFER_ALLOCATE_INFO: u32 = 40;
const ST_COMMAND_BUFFER_BEGIN_INFO: u32 = 42;
const ST_BUFFER_MEMORY_BARRIER: u32 = 44;
const ST_MAPPED_MEMORY_RANGE: u32 = 6;

const VkApplicationInfo = extern struct {
    s_type: u32,
    p_next: ?*anyopaque,
    p_application_name: [*:0]const u8,
    application_version: u32,
    p_engine_name: [*:0]const u8,
    engine_version: u32,
    api_version: u32,
};
const VkInstanceCreateInfo = extern struct {
    s_type: u32,
    p_next: ?*anyopaque,
    flags: u32,
    p_application_info: *const VkApplicationInfo,
    enabled_layer_count: u32,
    pp_enabled_layer_names: [*]const [*:0]const u8,
    enabled_extension_count: u32,
    pp_enabled_extensions: [*]const [*:0]const u8,
};
const VkDeviceQueueCreateInfo = extern struct {
    s_type: u32,
    p_next: ?*anyopaque,
    flags: u32,
    queue_family_index: u32,
    queue_count: u32,
    p_queue_priorities: *const f32,
};
const VkDeviceCreateInfo = extern struct {
    s_type: u32,
    p_next: ?*anyopaque,
    flags: u32,
    queue_create_info_count: u32,
    p_queue_create_infos: *const VkDeviceQueueCreateInfo,
    enabled_layer_count: u32,
    pp_enabled_layer_names: [*]const [*:0]const u8,
    enabled_extension_count: u32,
    pp_enabled_extensions: [*]const [*:0]const u8,
    p_enabled_features: ?*anyopaque,
};
const VkBufferCreateInfo = extern struct {
    s_type: u32,
    p_next: ?*anyopaque,
    flags: u32,
    size: u64,
    usage: u32,
    sharing_mode: u32,
    queue_family_index_count: u32,
    p_queue_family_indices: [*]const u32,
};
const VkMemoryRequirements = extern struct {
    size: u64,
    alignment: u64,
    memory_type_bits: u32,
};
const VkMemoryAllocateInfo = extern struct {
    s_type: u32,
    p_next: ?*anyopaque,
    allocation_size: u64,
    memory_type_index: u32,
};
const VkShaderModuleCreateInfo = extern struct {
    s_type: u32,
    p_next: ?*anyopaque,
    flags: u32,
    code_size: usize,
    p_code: [*]const u32,
};
const VkDescriptorSetLayoutBinding = extern struct {
    binding: u32,
    descriptor_type: u32,
    descriptor_count: u32,
    stage_flags: u32,
    p_immutable_samplers: ?*anyopaque,
};
const VkDescriptorSetLayoutCreateInfo = extern struct {
    s_type: u32,
    p_next: ?*anyopaque,
    flags: u32,
    binding_count: u32,
    p_bindings: *const VkDescriptorSetLayoutBinding,
};
const VkPushConstantRange = extern struct {
    stage_flags: u32,
    offset: u32,
    size: u32,
};
const VkPipelineLayoutCreateInfo = extern struct {
    s_type: u32,
    p_next: ?*anyopaque,
    flags: u32,
    set_layout_count: u32,
    p_set_layouts: [*]const VkDescriptorSetLayout,
    push_constant_range_count: u32,
    p_push_constant_ranges: *const VkPushConstantRange,
};
const VkPipelineShaderStageCreateInfo = extern struct {
    s_type: u32,
    p_next: ?*anyopaque,
    flags: u32,
    stage: u32,
    module: VkShaderModule,
    p_name: [*:0]const u8,
    p_specialization_info: ?*anyopaque,
};
const VkComputePipelineCreateInfo = extern struct {
    s_type: u32,
    p_next: ?*anyopaque,
    flags: u32,
    stage: VkPipelineShaderStageCreateInfo,
    layout: VkPipelineLayout,
    base_pipeline_handle: VkPipeline,
    base_pipeline_index: i32,
};
const VkDescriptorPoolSize = extern struct {
    ty: u32,
    descriptor_count: u32,
};
const VkDescriptorPoolCreateInfo = extern struct {
    s_type: u32,
    p_next: ?*anyopaque,
    flags: u32,
    max_sets: u32,
    pool_size_count: u32,
    p_pool_sizes: *const VkDescriptorPoolSize,
};
const VkDescriptorSetAllocateInfo = extern struct {
    s_type: u32,
    p_next: ?*anyopaque,
    descriptor_pool: VkDescriptorPool,
    set_layout_count: u32,
    p_set_layouts: *const VkDescriptorSetLayout,
};
const VkDescriptorBufferInfo = extern struct {
    buffer: VkBuffer,
    offset: u64,
    range: u64,
};
const VkWriteDescriptorSet = extern struct {
    s_type: u32,
    p_next: ?*anyopaque,
    dst_set: VkDescriptorSet,
    dst_binding: u32,
    dst_array_element: u32,
    descriptor_count: u32,
    descriptor_type: u32,
    p_image_info: ?*anyopaque,
    p_buffer_info: *const VkDescriptorBufferInfo,
    p_texel_buffer_view: ?*anyopaque,
};
const VkCommandPoolCreateInfo = extern struct {
    s_type: u32,
    p_next: ?*anyopaque,
    flags: u32,
    queue_family_index: u32,
};
const VkCommandBufferAllocateInfo = extern struct {
    s_type: u32,
    p_next: ?*anyopaque,
    command_pool: VkCommandPool,
    level: u32,
    command_buffer_count: u32,
};
const VkBufferMemoryBarrier = extern struct {
    s_type: u32,
    p_next: ?*anyopaque,
    src_access_mask: u32,
    dst_access_mask: u32,
    src_queue_family_index: u32,
    dst_queue_family_index: u32,
    buffer: VkBuffer,
    offset: u64,
    size: u64,
};
const VkCommandBufferBeginInfo = extern struct {
    s_type: u32,
    p_next: ?*anyopaque,
    flags: u32,
    p_inheritance_info: ?*anyopaque,
};
const VkMappedMemoryRange = extern struct {
    s_type: u32,
    p_next: ?*anyopaque,
    memory: VkDeviceMemory,
    offset: u64,
    size: u64,
};
const VkSubmitInfo = extern struct {
    s_type: u32,
    p_next: ?*anyopaque,
    wait_semaphore_count: u32,
    p_wait_semaphores: [*]const VkQueue,
    p_wait_dst_stage_mask: [*]const u32,
    command_buffer_count: u32,
    p_command_buffers: *const VkCommandBuffer,
    signal_semaphore_count: u32,
    p_signal_semaphores: [*]const VkQueue,
};

const VK_SUCCESS: VkResult = 0;
const QUEUE_COMPUTE: u32 = 0x2;
const BUFFER_USAGE_TRANSFER_SRC: u32 = 0x1;
const BUFFER_USAGE_TRANSFER_DST: u32 = 0x2;
const BUFFER_USAGE_STORAGE: u32 = 0x20;
const MEMORY_HOST_VISIBLE: u32 = 0x2;
const MEMORY_HOST_COHERENT: u32 = 0x4;
const MEMORY_HOST_CACHED: u32 = 0x8;
const STAGE_COMPUTE: u32 = 0x20;
const STAGE_HOST: u32 = 0x2000;
const STAGE_COMPUTE_SHADER: u32 = 0x800;
const ACCESS_SHADER_READ: u32 = 0x20;
const ACCESS_SHADER_WRITE: u32 = 0x40;
const ACCESS_HOST_READ: u32 = 0x2000;
const ACCESS_HOST_WRITE: u32 = 0x4000;
const DESC_STORAGE_BUFFER: u32 = 7;
const WHOLE_SIZE: u64 = 0xFFFFFFFFFFFFFFFF;

const FnCreateBuffer = *const fn (VkDevice, *const VkBufferCreateInfo, ?*anyopaque, *VkBuffer) callconv(.c) VkResult;
const FnGetBufferReq = *const fn (VkDevice, VkBuffer, *VkMemoryRequirements) callconv(.c) void;
const FnAllocateMemory = *const fn (VkDevice, *const VkMemoryAllocateInfo, ?*anyopaque, *VkDeviceMemory) callconv(.c) VkResult;
const FnBindBuffer = *const fn (VkDevice, VkBuffer, VkDeviceMemory, u64) callconv(.c) VkResult;
const FnMapMemory = *const fn (VkDevice, VkDeviceMemory, u64, u64, u32, *?*anyopaque) callconv(.c) VkResult;
const FnUnmapMemory = *const fn (VkDevice, VkDeviceMemory) callconv(.c) void;
const FnCreateShader = *const fn (VkDevice, *const VkShaderModuleCreateInfo, ?*anyopaque, *VkShaderModule) callconv(.c) VkResult;
const FnCreateDSL = *const fn (VkDevice, *const VkDescriptorSetLayoutCreateInfo, ?*anyopaque, *VkDescriptorSetLayout) callconv(.c) VkResult;
const FnCreatePipelineLayout = *const fn (VkDevice, *const VkPipelineLayoutCreateInfo, ?*anyopaque, *VkPipelineLayout) callconv(.c) VkResult;
const FnCreateComputePipelines = *const fn (VkDevice, VkPipeline, u32, *const VkComputePipelineCreateInfo, ?*anyopaque, [*]VkPipeline) callconv(.c) VkResult;
const FnCreateDescriptorPool = *const fn (VkDevice, *const VkDescriptorPoolCreateInfo, ?*anyopaque, *VkDescriptorPool) callconv(.c) VkResult;
const FnAllocateDS = *const fn (VkDevice, *const VkDescriptorSetAllocateInfo, [*]VkDescriptorSet) callconv(.c) VkResult;
const FnUpdateDS = *const fn (VkDevice, u32, [*]const VkWriteDescriptorSet, u32, [*]const VkWriteDescriptorSet) callconv(.c) void;
const FnCreateCommandPool = *const fn (VkDevice, *const VkCommandPoolCreateInfo, ?*anyopaque, *VkCommandPool) callconv(.c) VkResult;
const FnAllocateCB = *const fn (VkDevice, *const VkCommandBufferAllocateInfo, [*]VkCommandBuffer) callconv(.c) VkResult;
const FnBeginCB = *const fn (VkCommandBuffer, *const VkCommandBufferBeginInfo) callconv(.c) VkResult;
const FnEndCB = *const fn (VkCommandBuffer) callconv(.c) VkResult;
const FnCmdBindPipeline = *const fn (VkCommandBuffer, u32, VkPipeline) callconv(.c) void;
const FnCmdBindDS = *const fn (VkCommandBuffer, u32, VkPipelineLayout, u32, u32, [*]const VkDescriptorSet, u32, [*]const u32) callconv(.c) void;
const FnCmdPush = *const fn (VkCommandBuffer, VkPipelineLayout, u32, u32, u32, *const anyopaque) callconv(.c) void;
const FnCmdDispatch = *const fn (VkCommandBuffer, u32, u32, u32) callconv(.c) void;
const FnCmdBarrier = *const fn (VkCommandBuffer, u32, u32, u32, u32, *const anyopaque, u32, *const anyopaque, u32, *const anyopaque) callconv(.c) void;
const FnQueueSubmit = *const fn (VkQueue, u32, *const VkSubmitInfo, VkQueue) callconv(.c) VkResult;
const FnQueueWaitIdle = *const fn (VkQueue) callconv(.c) VkResult;
const FnInvalidateRanges = *const fn (VkDevice, u32, *const VkMappedMemoryRange) callconv(.c) VkResult;

const Fns = struct {
    create_buffer: FnCreateBuffer,
    get_req: FnGetBufferReq,
    alloc_mem: FnAllocateMemory,
    bind_buffer: FnBindBuffer,
    map_memory: FnMapMemory,
    unmap_memory: FnUnmapMemory,
    create_shader: FnCreateShader,
    create_dsl: FnCreateDSL,
    create_layout: FnCreatePipelineLayout,
    create_pipelines: FnCreateComputePipelines,
    create_pool: FnCreateDescriptorPool,
    alloc_ds: FnAllocateDS,
    update_ds: FnUpdateDS,
    create_cpool: FnCreateCommandPool,
    alloc_cb: FnAllocateCB,
    begin_cb: FnBeginCB,
    end_cb: FnEndCB,
    cmd_bind_pipeline: FnCmdBindPipeline,
    cmd_bind_ds: FnCmdBindDS,
    cmd_push: FnCmdPush,
    cmd_dispatch: FnCmdDispatch,
    cmd_barrier: FnCmdBarrier,
    queue_submit: FnQueueSubmit,
    queue_wait: FnQueueWaitIdle,
    invalidate: ?FnInvalidateRanges,
};

const BuiltBuf = struct {
    buffer: VkBuffer,
    memory: VkDeviceMemory,
    mapped: [*]u8,
    size: usize,
    cached: bool = false,
    fp: u64 = 0,
};

fn weightFp(bytes: []const u8) u64 {
    var h: u64 = 1469598103934665603;
    const mix = struct {
        fn f(hh: *u64, b: u8) void {
            hh.* ^= b;
            hh.* *%= 1099511628211;
        }
    }.f;
    const head = bytes[0..@min(64, bytes.len)];
    const tail = bytes[bytes.len - @min(64, bytes.len) ..];
    for (head) |b| mix(&h, b);
    for (tail) |b| mix(&h, b);
    h ^= bytes.len;
    return h;
}

const Loader = struct {
    inner: Inner,
    const Inner = if (builtin.os.tag == .windows) *anyopaque else std.DynLib;
    fn open(names: []const []const u8) ?Loader {
        if (comptime builtin.os.tag == .windows) {
            for (names) |n| {
                var wide: [128:0]u16 = undefined;
                if (n.len >= 127) continue;
                for (n, 0..) |c, i| wide[i] = c;
                wide[n.len] = 0;
                if (LoadLibraryW(&wide)) |h| return .{ .inner = h };
            }
            return null;
        } else if (comptime builtin.os.tag == .linux or builtin.os.tag == .macos) {
            for (names) |n| {
                const dyn = std.DynLib.open(n) catch continue;
                return .{ .inner = dyn };
            }
            return null;
        }
        return null;
    }
    fn sym(self: *Loader, name: [*:0]const u8) ?*const anyopaque {
        if (comptime builtin.os.tag == .windows) {
            return GetProcAddress(self.inner, name);
        } else if (comptime builtin.os.tag == .linux or builtin.os.tag == .macos) {
            return self.inner.lookup(*const anyopaque, std.mem.span(name));
        }
        return null;
    }
};

extern "kernel32" fn LoadLibraryW(lp_lib_file_name: [*:0]const u16) callconv(.winapi) ?*anyopaque;
extern "kernel32" fn GetProcAddress(h_module: *anyopaque, lp_proc_name: [*:0]const u8) callconv(.winapi) ?*const anyopaque;

const Gpu = struct {
    lib: Loader,
    instance: VkInstance,
    device: VkDevice,
    queue: VkQueue,
    fns: Fns,
    mem_props: [4096]u8,
    pipeline: VkPipeline,
    pipeline_bf16: VkPipeline,
    pipeline_gemv: VkPipeline,
    layout: VkPipelineLayout,
    dsl: VkDescriptorSetLayout,
    dpool: VkDescriptorPool,
    cmdbuf: VkCommandBuffer,
    cache_a: std.AutoHashMap(usize, BuiltBuf),
    cache_b: std.AutoHashMap(usize, BuiltBuf),
    cache_c: std.AutoHashMap(usize, BuiltBuf),
    cache_w: std.AutoHashMap(usize, BuiltBuf),
    c_pool: std.ArrayList(BuiltBuf) = .empty,
    dset: VkDescriptorSet,
    dset_batch: [8]VkDescriptorSet,
    bt_scratch: []f32 = &.{},
};

var gpu_state: enum { unknown, ready, unavailable } = .unknown;
var gpu: ?Gpu = null;
var gpu_lock = std.atomic.Value(bool).init(false);
var gpu_enabled: bool = true;

pub fn setEnabled(on: bool) void {
    gpu_enabled = on;
}

fn lockGpu() void {
    while (gpu_lock.cmpxchgStrong(false, true, .acquire, .monotonic) != null) std.atomic.spinLoopHint();
}
fn unlockGpu() void {
    gpu_lock.store(false, .release);
}

fn devFn(comptime T: type, get_proc: *const fn (VkDevice, [*:0]const u8) callconv(.c) ?*const anyopaque, get_inst_proc: *const fn (VkInstance, [*:0]const u8) callconv(.c) ?*const anyopaque, inst: VkInstance, dev: VkDevice, name: [*:0]const u8) ?T {
    if (get_proc(dev, name)) |p| return @ptrCast(@alignCast(p));
    if (get_inst_proc(inst, name)) |p| return @ptrCast(@alignCast(p));
    return null;
}

fn findMemoryType(mem_props: []const u8, type_bits: u32, want: u32) ?u32 {
    const type_count = std.mem.readInt(u32, mem_props[0..4], .little);
    var i: u32 = 0;
    while (i < type_count and i < 32) : (i += 1) {
        if (type_bits & (@as(u32, 1) << @intCast(i)) == 0) continue;
        const flags = std.mem.readInt(u32, mem_props[4 + i * 8 ..][0..4], .little);
        if (flags & want == want) return i;
    }
    return null;
}

fn initGpu(alloc: std.mem.Allocator) ?Gpu {
    if (!supported or !gpu_enabled) return null;
    const names = [_][]const u8{ "libvulkan.so.1", "libvulkan.dylib", "/opt/homebrew/lib/libvulkan.dylib", "/usr/local/lib/libvulkan.dylib", "vulkan-1.dll" };
    var l = Loader.open(&names) orelse return null;
    const sym = struct {
        fn f(comptime T: type, loader: *Loader, name: [*:0]const u8) ?T {
            const p = loader.sym(name) orelse return null;
            return @ptrCast(@alignCast(p));
        }
    }.f;
    const FnCreateInstance = *const fn (*const VkInstanceCreateInfo, ?*anyopaque, *VkInstance) callconv(.c) VkResult;
    const FnEnumerate = *const fn (VkInstance, *u32, ?[*]VkPhysicalDevice) callconv(.c) VkResult;
    const FnGetProps = *const fn (VkPhysicalDevice, [*]u8) callconv(.c) void;
    const FnGetQueueFamilies = *const fn (VkPhysicalDevice, *u32, ?[*]u8) callconv(.c) void;
    const FnCreateDevice = *const fn (VkPhysicalDevice, *const VkDeviceCreateInfo, ?*anyopaque, *VkDevice) callconv(.c) VkResult;
    const FnGetDeviceQueue = *const fn (VkDevice, u32, u32, *VkQueue) callconv(.c) void;
    const create_instance = sym(FnCreateInstance, &l, "vkCreateInstance") orelse return null;
    const enumerate = sym(FnEnumerate, &l, "vkEnumeratePhysicalDevices") orelse return null;
    const get_props = sym(FnGetProps, &l, "vkGetPhysicalDeviceProperties") orelse return null;
    const get_mem_props = sym(FnGetProps, &l, "vkGetPhysicalDeviceMemoryProperties") orelse return null;
    const get_qfams = sym(FnGetQueueFamilies, &l, "vkGetPhysicalDeviceQueueFamilyProperties") orelse return null;
    const create_device = sym(FnCreateDevice, &l, "vkCreateDevice") orelse return null;
    const get_queue = sym(FnGetDeviceQueue, &l, "vkGetDeviceQueue") orelse return null;
    const get_dev_proc = sym(*const fn (VkDevice, [*:0]const u8) callconv(.c) ?*const anyopaque, &l, "vkGetDeviceProcAddr") orelse return null;
    const get_inst_proc = sym(*const fn (VkInstance, [*:0]const u8) callconv(.c) ?*const anyopaque, &l, "vkGetInstanceProcAddr") orelse return null;

    const app_info = VkApplicationInfo{
        .s_type = ST_APPLICATION_INFO,
        .p_next = null,
        .p_application_name = "zstt",
        .application_version = 0,
        .p_engine_name = "zstt",
        .engine_version = 0,
        .api_version = (1 << 22),
    };
    const portability_ext: [*:0]const u8 = "VK_KHR_portability_enumeration";
    const exts = [_][*:0]const u8{portability_ext};
    var ici = VkInstanceCreateInfo{
        .s_type = ST_INSTANCE_CREATE_INFO,
        .p_next = null,
        .flags = 0x1,
        .p_application_info = &app_info,
        .enabled_layer_count = 0,
        .pp_enabled_layer_names = undefined,
        .enabled_extension_count = 1,
        .pp_enabled_extensions = &exts,
    };
    var inst: VkInstance = undefined;
    if (create_instance(&ici, null, &inst) != VK_SUCCESS) {
        ici.flags = 0;
        ici.enabled_extension_count = 0;
        ici.pp_enabled_extensions = undefined;
        if (create_instance(&ici, null, &inst) != VK_SUCCESS) return null;
    }
    var dev_count: u32 = 0;
    if (enumerate(inst, &dev_count, null) != VK_SUCCESS or dev_count == 0) return null;
    const devs = alloc.alloc(VkPhysicalDevice, dev_count) catch return null;
    defer alloc.free(devs);
    if (enumerate(inst, &dev_count, @ptrCast(devs.ptr)) != VK_SUCCESS) return null;

    var best_dev: ?VkPhysicalDevice = null;
    var best_score: i32 = -1;
    var best_family: u32 = 0;
    for (devs) |dev| {
        if (@intFromPtr(dev) == 0) continue;
        var props: [4096]u8 = undefined;
        get_props(dev, &props);
        const dev_type = std.mem.readInt(u32, props[16..][0..4], .little);
        var qcount: u32 = 0;
        get_qfams(dev, &qcount, null);
        if (qcount == 0) continue;
        const qprops = alloc.alloc(u8, qcount * 24) catch continue;
        defer alloc.free(qprops);
        get_qfams(dev, &qcount, qprops.ptr);
        var fam: u32 = 0;
        var found = false;
        while (fam < qcount) : (fam += 1) {
            const flags = std.mem.readInt(u32, qprops[fam * 24 ..][0..4], .little);
            if (flags & QUEUE_COMPUTE != 0) {
                found = true;
                break;
            }
        }
        if (!found) continue;
        const score: i32 = switch (dev_type) {
            2 => 3,
            1 => 2,
            3 => 1,
            else => 0,
        };
        if (score > best_score) {
            best_score = score;
            best_dev = dev;
            best_family = fam;
        }
    }
    const phys = best_dev orelse return null;
    const prio: f32 = 1.0;
    const qci = VkDeviceQueueCreateInfo{
        .s_type = ST_DEVICE_QUEUE_CREATE_INFO,
        .p_next = null,
        .flags = 0,
        .queue_family_index = best_family,
        .queue_count = 1,
        .p_queue_priorities = &prio,
    };
    const dci = VkDeviceCreateInfo{
        .s_type = ST_DEVICE_CREATE_INFO,
        .p_next = null,
        .flags = 0,
        .queue_create_info_count = 1,
        .p_queue_create_infos = &qci,
        .enabled_layer_count = 0,
        .pp_enabled_layer_names = undefined,
        .enabled_extension_count = 0,
        .pp_enabled_extensions = undefined,
        .p_enabled_features = null,
    };
    var device: VkDevice = undefined;
    if (create_device(phys, &dci, null, &device) != VK_SUCCESS) return null;
    var queue: VkQueue = undefined;
    get_queue(device, best_family, 0, &queue);

    const fns = Fns{
        .create_buffer = devFn(FnCreateBuffer, get_dev_proc, get_inst_proc, inst, device, "vkCreateBuffer") orelse return null,
        .get_req = devFn(FnGetBufferReq, get_dev_proc, get_inst_proc, inst, device, "vkGetBufferMemoryRequirements") orelse return null,
        .alloc_mem = devFn(FnAllocateMemory, get_dev_proc, get_inst_proc, inst, device, "vkAllocateMemory") orelse return null,
        .bind_buffer = devFn(FnBindBuffer, get_dev_proc, get_inst_proc, inst, device, "vkBindBufferMemory") orelse return null,
        .map_memory = devFn(FnMapMemory, get_dev_proc, get_inst_proc, inst, device, "vkMapMemory") orelse return null,
        .unmap_memory = devFn(FnUnmapMemory, get_dev_proc, get_inst_proc, inst, device, "vkUnmapMemory") orelse return null,
        .create_shader = devFn(FnCreateShader, get_dev_proc, get_inst_proc, inst, device, "vkCreateShaderModule") orelse return null,
        .create_dsl = devFn(FnCreateDSL, get_dev_proc, get_inst_proc, inst, device, "vkCreateDescriptorSetLayout") orelse return null,
        .create_layout = devFn(FnCreatePipelineLayout, get_dev_proc, get_inst_proc, inst, device, "vkCreatePipelineLayout") orelse return null,
        .create_pipelines = devFn(FnCreateComputePipelines, get_dev_proc, get_inst_proc, inst, device, "vkCreateComputePipelines") orelse return null,
        .create_pool = devFn(FnCreateDescriptorPool, get_dev_proc, get_inst_proc, inst, device, "vkCreateDescriptorPool") orelse return null,
        .alloc_ds = devFn(FnAllocateDS, get_dev_proc, get_inst_proc, inst, device, "vkAllocateDescriptorSets") orelse return null,
        .update_ds = devFn(FnUpdateDS, get_dev_proc, get_inst_proc, inst, device, "vkUpdateDescriptorSets") orelse return null,
        .create_cpool = devFn(FnCreateCommandPool, get_dev_proc, get_inst_proc, inst, device, "vkCreateCommandPool") orelse return null,
        .alloc_cb = devFn(FnAllocateCB, get_dev_proc, get_inst_proc, inst, device, "vkAllocateCommandBuffers") orelse return null,
        .begin_cb = devFn(FnBeginCB, get_dev_proc, get_inst_proc, inst, device, "vkBeginCommandBuffer") orelse return null,
        .end_cb = devFn(FnEndCB, get_dev_proc, get_inst_proc, inst, device, "vkEndCommandBuffer") orelse return null,
        .cmd_bind_pipeline = devFn(FnCmdBindPipeline, get_dev_proc, get_inst_proc, inst, device, "vkCmdBindPipeline") orelse return null,
        .cmd_bind_ds = devFn(FnCmdBindDS, get_dev_proc, get_inst_proc, inst, device, "vkCmdBindDescriptorSets") orelse return null,
        .cmd_push = devFn(FnCmdPush, get_dev_proc, get_inst_proc, inst, device, "vkCmdPushConstants") orelse return null,
        .cmd_dispatch = devFn(FnCmdDispatch, get_dev_proc, get_inst_proc, inst, device, "vkCmdDispatch") orelse return null,
        .cmd_barrier = devFn(FnCmdBarrier, get_dev_proc, get_inst_proc, inst, device, "vkCmdPipelineBarrier") orelse return null,
        .queue_submit = devFn(FnQueueSubmit, get_dev_proc, get_inst_proc, inst, device, "vkQueueSubmit") orelse return null,
        .queue_wait = devFn(FnQueueWaitIdle, get_dev_proc, get_inst_proc, inst, device, "vkQueueWaitIdle") orelse return null,
        .invalidate = devFn(FnInvalidateRanges, get_dev_proc, get_inst_proc, inst, device, "vkInvalidateMappedMemoryRanges"),
    };

    var mem_props: [4096]u8 = undefined;
    get_mem_props(phys, &mem_props);

    const spv = @embedFile("gemm.spv");
    if (spv.len > 16384) return null;
    var spv_buf: [16384]u8 align(4) = undefined;
    @memcpy(spv_buf[0..spv.len], spv);
    const smci = VkShaderModuleCreateInfo{
        .s_type = ST_SHADER_MODULE_CREATE_INFO,
        .p_next = null,
        .flags = 0,
        .code_size = spv.len,
        .p_code = @ptrCast(&spv_buf),
    };
    var shader: VkShaderModule = undefined;
    if (fns.create_shader(device, &smci, null, &shader) != VK_SUCCESS) return null;
    const bindings = [_]VkDescriptorSetLayoutBinding{
        .{ .binding = 0, .descriptor_type = DESC_STORAGE_BUFFER, .descriptor_count = 1, .stage_flags = STAGE_COMPUTE, .p_immutable_samplers = null },
        .{ .binding = 1, .descriptor_type = DESC_STORAGE_BUFFER, .descriptor_count = 1, .stage_flags = STAGE_COMPUTE, .p_immutable_samplers = null },
        .{ .binding = 2, .descriptor_type = DESC_STORAGE_BUFFER, .descriptor_count = 1, .stage_flags = STAGE_COMPUTE, .p_immutable_samplers = null },
    };
    const dslci = VkDescriptorSetLayoutCreateInfo{
        .s_type = ST_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .p_next = null,
        .flags = 0,
        .binding_count = 3,
        .p_bindings = &bindings[0],
    };
    var dsl: VkDescriptorSetLayout = undefined;
    if (fns.create_dsl(device, &dslci, null, &dsl) != VK_SUCCESS) return null;
    const pcr = VkPushConstantRange{ .stage_flags = STAGE_COMPUTE, .offset = 0, .size = 12 };
    const plci = VkPipelineLayoutCreateInfo{
        .s_type = ST_PIPELINE_LAYOUT_CREATE_INFO,
        .p_next = null,
        .flags = 0,
        .set_layout_count = 1,
        .p_set_layouts = @ptrCast(&dsl),
        .push_constant_range_count = 1,
        .p_push_constant_ranges = &pcr,
    };
    var layout: VkPipelineLayout = undefined;
    if (fns.create_layout(device, &plci, null, &layout) != VK_SUCCESS) return null;
    const stage_info = VkPipelineShaderStageCreateInfo{
        .s_type = ST_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .p_next = null,
        .flags = 0,
        .stage = STAGE_COMPUTE,
        .module = shader,
        .p_name = "main",
        .p_specialization_info = null,
    };
    const pci = VkComputePipelineCreateInfo{
        .s_type = ST_COMPUTE_PIPELINE_CREATE_INFO,
        .p_next = null,
        .flags = 0,
        .stage = stage_info,
        .layout = layout,
        .base_pipeline_handle = @ptrFromInt(0),
        .base_pipeline_index = -1,
    };
    var pipeline: VkPipeline = undefined;
    if (fns.create_pipelines(device, @ptrFromInt(0), 1, &pci, null, @ptrCast(&pipeline)) != VK_SUCCESS) return null;
    const makePipeline = struct {
        fn f(fns2: Fns, dev: VkDevice, lay: VkPipelineLayout, spirv: []const u8) ?VkPipeline {
            if (spirv.len > 16384) return null;
            var code_buf: [16384]u8 align(4) = undefined;
            @memcpy(code_buf[0..spirv.len], spirv);
            const smci2 = VkShaderModuleCreateInfo{
                .s_type = ST_SHADER_MODULE_CREATE_INFO,
                .p_next = null,
                .flags = 0,
                .code_size = spirv.len,
                .p_code = @ptrCast(&code_buf),
            };
            var mod2: VkShaderModule = undefined;
            if (fns2.create_shader(dev, &smci2, null, &mod2) != VK_SUCCESS) return null;
            const stage2 = VkPipelineShaderStageCreateInfo{
                .s_type = ST_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .p_next = null,
                .flags = 0,
                .stage = STAGE_COMPUTE,
                .module = mod2,
                .p_name = "main",
                .p_specialization_info = null,
            };
            const pci2 = VkComputePipelineCreateInfo{
                .s_type = ST_COMPUTE_PIPELINE_CREATE_INFO,
                .p_next = null,
                .flags = 0,
                .stage = stage2,
                .layout = lay,
                .base_pipeline_handle = @ptrFromInt(0),
                .base_pipeline_index = -1,
            };
            var pipe2: VkPipeline = undefined;
            if (fns2.create_pipelines(dev, @ptrFromInt(0), 1, &pci2, null, @ptrCast(&pipe2)) != VK_SUCCESS) return null;
            return pipe2;
        }
    }.f;
    const pipeline_bf16 = makePipeline(fns, device, layout, @embedFile("gemm_bf16.spv")) orelse return null;
    const pipeline_gemv = makePipeline(fns, device, layout, @embedFile("gemv_bf16.spv")) orelse return null;

    const pool_size = VkDescriptorPoolSize{ .ty = DESC_STORAGE_BUFFER, .descriptor_count = 64 };
    const dpci = VkDescriptorPoolCreateInfo{
        .s_type = ST_DESCRIPTOR_POOL_CREATE_INFO,
        .p_next = null,
        .flags = 0,
        .max_sets = 32,
        .pool_size_count = 1,
        .p_pool_sizes = &pool_size,
    };
    var dpool: VkDescriptorPool = undefined;
    if (fns.create_pool(device, &dpci, null, &dpool) != VK_SUCCESS) return null;
    const cpci = VkCommandPoolCreateInfo{
        .s_type = ST_COMMAND_POOL_CREATE_INFO,
        .p_next = null,
        .flags = 0,
        .queue_family_index = best_family,
    };
    var cpool: VkCommandPool = undefined;
    if (fns.create_cpool(device, &cpci, null, &cpool) != VK_SUCCESS) return null;
    const dsai0 = VkDescriptorSetAllocateInfo{
        .s_type = ST_DESCRIPTOR_SET_ALLOCATE_INFO,
        .p_next = null,
        .descriptor_pool = dpool,
        .set_layout_count = 1,
        .p_set_layouts = &dsl,
    };
    var dset0: VkDescriptorSet = undefined;
    if (fns.alloc_ds(device, &dsai0, @ptrCast(&dset0)) != VK_SUCCESS) return null;
    var dset_batch: [8]VkDescriptorSet = undefined;
    for (0..8) |bi| {
        if (fns.alloc_ds(device, &dsai0, @ptrCast(&dset_batch[bi])) != VK_SUCCESS) return null;
    }
    const cbai = VkCommandBufferAllocateInfo{
        .s_type = ST_COMMAND_BUFFER_ALLOCATE_INFO,
        .p_next = null,
        .command_pool = cpool,
        .level = 0,
        .command_buffer_count = 1,
    };
    var cmdbuf: VkCommandBuffer = undefined;
    if (fns.alloc_cb(device, &cbai, @ptrCast(&cmdbuf)) != VK_SUCCESS) return null;

    return .{
        .lib = l,
        .instance = inst,
        .device = device,
        .queue = queue,
        .fns = fns,
        .mem_props = mem_props,
        .pipeline = pipeline,
        .pipeline_bf16 = pipeline_bf16,
        .pipeline_gemv = pipeline_gemv,
        .layout = layout,
        .dsl = dsl,
        .dpool = dpool,
        .cmdbuf = cmdbuf,
        .cache_a = std.AutoHashMap(usize, BuiltBuf).init(alloc),
        .cache_b = std.AutoHashMap(usize, BuiltBuf).init(alloc),
        .cache_c = std.AutoHashMap(usize, BuiltBuf).init(alloc),
        .cache_w = std.AutoHashMap(usize, BuiltBuf).init(alloc),
        .dset = dset0,
        .dset_batch = dset_batch,
    };
}

fn getGpu(alloc: std.mem.Allocator) ?*Gpu {
    _ = alloc;
    if (!supported or !gpu_enabled) return null;
    if (gpu_state == .ready) return &gpu.?;
    if (gpu_state == .unavailable) return null;
    lockGpu();
    defer unlockGpu();
    if (gpu_state == .ready) return &gpu.?;
    if (gpu_state == .unavailable) return null;
    gpu = initGpu(std.heap.page_allocator);
    gpu_state = if (gpu != null) .ready else .unavailable;
    return if (gpu) |*g| g else null;
}

fn invalidateBuf(g: *Gpu, b: BuiltBuf) void {
    if (!b.cached) return;
    const inv = g.fns.invalidate orelse return;
    const range = VkMappedMemoryRange{ .s_type = ST_MAPPED_MEMORY_RANGE, .p_next = null, .memory = b.memory, .offset = 0, .size = b.size };
    _ = inv(g.device, 1, &range);
}

fn getBuffer(g: *Gpu, cache: *std.AutoHashMap(usize, BuiltBuf), size: usize, prefer_cached: bool) ?BuiltBuf {
    if (size == 0) return null;
    if (cache.get(size)) |b| return b;
    const bci = VkBufferCreateInfo{
        .s_type = ST_BUFFER_CREATE_INFO,
        .p_next = null,
        .flags = 0,
        .size = size,
        .usage = BUFFER_USAGE_TRANSFER_SRC | BUFFER_USAGE_TRANSFER_DST | BUFFER_USAGE_STORAGE,
        .sharing_mode = 0,
        .queue_family_index_count = 0,
        .p_queue_family_indices = undefined,
    };
    var buf: VkBuffer = undefined;
    if (g.fns.create_buffer(g.device, &bci, null, &buf) != VK_SUCCESS) return null;
    var reqm: VkMemoryRequirements = undefined;
    g.fns.get_req(g.device, buf, &reqm);
    var cached = false;
    const mt = blk: {
        if (prefer_cached and g.fns.invalidate != null) {
            if (findMemoryType(&g.mem_props, reqm.memory_type_bits, MEMORY_HOST_VISIBLE | MEMORY_HOST_CACHED)) |t| {
                cached = true;
                break :blk t;
            }
        }
        break :blk findMemoryType(&g.mem_props, reqm.memory_type_bits, MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT) orelse return null;
    };
    const mai = VkMemoryAllocateInfo{
        .s_type = ST_MEMORY_ALLOCATE_INFO,
        .p_next = null,
        .allocation_size = reqm.size,
        .memory_type_index = mt,
    };
    var mem: VkDeviceMemory = undefined;
    if (g.fns.alloc_mem(g.device, &mai, null, &mem) != VK_SUCCESS) return null;
    if (g.fns.bind_buffer(g.device, buf, mem, 0) != VK_SUCCESS) return null;
    var mapped_ptr: ?*anyopaque = null;
    if (g.fns.map_memory(g.device, mem, 0, WHOLE_SIZE, 0, &mapped_ptr) != VK_SUCCESS) return null;
    const built = BuiltBuf{ .buffer = buf, .memory = mem, .mapped = @ptrCast(mapped_ptr.?), .size = size, .cached = cached };
    cache.put(size, built) catch {};
    return built;
}

pub fn gemm(alloc: std.mem.Allocator, a: []const align(1) f32, b: []const align(1) f32, c: []align(1) f32, m: usize, k: usize, n: usize) bool {
    if (!supported) return false;
    const g = getGpu(alloc) orelse return false;
    lockGpu();
    defer unlockGpu();
    if (g.bt_scratch.len < k * n) {
        const grown = std.heap.page_allocator.alloc(f32, k * n) catch return false;
        if (g.bt_scratch.len > 0) std.heap.page_allocator.free(g.bt_scratch);
        g.bt_scratch = grown;
    }
    const bt = g.bt_scratch[0..k * n];
    for (0..n) |j| {
        for (0..k) |kk| bt[kk * n + j] = b[j * k + kk];
    }
    const ba = getBuffer(g, &g.cache_a, a.len * 4, false) orelse return false;
    const bb = getBuffer(g, &g.cache_b, bt.len * 4, false) orelse return false;
    const bc = getBuffer(g, &g.cache_c, c.len * 4, true) orelse return false;
    @memcpy(ba.mapped[0..a.len * 4], std.mem.sliceAsBytes(a));
    @memcpy(bb.mapped[0..bt.len * 4], std.mem.sliceAsBytes(bt));
    const dset = g.dset;
    const infos = [_]VkDescriptorBufferInfo{
        .{ .buffer = ba.buffer, .offset = 0, .range = WHOLE_SIZE },
        .{ .buffer = bb.buffer, .offset = 0, .range = WHOLE_SIZE },
        .{ .buffer = bc.buffer, .offset = 0, .range = WHOLE_SIZE },
    };
    var writes: [3]VkWriteDescriptorSet = undefined;
    for (0..3) |i| {
        writes[i] = .{
            .s_type = ST_WRITE_DESCRIPTOR_SET,
            .p_next = null,
            .dst_set = dset,
            .dst_binding = @intCast(i),
            .dst_array_element = 0,
            .descriptor_count = 1,
            .descriptor_type = DESC_STORAGE_BUFFER,
            .p_image_info = null,
            .p_buffer_info = &infos[i],
            .p_texel_buffer_view = null,
        };
    }
    g.fns.update_ds(g.device, 3, &writes, 0, undefined);
    const begin_info = VkCommandBufferBeginInfo{ .s_type = ST_COMMAND_BUFFER_BEGIN_INFO, .p_next = null, .flags = 0x1, .p_inheritance_info = null };
    if (g.fns.begin_cb(g.cmdbuf, &begin_info) != VK_SUCCESS) return false;
    const barriers = [_]VkBufferMemoryBarrier{
        .{ .s_type = ST_BUFFER_MEMORY_BARRIER, .p_next = null, .src_access_mask = ACCESS_HOST_WRITE, .dst_access_mask = ACCESS_SHADER_READ, .src_queue_family_index = 0xFFFFFFFF, .dst_queue_family_index = 0xFFFFFFFF, .buffer = ba.buffer, .offset = 0, .size = WHOLE_SIZE },
        .{ .s_type = ST_BUFFER_MEMORY_BARRIER, .p_next = null, .src_access_mask = ACCESS_HOST_WRITE, .dst_access_mask = ACCESS_SHADER_READ, .src_queue_family_index = 0xFFFFFFFF, .dst_queue_family_index = 0xFFFFFFFF, .buffer = bb.buffer, .offset = 0, .size = WHOLE_SIZE },
    };
    g.fns.cmd_barrier(g.cmdbuf, STAGE_HOST, STAGE_COMPUTE_SHADER, 0, 0, undefined, 2, @ptrCast(&barriers), 0, undefined);
    g.fns.cmd_bind_pipeline(g.cmdbuf, 1, g.pipeline);
    g.fns.cmd_bind_ds(g.cmdbuf, 1, g.layout, 0, 1, @ptrCast(&dset), 0, undefined);
    const pc = [_]u32{ @intCast(m), @intCast(n), @intCast(k) };
    g.fns.cmd_push(g.cmdbuf, g.layout, STAGE_COMPUTE, 0, 12, @ptrCast(&pc));
    g.fns.cmd_dispatch(g.cmdbuf, @intCast((n + 15) / 16), @intCast((m + 31) / 32), 1);
    const out_barrier = VkBufferMemoryBarrier{
        .s_type = ST_BUFFER_MEMORY_BARRIER, .p_next = null, .src_access_mask = ACCESS_SHADER_WRITE, .dst_access_mask = ACCESS_HOST_READ,
        .src_queue_family_index = 0xFFFFFFFF, .dst_queue_family_index = 0xFFFFFFFF, .buffer = bc.buffer, .offset = 0, .size = WHOLE_SIZE,
    };
    g.fns.cmd_barrier(g.cmdbuf, STAGE_COMPUTE_SHADER, STAGE_HOST, 0, 0, undefined, 1, @ptrCast(&out_barrier), 0, undefined);
    if (g.fns.end_cb(g.cmdbuf) != VK_SUCCESS) return false;
    const submit = VkSubmitInfo{
        .s_type = ST_SUBMIT_INFO,
        .p_next = null,
        .wait_semaphore_count = 0,
        .p_wait_semaphores = undefined,
        .p_wait_dst_stage_mask = undefined,
        .command_buffer_count = 1,
        .p_command_buffers = &g.cmdbuf,
        .signal_semaphore_count = 0,
        .p_signal_semaphores = undefined,
    };
    if (g.fns.queue_submit(g.queue, 1, &submit, @ptrFromInt(0)) != VK_SUCCESS) return false;
    if (g.fns.queue_wait(g.queue) != VK_SUCCESS) return false;
    invalidateBuf(g, bc);
    @memcpy(std.mem.sliceAsBytes(c), bc.mapped[0..c.len * 4]);
    return true;
}


fn allocateBuffer(g: *Gpu, size: usize) ?BuiltBuf {
    const bci = VkBufferCreateInfo{
        .s_type = ST_BUFFER_CREATE_INFO,
        .p_next = null,
        .flags = 0,
        .size = size,
        .usage = BUFFER_USAGE_TRANSFER_SRC | BUFFER_USAGE_TRANSFER_DST | BUFFER_USAGE_STORAGE,
        .sharing_mode = 0,
        .queue_family_index_count = 0,
        .p_queue_family_indices = undefined,
    };
    var buf: VkBuffer = undefined;
    if (g.fns.create_buffer(g.device, &bci, null, &buf) != VK_SUCCESS) return null;
    var reqm: VkMemoryRequirements = undefined;
    g.fns.get_req(g.device, buf, &reqm);
    const mt = findMemoryType(&g.mem_props, reqm.memory_type_bits, MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT) orelse return null;
    const mai = VkMemoryAllocateInfo{
        .s_type = ST_MEMORY_ALLOCATE_INFO,
        .p_next = null,
        .allocation_size = reqm.size,
        .memory_type_index = mt,
    };
    var mem: VkDeviceMemory = undefined;
    if (g.fns.alloc_mem(g.device, &mai, null, &mem) != VK_SUCCESS) return null;
    if (g.fns.bind_buffer(g.device, buf, mem, 0) != VK_SUCCESS) return null;
    var mapped_ptr: ?*anyopaque = null;
    if (g.fns.map_memory(g.device, mem, 0, WHOLE_SIZE, 0, &mapped_ptr) != VK_SUCCESS) return null;
    return BuiltBuf{ .buffer = buf, .memory = mem, .mapped = @ptrCast(mapped_ptr.?), .size = size };
}

fn getWeightBuffer(g: *Gpu, host_bytes: []const u8) ?BuiltBuf {
    const key = @intFromPtr(host_bytes.ptr);
    const fp = weightFp(host_bytes);
    if (g.cache_w.get(key)) |b| {
        if (b.size == host_bytes.len and b.fp == fp) return b;
    }
    var b = allocateBuffer(g, host_bytes.len) orelse return null;
    b.fp = fp;
    g.cache_w.put(key, b) catch {};
    @memcpy(b.mapped[0..host_bytes.len], host_bytes);
    return b;
}

fn recordAndSubmit(g: *Gpu, pipe: VkPipeline, a_buf: VkBuffer, b_buf: VkBuffer, c_buf: VkBuffer, pc: []const u32, groups_x: u32, groups_y: u32) bool {
    const begin_info = VkCommandBufferBeginInfo{ .s_type = ST_COMMAND_BUFFER_BEGIN_INFO, .p_next = null, .flags = 0x1, .p_inheritance_info = null };
    if (g.fns.begin_cb(g.cmdbuf, &begin_info) != VK_SUCCESS) return false;
    const barriers = [_]VkBufferMemoryBarrier{
        .{ .s_type = ST_BUFFER_MEMORY_BARRIER, .p_next = null, .src_access_mask = ACCESS_HOST_WRITE, .dst_access_mask = ACCESS_SHADER_READ, .src_queue_family_index = 0xFFFFFFFF, .dst_queue_family_index = 0xFFFFFFFF, .buffer = a_buf, .offset = 0, .size = WHOLE_SIZE },
        .{ .s_type = ST_BUFFER_MEMORY_BARRIER, .p_next = null, .src_access_mask = ACCESS_HOST_WRITE, .dst_access_mask = ACCESS_SHADER_READ, .src_queue_family_index = 0xFFFFFFFF, .dst_queue_family_index = 0xFFFFFFFF, .buffer = b_buf, .offset = 0, .size = WHOLE_SIZE },
    };
    g.fns.cmd_barrier(g.cmdbuf, STAGE_HOST, STAGE_COMPUTE_SHADER, 0, 0, undefined, 2, @ptrCast(&barriers), 0, undefined);
    g.fns.cmd_bind_pipeline(g.cmdbuf, 1, pipe);
    g.fns.cmd_bind_ds(g.cmdbuf, 1, g.layout, 0, 1, @ptrCast(&g.dset), 0, undefined);
    g.fns.cmd_push(g.cmdbuf, g.layout, STAGE_COMPUTE, 0, @intCast(pc.len * 4), @ptrCast(pc.ptr));
    g.fns.cmd_dispatch(g.cmdbuf, groups_x, groups_y, 1);
    const out_barrier = VkBufferMemoryBarrier{
        .s_type = ST_BUFFER_MEMORY_BARRIER, .p_next = null, .src_access_mask = ACCESS_SHADER_WRITE, .dst_access_mask = ACCESS_HOST_READ,
        .src_queue_family_index = 0xFFFFFFFF, .dst_queue_family_index = 0xFFFFFFFF, .buffer = c_buf, .offset = 0, .size = WHOLE_SIZE,
    };
    g.fns.cmd_barrier(g.cmdbuf, STAGE_COMPUTE_SHADER, STAGE_HOST, 0, 0, undefined, 1, @ptrCast(&out_barrier), 0, undefined);
    if (g.fns.end_cb(g.cmdbuf) != VK_SUCCESS) return false;
    const submit = VkSubmitInfo{
        .s_type = ST_SUBMIT_INFO,
        .p_next = null,
        .wait_semaphore_count = 0,
        .p_wait_semaphores = undefined,
        .p_wait_dst_stage_mask = undefined,
        .command_buffer_count = 1,
        .p_command_buffers = &g.cmdbuf,
        .signal_semaphore_count = 0,
        .p_signal_semaphores = undefined,
    };
    if (g.fns.queue_submit(g.queue, 1, &submit, @ptrFromInt(0)) != VK_SUCCESS) return false;
    if (g.fns.queue_wait(g.queue) != VK_SUCCESS) return false;
    return true;
}

fn bindBuffers(g: *Gpu, ba: BuiltBuf, bb: BuiltBuf, bc: BuiltBuf) bool {
    return bindBuffersSet(g, g.dset, ba, bb, bc);
}

fn bindBuffersSet(g: *Gpu, dset: VkDescriptorSet, ba: BuiltBuf, bb: BuiltBuf, bc: BuiltBuf) bool {
    const infos = [_]VkDescriptorBufferInfo{
        .{ .buffer = ba.buffer, .offset = 0, .range = WHOLE_SIZE },
        .{ .buffer = bb.buffer, .offset = 0, .range = WHOLE_SIZE },
        .{ .buffer = bc.buffer, .offset = 0, .range = WHOLE_SIZE },
    };
    var writes: [3]VkWriteDescriptorSet = undefined;
    for (0..3) |i| {
        writes[i] = .{
            .s_type = ST_WRITE_DESCRIPTOR_SET,
            .p_next = null,
            .dst_set = dset,
            .dst_binding = @intCast(i),
            .dst_array_element = 0,
            .descriptor_count = 1,
            .descriptor_type = DESC_STORAGE_BUFFER,
            .p_image_info = null,
            .p_buffer_info = &infos[i],
            .p_texel_buffer_view = null,
        };
    }
    g.fns.update_ds(g.device, 3, &writes, 0, undefined);
    return true;
}

pub fn gemvBf16(alloc: std.mem.Allocator, x: []const f32, w_bf16: []const u8, out: []f32) bool {
    if (!supported) return false;
    const n = out.len;
    const k = x.len;
    if (w_bf16.len != n * k * 2) return false;
    const g = getGpu(alloc) orelse return false;
    lockGpu();
    defer unlockGpu();
    const bw = getWeightBuffer(g, w_bf16) orelse return false;
    const ba = getBuffer(g, &g.cache_a, x.len * 4, false) orelse return false;
    const bc = getBuffer(g, &g.cache_c, out.len * 4, true) orelse return false;
    @memcpy(ba.mapped[0..x.len * 4], std.mem.sliceAsBytes(x));
    if (!bindBuffers(g, ba, bw, bc)) return false;
    const pc = [_]u32{ @intCast(n), @intCast(k) };
    if (!recordAndSubmit(g, g.pipeline_gemv, ba.buffer, bw.buffer, bc.buffer, &pc, @intCast((n + 7) / 8), 1)) return false;
    invalidateBuf(g, bc);
    @memcpy(std.mem.sliceAsBytes(out), bc.mapped[0..out.len * 4]);
    return true;
}

pub fn gemmBf16(alloc: std.mem.Allocator, a: []const f32, b_bf16: []const u8, c: []f32, m: usize, k: usize, n: usize) bool {
    if (!supported) return false;
    if (b_bf16.len != n * k * 2) return false;
    const g = getGpu(alloc) orelse return false;
    lockGpu();
    defer unlockGpu();
    const bw = getWeightBuffer(g, b_bf16) orelse return false;
    const ba = getBuffer(g, &g.cache_a, a.len * 4, false) orelse return false;
    const bc = getBuffer(g, &g.cache_c, c.len * 4, true) orelse return false;
    @memcpy(ba.mapped[0..a.len * 4], std.mem.sliceAsBytes(a));
    if (!bindBuffers(g, ba, bw, bc)) return false;
    const pc = [_]u32{ @intCast(m), @intCast(n), @intCast(k) };
    if (!recordAndSubmit(g, g.pipeline_bf16, ba.buffer, bw.buffer, bc.buffer, &pc, @intCast((n + 15) / 16), @intCast((m + 31) / 32))) return false;
    invalidateBuf(g, bc);
    @memcpy(std.mem.sliceAsBytes(c), bc.mapped[0..c.len * 4]);
    return true;
}


pub const GemvJob = struct {
    x: []const f32,
    w_bf16: []const u8,
    out: []f32,
};

fn acquireC(g: *Gpu, size: usize) ?BuiltBuf {
    var i: usize = g.c_pool.items.len;
    while (i > 0) {
        i -= 1;
        if (g.c_pool.items[i].size >= size) {
            return g.c_pool.orderedRemove(i);
        }
    }
    return allocateBuffer(g, size);
}

fn releaseC(g: *Gpu, b: BuiltBuf) void {
    g.c_pool.append(std.heap.page_allocator, b) catch {};
}

/// Batch of BF16 GEMVs sharing one activation vector, submitted once.
/// All jobs must share the same x slice; weights are cached by host pointer.
pub fn gemvBf16Batch(alloc: std.mem.Allocator, jobs: []const GemvJob) bool {
    if (!supported or jobs.len == 0 or jobs.len > 8) return false;
    const x0 = jobs[0].x;
    if (x0.len == 0) return false;
    for (jobs) |job| {
        if (job.x.ptr != x0.ptr or job.x.len != x0.len) return false;
        if (job.w_bf16.len != job.out.len * x0.len * 2) return false;
    }
    const g = getGpu(alloc) orelse return false;
    lockGpu();
    defer unlockGpu();
    var bws: [8]BuiltBuf = undefined;
    var bcs: [8]BuiltBuf = undefined;
    var n_acquired: usize = 0;
    const cleanup = struct {
        fn f(gg: *Gpu, cs: []BuiltBuf, n: usize) void {
            for (cs[0..n]) |b| releaseC(gg, b);
        }
    }.f;
    const ba = getBuffer(g, &g.cache_a, x0.len * 4, false) orelse return false;
    @memcpy(ba.mapped[0..x0.len * 4], std.mem.sliceAsBytes(x0));
    for (jobs, 0..) |job, i| {
        const bw = getWeightBuffer(g, job.w_bf16) orelse {
            cleanup(g, &bcs, n_acquired);
            return false;
        };
        const bc = acquireC(g, job.out.len * 4) orelse {
            cleanup(g, &bcs, n_acquired);
            return false;
        };
        bws[i] = bw;
        bcs[i] = bc;
        n_acquired += 1;
    }
    const begin_info = VkCommandBufferBeginInfo{ .s_type = ST_COMMAND_BUFFER_BEGIN_INFO, .p_next = null, .flags = 0x1, .p_inheritance_info = null };
    if (g.fns.begin_cb(g.cmdbuf, &begin_info) != VK_SUCCESS) {
        cleanup(g, &bcs, n_acquired);
        return false;
    }
    var barriers: [9]VkBufferMemoryBarrier = undefined;
    barriers[0] = .{ .s_type = ST_BUFFER_MEMORY_BARRIER, .p_next = null, .src_access_mask = ACCESS_HOST_WRITE, .dst_access_mask = ACCESS_SHADER_READ, .src_queue_family_index = 0xFFFFFFFF, .dst_queue_family_index = 0xFFFFFFFF, .buffer = ba.buffer, .offset = 0, .size = WHOLE_SIZE };
    for (jobs, 0..) |_, i| {
        barriers[1 + i] = .{ .s_type = ST_BUFFER_MEMORY_BARRIER, .p_next = null, .src_access_mask = ACCESS_HOST_WRITE, .dst_access_mask = ACCESS_SHADER_READ, .src_queue_family_index = 0xFFFFFFFF, .dst_queue_family_index = 0xFFFFFFFF, .buffer = bws[i].buffer, .offset = 0, .size = WHOLE_SIZE };
    }
    g.fns.cmd_barrier(g.cmdbuf, STAGE_HOST, STAGE_COMPUTE_SHADER, 0, 0, undefined, @intCast(1 + jobs.len), @ptrCast(&barriers), 0, undefined);
    g.fns.cmd_bind_pipeline(g.cmdbuf, 1, g.pipeline_gemv);
    for (jobs, 0..) |job, i| {
        if (!bindBuffersSet(g, g.dset_batch[i], ba, bws[i], bcs[i])) {
            cleanup(g, &bcs, n_acquired);
            return false;
        }
        g.fns.cmd_bind_ds(g.cmdbuf, 1, g.layout, 0, 1, @ptrCast(&g.dset_batch[i]), 0, undefined);
        const pc = [_]u32{ @intCast(job.out.len), @intCast(x0.len) };
        g.fns.cmd_push(g.cmdbuf, g.layout, STAGE_COMPUTE, 0, 8, @ptrCast(&pc));
        g.fns.cmd_dispatch(g.cmdbuf, @intCast((job.out.len + 7) / 8), 1, 1);
    }
    var out_barriers: [8]VkBufferMemoryBarrier = undefined;
    for (jobs, 0..) |_, i| {
        out_barriers[i] = .{ .s_type = ST_BUFFER_MEMORY_BARRIER, .p_next = null, .src_access_mask = ACCESS_SHADER_WRITE, .dst_access_mask = ACCESS_HOST_READ, .src_queue_family_index = 0xFFFFFFFF, .dst_queue_family_index = 0xFFFFFFFF, .buffer = bcs[i].buffer, .offset = 0, .size = WHOLE_SIZE };
    }
    g.fns.cmd_barrier(g.cmdbuf, STAGE_COMPUTE_SHADER, STAGE_HOST, 0, 0, undefined, @intCast(jobs.len), @ptrCast(&out_barriers), 0, undefined);
    if (g.fns.end_cb(g.cmdbuf) != VK_SUCCESS) {
        cleanup(g, &bcs, n_acquired);
        return false;
    }
    const submit = VkSubmitInfo{
        .s_type = ST_SUBMIT_INFO,
        .p_next = null,
        .wait_semaphore_count = 0,
        .p_wait_semaphores = undefined,
        .p_wait_dst_stage_mask = undefined,
        .command_buffer_count = 1,
        .p_command_buffers = &g.cmdbuf,
        .signal_semaphore_count = 0,
        .p_signal_semaphores = undefined,
    };
    const ok = g.fns.queue_submit(g.queue, 1, &submit, @ptrFromInt(0)) == VK_SUCCESS and g.fns.queue_wait(g.queue) == VK_SUCCESS;
    if (!ok) {
        cleanup(g, &bcs, n_acquired);
        return false;
    }
    for (jobs, 0..) |job, i| {
        invalidateBuf(g, bcs[i]);
        @memcpy(std.mem.sliceAsBytes(job.out), bcs[i].mapped[0..job.out.len * 4]);
    }
    cleanup(g, &bcs, n_acquired);
    return true;
}

pub fn shouldUseGemv(rows: usize, cols: usize) bool {
    if (!supported) return false;
    return @as(u128, rows) * @as(u128, cols) >= (1 << 24);
}

pub fn shouldUse(m: usize, k: usize, n: usize) bool {
    if (!supported) return false;
    const work = @as(u128, m) * @as(u128, k) * @as(u128, n);
    return work >= (1 << 27);
}

pub fn available(alloc: std.mem.Allocator) bool {
    return getGpu(alloc) != null;
}

fn bf16Rnd(seed: *u32) f32 {
    seed.* = seed.* *% 1664525 +% 1013904223;
    return @as(f32, @floatFromInt(seed.* >> 8)) / 16777216.0 - 0.5;
}

fn bf16Dec(f: f32) f32 {
    const u: u16 = @truncate(@as(u32, @bitCast(f)) >> 16);
    return @bitCast(@as(u32, u) << 16);
}

fn bf16Enc(dst: []u8, src: []const f32) void {
    for (src, 0..) |f, i| {
        const u: u16 = @truncate(@as(u32, @bitCast(f)) >> 16);
        std.mem.writeInt(u16, dst[i * 2 ..][0..2], u, .little);
    }
}

fn gpuReady(alloc: std.mem.Allocator) bool {
    if (!supported) return false;
    return available(alloc);
}

test "bf16 gemm matches cpu reference" {
    const alloc = std.testing.allocator;
    if (!gpuReady(alloc)) return;
    var seed: u32 = 42;
    const shapes = [_][3]usize{
        .{ 64, 512, 128 },
        .{ 16, 16, 128 },
        .{ 17, 23, 19 },
        .{ 128, 32, 64 },
    };
    for (shapes) |s| {
        const m = s[0];
        const k = s[1];
        const n = s[2];
        const a = try alloc.alloc(f32, m * k);
        defer alloc.free(a);
        const braw = try alloc.alloc(f32, n * k);
        defer alloc.free(braw);
        const bb = try alloc.alloc(u8, n * k * 2);
        defer alloc.free(bb);
        const c = try alloc.alloc(f32, m * n);
        defer alloc.free(c);
        for (a) |*v| v.* = bf16Rnd(&seed);
        for (braw) |*v| v.* = bf16Rnd(&seed) * 0.04;
        bf16Enc(bb, braw);
        @memset(c, 0);
        try std.testing.expect(gemmBf16(alloc, a, bb, c, m, k, n));
        for (0..m) |r| {
            for (0..n) |col| {
                var acc: f32 = 0;
                for (0..k) |j| acc += a[r * k + j] * bf16Dec(braw[col * k + j]);
                try std.testing.expectApproxEqAbs(acc, c[r * n + col], 1e-3 + 1e-3 * @abs(acc));
            }
        }
    }
}

test "bf16 gemv and batch match cpu reference" {
    const alloc = std.testing.allocator;
    if (!gpuReady(alloc)) return;
    var seed: u32 = 7;
    {
        const n: usize = 256;
        const k: usize = 4096;
        const x = try alloc.alloc(f32, k);
        defer alloc.free(x);
        const braw = try alloc.alloc(f32, n * k);
        defer alloc.free(braw);
        const bb = try alloc.alloc(u8, n * k * 2);
        defer alloc.free(bb);
        const out = try alloc.alloc(f32, n);
        defer alloc.free(out);
        for (x) |*v| v.* = bf16Rnd(&seed);
        for (braw) |*v| v.* = bf16Rnd(&seed) * 0.04;
        bf16Enc(bb, braw);
        @memset(out, 0);
        try std.testing.expect(gemvBf16(alloc, x, bb, out));
        for (0..n) |r| {
            var acc: f32 = 0;
            for (0..k) |j| acc += x[j] * bf16Dec(braw[r * k + j]);
            try std.testing.expectApproxEqAbs(acc, out[r], 1e-3 + 1e-3 * @abs(acc));
        }
    }
    {
        const k: usize = 1024;
        const ns = [_]usize{ 128, 256, 64 };
        const x = try alloc.alloc(f32, k);
        defer alloc.free(x);
        for (x) |*v| v.* = bf16Rnd(&seed);
        var jobs: [3]GemvJob = undefined;
        var raws: [3][]f32 = undefined;
        var bbs: [3][]u8 = undefined;
        var outs: [3][]f32 = undefined;
        for (ns, 0..) |n, i| {
            const braw = try alloc.alloc(f32, n * k);
            const bb = try alloc.alloc(u8, n * k * 2);
            const out = try alloc.alloc(f32, n);
            for (braw) |*v| v.* = bf16Rnd(&seed) * 0.04;
            bf16Enc(bb, braw);
            @memset(out, 0);
            raws[i] = braw;
            bbs[i] = bb;
            outs[i] = out;
            jobs[i] = .{ .x = x, .w_bf16 = bb, .out = out };
        }
        defer for (raws) |r| alloc.free(r);
        defer for (bbs) |b| alloc.free(b);
        defer for (outs) |o| alloc.free(o);
        try std.testing.expect(gemvBf16Batch(alloc, &jobs));
        for (ns, 0..) |n, i| {
            for (0..n) |r| {
                var acc: f32 = 0;
                for (0..k) |j| acc += x[j] * bf16Dec(raws[i][r * k + j]);
                try std.testing.expectApproxEqAbs(acc, jobs[i].out[r], 1e-3 + 1e-3 * @abs(acc));
            }
        }
    }
}

test "f32 gemm matches cpu reference" {
    const alloc = std.testing.allocator;
    if (!gpuReady(alloc)) return;
    var seed: u32 = 99;
    const m: usize = 64;
    const k: usize = 512;
    const n: usize = 128;
    const a = try alloc.alloc(f32, m * k);
    defer alloc.free(a);
    const w = try alloc.alloc(f32, n * k);
    defer alloc.free(w);
    const c = try alloc.alloc(f32, m * n);
    defer alloc.free(c);
    for (a) |*v| v.* = bf16Rnd(&seed);
    for (w) |*v| v.* = bf16Rnd(&seed) * 0.04;
    @memset(c, 0);
    try std.testing.expect(gemm(alloc, a, w, c, m, k, n));
    for (0..m) |r| {
        for (0..n) |col| {
            var acc: f32 = 0;
            for (0..k) |j| acc += a[r * k + j] * w[col * k + j];
            try std.testing.expectApproxEqAbs(acc, c[r * n + col], 1e-3 + 1e-3 * @abs(acc));
        }
    }
}


