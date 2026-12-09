//! Vulkan GEMM spike: dynamically loads libvulkan, picks the best GPU
//! (discrete > integrated), dispatches a tiled SGEMM, compares vs CPU.
//! Build: zig build-exe tools/gpu_spike/main.zig -lc -femit-bin=/tmp/gemm_spike
//! Run:   /tmp/gemm_spike
const std = @import("std");
const builtin = @import("builtin");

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
const MEMORY_DEVICE_LOCAL: u32 = 0x1;
const MEMORY_HOST_VISIBLE: u32 = 0x2;
const MEMORY_HOST_COHERENT: u32 = 0x4;
const STAGE_COMPUTE: u32 = 0x20;
const STAGE_HOST: u32 = 0x2000;
const STAGE_COMPUTE_SHADER: u32 = 0x800;
const ACCESS_SHADER_READ: u32 = 0x20;
const ACCESS_SHADER_WRITE: u32 = 0x40;
const ACCESS_HOST_READ: u32 = 0x2000;
const ACCESS_HOST_WRITE: u32 = 0x4000;
const DESC_STORAGE_BUFFER: u32 = 7;
const WHOLE_SIZE: u64 = 0xFFFFFFFFFFFFFFFF;

fn check(r: VkResult, what: []const u8) void {
    if (r != VK_SUCCESS) {
        std.debug.print("vulkan error {d} at {s}\n", .{ r, what });
        std.process.exit(1);
    }
}

const Vk = struct {
    lib: std.DynLib,
    create_instance: *const fn (*const VkInstanceCreateInfo, ?*anyopaque, *VkInstance) callconv(.c) VkResult,
    enumerate_physical: *const fn (VkInstance, *u32, ?[*]VkPhysicalDevice) callconv(.c) VkResult,
    get_physical_props: *const fn (VkPhysicalDevice, [*]u8) callconv(.c) void,
    get_memory_props: *const fn (VkPhysicalDevice, [*]u8) callconv(.c) void,
    get_queue_families: *const fn (VkPhysicalDevice, *u32, ?[*]u8) callconv(.c) void,
    create_device: *const fn (VkPhysicalDevice, *const VkDeviceCreateInfo, ?*anyopaque, *VkDevice) callconv(.c) VkResult,
    get_device_queue: *const fn (VkDevice, u32, u32, *VkQueue) callconv(.c) void,
    get_device_proc: *const fn (VkDevice, [*:0]const u8) callconv(.c) ?*const anyopaque,
    get_instance_proc: *const fn (VkInstance, [*:0]const u8) callconv(.c) ?*const anyopaque,
    destroy_device: *const fn (VkDevice) callconv(.c) void,
    destroy_instance: *const fn (VkInstance) callconv(.c) void,
};

fn loadVk() Vk {
    const names = [_][]const u8{ "/opt/homebrew/lib/libvulkan.dylib", "libvulkan.so.1", "libvulkan.dylib", "/usr/local/lib/libvulkan.dylib", "vulkan-1.dll" };
    var lib: ?std.DynLib = null;
    for (names) |n| {
        lib = std.DynLib.open(n) catch continue;
        break;
    }
    var l = lib orelse {
        std.debug.print("libvulkan not found\n", .{});
        std.process.exit(2);
    };
    const Vk1 = Vk;
    _ = Vk1;
    return .{
        .lib = l,
        .create_instance = l.lookup(*const fn (*const VkInstanceCreateInfo, ?*anyopaque, *VkInstance) callconv(.c) VkResult, "vkCreateInstance") orelse unreachable,
        .enumerate_physical = l.lookup(*const fn (VkInstance, *u32, ?[*]VkPhysicalDevice) callconv(.c) VkResult, "vkEnumeratePhysicalDevices") orelse unreachable,
        .get_physical_props = l.lookup(*const fn (VkPhysicalDevice, [*]u8) callconv(.c) void, "vkGetPhysicalDeviceProperties") orelse unreachable,
        .get_memory_props = l.lookup(*const fn (VkPhysicalDevice, [*]u8) callconv(.c) void, "vkGetPhysicalDeviceMemoryProperties") orelse unreachable,
        .get_queue_families = l.lookup(*const fn (VkPhysicalDevice, *u32, ?[*]u8) callconv(.c) void, "vkGetPhysicalDeviceQueueFamilyProperties") orelse unreachable,
        .create_device = l.lookup(*const fn (VkPhysicalDevice, *const VkDeviceCreateInfo, ?*anyopaque, *VkDevice) callconv(.c) VkResult, "vkCreateDevice") orelse unreachable,
        .get_device_queue = l.lookup(*const fn (VkDevice, u32, u32, *VkQueue) callconv(.c) void, "vkGetDeviceQueue") orelse unreachable,
        .get_device_proc = l.lookup(*const fn (VkDevice, [*:0]const u8) callconv(.c) ?*const anyopaque, "vkGetDeviceProcAddr") orelse unreachable,
        .get_instance_proc = l.lookup(*const fn (VkInstance, [*:0]const u8) callconv(.c) ?*const anyopaque, "vkGetInstanceProcAddr") orelse unreachable,
        .destroy_device = l.lookup(*const fn (VkDevice) callconv(.c) void, "vkDestroyDevice") orelse unreachable,
        .destroy_instance = l.lookup(*const fn (VkInstance) callconv(.c) void, "vkDestroyInstance") orelse unreachable,
    };
}

var g_instance: VkInstance = undefined;

fn devFn(comptime T: type, vk: *const Vk, dev: VkDevice, name: [*:0]const u8) T {
    if (vk.get_device_proc(dev, name)) |p| return @ptrCast(@alignCast(p));
    if (vk.get_instance_proc(g_instance, name)) |p| return @ptrCast(@alignCast(p));
    std.debug.print("missing device fn {s}\n", .{name});
    std.process.exit(1);
}

const Built = struct {
    buffer: VkBuffer,
    memory: VkDeviceMemory,
    mapped: [*]u8,
};

fn findMemoryType(mem_props: []const u8, type_bits: u32, want: u32) u32 {
    // VkPhysicalDeviceMemoryProperties: memoryTypeCount@0, memoryTypes@4 (8B each), heaps@260+.
    const type_count = std.mem.readInt(u32, mem_props[0..4], .little);
    var i: u32 = 0;
    while (i < type_count and i < 32) : (i += 1) {
        if (type_bits & (@as(u32, 1) << @intCast(i)) == 0) continue;
        const flags = std.mem.readInt(u32, mem_props[4 + i * 8 ..][0..4], .little);
        if (flags & want == want) return i;
    }
    std.debug.print("no memory type with flags {x}\n", .{want});
    std.process.exit(1);
}

pub fn main() !void {
    const alloc = std.heap.page_allocator;
    const vk = loadVk();

    const app_info = VkApplicationInfo{
        .s_type = ST_APPLICATION_INFO,
        .p_next = null,
        .p_application_name = "zstt-gemm-spike",
        .application_version = 0,
        .p_engine_name = "zstt",
        .engine_version = 0,
        .api_version = (1 << 22), // VK_API_VERSION_1_0
    };
    var inst: VkInstance = undefined;
    const portability_ext: [*:0]const u8 = "VK_KHR_portability_enumeration";
    const exts = [_][*:0]const u8{portability_ext};
    var ici = VkInstanceCreateInfo{
        .s_type = ST_INSTANCE_CREATE_INFO,
        .p_next = null,
        .flags = 0x1, // ENUMERATE_PORTABILITY_BIT_KHR
        .p_application_info = &app_info,
        .enabled_layer_count = 0,
        .pp_enabled_layer_names = undefined,
        .enabled_extension_count = 1,
        .pp_enabled_extensions = &exts,
    };
    // Bootstrap via vkGetInstanceProcAddr(NULL, ...) trampoline (standard loader practice).
    const create_via_trampoline: ?*const fn (*const VkInstanceCreateInfo, ?*anyopaque, *VkInstance) callconv(.c) VkResult = blk: {
        const p = vk.get_instance_proc(@ptrFromInt(0), "vkCreateInstance");
        break :blk @ptrCast(@alignCast(p));
    };
    const create_fn: *const fn (*const VkInstanceCreateInfo, ?*anyopaque, *VkInstance) callconv(.c) VkResult = create_via_trampoline orelse vk.create_instance;
    var r = create_fn(&ici, null, &inst);
    if (r != VK_SUCCESS) {
        // Retry without portability on systems without MoltenVK.
        ici.flags = 0;
        ici.enabled_extension_count = 0;
        ici.pp_enabled_extensions = undefined;
        r = create_fn(&ici, null, &inst);
        check(r, "vkCreateInstance");
    }
    std.debug.print("created inst={x} via_trampoline={}\n", .{ @intFromPtr(inst), create_via_trampoline != null });

    var dev_count: u32 = 0;
    check(vk.enumerate_physical(inst, &dev_count, null), "vkEnumeratePhysicalDevices(count)");
    const devs = try alloc.alloc(VkPhysicalDevice, dev_count);
    const r2 = vk.enumerate_physical(inst, &dev_count, @ptrCast(devs.ptr));
    std.debug.print("enumerate2 rc={d} count={d} dev0_null={}\n", .{ r2, dev_count, @intFromPtr(devs[0]) == 0 });
    check(r2, "vkEnumeratePhysicalDevices");
    std.debug.print("physical devices: {d}\n", .{dev_count});

    var best_dev: VkPhysicalDevice = undefined;
    var best_score: i32 = -1;
    var best_family: u32 = 0;
    var best_props: [4096]u8 = undefined;
    for (devs) |dev| {
        std.debug.print("  raw dev null={}\n", .{@intFromPtr(dev) == 0});
        var props: [4096]u8 = undefined;
        vk.get_physical_props(dev, &props);
        const dev_type = std.mem.readInt(u32, props[16..][0..4], .little);
        var name_buf: [256]u8 = undefined;
        @memcpy(&name_buf, props[20..][0..256]);
        const name = std.mem.sliceTo(&name_buf, 0);
        var qcount: u32 = 0;
        vk.get_queue_families(dev, &qcount, null);
        const qprops = try alloc.alloc(u8, qcount * 24);
        defer alloc.free(qprops);
        vk.get_queue_families(dev, &qcount, qprops.ptr);
        var fam: u32 = 0;
        var found = false;
        std.debug.print("  queue families={d}\n", .{qcount});
        while (fam < qcount) : (fam += 1) {
            const flags = std.mem.readInt(u32, qprops[fam * 24 ..][0..4], .little);
            const cnt = std.mem.readInt(u32, qprops[fam * 24 + 4 ..][0..4], .little);
            std.debug.print("  family {d} flags={x} count={d}\n", .{ fam, flags, cnt });
            if (flags & QUEUE_COMPUTE != 0) {
                found = true;
                break;
            }
        }
        const score: i32 = switch (dev_type) {
            2 => 3, // discrete
            1 => 2, // integrated
            3 => 1, // virtual
            else => 0,
        };
        std.debug.print("  dev type={d} score={d} compute={} name={s}\n", .{ dev_type, score, found, name });
        if (found and score > best_score) {
            best_score = score;
            best_dev = dev;
            best_family = fam;
            best_props = props;
        }
    }
    if (best_score < 0) {
        std.debug.print("no compute-capable GPU found\n", .{});
        std.process.exit(2);
    }
    {
        var nm: [256]u8 = undefined;
        @memcpy(&nm, best_props[20..][0..256]);
        std.debug.print("selected: {s} (family {d})\n", .{ std.mem.sliceTo(&nm, 0), best_family });
    }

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
    g_instance = inst;
    var device: VkDevice = undefined;
    check(vk.create_device(best_dev, &dci, null, &device), "vkCreateDevice");
    var queue: VkQueue = undefined;
    vk.get_device_queue(device, best_family, 0, &queue);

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

    std.debug.print("inst={x} dev={x} getDevProcFn={x} getInstProcFn={x}\n", .{ @intFromPtr(inst), @intFromPtr(device), @intFromPtr(vk.get_device_proc), @intFromPtr(vk.get_instance_proc) });
    for ([_][*:0]const u8{ "vkCreateBuffer", "vkQueueSubmit", "vkMapMemory" }) |fname| {
        const p = vk.get_device_proc(device, fname);
        std.debug.print("getDeviceProcAddr {s} = {any}\n", .{ fname, p != null });
    }
    const create_buffer: FnCreateBuffer = devFn(FnCreateBuffer, &vk, device, "vkCreateBuffer");
    const get_req: FnGetBufferReq = devFn(FnGetBufferReq, &vk, device, "vkGetBufferMemoryRequirements");
    const alloc_mem: FnAllocateMemory = devFn(FnAllocateMemory, &vk, device, "vkAllocateMemory");
    const bind_buffer: FnBindBuffer = devFn(FnBindBuffer, &vk, device, "vkBindBufferMemory");
    const map_memory: FnMapMemory = devFn(FnMapMemory, &vk, device, "vkMapMemory");
    const unmap_memory: FnUnmapMemory = devFn(FnUnmapMemory, &vk, device, "vkUnmapMemory");
    const create_shader: FnCreateShader = devFn(FnCreateShader, &vk, device, "vkCreateShaderModule");
    const create_dsl: FnCreateDSL = devFn(FnCreateDSL, &vk, device, "vkCreateDescriptorSetLayout");
    const create_layout: FnCreatePipelineLayout = devFn(FnCreatePipelineLayout, &vk, device, "vkCreatePipelineLayout");
    const create_pipelines: FnCreateComputePipelines = devFn(FnCreateComputePipelines, &vk, device, "vkCreateComputePipelines");
    const create_pool: FnCreateDescriptorPool = devFn(FnCreateDescriptorPool, &vk, device, "vkCreateDescriptorPool");
    const alloc_ds: FnAllocateDS = devFn(FnAllocateDS, &vk, device, "vkAllocateDescriptorSets");
    const update_ds: FnUpdateDS = devFn(FnUpdateDS, &vk, device, "vkUpdateDescriptorSets");
    const create_cpool: FnCreateCommandPool = devFn(FnCreateCommandPool, &vk, device, "vkCreateCommandPool");
    const alloc_cb: FnAllocateCB = devFn(FnAllocateCB, &vk, device, "vkAllocateCommandBuffers");
    const begin_cb: FnBeginCB = devFn(FnBeginCB, &vk, device, "vkBeginCommandBuffer");
    const end_cb: FnEndCB = devFn(FnEndCB, &vk, device, "vkEndCommandBuffer");
    const cmd_bind_pipeline: FnCmdBindPipeline = devFn(FnCmdBindPipeline, &vk, device, "vkCmdBindPipeline");
    const cmd_bind_ds: FnCmdBindDS = devFn(FnCmdBindDS, &vk, device, "vkCmdBindDescriptorSets");
    const cmd_push: FnCmdPush = devFn(FnCmdPush, &vk, device, "vkCmdPushConstants");
    const cmd_dispatch: FnCmdDispatch = devFn(FnCmdDispatch, &vk, device, "vkCmdDispatch");
    const cmd_barrier: FnCmdBarrier = devFn(FnCmdBarrier, &vk, device, "vkCmdPipelineBarrier");
    const queue_submit: FnQueueSubmit = devFn(FnQueueSubmit, &vk, device, "vkQueueSubmit");
    const queue_wait: FnQueueWaitIdle = devFn(FnQueueWaitIdle, &vk, device, "vkQueueWaitIdle");

    var mem_props: [4096]u8 = undefined;
    vk.get_memory_props(best_dev, &mem_props);

    const make_buffer = struct {
        fn f(alloc2: std.mem.Allocator, size: usize, dev: VkDevice, mem_props_in: []const u8, p_create_buffer: FnCreateBuffer, p_get_req: FnGetBufferReq, p_alloc_mem: FnAllocateMemory, p_bind_buffer: FnBindBuffer, p_map_memory: FnMapMemory) Built {
            _ = alloc2;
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
            check(p_create_buffer(dev, &bci, null, &buf), "vkCreateBuffer");
            var reqm: VkMemoryRequirements = undefined;
            p_get_req(dev, buf, &reqm);
            const mt = findMemoryType(mem_props_in, reqm.memory_type_bits, MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT);
            const mai = VkMemoryAllocateInfo{
                .s_type = ST_MEMORY_ALLOCATE_INFO,
                .p_next = null,
                .allocation_size = reqm.size,
                .memory_type_index = mt,
            };
            var mem: VkDeviceMemory = undefined;
            check(p_alloc_mem(dev, &mai, null, &mem), "vkAllocateMemory");
            check(p_bind_buffer(dev, buf, mem, 0), "vkBindBufferMemory");
            var mapped_ptr: ?*anyopaque = null;
            check(p_map_memory(dev, mem, 0, WHOLE_SIZE, 0, &mapped_ptr), "vkMapMemory");
            return .{ .buffer = buf, .memory = mem, .mapped = @ptrCast(mapped_ptr.?) };
        }
    }.f;

    const spv = @embedFile("gemm.spv");
    const smci = VkShaderModuleCreateInfo{
        .s_type = ST_SHADER_MODULE_CREATE_INFO,
        .p_next = null,
        .flags = 0,
        .code_size = spv.len,
        .p_code = @ptrCast(@alignCast(spv.ptr)),
    };
    var shader: VkShaderModule = undefined;
    check(create_shader(device, &smci, null, &shader), "vkCreateShaderModule");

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
    check(create_dsl(device, &dslci, null, &dsl), "vkCreateDescriptorSetLayout");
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
    check(create_layout(device, &plci, null, &layout), "vkCreatePipelineLayout");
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
    check(create_pipelines(device, @ptrFromInt(0), 1, &pci, null, @ptrCast(&pipeline)), "vkCreateComputePipelines");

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
    check(create_pool(device, &dpci, null, &dpool), "vkCreateDescriptorPool");

    const cpci = VkCommandPoolCreateInfo{
        .s_type = ST_COMMAND_POOL_CREATE_INFO,
        .p_next = null,
        .flags = 0,
        .queue_family_index = best_family,
    };
    var cpool: VkCommandPool = undefined;
    check(create_cpool(device, &cpci, null, &cpool), "vkCreateCommandPool");
    const cbai = VkCommandBufferAllocateInfo{
        .s_type = ST_COMMAND_BUFFER_ALLOCATE_INFO,
        .p_next = null,
        .command_pool = cpool,
        .level = 0,
        .command_buffer_count = 1,
    };
    var cmdbuf: VkCommandBuffer = undefined;
    check(alloc_cb(device, &cbai, @ptrCast(&cmdbuf)), "vkAllocateCommandBuffers");

    const Shape = struct { m: usize, k: usize, n: usize };
    const shapes = [_]Shape{
        .{ .m = 273, .k = 384, .n = 384 },
        .{ .m = 1500, .k = 384, .n = 384 },
        .{ .m = 1500, .k = 64, .n = 1500 },
        .{ .m = 51865, .k = 384, .n = 1 },
    };
    for (shapes) |sh| {
        const a_data = try alloc.alloc(f32, sh.m * sh.k);
        const b_data = try alloc.alloc(f32, sh.k * sh.n);
        const c_data = try alloc.alloc(f32, sh.m * sh.n);
        defer alloc.free(a_data);
        defer alloc.free(b_data);
        defer alloc.free(c_data);
        var seed: u32 = 12345;
        const rnd = struct {
            fn f(s: *u32) f32 {
                s.* = s.* *% 1664525 +% 1013904223;
                return @as(f32, @floatFromInt((s.* >> 8) & 0xFFFF)) / 32768.0 - 1.0;
            }
        }.f;
        for (a_data) |*v| v.* = rnd(&seed) * 0.1;
        for (b_data) |*v| v.* = rnd(&seed) * 0.1;

        const ba = make_buffer(alloc, a_data.len * 4, device, &mem_props, create_buffer, get_req, alloc_mem, bind_buffer, map_memory);
        const bb = make_buffer(alloc, b_data.len * 4, device, &mem_props, create_buffer, get_req, alloc_mem, bind_buffer, map_memory);
        const bc = make_buffer(alloc, c_data.len * 4, device, &mem_props, create_buffer, get_req, alloc_mem, bind_buffer, map_memory);
        @memcpy(ba.mapped[0..a_data.len * 4], std.mem.sliceAsBytes(a_data));
        @memcpy(bb.mapped[0..b_data.len * 4], std.mem.sliceAsBytes(b_data));

        const dsai = VkDescriptorSetAllocateInfo{
            .s_type = ST_DESCRIPTOR_SET_ALLOCATE_INFO,
            .p_next = null,
            .descriptor_pool = dpool,
            .set_layout_count = 1,
            .p_set_layouts = &dsl,
        };
        var dset: VkDescriptorSet = undefined;
        check(alloc_ds(device, &dsai, @ptrCast(&dset)), "vkAllocateDescriptorSets");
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
        update_ds(device, 3, &writes, 0, undefined);

        const begin_info = VkCommandBufferBeginInfo{ .s_type = ST_COMMAND_BUFFER_BEGIN_INFO, .p_next = null, .flags = 0, .p_inheritance_info = null };
        check(begin_cb(cmdbuf, &begin_info), "vkBeginCommandBuffer");
        const barriers = [_]VkBufferMemoryBarrier{
            .{ .s_type = ST_BUFFER_MEMORY_BARRIER, .p_next = null, .src_access_mask = ACCESS_HOST_WRITE, .dst_access_mask = ACCESS_SHADER_READ, .src_queue_family_index = 0xFFFFFFFF, .dst_queue_family_index = 0xFFFFFFFF, .buffer = ba.buffer, .offset = 0, .size = WHOLE_SIZE },
            .{ .s_type = ST_BUFFER_MEMORY_BARRIER, .p_next = null, .src_access_mask = ACCESS_HOST_WRITE, .dst_access_mask = ACCESS_SHADER_READ, .src_queue_family_index = 0xFFFFFFFF, .dst_queue_family_index = 0xFFFFFFFF, .buffer = bb.buffer, .offset = 0, .size = WHOLE_SIZE },
        };
        cmd_barrier(cmdbuf, STAGE_HOST, STAGE_COMPUTE_SHADER, 0, 0, undefined, 2, @ptrCast(&barriers), 0, undefined);
        cmd_bind_pipeline(cmdbuf, 1, pipeline); // 1 = COMPUTE pipeline bind point
        cmd_bind_ds(cmdbuf, 1, layout, 0, 1, @ptrCast(&dset), 0, undefined);
        const pc = [_]u32{ @intCast(sh.m), @intCast(sh.n), @intCast(sh.k) };
        cmd_push(cmdbuf, layout, STAGE_COMPUTE, 0, 12, @ptrCast(&pc));
        cmd_dispatch(cmdbuf, @intCast((sh.n + 15) / 16), @intCast((sh.m + 15) / 16), 1);
        const out_barrier = VkBufferMemoryBarrier{
            .s_type = ST_BUFFER_MEMORY_BARRIER, .p_next = null, .src_access_mask = ACCESS_SHADER_WRITE, .dst_access_mask = ACCESS_HOST_READ,
            .src_queue_family_index = 0xFFFFFFFF, .dst_queue_family_index = 0xFFFFFFFF, .buffer = bc.buffer, .offset = 0, .size = WHOLE_SIZE,
        };
        cmd_barrier(cmdbuf, STAGE_COMPUTE_SHADER, STAGE_HOST, 0, 0, undefined, 1, @ptrCast(&out_barrier), 0, undefined);
        check(end_cb(cmdbuf), "vkEndCommandBuffer");
        const submit = VkSubmitInfo{
            .s_type = ST_SUBMIT_INFO,
            .p_next = null,
            .wait_semaphore_count = 0,
            .p_wait_semaphores = undefined,
            .p_wait_dst_stage_mask = undefined,
            .command_buffer_count = 1,
            .p_command_buffers = &cmdbuf,
            .signal_semaphore_count = 0,
            .p_signal_semaphores = undefined,
        };

        // CPU reference
        const t_cpu0 = std_test_now();
        for (0..sh.m) |i| {
            for (0..sh.n) |j| {
                var acc: f32 = 0;
                for (0..sh.k) |kk| acc += a_data[i * sh.k + kk] * b_data[kk * sh.n + j];
                c_data[i * sh.n + j] = acc;
            }
        }
        const cpu_ms = @as(f64, @floatFromInt(std_test_now() - t_cpu0)) / 1e6;

        // GPU timed (submit + wait), median of 5 after warmup
        var gpu_ms_list: [5]f64 = undefined;
        for (0..5) |rep| {
            const t0 = std_test_now();
            check(queue_submit(queue, 1, &submit, @ptrFromInt(0)), "vkQueueSubmit");
            check(queue_wait(queue), "vkQueueWaitIdle");
            gpu_ms_list[rep] = @as(f64, @floatFromInt(std_test_now() - t0)) / 1e6;
        }
        for (0..5) |a| {
            for (a + 1..5) |b| {
                if (gpu_ms_list[b] < gpu_ms_list[a]) std.mem.swap(f64, &gpu_ms_list[a], &gpu_ms_list[b]);
            }
        }
        const gpu_ms = gpu_ms_list[2];

        const c_gpu: []const f32 = @ptrCast(@alignCast(bc.mapped[0..c_data.len * 4]));
        var max_diff: f32 = 0;
        for (c_data, 0..) |ref_v, i| max_diff = @max(max_diff, @abs(ref_v - c_gpu[i]));
        const gflop = 2.0 * @as(f64, @floatFromInt(@as(u128, sh.m) * @as(u128, sh.k) * @as(u128, sh.n)));
        std.debug.print("M={d} K={d} N={d}: cpu={d:.1}ms gpu={d:.2}ms speedup={d:.1}x gpu={d:.0} GFLOPS maxdiff={e:.2}\n", .{
            sh.m, sh.k, sh.n, cpu_ms, gpu_ms, cpu_ms / @max(gpu_ms, 0.001), gflop / (gpu_ms / 1000.0) / 1e9, max_diff,
        });
        unmap_memory(device, ba.memory);
        unmap_memory(device, bb.memory);
        unmap_memory(device, bc.memory);
    }
    std.debug.print("spike done (leaks intentional)\n", .{});
}

fn std_test_now() i64 {
    // CLOCK_MONOTONIC = 1 on Linux/macOS (CLOCK_UPTIME_RAW on macOS is 8; use 1 = REALTIME fallback monotonic-ish for timing deltas is fine on macOS? use mach via clock_gettime(1) which on macOS is CLOCK_MONOTONIC? macOS CLOCK_MONOTONIC=6.)
    var ts: std.c.timespec = undefined;
    if (comptime builtin.os.tag == .macos) {
        _ = std.c.clock_gettime(@enumFromInt(6), &ts);
    } else {
        _ = std.c.clock_gettime(1, &ts);
    }
    const pair: *const [2]i64 = @ptrCast(&ts);
    return pair[0] * 1_000_000_000 + pair[1];
}
