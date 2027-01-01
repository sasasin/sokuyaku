#include "vk_loader.h"
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int has_ext(const VkExtensionProperties* exts, uint32_t count, const char* name) {
    for (uint32_t i = 0; i < count; i++) {
        if (strcmp(exts[i].extensionName, name) == 0) {
            return 1;
        }
    }
    return 0;
}

#define LOAD_INST(fn) \
    ctx->fn = ctx->GetInstanceProcAddr(ctx->instance, "vk" #fn); \
    if (!ctx->fn) { snprintf(errbuf, errbuf_sz, "missing instance proc vk" #fn); return -1; }

#define LOAD_DEV(fn) \
    ctx->fn = ctx->GetDeviceProcAddr(ctx->device, "vk" #fn); \
    if (!ctx->fn) { snprintf(errbuf, errbuf_sz, "missing device proc vk" #fn); return -1; }

static VkResult create_vulkan_instance(soku_vk_ctx* ctx, int want_debug_utils, char* errbuf, size_t errbuf_sz) {
    memset(ctx, 0, sizeof(*ctx));
    ctx->lib = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!ctx->lib) {
        snprintf(errbuf, errbuf_sz, "dlopen(libvulkan.so.1) failed: %s", dlerror());
        return -1;
    }

    ctx->GetInstanceProcAddr = dlsym(ctx->lib, "vkGetInstanceProcAddr");
    if (!ctx->GetInstanceProcAddr) {
        snprintf(errbuf, errbuf_sz, "dlsym(vkGetInstanceProcAddr) failed");
        return -1;
    }

    ctx->EnumerateInstanceExtensionProperties =
        ctx->GetInstanceProcAddr(NULL, "vkEnumerateInstanceExtensionProperties");
    ctx->CreateInstance = ctx->GetInstanceProcAddr(NULL, "vkCreateInstance");
    if (!ctx->CreateInstance) {
        snprintf(errbuf, errbuf_sz, "missing vkCreateInstance");
        return -1;
    }

    const char* inst_exts[4];
    uint32_t inst_ext_count = 0;
    if (want_debug_utils && ctx->EnumerateInstanceExtensionProperties) {
        uint32_t ie_count = 0;
        if (ctx->EnumerateInstanceExtensionProperties(NULL, &ie_count, NULL) == VK_SUCCESS && ie_count > 0) {
            VkExtensionProperties* ies = calloc(ie_count, sizeof(VkExtensionProperties));
            if (ies && ctx->EnumerateInstanceExtensionProperties(NULL, &ie_count, ies) == VK_SUCCESS) {
                if (has_ext(ies, ie_count, "VK_EXT_debug_utils")) {
                    inst_exts[inst_ext_count++] = "VK_EXT_debug_utils";
                    ctx->has_debug_utils = 1;
                }
            }
            free(ies);
        }
    }

    VkApplicationInfo app = {0};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "sokuyaku";
    app.applicationVersion = 1;
    app.pEngineName = "sokuyaku";
    app.engineVersion = 1;
    app.apiVersion = VK_API_VERSION_1_4;

    VkInstanceCreateInfo ici = {0};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    ici.enabledExtensionCount = inst_ext_count;
    ici.ppEnabledExtensionNames = inst_exts;

    VkResult r = ctx->CreateInstance(&ici, NULL, &ctx->instance);
    if (r != VK_SUCCESS) {
        /* Fallback to 1.3 if loader caps instance API version */
        app.apiVersion = VK_API_VERSION_1_3;
        r = ctx->CreateInstance(&ici, NULL, &ctx->instance);
        if (r != VK_SUCCESS) {
            snprintf(errbuf, errbuf_sz, "vkCreateInstance failed: %d", r);
            return r;
        }
    }

    LOAD_INST(DestroyInstance);
    LOAD_INST(EnumeratePhysicalDevices);
    LOAD_INST(GetPhysicalDeviceProperties);
    LOAD_INST(GetPhysicalDeviceProperties2);
    LOAD_INST(GetPhysicalDeviceFeatures2);
    LOAD_INST(GetPhysicalDeviceMemoryProperties);
    LOAD_INST(GetPhysicalDeviceQueueFamilyProperties);
    LOAD_INST(EnumerateDeviceExtensionProperties);
    LOAD_INST(CreateDevice);
    LOAD_INST(GetDeviceProcAddr);
    ctx->GetPhysicalDeviceCooperativeMatrixPropertiesKHR =
        ctx->GetInstanceProcAddr(ctx->instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
    return VK_SUCCESS;
}

static int device_type_rank(uint32_t device_type) {
    switch (device_type) {
    case 2: return 40; /* discrete */
    case 1: return 30; /* integrated */
    case 3: return 20; /* virtual */
    case 0: return 10; /* other */
    case 4: return 0;  /* cpu */
    default: return 5;
    }
}

static int device_auto_score(const soku_vk_device_info* d) {
    if (!d->supported) {
        return -1;
    }
    return device_type_rank(d->device_type) + (d->has_coop_f16 ? 5 : 0);
}

static void probe_physical_device(soku_vk_ctx* ctx, VkPhysicalDevice pd, uint32_t idx, soku_vk_device_info* out) {
    memset(out, 0, sizeof(*out));
    out->index = idx;

    VkPhysicalDeviceProperties props = {0};
    ctx->GetPhysicalDeviceProperties(pd, &props);
    strncpy(out->name, props.deviceName, sizeof(out->name) - 1);
    out->api_version = props.apiVersion;
    out->vendor_id = props.vendorID;
    out->device_id = props.deviceID;
    out->device_type = props.deviceType;

    if (props.apiVersion < VK_API_VERSION_1_3) {
        uint32_t v = props.apiVersion;
        snprintf(out->reason, sizeof(out->reason), "Vulkan 1.3+ required (supports %u.%u.%u)",
                 (v >> 22) & 0x7FU, (v >> 12) & 0x3FFU, v & 0xFFFU);
        return;
    }
    if (props.limits.maxPushConstantsSize < 128) {
        snprintf(out->reason, sizeof(out->reason), "maxPushConstantsSize=%u < 128",
                 props.limits.maxPushConstantsSize);
        return;
    }
    if (props.limits.maxComputeSharedMemorySize < 32768) {
        snprintf(out->reason, sizeof(out->reason), "maxComputeSharedMemorySize=%u < 32768",
                 props.limits.maxComputeSharedMemorySize);
        return;
    }

    VkPhysicalDeviceSubgroupSizeControlProperties sg_ctrl_props = {0};
    sg_ctrl_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES;
    VkPhysicalDeviceSubgroupProperties sg_props = {0};
    sg_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    sg_props.pNext = &sg_ctrl_props;
    VkPhysicalDeviceProperties2 props2 = {0};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props2.pNext = &sg_props;
    ctx->GetPhysicalDeviceProperties2(pd, &props2);

    out->subgroup_size = sg_props.subgroupSize;
    out->min_subgroup_size = sg_ctrl_props.minSubgroupSize;
    out->max_subgroup_size = sg_ctrl_props.maxSubgroupSize;

    const VkFlags req_sg_ops = VK_SUBGROUP_FEATURE_BASIC_BIT |
                               VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
                               VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
    if ((sg_props.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) == 0 ||
        (sg_props.supportedOperations & req_sg_ops) != req_sg_ops) {
        size_t pos = 0;
        pos += (size_t)snprintf(out->reason + pos, sizeof(out->reason) - pos, "missing subgroup ops: ");
        int first = 1;
        if ((sg_props.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) == 0) {
            pos += (size_t)snprintf(out->reason + pos, sizeof(out->reason) - pos, "%scompute stage", first ? "" : ", ");
            first = 0;
        }
        if ((sg_props.supportedOperations & VK_SUBGROUP_FEATURE_BASIC_BIT) == 0) {
            pos += (size_t)snprintf(out->reason + pos, sizeof(out->reason) - pos, "%sbasic", first ? "" : ", ");
            first = 0;
        }
        if ((sg_props.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) == 0) {
            pos += (size_t)snprintf(out->reason + pos, sizeof(out->reason) - pos, "%sarithmetic", first ? "" : ", ");
            first = 0;
        }
        if ((sg_props.supportedOperations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) == 0) {
            snprintf(out->reason + pos, sizeof(out->reason) - pos, "%sshuffle", first ? "" : ", ");
        }
        return;
    }

    uint32_t ext_count = 0;
    ctx->EnumerateDeviceExtensionProperties(pd, NULL, &ext_count, NULL);
    int ext_coop = 0;
    if (ext_count > 0) {
        VkExtensionProperties* exts = calloc(ext_count, sizeof(VkExtensionProperties));
        if (exts) {
            ctx->EnumerateDeviceExtensionProperties(pd, NULL, &ext_count, exts);
            ext_coop = has_ext(exts, ext_count, "VK_KHR_cooperative_matrix");
            free(exts);
        }
    }

    VkPhysicalDevice8BitStorageFeatures f_8bit = {0};
    f_8bit.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES;
    VkPhysicalDevice16BitStorageFeatures f_16bit = {0};
    f_16bit.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
    VkPhysicalDeviceShaderFloat16Int8Features f_f16i8 = {0};
    f_f16i8.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
    VkPhysicalDeviceVulkanMemoryModelFeatures f_vmm = {0};
    f_vmm.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES;
    VkPhysicalDeviceBufferDeviceAddressFeatures f_bda = {0};
    f_bda.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES;
    VkPhysicalDeviceTimelineSemaphoreFeatures f_tl = {0};
    f_tl.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES;
    VkPhysicalDeviceSubgroupSizeControlFeatures f_sg = {0};
    f_sg.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES;
    VkPhysicalDeviceSynchronization2Features f_sync2 = {0};
    f_sync2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES;
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR f_coop = {0};
    f_coop.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;

    VkPhysicalDeviceFeatures2 f2 = {0};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    void** tail = &f2.pNext;
    *tail = &f_8bit;  tail = &f_8bit.pNext;
    *tail = &f_16bit; tail = &f_16bit.pNext;
    *tail = &f_f16i8; tail = &f_f16i8.pNext;
    *tail = &f_vmm;   tail = &f_vmm.pNext;
    *tail = &f_bda;   tail = &f_bda.pNext;
    *tail = &f_tl;    tail = &f_tl.pNext;
    *tail = &f_sg;    tail = &f_sg.pNext;
    *tail = &f_sync2; tail = &f_sync2.pNext;
    if (ext_coop) { *tail = &f_coop; tail = &f_coop.pNext; }

    ctx->GetPhysicalDeviceFeatures2(pd, &f2);

    char missing[200] = {0};
    size_t pos = 0;
#define PROBE_FEAT(cond, label) \
    if (!(cond)) { pos += (size_t)snprintf(missing + pos, sizeof(missing) - pos, "%s%s", pos ? ", " : "", label); }
    PROBE_FEAT(f2.features.shaderInt64, "shaderInt64");
    PROBE_FEAT(f2.features.shaderInt16, "shaderInt16");
    PROBE_FEAT(f_8bit.storageBuffer8BitAccess, "storageBuffer8BitAccess");
    PROBE_FEAT(f_16bit.storageBuffer16BitAccess, "storageBuffer16BitAccess");
    PROBE_FEAT(f_f16i8.shaderInt8, "shaderInt8");
    PROBE_FEAT(f_vmm.vulkanMemoryModel, "vulkanMemoryModel");
    PROBE_FEAT(f_bda.bufferDeviceAddress, "bufferDeviceAddress");
    PROBE_FEAT(f_tl.timelineSemaphore, "timelineSemaphore");
    PROBE_FEAT(f_sync2.synchronization2, "synchronization2");
#undef PROBE_FEAT
    if (pos > 0) {
        snprintf(out->reason, sizeof(out->reason), "missing required features: %s", missing);
        return;
    }

    uint32_t can_req_sg32 = (f_sg.subgroupSizeControl && f_sg.computeFullSubgroups &&
                             (sg_ctrl_props.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
                             sg_ctrl_props.minSubgroupSize <= 32 &&
                             sg_ctrl_props.maxSubgroupSize >= 32) ? 1 : 0;
    uint32_t native_sg32 = (sg_props.subgroupSize == 32) ? 1 : 0;
    out->has_subgroup_size_control = can_req_sg32;
    if (!can_req_sg32 && !native_sg32) {
        snprintf(out->reason, sizeof(out->reason),
                 "subgroup size 32 unsupported (native=%u, range=%u..%u)",
                 sg_props.subgroupSize, sg_ctrl_props.minSubgroupSize, sg_ctrl_props.maxSubgroupSize);
        return;
    }

    uint32_t qf_count = 0;
    ctx->GetPhysicalDeviceQueueFamilyProperties(pd, &qf_count, NULL);
    int has_queue = 0;
    if (qf_count > 0) {
        VkQueueFamilyProperties* qfs = calloc(qf_count, sizeof(VkQueueFamilyProperties));
        if (qfs) {
            ctx->GetPhysicalDeviceQueueFamilyProperties(pd, &qf_count, qfs);
            VkFlags req = VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
            for (uint32_t i = 0; i < qf_count; i++) {
                if ((qfs[i].queueFlags & req) == req) {
                    has_queue = 1;
                    break;
                }
            }
            free(qfs);
        }
    }
    if (!has_queue) {
        snprintf(out->reason, sizeof(out->reason), "no compute+transfer queue family");
        return;
    }

    if (ext_coop && f_coop.cooperativeMatrix && f_f16i8.shaderFloat16 &&
        ctx->GetPhysicalDeviceCooperativeMatrixPropertiesKHR) {
        uint32_t cm_count = 0;
        if (ctx->GetPhysicalDeviceCooperativeMatrixPropertiesKHR(pd, &cm_count, NULL) == VK_SUCCESS && cm_count > 0) {
            VkCooperativeMatrixPropertiesKHR* cms = calloc(cm_count, sizeof(*cms));
            if (cms) {
                for (uint32_t i = 0; i < cm_count; i++) {
                    cms[i].sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
                }
                if (ctx->GetPhysicalDeviceCooperativeMatrixPropertiesKHR(pd, &cm_count, cms) == VK_SUCCESS) {
                    for (uint32_t i = 0; i < cm_count; i++) {
                        if (cms[i].MSize == 16 && cms[i].NSize == 16 && cms[i].KSize == 16 &&
                            cms[i].AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                            cms[i].BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                            cms[i].CType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                            cms[i].ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                            cms[i].scope == VK_SCOPE_SUBGROUP_KHR) {
                            out->has_coop_f16 = 1;
                            break;
                        }
                    }
                }
                free(cms);
            }
        }
    }

    out->supported = 1;
}

VkResult soku_vk_list_devices(soku_vk_device_info* out, uint32_t max_count, uint32_t* out_count, char* errbuf, size_t errbuf_sz) {
    if (out_count) *out_count = 0;
    soku_vk_ctx tmp = {0};
    VkResult r = create_vulkan_instance(&tmp, 0, errbuf, errbuf_sz);
    if (r != VK_SUCCESS) {
        soku_vk_destroy(&tmp);
        return r;
    }

    uint32_t pd_count = 0;
    r = tmp.EnumeratePhysicalDevices(tmp.instance, &pd_count, NULL);
    if (r != VK_SUCCESS || pd_count == 0) {
        soku_vk_destroy(&tmp);
        snprintf(errbuf, errbuf_sz, "no Vulkan physical devices found (r=%d, count=%u)", r, pd_count);
        return -1;
    }

    VkPhysicalDevice* pds = calloc(pd_count, sizeof(VkPhysicalDevice));
    if (!pds) {
        soku_vk_destroy(&tmp);
        snprintf(errbuf, errbuf_sz, "out of memory");
        return -1;
    }
    tmp.EnumeratePhysicalDevices(tmp.instance, &pd_count, pds);

    uint32_t n = pd_count < max_count ? pd_count : max_count;
    for (uint32_t i = 0; i < n; i++) {
        probe_physical_device(&tmp, pds[i], i, &out[i]);
    }
    if (out_count) *out_count = n;

    free(pds);
    soku_vk_destroy(&tmp);
    return VK_SUCCESS;
}

VkResult soku_vk_init(soku_vk_ctx* ctx, char* errbuf, size_t errbuf_sz) {
    return soku_vk_init_device(ctx, -1, errbuf, errbuf_sz);
}

VkResult soku_vk_init_device(soku_vk_ctx* ctx, int32_t device_index, char* errbuf, size_t errbuf_sz) {
    VkResult r = create_vulkan_instance(ctx, 1, errbuf, errbuf_sz);
    if (r != VK_SUCCESS) {
        return r;
    }

    uint32_t pd_count = 0;
    r = ctx->EnumeratePhysicalDevices(ctx->instance, &pd_count, NULL);
    if (r != VK_SUCCESS || pd_count == 0) {
        snprintf(errbuf, errbuf_sz, "no Vulkan physical devices found (r=%d, count=%u)", r, pd_count);
        return -1;
    }
    VkPhysicalDevice* pds = calloc(pd_count, sizeof(VkPhysicalDevice));
    if (!pds) {
        snprintf(errbuf, errbuf_sz, "out of memory");
        return -1;
    }
    ctx->EnumeratePhysicalDevices(ctx->instance, &pd_count, pds);

    uint32_t chosen_idx = 0;
    if (device_index >= 0) {
        if ((uint32_t)device_index >= pd_count) {
            free(pds);
            snprintf(errbuf, errbuf_sz, "GPU index %d out of range (found %u devices)", device_index, pd_count);
            return -1;
        }
        soku_vk_device_info probe;
        probe_physical_device(ctx, pds[device_index], (uint32_t)device_index, &probe);
        if (!probe.supported) {
            free(pds);
            snprintf(errbuf, errbuf_sz, "GPU [%d] %s is unsupported: %s", device_index, probe.name, probe.reason);
            return -1;
        }
        chosen_idx = (uint32_t)device_index;
    } else {
        int best_score = -1;
        int best_fallback_rank = -1;
        soku_vk_device_info best_fallback = {0};
        for (uint32_t i = 0; i < pd_count; i++) {
            soku_vk_device_info probe;
            probe_physical_device(ctx, pds[i], i, &probe);
            int score = device_auto_score(&probe);
            if (score > best_score) {
                best_score = score;
                chosen_idx = i;
            }
            int rank = device_type_rank(probe.device_type);
            if (rank > best_fallback_rank) {
                best_fallback_rank = rank;
                best_fallback = probe;
            }
        }
        if (best_score < 0) {
            free(pds);
            snprintf(errbuf, errbuf_sz, "no supported Vulkan GPU found (best candidate [%u] %s: %s)",
                     best_fallback.index, best_fallback.name, best_fallback.reason);
            return -1;
        }
    }

    ctx->phys = pds[chosen_idx];
    ctx->device_index = chosen_idx;
    free(pds);

    ctx->GetPhysicalDeviceProperties(ctx->phys, &ctx->props);
    if (ctx->props.apiVersion < VK_API_VERSION_1_3) {
        uint32_t v = ctx->props.apiVersion;
        snprintf(errbuf, errbuf_sz, "Vulkan 1.3+ required (device %s supports %u.%u.%u)",
                 ctx->props.deviceName, (v >> 22) & 0x7FU, (v >> 12) & 0x3FFU, v & 0xFFFU);
        return -1;
    }
    if (ctx->props.limits.maxPushConstantsSize < 128) {
        snprintf(errbuf, errbuf_sz, "GPU %s maxPushConstantsSize=%u < 128",
                 ctx->props.deviceName, ctx->props.limits.maxPushConstantsSize);
        return -1;
    }
    if (ctx->props.limits.maxComputeSharedMemorySize < 32768) {
        snprintf(errbuf, errbuf_sz, "GPU %s maxComputeSharedMemorySize=%u < 32768",
                 ctx->props.deviceName, ctx->props.limits.maxComputeSharedMemorySize);
        return -1;
    }

    VkPhysicalDeviceSubgroupSizeControlProperties sg_ctrl_props = {0};
    sg_ctrl_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES;
    VkPhysicalDeviceSubgroupProperties sg_props = {0};
    sg_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    sg_props.pNext = &sg_ctrl_props;
    VkPhysicalDeviceProperties2 props2 = {0};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props2.pNext = &sg_props;
    ctx->GetPhysicalDeviceProperties2(ctx->phys, &props2);

    const VkFlags req_sg_ops = VK_SUBGROUP_FEATURE_BASIC_BIT |
                               VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
                               VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
    if ((sg_props.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) == 0 ||
        (sg_props.supportedOperations & req_sg_ops) != req_sg_ops) {
        char missing_sg[128] = {0};
        size_t pos = 0;
        if ((sg_props.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) == 0) {
            pos += (size_t)snprintf(missing_sg + pos, sizeof(missing_sg) - pos, "%scompute stage", pos ? ", " : "");
        }
        if ((sg_props.supportedOperations & VK_SUBGROUP_FEATURE_BASIC_BIT) == 0) {
            pos += (size_t)snprintf(missing_sg + pos, sizeof(missing_sg) - pos, "%sbasic", pos ? ", " : "");
        }
        if ((sg_props.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) == 0) {
            pos += (size_t)snprintf(missing_sg + pos, sizeof(missing_sg) - pos, "%sarithmetic", pos ? ", " : "");
        }
        if ((sg_props.supportedOperations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) == 0) {
            pos += (size_t)snprintf(missing_sg + pos, sizeof(missing_sg) - pos, "%sshuffle", pos ? ", " : "");
        }
        snprintf(errbuf, errbuf_sz, "missing required subgroup capabilities on %s: %s",
                 ctx->props.deviceName, missing_sg);
        return -1;
    }

    ctx->GetPhysicalDeviceMemoryProperties(ctx->phys, &ctx->mem_props);

    /* Enumerate extensions */
    uint32_t ext_count = 0;
    ctx->EnumerateDeviceExtensionProperties(ctx->phys, NULL, &ext_count, NULL);
    VkExtensionProperties* exts = calloc(ext_count, sizeof(VkExtensionProperties));
    ctx->EnumerateDeviceExtensionProperties(ctx->phys, NULL, &ext_count, exts);

    const char* enabled_exts[8];
    uint32_t enabled_ext_count = 0;

    int ext_coop  = has_ext(exts, ext_count, "VK_KHR_cooperative_matrix");
    int ext_f8    = has_ext(exts, ext_count, "VK_EXT_shader_float8");
    int ext_wmel  = has_ext(exts, ext_count, "VK_KHR_workgroup_memory_explicit_layout");
    int ext_pexec = has_ext(exts, ext_count, "VK_KHR_pipeline_executable_properties");

    if (ext_coop)  { enabled_exts[enabled_ext_count++] = "VK_KHR_cooperative_matrix"; }
    if (ext_f8)    { enabled_exts[enabled_ext_count++] = "VK_EXT_shader_float8"; }
    if (ext_wmel)  { enabled_exts[enabled_ext_count++] = "VK_KHR_workgroup_memory_explicit_layout"; }
    if (ext_pexec) { enabled_exts[enabled_ext_count++] = "VK_KHR_pipeline_executable_properties"; }
    free(exts);

    /* Query supported features via pNext chain */
    VkPhysicalDevice8BitStorageFeatures f_8bit = {0};
    f_8bit.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES;

    VkPhysicalDevice16BitStorageFeatures f_16bit = {0};
    f_16bit.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;

    VkPhysicalDeviceShaderFloat16Int8Features f_f16i8 = {0};
    f_f16i8.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;

    VkPhysicalDeviceVulkanMemoryModelFeatures f_vmm = {0};
    f_vmm.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES;

    VkPhysicalDeviceBufferDeviceAddressFeatures f_bda = {0};
    f_bda.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES;

    VkPhysicalDeviceTimelineSemaphoreFeatures f_tl = {0};
    f_tl.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES;

    VkPhysicalDeviceSubgroupSizeControlFeatures f_sg = {0};
    f_sg.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES;

    VkPhysicalDeviceSynchronization2Features f_sync2 = {0};
    f_sync2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES;

    VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR f_wmel = {0};
    f_wmel.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR;

    VkPhysicalDeviceCooperativeMatrixFeaturesKHR f_coop = {0};
    f_coop.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;

    VkPhysicalDeviceShaderFloat8FeaturesEXT f_f8 = {0};
    f_f8.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT;

    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR f_pexec = {0};
    f_pexec.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR;

    void** tail = NULL;
    VkPhysicalDeviceFeatures2 f2 = {0};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    tail = &f2.pNext;
    *tail = &f_8bit;  tail = &f_8bit.pNext;
    *tail = &f_16bit; tail = &f_16bit.pNext;
    *tail = &f_f16i8; tail = &f_f16i8.pNext;
    *tail = &f_vmm;   tail = &f_vmm.pNext;
    *tail = &f_bda;   tail = &f_bda.pNext;
    *tail = &f_tl;    tail = &f_tl.pNext;
    *tail = &f_sg;    tail = &f_sg.pNext;
    *tail = &f_sync2; tail = &f_sync2.pNext;
    if (ext_wmel)  { *tail = &f_wmel;  tail = &f_wmel.pNext; }
    if (ext_coop)  { *tail = &f_coop;  tail = &f_coop.pNext; }
    if (ext_f8)    { *tail = &f_f8;    tail = &f_f8.pNext; }
    if (ext_pexec) { *tail = &f_pexec; tail = &f_pexec.pNext; }

    ctx->GetPhysicalDeviceFeatures2(ctx->phys, &f2);

    /* Validate required Vulkan features before creating device */
    {
        char missing[256] = {0};
        size_t pos = 0;
#define REQ_FEAT(cond, label) \
        if (!(cond)) { pos += (size_t)snprintf(missing + pos, sizeof(missing) - pos, "%s%s", pos ? ", " : "", label); }
        REQ_FEAT(f2.features.shaderInt64, "shaderInt64");
        REQ_FEAT(f2.features.shaderInt16, "shaderInt16");
        REQ_FEAT(f_8bit.storageBuffer8BitAccess, "storageBuffer8BitAccess");
        REQ_FEAT(f_16bit.storageBuffer16BitAccess, "storageBuffer16BitAccess");
        REQ_FEAT(f_f16i8.shaderInt8, "shaderInt8");
        REQ_FEAT(f_vmm.vulkanMemoryModel, "vulkanMemoryModel");
        REQ_FEAT(f_bda.bufferDeviceAddress, "bufferDeviceAddress");
        REQ_FEAT(f_tl.timelineSemaphore, "timelineSemaphore");
        REQ_FEAT(f_sync2.synchronization2, "synchronization2");
#undef REQ_FEAT
        if (pos > 0) {
            snprintf(errbuf, errbuf_sz, "missing required Vulkan features on %s: %s",
                     ctx->props.deviceName, missing);
            return -1;
        }
    }

    ctx->subgroup_size = sg_props.subgroupSize;
    ctx->min_subgroup_size = sg_ctrl_props.minSubgroupSize;
    ctx->max_subgroup_size = sg_ctrl_props.maxSubgroupSize;
    uint32_t can_req_sg32 = (f_sg.subgroupSizeControl && f_sg.computeFullSubgroups &&
                             (sg_ctrl_props.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
                             sg_ctrl_props.minSubgroupSize <= 32 &&
                             sg_ctrl_props.maxSubgroupSize >= 32) ? 1 : 0;
    uint32_t native_sg32 = (sg_props.subgroupSize == 32) ? 1 : 0;
    if (!can_req_sg32 && !native_sg32) {
        snprintf(errbuf, errbuf_sz,
                 "GPU %s does not support subgroup size 32 (native=%u, subgroupSizeControl=%u, range=%u..%u)",
                 ctx->props.deviceName, sg_props.subgroupSize, can_req_sg32,
                 sg_ctrl_props.minSubgroupSize, sg_ctrl_props.maxSubgroupSize);
        return -1;
    }

    ctx->has_shader_float16 = f_f16i8.shaderFloat16 ? 1 : 0;
    ctx->has_coop_matrix = (ext_coop && f_coop.cooperativeMatrix && f_f16i8.shaderFloat16) ? 1 : 0;
    ctx->has_float8 = (ext_f8 && f_f8.shaderFloat8) ? 1 : 0;
    ctx->has_float8_coop_matrix = (ext_f8 && f_f8.shaderFloat8CooperativeMatrix) ? 1 : 0;
    ctx->has_subgroup_size_control = can_req_sg32;
    ctx->has_pipeline_exec_props = (ext_pexec && f_pexec.pipelineExecutableInfo) ? 1 : 0;

    /* Find best compute+transfer queue family (prefer dedicated async compute family with >=4 queues) */
    uint32_t qf_count = 0;
    ctx->GetPhysicalDeviceQueueFamilyProperties(ctx->phys, &qf_count, NULL);
    VkQueueFamilyProperties* qfs = calloc(qf_count, sizeof(VkQueueFamilyProperties));
    ctx->GetPhysicalDeviceQueueFamilyProperties(ctx->phys, &qf_count, qfs);

    uint32_t best_qf = UINT32_MAX;
    uint32_t best_qcount = 0;
    for (uint32_t i = 0; i < qf_count; i++) {
        VkFlags req = VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
        if ((qfs[i].queueFlags & req) == req) {
            int is_dedicated_compute = ((qfs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) == 0);
            if (best_qf == UINT32_MAX ||
                (is_dedicated_compute && qfs[i].queueCount >= best_qcount) ||
                qfs[i].queueCount > best_qcount) {
                best_qf = i;
                best_qcount = qfs[i].queueCount;
            }
        }
    }
    free(qfs);
    if (best_qf == UINT32_MAX) {
        snprintf(errbuf, errbuf_sz, "no compute+transfer queue family found");
        return -1;
    }

    ctx->queue_family = best_qf;
    ctx->queue_count = best_qcount > 4 ? 4 : best_qcount;

    float prios[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    VkDeviceQueueCreateInfo qci = {0};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = ctx->queue_family;
    qci.queueCount = ctx->queue_count;
    qci.pQueuePriorities = prios;

    /* Enable only what we actually need, keeping queried feature chain clean */
    VkPhysicalDeviceFeatures core_feats = {0};
    core_feats.shaderInt64 = f2.features.shaderInt64;
    core_feats.shaderInt16 = f2.features.shaderInt16;

    /* Clear captureReplay / multiDevice flags we don't need */
    f_bda.bufferDeviceAddressCaptureReplay = VK_FALSE;
    f_bda.bufferDeviceAddressMultiDevice = VK_FALSE;
    f_coop.cooperativeMatrixRobustBufferAccess = VK_FALSE;

    VkDeviceCreateInfo dci = {0};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext = f2.pNext;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = enabled_ext_count;
    dci.ppEnabledExtensionNames = enabled_exts;
    dci.pEnabledFeatures = &core_feats;

    r = ctx->CreateDevice(ctx->phys, &dci, NULL, &ctx->device);
    if (r != VK_SUCCESS) {
        snprintf(errbuf, errbuf_sz, "vkCreateDevice failed: %d", r);
        return r;
    }

    LOAD_DEV(DestroyDevice);
    LOAD_DEV(GetDeviceQueue);
    LOAD_DEV(DeviceWaitIdle);
    LOAD_DEV(QueueWaitIdle);
    LOAD_DEV(CreateBuffer);
    LOAD_DEV(DestroyBuffer);
    LOAD_DEV(GetBufferMemoryRequirements);
    LOAD_DEV(BindBufferMemory);
    LOAD_DEV(GetBufferDeviceAddress);
    LOAD_DEV(AllocateMemory);
    LOAD_DEV(FreeMemory);
    LOAD_DEV(MapMemory);
    LOAD_DEV(UnmapMemory);
    LOAD_DEV(CreateShaderModule);
    LOAD_DEV(DestroyShaderModule);
    LOAD_DEV(CreatePipelineLayout);
    LOAD_DEV(DestroyPipelineLayout);
    LOAD_DEV(CreateComputePipelines);
    LOAD_DEV(DestroyPipeline);
    LOAD_DEV(CreateCommandPool);
    LOAD_DEV(DestroyCommandPool);
    LOAD_DEV(AllocateCommandBuffers);
    LOAD_DEV(ResetCommandBuffer);
    LOAD_DEV(BeginCommandBuffer);
    LOAD_DEV(EndCommandBuffer);
    LOAD_DEV(CmdBindPipeline);
    LOAD_DEV(CmdPushConstants);
    LOAD_DEV(CmdDispatch);
    LOAD_DEV(CmdCopyBuffer);
    LOAD_DEV(CmdPipelineBarrier2);
    LOAD_DEV(CmdResetQueryPool);
    LOAD_DEV(CmdWriteTimestamp2);
    LOAD_DEV(CreateSemaphore);
    LOAD_DEV(DestroySemaphore);
    LOAD_DEV(WaitSemaphores);
    LOAD_DEV(GetSemaphoreCounterValue);
    LOAD_DEV(QueueSubmit2);
    LOAD_DEV(CreateQueryPool);
    LOAD_DEV(DestroyQueryPool);
    LOAD_DEV(GetQueryPoolResults);

    if (ctx->has_debug_utils) {
        ctx->SetDebugUtilsObjectNameEXT = ctx->GetDeviceProcAddr(ctx->device, "vkSetDebugUtilsObjectNameEXT");
        ctx->CmdBeginDebugUtilsLabelEXT = ctx->GetDeviceProcAddr(ctx->device, "vkCmdBeginDebugUtilsLabelEXT");
        ctx->CmdEndDebugUtilsLabelEXT   = ctx->GetDeviceProcAddr(ctx->device, "vkCmdEndDebugUtilsLabelEXT");
    }
    if (ctx->has_pipeline_exec_props) {
        ctx->GetPipelineExecutablePropertiesKHR = ctx->GetDeviceProcAddr(ctx->device, "vkGetPipelineExecutablePropertiesKHR");
        ctx->GetPipelineExecutableStatisticsKHR = ctx->GetDeviceProcAddr(ctx->device, "vkGetPipelineExecutableStatisticsKHR");
        if (!ctx->GetPipelineExecutablePropertiesKHR || !ctx->GetPipelineExecutableStatisticsKHR) {
            ctx->has_pipeline_exec_props = 0;
        }
    }

    for (uint32_t i = 0; i < ctx->queue_count; i++) {
        ctx->GetDeviceQueue(ctx->device, ctx->queue_family, i, &ctx->queues[i]);
        VkSemaphoreTypeCreateInfo st = {0};
        st.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
        st.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        st.initialValue = 0;
        VkSemaphoreCreateInfo sci = {0};
        sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        sci.pNext = &st;
        ctx->CreateSemaphore(ctx->device, &sci, NULL, &ctx->fast_sem[i]);
        ctx->fast_val[i] = 0;
    }

    return VK_SUCCESS;
}

void soku_vk_destroy(soku_vk_ctx* ctx) {
    if (!ctx) return;
    if (ctx->device && ctx->DeviceWaitIdle) {
        ctx->DeviceWaitIdle(ctx->device);
    }
    if (ctx->device && ctx->DestroySemaphore) {
        for (uint32_t i = 0; i < ctx->queue_count && i < 4; i++) {
            if (ctx->fast_sem[i]) {
                ctx->DestroySemaphore(ctx->device, ctx->fast_sem[i], NULL);
                ctx->fast_sem[i] = VK_NULL_HANDLE;
            }
        }
    }
    if (ctx->device && ctx->DestroyDevice) {
        ctx->DestroyDevice(ctx->device, NULL);
        ctx->device = NULL;
    }
    if (ctx->instance && ctx->DestroyInstance) {
        ctx->DestroyInstance(ctx->instance, NULL);
        ctx->instance = NULL;
    }
    if (ctx->lib) {
        dlclose(ctx->lib);
        ctx->lib = NULL;
    }
}

VkResult soku_vk_query_coop_matrix_props(soku_vk_ctx* ctx, VkCooperativeMatrixPropertiesKHR* out, uint32_t* count) {
    if (!ctx->GetPhysicalDeviceCooperativeMatrixPropertiesKHR) {
        *count = 0;
        return VK_SUCCESS;
    }
    if (out != NULL) {
        for (uint32_t i = 0; i < *count; i++) {
            memset(&out[i], 0, sizeof(out[i]));
            out[i].sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
        }
    }
    return ctx->GetPhysicalDeviceCooperativeMatrixPropertiesKHR(ctx->phys, count, out);
}

VkResult soku_vk_create_buffer(soku_vk_ctx* ctx, VkDeviceSize size, VkFlags usage, VkBuffer* out_buf, VkMemoryRequirements* out_req) {
    VkBufferCreateInfo bi = {0};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = size;
    bi.usage = usage;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VkResult r = ctx->CreateBuffer(ctx->device, &bi, NULL, out_buf);
    if (r != VK_SUCCESS) return r;
    if (out_req) {
        ctx->GetBufferMemoryRequirements(ctx->device, *out_buf, out_req);
    }
    return VK_SUCCESS;
}

void soku_vk_destroy_buffer(soku_vk_ctx* ctx, VkBuffer buf) {
    if (buf) ctx->DestroyBuffer(ctx->device, buf, NULL);
}

VkDeviceAddress soku_vk_buffer_bda(soku_vk_ctx* ctx, VkBuffer buf) {
    VkBufferDeviceAddressInfo ai = {0};
    ai.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    ai.buffer = buf;
    return ctx->GetBufferDeviceAddress(ctx->device, &ai);
}

VkResult soku_vk_alloc_memory(soku_vk_ctx* ctx, VkDeviceSize size, uint32_t mem_type_idx, uint32_t bda, VkDeviceMemory* out_mem) {
    VkMemoryAllocateFlagsInfo fl = {0};
    fl.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    fl.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;

    VkMemoryAllocateInfo ai = {0};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.pNext = bda ? &fl : NULL;
    ai.allocationSize = size;
    ai.memoryTypeIndex = mem_type_idx;

    return ctx->AllocateMemory(ctx->device, &ai, NULL, out_mem);
}

VkResult soku_vk_bind_buffer_memory(soku_vk_ctx* ctx, VkBuffer buf, VkDeviceMemory mem, VkDeviceSize offset) {
    return ctx->BindBufferMemory(ctx->device, buf, mem, offset);
}

VkResult soku_vk_map_memory(soku_vk_ctx* ctx, VkDeviceMemory mem, VkDeviceSize offset, VkDeviceSize size, void** out_ptr) {
    return ctx->MapMemory(ctx->device, mem, offset, size, 0, out_ptr);
}

void soku_vk_unmap_memory(soku_vk_ctx* ctx, VkDeviceMemory mem) {
    ctx->UnmapMemory(ctx->device, mem);
}

void soku_vk_free_memory(soku_vk_ctx* ctx, VkDeviceMemory mem) {
    if (mem) ctx->FreeMemory(ctx->device, mem, NULL);
}

VkResult soku_vk_create_compute_pipeline(soku_vk_ctx* ctx, const uint32_t* spirv, size_t spirv_bytes, uint32_t push_const_size, uint32_t req_subgroup_size, VkShaderModule* out_mod, VkPipelineLayout* out_layout, VkPipeline* out_pipe) {
    VkShaderModuleCreateInfo smci = {0};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = spirv_bytes;
    smci.pCode = spirv;

    VkResult r = ctx->CreateShaderModule(ctx->device, &smci, NULL, out_mod);
    if (r != VK_SUCCESS) return r;

    VkPushConstantRange pcr = {0};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = push_const_size;

    VkPipelineLayoutCreateInfo plci = {0};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    if (push_const_size > 0) {
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
    }

    r = ctx->CreatePipelineLayout(ctx->device, &plci, NULL, out_layout);
    if (r != VK_SUCCESS) {
        ctx->DestroyShaderModule(ctx->device, *out_mod, NULL);
        *out_mod = VK_NULL_HANDLE;
        return r;
    }

    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sgci = {0};
    sgci.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
    sgci.requiredSubgroupSize = req_subgroup_size;

    VkComputePipelineCreateInfo cpci = {0};
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    if (ctx->capture_pipe_stats && ctx->has_pipeline_exec_props) {
        cpci.flags = VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;
    }
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = *out_mod;
    cpci.stage.pName = "main";
    if (req_subgroup_size > 0) {
        if (ctx->has_subgroup_size_control &&
            req_subgroup_size >= ctx->min_subgroup_size &&
            req_subgroup_size <= ctx->max_subgroup_size) {
            cpci.stage.pNext = &sgci;
            cpci.stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
        } else if (ctx->subgroup_size != req_subgroup_size) {
            ctx->DestroyPipelineLayout(ctx->device, *out_layout, NULL);
            ctx->DestroyShaderModule(ctx->device, *out_mod, NULL);
            *out_layout = VK_NULL_HANDLE;
            *out_mod = VK_NULL_HANDLE;
            return -1;
        }
    }
    cpci.layout = *out_layout;

    r = ctx->CreateComputePipelines(ctx->device, VK_NULL_HANDLE, 1, &cpci, NULL, out_pipe);
    if (r != VK_SUCCESS) {
        ctx->DestroyPipelineLayout(ctx->device, *out_layout, NULL);
        ctx->DestroyShaderModule(ctx->device, *out_mod, NULL);
        *out_layout = VK_NULL_HANDLE;
        *out_mod = VK_NULL_HANDLE;
        return r;
    }
    return VK_SUCCESS;
}

void soku_vk_destroy_compute_pipeline(soku_vk_ctx* ctx, VkShaderModule mod, VkPipelineLayout layout, VkPipeline pipe) {
    if (pipe) ctx->DestroyPipeline(ctx->device, pipe, NULL);
    if (layout) ctx->DestroyPipelineLayout(ctx->device, layout, NULL);
    if (mod) ctx->DestroyShaderModule(ctx->device, mod, NULL);
}

VkResult soku_vk_create_command_pool(soku_vk_ctx* ctx, VkCommandPool* out_pool) {
    VkCommandPoolCreateInfo ci = {0};
    ci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    ci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    ci.queueFamilyIndex = ctx->queue_family;
    return ctx->CreateCommandPool(ctx->device, &ci, NULL, out_pool);
}

void soku_vk_destroy_command_pool(soku_vk_ctx* ctx, VkCommandPool pool) {
    if (pool) ctx->DestroyCommandPool(ctx->device, pool, NULL);
}

VkResult soku_vk_alloc_command_buffer(soku_vk_ctx* ctx, VkCommandPool pool, VkCommandBuffer* out_cb) {
    VkCommandBufferAllocateInfo ai = {0};
    ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.commandPool = pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    return ctx->AllocateCommandBuffers(ctx->device, &ai, out_cb);
}

VkResult soku_vk_begin_cmd(soku_vk_ctx* ctx, VkCommandBuffer cb, VkFlags usage_flags) {
    VkResult r = ctx->ResetCommandBuffer(cb, 0);
    if (r != VK_SUCCESS) return r;
    VkCommandBufferBeginInfo bi = {0};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = usage_flags;
    return ctx->BeginCommandBuffer(cb, &bi);
}

VkResult soku_vk_end_cmd(soku_vk_ctx* ctx, VkCommandBuffer cb) {
    return ctx->EndCommandBuffer(cb);
}

void soku_vk_cmd_bind_dispatch(soku_vk_ctx* ctx, VkCommandBuffer cb, VkPipeline pipe, VkPipelineLayout layout, const void* push_data, uint32_t push_size, uint32_t gx, uint32_t gy, uint32_t gz) {
    ctx->CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    if (push_data && push_size > 0) {
        ctx->CmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_size, push_data);
    }
    ctx->CmdDispatch(cb, gx, gy, gz);
}

void soku_vk_cmd_barrier_compute(soku_vk_ctx* ctx, VkCommandBuffer cb) {
    VkMemoryBarrier2 mb = {0};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    mb.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    mb.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;

    VkDependencyInfo di = {0};
    di.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    di.memoryBarrierCount = 1;
    di.pMemoryBarriers = &mb;
    ctx->CmdPipelineBarrier2(cb, &di);
}

void soku_vk_cmd_barrier_all(soku_vk_ctx* ctx, VkCommandBuffer cb) {
    VkMemoryBarrier2 mb = {0};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
    mb.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT | VK_PIPELINE_STAGE_2_HOST_BIT;
    mb.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_HOST_READ_BIT;

    VkDependencyInfo di = {0};
    di.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    di.memoryBarrierCount = 1;
    di.pMemoryBarriers = &mb;
    ctx->CmdPipelineBarrier2(cb, &di);
}

void soku_vk_cmd_copy_buffer(soku_vk_ctx* ctx, VkCommandBuffer cb, VkBuffer src, VkDeviceSize src_off, VkBuffer dst, VkDeviceSize dst_off, VkDeviceSize size) {
    VkBufferCopy region = {src_off, dst_off, size};
    ctx->CmdCopyBuffer(cb, src, dst, 1, &region);
}

void soku_vk_cmd_reset_queries(soku_vk_ctx* ctx, VkCommandBuffer cb, VkQueryPool qp, uint32_t first, uint32_t count) {
    ctx->CmdResetQueryPool(cb, qp, first, count);
}

void soku_vk_cmd_write_timestamp(soku_vk_ctx* ctx, VkCommandBuffer cb, VkFlags64 stage, VkQueryPool qp, uint32_t query) {
    ctx->CmdWriteTimestamp2(cb, stage, qp, query);
}

static VkResult wait_timeline_semaphore(soku_vk_ctx* ctx, VkSemaphore sem, uint64_t val, uint64_t timeout_ns) {
    /* Fast user-space poll before entering kernel DRM syncobj wait */
    for (int i = 0; i < 64; i++) {
        uint64_t cur = 0;
        if (ctx->GetSemaphoreCounterValue(ctx->device, sem, &cur) == VK_SUCCESS && cur >= val) {
            return VK_SUCCESS;
        }
    }
    VkSemaphoreWaitInfo wi = {0};
    wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
    wi.semaphoreCount = 1;
    wi.pSemaphores = &sem;
    wi.pValues = &val;
    return ctx->WaitSemaphores(ctx->device, &wi, timeout_ns);
}

VkResult soku_vk_submit_async(soku_vk_ctx* ctx, uint32_t queue_idx, VkCommandBuffer cb, uint64_t* out_signal_val) {
    if (queue_idx >= ctx->queue_count) queue_idx = 0;

    VkSemaphore sem = ctx->fast_sem[queue_idx];
    uint64_t sig_val = ctx->fast_val[queue_idx] + 1;

    VkCommandBufferSubmitInfo cbsi = {0};
    cbsi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
    cbsi.commandBuffer = cb;

    VkSemaphoreSubmitInfo ssi = {0};
    ssi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
    ssi.semaphore = sem;
    ssi.value = sig_val;
    ssi.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;

    VkSubmitInfo2 si = {0};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
    si.commandBufferInfoCount = 1;
    si.pCommandBufferInfos = &cbsi;
    si.signalSemaphoreInfoCount = 1;
    si.pSignalSemaphoreInfos = &ssi;

    VkResult r = ctx->QueueSubmit2(ctx->queues[queue_idx], 1, &si, VK_NULL_HANDLE);
    if (r == VK_SUCCESS) {
        ctx->fast_val[queue_idx] = sig_val;
        if (out_signal_val) *out_signal_val = sig_val;
    }
    return r;
}

VkResult soku_vk_wait_timeline(soku_vk_ctx* ctx, uint32_t queue_idx, uint64_t val) {
    if (queue_idx >= ctx->queue_count) queue_idx = 0;
    if (val == 0) return VK_SUCCESS;
    return wait_timeline_semaphore(ctx, ctx->fast_sem[queue_idx], val, UINT64_MAX);
}

VkResult soku_vk_submit_and_wait(soku_vk_ctx* ctx, uint32_t queue_idx, VkCommandBuffer cb) {
    uint64_t sig_val = 0;
    VkResult r = soku_vk_submit_async(ctx, queue_idx, cb, &sig_val);
    if (r != VK_SUCCESS) return r;
    return soku_vk_wait_timeline(ctx, queue_idx, sig_val);
}

VkResult soku_vk_create_timestamp_pool(soku_vk_ctx* ctx, uint32_t count, VkQueryPool* out_qp) {
    VkQueryPoolCreateInfo ci = {0};
    ci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    ci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    ci.queryCount = count;
    return ctx->CreateQueryPool(ctx->device, &ci, NULL, out_qp);
}

void soku_vk_destroy_query_pool(soku_vk_ctx* ctx, VkQueryPool qp) {
    if (qp) ctx->DestroyQueryPool(ctx->device, qp, NULL);
}

VkResult soku_vk_get_timestamps(soku_vk_ctx* ctx, VkQueryPool qp, uint32_t first, uint32_t count, uint64_t* out_vals) {
    return ctx->GetQueryPoolResults(
        ctx->device, qp, first, count,
        (size_t)count * sizeof(uint64_t), out_vals, sizeof(uint64_t),
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
}

VkResult soku_vk_queue_wait_idle(soku_vk_ctx* ctx, uint32_t queue_idx) {
    if (queue_idx >= ctx->queue_count) queue_idx = 0;
    return ctx->QueueWaitIdle(ctx->queues[queue_idx]);
}

VkResult soku_vk_device_wait_idle(soku_vk_ctx* ctx) {
    return ctx->DeviceWaitIdle(ctx->device);
}

void soku_vk_set_capture_pipe_stats(soku_vk_ctx* ctx, uint32_t enable) {
    if (ctx) ctx->capture_pipe_stats = enable ? 1 : 0;
}

VkResult soku_vk_set_pipeline_name(soku_vk_ctx* ctx, VkPipeline pipe, const char* name) {
    if (!ctx || !ctx->has_debug_utils || !ctx->SetDebugUtilsObjectNameEXT || !pipe || !name) {
        return VK_SUCCESS;
    }
    VkDebugUtilsObjectNameInfoEXT info = {0};
    info.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT;
    info.objectType = VK_OBJECT_TYPE_PIPELINE;
    info.objectHandle = (uint64_t)pipe;
    info.pObjectName = name;
    return ctx->SetDebugUtilsObjectNameEXT(ctx->device, &info);
}

void soku_vk_cmd_begin_label(soku_vk_ctx* ctx, VkCommandBuffer cb, const char* name, float r, float g, float b) {
    if (!ctx || !ctx->has_debug_utils || !ctx->CmdBeginDebugUtilsLabelEXT || !cb || !name) return;
    VkDebugUtilsLabelEXT lbl = {0};
    lbl.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT;
    lbl.pLabelName = name;
    lbl.color[0] = r;
    lbl.color[1] = g;
    lbl.color[2] = b;
    lbl.color[3] = 1.0f;
    ctx->CmdBeginDebugUtilsLabelEXT(cb, &lbl);
}

void soku_vk_cmd_end_label(soku_vk_ctx* ctx, VkCommandBuffer cb) {
    if (!ctx || !ctx->has_debug_utils || !ctx->CmdEndDebugUtilsLabelEXT || !cb) return;
    ctx->CmdEndDebugUtilsLabelEXT(cb);
}

VkResult soku_vk_get_pipeline_stats(soku_vk_ctx* ctx, VkPipeline pipe, uint32_t* out_subgroup_size, soku_pipe_stat* out_stats, uint32_t* inout_count) {
    if (!ctx || !ctx->has_pipeline_exec_props || !pipe || !inout_count) {
        if (inout_count) *inout_count = 0;
        return -1;
    }
    VkPipelineInfoKHR pinfo = {0};
    pinfo.sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR;
    pinfo.pipeline = pipe;
    uint32_t exec_count = 0;
    VkResult r = ctx->GetPipelineExecutablePropertiesKHR(ctx->device, &pinfo, &exec_count, NULL);
    if (r != VK_SUCCESS || exec_count == 0) {
        *inout_count = 0;
        return r != VK_SUCCESS ? r : -1;
    }
    VkPipelineExecutablePropertiesKHR* execs = calloc(exec_count, sizeof(VkPipelineExecutablePropertiesKHR));
    if (!execs) return -1;
    for (uint32_t i = 0; i < exec_count; i++) {
        execs[i].sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR;
    }
    r = ctx->GetPipelineExecutablePropertiesKHR(ctx->device, &pinfo, &exec_count, execs);
    if (r == VK_SUCCESS && out_subgroup_size) {
        *out_subgroup_size = execs[0].subgroupSize;
    }
    free(execs);
    if (r != VK_SUCCESS) {
        *inout_count = 0;
        return r;
    }

    VkPipelineExecutableInfoKHR einfo = {0};
    einfo.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR;
    einfo.pipeline = pipe;
    einfo.executableIndex = 0;
    uint32_t stat_count = 0;
    r = ctx->GetPipelineExecutableStatisticsKHR(ctx->device, &einfo, &stat_count, NULL);
    if (r != VK_SUCCESS) {
        *inout_count = 0;
        return r;
    }
    if (stat_count == 0) {
        *inout_count = 0;
        return VK_SUCCESS;
    }
    VkPipelineExecutableStatisticKHR* raw = calloc(stat_count, sizeof(VkPipelineExecutableStatisticKHR));
    if (!raw) return -1;
    for (uint32_t i = 0; i < stat_count; i++) {
        raw[i].sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR;
    }
    r = ctx->GetPipelineExecutableStatisticsKHR(ctx->device, &einfo, &stat_count, raw);
    if (r != VK_SUCCESS) {
        free(raw);
        *inout_count = 0;
        return r;
    }
    uint32_t cap = *inout_count;
    uint32_t n = stat_count < cap ? stat_count : cap;
    for (uint32_t i = 0; i < n; i++) {
        memset(&out_stats[i], 0, sizeof(soku_pipe_stat));
        strncpy(out_stats[i].name, raw[i].name, sizeof(out_stats[i].name) - 1);
        out_stats[i].format = raw[i].format;
        switch (raw[i].format) {
        case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR:
            out_stats[i].u64 = raw[i].value.b32;
            break;
        case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR:
            out_stats[i].i64 = raw[i].value.i64;
            break;
        case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR:
            out_stats[i].u64 = raw[i].value.u64;
            break;
        case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_FLOAT64_KHR:
            out_stats[i].f64 = raw[i].value.f64;
            break;
        }
    }
    free(raw);
    *inout_count = n;
    return VK_SUCCESS;
}
