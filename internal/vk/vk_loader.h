#ifndef SOKUYAKU_VK_LOADER_H
#define SOKUYAKU_VK_LOADER_H

#include "vk_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct soku_vk_ctx {
    void* lib;
    VkInstance instance;
    VkPhysicalDevice phys;
    VkDevice device;

    uint32_t device_index;
    uint32_t queue_family;
    uint32_t queue_count;
    VkQueue queues[4];

    VkPhysicalDeviceProperties props;
    VkPhysicalDeviceMemoryProperties mem_props;

    uint32_t has_coop_matrix;
    uint32_t has_shader_float16;
    uint32_t has_float8;
    uint32_t has_float8_coop_matrix;
    uint32_t subgroup_size;
    uint32_t min_subgroup_size;
    uint32_t max_subgroup_size;
    uint32_t has_subgroup_size_control;
    uint32_t has_debug_utils;
    uint32_t has_pipeline_exec_props;
    uint32_t capture_pipe_stats;

    /* Function pointers */
    void* (*GetInstanceProcAddr)(VkInstance, const char*);
    void* (*GetDeviceProcAddr)(VkDevice, const char*);

    VkResult (*EnumerateInstanceExtensionProperties)(const char*, uint32_t*, VkExtensionProperties*);
    VkResult (*CreateInstance)(const VkInstanceCreateInfo*, const void*, VkInstance*);
    void     (*DestroyInstance)(VkInstance, const void*);
    VkResult (*EnumeratePhysicalDevices)(VkInstance, uint32_t*, VkPhysicalDevice*);
    void     (*GetPhysicalDeviceProperties)(VkPhysicalDevice, VkPhysicalDeviceProperties*);
    void     (*GetPhysicalDeviceProperties2)(VkPhysicalDevice, VkPhysicalDeviceProperties2*);
    void     (*GetPhysicalDeviceFeatures2)(VkPhysicalDevice, VkPhysicalDeviceFeatures2*);
    void     (*GetPhysicalDeviceMemoryProperties)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties*);
    void     (*GetPhysicalDeviceQueueFamilyProperties)(VkPhysicalDevice, uint32_t*, VkQueueFamilyProperties*);
    VkResult (*EnumerateDeviceExtensionProperties)(VkPhysicalDevice, const char*, uint32_t*, VkExtensionProperties*);
    VkResult (*GetPhysicalDeviceCooperativeMatrixPropertiesKHR)(VkPhysicalDevice, uint32_t*, VkCooperativeMatrixPropertiesKHR*);
    VkResult (*CreateDevice)(VkPhysicalDevice, const VkDeviceCreateInfo*, const void*, VkDevice*);

    void     (*DestroyDevice)(VkDevice, const void*);
    void     (*GetDeviceQueue)(VkDevice, uint32_t, uint32_t, VkQueue*);
    VkResult (*DeviceWaitIdle)(VkDevice);
    VkResult (*QueueWaitIdle)(VkQueue);

    VkResult (*CreateBuffer)(VkDevice, const VkBufferCreateInfo*, const void*, VkBuffer*);
    void     (*DestroyBuffer)(VkDevice, VkBuffer, const void*);
    void     (*GetBufferMemoryRequirements)(VkDevice, VkBuffer, VkMemoryRequirements*);
    VkResult (*BindBufferMemory)(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize);
    VkDeviceAddress (*GetBufferDeviceAddress)(VkDevice, const VkBufferDeviceAddressInfo*);

    VkResult (*AllocateMemory)(VkDevice, const VkMemoryAllocateInfo*, const void*, VkDeviceMemory*);
    void     (*FreeMemory)(VkDevice, VkDeviceMemory, const void*);
    VkResult (*MapMemory)(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, void**);
    void     (*UnmapMemory)(VkDevice, VkDeviceMemory);

    VkResult (*CreateShaderModule)(VkDevice, const VkShaderModuleCreateInfo*, const void*, VkShaderModule*);
    void     (*DestroyShaderModule)(VkDevice, VkShaderModule, const void*);
    VkResult (*CreatePipelineLayout)(VkDevice, const VkPipelineLayoutCreateInfo*, const void*, VkPipelineLayout*);
    void     (*DestroyPipelineLayout)(VkDevice, VkPipelineLayout, const void*);
    VkResult (*CreateComputePipelines)(VkDevice, VkPipelineCache, uint32_t, const VkComputePipelineCreateInfo*, const void*, VkPipeline*);
    void     (*DestroyPipeline)(VkDevice, VkPipeline, const void*);

    VkResult (*CreateCommandPool)(VkDevice, const VkCommandPoolCreateInfo*, const void*, VkCommandPool*);
    void     (*DestroyCommandPool)(VkDevice, VkCommandPool, const void*);
    VkResult (*AllocateCommandBuffers)(VkDevice, const VkCommandBufferAllocateInfo*, VkCommandBuffer*);
    VkResult (*ResetCommandBuffer)(VkCommandBuffer, VkFlags);
    VkResult (*BeginCommandBuffer)(VkCommandBuffer, const VkCommandBufferBeginInfo*);
    VkResult (*EndCommandBuffer)(VkCommandBuffer);
    void     (*CmdBindPipeline)(VkCommandBuffer, uint32_t, VkPipeline);
    void     (*CmdPushConstants)(VkCommandBuffer, VkPipelineLayout, VkFlags, uint32_t, uint32_t, const void*);
    void     (*CmdDispatch)(VkCommandBuffer, uint32_t, uint32_t, uint32_t);
    void     (*CmdCopyBuffer)(VkCommandBuffer, VkBuffer, VkBuffer, uint32_t, const VkBufferCopy*);
    void     (*CmdPipelineBarrier2)(VkCommandBuffer, const VkDependencyInfo*);
    void     (*CmdResetQueryPool)(VkCommandBuffer, VkQueryPool, uint32_t, uint32_t);
    void     (*CmdWriteTimestamp2)(VkCommandBuffer, VkFlags64, VkQueryPool, uint32_t);

    VkResult (*CreateSemaphore)(VkDevice, const VkSemaphoreCreateInfo*, const void*, VkSemaphore*);
    void     (*DestroySemaphore)(VkDevice, VkSemaphore, const void*);
    VkResult (*WaitSemaphores)(VkDevice, const VkSemaphoreWaitInfo*, uint64_t);
    VkResult (*GetSemaphoreCounterValue)(VkDevice, VkSemaphore, uint64_t*);
    VkResult (*QueueSubmit2)(VkQueue, uint32_t, const VkSubmitInfo2*, VkFence);

    VkResult (*CreateQueryPool)(VkDevice, const VkQueryPoolCreateInfo*, const void*, VkQueryPool*);
    void     (*DestroyQueryPool)(VkDevice, VkQueryPool, const void*);
    VkResult (*GetQueryPoolResults)(VkDevice, VkQueryPool, uint32_t, uint32_t, size_t, void*, VkDeviceSize, VkFlags);

    /* Optional profiling/debug extensions */
    VkResult (*SetDebugUtilsObjectNameEXT)(VkDevice, const VkDebugUtilsObjectNameInfoEXT*);
    void     (*CmdBeginDebugUtilsLabelEXT)(VkCommandBuffer, const VkDebugUtilsLabelEXT*);
    void     (*CmdEndDebugUtilsLabelEXT)(VkCommandBuffer);
    VkResult (*GetPipelineExecutablePropertiesKHR)(VkDevice, const VkPipelineInfoKHR*, uint32_t*, VkPipelineExecutablePropertiesKHR*);
    VkResult (*GetPipelineExecutableStatisticsKHR)(VkDevice, const VkPipelineExecutableInfoKHR*, uint32_t*, VkPipelineExecutableStatisticKHR*);

    /* Reusable per-queue timeline semaphores for zero-allocation SubmitAndWait */
    VkSemaphore fast_sem[4];
    uint64_t    fast_val[4];
} soku_vk_ctx;

typedef struct soku_vk_device_info {
    uint32_t index;
    char     name[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE];
    uint32_t api_version;
    uint32_t vendor_id;
    uint32_t device_id;
    uint32_t device_type;
    uint32_t subgroup_size;
    uint32_t min_subgroup_size;
    uint32_t max_subgroup_size;
    uint32_t has_subgroup_size_control;
    uint32_t has_coop_f16;
    uint32_t supported;
    char     reason[256];
} soku_vk_device_info;

VkResult soku_vk_init(soku_vk_ctx* ctx, char* errbuf, size_t errbuf_sz);
VkResult soku_vk_init_device(soku_vk_ctx* ctx, int32_t device_index, char* errbuf, size_t errbuf_sz);
VkResult soku_vk_list_devices(soku_vk_device_info* out, uint32_t max_count, uint32_t* out_count, char* errbuf, size_t errbuf_sz);
void     soku_vk_destroy(soku_vk_ctx* ctx);

VkResult soku_vk_query_coop_matrix_props(soku_vk_ctx* ctx, VkCooperativeMatrixPropertiesKHR* out, uint32_t* count);

VkResult soku_vk_create_buffer(soku_vk_ctx* ctx, VkDeviceSize size, VkFlags usage, VkBuffer* out_buf, VkMemoryRequirements* out_req);
void     soku_vk_destroy_buffer(soku_vk_ctx* ctx, VkBuffer buf);
VkDeviceAddress soku_vk_buffer_bda(soku_vk_ctx* ctx, VkBuffer buf);

VkResult soku_vk_alloc_memory(soku_vk_ctx* ctx, VkDeviceSize size, uint32_t mem_type_idx, uint32_t bda, VkDeviceMemory* out_mem);
VkResult soku_vk_bind_buffer_memory(soku_vk_ctx* ctx, VkBuffer buf, VkDeviceMemory mem, VkDeviceSize offset);
VkResult soku_vk_map_memory(soku_vk_ctx* ctx, VkDeviceMemory mem, VkDeviceSize offset, VkDeviceSize size, void** out_ptr);
void     soku_vk_unmap_memory(soku_vk_ctx* ctx, VkDeviceMemory mem);
void     soku_vk_free_memory(soku_vk_ctx* ctx, VkDeviceMemory mem);

VkResult soku_vk_create_compute_pipeline(soku_vk_ctx* ctx, const uint32_t* spirv, size_t spirv_bytes, uint32_t push_const_size, uint32_t req_subgroup_size, VkShaderModule* out_mod, VkPipelineLayout* out_layout, VkPipeline* out_pipe);
void     soku_vk_destroy_compute_pipeline(soku_vk_ctx* ctx, VkShaderModule mod, VkPipelineLayout layout, VkPipeline pipe);

VkResult soku_vk_create_command_pool(soku_vk_ctx* ctx, VkCommandPool* out_pool);
void     soku_vk_destroy_command_pool(soku_vk_ctx* ctx, VkCommandPool pool);
VkResult soku_vk_alloc_command_buffer(soku_vk_ctx* ctx, VkCommandPool pool, VkCommandBuffer* out_cb);
VkResult soku_vk_begin_cmd(soku_vk_ctx* ctx, VkCommandBuffer cb, VkFlags usage_flags);
VkResult soku_vk_end_cmd(soku_vk_ctx* ctx, VkCommandBuffer cb);
void     soku_vk_cmd_bind_dispatch(soku_vk_ctx* ctx, VkCommandBuffer cb, VkPipeline pipe, VkPipelineLayout layout, const void* push_data, uint32_t push_size, uint32_t gx, uint32_t gy, uint32_t gz);
void     soku_vk_cmd_barrier_compute(soku_vk_ctx* ctx, VkCommandBuffer cb);
void     soku_vk_cmd_barrier_all(soku_vk_ctx* ctx, VkCommandBuffer cb);
void     soku_vk_cmd_copy_buffer(soku_vk_ctx* ctx, VkCommandBuffer cb, VkBuffer src, VkDeviceSize src_off, VkBuffer dst, VkDeviceSize dst_off, VkDeviceSize size);
void     soku_vk_cmd_reset_queries(soku_vk_ctx* ctx, VkCommandBuffer cb, VkQueryPool qp, uint32_t first, uint32_t count);
void     soku_vk_cmd_write_timestamp(soku_vk_ctx* ctx, VkCommandBuffer cb, VkFlags64 stage, VkQueryPool qp, uint32_t query);

VkResult soku_vk_submit_async(soku_vk_ctx* ctx, uint32_t queue_idx, VkCommandBuffer cb, uint64_t* out_signal_val);
VkResult soku_vk_wait_timeline(soku_vk_ctx* ctx, uint32_t queue_idx, uint64_t val);
VkResult soku_vk_submit_and_wait(soku_vk_ctx* ctx, uint32_t queue_idx, VkCommandBuffer cb);

VkResult soku_vk_create_timestamp_pool(soku_vk_ctx* ctx, uint32_t count, VkQueryPool* out_qp);
void     soku_vk_destroy_query_pool(soku_vk_ctx* ctx, VkQueryPool qp);
VkResult soku_vk_get_timestamps(soku_vk_ctx* ctx, VkQueryPool qp, uint32_t first, uint32_t count, uint64_t* out_vals);
VkResult soku_vk_queue_wait_idle(soku_vk_ctx* ctx, uint32_t queue_idx);
VkResult soku_vk_device_wait_idle(soku_vk_ctx* ctx);

typedef struct soku_pipe_stat {
    char     name[256];
    uint32_t format; /* 0=bool, 1=i64, 2=u64, 3=f64 */
    int64_t  i64;
    uint64_t u64;
    double   f64;
} soku_pipe_stat;

void     soku_vk_set_capture_pipe_stats(soku_vk_ctx* ctx, uint32_t enable);
VkResult soku_vk_set_pipeline_name(soku_vk_ctx* ctx, VkPipeline pipe, const char* name);
void     soku_vk_cmd_begin_label(soku_vk_ctx* ctx, VkCommandBuffer cb, const char* name, float r, float g, float b);
void     soku_vk_cmd_end_label(soku_vk_ctx* ctx, VkCommandBuffer cb);
VkResult soku_vk_get_pipeline_stats(soku_vk_ctx* ctx, VkPipeline pipe, uint32_t* out_subgroup_size, soku_pipe_stat* out_stats, uint32_t* inout_count);

#ifdef __cplusplus
}
#endif

#endif /* SOKUYAKU_VK_LOADER_H */
