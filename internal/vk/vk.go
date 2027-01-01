package vk

/*
#cgo LDFLAGS: -ldl
#include "vk_loader.h"
#include <stdlib.h>
*/
import "C"

import (
	"fmt"
	"os"
	"strconv"
	"strings"
	"sync"
	"unsafe"
)

// Constants re-exported for Go callers.
const (
	MemPropDeviceLocal  uint32 = C.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
	MemPropHostVisible  uint32 = C.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
	MemPropHostCoherent uint32 = C.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
	MemPropHostCached   uint32 = C.VK_MEMORY_PROPERTY_HOST_CACHED_BIT

	BufUsageTransferSrc uint32 = C.VK_BUFFER_USAGE_TRANSFER_SRC_BIT
	BufUsageTransferDst uint32 = C.VK_BUFFER_USAGE_TRANSFER_DST_BIT
	BufUsageStorage     uint32 = C.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
	BufUsageBDA         uint32 = C.VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT

	CmdUsageOneTime      uint32 = C.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
	CmdUsageSimultaneous uint32 = C.VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT

	StageTopOfPipe    uint64 = C.VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT
	StageCompute      uint64 = C.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
	StageAllTransfer  uint64 = C.VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT
	StageCopy         uint64 = C.VK_PIPELINE_STAGE_2_COPY_BIT
	StageBottomOfPipe uint64 = C.VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT
	StageAllCommands  uint64 = C.VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT

	CompFloat16    uint32 = C.VK_COMPONENT_TYPE_FLOAT16_KHR
	CompFloat32    uint32 = C.VK_COMPONENT_TYPE_FLOAT32_KHR
	CompFloat64    uint32 = C.VK_COMPONENT_TYPE_FLOAT64_KHR
	CompSInt8      uint32 = C.VK_COMPONENT_TYPE_SINT8_KHR
	CompSInt16     uint32 = C.VK_COMPONENT_TYPE_SINT16_KHR
	CompSInt32     uint32 = C.VK_COMPONENT_TYPE_SINT32_KHR
	CompSInt64     uint32 = C.VK_COMPONENT_TYPE_SINT64_KHR
	CompUInt8      uint32 = C.VK_COMPONENT_TYPE_UINT8_KHR
	CompUInt16     uint32 = C.VK_COMPONENT_TYPE_UINT16_KHR
	CompUInt32     uint32 = C.VK_COMPONENT_TYPE_UINT32_KHR
	CompUInt64     uint32 = C.VK_COMPONENT_TYPE_UINT64_KHR
	CompBFloat16   uint32 = C.VK_COMPONENT_TYPE_BFLOAT16_KHR
	CompFloat8E4M3 uint32 = C.VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT
	CompFloat8E5M2 uint32 = C.VK_COMPONENT_TYPE_FLOAT8_E5M2_EXT

	ScopeDevice      uint32 = C.VK_SCOPE_DEVICE_KHR
	ScopeWorkgroup   uint32 = C.VK_SCOPE_WORKGROUP_KHR
	ScopeSubgroup    uint32 = C.VK_SCOPE_SUBGROUP_KHR
	ScopeQueueFamily uint32 = C.VK_SCOPE_QUEUE_FAMILY_KHR
)

// ComponentTypeName returns a human-readable name for VkComponentTypeKHR.
func ComponentTypeName(t uint32) string {
	switch t {
	case CompFloat16:
		return "F16"
	case CompFloat32:
		return "F32"
	case CompFloat64:
		return "F64"
	case CompSInt8:
		return "S8"
	case CompSInt16:
		return "S16"
	case CompSInt32:
		return "S32"
	case CompSInt64:
		return "S64"
	case CompUInt8:
		return "U8"
	case CompUInt16:
		return "U16"
	case CompUInt32:
		return "U32"
	case CompUInt64:
		return "U64"
	case CompBFloat16:
		return "BF16"
	case CompFloat8E4M3:
		return "FP8_E4M3"
	case CompFloat8E5M2:
		return "FP8_E5M2"
	default:
		return fmt.Sprintf("UNKNOWN(%d)", t)
	}
}

// ScopeName returns a human-readable name for VkScopeKHR.
func ScopeName(s uint32) string {
	switch s {
	case ScopeDevice:
		return "Device"
	case ScopeWorkgroup:
		return "Workgroup"
	case ScopeSubgroup:
		return "Subgroup"
	case ScopeQueueFamily:
		return "QueueFamily"
	default:
		return fmt.Sprintf("Scope(%d)", s)
	}
}

// DeviceInfo summarizes physical device capabilities and limits.
type DeviceInfo struct {
	DeviceIndex                int
	Name                       string
	APIVersion                 uint32
	VendorID                   uint32
	DeviceID                   uint32
	DeviceType                 uint32
	QueueFamily                uint32
	QueueCount                 uint32
	TimestampPeriodNS          float32
	MaxPushConstantsSize       uint32
	MaxComputeSharedMemorySize uint32
	SubgroupSize               uint32
	MinSubgroupSize            uint32
	MaxSubgroupSize            uint32
	HasShaderFloat16           bool
	HasCoopMatrix              bool
	HasFloat8                  bool
	HasFloat8CoopMatrix        bool
	HasSubgroupSizeControl     bool
	HasDebugUtils              bool
	HasPipelineExecProps       bool
}

// PhysicalDeviceSummary describes a Vulkan physical device discovered by ListDevices.
type PhysicalDeviceSummary struct {
	Index                  int
	Name                   string
	APIVersion             uint32
	VendorID               uint32
	DeviceID               uint32
	DeviceType             uint32
	SubgroupSize           uint32
	MinSubgroupSize        uint32
	MaxSubgroupSize        uint32
	HasSubgroupSizeControl bool
	HasCoopF16             bool
	Supported              bool
	Reason                 string
}

// DeviceTypeName returns a human-readable label for VkPhysicalDeviceType.
func DeviceTypeName(t uint32) string {
	switch t {
	case 1:
		return "integrated"
	case 2:
		return "discrete"
	case 3:
		return "virtual"
	case 4:
		return "cpu"
	default:
		return "other"
	}
}

// FormatAPIVersion formats a packed Vulkan API version (e.g. 1.4.354).
func FormatAPIVersion(v uint32) string {
	return fmt.Sprintf("%d.%d.%d", (v>>22)&0x7f, (v>>12)&0x3ff, v&0xfff)
}

type memoryTypeInfo struct {
	index         uint32
	propertyFlags uint32
}

type CoopMatrixProps struct {
	M                      uint32
	N                      uint32
	K                      uint32
	AType                  uint32
	BType                  uint32
	CType                  uint32
	ResultType             uint32
	SaturatingAccumulation bool
	Scope                  uint32
}

// DispatchHook receives zero-overhead callbacks when attached to Context for GPU profiling.
type DispatchHook interface {
	BeforeDispatch(cb *CommandBuffer, pipe *ComputePipeline, gx, gy, gz uint32)
	AfterDispatch(cb *CommandBuffer, pipe *ComputePipeline, gx, gy, gz uint32)
	OnBarrier(cb *CommandBuffer)
	OnCopyBuffer(cb *CommandBuffer, size uint64)
}

type Context struct {
	c        *C.soku_vk_ctx
	Info     DeviceInfo
	Hook     DispatchHook
	memTypes []memoryTypeInfo
	queueMu  []sync.Mutex
}

// ListDevices enumerates all Vulkan physical devices and probes sokuyaku compatibility.
func ListDevices() ([]PhysicalDeviceSummary, error) {
	const maxDevices = 32
	var raw [maxDevices]C.soku_vk_device_info
	var count C.uint32_t
	var errbuf [512]C.char
	r := C.soku_vk_list_devices(&raw[0], maxDevices, &count, &errbuf[0], C.size_t(len(errbuf)))
	if r != C.VK_SUCCESS {
		return nil, fmt.Errorf("vk list devices failed (VkResult=%d): %s", int32(r), C.GoString(&errbuf[0]))
	}
	out := make([]PhysicalDeviceSummary, int(count))
	for i := 0; i < int(count); i++ {
		out[i] = PhysicalDeviceSummary{
			Index:                  int(raw[i].index),
			Name:                   C.GoString(&raw[i].name[0]),
			APIVersion:             uint32(raw[i].api_version),
			VendorID:               uint32(raw[i].vendor_id),
			DeviceID:               uint32(raw[i].device_id),
			DeviceType:             uint32(raw[i].device_type),
			SubgroupSize:           uint32(raw[i].subgroup_size),
			MinSubgroupSize:        uint32(raw[i].min_subgroup_size),
			MaxSubgroupSize:        uint32(raw[i].max_subgroup_size),
			HasSubgroupSizeControl: raw[i].has_subgroup_size_control != 0,
			HasCoopF16:             raw[i].has_coop_f16 != 0,
			Supported:              raw[i].supported != 0,
			Reason:                 C.GoString(&raw[i].reason[0]),
		}
	}
	return out, nil
}

func formatDeviceList(devices []PhysicalDeviceSummary) string {
	if len(devices) == 0 {
		return "none"
	}
	parts := make([]string, len(devices))
	for i, d := range devices {
		parts[i] = fmt.Sprintf("[%d] %s", d.Index, d.Name)
	}
	return strings.Join(parts, ", ")
}

// ResolveDeviceIndex resolves a GPU selector (empty=auto, numeric index, or case-insensitive name substring).
func ResolveDeviceIndex(devices []PhysicalDeviceSummary, spec string) (int, error) {
	spec = strings.TrimSpace(spec)
	if spec == "" {
		return -1, nil
	}
	if idx, err := strconv.Atoi(spec); err == nil {
		if idx < 0 || idx >= len(devices) {
			return -1, fmt.Errorf("GPU index %d out of range (available: %s)", idx, formatDeviceList(devices))
		}
		return idx, nil
	}
	needle := strings.ToLower(spec)
	var matches []PhysicalDeviceSummary
	for _, d := range devices {
		if strings.Contains(strings.ToLower(d.Name), needle) {
			matches = append(matches, d)
		}
	}
	switch len(matches) {
	case 0:
		return -1, fmt.Errorf("no Vulkan device matching %q (available: %s)", spec, formatDeviceList(devices))
	case 1:
		return matches[0].Index, nil
	default:
		return -1, fmt.Errorf("ambiguous Vulkan device %q matches multiple devices (%s); specify an index with --gpu <N>", spec, formatDeviceList(matches))
	}
}

func NewContext() (*Context, error) {
	return NewContextWithGPU(os.Getenv("SOKUYAKU_GPU"))
}

// NewContextWithGPU initializes Vulkan on the device selected by spec (empty=auto, index, or name substring).
func NewContextWithGPU(spec string) (*Context, error) {
	idx := -1
	if strings.TrimSpace(spec) != "" {
		devs, err := ListDevices()
		if err != nil {
			return nil, err
		}
		idx, err = ResolveDeviceIndex(devs, spec)
		if err != nil {
			return nil, err
		}
	}

	c := (*C.soku_vk_ctx)(C.calloc(1, C.sizeof_soku_vk_ctx))
	var errbuf [512]C.char
	r := C.soku_vk_init_device(c, C.int32_t(idx), &errbuf[0], C.size_t(len(errbuf)))
	if r != C.VK_SUCCESS {
		C.soku_vk_destroy(c)
		C.free(unsafe.Pointer(c))
		return nil, fmt.Errorf("vk init failed (VkResult=%d): %s", int32(r), C.GoString(&errbuf[0]))
	}

	info := DeviceInfo{
		DeviceIndex:                int(c.device_index),
		Name:                       C.GoString(&c.props.deviceName[0]),
		APIVersion:                 uint32(c.props.apiVersion),
		VendorID:                   uint32(c.props.vendorID),
		DeviceID:                   uint32(c.props.deviceID),
		DeviceType:                 uint32(c.props.deviceType),
		QueueFamily:                uint32(c.queue_family),
		QueueCount:                 uint32(c.queue_count),
		TimestampPeriodNS:          float32(c.props.limits.timestampPeriod),
		MaxPushConstantsSize:       uint32(c.props.limits.maxPushConstantsSize),
		MaxComputeSharedMemorySize: uint32(c.props.limits.maxComputeSharedMemorySize),
		SubgroupSize:               uint32(c.subgroup_size),
		MinSubgroupSize:            uint32(c.min_subgroup_size),
		MaxSubgroupSize:            uint32(c.max_subgroup_size),
		HasShaderFloat16:           c.has_shader_float16 != 0,
		HasCoopMatrix:              c.has_coop_matrix != 0,
		HasFloat8:                  c.has_float8 != 0,
		HasFloat8CoopMatrix:        c.has_float8_coop_matrix != 0,
		HasSubgroupSizeControl:     c.has_subgroup_size_control != 0,
		HasDebugUtils:              c.has_debug_utils != 0,
		HasPipelineExecProps:       c.has_pipeline_exec_props != 0,
	}
	memTypes := make([]memoryTypeInfo, int(c.mem_props.memoryTypeCount))
	for i := uint32(0); i < uint32(c.mem_props.memoryTypeCount); i++ {
		mt := c.mem_props.memoryTypes[i]
		memTypes[i] = memoryTypeInfo{
			index:         i,
			propertyFlags: uint32(mt.propertyFlags),
		}
	}
	nq := int(info.QueueCount)
	if nq < 1 {
		nq = 1
	}
	return &Context{c: c, Info: info, memTypes: memTypes, queueMu: make([]sync.Mutex, nq)}, nil
}

func (ctx *Context) Close() {
	if ctx == nil || ctx.c == nil {
		return
	}
	C.soku_vk_destroy(ctx.c)
	C.free(unsafe.Pointer(ctx.c))
	ctx.c = nil
}

func (ctx *Context) findMemoryType(typeBits uint32, required uint32, forbidden uint32) (uint32, error) {
	for _, mt := range ctx.memTypes {
		if (typeBits & (1 << mt.index)) == 0 {
			continue
		}
		if (mt.propertyFlags&required) == required && (mt.propertyFlags&forbidden) == 0 {
			return mt.index, nil
		}
	}
	return 0, fmt.Errorf("no matching memory type (bits=0x%x req=0x%x forbid=0x%x)", typeBits, required, forbidden)
}

func (ctx *Context) QueryCoopMatrixProps() ([]CoopMatrixProps, error) {
	var count C.uint32_t
	r := C.soku_vk_query_coop_matrix_props(ctx.c, nil, &count)
	if r != C.VK_SUCCESS {
		return nil, fmt.Errorf("query coop matrix count failed: %d", int32(r))
	}
	if count == 0 {
		return nil, nil
	}
	raw := make([]C.VkCooperativeMatrixPropertiesKHR, int(count))
	r = C.soku_vk_query_coop_matrix_props(ctx.c, &raw[0], &count)
	if r != C.VK_SUCCESS {
		return nil, fmt.Errorf("query coop matrix props failed: %d", int32(r))
	}
	out := make([]CoopMatrixProps, int(count))
	for i := 0; i < int(count); i++ {
		out[i] = CoopMatrixProps{
			M:                      uint32(raw[i].MSize),
			N:                      uint32(raw[i].NSize),
			K:                      uint32(raw[i].KSize),
			AType:                  uint32(raw[i].AType),
			BType:                  uint32(raw[i].BType),
			CType:                  uint32(raw[i].CType),
			ResultType:             uint32(raw[i].ResultType),
			SaturatingAccumulation: raw[i].saturatingAccumulation != 0,
			Scope:                  uint32(raw[i].scope),
		}
	}
	return out, nil
}

type Buffer struct {
	Handle     uint64
	Memory     uint64
	Size       uint64
	BDA        uint64
	Alignment  uint64
	MemTypeBit uint32
	MemTypeIdx uint32
	Mapped     unsafe.Pointer
}

func (ctx *Context) CreateBuffer(size uint64, usage uint32, memRequired uint32, memForbidden uint32) (*Buffer, error) {
	var buf C.VkBuffer
	var req C.VkMemoryRequirements
	r := C.soku_vk_create_buffer(ctx.c, C.VkDeviceSize(size), C.VkFlags(usage), &buf, &req)
	if r != C.VK_SUCCESS {
		return nil, fmt.Errorf("vkCreateBuffer(%d) failed: %d", size, int32(r))
	}
	mt, err := ctx.findMemoryType(uint32(req.memoryTypeBits), memRequired, memForbidden)
	if err != nil {
		C.soku_vk_destroy_buffer(ctx.c, buf)
		return nil, err
	}
	bdaFlag := uint32(0)
	if (usage & BufUsageBDA) != 0 {
		bdaFlag = 1
	}
	var mem C.VkDeviceMemory
	r = C.soku_vk_alloc_memory(ctx.c, req.size, C.uint32_t(mt), C.uint32_t(bdaFlag), &mem)
	if r != C.VK_SUCCESS {
		C.soku_vk_destroy_buffer(ctx.c, buf)
		return nil, fmt.Errorf("vkAllocateMemory(%d, type=%d) failed: %d", uint64(req.size), mt, int32(r))
	}
	r = C.soku_vk_bind_buffer_memory(ctx.c, buf, mem, 0)
	if r != C.VK_SUCCESS {
		C.soku_vk_free_memory(ctx.c, mem)
		C.soku_vk_destroy_buffer(ctx.c, buf)
		return nil, fmt.Errorf("vkBindBufferMemory failed: %d", int32(r))
	}
	var bda uint64
	if bdaFlag != 0 {
		bda = uint64(C.soku_vk_buffer_bda(ctx.c, buf))
	}
	return &Buffer{
		Handle:     uint64(buf),
		Memory:     uint64(mem),
		Size:       size,
		BDA:        bda,
		Alignment:  uint64(req.alignment),
		MemTypeBit: uint32(req.memoryTypeBits),
		MemTypeIdx: mt,
	}, nil
}

func (ctx *Context) MapBuffer(b *Buffer) (unsafe.Pointer, error) {
	if b.Mapped != nil {
		return b.Mapped, nil
	}
	var ptr unsafe.Pointer
	r := C.soku_vk_map_memory(ctx.c, C.VkDeviceMemory(b.Memory), 0, C.VkDeviceSize(b.Size), &ptr)
	if r != C.VK_SUCCESS {
		return nil, fmt.Errorf("vkMapMemory failed: %d", int32(r))
	}
	b.Mapped = ptr
	return ptr, nil
}

func (ctx *Context) DestroyBuffer(b *Buffer) {
	if b == nil {
		return
	}
	if b.Mapped != nil && b.Memory != 0 {
		C.soku_vk_unmap_memory(ctx.c, C.VkDeviceMemory(b.Memory))
		b.Mapped = nil
	}
	if b.Handle != 0 {
		C.soku_vk_destroy_buffer(ctx.c, C.VkBuffer(b.Handle))
		b.Handle = 0
	}
	if b.Memory != 0 {
		C.soku_vk_free_memory(ctx.c, C.VkDeviceMemory(b.Memory))
		b.Memory = 0
	}
}

type ComputePipeline struct {
	Module uint64
	Layout uint64
	Handle uint64
	Name   string
}

type PipelineStat struct {
	Name   string
	Format uint32 // 0=bool, 1=i64, 2=u64, 3=f64
	I64    int64
	U64    uint64
	F64    float64
}

func (s PipelineStat) ValueFloat() float64 {
	switch s.Format {
	case 1:
		return float64(s.I64)
	case 2, 0:
		return float64(s.U64)
	case 3:
		return s.F64
	default:
		return 0
	}
}

func (ctx *Context) SetCapturePipelineStats(enable bool) {
	var v C.uint32_t
	if enable {
		v = 1
	}
	C.soku_vk_set_capture_pipe_stats(ctx.c, v)
}

func (ctx *Context) SetPipelineName(p *ComputePipeline, name string) {
	if p == nil || p.Handle == 0 || name == "" {
		return
	}
	p.Name = name
	if !ctx.Info.HasDebugUtils {
		return
	}
	cs := C.CString(name)
	defer C.free(unsafe.Pointer(cs))
	C.soku_vk_set_pipeline_name(ctx.c, C.VkPipeline(p.Handle), cs)
}

func (ctx *Context) GetPipelineStats(p *ComputePipeline) ([]PipelineStat, uint32, error) {
	if p == nil || p.Handle == 0 {
		return nil, 0, fmt.Errorf("nil pipeline")
	}
	if !ctx.Info.HasPipelineExecProps {
		return nil, 0, fmt.Errorf("VK_KHR_pipeline_executable_properties not supported")
	}
	var raw [64]C.soku_pipe_stat
	count := C.uint32_t(len(raw))
	var sgSize C.uint32_t
	r := C.soku_vk_get_pipeline_stats(ctx.c, C.VkPipeline(p.Handle), &sgSize, &raw[0], &count)
	if r != C.VK_SUCCESS {
		return nil, 0, fmt.Errorf("vkGetPipelineExecutableStatisticsKHR failed: %d", int32(r))
	}
	out := make([]PipelineStat, int(count))
	for i := 0; i < int(count); i++ {
		out[i] = PipelineStat{
			Name:   C.GoString(&raw[i].name[0]),
			Format: uint32(raw[i].format),
			I64:    int64(raw[i].i64),
			U64:    uint64(raw[i].u64),
			F64:    float64(raw[i].f64),
		}
	}
	return out, uint32(sgSize), nil
}

func (ctx *Context) CmdBeginLabel(cb *CommandBuffer, name string, r, g, b float32) {
	if !ctx.Info.HasDebugUtils || cb == nil || name == "" {
		return
	}
	cs := C.CString(name)
	defer C.free(unsafe.Pointer(cs))
	C.soku_vk_cmd_begin_label(ctx.c, cb.Handle, cs, C.float(r), C.float(g), C.float(b))
}

func (ctx *Context) CmdEndLabel(cb *CommandBuffer) {
	if !ctx.Info.HasDebugUtils || cb == nil {
		return
	}
	C.soku_vk_cmd_end_label(ctx.c, cb.Handle)
}

func (ctx *Context) CreateComputePipeline(spirv []uint32, pushConstSize uint32, reqSubgroupSize uint32) (*ComputePipeline, error) {
	if len(spirv) == 0 {
		return nil, fmt.Errorf("empty SPIR-V module")
	}
	var mod C.VkShaderModule
	var layout C.VkPipelineLayout
	var pipe C.VkPipeline
	r := C.soku_vk_create_compute_pipeline(
		ctx.c, (*C.uint32_t)(unsafe.Pointer(&spirv[0])), C.size_t(len(spirv)*4),
		C.uint32_t(pushConstSize), C.uint32_t(reqSubgroupSize),
		&mod, &layout, &pipe)
	if r != C.VK_SUCCESS {
		return nil, fmt.Errorf("vkCreateComputePipelines failed: %d", int32(r))
	}
	return &ComputePipeline{
		Module: uint64(mod),
		Layout: uint64(layout),
		Handle: uint64(pipe),
	}, nil
}

func (ctx *Context) DestroyComputePipeline(p *ComputePipeline) {
	if p == nil {
		return
	}
	C.soku_vk_destroy_compute_pipeline(ctx.c, C.VkShaderModule(p.Module), C.VkPipelineLayout(p.Layout), C.VkPipeline(p.Handle))
	p.Module, p.Layout, p.Handle = 0, 0, 0
}

type CommandPool struct {
	Handle uint64
}

type CommandBuffer struct {
	Handle C.VkCommandBuffer
	Pool   uint64
}

func (ctx *Context) CreateCommandPool() (*CommandPool, error) {
	var pool C.VkCommandPool
	r := C.soku_vk_create_command_pool(ctx.c, &pool)
	if r != C.VK_SUCCESS {
		return nil, fmt.Errorf("vkCreateCommandPool failed: %d", int32(r))
	}
	return &CommandPool{Handle: uint64(pool)}, nil
}

func (ctx *Context) DestroyCommandPool(p *CommandPool) {
	if p != nil && p.Handle != 0 {
		C.soku_vk_destroy_command_pool(ctx.c, C.VkCommandPool(p.Handle))
		p.Handle = 0
	}
}

func (ctx *Context) AllocCommandBuffer(p *CommandPool) (*CommandBuffer, error) {
	var cb C.VkCommandBuffer
	r := C.soku_vk_alloc_command_buffer(ctx.c, C.VkCommandPool(p.Handle), &cb)
	if r != C.VK_SUCCESS {
		return nil, fmt.Errorf("vkAllocateCommandBuffers failed: %d", int32(r))
	}
	return &CommandBuffer{Handle: cb, Pool: p.Handle}, nil
}

func (ctx *Context) BeginCmd(cb *CommandBuffer, flags uint32) error {
	r := C.soku_vk_begin_cmd(ctx.c, cb.Handle, C.VkFlags(flags))
	if r != C.VK_SUCCESS {
		return fmt.Errorf("vkBeginCommandBuffer failed: %d", int32(r))
	}
	return nil
}

func (ctx *Context) EndCmd(cb *CommandBuffer) error {
	r := C.soku_vk_end_cmd(ctx.c, cb.Handle)
	if r != C.VK_SUCCESS {
		return fmt.Errorf("vkEndCommandBuffer failed: %d", int32(r))
	}
	return nil
}

func (ctx *Context) CmdBindDispatch(cb *CommandBuffer, pipe *ComputePipeline, pushData unsafe.Pointer, pushSize uint32, grid [3]uint32) {
	gx, gy, gz := grid[0], grid[1], grid[2]
	if ctx.Hook != nil {
		ctx.Hook.BeforeDispatch(cb, pipe, gx, gy, gz)
	}
	C.soku_vk_cmd_bind_dispatch(ctx.c, cb.Handle, C.VkPipeline(pipe.Handle), C.VkPipelineLayout(pipe.Layout),
		pushData, C.uint32_t(pushSize), C.uint32_t(gx), C.uint32_t(gy), C.uint32_t(gz))
	if ctx.Hook != nil {
		ctx.Hook.AfterDispatch(cb, pipe, gx, gy, gz)
	}
}

func (ctx *Context) CmdBarrierCompute(cb *CommandBuffer) {
	C.soku_vk_cmd_barrier_compute(ctx.c, cb.Handle)
	if ctx.Hook != nil {
		ctx.Hook.OnBarrier(cb)
	}
}

// CmdBarrierAll synchronizes compute and transfer writes with subsequent compute and transfer accesses.
func (ctx *Context) CmdBarrierAll(cb *CommandBuffer) {
	C.soku_vk_cmd_barrier_all(ctx.c, cb.Handle)
	if ctx.Hook != nil {
		ctx.Hook.OnBarrier(cb)
	}
}

func (ctx *Context) CmdCopyBuffer(cb *CommandBuffer, src *Buffer, srcOff uint64, dst *Buffer, dstOff uint64, size uint64) {
	C.soku_vk_cmd_copy_buffer(ctx.c, cb.Handle, C.VkBuffer(src.Handle), C.VkDeviceSize(srcOff),
		C.VkBuffer(dst.Handle), C.VkDeviceSize(dstOff), C.VkDeviceSize(size))
	if ctx.Hook != nil {
		ctx.Hook.OnCopyBuffer(cb, size)
	}
}

type QueryPool struct {
	Handle uint64
	Count  uint32
}

func (ctx *Context) CreateTimestampPool(count uint32) (*QueryPool, error) {
	var qp C.VkQueryPool
	r := C.soku_vk_create_timestamp_pool(ctx.c, C.uint32_t(count), &qp)
	if r != C.VK_SUCCESS {
		return nil, fmt.Errorf("vkCreateQueryPool failed: %d", int32(r))
	}
	return &QueryPool{Handle: uint64(qp), Count: count}, nil
}

func (ctx *Context) DestroyQueryPool(qp *QueryPool) {
	if qp != nil && qp.Handle != 0 {
		C.soku_vk_destroy_query_pool(ctx.c, C.VkQueryPool(qp.Handle))
		qp.Handle = 0
	}
}

func (ctx *Context) CmdResetQueries(cb *CommandBuffer, qp *QueryPool, first, count uint32) {
	C.soku_vk_cmd_reset_queries(ctx.c, cb.Handle, C.VkQueryPool(qp.Handle), C.uint32_t(first), C.uint32_t(count))
}

func (ctx *Context) CmdWriteTimestamp(cb *CommandBuffer, stage uint64, qp *QueryPool, query uint32) {
	C.soku_vk_cmd_write_timestamp(ctx.c, cb.Handle, C.VkFlags64(stage), C.VkQueryPool(qp.Handle), C.uint32_t(query))
}

func (ctx *Context) GetTimestamps(qp *QueryPool, first, count uint32) ([]uint64, error) {
	out := make([]uint64, count)
	r := C.soku_vk_get_timestamps(ctx.c, C.VkQueryPool(qp.Handle), C.uint32_t(first), C.uint32_t(count), (*C.uint64_t)(unsafe.Pointer(&out[0])))
	if r != C.VK_SUCCESS {
		return nil, fmt.Errorf("vkGetQueryPoolResults failed: %d", int32(r))
	}
	return out, nil
}

func (ctx *Context) queueLock(queueIdx uint32) *sync.Mutex {
	q := int(queueIdx) % len(ctx.queueMu)
	mu := &ctx.queueMu[q]
	mu.Lock()
	return mu
}

// SubmitAsync submits cb on queueIdx without blocking and returns the timeline semaphore value to await.
func (ctx *Context) SubmitAsync(queueIdx uint32, cb *CommandBuffer) (uint64, error) {
	mu := ctx.queueLock(queueIdx)
	defer mu.Unlock()
	var sigVal C.uint64_t
	r := C.soku_vk_submit_async(ctx.c, C.uint32_t(queueIdx), cb.Handle, &sigVal)
	if r != C.VK_SUCCESS {
		return 0, fmt.Errorf("vkQueueSubmit2 async failed: %d", int32(r))
	}
	return uint64(sigVal), nil
}

// WaitTimeline blocks until queueIdx's timeline semaphore reaches at least val (val==0 is a no-op).
func (ctx *Context) WaitTimeline(queueIdx uint32, val uint64) error {
	if val == 0 {
		return nil
	}
	r := C.soku_vk_wait_timeline(ctx.c, C.uint32_t(queueIdx), C.uint64_t(val))
	if r != C.VK_SUCCESS {
		return fmt.Errorf("vkWaitSemaphores timeline(%d) failed: %d", val, int32(r))
	}
	return nil
}

func (ctx *Context) SubmitAndWait(queueIdx uint32, cb *CommandBuffer) error {
	mu := ctx.queueLock(queueIdx)
	defer mu.Unlock()
	r := C.soku_vk_submit_and_wait(ctx.c, C.uint32_t(queueIdx), cb.Handle)
	if r != C.VK_SUCCESS {
		return fmt.Errorf("vkQueueSubmit2 failed: %d", int32(r))
	}
	return nil
}

func (ctx *Context) QueueWaitIdle(queueIdx uint32) error {
	mu := ctx.queueLock(queueIdx)
	defer mu.Unlock()
	r := C.soku_vk_queue_wait_idle(ctx.c, C.uint32_t(queueIdx))
	if r != C.VK_SUCCESS {
		return fmt.Errorf("vkQueueWaitIdle failed: %d", int32(r))
	}
	return nil
}

func (ctx *Context) DeviceWaitIdle() error {
	r := C.soku_vk_device_wait_idle(ctx.c)
	if r != C.VK_SUCCESS {
		return fmt.Errorf("vkDeviceWaitIdle failed: %d", int32(r))
	}
	return nil
}
