package spirv

import (
	"math"
	"testing"
	"unsafe"

	"github.com/sasasin/sokuyaku/internal/vk"
)

func TestCopyF32SmokeGPU(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU smoke test in -short mode")
	}
	ctx, err := vk.NewContext()
	if err != nil {
		t.Fatalf("NewContext: %v", err)
	}
	defer ctx.Close()

	const n = 1024
	byteSize := uint64(n * 4)
	usage := vk.BufUsageStorage | vk.BufUsageBDA
	memReq := vk.MemPropHostVisible | vk.MemPropHostCoherent

	srcBuf, err := ctx.CreateBuffer(byteSize, usage, memReq, 0)
	if err != nil {
		t.Fatalf("CreateBuffer src: %v", err)
	}
	defer ctx.DestroyBuffer(srcBuf)
	dstBuf, err := ctx.CreateBuffer(byteSize, usage, memReq, 0)
	if err != nil {
		t.Fatalf("CreateBuffer dst: %v", err)
	}
	defer ctx.DestroyBuffer(dstBuf)

	srcPtr, err := ctx.MapBuffer(srcBuf)
	if err != nil {
		t.Fatalf("MapBuffer src: %v", err)
	}
	dstPtr, err := ctx.MapBuffer(dstBuf)
	if err != nil {
		t.Fatalf("MapBuffer dst: %v", err)
	}
	src := unsafe.Slice((*float32)(srcPtr), n)
	dst := unsafe.Slice((*float32)(dstPtr), n)
	for i := range n {
		src[i] = float32(i)*0.5 - 12.25
		dst[i] = -999
	}

	var pc CopyF32PC
	pipe, err := ctx.CreateComputePipeline(BuildCopyF32(), uint32(unsafe.Sizeof(pc)), 32)
	if err != nil {
		t.Fatalf("CreateComputePipeline: %v", err)
	}
	defer ctx.DestroyComputePipeline(pipe)

	pool, err := ctx.CreateCommandPool()
	if err != nil {
		t.Fatalf("CreateCommandPool: %v", err)
	}
	defer ctx.DestroyCommandPool(pool)
	cb, err := ctx.AllocCommandBuffer(pool)
	if err != nil {
		t.Fatalf("AllocCommandBuffer: %v", err)
	}

	pc = CopyF32PC{AddrSrc: srcBuf.BDA, AddrDst: dstBuf.BDA, N: n}
	if err := ctx.BeginCmd(cb, vk.CmdUsageOneTime); err != nil {
		t.Fatalf("BeginCmd: %v", err)
	}
	ctx.CmdBindDispatch(cb, pipe, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{(n + 255) / 256, 1, 1})
	ctx.CmdBarrierAll(cb)
	if err := ctx.EndCmd(cb); err != nil {
		t.Fatalf("EndCmd: %v", err)
	}
	if err := ctx.SubmitAndWait(0, cb); err != nil {
		t.Fatalf("SubmitAndWait: %v", err)
	}

	for i := range n {
		if math.Float32bits(dst[i]) != math.Float32bits(src[i]) {
			t.Fatalf("mismatch at %d: got %v, want %v", i, dst[i], src[i])
		}
	}
}
