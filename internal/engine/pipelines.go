package engine

import (
	"fmt"
	"unsafe"

	"github.com/sasasin/sokuyaku/internal/spirv"
	"github.com/sasasin/sokuyaku/internal/vk"
)

// Pipelines holds all compiled Vulkan compute pipelines for inference.
type Pipelines struct {
	ctx     *vk.Context
	copyF32 *vk.ComputePipeline
	named   []*vk.ComputePipeline
}

// NewPipelines compiles all production compute pipelines on ctx.
func NewPipelines(ctx *vk.Context) (*Pipelines, error) {
	p := &Pipelines{ctx: ctx}
	var err error
	var copyPC spirv.CopyF32PC
	p.copyF32, err = ctx.CreateComputePipeline(spirv.BuildCopyF32(), uint32(unsafe.Sizeof(copyPC)), 32)
	if err != nil {
		p.Close()
		return nil, fmt.Errorf("create pipeline copy_f32: %w", err)
	}
	p.copyF32.Name = "copy_f32"
	ctx.SetPipelineName(p.copyF32, "copy_f32")
	p.named = append(p.named, p.copyF32)
	return p, nil
}

// Close destroys all compiled compute pipelines.
func (p *Pipelines) Close() {
	if p == nil || p.ctx == nil {
		return
	}
	for _, pipe := range p.named {
		p.ctx.DestroyComputePipeline(pipe)
	}
	p.named = nil
	p.copyF32 = nil
}

// DispatchCopyF32 records an FP32 copy dispatch via Buffer Device Address.
func (p *Pipelines) DispatchCopyF32(cb *vk.CommandBuffer, srcAddr, dstAddr uint64, n uint32) {
	pc := spirv.CopyF32PC{
		AddrSrc: srcAddr,
		AddrDst: dstAddr,
		N:       n,
	}
	gx := (n + 255) / 256
	if gx == 0 {
		return
	}
	p.ctx.CmdBindDispatch(cb, p.copyF32, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{gx, 1, 1})
}
