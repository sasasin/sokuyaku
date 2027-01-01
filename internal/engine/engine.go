package engine

import (
	"fmt"
	"os"
	"strings"
	"time"
	"unsafe"

	"github.com/sasasin/sokuyaku/internal/gguf"
	"github.com/sasasin/sokuyaku/internal/profile"
	"github.com/sasasin/sokuyaku/internal/tokenizer"
	"github.com/sasasin/sokuyaku/internal/vk"
)

// MaxBatchLimit is the maximum concurrent slot count supported by batched GPU kernels.
const MaxBatchLimit = 8

// prefillMaxT is the maximum prompt chunk size processed in a single CoopMat prefill command buffer.
const prefillMaxT = 512

// Options configures loading a PLaMo 3 Translate model on Vulkan.
type Options struct {
	ModelPath         string
	GPUSpec           string
	MaxContext        int
	MaxBatch          int
	EnableGPUProf     bool
	EnablePrefixCache bool
}

type scratchBuffers struct {
	buf       *vk.Buffer
	h         uint64
	normed    uint64
	qkv       uint64
	attnOut   uint64
	projOut   uint64
	ffnGU     uint64
	ffnAct    uint64
	logits    uint64
	stage1Val uint64
	stage1Idx uint64
	argmaxOut uint64
	meta      uint64
	hostMeta  *vk.Buffer
	metaPtr   []uint32
	hostOut   *vk.Buffer
	hostTok   *uint32
	hostToks  []uint32
	hostLogit *vk.Buffer
	logitsPtr []float32
}

// Engine executes single-stream or batched (B=1..MaxBatch) PLaMo-3 Q4_K_M inference on Vulkan.
type Engine struct {
	Config      gguf.PLaMo3Config
	Tokenizer   *tokenizer.Tokenizer
	MaxCtx      int
	MaxBatch    int
	ctx         *vk.Context
	pipes       *Pipelines
	pool        *vk.CommandPool
	cb          *vk.CommandBuffer
	decodeCB    *vk.CommandBuffer
	weights     *vk.Buffer
	kvBuf       *vk.Buffer
	scratch     scratchBuffers
	tokEmbd     gpuTensor
	outNorm     uint64
	output      gpuTensor
	layers      []gpuLayer
	rope        ropeAddrs
	prefixCache *prefixCache
	gpuProf     *GPUProfiler
	loadProf    profile.LoadProfile
	gf          *gguf.File
}

func resolveGPUProfOpt(opt bool) bool {
	if opt {
		return true
	}
	v := strings.ToLower(strings.TrimSpace(os.Getenv("SOKUYAKU_GPUPROF")))
	return v == "1" || v == "true" || v == "yes" || v == "on"
}

func allocScratch(ctx *vk.Context, cfg gguf.PLaMo3Config, maxBatch int) (scratchBuffers, error) {
	var s scratchBuffers
	var off uint64
	bump := func(elems uint64) uint64 {
		cur := off
		off = align256(off + elems*4)
		return cur
	}
	b := uint64(maxBatch)
	wb := uint64(max(maxBatch, prefillMaxT))
	d := uint64(cfg.EmbeddingLength)
	qDim := uint64(cfg.HeadCount * cfg.KeyLength)
	kvDim := uint64(cfg.HeadCountKV * cfg.ValueLength)
	dFF := uint64(cfg.FFNLength)
	vocab := uint64(cfg.VocabSize)

	hOff := bump(wb * d)
	nOff := bump(wb * d)
	qkvOff := bump(wb * (qDim + 2*kvDim))
	aoOff := bump(wb * qDim)
	poOff := bump(wb * d)
	guOff := bump(wb * 2 * dFF)
	actOff := bump(wb * dFF)
	logOff := bump(b * vocab)
	s1vOff := bump(b * 256)
	s1iOff := bump(b * 256)
	outOff := bump(b)
	metaOff := bump(wb * 4)

	buf, err := ctx.CreateBuffer(off, vk.BufUsageStorage|vk.BufUsageBDA|vk.BufUsageTransferSrc|vk.BufUsageTransferDst, vk.MemPropDeviceLocal, 0)
	if err != nil {
		return s, fmt.Errorf("alloc scratch (%d bytes): %w", off, err)
	}
	hostMeta, err := ctx.CreateBuffer(wb*16, vk.BufUsageTransferSrc, vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
	if err != nil {
		ctx.DestroyBuffer(buf)
		return s, fmt.Errorf("alloc host batch meta: %w", err)
	}
	mp, err := ctx.MapBuffer(hostMeta)
	if err != nil {
		ctx.DestroyBuffer(hostMeta)
		ctx.DestroyBuffer(buf)
		return s, err
	}
	hostOut, err := ctx.CreateBuffer(b*4, vk.BufUsageTransferDst, vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
	if err != nil {
		ctx.DestroyBuffer(hostMeta)
		ctx.DestroyBuffer(buf)
		return s, fmt.Errorf("alloc host argmax out: %w", err)
	}
	hp, err := ctx.MapBuffer(hostOut)
	if err != nil {
		ctx.DestroyBuffer(hostOut)
		ctx.DestroyBuffer(hostMeta)
		ctx.DestroyBuffer(buf)
		return s, err
	}
	hostLogit, err := ctx.CreateBuffer(b*vocab*4, vk.BufUsageTransferDst, vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
	if err != nil {
		ctx.DestroyBuffer(hostOut)
		ctx.DestroyBuffer(hostMeta)
		ctx.DestroyBuffer(buf)
		return s, fmt.Errorf("alloc host logits staging: %w", err)
	}
	lp, err := ctx.MapBuffer(hostLogit)
	if err != nil {
		ctx.DestroyBuffer(hostLogit)
		ctx.DestroyBuffer(hostOut)
		ctx.DestroyBuffer(hostMeta)
		ctx.DestroyBuffer(buf)
		return s, err
	}

	s = scratchBuffers{
		buf: buf, h: buf.BDA + hOff, normed: buf.BDA + nOff, qkv: buf.BDA + qkvOff,
		attnOut: buf.BDA + aoOff, projOut: buf.BDA + poOff, ffnGU: buf.BDA + guOff,
		ffnAct: buf.BDA + actOff, logits: buf.BDA + logOff,
		stage1Val: buf.BDA + s1vOff, stage1Idx: buf.BDA + s1iOff, argmaxOut: buf.BDA + outOff,
		meta: buf.BDA + metaOff, hostMeta: hostMeta, metaPtr: unsafe.Slice((*uint32)(mp), int(wb*4)),
		hostOut: hostOut, hostTok: (*uint32)(hp), hostToks: unsafe.Slice((*uint32)(hp), maxBatch),
		hostLogit: hostLogit, logitsPtr: unsafe.Slice((*float32)(lp), int(b*vocab)),
	}
	return s, nil
}

// LoadModel opens a PLaMo 3 Translate GGUF model, initializes Vulkan, and uploads weights to VRAM.
func LoadModel(opts Options) (*Engine, error) {
	if opts.MaxContext <= 0 {
		opts.MaxContext = 16384
	}
	maxBatch := opts.MaxBatch
	if maxBatch <= 0 {
		maxBatch = 1
	}
	if maxBatch > MaxBatchLimit {
		return nil, fmt.Errorf("max batch %d exceeds limit %d", maxBatch, MaxBatchLimit)
	}
	e := &Engine{MaxCtx: opts.MaxContext, MaxBatch: maxBatch}
	t0 := time.Now()
	gf, err := gguf.Open(opts.ModelPath, gguf.OpenOptions{Mmap: true})
	if err != nil {
		return nil, err
	}
	e.gf = gf
	e.Config, err = gguf.ExtractPLaMo3Config(gf)
	if err != nil {
		e.Close()
		return nil, err
	}
	e.loadProf.ModelOpenMS = float64(time.Since(t0).Microseconds()) / 1000.0

	tTok := time.Now()
	e.Tokenizer, err = tokenizer.LoadFromGGUF(gf)
	if err != nil {
		e.Close()
		return nil, err
	}
	e.loadProf.TokenizerBuildMS = float64(time.Since(tTok).Microseconds()) / 1000.0

	gpuSpec := opts.GPUSpec
	if gpuSpec == "" {
		gpuSpec = os.Getenv("SOKUYAKU_GPU")
	}
	e.ctx, err = vk.NewContextWithGPU(gpuSpec)
	if err != nil {
		e.Close()
		return nil, err
	}
	e.pool, err = e.ctx.CreateCommandPool()
	if err != nil {
		e.Close()
		return nil, err
	}
	e.cb, err = e.ctx.AllocCommandBuffer(e.pool)
	if err != nil {
		e.Close()
		return nil, err
	}

	if resolveGPUProfOpt(opts.EnableGPUProf) {
		e.ctx.SetCapturePipelineStats(true)
		gp, err := NewGPUProfiler(e.ctx, 65536)
		if err != nil {
			e.Close()
			return nil, err
		}
		e.gpuProf = gp
		e.ctx.Hook = gp
	}

	tPipe := time.Now()
	e.pipes, err = NewPipelines(e.ctx)
	if err != nil {
		e.Close()
		return nil, err
	}
	e.loadProf.PipelineBuildMS = float64(time.Since(tPipe).Microseconds()) / 1000.0

	tUp := time.Now()
	var tmap map[string]gpuTensor
	e.weights, tmap, e.rope, e.loadProf.ModelBytes, err = buildAndUploadWeights(e.ctx, e.pool, e.pipes, gf, e.Config, e.MaxCtx)
	if err != nil {
		e.Close()
		return nil, err
	}
	e.tokEmbd = tmap["token_embd.weight"]
	e.outNorm = tmap["output_norm.weight"].bda
	e.output = tmap["output.weight"]

	kvBytes := calcKVBytes(e.Config, e.MaxCtx, e.MaxBatch)
	e.kvBuf, err = e.ctx.CreateBuffer(kvBytes, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
	if err != nil {
		e.Close()
		return nil, fmt.Errorf("alloc KV cache (%d bytes): %w", kvBytes, err)
	}
	e.layers, _ = assembleLayers(e.Config, tmap, e.kvBuf.BDA, e.MaxCtx, e.MaxBatch)

	e.scratch, err = allocScratch(e.ctx, e.Config, e.MaxBatch)
	if err != nil {
		e.Close()
		return nil, err
	}
	if opts.EnablePrefixCache {
		e.prefixCache, err = newPrefixCache(e.ctx, e.Config)
		if err != nil {
			e.Close()
			return nil, err
		}
	}
	if e.gpuProf == nil {
		e.decodeCB, err = e.ctx.AllocCommandBuffer(e.pool)
		if err != nil {
			e.Close()
			return nil, err
		}
		if err := e.prerecordDecodeCB(); err != nil {
			e.Close()
			return nil, err
		}
	}
	e.loadProf.WeightUploadMS = float64(time.Since(tUp).Microseconds()) / 1000.0
	return e, nil
}

// HasCoopMat reports whether FP16 Cooperative Matrix prefill pipelines are active.
func (e *Engine) HasCoopMat() bool {
	return e != nil && e.pipes != nil && e.pipes.coopMatMulQ4K != nil && e.pipes.coopMatMulQ6K != nil
}

// GPUName returns the active Vulkan device name.
func (e *Engine) GPUName() string {
	if e == nil || e.ctx == nil {
		return ""
	}
	return e.ctx.Info.Name
}

// LoadProfile returns model-loading timings recorded during LoadModel.
func (e *Engine) LoadProfile() profile.LoadProfile {
	if e == nil {
		return profile.LoadProfile{}
	}
	return e.loadProf
}

// GPUProfiler returns the attached GPUProfiler (nil when disabled).
func (e *Engine) GPUProfiler() *GPUProfiler {
	if e == nil {
		return nil
	}
	return e.gpuProf
}

// Pipelines returns the compiled compute pipeline set.
func (e *Engine) Pipelines() *Pipelines {
	if e == nil {
		return nil
	}
	return e.pipes
}

func (e *Engine) destroyBuffers() {
	var pcBuf *vk.Buffer
	if e.prefixCache != nil {
		pcBuf = e.prefixCache.buf
	}
	for _, b := range []*vk.Buffer{pcBuf, e.scratch.hostLogit, e.scratch.hostOut, e.scratch.hostMeta, e.scratch.buf, e.kvBuf, e.weights} {
		if b != nil {
			e.ctx.DestroyBuffer(b)
		}
	}
}

// Close releases all Vulkan buffers, pipelines, context, and mmapped GGUF file.
func (e *Engine) Close() {
	if e == nil {
		return
	}
	if e.ctx != nil {
		_ = e.ctx.DeviceWaitIdle()
	}
	if e.gpuProf != nil {
		e.gpuProf.Close()
		e.gpuProf = nil
	}
	if e.ctx != nil {
		e.destroyBuffers()
		if e.pipes != nil {
			e.pipes.Close()
		}
		if e.pool != nil {
			e.ctx.DestroyCommandPool(e.pool)
		}
		e.ctx.Close()
		e.ctx = nil
	}
	if e.gf != nil {
		_ = e.gf.Close()
		e.gf = nil
	}
}
