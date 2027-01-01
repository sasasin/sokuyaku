package engine

import (
	"fmt"
	"math"
	"unsafe"

	"github.com/sasasin/sokuyaku/internal/gguf"
	"github.com/sasasin/sokuyaku/internal/oracle"
	"github.com/sasasin/sokuyaku/internal/vk"
)

type gpuTensor struct {
	bda  uint64
	typ  gguf.TensorType
	rows uint32
	cols uint32
}

type gpuLayer struct {
	isFull      bool
	kvCap       uint32
	kvWindow    uint32
	kvSlotBytes uint64
	kvBufKOff   uint64
	kvBufVOff   uint64
	attnNorm    uint64
	wqkv        gpuTensor
	qNorm       uint64
	kNorm       uint64
	wo          gpuTensor
	attnPost    uint64
	ffnNorm     uint64
	ffnUp       gpuTensor
	ffnDown     gpuTensor
	ffnPost     uint64
	kCache      uint64
	vCache      uint64
}

type uploadItem struct {
	name string
	raw  []byte
	off  uint64
	typ  gguf.TensorType
	rows uint32
	cols uint32
}

func align256(n uint64) uint64 {
	return (n + 255) &^ 255
}

func collectModelTensorNames(cfg gguf.PLaMo3Config) []string {
	names := make([]string, 0, 3+cfg.BlockCount*10)
	names = append(names, "token_embd.weight", "output_norm.weight", "output.weight")
	for i := range cfg.BlockCount {
		pfx := fmt.Sprintf("blk.%d.", i)
		names = append(names,
			pfx+"attn_norm.weight",
			pfx+"attn_qkv.weight",
			pfx+"attn_q_norm.weight",
			pfx+"attn_k_norm.weight",
			pfx+"attn_output.weight",
			pfx+"post_attention_norm",
			pfx+"ffn_norm.weight",
			pfx+"ffn_up.weight",
			pfx+"ffn_down.weight",
			pfx+"post_ffw_norm",
		)
	}
	return names
}

func f32SliceToBytes(s []float32) []byte {
	if len(s) == 0 {
		return nil
	}
	return unsafe.Slice((*byte)(unsafe.Pointer(&s[0])), len(s)*4)
}

func buildAndUploadWeights(ctx *vk.Context, pool *vk.CommandPool, gf *gguf.File, cfg gguf.PLaMo3Config, maxCtx int) (*vk.Buffer, map[string]gpuTensor, ropeAddrs, int64, error) {
	names := collectModelTensorNames(cfg)
	items := make([]uploadItem, 0, len(names)+4)
	var total uint64

	for _, name := range names {
		ti, ok := gf.TensorMap[name]
		if !ok {
			return nil, nil, ropeAddrs{}, 0, fmt.Errorf("missing tensor %q", name)
		}
		raw, err := gf.RawBytes(ti)
		if err != nil {
			return nil, nil, ropeAddrs{}, 0, err
		}
		cols := uint32(ti.Dims[0])
		rows := uint32(1)
		if len(ti.Dims) > 1 {
			rows = uint32(ti.Dims[1])
		}
		items = append(items, uploadItem{name: name, raw: raw, off: total, typ: ti.Type, rows: rows, cols: cols})
		total = align256(total + uint64(len(raw)))
	}

	ropeSWA := oracle.BuildRoPETable(cfg.KeyLength, maxCtx, cfg.RopeFreqBaseSWA, false, cfg)
	ropeFull := oracle.BuildRoPETable(cfg.KeyLength, maxCtx, cfg.RopeFreqBase, true, cfg)
	addRaw := func(name string, b []byte) uint64 {
		off := total
		items = append(items, uploadItem{name: name, raw: b, off: off})
		total = align256(total + uint64(len(b)))
		return off
	}
	swaCosOff := addRaw("_rope_swa_cos", f32SliceToBytes(ropeSWA.Cos))
	swaSinOff := addRaw("_rope_swa_sin", f32SliceToBytes(ropeSWA.Sin))
	fullCosOff := addRaw("_rope_full_cos", f32SliceToBytes(ropeFull.Cos))
	fullSinOff := addRaw("_rope_full_sin", f32SliceToBytes(ropeFull.Sin))

	arena, err := uploadItemsChunked(ctx, pool, items, total)
	if err != nil {
		return nil, nil, ropeAddrs{}, 0, err
	}
	tmap := make(map[string]gpuTensor, len(names))
	for _, it := range items[:len(names)] {
		tmap[it.name] = gpuTensor{bda: arena.BDA + it.off, typ: it.typ, rows: it.rows, cols: it.cols}
	}
	ra := ropeAddrs{
		swaCos:  arena.BDA + swaCosOff,
		swaSin:  arena.BDA + swaSinOff,
		fullCos: arena.BDA + fullCosOff,
		fullSin: arena.BDA + fullSinOff,
	}
	return arena, tmap, ra, int64(total), nil
}

type ropeAddrs struct {
	swaCos, swaSin   uint64
	fullCos, fullSin uint64
}

func uploadItemsChunked(ctx *vk.Context, pool *vk.CommandPool, items []uploadItem, total uint64) (*vk.Buffer, error) {
	devBuf, err := ctx.CreateBuffer(total, vk.BufUsageStorage|vk.BufUsageBDA|vk.BufUsageTransferDst, vk.MemPropDeviceLocal, 0)
	if err != nil {
		return nil, fmt.Errorf("create weights VRAM buffer (%d bytes): %w", total, err)
	}
	const maxChunk uint64 = 64 << 20
	stagingSize := min(total, maxChunk)
	staging, err := ctx.CreateBuffer(stagingSize, vk.BufUsageTransferSrc, vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
	if err != nil {
		ctx.DestroyBuffer(devBuf)
		return nil, fmt.Errorf("create staging buffer (%d bytes): %w", stagingSize, err)
	}
	defer ctx.DestroyBuffer(staging)

	sp, err := ctx.MapBuffer(staging)
	if err != nil {
		ctx.DestroyBuffer(devBuf)
		return nil, err
	}
	dst := unsafe.Slice((*byte)(sp), stagingSize)
	cb, err := ctx.AllocCommandBuffer(pool)
	if err != nil {
		ctx.DestroyBuffer(devBuf)
		return nil, err
	}
	if err := copyItemsCoalesced(ctx, cb, staging, dst, devBuf, items); err != nil {
		ctx.DestroyBuffer(devBuf)
		return nil, err
	}
	return devBuf, nil
}

func flushStagingBatch(ctx *vk.Context, cb *vk.CommandBuffer, staging, devBuf *vk.Buffer, copies [][3]uint64) error {
	if len(copies) == 0 {
		return nil
	}
	if err := ctx.BeginCmd(cb, vk.CmdUsageOneTime); err != nil {
		return err
	}
	for _, c := range copies {
		ctx.CmdCopyBuffer(cb, staging, c[0], devBuf, c[1], c[2])
	}
	ctx.CmdBarrierAll(cb)
	if err := ctx.EndCmd(cb); err != nil {
		return err
	}
	return ctx.SubmitAndWait(0, cb)
}

func copyItemsCoalesced(ctx *vk.Context, cb *vk.CommandBuffer, staging *vk.Buffer, stagingSlice []byte, devBuf *vk.Buffer, items []uploadItem) error {
	chunkCap := uint64(len(stagingSlice))
	var used uint64
	var pending [][3]uint64

	flush := func() error {
		err := flushStagingBatch(ctx, cb, staging, devBuf, pending)
		pending = pending[:0]
		used = 0
		return err
	}

	for _, it := range items {
		for copied := uint64(0); copied < uint64(len(it.raw)); {
			if used == chunkCap {
				if err := flush(); err != nil {
					return err
				}
			}
			n := min(chunkCap-used, uint64(len(it.raw))-copied)
			copy(stagingSlice[used:used+n], it.raw[copied:copied+n])
			pending = append(pending, [3]uint64{used, it.off + copied, n})
			used += n
			copied += n
		}
	}
	return flush()
}

func assembleLayers(cfg gguf.PLaMo3Config, tmap map[string]gpuTensor, kvBase uint64, maxCtx, maxBatch int) ([]gpuLayer, uint64) {
	layers := make([]gpuLayer, cfg.BlockCount)
	kvDim := uint64(cfg.HeadCountKV * cfg.ValueLength * 4)
	off := kvBase
	for i := range cfg.BlockCount {
		pfx := fmt.Sprintf("blk.%d.", i)
		isFull := cfg.IsFullAttention(i)
		kvCap := uint32(maxCtx)
		kvWin := uint32(0)
		if !isFull && cfg.SlidingWindow > 0 {
			kvCap = uint32(min(cfg.SlidingWindow, maxCtx))
			kvWin = uint32(cfg.SlidingWindow)
		}
		slotBytes := align256(uint64(kvCap) * kvDim)
		totalOne := slotBytes * uint64(maxBatch)
		kOff := off
		off += totalOne
		vOff := off
		off += totalOne
		layers[i] = gpuLayer{
			isFull:      isFull,
			kvCap:       kvCap,
			kvWindow:    kvWin,
			kvSlotBytes: slotBytes,
			kvBufKOff:   kOff - kvBase,
			kvBufVOff:   vOff - kvBase,
			attnNorm:    tmap[pfx+"attn_norm.weight"].bda,
			wqkv:        tmap[pfx+"attn_qkv.weight"],
			qNorm:       tmap[pfx+"attn_q_norm.weight"].bda,
			kNorm:       tmap[pfx+"attn_k_norm.weight"].bda,
			wo:          tmap[pfx+"attn_output.weight"],
			attnPost:    tmap[pfx+"post_attention_norm"].bda,
			ffnNorm:     tmap[pfx+"ffn_norm.weight"].bda,
			ffnUp:       tmap[pfx+"ffn_up.weight"],
			ffnDown:     tmap[pfx+"ffn_down.weight"],
			ffnPost:     tmap[pfx+"post_ffw_norm"].bda,
			kCache:      kOff,
			vCache:      vOff,
		}
	}
	return layers, off - kvBase
}

func calcKVBytes(cfg gguf.PLaMo3Config, maxCtx, maxBatch int) uint64 {
	kvDim := uint64(cfg.HeadCountKV * cfg.ValueLength * 4)
	var total uint64
	for i := range cfg.BlockCount {
		kvCap := uint64(maxCtx)
		if !cfg.IsFullAttention(i) && cfg.SlidingWindow > 0 {
			kvCap = uint64(min(cfg.SlidingWindow, maxCtx))
		}
		total += 2 * align256(kvCap*kvDim) * uint64(maxBatch)
	}
	return total
}

func attnScaleF32(headDim int) float32 {
	return float32(1.0 / math.Sqrt(float64(headDim)))
}
