package engine

import (
	"fmt"
	"math"
	"runtime"
	"sync"
	"unsafe"

	"github.com/sasasin/sokuyaku/internal/gguf"
	"github.com/sasasin/sokuyaku/internal/oracle"
	"github.com/sasasin/sokuyaku/internal/spirv"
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
	name   string
	raw    []byte
	off    uint64
	typ    gguf.TensorType
	rows   uint32
	cols   uint32
	nsb    uint32
	repack bool
}

func soaTensorSize(name string, typ gguf.TensorType, rows, cols uint32) (uint64, uint32, bool) {
	if name == "token_embd.weight" || rows == 0 || cols == 0 || cols%256 != 0 {
		return 0, 0, false
	}
	nsb := rows * (cols / 256)
	switch typ {
	case gguf.TypeQ4_K:
		return align256(uint64(nsb)*128) + align256(uint64(nsb)*16), nsb, true
	case gguf.TypeQ6_K:
		return align256(uint64(nsb)*128) + align256(uint64(nsb)*64) + align256(uint64(nsb)*16) + align256(uint64(nsb)*2), nsb, true
	default:
		return 0, 0, false
	}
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

func buildAndUploadWeights(ctx *vk.Context, pool *vk.CommandPool, pipes *Pipelines, gf *gguf.File, cfg gguf.PLaMo3Config, maxCtx int) (*vk.Buffer, map[string]gpuTensor, ropeAddrs, int64, error) {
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
		sz := uint64(len(raw))
		soaSz, nsb, doRepack := soaTensorSize(name, ti.Type, rows, cols)
		if doRepack {
			sz = soaSz
		}
		items = append(items, uploadItem{name: name, raw: raw, off: total, typ: ti.Type, rows: rows, cols: cols, nsb: nsb, repack: doRepack})
		total = align256(total + sz)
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

	arena, err := uploadAndRepackItems(ctx, pool, pipes, items, total)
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

type repackBatchJob struct {
	srcOff uint64
	dstOff uint64
	nsb    uint32
	typ    gguf.TensorType
}

type asyncUploader struct {
	ctx        *vk.Context
	pipes      *Pipelines
	devBuf     *vk.Buffer
	stagingCap uint64
	staging    [2]*vk.Buffer
	stgDst     [2][]byte
	cb         [2]*vk.CommandBuffer
	slotSig    [2]uint64
	slot       int
}

func createHostUploadBuffer(ctx *vk.Context, size uint64, usage uint32) (*vk.Buffer, error) {
	// Prefer ReBAR VRAM (DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT) to bypass slow GTT->VRAM copies.
	if buf, err := ctx.CreateBuffer(size, usage, vk.MemPropDeviceLocal|vk.MemPropHostVisible|vk.MemPropHostCoherent, 0); err == nil {
		return buf, nil
	}
	return ctx.CreateBuffer(size, usage, vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
}

func parallelCopy(dst, src []byte) {
	if len(src) < 1<<20 {
		copy(dst, src)
		return
	}
	workers := min(8, max(2, runtime.GOMAXPROCS(0)/2))
	chunk := (len(src)/workers + 4095) &^ 4095
	if chunk <= 0 || chunk >= len(src) {
		copy(dst, src)
		return
	}
	var wg sync.WaitGroup
	for start := 0; start < len(src); start += chunk {
		end := min(start+chunk, len(src))
		wg.Add(1)
		go func(s, e int) {
			defer wg.Done()
			copy(dst[s:e], src[s:e])
		}(start, end)
	}
	wg.Wait()
}

func newAsyncUploader(ctx *vk.Context, pool *vk.CommandPool, pipes *Pipelines, devBuf *vk.Buffer, stagingCap uint64) (*asyncUploader, error) {
	u := &asyncUploader{ctx: ctx, pipes: pipes, devBuf: devBuf, stagingCap: stagingCap}
	for s := range 2 {
		buf, err := createHostUploadBuffer(ctx, stagingCap, vk.BufUsageTransferSrc|vk.BufUsageStorage|vk.BufUsageBDA)
		if err != nil {
			u.close()
			return nil, fmt.Errorf("create staging[%d] buffer (%d bytes): %w", s, stagingCap, err)
		}
		u.staging[s] = buf
		sp, err := ctx.MapBuffer(buf)
		if err != nil {
			u.close()
			return nil, err
		}
		u.stgDst[s] = unsafe.Slice((*byte)(sp), stagingCap)
		cb, err := ctx.AllocCommandBuffer(pool)
		if err != nil {
			u.close()
			return nil, err
		}
		u.cb[s] = cb
	}
	return u, nil
}

func (u *asyncUploader) waitSlot(s int) error {
	if u.slotSig[s] == 0 {
		return nil
	}
	err := u.ctx.WaitTimeline(0, u.slotSig[s])
	u.slotSig[s] = 0
	return err
}

func (u *asyncUploader) waitAll() error {
	if err := u.waitSlot(0); err != nil {
		_ = u.waitSlot(1)
		return err
	}
	return u.waitSlot(1)
}

func (u *asyncUploader) submitSlot(s int) error {
	sig, err := u.ctx.SubmitAsync(0, u.cb[s])
	if err != nil {
		return err
	}
	u.slotSig[s] = sig
	return nil
}

func (u *asyncUploader) close() {
	_ = u.waitAll()
	for s := range 2 {
		if u.staging[s] != nil {
			u.ctx.DestroyBuffer(u.staging[s])
			u.staging[s] = nil
		}
	}
}

func (u *asyncUploader) submitCopyBatch(dstBuf *vk.Buffer, s int, copies [][3]uint64) error {
	if len(copies) == 0 {
		return nil
	}
	if err := u.ctx.BeginCmd(u.cb[s], vk.CmdUsageOneTime); err != nil {
		return err
	}
	for _, c := range copies {
		u.ctx.CmdCopyBuffer(u.cb[s], u.staging[s], c[0], dstBuf, c[1], c[2])
	}
	u.ctx.CmdBarrierAll(u.cb[s])
	if err := u.ctx.EndCmd(u.cb[s]); err != nil {
		return err
	}
	return u.submitSlot(s)
}

func (u *asyncUploader) copyItemsAsync(dstBuf *vk.Buffer, items []uploadItem) error {
	var used uint64
	var pending [][3]uint64
	slotReady := false

	flush := func() error {
		if len(pending) == 0 {
			return nil
		}
		if err := u.submitCopyBatch(dstBuf, u.slot, pending); err != nil {
			return err
		}
		pending = pending[:0]
		used = 0
		slotReady = false
		u.slot ^= 1
		return nil
	}

	for _, it := range items {
		for copied := uint64(0); copied < uint64(len(it.raw)); {
			if used == u.stagingCap {
				if err := flush(); err != nil {
					return err
				}
			}
			if !slotReady {
				if err := u.waitSlot(u.slot); err != nil {
					return err
				}
				slotReady = true
			}
			n := min(u.stagingCap-used, uint64(len(it.raw))-copied)
			parallelCopy(u.stgDst[u.slot][used:used+n], it.raw[copied:copied+n])
			pending = append(pending, [3]uint64{used, it.off + copied, n})
			used += n
			copied += n
		}
	}
	return flush()
}

func (u *asyncUploader) recordRepackJobs(cb *vk.CommandBuffer, srcBDA uint64, jobs []repackBatchJob) {
	for _, j := range jobs {
		pc := spirv.RepackSoAPC{AddrSrc: srcBDA + j.srcOff, AddrDst: u.devBuf.BDA + j.dstOff, NSB: j.nsb}
		pipe := u.pipes.repackQ4KSoA
		if j.typ == gguf.TypeQ6_K {
			pipe = u.pipes.repackQ6KSoA
		}
		u.ctx.CmdBindDispatch(cb, pipe, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{(j.nsb + 3) / 4, 1, 1})
	}
}

func (u *asyncUploader) flushSmallRepack(batch []uploadItem, jobs []repackBatchJob) error {
	if len(jobs) == 0 {
		return nil
	}
	s := u.slot
	if err := u.waitSlot(s); err != nil {
		return err
	}
	for i, it := range batch {
		off := jobs[i].srcOff
		parallelCopy(u.stgDst[s][off:off+uint64(len(it.raw))], it.raw)
	}
	if err := u.ctx.BeginCmd(u.cb[s], vk.CmdUsageOneTime); err != nil {
		return err
	}
	u.recordRepackJobs(u.cb[s], u.staging[s].BDA, jobs)
	u.ctx.CmdBarrierAll(u.cb[s])
	if err := u.ctx.EndCmd(u.cb[s]); err != nil {
		return err
	}
	if err := u.submitSlot(s); err != nil {
		return err
	}
	u.slot ^= 1
	return nil
}

func (u *asyncUploader) uploadOversizedRepack(it uploadItem) error {
	need := align256(uint64(len(it.raw)))
	bigTmp, err := createHostUploadBuffer(u.ctx, need, vk.BufUsageStorage|vk.BufUsageBDA)
	if err != nil {
		return fmt.Errorf("create oversized repack buffer (%d bytes): %w", need, err)
	}
	defer u.ctx.DestroyBuffer(bigTmp)

	bp, err := u.ctx.MapBuffer(bigTmp)
	if err != nil {
		return err
	}
	parallelCopy(unsafe.Slice((*byte)(bp), len(it.raw)), it.raw)

	s := u.slot
	if err := u.waitSlot(s); err != nil {
		return err
	}
	if err := u.ctx.BeginCmd(u.cb[s], vk.CmdUsageOneTime); err != nil {
		return err
	}
	u.recordRepackJobs(u.cb[s], bigTmp.BDA, []repackBatchJob{{srcOff: 0, dstOff: it.off, nsb: it.nsb, typ: it.typ}})
	u.ctx.CmdBarrierAll(u.cb[s])
	if err := u.ctx.EndCmd(u.cb[s]); err != nil {
		return err
	}
	if err := u.submitSlot(s); err != nil {
		return err
	}
	return u.waitSlot(s)
}

func (u *asyncUploader) uploadRepackPipelined(items []uploadItem) error {
	if len(items) == 0 {
		return nil
	}
	var batch []uploadItem
	var jobs []repackBatchJob
	var used uint64
	flushSmall := func() error {
		if err := u.flushSmallRepack(batch, jobs); err != nil {
			return err
		}
		batch = batch[:0]
		jobs = jobs[:0]
		used = 0
		return nil
	}
	for _, it := range items {
		need := align256(uint64(len(it.raw)))
		if need > u.stagingCap {
			if err := flushSmall(); err != nil {
				return err
			}
			if err := u.uploadOversizedRepack(it); err != nil {
				return err
			}
			continue
		}
		if used > 0 && used+need > u.stagingCap {
			if err := flushSmall(); err != nil {
				return err
			}
		}
		batch = append(batch, it)
		jobs = append(jobs, repackBatchJob{srcOff: used, dstOff: it.off, nsb: it.nsb, typ: it.typ})
		used += need
	}
	return flushSmall()
}

func uploadAndRepackItems(ctx *vk.Context, pool *vk.CommandPool, pipes *Pipelines, items []uploadItem, total uint64) (*vk.Buffer, error) {
	devBuf, err := ctx.CreateBuffer(total, vk.BufUsageStorage|vk.BufUsageBDA|vk.BufUsageTransferDst, vk.MemPropDeviceLocal, 0)
	if err != nil {
		return nil, fmt.Errorf("create weights VRAM buffer (%d bytes): %w", total, err)
	}
	const maxChunk uint64 = 128 << 20
	u, err := newAsyncUploader(ctx, pool, pipes, devBuf, min(total, maxChunk))
	if err != nil {
		ctx.DestroyBuffer(devBuf)
		return nil, err
	}
	defer u.close()

	var direct, repack []uploadItem
	for _, it := range items {
		if it.repack {
			repack = append(repack, it)
		} else {
			direct = append(direct, it)
		}
	}
	if err := u.copyItemsAsync(devBuf, direct); err != nil {
		ctx.DestroyBuffer(devBuf)
		return nil, err
	}
	if err := u.uploadRepackPipelined(repack); err != nil {
		ctx.DestroyBuffer(devBuf)
		return nil, err
	}
	if err := u.waitAll(); err != nil {
		ctx.DestroyBuffer(devBuf)
		return nil, err
	}
	return devBuf, nil
}

// swaKVCap reserves prefillMaxT headroom above the sliding window so a chunk's
// batched KV writes never overwrite in-window past keys before attention reads them.
func swaKVCap(slidingWindow, maxCtx int) int {
	return min(slidingWindow+prefillMaxT, maxCtx)
}

func assembleLayers(cfg gguf.PLaMo3Config, tmap map[string]gpuTensor, kvBase uint64, maxCtx, maxBatch int) ([]gpuLayer, uint64) {
	layers := make([]gpuLayer, cfg.BlockCount)
	kvDim := uint64(cfg.HeadCountKV * cfg.ValueLength * 2)
	off := kvBase
	for i := range cfg.BlockCount {
		pfx := fmt.Sprintf("blk.%d.", i)
		isFull := cfg.IsFullAttention(i)
		kvCap := uint32(maxCtx)
		kvWin := uint32(0)
		if !isFull && cfg.SlidingWindow > 0 {
			kvCap = uint32(swaKVCap(cfg.SlidingWindow, maxCtx))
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
	kvDim := uint64(cfg.HeadCountKV * cfg.ValueLength * 2)
	var total uint64
	for i := range cfg.BlockCount {
		kvCap := uint64(maxCtx)
		if !cfg.IsFullAttention(i) && cfg.SlidingWindow > 0 {
			kvCap = uint64(swaKVCap(cfg.SlidingWindow, maxCtx))
		}
		total += 2 * align256(kvCap*kvDim) * uint64(maxBatch)
	}
	return total
}

func attnScaleF32(headDim int) float32 {
	return float32(1.0 / math.Sqrt(float64(headDim)))
}
