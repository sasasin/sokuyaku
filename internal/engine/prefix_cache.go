package engine

import (
	"fmt"
	"slices"

	"github.com/sasasin/sokuyaku/internal/gguf"
	"github.com/sasasin/sokuyaku/internal/vk"
)

const (
	prefixCacheEntries = 4
	prefixCacheMinTok  = 4
	prefixCacheMaxTok  = 512
)

type prefixEntry struct {
	tokens   []int32
	baseOff  uint64
	lastUsed uint64
}

type prefixCache struct {
	buf         *vk.Buffer
	kvDimBytes  uint64
	layerStride uint64
	entryStride uint64
	entries     []prefixEntry
	clock       uint64
	hits        uint64
	misses      uint64
}

func newPrefixCache(ctx *vk.Context, cfg gguf.PLaMo3Config) (*prefixCache, error) {
	kvDimBytes := uint64(cfg.HeadCountKV * cfg.ValueLength * 2)
	layerStride := align256(uint64(prefixCacheMaxTok) * kvDimBytes)
	entryStride := 2 * layerStride * uint64(cfg.BlockCount)
	total := entryStride * prefixCacheEntries
	buf, err := ctx.CreateBuffer(total, vk.BufUsageTransferSrc|vk.BufUsageTransferDst, vk.MemPropDeviceLocal, 0)
	if err != nil {
		return nil, fmt.Errorf("alloc prefix KV cache (%d bytes): %w", total, err)
	}
	entries := make([]prefixEntry, prefixCacheEntries)
	for i := range entries {
		entries[i].baseOff = uint64(i) * entryStride
	}
	return &prefixCache{
		buf:         buf,
		kvDimBytes:  kvDimBytes,
		layerStride: layerStride,
		entryStride: entryStride,
		entries:     entries,
	}, nil
}

func commonPrefixLen(a, b []int32) int {
	n := min(len(a), len(b))
	for i := range n {
		if a[i] != b[i] {
			return i
		}
	}
	return n
}

func (e *Engine) matchPrefix(promptIDs []int32) (int, int) {
	pc := e.prefixCache
	if pc == nil || len(promptIDs) <= prefixCacheMinTok {
		return -1, 0
	}
	bestIdx := -1
	bestLen := 0
	for i := range pc.entries {
		en := &pc.entries[i]
		if len(en.tokens) == 0 {
			continue
		}
		// Leave at least 1 token for prefill/argmax.
		l := min(commonPrefixLen(en.tokens, promptIDs), len(promptIDs)-1)
		if l >= prefixCacheMinTok && l > bestLen {
			bestLen = l
			bestIdx = i
		}
	}
	if bestIdx < 0 {
		pc.misses++
		return -1, 0
	}
	pc.clock++
	pc.entries[bestIdx].lastUsed = pc.clock
	pc.hits++
	return bestIdx, bestLen
}

func (e *Engine) copyPrefixLayers(entryIdx, matchLen, slot int, toCache bool) error {
	pc := e.prefixCache
	if pc == nil || matchLen <= 0 || matchLen > prefixCacheMaxTok {
		return nil
	}
	copyBytes := uint64(matchLen) * pc.kvDimBytes
	cb := e.cb
	if err := e.ctx.BeginCmd(cb, vk.CmdUsageOneTime); err != nil {
		return err
	}
	enBase := pc.entries[entryIdx].baseOff
	for i := range e.layers {
		lw := &e.layers[i]
		cK := enBase + uint64(i)*2*pc.layerStride
		cV := cK + pc.layerStride
		sK := lw.kvBufKOff + uint64(slot)*lw.kvSlotBytes
		sV := lw.kvBufVOff + uint64(slot)*lw.kvSlotBytes
		if toCache {
			e.ctx.CmdCopyBuffer(cb, e.kvBuf, sK, pc.buf, cK, copyBytes)
			e.ctx.CmdCopyBuffer(cb, e.kvBuf, sV, pc.buf, cV, copyBytes)
		} else {
			e.ctx.CmdCopyBuffer(cb, pc.buf, cK, e.kvBuf, sK, copyBytes)
			e.ctx.CmdCopyBuffer(cb, pc.buf, cV, e.kvBuf, sV, copyBytes)
		}
	}
	e.ctx.CmdBarrierAll(cb)
	if err := e.ctx.EndCmd(cb); err != nil {
		return err
	}
	return e.ctx.SubmitAndWait(0, cb)
}

func (e *Engine) storePrefix(promptIDs []int32, slot int) {
	pc := e.prefixCache
	if pc == nil || len(promptIDs) < prefixCacheMinTok {
		return
	}
	n := min(len(promptIDs), prefixCacheMaxTok)
	target := promptIDs[:n]
	// Reuse identical entry or pick LRU.
	idx := 0
	for i := range pc.entries {
		if slices.Equal(pc.entries[i].tokens, target) {
			pc.clock++
			pc.entries[i].lastUsed = pc.clock
			return
		}
		if pc.entries[i].lastUsed < pc.entries[idx].lastUsed {
			idx = i
		}
	}
	if err := e.copyPrefixLayers(idx, n, slot, true); err != nil {
		return
	}
	pc.clock++
	pc.entries[idx].tokens = append(pc.entries[idx].tokens[:0], target...)
	pc.entries[idx].lastUsed = pc.clock
}

// PrefixCacheStats returns cumulative (hits, misses) for the shared PFML3 prefix KV cache.
func (e *Engine) PrefixCacheStats() (hits, misses uint64) {
	if e == nil || e.prefixCache == nil {
		return 0, 0
	}
	return e.prefixCache.hits, e.prefixCache.misses
}
