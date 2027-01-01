package oracle

import (
	"fmt"
	"math"

	"github.com/sasasin/sokuyaku/internal/quant"
)

type layerKV struct {
	k []float32 // [kvCap * nHeadKV * headDim]
	v []float32 // [kvCap * nHeadKV * headDim]
}

// Session holds mutable KV cache and scratch buffers for sequential CPU reference inference.
type Session struct {
	model   *Model
	kv      []layerKV
	h       []float32
	normed  []float32
	qkv     []float32
	attnOut []float32
	projOut []float32
	ffnGU   []float32
	ffnAct  []float32
	logits  []float32
}

// NewSession allocates a fresh KV cache and scratch workspace for m.
func (m *Model) NewSession() *Session {
	cfg := m.Config
	kvDim := cfg.HeadCountKV * cfg.ValueLength
	kv := make([]layerKV, cfg.BlockCount)
	for i, lw := range m.Layers {
		kv[i] = layerKV{
			k: make([]float32, lw.kvCap*kvDim),
			v: make([]float32, lw.kvCap*kvDim),
		}
	}
	qDim := cfg.HeadCount * cfg.KeyLength
	return &Session{
		model:   m,
		kv:      kv,
		h:       make([]float32, cfg.EmbeddingLength),
		normed:  make([]float32, cfg.EmbeddingLength),
		qkv:     make([]float32, qDim+2*kvDim),
		attnOut: make([]float32, qDim),
		projOut: make([]float32, cfg.EmbeddingLength),
		ffnGU:   make([]float32, cfg.FFNLength*2),
		ffnAct:  make([]float32, cfg.FFNLength),
		logits:  make([]float32, cfg.VocabSize),
	}
}

// Reset clears the KV cache for a new prompt.
func (s *Session) Reset() {
	for i := range s.kv {
		clear(s.kv[i].k)
		clear(s.kv[i].v)
	}
}

func rmsNorm(x, w []float32, eps float32, dst []float32) {
	var ss float32
	for _, v := range x {
		ss += v * v
	}
	scale := float32(1.0 / math.Sqrt(float64(ss/float32(len(x))+eps)))
	for i, v := range x {
		dst[i] = v * scale * w[i]
	}
}

func postNormAdd(res, x, w []float32, eps float32) {
	var ss float32
	for _, v := range x {
		ss += v * v
	}
	scale := float32(1.0 / math.Sqrt(float64(ss/float32(len(x))+eps)))
	for i, v := range x {
		res[i] += v * scale * w[i]
	}
}

func (s *Session) runAttention(layerIdx, pos int) {
	cfg := s.model.Config
	lw := &s.model.Layers[layerIdx]
	eps := float32(cfg.RMSNormEps)
	hd := cfg.KeyLength
	nHead := cfg.HeadCount
	nKV := cfg.HeadCountKV
	qDim := nHead * hd
	kvDim := nKV * hd

	q := s.qkv[:qDim]
	k := s.qkv[qDim : qDim+kvDim]
	v := s.qkv[qDim+kvDim:]

	for h := range nHead {
		qh := q[h*hd : (h+1)*hd]
		rmsNorm(qh, lw.qNorm, eps, qh)
		lw.ropeTable.ApplyNeoX(qh, pos)
	}
	slot := pos % lw.kvCap
	kDst := s.kv[layerIdx].k[slot*kvDim : (slot+1)*kvDim]
	vDst := s.kv[layerIdx].v[slot*kvDim : (slot+1)*kvDim]
	for hk := range nKV {
		kh := k[hk*hd : (hk+1)*hd]
		rmsNorm(kh, lw.kNorm, eps, kh)
		lw.ropeTable.ApplyNeoX(kh, pos)
		copy(kDst[hk*hd:(hk+1)*hd], kh)
		copy(vDst[hk*hd:(hk+1)*hd], v[hk*hd:(hk+1)*hd])
	}

	tStart := 0
	if !lw.isFull && pos+1 > lw.kvWindow {
		tStart = pos + 1 - lw.kvWindow
	}
	attnScale := float32(1.0 / math.Sqrt(float64(hd)))
	group := nHead / nKV
	scores := make([]float32, pos-tStart+1)

	for h := range nHead {
		hk := h / group
		qh := q[h*hd : (h+1)*hd]
		maxS := float32(-math.MaxFloat32)
		for t := tStart; t <= pos; t++ {
			ts := t % lw.kvCap
			kh := s.kv[layerIdx].k[ts*kvDim+hk*hd : ts*kvDim+(hk+1)*hd]
			var dot float32
			for d := range hd {
				dot += qh[d] * kh[d]
			}
			sc := dot * attnScale
			scores[t-tStart] = sc
			if sc > maxS {
				maxS = sc
			}
		}
		var sumExp float32
		for i, sc := range scores {
			e := float32(math.Exp(float64(sc - maxS)))
			scores[i] = e
			sumExp += e
		}
		invSum := float32(1.0) / sumExp
		oh := s.attnOut[h*hd : (h+1)*hd]
		clear(oh)
		for t := tStart; t <= pos; t++ {
			ts := t % lw.kvCap
			w := scores[t-tStart] * invSum
			vh := s.kv[layerIdx].v[ts*kvDim+hk*hd : ts*kvDim+(hk+1)*hd]
			for d := range hd {
				oh[d] += w * vh[d]
			}
		}
	}
}

// ForwardToken executes one token step at position pos and returns the logits slice.
func (s *Session) ForwardToken(tok int32, pos int) ([]float32, error) {
	cfg := s.model.Config
	if pos < 0 || pos >= s.model.MaxCtx {
		return nil, fmt.Errorf("position %d out of range [0, %d)", pos, s.model.MaxCtx)
	}
	if tok < 0 || int(tok) >= cfg.VocabSize {
		return nil, fmt.Errorf("token %d out of vocab [0, %d)", tok, cfg.VocabSize)
	}
	rowBytes, err := rowByteSize(s.model.TokEmbd)
	if err != nil {
		return nil, err
	}
	embOff := int(tok) * rowBytes
	if err := quant.DequantizeRow(s.model.TokEmbd.typ, s.model.TokEmbd.data[embOff:embOff+rowBytes], s.h); err != nil {
		return nil, err
	}

	eps := float32(cfg.RMSNormEps)
	for l := range cfg.BlockCount {
		lw := &s.model.Layers[l]
		rmsNorm(s.h, lw.attnNorm, eps, s.normed)
		quant.MatVecF32(lw.wqkv.typ, lw.wqkv.data, lw.wqkv.rows, lw.wqkv.cols, s.normed, s.qkv)
		s.runAttention(l, pos)
		quant.MatVecF32(lw.wo.typ, lw.wo.data, lw.wo.rows, lw.wo.cols, s.attnOut, s.projOut)
		postNormAdd(s.h, s.projOut, lw.attnPost, eps)

		rmsNorm(s.h, lw.ffnNorm, eps, s.normed)
		quant.MatVecF32(lw.ffnUp.typ, lw.ffnUp.data, lw.ffnUp.rows, lw.ffnUp.cols, s.normed, s.ffnGU)
		dFF := cfg.FFNLength
		for i := range dFF {
			g := s.ffnGU[i]
			u := s.ffnGU[i+dFF]
			s.ffnAct[i] = (g / float32(1.0+math.Exp(float64(-g)))) * u
		}
		quant.MatVecF32(lw.ffnDown.typ, lw.ffnDown.data, lw.ffnDown.rows, lw.ffnDown.cols, s.ffnAct, s.projOut)
		postNormAdd(s.h, s.projOut, lw.ffnPost, eps)
	}
	rmsNorm(s.h, s.model.OutputNorm, eps, s.normed)
	quant.MatVecF32(s.model.Output.typ, s.model.Output.data, s.model.Output.rows, s.model.Output.cols, s.normed, s.logits)
	return s.logits, nil
}

func rowByteSize(wt weightTensor) (int, error) {
	qk, bb, ok := wt.typ.BlockSpec()
	if !ok {
		return 0, fmt.Errorf("unsupported tensor type %s", wt.typ)
	}
	return (wt.cols / int(qk)) * int(bb), nil
}

func argmax(logits []float32) int32 {
	best := 0
	bestV := logits[0]
	for i := 1; i < len(logits); i++ {
		if logits[i] > bestV {
			bestV = logits[i]
			best = i
		}
	}
	return int32(best)
}

// GenerateGreedy runs greedy decoding for promptIDs until maxTokens or a stopID is emitted.
func (s *Session) GenerateGreedy(promptIDs []int32, maxTokens int, stopIDs map[int32]bool) ([]int32, error) {
	s.Reset()
	var logits []float32
	var err error
	for pos, tok := range promptIDs {
		logits, err = s.ForwardToken(tok, pos)
		if err != nil {
			return nil, err
		}
	}
	pos := len(promptIDs)
	out := make([]int32, 0, maxTokens)
	for range maxTokens {
		next := argmax(logits)
		if stopIDs[next] {
			break
		}
		out = append(out, next)
		logits, err = s.ForwardToken(next, pos)
		if err != nil {
			return nil, err
		}
		pos++
	}
	return out, nil
}
