package oracle

import (
	"fmt"

	"github.com/sasasin/sokuyaku/internal/gguf"
	"github.com/sasasin/sokuyaku/internal/quant"
)

type weightTensor struct {
	typ  gguf.TensorType
	data []byte
	rows int
	cols int
}

type layerWeights struct {
	isFull    bool
	attnNorm  []float32
	wqkv      weightTensor
	qNorm     []float32
	kNorm     []float32
	wo        weightTensor
	attnPost  []float32
	ffnNorm   []float32
	ffnUp     weightTensor
	ffnDown   weightTensor
	ffnPost   []float32
	kvCap     int
	kvWindow  int
	ropeTable *RoPETable
}

// Model holds read-only PLaMo-3 weights and hyperparameters for FP32 CPU reference execution.
type Model struct {
	Config     gguf.PLaMo3Config
	TokEmbd    weightTensor
	OutputNorm []float32
	Output     weightTensor
	Layers     []layerWeights
	RoPESWA    RoPETable
	RoPEFull   RoPETable
	MaxCtx     int
}

func loadWeightTensor(gf *gguf.File, name string) (weightTensor, error) {
	ti, ok := gf.TensorMap[name]
	if !ok {
		return weightTensor{}, fmt.Errorf("missing tensor %q", name)
	}
	raw, err := gf.RawBytes(ti)
	if err != nil {
		return weightTensor{}, err
	}
	cols := int(ti.Dims[0])
	rows := 1
	if len(ti.Dims) > 1 {
		rows = int(ti.Dims[1])
	}
	return weightTensor{typ: ti.Type, data: raw, rows: rows, cols: cols}, nil
}

func loadF32Vec(gf *gguf.File, name string) ([]float32, error) {
	ti, ok := gf.TensorMap[name]
	if !ok {
		return nil, fmt.Errorf("missing tensor %q", name)
	}
	raw, err := gf.RawBytes(ti)
	if err != nil {
		return nil, err
	}
	out := make([]float32, int(ti.NumElements()))
	if err := quant.DequantizeRow(ti.Type, raw, out); err != nil {
		return nil, fmt.Errorf("dequant %s: %w", name, err)
	}
	return out, nil
}

func loadLayer(gf *gguf.File, idx int, cfg gguf.PLaMo3Config, m *Model) (layerWeights, error) {
	pfx := fmt.Sprintf("blk.%d.", idx)
	var lw layerWeights
	var err error
	lw.isFull = cfg.IsFullAttention(idx)
	if lw.isFull {
		lw.kvCap = m.MaxCtx
		lw.ropeTable = &m.RoPEFull
	} else {
		lw.kvCap = min(cfg.SlidingWindow, m.MaxCtx)
		lw.kvWindow = cfg.SlidingWindow
		lw.ropeTable = &m.RoPESWA
	}
	if lw.attnNorm, err = loadF32Vec(gf, pfx+"attn_norm.weight"); err != nil {
		return lw, err
	}
	if lw.wqkv, err = loadWeightTensor(gf, pfx+"attn_qkv.weight"); err != nil {
		return lw, err
	}
	if lw.qNorm, err = loadF32Vec(gf, pfx+"attn_q_norm.weight"); err != nil {
		return lw, err
	}
	if lw.kNorm, err = loadF32Vec(gf, pfx+"attn_k_norm.weight"); err != nil {
		return lw, err
	}
	if lw.wo, err = loadWeightTensor(gf, pfx+"attn_output.weight"); err != nil {
		return lw, err
	}
	if lw.attnPost, err = loadF32Vec(gf, pfx+"post_attention_norm"); err != nil {
		return lw, err
	}
	if lw.ffnNorm, err = loadF32Vec(gf, pfx+"ffn_norm.weight"); err != nil {
		return lw, err
	}
	if lw.ffnUp, err = loadWeightTensor(gf, pfx+"ffn_up.weight"); err != nil {
		return lw, err
	}
	if lw.ffnDown, err = loadWeightTensor(gf, pfx+"ffn_down.weight"); err != nil {
		return lw, err
	}
	if lw.ffnPost, err = loadF32Vec(gf, pfx+"post_ffw_norm"); err != nil {
		return lw, err
	}
	return lw, nil
}

// LoadModel constructs a CPU oracle Model over an mmapped GGUF file.
func LoadModel(gf *gguf.File, maxCtx int) (*Model, error) {
	cfg, err := gguf.ExtractPLaMo3Config(gf)
	if err != nil {
		return nil, err
	}
	if maxCtx <= 0 {
		maxCtx = 4096
	}
	m := &Model{
		Config:   cfg,
		MaxCtx:   maxCtx,
		RoPESWA:  BuildRoPETable(cfg.KeyLength, maxCtx, cfg.RopeFreqBaseSWA, false, cfg),
		RoPEFull: BuildRoPETable(cfg.KeyLength, maxCtx, cfg.RopeFreqBase, true, cfg),
		Layers:   make([]layerWeights, cfg.BlockCount),
	}
	if m.TokEmbd, err = loadWeightTensor(gf, "token_embd.weight"); err != nil {
		return nil, err
	}
	if m.OutputNorm, err = loadF32Vec(gf, "output_norm.weight"); err != nil {
		return nil, err
	}
	if m.Output, err = loadWeightTensor(gf, "output.weight"); err != nil {
		return nil, err
	}
	for i := range cfg.BlockCount {
		if m.Layers[i], err = loadLayer(gf, i, cfg, m); err != nil {
			return nil, err
		}
	}
	return m, nil
}
