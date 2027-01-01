package oracle

import (
	"math"

	"github.com/sasasin/sokuyaku/internal/gguf"
)

// RoPETable stores precomputed [maxPos, headDim/2] cos and sin tables (including YaRN mscale).
type RoPETable struct {
	MaxPos  int
	HalfDim int
	Cos     []float32
	Sin     []float32
}

// BuildRoPETable computes either standard RoPE (SWA layers) or YaRN RoPE (full attention layers).
func BuildRoPETable(headDim, maxPos int, base float64, useYaRN bool, cfg gguf.PLaMo3Config) RoPETable {
	dH := headDim / 2
	invFreq := make([]float64, dH)
	mscale := 1.0

	if !useYaRN || cfg.RopeScaleType != "yarn" || cfg.RopeScaleFactor <= 1.0 {
		for i := range dH {
			freq := math.Pow(base, float64(2*i)/float64(headDim))
			invFreq[i] = 1.0 / freq
		}
	} else {
		factor := cfg.RopeScaleFactor
		origCtx := float64(cfg.RopeOrigCtxLen)
		betaFast := cfg.RopeYaRNBetaF
		betaSlow := cfg.RopeYaRNBetaS
		logBase := math.Log(base)
		low := float64(dH) * math.Log(origCtx/(betaFast*2.0*math.Pi)) / logBase
		high := float64(dH) * math.Log(origCtx/(betaSlow*2.0*math.Pi)) / logBase
		for i := range dH {
			freq := math.Pow(base, float64(2*i)/float64(headDim))
			interp := 1.0 / (factor * freq)
			extrap := 1.0 / freq
			ramp := (float64(i) - low) / (high - low)
			ramp = min(max(ramp, 0.0), 1.0)
			mask := 1.0 - ramp
			invFreq[i] = interp*(1.0-mask) + extrap*mask
		}
		mscale = 0.1*math.Log(factor) + 1.0
	}

	cosTbl := make([]float32, maxPos*dH)
	sinTbl := make([]float32, maxPos*dH)
	for pos := range maxPos {
		off := pos * dH
		for i := range dH {
			ang := float64(pos) * invFreq[i]
			cosTbl[off+i] = float32(math.Cos(ang) * mscale)
			sinTbl[off+i] = float32(math.Sin(ang) * mscale)
		}
	}
	return RoPETable{MaxPos: maxPos, HalfDim: dH, Cos: cosTbl, Sin: sinTbl}
}

// ApplyNeoX rotates a single head vector x in-place using table entry pos.
func (rt RoPETable) ApplyNeoX(x []float32, pos int) {
	off := pos * rt.HalfDim
	c := rt.Cos[off : off+rt.HalfDim]
	s := rt.Sin[off : off+rt.HalfDim]
	for i := range rt.HalfDim {
		x0 := x[i]
		x1 := x[i+rt.HalfDim]
		x[i] = x0*c[i] - x1*s[i]
		x[i+rt.HalfDim] = x1*c[i] + x0*s[i]
	}
}
