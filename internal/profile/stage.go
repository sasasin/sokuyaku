package profile

import (
	"fmt"
	"strings"
)

// LoadProfile tracks model-file mapping, parsing, and GPU upload wall times.
type LoadProfile struct {
	TotalMS          float64
	ModelOpenMS      float64
	TokenizerBuildMS float64
	WeightUploadMS   float64
	PipelineBuildMS  float64
	ModelBytes       int64
	EffectiveCtx     int
	KVBytes          int64
}

// TokenizeProfile tracks prompt encoding and decoding wall times and token counts.
type TokenizeProfile struct {
	EncodeCalls  int64
	EncodeTokens int64
	EncodeMS     float64
	DecodeCalls  int64
	DecodeTokens int64
	DecodeMS     float64
}

// InferProfile tracks prefill and decode latency, throughput, and batch counters.
type InferProfile struct {
	Requests      int64
	PrefillTokens int64
	PrefillMS     float64
	TTFTMS        float64
	DecodeTokens  int64
	DecodeSteps   int64
	DecodeMS      float64
	MaxBatch      int
	Cancelled     int64
}

// ServerProfile tracks HTTP / SSE handling and scheduling overhead.
type ServerProfile struct {
	Requests    int64
	QueueWaitMS float64
	SSEWriteMS  float64
	ActivePeak  int
	Errors      int64
	Cancelled   int64
}

// DocConvProfile tracks input fetching, format conversion, AST parsing, and chunking.
type DocConvProfile struct {
	Documents   int64
	Chunks      int64
	InputBytes  int64
	FetchMS     float64
	ConvertMS   float64
	ASTParseMS  float64
	RenderMS    float64
	OutputBytes int64
}

// SessionProfile aggregates lightweight wall-clock stage timings across all subsystems.
type SessionProfile struct {
	Load        LoadProfile
	Tokenize    TokenizeProfile
	Infer       InferProfile
	Server      ServerProfile
	DocConv     DocConvProfile
	TotalWallMS float64
}

// Reset clears all counters and timings.
func (sp *SessionProfile) Reset() {
	if sp == nil {
		return
	}
	*sp = SessionProfile{}
}

// Merge accumulates counters and timings from other into sp.
func (sp *SessionProfile) Merge(other *SessionProfile) {
	if sp == nil || other == nil {
		return
	}
	if other.Load.TotalMS > sp.Load.TotalMS {
		sp.Load.TotalMS = other.Load.TotalMS
	}
	sp.Load.ModelOpenMS += other.Load.ModelOpenMS
	sp.Load.TokenizerBuildMS += other.Load.TokenizerBuildMS
	sp.Load.WeightUploadMS += other.Load.WeightUploadMS
	sp.Load.PipelineBuildMS += other.Load.PipelineBuildMS
	sp.Load.ModelBytes += other.Load.ModelBytes

	sp.Tokenize.EncodeCalls += other.Tokenize.EncodeCalls
	sp.Tokenize.EncodeTokens += other.Tokenize.EncodeTokens
	sp.Tokenize.EncodeMS += other.Tokenize.EncodeMS
	sp.Tokenize.DecodeCalls += other.Tokenize.DecodeCalls
	sp.Tokenize.DecodeTokens += other.Tokenize.DecodeTokens
	sp.Tokenize.DecodeMS += other.Tokenize.DecodeMS

	sp.Infer.Requests += other.Infer.Requests
	sp.Infer.PrefillTokens += other.Infer.PrefillTokens
	sp.Infer.PrefillMS += other.Infer.PrefillMS
	sp.Infer.TTFTMS += other.Infer.TTFTMS
	sp.Infer.DecodeTokens += other.Infer.DecodeTokens
	sp.Infer.DecodeSteps += other.Infer.DecodeSteps
	sp.Infer.DecodeMS += other.Infer.DecodeMS
	if other.Infer.MaxBatch > sp.Infer.MaxBatch {
		sp.Infer.MaxBatch = other.Infer.MaxBatch
	}
	sp.Infer.Cancelled += other.Infer.Cancelled

	sp.Server.Requests += other.Server.Requests
	sp.Server.QueueWaitMS += other.Server.QueueWaitMS
	sp.Server.SSEWriteMS += other.Server.SSEWriteMS
	if other.Server.ActivePeak > sp.Server.ActivePeak {
		sp.Server.ActivePeak = other.Server.ActivePeak
	}
	sp.Server.Errors += other.Server.Errors
	sp.Server.Cancelled += other.Server.Cancelled

	sp.DocConv.Documents += other.DocConv.Documents
	sp.DocConv.Chunks += other.DocConv.Chunks
	sp.DocConv.InputBytes += other.DocConv.InputBytes
	sp.DocConv.FetchMS += other.DocConv.FetchMS
	sp.DocConv.ConvertMS += other.DocConv.ConvertMS
	sp.DocConv.ASTParseMS += other.DocConv.ASTParseMS
	sp.DocConv.RenderMS += other.DocConv.RenderMS
	sp.DocConv.OutputBytes += other.DocConv.OutputBytes

	sp.TotalWallMS += other.TotalWallMS
}

func tokPerSec(tokens int64, ms float64) float64 {
	if tokens <= 0 || ms <= 0 {
		return 0
	}
	return float64(tokens) * 1000.0 / ms
}

// FormatSummary renders a concise breakdown of all recorded subsystems.
func (sp *SessionProfile) FormatSummary() string {
	if sp == nil {
		return ""
	}
	var b strings.Builder
	fmt.Fprintf(&b, "=== Stage Profile (wall=%.2f ms) ===\n", sp.TotalWallMS)

	loadTotal := sp.Load.TotalMS
	if loadTotal <= 0 {
		loadTotal = sp.Load.ModelOpenMS + sp.Load.TokenizerBuildMS + sp.Load.WeightUploadMS + sp.Load.PipelineBuildMS
	}
	if loadTotal > 0 || sp.Load.ModelBytes > 0 {
		fmt.Fprintf(&b, "[Load] total=%.2f ms | open=%.2f tok=%.2f upload=%.2f pipe=%.2f | bytes=%d",
			loadTotal, sp.Load.ModelOpenMS, sp.Load.TokenizerBuildMS, sp.Load.WeightUploadMS, sp.Load.PipelineBuildMS, sp.Load.ModelBytes)
		if sp.Load.EffectiveCtx > 0 || sp.Load.KVBytes > 0 {
			fmt.Fprintf(&b, " ctx=%d kv=%dB", sp.Load.EffectiveCtx, sp.Load.KVBytes)
		}
		b.WriteByte('\n')
	}
	if sp.Tokenize.EncodeCalls > 0 || sp.Tokenize.DecodeCalls > 0 {
		fmt.Fprintf(&b, "[Tokenize] enc=%d calls/%d tok (%.2f ms) | dec=%d calls/%d tok (%.2f ms)\n",
			sp.Tokenize.EncodeCalls, sp.Tokenize.EncodeTokens, sp.Tokenize.EncodeMS,
			sp.Tokenize.DecodeCalls, sp.Tokenize.DecodeTokens, sp.Tokenize.DecodeMS)
	}
	if sp.Infer.Requests > 0 || sp.Infer.PrefillTokens > 0 || sp.Infer.DecodeTokens > 0 {
		avgTTFT := 0.0
		if sp.Infer.Requests > 0 {
			avgTTFT = sp.Infer.TTFTMS / float64(sp.Infer.Requests)
		}
		fmt.Fprintf(&b, "[Infer] req=%d max_batch=%d cancelled=%d | prefill=%d tok (%.2f ms, %.1f tok/s) | decode=%d tok/%d steps (%.2f ms, %.1f tok/s) | avg_ttft=%.2f ms\n",
			sp.Infer.Requests, sp.Infer.MaxBatch, sp.Infer.Cancelled,
			sp.Infer.PrefillTokens, sp.Infer.PrefillMS, tokPerSec(sp.Infer.PrefillTokens, sp.Infer.PrefillMS),
			sp.Infer.DecodeTokens, sp.Infer.DecodeSteps, sp.Infer.DecodeMS, tokPerSec(sp.Infer.DecodeTokens, sp.Infer.DecodeMS),
			avgTTFT)
	}
	if sp.Server.Requests > 0 || sp.Server.Errors > 0 {
		fmt.Fprintf(&b, "[Server] req=%d peak=%d err=%d cancelled=%d | queue=%.2f ms | sse=%.2f ms\n",
			sp.Server.Requests, sp.Server.ActivePeak, sp.Server.Errors, sp.Server.Cancelled,
			sp.Server.QueueWaitMS, sp.Server.SSEWriteMS)
	}
	if sp.DocConv.Documents > 0 || sp.DocConv.Chunks > 0 {
		dcTotal := sp.DocConv.FetchMS + sp.DocConv.ConvertMS + sp.DocConv.ASTParseMS + sp.DocConv.RenderMS
		fmt.Fprintf(&b, "[DocConv] docs=%d chunks=%d in=%dB out=%dB | total=%.2f ms (fetch=%.2f conv=%.2f ast=%.2f render=%.2f)\n",
			sp.DocConv.Documents, sp.DocConv.Chunks, sp.DocConv.InputBytes, sp.DocConv.OutputBytes,
			dcTotal, sp.DocConv.FetchMS, sp.DocConv.ConvertMS, sp.DocConv.ASTParseMS, sp.DocConv.RenderMS)
	}
	return b.String()
}
