package profile

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestSessionProfileMergeAndSummary(t *testing.T) {
	var a, b SessionProfile
	a.Load = LoadProfile{ModelOpenMS: 10, TokenizerBuildMS: 20, WeightUploadMS: 30, PipelineBuildMS: 40, ModelBytes: 1024}
	a.Tokenize = TokenizeProfile{EncodeCalls: 2, EncodeTokens: 100, EncodeMS: 5, DecodeCalls: 10, DecodeTokens: 50, DecodeMS: 2}
	a.Infer = InferProfile{Requests: 1, PrefillTokens: 100, PrefillMS: 10, TTFTMS: 12, DecodeTokens: 50, DecodeSteps: 50, DecodeMS: 50, MaxBatch: 1}
	a.Server = ServerProfile{Requests: 1, QueueWaitMS: 1, SSEWriteMS: 3, ActivePeak: 2}
	a.DocConv = DocConvProfile{Documents: 1, Chunks: 4, InputBytes: 2048, FetchMS: 15, ConvertMS: 5, ASTParseMS: 3, RenderMS: 2, OutputBytes: 1800}
	a.TotalWallMS = 180

	b.Infer = InferProfile{Requests: 1, PrefillTokens: 200, PrefillMS: 20, TTFTMS: 24, DecodeTokens: 100, DecodeSteps: 25, DecodeMS: 40, MaxBatch: 8, Cancelled: 1}
	b.Server = ServerProfile{Requests: 1, ActivePeak: 8, Errors: 1, Cancelled: 1}
	b.TotalWallMS = 100

	a.Merge(&b)
	if a.Infer.Requests != 2 || a.Infer.MaxBatch != 8 || a.Infer.Cancelled != 1 {
		t.Fatalf("unexpected merged infer: %+v", a.Infer)
	}
	if a.Server.ActivePeak != 8 || a.Server.Errors != 1 {
		t.Fatalf("unexpected merged server: %+v", a.Server)
	}
	if a.TotalWallMS != 280 {
		t.Fatalf("TotalWallMS = %v, want 280", a.TotalWallMS)
	}

	sum := a.FormatSummary()
	for _, want := range []string{"[Load]", "[Tokenize]", "[Infer]", "[Server]", "[DocConv]", "max_batch=8", "avg_ttft=18.00 ms"} {
		if !strings.Contains(sum, want) {
			t.Errorf("summary missing %q:\n%s", want, sum)
		}
	}

	a.Reset()
	if a.TotalWallMS != 0 || a.Infer.Requests != 0 {
		t.Fatalf("Reset did not clear profile: %+v", a)
	}
}

func TestCPUAndHeapProfiles(t *testing.T) {
	dir := t.TempDir()
	cpuPath := filepath.Join(dir, "cpu.prof")
	heapPath := filepath.Join(dir, "heap.prof")

	noop, err := StartCPUProfile("")
	if err != nil {
		t.Fatalf("StartCPUProfile empty: %v", err)
	}
	if err := noop(); err != nil {
		t.Fatalf("noop stop: %v", err)
	}
	if err := WriteHeapProfile(""); err != nil {
		t.Fatalf("WriteHeapProfile empty: %v", err)
	}

	stop, err := StartCPUProfile(cpuPath)
	if err != nil {
		t.Fatalf("StartCPUProfile: %v", err)
	}
	if err := stop(); err != nil {
		t.Fatalf("stop cpu profile: %v", err)
	}
	if err := WriteHeapProfile(heapPath); err != nil {
		t.Fatalf("WriteHeapProfile: %v", err)
	}
	for _, p := range []string{cpuPath, heapPath} {
		st, err := os.Stat(p)
		if err != nil || st.Size() == 0 {
			t.Fatalf("profile %s missing or empty: err=%v", p, err)
		}
	}
}
