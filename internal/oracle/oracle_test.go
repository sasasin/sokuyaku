package oracle

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/sasasin/sokuyaku/internal/benchdata"
	"github.com/sasasin/sokuyaku/internal/gguf"
	"github.com/sasasin/sokuyaku/internal/modelpath"
	"github.com/sasasin/sokuyaku/internal/pfml3"
	"github.com/sasasin/sokuyaku/internal/tokenizer"
)

func TestRoPEAndNormSynthetic(t *testing.T) {
	cfg := gguf.PLaMo3Config{
		RopeScaleType:   "yarn",
		RopeScaleFactor: 256.0,
		RopeOrigCtxLen:  4096,
		RopeYaRNBetaF:   32.0,
		RopeYaRNBetaS:   1.0,
	}
	rt := BuildRoPETable(128, 32, 1000000.0, true, cfg)
	wantMscale := float32(0.1*math.Log(256.0) + 1.0)
	if math.Abs(float64(rt.Cos[0]-wantMscale)) > 1e-5 {
		t.Fatalf("pos=0 cos[0] = %v, want mscale %v", rt.Cos[0], wantMscale)
	}
	x := make([]float32, 128)
	x[0] = 1.0
	rt.ApplyNeoX(x, 0)
	if math.Abs(float64(x[0]-wantMscale)) > 1e-5 {
		t.Fatalf("ApplyNeoX pos=0 x[0] = %v, want %v", x[0], wantMscale)
	}
	dst := make([]float32, 4)
	rmsNorm([]float32{1, 1, 1, 1}, []float32{2, 2, 2, 2}, 1e-6, dst)
	if math.Abs(float64(dst[0]-2.0)) > 1e-4 {
		t.Fatalf("rmsNorm = %v, want ~2", dst)
	}
}

func TestOracle08BMatchesGolden(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping real 0.8b CPU oracle test in -short mode")
	}
	modelPath, err := modelpath.Resolve(modelpath.Options{Size: "0.8b"})
	if err != nil {
		t.Skipf("0.8b model not cached: %v", err)
	}
	gf, err := gguf.Open(modelPath, gguf.OpenOptions{Mmap: true})
	if err != nil {
		t.Fatalf("gguf.Open: %v", err)
	}
	defer func() { _ = gf.Close() }()

	tok, err := tokenizer.LoadFromGGUF(gf)
	if err != nil {
		t.Fatalf("tokenizer: %v", err)
	}
	m, err := LoadModel(gf, 512)
	if err != nil {
		t.Fatalf("LoadModel: %v", err)
	}
	sess := m.NewSession()

	raw, err := os.ReadFile(filepath.Join("..", "benchdata", "golden_0.8b.json"))
	if err != nil {
		t.Fatalf("read golden: %v", err)
	}
	var g benchdata.GoldenFile
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatalf("unmarshal golden: %v", err)
	}
	byID := make(map[string]benchdata.GoldenEntry, len(g.Entries))
	for _, e := range g.Entries {
		byID[e.ID] = e
	}
	stopIDs := map[int32]bool{tok.BOSID(): true, tok.EOTID(): true, tok.EOMID(): true}
	for _, id := range []string{"en_ja_probe", "en_ja_short", "ja_en_short"} {
		e := byID[id]
		gen, err := sess.GenerateGreedy(e.TokenIDs, 64, stopIDs)
		if err != nil {
			t.Fatalf("%s GenerateGreedy: %v", id, err)
		}
		got := pfml3.CleanOutput(tok.Decode(gen, true))
		t.Logf("[%s] got=%q want=%q", id, got, e.OutputText)
		if got != e.OutputText {
			t.Errorf("%s mismatch:\n  got =%q\n  want=%q", id, got, e.OutputText)
		}
	}
}
