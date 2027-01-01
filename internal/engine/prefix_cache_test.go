package engine

import (
	"context"
	"slices"
	"testing"

	"github.com/sasasin/sokuyaku/internal/modelpath"
)

func TestPrefixCacheExactMatch(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU prefix cache test in -short mode")
	}
	modelPath, err := modelpath.Resolve(modelpath.Options{Size: "0.8b"})
	if err != nil {
		t.Skipf("0.8b model not cached: %v", err)
	}
	g := loadGolden08B(t)
	c1 := g.Entries[1]
	c2 := g.Entries[2]

	// Baseline without prefix cache.
	coldEng, err := LoadModel(Options{ModelPath: modelPath, MaxContext: 2048})
	if err != nil {
		t.Fatalf("LoadModel cold: %v", err)
	}
	want1, err := coldEng.Generate(context.Background(), GenerateRequest{PromptIDs: c1.TokenIDs, MaxTokens: 48})
	if err != nil {
		coldEng.Close()
		t.Fatal(err)
	}
	want2, err := coldEng.Generate(context.Background(), GenerateRequest{PromptIDs: c2.TokenIDs, MaxTokens: 48})
	if err != nil {
		coldEng.Close()
		t.Fatal(err)
	}
	coldEng.Close()

	// With prefix cache enabled.
	eng, err := LoadModel(Options{ModelPath: modelPath, MaxContext: 2048, EnablePrefixCache: true})
	if err != nil {
		t.Fatalf("LoadModel cached: %v", err)
	}
	defer eng.Close()

	got1, err := eng.Generate(context.Background(), GenerateRequest{PromptIDs: c1.TokenIDs, MaxTokens: 48})
	if err != nil {
		t.Fatal(err)
	}
	got2, err := eng.Generate(context.Background(), GenerateRequest{PromptIDs: c2.TokenIDs, MaxTokens: 48})
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(got1.Tokens, want1.Tokens) {
		t.Fatalf("c1 mismatch: got=%v want=%v", got1.Tokens, want1.Tokens)
	}
	if !slices.Equal(got2.Tokens, want2.Tokens) {
		t.Fatalf("c2 mismatch: got=%v want=%v", got2.Tokens, want2.Tokens)
	}
	hits, misses := eng.PrefixCacheStats()
	if hits == 0 || misses == 0 {
		t.Fatalf("expected prefix cache miss then hit, got hits=%d misses=%d", hits, misses)
	}
	t.Logf("prefix cache parity PASS (hits=%d misses=%d, cold_ttft=%.2fms hit_ttft=%.2fms)",
		hits, misses, want2.TTFTMS, got2.TTFTMS)
}
