package benchdata

import (
	"encoding/json"
	"os"
	"strings"
	"testing"
)

func TestCorpusAndGolden08B(t *testing.T) {
	corpus := Corpus()
	if len(corpus) != 8 {
		t.Fatalf("Corpus() len = %d, want 8", len(corpus))
	}
	raw, err := os.ReadFile("golden_0.8b.json")
	if err != nil {
		t.Fatalf("read golden_0.8b.json: %v", err)
	}
	var g GoldenFile
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatalf("unmarshal golden_0.8b.json: %v", err)
	}
	if len(g.Entries) != len(corpus) {
		t.Fatalf("golden entries = %d, want %d", len(g.Entries), len(corpus))
	}
	edges := TokenizerEdgeInputs()
	if len(g.TokenizerCases) != len(edges) {
		t.Fatalf("golden tokenizer cases = %d, want %d", len(g.TokenizerCases), len(edges))
	}
	for i, c := range corpus {
		e := g.Entries[i]
		if e.ID != c.ID {
			t.Fatalf("entry[%d].ID = %q, want %q", i, e.ID, c.ID)
		}
		if e.Prompt != BuildPFML3Prompt(c) {
			t.Fatalf("entry[%d] prompt mismatch", i)
		}
		if len(e.TokenIDs) == 0 {
			t.Fatalf("entry[%d] has empty token_ids", i)
		}
		if strings.TrimSpace(e.OutputText) == "" {
			t.Fatalf("entry[%d] has empty output_text", i)
		}
		if strings.Contains(e.OutputText, "<|plamo:") {
			t.Fatalf("entry[%d] leaked PFML3 control token: %q", i, e.OutputText)
		}
	}
}
