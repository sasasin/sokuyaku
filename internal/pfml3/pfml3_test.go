package pfml3

import (
	"strings"
	"testing"

	"github.com/sasasin/sokuyaku/internal/benchdata"
)

func TestBuildPromptMatchesBenchdata(t *testing.T) {
	for _, c := range benchdata.Corpus() {
		got, err := BuildPrompt(Request{
			Text:       c.SourceText,
			SourceLang: c.SourceLang,
			TargetLang: c.TargetLang,
			Form:       c.Form,
		})
		if err != nil {
			t.Fatalf("case %s BuildPrompt error: %v", c.ID, err)
		}
		want := benchdata.BuildPFML3Prompt(c)
		if got != want {
			t.Fatalf("case %s prompt mismatch:\n  got =%q\n  want=%q", c.ID, got, want)
		}
	}
}

func TestValidationAndOptionalSections(t *testing.T) {
	p, err := BuildPrompt(Request{
		Text:       "Hello",
		SourceLang: "auto",
		TargetLang: "",
		Form:       "polite",
		Context:    "Greeting",
		Glossary:   []GlossaryEntry{{Source: "Hello", Target: "こんにちは"}},
		History:    []HistoryTurn{{Source: "Hi", Target: "やあ"}},
	})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	for _, want := range []string{"<|plamo:tag|>context<|plamo:msg|>Greeting", "<|plamo:index|>Hello<|plamo:item|>こんにちは", "<|plamo:key|>form<|plamo:val|>polite"} {
		if !strings.Contains(p, want) {
			t.Errorf("prompt missing %q: %s", want, p)
		}
	}
	if strings.Contains(p, "input<|plamo:key|>lang") {
		t.Errorf("auto source_lang must omit input lang key: %s", p)
	}
	if _, err := BuildPrompt(Request{Text: "Hi", TargetLang: "en", Form: "polite"}); err == nil {
		t.Fatal("expected error for form on non-ja target")
	}
	if _, err := BuildPrompt(Request{Text: "bad <|plamo:tag|> text", TargetLang: "ja"}); err == nil {
		t.Fatal("expected error for reserved PFML3 token in text")
	}
	if got := CleanOutput("こんにちは。<|plamo:tag|>extra"); got != "こんにちは。" {
		t.Fatalf("CleanOutput = %q", got)
	}
}
