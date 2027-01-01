package docconv

import (
	"context"
	"strings"
	"testing"

	"github.com/sasasin/sokuyaku/internal/engine"
	"github.com/sasasin/sokuyaku/internal/modelpath"
	"github.com/sasasin/sokuyaku/internal/pfml3"
	"github.com/sasasin/sokuyaku/internal/profile"
)

func TestTranslateMarkdownProtection(t *testing.T) {
	input := strings.Join([]string{
		"# Getting Started",
		"",
		"Run `sokuyaku serve` to start the [local server](https://example.com/docs).",
		"",
		"```go",
		"func main() { fmt.Println(\"hello\") }",
		"```",
		"",
		"![Diagram](https://example.com/arch.png)",
		"",
		"- First item with `flag`",
		"- Second item",
		"",
		"> Quoted sentence.",
	}, "\n")

	var seen []string
	var prof profile.DocConvProfile
	out, err := TranslateMarkdown(context.Background(), input, func(_ context.Context, chunk string) (string, error) {
		seen = append(seen, chunk)
		return "JA:" + chunk, nil
	}, &prof)
	if err != nil {
		t.Fatalf("TranslateMarkdown: %v", err)
	}
	for _, s := range seen {
		if strings.Contains(s, "fmt.Println") || strings.Contains(s, "arch.png") || strings.Contains(s, "sokuyaku serve") || strings.Contains(s, "example.com/docs") {
			t.Fatalf("protected content leaked to translator: %q", s)
		}
	}
	for _, want := range []string{
		"# JA:Getting Started",
		"`sokuyaku serve`",
		"](https://example.com/docs)",
		"```go\nfunc main() { fmt.Println(\"hello\") }\n```",
		"![Diagram](https://example.com/arch.png)",
		"- JA:First item with `flag`",
		"> JA:Quoted sentence.",
	} {
		if !strings.Contains(out, want) {
			t.Fatalf("output missing %q:\n%s", want, out)
		}
	}
	if prof.Chunks == 0 || prof.OutputBytes == 0 {
		t.Fatalf("unexpected profile: %+v", prof)
	}
}

func TestSplitChunksLongText(t *testing.T) {
	var sb strings.Builder
	for range 200 {
		sb.WriteString("This is a sample sentence for chunking verification. ")
	}
	chunks := SplitChunks(sb.String(), 400)
	if len(chunks) < 10 {
		t.Fatalf("expected >=10 chunks, got %d", len(chunks))
	}
	for i, c := range chunks {
		if len([]rune(c)) > 400 {
			t.Fatalf("chunk %d exceeds 400 runes: %d", i, len([]rune(c)))
		}
	}
}

func TestTranslateMarkdownPlaceholderSurvival08B(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping real 0.8b placeholder survival test in -short mode")
	}
	modelPath, err := modelpath.Resolve(modelpath.Options{Size: "0.8b"})
	if err != nil {
		t.Skipf("0.8b model not cached: %v", err)
	}
	eng, err := engine.LoadModel(engine.Options{ModelPath: modelPath, MaxContext: 2048})
	if err != nil {
		t.Fatalf("LoadModel: %v", err)
	}
	defer eng.Close()

	md := "Run `sokuyaku serve --model 0.8b` to start the server.\n\n```sh\necho keep-me\n```\n\n![logo](https://example.com/logo.png)\n"
	out, err := TranslateMarkdown(context.Background(), md, func(ctx context.Context, chunk string) (string, error) {
		prompt, err := pfml3.BuildPrompt(pfml3.Request{Text: chunk, SourceLang: "en", TargetLang: "ja", Form: "plain"})
		if err != nil {
			return "", err
		}
		res, err := eng.Generate(ctx, engine.GenerateRequest{PromptIDs: eng.Tokenizer.Encode(prompt, true), MaxTokens: 128})
		if err != nil {
			return "", err
		}
		return pfml3.CleanOutput(eng.Tokenizer.Decode(res.Tokens, true)), nil
	}, nil)
	if err != nil {
		t.Fatal(err)
	}
	for _, keep := range []string{"`sokuyaku serve --model 0.8b`", "echo keep-me", "![logo](https://example.com/logo.png)"} {
		if !strings.Contains(out, keep) {
			t.Fatalf("output missing protected span %q:\n%s", keep, out)
		}
	}
	t.Logf("0.8b markdown output:\n%s", out)
}
