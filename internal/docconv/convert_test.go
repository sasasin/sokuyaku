package docconv

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/sasasin/sokuyaku/internal/profile"
)

func TestResolveOutputFormat(t *testing.T) {
	if got, err := ResolveOutputFormat(FormatMarkdown, "same"); err != nil || got != FormatMarkdown {
		t.Fatalf("Markdown same = (%q, %v), want markdown", got, err)
	}
	if got, err := ResolveOutputFormat(FormatHTML, ""); err != nil || got != FormatHTML {
		t.Fatalf("HTML default = (%q, %v), want html", got, err)
	}
	if got, err := ResolveOutputFormat(FormatHTML, "markdown"); err != nil || got != FormatMarkdown {
		t.Fatalf("HTML markdown = (%q, %v), want markdown", got, err)
	}
	if _, err := ResolveOutputFormat(FormatText, "docx"); err == nil {
		t.Fatal("expected error for unsupported --format")
	}
}

func TestHTMLAndTextConvert(t *testing.T) {
	mock := func(_ context.Context, s string) (string, error) {
		return "JA:" + s, nil
	}
	var prof profile.DocConvProfile

	// HTML -> same (HTML)
	htmlSrc := &Source{Format: FormatHTML, Bytes: []byte("<html><body><h1>Title</h1><p>Hello <code>foo()</code> world.</p><pre><code>x := 1</code></pre></body></html>")}
	outHTML, outFmt, err := TranslateDocument(context.Background(), htmlSrc, "same", mock, &prof)
	if err != nil || outFmt != FormatHTML {
		t.Fatalf("HTML same failed: fmt=%q err=%v", outFmt, err)
	}
	if !strings.Contains(outHTML, "<h1>JA:Title</h1>") || !strings.Contains(outHTML, "<code>foo()</code>") || !strings.Contains(outHTML, "x := 1") {
		t.Fatalf("unexpected HTML output:\n%s", outHTML)
	}

	// Unsupported binary / non-text bytes rejected by ToMarkdown
	if _, err := ToMarkdown(&Source{Format: FormatText, Bytes: []byte("\x89PNG\r\n\x1a\n")}, &prof); !errors.Is(err, ErrUnsupportedFormat) {
		t.Fatalf("ToMarkdown(binary bytes) err = %v, want ErrUnsupportedFormat", err)
	}
	if _, err := ToMarkdown(&Source{Format: FormatText, Bytes: []byte("%PDF-1.7\n...")}, &prof); !errors.Is(err, ErrUnsupportedFormat) {
		t.Fatalf("ToMarkdown(non-text stream) err = %v, want ErrUnsupportedFormat", err)
	}

	// Plain text -> same (Text)
	txtSrc := &Source{Format: FormatText, Bytes: []byte("First line.\n\nSecond line.")}
	outTxt, outFmt, err := TranslateDocument(context.Background(), txtSrc, "same", mock, &prof)
	if err != nil || outFmt != FormatText || !strings.Contains(outTxt, "JA:First line.") || !strings.Contains(outTxt, "JA:Second line.") {
		t.Fatalf("TXT failed: fmt=%q out=%q err=%v", outFmt, outTxt, err)
	}
}
