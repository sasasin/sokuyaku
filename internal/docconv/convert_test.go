package docconv

import (
	"bytes"
	"context"
	"fmt"
	"strings"
	"testing"

	"github.com/sasasin/sokuyaku/internal/profile"
)

func buildMinimalPDF(text string) []byte {
	stream := fmt.Sprintf("BT\n/F1 12 Tf\n72 720 Td\n(%s) Tj\nET\n", text)
	objs := []string{
		"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
		"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
		"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n",
		fmt.Sprintf("4 0 obj\n<< /Length %d >>\nstream\n%sendstream\nendobj\n", len(stream), stream),
		"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
	}
	var buf bytes.Buffer
	buf.WriteString("%PDF-1.4\n")
	offs := make([]int, len(objs))
	for i, o := range objs {
		offs[i] = buf.Len()
		buf.WriteString(o)
	}
	xrefOff := buf.Len()
	fmt.Fprintf(&buf, "xref\n0 %d\n0000000000 65535 f \n", len(objs)+1)
	for _, off := range offs {
		fmt.Fprintf(&buf, "%010d 00000 n \n", off)
	}
	fmt.Fprintf(&buf, "trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n", len(objs)+1, xrefOff)
	return buf.Bytes()
}

func TestResolveOutputFormat(t *testing.T) {
	if got, err := ResolveOutputFormat(FormatPDF, "same"); err != nil || got != FormatMarkdown {
		t.Fatalf("PDF same = (%q, %v), want markdown", got, err)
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

func TestHTMLAndPDFAndTextConvert(t *testing.T) {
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

	// PDF -> default (Markdown)
	pdfSrc := &Source{Format: FormatPDF, Bytes: buildMinimalPDF("Hello PDF world.")}
	outPDF, outFmt, err := TranslateDocument(context.Background(), pdfSrc, "same", mock, &prof)
	if err != nil || outFmt != FormatMarkdown {
		t.Fatalf("PDF same failed: fmt=%q err=%v", outFmt, err)
	}
	if !strings.Contains(outPDF, "JA:Hello PDF world.") {
		t.Fatalf("unexpected PDF markdown output:\n%s", outPDF)
	}

	// Plain text -> same (Text)
	txtSrc := &Source{Format: FormatText, Bytes: []byte("First line.\n\nSecond line.")}
	outTxt, outFmt, err := TranslateDocument(context.Background(), txtSrc, "same", mock, &prof)
	if err != nil || outFmt != FormatText || !strings.Contains(outTxt, "JA:First line.") || !strings.Contains(outTxt, "JA:Second line.") {
		t.Fatalf("TXT failed: fmt=%q out=%q err=%v", outFmt, outTxt, err)
	}
}
