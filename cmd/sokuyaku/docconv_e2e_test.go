package main

import (
	"bytes"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func buildTestPDF(text string) []byte {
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

func runDocE2ECase(t *testing.T, args []string) string {
	t.Helper()
	opts, err := parseArgs(args)
	if err != nil {
		t.Fatalf("parseArgs(%v): %v", args, err)
	}
	var out bytes.Buffer
	if code := runTranslate(opts, strings.NewReader(""), &out); code != 0 {
		t.Fatalf("runTranslate(%v) exited %d", args, code)
	}
	return out.String()
}

func TestDocConvCLIE2E08B(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping docconv CLI E2E GPU test in -short mode")
	}
	tmp := t.TempDir()

	// 1. Markdown file: preserve code block, inline code, and image.
	mdPath := filepath.Join(tmp, "guide.md")
	mdIn := "# Quick Start\n\nRun `sokuyaku serve` to start the server.\n\n```sh\necho keep-me\n```\n\n![arch](https://example.com/arch.png)\n"
	if err := os.WriteFile(mdPath, []byte(mdIn), 0o600); err != nil {
		t.Fatal(err)
	}
	mdOut := runDocE2ECase(t, []string{"--model", "0.8b", "--from", "en", "--to", "ja", mdPath})
	for _, keep := range []string{"`sokuyaku serve`", "```sh\necho keep-me\n```", "![arch](https://example.com/arch.png)"} {
		if !strings.Contains(mdOut, keep) {
			t.Fatalf("MD output missing %q:\n%s", keep, mdOut)
		}
	}

	// 2. HTML file: --format same (HTML) and --format markdown (MD).
	htmlPath := filepath.Join(tmp, "page.html")
	htmlIn := "<!DOCTYPE html><html><body><h1>System Status</h1><p>The server is running.</p></body></html>"
	if err := os.WriteFile(htmlPath, []byte(htmlIn), 0o600); err != nil {
		t.Fatal(err)
	}
	htmlSame := runDocE2ECase(t, []string{"--model", "0.8b", "--from", "en", "--to", "ja", "--format", "same", htmlPath})
	if !strings.Contains(htmlSame, "<!DOCTYPE html>") || !strings.Contains(htmlSame, "<h1>") {
		t.Fatalf("HTML --format same unexpected:\n%s", htmlSame)
	}
	htmlMD := runDocE2ECase(t, []string{"--model", "0.8b", "--from", "en", "--to", "ja", "--format", "markdown", htmlPath})
	if !strings.HasPrefix(strings.TrimSpace(htmlMD), "# ") {
		t.Fatalf("HTML --format markdown unexpected:\n%s", htmlMD)
	}

	// 3. HTTP URL serving HTML.
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		_, _ = w.Write([]byte("<html><body><p>Hello from HTTP.</p></body></html>"))
	}))
	defer ts.Close()
	urlOut := runDocE2ECase(t, []string{"--model", "0.8b", "--from", "en", "--to", "ja", "--format", "markdown", ts.URL + "/doc"})
	if strings.TrimSpace(urlOut) == "" || strings.Contains(urlOut, "<p>") {
		t.Fatalf("URL markdown output unexpected:\n%s", urlOut)
	}

	// 4. PDF file defaults to Markdown output.
	pdfPath := filepath.Join(tmp, "note.pdf")
	if err := os.WriteFile(pdfPath, buildTestPDF("Hello PDF document."), 0o600); err != nil {
		t.Fatal(err)
	}
	pdfOut := runDocE2ECase(t, []string{"--model", "0.8b", "--from", "en", "--to", "ja", pdfPath})
	if strings.TrimSpace(pdfOut) == "" || strings.Contains(pdfOut, "%PDF") {
		t.Fatalf("PDF output unexpected:\n%s", pdfOut)
	}

	// 5. Plain TXT file.
	txtPath := filepath.Join(tmp, "note.txt")
	if err := os.WriteFile(txtPath, []byte("First paragraph.\n\nSecond paragraph."), 0o600); err != nil {
		t.Fatal(err)
	}
	txtOut := runDocE2ECase(t, []string{"--model", "0.8b", "--from", "en", "--to", "ja", txtPath})
	if !strings.Contains(txtOut, "\n\n") {
		t.Fatalf("TXT output lost paragraph break:\n%s", txtOut)
	}
}
