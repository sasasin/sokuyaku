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
	"time"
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

func buildMultiPageTestPDF(pages []string) []byte {
	n := len(pages)
	fontObjID := 3 + 2*n
	kids := make([]string, n)
	objs := make([]string, 0, 3+2*n)
	objs = append(objs, "1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
	for i := range n {
		kids[i] = fmt.Sprintf("%d 0 R", 3+2*i)
	}
	objs = append(objs, fmt.Sprintf("2 0 obj\n<< /Type /Pages /Kids [%s] /Count %d >>\nendobj\n", strings.Join(kids, " "), n))
	for i, text := range pages {
		pageID := 3 + 2*i
		contentID := pageID + 1
		stream := fmt.Sprintf("BT\n/F1 12 Tf\n72 720 Td\n(%s) Tj\nET\n", text)
		objs = append(objs,
			fmt.Sprintf("%d 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents %d 0 R /Resources << /Font << /F1 %d 0 R >> >> >>\nendobj\n", pageID, contentID, fontObjID),
			fmt.Sprintf("%d 0 obj\n<< /Length %d >>\nstream\n%sendstream\nendobj\n", contentID, len(stream), stream),
		)
	}
	objs = append(objs, fmt.Sprintf("%d 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n", fontObjID))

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

func TestDocConvCLIBatchExactMatch08B(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping docconv CLI batch parity GPU test in -short mode")
	}
	tmp := t.TempDir()

	var txtParas []string
	for i := range 10 {
		txtParas = append(txtParas, fmt.Sprintf("Sensor %d reported a stable temperature reading during the test cycle.", i+1))
	}
	txtPath := filepath.Join(tmp, "batch.txt")
	if err := os.WriteFile(txtPath, []byte(strings.Join(txtParas, "\n\n")), 0o600); err != nil {
		t.Fatal(err)
	}

	mdPath := filepath.Join(tmp, "batch.md")
	mdIn := strings.Join([]string{
		"# Deployment Guide",
		"",
		"Start the local service with `sokuyaku serve` before opening the browser.",
		"",
		"Check the [architecture notes](https://example.com/arch) for memory limits.",
		"",
		"```sh",
		"echo keep-batch-code",
		"```",
		"",
		"![topology](https://example.com/topology.png)",
		"",
		"## Monitoring",
		"",
		"Inspect queue latency regularly when serving multiple translation requests.",
		"",
		"- Record peak batch size with `--profile`.",
		"- Verify that output remains deterministic across workers.",
		"- Rotate log files after every benchmark run.",
		"",
		"> Always keep the baseline single-batch measurement for comparison.",
		"",
		"Restart the daemon only after finishing active requests.",
		"",
		"Validate that every protected code block survives translation.",
		"",
		"Store model files in a fast local directory for shorter startup time.",
	}, "\n")
	if err := os.WriteFile(mdPath, []byte(mdIn), 0o600); err != nil {
		t.Fatal(err)
	}

	pdfPages := make([]string, 8)
	for i := range pdfPages {
		pdfPages[i] = fmt.Sprintf("Page %d explains how the translation engine processes independent document chunks safely.", i+1)
	}
	pdfPath := filepath.Join(tmp, "batch.pdf")
	if err := os.WriteFile(pdfPath, buildMultiPageTestPDF(pdfPages), 0o600); err != nil {
		t.Fatal(err)
	}

	cases := []struct {
		name string
		path string
		keep []string
	}{
		{name: "txt", path: txtPath},
		{name: "markdown", path: mdPath, keep: []string{"`sokuyaku serve`", "](https://example.com/arch)", "```sh\necho keep-batch-code\n```", "![topology](https://example.com/topology.png)", "`--profile`"}},
		{name: "pdf", path: pdfPath},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var want string
			for _, b := range []string{"1", "4", "8"} {
				t0 := time.Now()
				got := runDocE2ECase(t, []string{"--model", "0.8b", "--from", "en", "--to", "ja", "--max-tokens", "128", "--max-batch", b, "--profile", tc.path})
				elapsed := time.Since(t0)
				t.Logf("%s max-batch=%s wall=%s bytes=%d", tc.name, b, elapsed.Round(time.Millisecond), len(got))
				if strings.TrimSpace(got) == "" {
					t.Fatalf("%s max-batch=%s produced empty output", tc.name, b)
				}
				for _, k := range tc.keep {
					if !strings.Contains(got, k) {
						t.Fatalf("%s max-batch=%s missing protected span %q:\n%s", tc.name, b, k, got)
					}
				}
				if b == "1" {
					want = got
				} else if got != want {
					t.Fatalf("%s max-batch=%s output differs from max-batch=1:\n--- got ---\n%s\n--- want ---\n%s", tc.name, b, got, want)
				}
			}
		})
	}
}
