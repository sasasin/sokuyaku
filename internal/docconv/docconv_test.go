package docconv

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/sasasin/sokuyaku/internal/profile"
)

func TestDetectFormat(t *testing.T) {
	cases := []struct {
		name string
		ct   string
		path string
		body string
		want Format
	}{
		{"html content type", "text/html; charset=utf-8", "https://example.com/", "", FormatHTML},
		{"html extension", "", "page.HTML?v=1", "hello", FormatHTML},
		{"html sniff", "", "", "<!DOCTYPE html><html><body>hi</body></html>", FormatHTML},
		{"md extension", "", "docs/README.md", "plain text", FormatMarkdown},
		{"md sniff over text/plain", "text/plain", "https://raw.example/file", "# Title\n\nBody", FormatMarkdown},
		{"plain text", "text/plain", "note.txt", "Just a sentence.", FormatText},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := DetectFormat(tc.ct, tc.path, []byte(tc.body)); got != tc.want {
				t.Fatalf("DetectFormat(%q, %q) = %q, want %q", tc.ct, tc.path, got, tc.want)
			}
		})
	}
}

func TestLoadSourceAllKinds(t *testing.T) {
	var prof profile.DocConvProfile

	// Stdin
	sIn, err := LoadSource(context.Background(), "", strings.NewReader("# Hello\n"), &prof)
	if err != nil || sIn.Kind != KindStdin || sIn.Format != FormatMarkdown {
		t.Fatalf("stdin source = (%+v, %v)", sIn, err)
	}

	// Local file
	fPath := filepath.Join(t.TempDir(), "sample.html")
	if err := os.WriteFile(fPath, []byte("<p>Hello</p>"), 0o600); err != nil {
		t.Fatal(err)
	}
	sFile, err := LoadSource(context.Background(), fPath, nil, &prof)
	if err != nil || sFile.Kind != KindFile || sFile.Format != FormatHTML {
		t.Fatalf("file source = (%+v, %v)", sFile, err)
	}

	// HTTP URL
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		_, _ = w.Write([]byte("<html><body><h1>Title</h1></body></html>"))
	}))
	defer ts.Close()
	sURL, err := LoadSource(context.Background(), ts.URL+"/page", nil, &prof)
	if err != nil || sURL.Kind != KindURL || sURL.Format != FormatHTML {
		t.Fatalf("url source = (%+v, %v)", sURL, err)
	}

	// HTTP 404 error
	ts404 := httptest.NewServer(http.NotFoundHandler())
	defer ts404.Close()
	if _, err := LoadSource(context.Background(), ts404.URL, nil, nil); err == nil {
		t.Fatal("expected HTTP 404 error")
	}

	if prof.Documents != 3 || prof.InputBytes == 0 {
		t.Fatalf("unexpected DocConvProfile: %+v", prof)
	}
}

func TestLoadSourceRejectsUnsupportedFormat(t *testing.T) {
	tmp := t.TempDir()

	writeFile := func(name string, data []byte) string {
		p := filepath.Join(tmp, name)
		if err := os.WriteFile(p, data, 0o600); err != nil {
			t.Fatal(err)
		}
		return p
	}

	tiffFile := writeFile("scan.tiff", []byte("II*\x00\x08\x00\x00\x00"))
	docxFile := writeFile("doc.docx", []byte("PK\x03\x04\x14\x00\x00\x00"))
	mp4File := writeFile("clip.mp4", []byte("\x00\x00\x00\x18ftypisom"))
	pngFile := writeFile("img.png", []byte("\x89PNG\r\n\x1a\n"))
	pdfFile := writeFile("sample.bin", []byte("%PDF-1.7\n..."))

	tsPDF := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/pdf; charset=binary")
		_, _ = w.Write([]byte("raw bytes"))
	}))
	defer tsPDF.Close()

	tsPNG := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "image/png")
		_, _ = w.Write([]byte("\x89PNG\r\n\x1a\n"))
	}))
	defer tsPNG.Close()

	rejectCases := []struct {
		name  string
		input string
		stdin string
	}{
		{name: "binary tiff", input: tiffFile},
		{name: "binary docx/zip", input: docxFile},
		{name: "binary mp4", input: mp4File},
		{name: "binary png", input: pngFile},
		{name: "ascii non-text stream file", input: pdfFile},
		{name: "ascii non-text stream stdin", input: "", stdin: "%PDF-1.7\n..."},
		{name: "http url application/pdf", input: tsPDF.URL + "/doc"},
		{name: "http url image/png", input: tsPNG.URL + "/img"},
	}
	for _, tc := range rejectCases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := LoadSource(context.Background(), tc.input, strings.NewReader(tc.stdin), nil)
			if !errors.Is(err, ErrUnsupportedFormat) {
				t.Fatalf("LoadSource(%q) err = %v, want ErrUnsupportedFormat", tc.input, err)
			}
		})
	}

	// Ensure valid UTF-8 prose that triggers http.DetectContentType image/audio heuristics is accepted.
	acceptCases := []string{
		"BM25 is a ranking function.",
		"ID3 tags describe audio metadata.",
		"GIF89a is an image format.",
	}
	for _, body := range acceptCases {
		t.Run("accept_"+body[:4], func(t *testing.T) {
			src, err := LoadSource(context.Background(), "", strings.NewReader(body), nil)
			if err != nil {
				t.Fatalf("LoadSource(%q) unexpected err = %v", body, err)
			}
			if src.Format != FormatText {
				t.Fatalf("LoadSource(%q) format = %q, want %q", body, src.Format, FormatText)
			}
		})
	}
}
