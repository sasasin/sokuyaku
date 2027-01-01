package docconv

import (
	"context"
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
		{"pdf magic overrides ext", "text/plain", "a.txt", "%PDF-1.7\n...", FormatPDF},
		{"pdf content type", "application/pdf; charset=binary", "https://example.com/doc", "", FormatPDF},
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
