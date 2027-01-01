package docconv

import (
	"context"
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"
	"time"

	"github.com/sasasin/sokuyaku/internal/profile"
)

const (
	// MaxInputBytes caps fetched URL / file / stdin payloads at 32 MiB.
	MaxInputBytes = 32 << 20
	fetchTimeout  = 30 * time.Second
)

// SourceKind distinguishes stdin, local file, and HTTP(S) URL inputs.
type SourceKind string

const (
	// KindStdin indicates input was read from standard input.
	KindStdin SourceKind = "stdin"
	// KindFile indicates input was read from a local filesystem path.
	KindFile SourceKind = "file"
	// KindURL indicates input was fetched over HTTP or HTTPS.
	KindURL SourceKind = "url"
)

// Source holds the loaded raw document bytes and detected format.
type Source struct {
	Kind        SourceKind
	Location    string
	ContentType string
	Bytes       []byte
	Format      Format
}

func isHTTPURL(s string) bool {
	return strings.HasPrefix(s, "http://") || strings.HasPrefix(s, "https://")
}

func readLimited(r io.Reader, limit int64) ([]byte, error) {
	data, err := io.ReadAll(io.LimitReader(r, limit+1))
	if err != nil {
		return nil, err
	}
	if int64(len(data)) > limit {
		return nil, fmt.Errorf("input exceeds maximum size (%d bytes)", limit)
	}
	return data, nil
}

func fetchURL(ctx context.Context, rawURL string) ([]byte, string, error) {
	cctx, cancel := context.WithTimeout(ctx, fetchTimeout)
	defer cancel()

	req, err := http.NewRequestWithContext(cctx, http.MethodGet, rawURL, nil)
	if err != nil {
		return nil, "", fmt.Errorf("invalid URL %q: %w", rawURL, err)
	}
	req.Header.Set("User-Agent", "sokuyaku/docconv")

	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return nil, "", fmt.Errorf("fetch %s: %w", rawURL, err)
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return nil, "", fmt.Errorf("fetch %s: HTTP %d", rawURL, resp.StatusCode)
	}
	data, err := readLimited(resp.Body, MaxInputBytes)
	if err != nil {
		return nil, "", fmt.Errorf("read %s: %w", rawURL, err)
	}
	return data, resp.Header.Get("Content-Type"), nil
}

// LoadSource loads input from stdin (when input is "" or "-"), HTTP(S) URL, or local file path,
// detects its format, and updates prof when non-nil.
func LoadSource(ctx context.Context, input string, stdin io.Reader, prof *profile.DocConvProfile) (*Source, error) {
	t0 := time.Now()
	trimmed := strings.TrimSpace(input)
	src := &Source{Location: trimmed}

	var err error
	switch {
	case trimmed == "" || trimmed == "-":
		src.Kind = KindStdin
		src.Location = "stdin"
		src.Bytes, err = readLimited(stdin, MaxInputBytes)
		if err != nil {
			return nil, fmt.Errorf("read stdin: %w", err)
		}
	case isHTTPURL(trimmed):
		src.Kind = KindURL
		src.Bytes, src.ContentType, err = fetchURL(ctx, trimmed)
		if err != nil {
			return nil, err
		}
	default:
		src.Kind = KindFile
		src.Bytes, err = os.ReadFile(trimmed)
		if err != nil {
			return nil, fmt.Errorf("read file %s: %w", trimmed, err)
		}
		if int64(len(src.Bytes)) > MaxInputBytes {
			return nil, fmt.Errorf("file %s exceeds maximum size (%d bytes)", trimmed, MaxInputBytes)
		}
	}

	if isUnsupportedInput(src.ContentType, src.Bytes) {
		return nil, ErrUnsupportedFormat
	}
	src.Format = DetectFormat(src.ContentType, src.Location, src.Bytes)
	if prof != nil {
		prof.Documents++
		prof.InputBytes += int64(len(src.Bytes))
		prof.FetchMS += float64(time.Since(t0).Microseconds()) / 1000.0
	}
	return src, nil
}
