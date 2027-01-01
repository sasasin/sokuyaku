package docconv

import (
	"bytes"
	"errors"
	"net/http"
	"path"
	"strings"
	"unicode/utf8"
)

// Format identifies a supported document format.
type Format string

const (
	// FormatText represents plain UTF-8 text.
	FormatText Format = "text"
	// FormatMarkdown represents Markdown text.
	FormatMarkdown Format = "markdown"
	// FormatHTML represents HTML or XHTML markup.
	FormatHTML Format = "html"
)

// ErrUnsupportedFormat is returned when input is binary or not a supported text format.
var ErrUnsupportedFormat = errors.New("未対応の形式です（対応形式: HTML / Markdown / テキスト）")

func normalizeMediaType(contentType string) string {
	ct := strings.ToLower(strings.TrimSpace(contentType))
	if semi := strings.IndexByte(ct, ';'); semi >= 0 {
		ct = strings.TrimSpace(ct[:semi])
	}
	return ct
}

func hasBinaryByte(b []byte) bool {
	for _, c := range b {
		if c < 0x20 && c != '\t' && c != '\n' && c != '\r' && c != '\f' {
			return true
		}
	}
	return false
}

func isUnsupportedInput(contentType string, body []byte) bool {
	ct := normalizeMediaType(contentType)
	if ct != "" && !strings.HasPrefix(ct, "text/") && ct != "application/xhtml+xml" && ct != "application/octet-stream" {
		return true
	}
	if len(body) == 0 {
		return false
	}
	if hasBinaryByte(body) || !utf8.Valid(body) {
		return true
	}
	sniffed := normalizeMediaType(http.DetectContentType(body))
	return sniffed == "application/pdf" || sniffed == "application/postscript"
}

func detectByContentType(contentType string) Format {
	switch normalizeMediaType(contentType) {
	case "text/html", "application/xhtml+xml":
		return FormatHTML
	case "text/markdown", "text/x-markdown":
		return FormatMarkdown
	case "text/plain":
		return FormatText
	default:
		return ""
	}
}

func detectByExtension(pathOrURL string) Format {
	clean := pathOrURL
	if q := strings.IndexAny(clean, "?#"); q >= 0 {
		clean = clean[:q]
	}
	switch strings.ToLower(path.Ext(clean)) {
	case ".html", ".htm", ".xhtml":
		return FormatHTML
	case ".md", ".markdown":
		return FormatMarkdown
	case ".txt":
		return FormatText
	default:
		return ""
	}
}

func detectByBody(head []byte) Format {
	sample := head
	if len(sample) > 4096 {
		sample = sample[:4096]
	}
	lower := strings.ToLower(string(bytes.TrimSpace(sample)))
	if strings.HasPrefix(lower, "<!doctype html") ||
		strings.HasPrefix(lower, "<html") ||
		strings.Contains(lower, "<body") ||
		strings.Contains(lower, "<div") ||
		strings.Contains(lower, "<p>") {
		return FormatHTML
	}
	for _, line := range strings.Split(string(sample), "\n") {
		tr := strings.TrimSpace(line)
		if strings.HasPrefix(tr, "# ") || strings.HasPrefix(tr, "## ") || strings.HasPrefix(tr, "```") {
			return FormatMarkdown
		}
	}
	return FormatText
}

// DetectFormat determines document format from HTTP Content-Type,
// path/URL extension, and body content sniffing.
func DetectFormat(contentType, pathOrURL string, head []byte) Format {
	if f := detectByContentType(contentType); f != "" && f != FormatText {
		return f
	}
	if f := detectByExtension(pathOrURL); f != "" {
		return f
	}
	if detectByContentType(contentType) == FormatText {
		// Still allow Markdown sniffing when served as text/plain (e.g. raw GitHub files).
		if f := detectByBody(head); f == FormatMarkdown {
			return FormatMarkdown
		}
		return FormatText
	}
	return detectByBody(head)
}
