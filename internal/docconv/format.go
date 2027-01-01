package docconv

import (
	"bytes"
	"path"
	"strings"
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
	// FormatPDF represents a PDF binary document.
	FormatPDF Format = "pdf"
)

func detectByContentType(contentType string) Format {
	ct := strings.ToLower(strings.TrimSpace(contentType))
	if semi := strings.IndexByte(ct, ';'); semi >= 0 {
		ct = strings.TrimSpace(ct[:semi])
	}
	switch ct {
	case "application/pdf":
		return FormatPDF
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
	case ".pdf":
		return FormatPDF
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

// DetectFormat determines document format from PDF magic bytes, HTTP Content-Type,
// path/URL extension, and body content sniffing.
func DetectFormat(contentType, pathOrURL string, head []byte) Format {
	if bytes.HasPrefix(head, []byte("%PDF-")) {
		return FormatPDF
	}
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
