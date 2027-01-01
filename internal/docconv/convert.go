package docconv

import (
	"bytes"
	"context"
	"fmt"
	"strings"
	"time"

	htmltomarkdown "github.com/JohannesKaufmann/html-to-markdown/v2"
	"github.com/dslipak/pdf"
	"github.com/yuin/goldmark"

	"github.com/sasasin/sokuyaku/internal/profile"
)

// ResolveOutputFormat selects the output format based on input format and --format flag.
// PDF defaults to Markdown even when requested is "same" or empty.
func ResolveOutputFormat(inFmt Format, requested string) (Format, error) {
	req := strings.ToLower(strings.TrimSpace(requested))
	switch req {
	case "", "same":
		if inFmt == FormatPDF {
			return FormatMarkdown, nil
		}
		return inFmt, nil
	case "markdown", "md":
		return FormatMarkdown, nil
	default:
		return "", fmt.Errorf("不正な --format 値: %q（same または markdown を指定してください）", requested)
	}
}

func pdfBytesToMarkdown(data []byte) (string, error) {
	r, err := pdf.NewReader(bytes.NewReader(data), int64(len(data)))
	if err != nil {
		return "", fmt.Errorf("open PDF: %w", err)
	}
	numPages := r.NumPage()
	if numPages <= 0 {
		return "", nil
	}
	var pages []string
	for p := 1; p <= numPages; p++ {
		page := r.Page(p)
		if page.V.IsNull() {
			continue
		}
		txt, err := page.GetPlainText(nil)
		if err != nil {
			return "", fmt.Errorf("extract PDF page %d: %w", p, err)
		}
		body := normalizePDFText(txt)
		if body == "" {
			continue
		}
		if numPages > 1 {
			pages = append(pages, fmt.Sprintf("## Page %d\n\n%s", p, body))
		} else {
			pages = append(pages, body)
		}
	}
	return strings.Join(pages, "\n\n"), nil
}

func normalizePDFText(raw string) string {
	lines := strings.Split(strings.ReplaceAll(raw, "\r\n", "\n"), "\n")
	var paras []string
	var cur []string
	flush := func() {
		if len(cur) == 0 {
			return
		}
		paras = append(paras, strings.Join(cur, " "))
		cur = cur[:0]
	}
	for _, line := range lines {
		tr := strings.TrimSpace(line)
		if tr == "" {
			flush()
			continue
		}
		cur = append(cur, tr)
	}
	flush()
	return strings.Join(paras, "\n\n")
}

// ToMarkdown converts src into an intermediate Markdown representation.
func ToMarkdown(src *Source, prof *profile.DocConvProfile) (string, error) {
	t0 := time.Now()
	var out string
	var err error
	switch src.Format {
	case FormatMarkdown, FormatText:
		out = string(src.Bytes)
	case FormatHTML:
		out, err = htmltomarkdown.ConvertString(string(src.Bytes))
		if err != nil {
			return "", fmt.Errorf("convert HTML to Markdown: %w", err)
		}
	case FormatPDF:
		out, err = pdfBytesToMarkdown(src.Bytes)
		if err != nil {
			return "", err
		}
	default:
		return "", fmt.Errorf("unsupported input format: %q", src.Format)
	}
	if prof != nil {
		prof.ConvertMS += float64(time.Since(t0).Microseconds()) / 1000.0
	}
	return out, nil
}

// FromMarkdown renders translated Markdown into outFmt.
func FromMarkdown(md string, outFmt Format, prof *profile.DocConvProfile) (string, error) {
	t0 := time.Now()
	var out string
	switch outFmt {
	case FormatMarkdown, FormatText:
		out = md
	case FormatHTML:
		var buf bytes.Buffer
		if err := goldmark.Convert([]byte(md), &buf); err != nil {
			return "", fmt.Errorf("render HTML from Markdown: %w", err)
		}
		out = "<!DOCTYPE html>\n<html>\n<head><meta charset=\"utf-8\"></head>\n<body>\n" + buf.String() + "</body>\n</html>\n"
	default:
		return "", fmt.Errorf("unsupported output format: %q", outFmt)
	}
	if prof != nil {
		prof.RenderMS += float64(time.Since(t0).Microseconds()) / 1000.0
		prof.OutputBytes = int64(len(out))
	}
	return out, nil
}

func translatePlainText(ctx context.Context, text string, fn TranslateFunc, prof *profile.DocConvProfile) (string, error) {
	norm := strings.ReplaceAll(text, "\r\n", "\n")
	rawParas := strings.Split(norm, "\n\n")
	outParas := make([]string, 0, len(rawParas))
	for _, p := range rawParas {
		tr := strings.TrimSpace(p)
		if tr == "" {
			continue
		}
		chunks := SplitChunks(tr, maxChunkRunes)
		parts := make([]string, 0, len(chunks))
		for _, ch := range chunks {
			res, err := fn(ctx, ch)
			if err != nil {
				return "", err
			}
			parts = append(parts, strings.TrimSpace(res))
			if prof != nil {
				prof.Chunks++
			}
		}
		outParas = append(outParas, strings.Join(parts, " "))
	}
	out := strings.Join(outParas, "\n\n")
	if out != "" {
		out += "\n"
	}
	if prof != nil {
		prof.OutputBytes = int64(len(out))
	}
	return out, nil
}

// TranslateDocument converts src to Markdown, translates it while protecting code/images/inline code
// (or paragraph-chunked plain text for FormatText), and renders the requested output format.
func TranslateDocument(ctx context.Context, src *Source, outFormat string, fn TranslateFunc, prof *profile.DocConvProfile) (string, Format, error) {
	outFmt, err := ResolveOutputFormat(src.Format, outFormat)
	if err != nil {
		return "", "", err
	}
	if src.Format == FormatText && outFmt == FormatText {
		out, err := translatePlainText(ctx, string(src.Bytes), fn, prof)
		return out, outFmt, err
	}
	md, err := ToMarkdown(src, prof)
	if err != nil {
		return "", "", err
	}
	trMD, err := TranslateMarkdown(ctx, md, fn, prof)
	if err != nil {
		return "", "", err
	}
	out, err := FromMarkdown(trMD, outFmt, prof)
	return out, outFmt, err
}
