package docconv

import (
	"bytes"
	"context"
	"fmt"
	"strings"
	"time"

	htmltomarkdown "github.com/JohannesKaufmann/html-to-markdown/v2"
	"github.com/yuin/goldmark"

	"github.com/sasasin/sokuyaku/internal/profile"
)

// ResolveOutputFormat selects the output format based on input format and --format flag.
func ResolveOutputFormat(inFmt Format, requested string) (Format, error) {
	req := strings.ToLower(strings.TrimSpace(requested))
	switch req {
	case "", "same":
		return inFmt, nil
	case "markdown", "md":
		return FormatMarkdown, nil
	default:
		return "", fmt.Errorf("不正な --format 値: %q（same または markdown を指定してください）", requested)
	}
}

// ToMarkdown converts src into an intermediate Markdown representation.
func ToMarkdown(src *Source, prof *profile.DocConvProfile) (string, error) {
	if isUnsupportedInput(src.ContentType, src.Bytes) {
		return "", ErrUnsupportedFormat
	}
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
	plan, err := PrepareDocument(src, outFormat, prof)
	if err != nil {
		return "", "", err
	}
	out, err := plan.Translate(ctx, 1, fn, prof)
	return out, plan.outFmt, err
}
