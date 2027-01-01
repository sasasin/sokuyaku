package docconv

import (
	"bytes"
	"context"
	"fmt"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/yuin/goldmark"
	"github.com/yuin/goldmark/ast"
	"github.com/yuin/goldmark/text"

	"github.com/sasasin/sokuyaku/internal/profile"
)

// TranslateFunc translates a single plain-text or placeholder-protected Markdown chunk.
type TranslateFunc func(ctx context.Context, chunk string) (string, error)

const maxChunkRunes = 2400

type placeholder struct {
	token string
	raw   string
}

func makePlaceholder(idx int) string {
	return fmt.Sprintf("{{SOKU_%d}}", idx)
}

func isImageOnlyParagraph(p *ast.Paragraph) bool {
	if p.ChildCount() == 0 {
		return false
	}
	for ch := p.FirstChild(); ch != nil; ch = ch.NextSibling() {
		switch ch.(type) {
		case *ast.Image:
			continue
		default:
			return false
		}
	}
	return true
}

func blockSourceRange(n ast.Node, src []byte) (start, end int, ok bool) {
	lines := n.Lines()
	if lines == nil || lines.Len() == 0 {
		return 0, 0, false
	}
	start = lines.At(0).Start
	end = lines.At(lines.Len() - 1).Stop
	if start < 0 || end > len(src) || start >= end {
		return 0, 0, false
	}
	return start, end, true
}

func renderInlineProtected(parent ast.Node, src []byte) (masked string, phs []placeholder) {
	var b strings.Builder
	addPH := func(raw string) {
		tok := makePlaceholder(len(phs))
		phs = append(phs, placeholder{token: tok, raw: raw})
		b.WriteString(tok)
	}
	var walk func(n ast.Node)
	walk = func(n ast.Node) {
		for ch := n.FirstChild(); ch != nil; ch = ch.NextSibling() {
			switch x := ch.(type) {
			case *ast.Text:
				b.Write(x.Segment.Value(src))
				if x.HardLineBreak() || x.SoftLineBreak() {
					b.WriteByte(' ')
				}
			case *ast.String:
				b.Write(x.Value)
			case *ast.CodeSpan:
				raw := extractCodeSpanRaw(x, src)
				addPH(raw)
			case *ast.Image:
				raw := extractImageRaw(x, src)
				addPH(raw)
			case *ast.Link:
				b.WriteByte('[')
				walk(x)
				dest := string(x.Destination)
				if len(x.Title) > 0 {
					addPH(fmt.Sprintf("](%s %q)", dest, string(x.Title)))
				} else {
					addPH(fmt.Sprintf("](%s)", dest))
				}
			case *ast.Emphasis:
				marker := strings.Repeat("*", x.Level)
				b.WriteString(marker)
				walk(x)
				b.WriteString(marker)
			case *ast.AutoLink:
				addPH(string(x.Label(src)))
			case *ast.RawHTML:
				var hb strings.Builder
				for i := range x.Segments.Len() {
					seg := x.Segments.At(i)
					hb.Write(seg.Value(src))
				}
				addPH(hb.String())
			default:
				walk(ch)
			}
		}
	}
	walk(parent)
	return strings.TrimSpace(b.String()), phs
}

func extractCodeSpanRaw(cs *ast.CodeSpan, src []byte) string {
	var inner strings.Builder
	for c := cs.FirstChild(); c != nil; c = c.NextSibling() {
		if t, ok := c.(*ast.Text); ok {
			inner.Write(t.Segment.Value(src))
		}
	}
	body := inner.String()
	ticks := "`"
	for strings.Contains(body, ticks) {
		ticks += "`"
	}
	if strings.HasPrefix(body, "`") || strings.HasSuffix(body, "`") {
		return ticks + " " + body + " " + ticks
	}
	return ticks + body + ticks
}

func extractImageRaw(img *ast.Image, src []byte) string {
	var alt strings.Builder
	for c := img.FirstChild(); c != nil; c = c.NextSibling() {
		if t, ok := c.(*ast.Text); ok {
			alt.Write(t.Segment.Value(src))
		}
	}
	dest := string(img.Destination)
	if len(img.Title) > 0 {
		return fmt.Sprintf("![%s](%s %q)", alt.String(), dest, string(img.Title))
	}
	return fmt.Sprintf("![%s](%s)", alt.String(), dest)
}

func restorePlaceholders(translated string, phs []placeholder) string {
	out := translated
	for _, p := range phs {
		if strings.Contains(out, p.token) {
			out = strings.ReplaceAll(out, p.token, p.raw)
		} else {
			// Guard against dropped protected spans (inline code / image / link URL).
			out = strings.TrimSpace(out) + " " + p.raw
		}
	}
	return out
}

// SplitChunks divides s into chunks of at most maxRunes runes along sentence or newline boundaries.
func SplitChunks(s string, maxRunes int) []string {
	if maxRunes <= 0 {
		maxRunes = maxChunkRunes
	}
	if utf8.RuneCountInString(s) <= maxRunes {
		return []string{s}
	}
	var chunks []string
	rem := s
	for utf8.RuneCountInString(rem) > maxRunes {
		runes := []rune(rem)
		limit := maxRunes
		cut := findChunkBoundary(runes, limit)
		part := strings.TrimSpace(string(runes[:cut]))
		if part != "" {
			chunks = append(chunks, part)
		}
		rem = strings.TrimSpace(string(runes[cut:]))
	}
	if rem != "" {
		chunks = append(chunks, rem)
	}
	return chunks
}

func findChunkBoundary(runes []rune, limit int) int {
	floor := limit / 2
	for i := limit; i >= floor; i-- {
		switch runes[i-1] {
		case '\n', '。', '！', '？':
			return i
		case '.', '!', '?':
			if i == len(runes) || runes[i] == ' ' || runes[i] == '\n' {
				return i
			}
		}
	}
	for i := limit; i >= floor; i-- {
		if runes[i-1] == ' ' || runes[i-1] == '\t' {
			return i
		}
	}
	return limit
}

func translateMaskedText(ctx context.Context, masked string, phs []placeholder, fn TranslateFunc, prof *profile.DocConvProfile) (string, error) {
	if strings.TrimSpace(masked) == "" {
		return masked, nil
	}
	chunks := SplitChunks(masked, maxChunkRunes)
	out := make([]string, 0, len(chunks))
	for _, ch := range chunks {
		tr, err := fn(ctx, ch)
		if err != nil {
			return "", err
		}
		out = append(out, strings.TrimSpace(tr))
		if prof != nil {
			prof.Chunks++
		}
	}
	return restorePlaceholders(strings.Join(out, " "), phs), nil
}

func translateHeading(ctx context.Context, h *ast.Heading, src []byte, fn TranslateFunc, prof *profile.DocConvProfile) (string, error) {
	masked, phs := renderInlineProtected(h, src)
	tr, err := translateMaskedText(ctx, masked, phs, fn, prof)
	if err != nil {
		return "", err
	}
	return strings.Repeat("#", h.Level) + " " + tr, nil
}

func translateList(ctx context.Context, list *ast.List, src []byte, indent string, fn TranslateFunc, prof *profile.DocConvProfile) (string, error) {
	var lines []string
	num := list.Start
	for item := list.FirstChild(); item != nil; item = item.NextSibling() {
		li, ok := item.(*ast.ListItem)
		if !ok {
			continue
		}
		marker := "- "
		if list.IsOrdered() {
			marker = fmt.Sprintf("%d. ", num)
			num++
		} else if list.Marker != 0 {
			marker = string(list.Marker) + " "
		}
		body, err := translateBlocks(ctx, li, src, indent+"  ", fn, prof)
		if err != nil {
			return "", err
		}
		lines = append(lines, indent+marker+strings.TrimPrefix(body, indent+"  "))
	}
	return strings.Join(lines, "\n"), nil
}

func translateBlockquote(ctx context.Context, bq *ast.Blockquote, src []byte, fn TranslateFunc, prof *profile.DocConvProfile) (string, error) {
	inner, err := translateBlocks(ctx, bq, src, "", fn, prof)
	if err != nil {
		return "", err
	}
	var out []string
	for _, line := range strings.Split(inner, "\n") {
		if strings.TrimSpace(line) == "" {
			out = append(out, ">")
		} else {
			out = append(out, "> "+line)
		}
	}
	return strings.Join(out, "\n"), nil
}

func extractVerbatimBlock(n ast.Node, src []byte) string {
	switch x := n.(type) {
	case *ast.FencedCodeBlock:
		start, end, ok := blockSourceRange(x, src)
		if !ok {
			lang := string(x.Language(src))
			return "```" + lang + "\n```"
		}
		// Walk backward to the opening fence line so language tag and fences stay verbatim.
		fenceStart := start
		if fenceStart > 0 {
			fenceStart = bytes.LastIndexByte(src[:fenceStart-1], '\n') + 1
		}
		fenceEnd := end
		if fenceEnd < len(src) {
			if nl := bytes.IndexByte(src[fenceEnd:], '\n'); nl >= 0 {
				fenceEnd += nl
			} else {
				fenceEnd = len(src)
			}
		}
		return strings.TrimRight(string(src[fenceStart:fenceEnd]), "\n")
	case *ast.CodeBlock:
		start, end, ok := blockSourceRange(x, src)
		if !ok {
			return ""
		}
		return strings.TrimRight(string(src[start:end]), "\n")
	case *ast.HTMLBlock:
		start, end, ok := blockSourceRange(x, src)
		if !ok {
			return ""
		}
		return strings.TrimRight(string(src[start:end]), "\n")
	case *ast.ThematicBreak:
		return "---"
	default:
		return ""
	}
}

func translateParagraph(ctx context.Context, x *ast.Paragraph, src []byte, fn TranslateFunc, prof *profile.DocConvProfile) (string, error) {
	if isImageOnlyParagraph(x) {
		var imgs []string
		for c := x.FirstChild(); c != nil; c = c.NextSibling() {
			if img, ok := c.(*ast.Image); ok {
				imgs = append(imgs, extractImageRaw(img, src))
			}
		}
		return strings.Join(imgs, "\n"), nil
	}
	masked, phs := renderInlineProtected(x, src)
	return translateMaskedText(ctx, masked, phs, fn, prof)
}

func translateBlocks(ctx context.Context, parent ast.Node, src []byte, indent string, fn TranslateFunc, prof *profile.DocConvProfile) (string, error) {
	var parts []string
	for node := parent.FirstChild(); node != nil; node = node.NextSibling() {
		switch x := node.(type) {
		case *ast.Heading:
			s, err := translateHeading(ctx, x, src, fn, prof)
			if err != nil {
				return "", err
			}
			parts = append(parts, s)
		case *ast.Paragraph:
			s, err := translateParagraph(ctx, x, src, fn, prof)
			if err != nil {
				return "", err
			}
			parts = append(parts, s)
		case *ast.TextBlock:
			masked, phs := renderInlineProtected(x, src)
			tr, err := translateMaskedText(ctx, masked, phs, fn, prof)
			if err != nil {
				return "", err
			}
			parts = append(parts, tr)
		case *ast.FencedCodeBlock, *ast.CodeBlock, *ast.HTMLBlock, *ast.ThematicBreak:
			parts = append(parts, extractVerbatimBlock(node, src))
		case *ast.List:
			s, err := translateList(ctx, x, src, indent, fn, prof)
			if err != nil {
				return "", err
			}
			parts = append(parts, s)
		case *ast.Blockquote:
			s, err := translateBlockquote(ctx, x, src, fn, prof)
			if err != nil {
				return "", err
			}
			parts = append(parts, s)
		}
	}
	return strings.Join(parts, "\n\n"), nil
}

func parseMarkdown(md string, prof *profile.DocConvProfile) ([]byte, ast.Node) {
	src := []byte(md)
	tParse := time.Now()
	doc := goldmark.New().Parser().Parse(text.NewReader(src))
	if prof != nil {
		prof.ASTParseMS += float64(time.Since(tParse).Microseconds()) / 1000.0
	}
	return src, doc
}

func renderMarkdown(ctx context.Context, doc ast.Node, src []byte, fn TranslateFunc, prof *profile.DocConvProfile) (string, error) {
	out, err := translateBlocks(ctx, doc, src, "", fn, prof)
	if err != nil {
		return "", err
	}
	tRender := time.Now()
	if out != "" && !strings.HasSuffix(out, "\n") {
		out += "\n"
	}
	if prof != nil {
		prof.RenderMS += float64(time.Since(tRender).Microseconds()) / 1000.0
		prof.OutputBytes += int64(len(out))
	}
	return out, nil
}

// TranslateMarkdown parses md with goldmark's AST, preserves code blocks, images, inline code,
// and link destinations verbatim, splits oversized paragraphs into chunks, and translates prose via fn.
func TranslateMarkdown(ctx context.Context, md string, fn TranslateFunc, prof *profile.DocConvProfile) (string, error) {
	src, doc := parseMarkdown(md, prof)
	return renderMarkdown(ctx, doc, src, fn, prof)
}
