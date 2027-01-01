package pfml3

import (
	"fmt"
	"strings"
)

const (
	// Tag marks the start of a PFML3 element.
	Tag = "<|plamo:tag|>"
	// Msg marks the start of an element body.
	Msg = "<|plamo:msg|>"
	// Key marks an attribute name.
	Key = "<|plamo:key|>"
	// Val marks an attribute value.
	Val = "<|plamo:val|>"
	// Index marks a glossary source term.
	Index = "<|plamo:index|>"
	// Item marks a glossary target term.
	Item = "<|plamo:item|>"
	// BOS marks the beginning of sequence token.
	BOS = "<|plamo:bos|>"

	reservedPrefix = "<|plamo:"
)

// StopTokens lists the canonical stop strings emitted by PLaMo 3 Translate.
var StopTokens = []string{Tag, BOS}

// GlossaryEntry maps one source term to its preferred translation.
type GlossaryEntry struct {
	Source string
	Target string
}

// HistoryTurn holds a previous source/translation pair.
type HistoryTurn struct {
	Source string
	Target string
}

// Request describes a translation prompt to format in PFML3.
type Request struct {
	Text       string
	SourceLang string // empty or "auto" enables native 53-language auto-detection
	TargetLang string // defaults to "ja" when empty
	Form       string // "", "plain", or "polite" (Japanese target only)
	Context    string
	Glossary   []GlossaryEntry
	History    []HistoryTurn
}

func checkUserText(value, field string) error {
	if strings.TrimSpace(value) == "" {
		return fmt.Errorf("%s must not be empty", field)
	}
	if strings.Contains(value, reservedPrefix) {
		return fmt.Errorf("%s must not contain reserved PFML3 token prefix %q", field, reservedPrefix)
	}
	return nil
}

func validateRequestLangAndForm(req Request) (src, tgt, form string, err error) {
	if err := checkUserText(req.Text, "text"); err != nil {
		return "", "", "", err
	}
	rawTgt := req.TargetLang
	if strings.TrimSpace(rawTgt) == "" {
		rawTgt = "ja"
	}
	if tgt, err = ValidateLang(rawTgt, "target_lang"); err != nil {
		return "", "", "", err
	}
	rawSrc := NormalizeLang(req.SourceLang)
	if rawSrc != "" && rawSrc != "auto" {
		if src, err = ValidateLang(rawSrc, "source_lang"); err != nil {
			return "", "", "", err
		}
	}
	form = strings.ToLower(strings.TrimSpace(req.Form))
	if form != "" {
		if form != "plain" && form != "polite" {
			return "", "", "", fmt.Errorf("invalid form %q (want plain or polite)", req.Form)
		}
		if tgt != "ja" && tgt != "ja-easy" {
			return "", "", "", fmt.Errorf("form requires target_lang ja or ja-easy (got %q)", tgt)
		}
	}
	return src, tgt, form, nil
}

func writeOptionalSections(b *strings.Builder, req Request, src, tgt string) error {
	if strings.TrimSpace(req.Context) != "" {
		if err := checkUserText(req.Context, "context"); err != nil {
			return err
		}
		b.WriteString(Tag + "context" + Msg)
		b.WriteString(req.Context)
	}
	for i, turn := range req.History {
		if err := checkUserText(turn.Source, fmt.Sprintf("history[%d].source", i)); err != nil {
			return err
		}
		if err := checkUserText(turn.Target, fmt.Sprintf("history[%d].target", i)); err != nil {
			return err
		}
		b.WriteString(Tag + "input")
		if src != "" {
			b.WriteString(Key + "lang" + Val + src)
		}
		b.WriteString(Msg + turn.Source + Tag + "output" + Key + "lang" + Val + tgt + Msg + turn.Target)
	}
	if len(req.Glossary) > 0 {
		b.WriteString(Tag + "glossary")
		for i, g := range req.Glossary {
			if err := checkUserText(g.Source, fmt.Sprintf("glossary[%d].source", i)); err != nil {
				return err
			}
			if err := checkUserText(g.Target, fmt.Sprintf("glossary[%d].target", i)); err != nil {
				return err
			}
			b.WriteString(Index + g.Source + Item + g.Target)
		}
	}
	return nil
}

// BuildPrompt renders a raw PFML3 translation prompt without leading BOS token.
func BuildPrompt(req Request) (string, error) {
	src, tgt, form, err := validateRequestLangAndForm(req)
	if err != nil {
		return "", err
	}
	var b strings.Builder
	b.WriteString(Tag + "dataset" + Msg + "translation")
	if err := writeOptionalSections(&b, req, src, tgt); err != nil {
		return "", err
	}
	b.WriteString(Tag + "input")
	if src != "" {
		b.WriteString(Key + "lang" + Val + src)
	}
	b.WriteString(Msg + req.Text + Tag + "output" + Key + "lang" + Val + tgt)
	if form != "" {
		b.WriteString(Key + "form" + Val + form)
	}
	b.WriteString(Msg)
	return b.String(), nil
}

// CleanOutput truncates s at the first PFML3 stop marker and trims surrounding whitespace.
func CleanOutput(s string) string {
	out := s
	for _, m := range StopTokens {
		if idx := strings.Index(out, m); idx >= 0 {
			out = out[:idx]
		}
	}
	return strings.TrimSpace(out)
}
