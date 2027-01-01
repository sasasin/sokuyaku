package pfml3

import (
	"fmt"
	"strings"
)

// SupportedLanguages lists all 53 language codes supported by PLaMo 3 Translate plus ja-easy.
var SupportedLanguages = map[string]bool{
	"ja": true, "ja-easy": true, "en": true, "zh-hans": true, "zh-hant": true,
	"ko": true, "ar": true, "az": true, "be": true, "bg": true, "bn": true,
	"ca": true, "ceb": true, "de": true, "es": true, "et": true, "eu": true,
	"fa": true, "fr": true, "gu": true, "he": true, "hi": true, "hr": true,
	"hu": true, "hy": true, "id": true, "it": true, "jv": true, "ka": true,
	"kk": true, "km": true, "lt": true, "lv": true, "ml": true, "mr": true,
	"ms": true, "my": true, "ne": true, "nl": true, "pa": true, "pl": true,
	"ru": true, "si": true, "sk": true, "sl": true, "sr": true, "sw": true,
	"ta": true, "te": true, "th": true, "tl": true, "ur": true, "uz": true,
	"vi": true,
}

// NormalizeLang lowercases and converts underscores to hyphens.
func NormalizeLang(code string) string {
	return strings.ReplaceAll(strings.ToLower(strings.TrimSpace(code)), "_", "-")
}

// ValidateLang verifies that code is a supported lowercase PLaMo 3 Translate language tag.
func ValidateLang(code, field string) (string, error) {
	norm := NormalizeLang(code)
	if !SupportedLanguages[norm] {
		return "", fmt.Errorf("unsupported %s %q", field, code)
	}
	return norm, nil
}
