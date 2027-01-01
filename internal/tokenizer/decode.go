package tokenizer

import (
	"strings"
	"unicode/utf8"
)

// DecodeToken returns the raw byte piece for token id and whether it is a special/control token.
func (t *Tokenizer) DecodeToken(id int32) ([]byte, bool) {
	if id < 0 || int(id) >= len(t.tokens) {
		return nil, false
	}
	tok := t.tokens[id]
	isSpecial := t.IsSpecial(id)
	isByte := len(t.tokenTypes) > int(id) && t.tokenTypes[id] == tokenTypeByte
	if isByte {
		if b, ok := parseByteToken(tok); ok {
			return []byte{byte(b)}, false
		}
	}
	return []byte(tok), isSpecial
}

// Decode converts a token ID slice back to UTF-8 text.
func (t *Tokenizer) Decode(ids []int32, skipSpecial bool) string {
	var b strings.Builder
	for _, id := range ids {
		piece, isSpecial := t.DecodeToken(id)
		if skipSpecial && isSpecial {
			continue
		}
		b.Write(piece)
	}
	return b.String()
}

// StreamDecoder buffers partial UTF-8 byte sequences produced by byte-fallback tokens.
type StreamDecoder struct {
	tok         *Tokenizer
	skipSpecial bool
	pending     []byte
}

// NewStreamDecoder creates a streaming token-to-UTF-8 decoder.
func (t *Tokenizer) NewStreamDecoder(skipSpecial bool) *StreamDecoder {
	return &StreamDecoder{tok: t, skipSpecial: skipSpecial}
}

// Push appends token id and returns any newly completed valid UTF-8 prefix.
func (d *StreamDecoder) Push(id int32) string {
	piece, isSpecial := d.tok.DecodeToken(id)
	if d.skipSpecial && isSpecial {
		return ""
	}
	if len(piece) == 0 {
		return ""
	}
	d.pending = append(d.pending, piece...)
	return d.drainComplete()
}

func (d *StreamDecoder) drainComplete() string {
	if utf8.Valid(d.pending) {
		out := string(d.pending)
		d.pending = d.pending[:0]
		return out
	}
	validEnd := 0
	for validEnd < len(d.pending) {
		r, sz := utf8.DecodeRune(d.pending[validEnd:])
		if r == utf8.RuneError && sz == 1 {
			if !utf8.FullRune(d.pending[validEnd:]) {
				break
			}
		}
		validEnd += sz
	}
	if validEnd == 0 {
		return ""
	}
	out := string(d.pending[:validEnd])
	copy(d.pending, d.pending[validEnd:])
	d.pending = d.pending[:len(d.pending)-validEnd]
	return out
}

// Flush emits any remaining buffered bytes (replacing incomplete trailing bytes if needed).
func (d *StreamDecoder) Flush() string {
	if len(d.pending) == 0 {
		return ""
	}
	out := string(d.pending)
	d.pending = d.pending[:0]
	return out
}
