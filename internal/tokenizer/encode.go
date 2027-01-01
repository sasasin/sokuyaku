package tokenizer

import (
	"unicode"
	"unicode/utf8"
)

var plamoTagPrefix = []rune("<|plamo:")

func isTagWhitespace(r rune) bool {
	return (r >= 0x1C && r <= 0x1F) || unicode.IsSpace(r)
}

func hasRunePrefix(data []rune, pos int, prefix []rune) bool {
	if pos+len(prefix) > len(data) {
		return false
	}
	for i, p := range prefix {
		if data[pos+i] != p {
			return false
		}
	}
	return true
}

func markSpecialTagCuts(data []rune, cut []bool) {
	n := len(data)
	pLen := len(plamoTagPrefix)
	for i := 0; i+pLen <= n; {
		if !hasRunePrefix(data, i, plamoTagPrefix) {
			i++
			continue
		}
		j := i + pLen
		for j < n && j-(i+pLen) < 64 && data[j] != '|' && !isTagWhitespace(data[j]) {
			j++
		}
		if j+1 < n && data[j] == '|' && data[j+1] == '>' {
			cut[i] = true
			cut[j+2] = true
			i = j + 2
			continue
		}
		i++
	}
}

func markRepeatRunCuts(data []rune, cut []bool, breakSpaces, breakRepeated int) {
	n := len(data)
	for i := 0; i < n; {
		c := data[i]
		run := 1
		for i+run < n && data[i+run] == c && !cut[i+run] {
			run++
		}
		isRepeat := c != '\n' && run >= breakRepeated
		isSpace := c == ' ' && run >= breakSpaces
		if isRepeat || isSpace {
			cut[i] = true
			cut[i+run] = true
		}
		i += run
	}
}

type pathEntry struct {
	tokenLen  int32
	tokenID   int32
	numTokens int32
}

func (t *Tokenizer) appendByteFallback(dst []int32, r rune) []int32 {
	var buf [utf8.UTFMax]byte
	n := utf8.EncodeRune(buf[:], r)
	for i := range n {
		dst = append(dst, t.byteTokens[buf[i]])
	}
	return dst
}

func (t *Tokenizer) encodeSegment(data []rune, dst []int32) []int32 {
	n := len(data)
	if n == 0 {
		return dst
	}
	const inf int64 = 1 << 60
	scores := make([]int64, n+1)
	for i := range n {
		scores[i] = inf
	}
	path := make([]pathEntry, n+1)
	suffixID := int32(0)

	for i := n - 1; i >= 0; i-- {
		c := data[i]
		suffixID = t.nextSuffixID(suffixID, c)
		t.updateBestPath(suffixID, i, c, scores, path)
	}

	for pos := 0; pos < n; {
		pe := path[pos]
		if pe.tokenID >= 0 {
			dst = append(dst, pe.tokenID)
		} else {
			dst = t.appendByteFallback(dst, data[pos])
		}
		pos += int(pe.tokenLen)
	}
	return dst
}

func (t *Tokenizer) nextSuffixID(suffixID int32, c rune) int32 {
	next := int32(0)
	for p := int(suffixID); p < len(t.table); p++ {
		row := t.table[p]
		code := (int64(c) << 32) | int64(row.pieceID)
		if sid, ok := t.toSuffixID[code]; ok {
			next = sid
		} else {
			next = 0
		}
		if next > 0 || row.score == unknownScore {
			break
		}
	}
	return next
}

func (t *Tokenizer) updateBestPath(suffixID int32, i int, c rune, scores []int64, path []pathEntry) {
	for p := int(suffixID); p < len(t.table); p++ {
		row := t.table[p]
		if row.score > invalidScore {
			pLen := int(row.pieceLen)
			s := scores[i+pLen] - int64(row.score)
			if s < scores[i] {
				scores[i] = s
				nt := path[i+pLen].numTokens + 1
				if row.score == unknownScore {
					nt += int32(utf8.RuneLen(c) - 1)
				}
				path[i] = pathEntry{tokenLen: row.pieceLen, tokenID: row.tokenID, numTokens: nt}
			}
		}
		if row.score == unknownScore {
			break
		}
	}
}

// Encode tokenizes text using PLaMo-3 pre-segmentation and reverse Viterbi DP.
func (t *Tokenizer) Encode(text string, addBOS bool) []int32 {
	data := []rune(text)
	n := len(data)
	cut := make([]bool, n+1)
	markSpecialTagCuts(data, cut)
	markRepeatRunCuts(data, cut, t.breakSpaces, t.breakRepeated)

	var out []int32
	if addBOS {
		out = append(out, t.bosID)
	}
	segStart := 0
	for segEnd := 0; segEnd <= n; segEnd++ {
		isBoundary := segEnd < n && data[segEnd] == boundaryRune
		if segEnd == n || cut[segEnd] || isBoundary {
			if segStart < segEnd {
				out = t.encodeSegment(data[segStart:segEnd], out)
			}
			segStart = segEnd
			if isBoundary {
				segStart = segEnd + 1
			}
		}
	}
	return out
}
