package tokenizer

import (
	"fmt"
	"math"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"syscall"
	"unicode/utf8"

	"github.com/sasasin/sokuyaku/internal/gguf"
)

func parseByteToken(tok string) (int, bool) {
	if len(tok) != 6 || !strings.HasPrefix(tok, "<0x") || tok[5] != '>' {
		return 0, false
	}
	v, err := strconv.ParseUint(tok[3:5], 16, 8)
	if err != nil {
		return 0, false
	}
	return int(v), true
}

func compareReversedBytes(a, b string) int {
	ia, ib := len(a)-1, len(b)-1
	for ia >= 0 && ib >= 0 {
		if a[ia] != b[ib] {
			if a[ia] < b[ib] {
				return -1
			}
			return 1
		}
		ia--
		ib--
	}
	switch {
	case ia < 0 && ib < 0:
		return 0
	case ia < 0:
		return -1
	default:
		return 1
	}
}

func prefixByteEnds(s string, dst []int) []int {
	dst = dst[:0]
	for i := 0; i < len(s); {
		_, sz := utf8.DecodeRuneInString(s[i:])
		i += sz
		dst = append(dst, i)
	}
	return dst
}

type sufEntry struct {
	score   float64
	tokenID int32
	id      int32
}

func addTokenSuffixes(entries map[string]sufEntry, tok string, score float64, tokenID int32) {
	entries[tok] = sufEntry{score: score, tokenID: tokenID}
	for i := 0; i < len(tok); {
		_, sz := utf8.DecodeRuneInString(tok[i:])
		i += sz
		if i >= len(tok) {
			continue
		}
		suf := tok[i:]
		if _, exists := entries[suf]; !exists {
			entries[suf] = sufEntry{score: math.NaN(), tokenID: -1}
		}
	}
}

func isByteToken(tok string, ttypes []int32, idx int) bool {
	if len(ttypes) > idx {
		return ttypes[idx] == tokenTypeByte
	}
	_, ok := parseByteToken(tok)
	return ok
}

func buildSuffixEntries(tokens []string, scores []float32, ttypes []int32, byteTokens *[256]int32) (map[string]sufEntry, error) {
	entries := make(map[string]sufEntry, len(tokens)*2)
	for i, tok := range tokens {
		id := int32(i)
		if isByteToken(tok, ttypes, i) {
			b, ok := parseByteToken(tok)
			if !ok {
				return nil, fmt.Errorf("invalid byte token %q at id %d", tok, id)
			}
			byteTokens[b] = id
			continue
		}
		addTokenSuffixes(entries, tok, float64(scores[i]), id)
	}
	addTokenSuffixes(entries, string(boundaryRune), 0, boundaryToken)
	for b := range 256 {
		if byteTokens[b] == 0 {
			return nil, fmt.Errorf("missing byte token <0x%02X>", b)
		}
	}
	return entries, nil
}

func buildAhoCorasickTable(entries map[string]sufEntry) (map[int64]int32, []tableRow) {
	suffixes := make([]string, 0, len(entries)+1)
	for s := range entries {
		suffixes = append(suffixes, s)
	}
	suffixes = append(suffixes, "")
	slices.SortFunc(suffixes, compareReversedBytes)

	toSuffixID := make(map[int64]int32, len(suffixes))
	matchEnds := make([][]int, len(suffixes))
	var ends []int
	numPieces := int32(0)

	for si, suf := range suffixes {
		if suf == "" {
			entries[""] = sufEntry{score: math.NaN(), tokenID: -1, id: numPieces}
			numPieces++
			continue
		}
		e := entries[suf]
		e.id = numPieces
		entries[suf] = e

		ends = prefixByteEnds(suf, ends)
		firstRune, _ := utf8.DecodeRuneInString(suf[:ends[0]])
		rest := suf[ends[0]:]
		pieceCode := (int64(firstRune) << 32) | int64(entries[rest].id)
		toSuffixID[pieceCode] = numPieces

		var hits []int
		for pLen := len(ends); pLen > 0; pLen-- {
			ep := ends[pLen-1]
			if _, ok := entries[suf[:ep]]; ok {
				hits = append(hits, pLen)
			}
		}
		matchEnds[si] = hits
		numPieces += int32(len(hits) + 1)
	}

	table := make([]tableRow, numPieces)
	idx := 0
	for si, suf := range suffixes {
		if suf != "" {
			ends = prefixByteEnds(suf, ends)
		}
		for _, pLen := range matchEnds[si] {
			piece := suf[:ends[pLen-1]]
			pe := entries[piece]
			qScore := invalidScore
			if !math.IsNaN(pe.score) && !math.IsInf(pe.score, 0) {
				qScore = int32(math.Round(pe.score * 1e4))
			}
			table[idx] = tableRow{
				pieceLen: int32(pLen),
				tokenID:  pe.tokenID,
				score:    qScore,
				pieceID:  pe.id,
			}
			idx++
		}
		table[idx] = tableRow{pieceLen: 1, tokenID: -1, score: unknownScore, pieceID: 0}
		idx++
	}
	return toSuffixID, table
}

// Build constructs a Tokenizer from raw vocabulary slices and segmentation settings.
func Build(tokens []string, scores []float32, tokenTypes []int32, cfg gguf.PLaMo3Config) (*Tokenizer, error) {
	if len(tokens) == 0 || len(scores) != len(tokens) {
		return nil, fmt.Errorf("invalid vocab slices: tokens=%d scores=%d", len(tokens), len(scores))
	}
	var byteTokens [256]int32
	var suffixTable []suffixSlot
	var suffixMask uint64
	var table []tableRow
	var mmapData []byte
	cachePath, hasCachePath := tokCachePath(tokCacheKey(tokens, scores, tokenTypes))
	var cacheHit bool
	if hasCachePath {
		byteTokens, suffixTable, suffixMask, table, mmapData, cacheHit = loadTokCache(cachePath)
	}
	if !cacheHit {
		entries, err := buildSuffixEntries(tokens, scores, tokenTypes, &byteTokens)
		if err != nil {
			return nil, err
		}
		var toSuffixID map[int64]int32
		toSuffixID, table = buildAhoCorasickTable(entries)
		suffixTable, suffixMask = buildSuffixHashTable(toSuffixID)
		if hasCachePath {
			saveTokCache(cachePath, byteTokens, suffixTable, table)
		}
	}
	breakSpaces := cfg.BreakSpaces
	if breakSpaces <= 0 {
		breakSpaces = 2
	}
	breakRepeated := cfg.BreakRepeated
	if breakRepeated <= 0 {
		breakRepeated = 4
	}
	tok := &Tokenizer{
		tokens:        tokens,
		tokenTypes:    tokenTypes,
		byteTokens:    byteTokens,
		suffixTable:   suffixTable,
		suffixMask:    suffixMask,
		table:         table,
		bosID:         cfg.BOSTokenID,
		eosID:         cfg.EOSTokenID,
		eotID:         cfg.EOTTokenID,
		eomID:         cfg.EOMTokenID,
		padID:         cfg.PadTokenID,
		unkID:         cfg.UnkTokenID,
		addBOS:        cfg.AddBOS,
		breakSpaces:   breakSpaces,
		breakRepeated: breakRepeated,
	}
	if mmapData != nil {
		runtime.AddCleanup(tok, func(mm []byte) {
			_ = syscall.Munmap(mm)
		}, mmapData)
	}
	return tok, nil
}

// LoadFromGGUF builds a PLaMo-3 Tokenizer from an opened GGUF file.
func LoadFromGGUF(gf *gguf.File) (*Tokenizer, error) {
	cfg, err := gguf.ExtractPLaMo3Config(gf)
	if err != nil {
		return nil, err
	}
	tokens, ok := gf.StringSlice("tokenizer.ggml.tokens")
	if !ok {
		return nil, fmt.Errorf("missing tokenizer.ggml.tokens")
	}
	scores, ok := gf.Float32Slice("tokenizer.ggml.scores")
	if !ok {
		return nil, fmt.Errorf("missing tokenizer.ggml.scores")
	}
	ttypes, _ := gf.Int32Slice("tokenizer.ggml.token_type")
	return Build(tokens, scores, ttypes, cfg)
}
