package tokenizer

import (
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"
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

func addTokenSuffixes(suffixToScore map[string]float64, tok string, score float64) {
	suffixToScore[tok] = score
	for i := 0; i < len(tok); {
		_, sz := utf8.DecodeRuneInString(tok[i:])
		i += sz
		if i >= len(tok) {
			continue
		}
		suf := tok[i:]
		if _, exists := suffixToScore[suf]; !exists {
			suffixToScore[suf] = math.NaN()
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

func buildSuffixMaps(tokens []string, scores []float32, ttypes []int32, byteTokens *[256]int32) (map[string]float64, map[string]int32, error) {
	suffixToScore := make(map[string]float64, len(tokens)*2)
	tokenToID := make(map[string]int32, len(tokens)+1)

	for i, tok := range tokens {
		id := int32(i)
		tokenToID[tok] = id
		if isByteToken(tok, ttypes, i) {
			b, ok := parseByteToken(tok)
			if !ok {
				return nil, nil, fmt.Errorf("invalid byte token %q at id %d", tok, id)
			}
			byteTokens[b] = id
			continue
		}
		addTokenSuffixes(suffixToScore, tok, float64(scores[i]))
	}
	tokenToID[string(boundaryRune)] = boundaryToken
	addTokenSuffixes(suffixToScore, string(boundaryRune), 0)
	for b := range 256 {
		if byteTokens[b] == 0 {
			return nil, nil, fmt.Errorf("missing byte token <0x%02X>", b)
		}
	}
	return suffixToScore, tokenToID, nil
}

func buildAhoCorasickTable(suffixToScore map[string]float64, tokenToID map[string]int32) (map[int64]int32, []tableRow) {
	suffixes := make([]string, 0, len(suffixToScore)+1)
	for s := range suffixToScore {
		suffixes = append(suffixes, s)
	}
	suffixes = append(suffixes, "")
	slices.SortFunc(suffixes, compareReversedBytes)

	suffixToID := make(map[string]int32, len(suffixes))
	toSuffixID := make(map[int64]int32, len(suffixes))
	var ends []int
	numPieces := int32(0)

	for _, suf := range suffixes {
		suffixToID[suf] = numPieces
		if suf == "" {
			numPieces++
			continue
		}
		ends = prefixByteEnds(suf, ends)
		firstRune, _ := utf8.DecodeRuneInString(suf[:ends[0]])
		rest := suf[ends[0]:]
		pieceCode := (int64(firstRune) << 32) | int64(suffixToID[rest])
		toSuffixID[pieceCode] = numPieces

		count := int32(1) // sentinel row
		for _, e := range ends {
			if _, ok := suffixToScore[suf[:e]]; ok {
				count++
			}
		}
		numPieces += count
	}

	table := make([]tableRow, numPieces)
	idx := 0
	for _, suf := range suffixes {
		ends = prefixByteEnds(suf, ends)
		for pLen := len(ends); pLen > 0; pLen-- {
			piece := suf[:ends[pLen-1]]
			sc, ok := suffixToScore[piece]
			if !ok {
				continue
			}
			tid := int32(-1)
			if id, exists := tokenToID[piece]; exists {
				tid = id
			}
			qScore := invalidScore
			if !math.IsNaN(sc) && !math.IsInf(sc, 0) {
				qScore = int32(math.Round(sc * 1e4))
			}
			table[idx] = tableRow{
				pieceLen: int32(pLen),
				tokenID:  tid,
				score:    qScore,
				pieceID:  suffixToID[piece],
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
	suffixToScore, tokenToID, err := buildSuffixMaps(tokens, scores, tokenTypes, &byteTokens)
	if err != nil {
		return nil, err
	}
	toSuffixID, table := buildAhoCorasickTable(suffixToScore, tokenToID)
	breakSpaces := cfg.BreakSpaces
	if breakSpaces <= 0 {
		breakSpaces = 2
	}
	breakRepeated := cfg.BreakRepeated
	if breakRepeated <= 0 {
		breakRepeated = 4
	}
	return &Tokenizer{
		tokens:        tokens,
		tokenTypes:    tokenTypes,
		byteTokens:    byteTokens,
		toSuffixID:    toSuffixID,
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
	}, nil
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
