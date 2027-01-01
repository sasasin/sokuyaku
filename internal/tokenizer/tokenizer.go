package tokenizer

const (
	invalidScore  int32 = -20000000
	unknownScore  int32 = -10000000
	boundaryRune  rune  = 0xEE00
	boundaryToken int32 = 10000000
	tokenTypeByte int32 = 6
	tokenTypeCtrl int32 = 3
)

type tableRow struct {
	pieceLen int32
	tokenID  int32
	score    int32
	pieceID  int32
}

type suffixSlot struct {
	key int64
	val int32
	pad int32
}

// Tokenizer implements the PLaMo-3 Aho-Corasick + reverse Viterbi DP tokenizer.
type Tokenizer struct {
	tokens        []string
	tokenTypes    []int32
	byteTokens    [256]int32
	suffixTable   []suffixSlot
	suffixMask    uint64
	table         []tableRow
	bosID         int32
	eosID         int32
	eotID         int32
	eomID         int32
	padID         int32
	unkID         int32
	addBOS        bool
	breakSpaces   int
	breakRepeated int
}

func hashPieceCode(k int64) uint64 {
	x := uint64(k)
	x ^= x >> 33
	x *= 0xff51afd7ed558ccd
	x ^= x >> 33
	return x
}

func (t *Tokenizer) lookupSuffixID(code int64) int32 {
	if len(t.suffixTable) == 0 {
		return 0
	}
	idx := hashPieceCode(code) & t.suffixMask
	for {
		slot := t.suffixTable[idx]
		if slot.val == 0 {
			return 0
		}
		if slot.key == code {
			return slot.val
		}
		idx = (idx + 1) & t.suffixMask
	}
}

// VocabSize returns the number of vocabulary tokens.
func (t *Tokenizer) VocabSize() int {
	return len(t.tokens)
}

// BOSID returns the BOS token ID.
func (t *Tokenizer) BOSID() int32 { return t.bosID }

// EOSID returns the EOS token ID.
func (t *Tokenizer) EOSID() int32 { return t.eosID }

// EOTID returns the EOT (<|plamo:tag|>) token ID.
func (t *Tokenizer) EOTID() int32 { return t.eotID }

// EOMID returns the EOM (<|plamo:eos|>) token ID.
func (t *Tokenizer) EOMID() int32 { return t.eomID }

// IsSpecial reports whether id is a control/special token.
func (t *Tokenizer) IsSpecial(id int32) bool {
	if id < 0 || int(id) >= len(t.tokenTypes) {
		return false
	}
	return t.tokenTypes[id] == tokenTypeCtrl
}
