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

// Tokenizer implements the PLaMo-3 Aho-Corasick + reverse Viterbi DP tokenizer.
type Tokenizer struct {
	tokens        []string
	tokenTypes    []int32
	byteTokens    [256]int32
	toSuffixID    map[int64]int32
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
