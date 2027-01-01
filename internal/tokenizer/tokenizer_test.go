package tokenizer

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"syscall"
	"testing"
	"time"
	"unsafe"

	"github.com/sasasin/sokuyaku/internal/benchdata"
	"github.com/sasasin/sokuyaku/internal/gguf"
	"github.com/sasasin/sokuyaku/internal/modelpath"
)

func syntheticTokenizer(t *testing.T) *Tokenizer {
	t.Helper()
	tokens := make([]string, 0, 270)
	scores := make([]float32, 0, 270)
	ttypes := make([]int32, 0, 270)

	add := func(tok string, sc float32, tt int32) {
		tokens = append(tokens, tok)
		scores = append(scores, sc)
		ttypes = append(ttypes, tt)
	}
	add("<|plamo:unk|>", 0, 2)
	add("<|plamo:bos|>", 0, 3)
	add("<|plamo:eos|>", 0, 3)
	add("<|plamo:tag|>", 0, 3)
	for b := range 256 {
		add(fmt.Sprintf("<0x%02X>", b), 0, tokenTypeByte)
	}
	add("ab", -1.0, 1)
	add("a", -2.0, 1)
	add("b", -2.0, 1)
	add(" ", -1.5, 1)
	add("  ", -0.5, 1)

	cfg := gguf.PLaMo3Config{BOSTokenID: 1, EOSTokenID: 2, EOTTokenID: 3, AddBOS: true, BreakSpaces: 2, BreakRepeated: 4}
	tok, err := Build(tokens, scores, ttypes, cfg)
	if err != nil {
		t.Fatalf("Build synthetic tokenizer: %v", err)
	}
	return tok
}

func TestSyntheticPresegAndStreamDecoder(t *testing.T) {
	tok := syntheticTokenizer(t)

	// Byte fallback for multi-byte UTF-8 "あ" (0xE3 0x81 0x82) streamed one token at a time.
	ids := tok.Encode("あ", false)
	if len(ids) != 3 {
		t.Fatalf("Encode(あ) = %v, want 3 byte tokens", ids)
	}
	sd := tok.NewStreamDecoder(true)
	if got := sd.Push(ids[0]); got != "" {
		t.Fatalf("partial byte 0 emitted %q", got)
	}
	if got := sd.Push(ids[1]); got != "" {
		t.Fatalf("partial byte 1 emitted %q", got)
	}
	if got := sd.Push(ids[2]); got != "あ" {
		t.Fatalf("complete rune emitted %q, want あ", got)
	}
	if got := tok.Decode(tok.Encode("<|plamo:tag|>ab  ab", true), true); got != "ab  ab" {
		t.Fatalf("Decode with skipSpecial = %q", got)
	}
	// Boundary char U+EE00 splits without emitting.
	if got := tok.Encode("a\uee00b", false); len(got) != 2 {
		t.Fatalf("Encode(a\\uee00b) = %v, want len 2", got)
	}
}

func TestTokCacheV2RoundTripAndCorrupt(t *testing.T) {
	if unsafe.Sizeof(suffixSlot{}) != 16 || unsafe.Sizeof(tableRow{}) != 16 {
		t.Fatalf("unexpected struct sizes: suffixSlot=%d tableRow=%d", unsafe.Sizeof(suffixSlot{}), unsafe.Sizeof(tableRow{}))
	}
	dir := t.TempDir()
	path := filepath.Join(dir, "v2_test.bin")
	var byteTokens [256]int32
	byteTokens[0] = 42
	byteTokens[255] = 297
	srcMap := map[int64]int32{
		0:            1,
		123456789012: 7,
		-99:          13,
	}
	srcSlots, srcMask := buildSuffixHashTable(srcMap)
	srcTable := []tableRow{
		{pieceLen: 2, tokenID: 100, score: -5000, pieceID: 1},
		{pieceLen: 1, tokenID: -1, score: unknownScore, pieceID: 0},
	}
	saveTokCache(path, byteTokens, srcSlots, srcTable)

	gotBT, gotSlots, gotMask, gotTable, mm, ok := loadTokCache(path)
	if !ok {
		t.Fatal("loadTokCache failed on valid v2 file")
	}
	if mm != nil {
		defer func() { _ = syscall.Munmap(mm) }()
	}
	if gotBT != byteTokens || gotMask != srcMask || !slices.Equal(gotSlots, srcSlots) || !slices.Equal(gotTable, srcTable) {
		t.Fatalf("round-trip mismatch: mask=%d/%d slots=%v/%v table=%v/%v", gotMask, srcMask, gotSlots, srcSlots, gotTable, srcTable)
	}
	tok := &Tokenizer{suffixTable: gotSlots, suffixMask: gotMask}
	for k, want := range srcMap {
		if got := tok.lookupSuffixID(k); got != want {
			t.Fatalf("lookupSuffixID(%d) = %d, want %d", k, got, want)
		}
	}
	if got := tok.lookupSuffixID(999999); got != 0 {
		t.Fatalf("lookupSuffixID(missing) = %d, want 0", got)
	}

	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	badMagic := append([]byte(nil), raw...)
	badMagic[7] = '1'
	badPath := filepath.Join(dir, "bad_magic.bin")
	_ = os.WriteFile(badPath, badMagic, 0o600)
	if _, _, _, _, _, ok := loadTokCache(badPath); ok {
		t.Fatal("expected bad magic to be rejected")
	}
	truncPath := filepath.Join(dir, "trunc.bin")
	_ = os.WriteFile(truncPath, raw[:len(raw)-4], 0o600)
	if _, _, _, _, _, ok := loadTokCache(truncPath); ok {
		t.Fatal("expected truncated cache to be rejected")
	}
	badPow2 := append([]byte(nil), raw...)
	badPow2[8+256*4] = 3 // non-power-of-2 nHash
	pow2Path := filepath.Join(dir, "bad_pow2.bin")
	_ = os.WriteFile(pow2Path, badPow2, 0o600)
	if _, _, _, _, _, ok := loadTokCache(pow2Path); ok {
		t.Fatal("expected non-power-of-2 hash size to be rejected")
	}
}

func TestTokenizerMatchesGolden08B(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping real 0.8b tokenizer golden test in -short mode")
	}
	modelPath, err := modelpath.Resolve(modelpath.Options{Size: "0.8b"})
	if err != nil {
		t.Skipf("0.8b model not cached: %v", err)
	}
	gf, err := gguf.Open(modelPath, gguf.OpenOptions{Mmap: false})
	if err != nil {
		t.Fatalf("gguf.Open: %v", err)
	}
	defer func() { _ = gf.Close() }()

	t0 := time.Now()
	tok, err := LoadFromGGUF(gf)
	if err != nil {
		t.Fatalf("LoadFromGGUF: %v", err)
	}
	t.Logf("tokenizer built in %.1f ms (vocab=%d)", float64(time.Since(t0).Microseconds())/1000.0, tok.VocabSize())

	goldenPath := filepath.Join("..", "benchdata", "golden_0.8b.json")
	raw, err := os.ReadFile(goldenPath)
	if err != nil {
		t.Fatalf("read golden: %v", err)
	}
	var g benchdata.GoldenFile
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatalf("unmarshal golden: %v", err)
	}

	for _, tc := range g.TokenizerCases {
		got := tok.Encode(tc.Text, false)
		if !slices.Equal(got, tc.TokenIDs) {
			t.Errorf("tokenizer_case %q mismatch:\n  text=%q\n  got =%v\n  want=%v", tc.ID, tc.Text, got, tc.TokenIDs)
		}
	}
	for _, e := range g.Entries {
		got := tok.Encode(e.Prompt, true)
		if !slices.Equal(got, e.TokenIDs) {
			t.Errorf("entry %q mismatch:\n  got =%v\n  want=%v", e.ID, got, e.TokenIDs)
		}
	}
}
