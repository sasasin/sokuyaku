package gguf

import (
	"bytes"
	"encoding/binary"
	"os"
	"path/filepath"
	"testing"

	"github.com/sasasin/sokuyaku/internal/modelpath"
)

func writeStr(buf *bytes.Buffer, s string) {
	_ = binary.Write(buf, binary.LittleEndian, uint64(len(s)))
	buf.WriteString(s)
}

func writeKVU32(buf *bytes.Buffer, k string, v uint32) {
	writeStr(buf, k)
	_ = binary.Write(buf, binary.LittleEndian, uint32(ValUint32))
	_ = binary.Write(buf, binary.LittleEndian, v)
}

func writeKVF32(buf *bytes.Buffer, k string, v float32) {
	writeStr(buf, k)
	_ = binary.Write(buf, binary.LittleEndian, uint32(ValFloat32))
	_ = binary.Write(buf, binary.LittleEndian, v)
}

func writeKVStr(buf *bytes.Buffer, k, v string) {
	writeStr(buf, k)
	_ = binary.Write(buf, binary.LittleEndian, uint32(ValString))
	writeStr(buf, v)
}

func TestBlockSpecAndSyntheticGGUF(t *testing.T) {
	for _, tc := range []struct {
		typ TensorType
		qk  uint64
		bb  uint64
	}{
		{TypeF32, 1, 4},
		{TypeQ4_K, 256, 144},
		{TypeQ6_K, 256, 210},
	} {
		qk, bb, ok := tc.typ.BlockSpec()
		if !ok || qk != tc.qk || bb != tc.bb {
			t.Fatalf("%s BlockSpec = (%d,%d,%v), want (%d,%d,true)", tc.typ, qk, bb, ok, tc.qk, tc.bb)
		}
	}

	var buf bytes.Buffer
	_ = binary.Write(&buf, binary.LittleEndian, MagicGGUF)
	_ = binary.Write(&buf, binary.LittleEndian, uint32(3))
	_ = binary.Write(&buf, binary.LittleEndian, uint64(1))  // tensors
	_ = binary.Write(&buf, binary.LittleEndian, uint64(13)) // kvs

	writeKVStr(&buf, "general.architecture", "plamo3")
	writeKVStr(&buf, "general.name", "synthetic")
	writeKVU32(&buf, "plamo3.block_count", 16)
	writeKVU32(&buf, "plamo3.context_length", 262144)
	writeKVU32(&buf, "plamo3.embedding_length", 1536)
	writeKVU32(&buf, "plamo3.feed_forward_length", 6144)
	writeKVU32(&buf, "plamo3.attention.head_count", 16)
	writeKVU32(&buf, "plamo3.attention.head_count_kv", 1)
	writeKVU32(&buf, "plamo3.attention.key_length", 128)
	writeKVU32(&buf, "plamo3.attention.value_length", 128)
	writeKVU32(&buf, "plamo3.vocab_size", 107520)
	writeKVF32(&buf, "plamo3.attention.layer_norm_rms_epsilon", 1e-6)
	writeKVF32(&buf, "plamo3.rope.freq_base", 1000000)

	// One tensor: 256 elements of Q4_K (144 bytes).
	writeStr(&buf, "t0")
	_ = binary.Write(&buf, binary.LittleEndian, uint32(1))
	_ = binary.Write(&buf, binary.LittleEndian, uint64(256))
	_ = binary.Write(&buf, binary.LittleEndian, uint32(TypeQ4_K))
	_ = binary.Write(&buf, binary.LittleEndian, uint64(0))

	for buf.Len()%int(DefaultAlignment) != 0 {
		buf.WriteByte(0)
	}
	payload := make([]byte, 144)
	payload[0] = 0x5A
	buf.Write(payload)

	path := filepath.Join(t.TempDir(), "syn.gguf")
	if err := os.WriteFile(path, buf.Bytes(), 0o600); err != nil {
		t.Fatal(err)
	}
	gf, err := Open(path, OpenOptions{Mmap: true})
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	defer func() { _ = gf.Close() }()

	cfg, err := ExtractPLaMo3Config(gf)
	if err != nil {
		t.Fatalf("ExtractPLaMo3Config: %v", err)
	}
	if cfg.BlockCount != 16 || cfg.EmbeddingLength != 1536 || cfg.VocabSize != 107520 {
		t.Fatalf("unexpected cfg: %+v", cfg)
	}
	raw, err := gf.RawBytes(gf.TensorMap["t0"])
	if err != nil || len(raw) != 144 || raw[0] != 0x5A {
		t.Fatalf("unexpected RawBytes: len=%d err=%v", len(raw), err)
	}
}

func TestOpenRealCached08B(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping real GGUF test in -short mode")
	}
	path, err := modelpath.Resolve(modelpath.Options{Size: "0.8b"})
	if err != nil {
		t.Skipf("0.8b model not cached: %v", err)
	}
	gf, err := Open(path, OpenOptions{Mmap: true})
	if err != nil {
		t.Fatalf("Open(%s): %v", path, err)
	}
	defer func() { _ = gf.Close() }()

	cfg, err := ExtractPLaMo3Config(gf)
	if err != nil {
		t.Fatalf("ExtractPLaMo3Config: %v", err)
	}
	if cfg.BlockCount != 16 || cfg.EmbeddingLength != 1536 || cfg.FFNLength != 6144 || cfg.HeadCount != 16 || cfg.HeadCountKV != 1 || cfg.VocabSize != 107520 {
		t.Fatalf("unexpected 0.8b config: %+v", cfg)
	}
	if !cfg.IsFullAttention(7) || !cfg.IsFullAttention(15) || cfg.IsFullAttention(0) {
		t.Fatalf("unexpected SWA pattern: sw=%d pat=%d", cfg.SlidingWindow, cfg.SWPattern)
	}
	if len(gf.Tensors) != 163 {
		t.Fatalf("got %d tensors, want 163", len(gf.Tensors))
	}
	for _, ti := range gf.Tensors {
		if ti.Type != TypeQ4_K && ti.Type != TypeQ6_K && ti.Type != TypeF32 {
			t.Fatalf("unexpected tensor type %s on %s", ti.Type, ti.Name)
		}
		if _, err := gf.RawBytes(ti); err != nil {
			t.Fatalf("RawBytes(%s): %v", ti.Name, err)
		}
	}
	t.Logf("verified 0.8b GGUF: %s (tensors=%d, vocab=%d, ctx=%d)", cfg.Name, len(gf.Tensors), cfg.VocabSize, cfg.ContextLength)
}
