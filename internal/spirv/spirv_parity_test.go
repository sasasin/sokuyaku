package spirv

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"os"
	"sort"
	"strings"
	"testing"
)

func hashSPIRVWords(words []uint32) string {
	h := sha256.New()
	var buf [4]byte
	for _, w := range words {
		binary.LittleEndian.PutUint32(buf[:], w)
		h.Write(buf[:])
	}
	return hex.EncodeToString(h.Sum(nil))
}

func TestKernelSPIRVBinaryParity(t *testing.T) {
	cases := allProdKernelCases()
	got := make(map[string]string, len(cases))
	names := make([]string, 0, len(cases))
	for _, tc := range cases {
		if _, dup := got[tc.name]; dup {
			t.Fatalf("duplicate kernel name in allProdKernelCases: %q", tc.name)
		}
		got[tc.name] = hashSPIRVWords(tc.build())
		names = append(names, tc.name)
	}
	sort.Strings(names)

	if os.Getenv("SOKUYAKU_UPDATE_SPIRV_GOLDEN") == "1" {
		var sb strings.Builder
		sb.WriteString("package spirv\n\n")
		sb.WriteString("// spirvParityGolden stores SHA-256 digests of all production SPIR-V kernels.\n")
		sb.WriteString("// Regenerate only for intentional kernel changes with:\n")
		sb.WriteString("//   SOKUYAKU_UPDATE_SPIRV_GOLDEN=1 go test -run ^TestKernelSPIRVBinaryParity$ ./internal/spirv\n")
		sb.WriteString("var spirvParityGolden = map[string]string{\n")
		for _, name := range names {
			fmt.Fprintf(&sb, "\t%q: %q,\n", name, got[name])
		}
		sb.WriteString("}\n")
		if err := os.WriteFile("spirv_parity_golden_test.go", []byte(sb.String()), 0o644); err != nil {
			t.Fatalf("write spirv_parity_golden_test.go: %v", err)
		}
		t.Logf("Updated spirv_parity_golden_test.go with %d kernel digests", len(names))
		return
	}

	for _, name := range names {
		want, ok := spirvParityGolden[name]
		if !ok {
			t.Errorf("kernel %q missing from spirvParityGolden (got %s)", name, got[name])
			continue
		}
		if got[name] != want {
			t.Errorf("kernel %q SPIR-V binary changed: got %s, want %s", name, got[name], want)
		}
	}
	for name := range spirvParityGolden {
		if _, ok := got[name]; !ok {
			t.Errorf("stale entry in spirvParityGolden: %q", name)
		}
	}
	t.Logf("Verified SHA-256 binary parity across %d production SPIR-V kernels", len(names))
}
