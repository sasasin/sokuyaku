package modelpath

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestResolvePrecedenceAndHFCache(t *testing.T) {
	tmp := t.TempDir()
	hfHub := filepath.Join(tmp, "hf", "hub")
	t.Setenv("HOME", tmp)
	t.Setenv("XDG_CACHE_HOME", filepath.Join(tmp, "cache"))
	t.Setenv("HF_HOME", filepath.Join(tmp, "hf"))
	t.Setenv("SOKUYAKU_MODEL_DIR", "")

	const filename = "plamo-3-translate-0.8b-Q4_K_M.gguf"
	repoBase := filepath.Join(hfHub, "models--pfnet--plamo-3-translate-0.8b-GGUF")
	snapOld := filepath.Join(repoBase, "snapshots", "aaa")
	snapMain := filepath.Join(repoBase, "snapshots", "bbb")
	if err := os.MkdirAll(snapOld, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(snapMain, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(repoBase, "refs"), 0o755); err != nil {
		t.Fatal(err)
	}
	oldPath := filepath.Join(snapOld, filename)
	mainPath := filepath.Join(snapMain, filename)
	if err := os.WriteFile(oldPath, []byte("old"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(mainPath, []byte("main"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(repoBase, "refs", "main"), []byte("bbb\n"), 0o600); err != nil {
		t.Fatal(err)
	}

	got, err := Resolve(Options{})
	if err != nil || got != mainPath {
		t.Fatalf("Resolve(HF refs/main) = (%q, %v), want %q", got, err, mainPath)
	}

	// ModelDir takes precedence over HF cache.
	localDir := filepath.Join(tmp, "models")
	if err := os.MkdirAll(localDir, 0o755); err != nil {
		t.Fatal(err)
	}
	dirPath := filepath.Join(localDir, filename)
	if err := os.WriteFile(dirPath, []byte("dir"), 0o600); err != nil {
		t.Fatal(err)
	}
	got, err = Resolve(Options{ModelDir: localDir})
	if err != nil || got != dirPath {
		t.Fatalf("Resolve(ModelDir) = (%q, %v), want %q", got, err, dirPath)
	}

	// Explicit ModelPath takes precedence over ModelDir.
	explicitPath := filepath.Join(tmp, "custom.gguf")
	if err := os.WriteFile(explicitPath, []byte("custom"), 0o600); err != nil {
		t.Fatal(err)
	}
	got, err = Resolve(Options{ModelPath: explicitPath, ModelDir: localDir})
	if err != nil || got != explicitPath {
		t.Fatalf("Resolve(ModelPath) = (%q, %v), want %q", got, err, explicitPath)
	}

	if _, err := Resolve(Options{Size: "99b"}); err == nil {
		t.Fatal("expected error for unsupported model size")
	}
	if _, err := Resolve(Options{Size: "8b"}); err == nil || !strings.Contains(err.Error(), "uvx hf download") {
		t.Fatalf("expected download hint error, got %v", err)
	}
}
