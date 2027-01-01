package modelpath

import (
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
)

// SupportedSizes enumerates the supported PLaMo 3 Translate model sizes.
var SupportedSizes = []string{"0.8b", "2b", "8b"}

// Options configures model path resolution.
type Options struct {
	Size      string // "0.8b" (default), "2b", or "8b"
	ModelPath string // explicit GGUF file path override
	ModelDir  string // directory containing plamo-3-translate-<size>-Q4_K_M.gguf
}

// Filename returns the canonical Q4_K_M GGUF filename for size.
func Filename(size string) (string, error) {
	s := normalizeSize(size)
	if !slices.Contains(SupportedSizes, s) {
		return "", fmt.Errorf("unsupported model size %q (want one of: %s)", size, strings.Join(SupportedSizes, ", "))
	}
	return fmt.Sprintf("plamo-3-translate-%s-Q4_K_M.gguf", s), nil
}

// RepoDir returns the Hugging Face hub cache folder name for size.
func RepoDir(size string) (string, error) {
	s := normalizeSize(size)
	if !slices.Contains(SupportedSizes, s) {
		return "", fmt.Errorf("unsupported model size %q (want one of: %s)", size, strings.Join(SupportedSizes, ", "))
	}
	return fmt.Sprintf("models--pfnet--plamo-3-translate-%s-GGUF", s), nil
}

func normalizeSize(size string) string {
	s := strings.ToLower(strings.TrimSpace(size))
	if s == "" {
		return "0.8b"
	}
	return s
}

func fileExists(path string) bool {
	st, err := os.Stat(path)
	return err == nil && !st.IsDir()
}

// HFCacheHubDirs returns candidate Hugging Face hub cache directories in search order.
func HFCacheHubDirs() []string {
	var dirs []string
	if hf := strings.TrimSpace(os.Getenv("HF_HOME")); hf != "" {
		dirs = append(dirs, filepath.Join(hf, "hub"))
	}
	if cacheDir, err := os.UserCacheDir(); err == nil && cacheDir != "" {
		cand := filepath.Join(cacheDir, "huggingface", "hub")
		if !slices.Contains(dirs, cand) {
			dirs = append(dirs, cand)
		}
	}
	if home, err := os.UserHomeDir(); err == nil && home != "" {
		cand := filepath.Join(home, ".cache", "huggingface", "hub")
		if !slices.Contains(dirs, cand) {
			dirs = append(dirs, cand)
		}
	}
	return dirs
}

func findInHFCache(size string, hubDirs []string) (string, bool) {
	filename, err := Filename(size)
	if err != nil {
		return "", false
	}
	repoDir, err := RepoDir(size)
	if err != nil {
		return "", false
	}
	for _, hub := range hubDirs {
		base := filepath.Join(hub, repoDir)
		if refBytes, err := os.ReadFile(filepath.Join(base, "refs", "main")); err == nil {
			rev := strings.TrimSpace(string(refBytes))
			if rev != "" {
				cand := filepath.Join(base, "snapshots", rev, filename)
				if fileExists(cand) {
					return cand, true
				}
			}
		}
		if cand, ok := newestSnapshotFile(filepath.Join(base, "snapshots"), filename); ok {
			return cand, true
		}
	}
	return "", false
}

func newestSnapshotFile(snapshotsDir, filename string) (string, bool) {
	entries, err := os.ReadDir(snapshotsDir)
	if err != nil {
		return "", false
	}
	var bestPath string
	var bestMod int64
	for _, e := range entries {
		if !e.IsDir() {
			continue
		}
		cand := filepath.Join(snapshotsDir, e.Name(), filename)
		st, err := os.Stat(cand)
		if err != nil || st.IsDir() {
			continue
		}
		mt := st.ModTime().UnixNano()
		if bestPath == "" || mt > bestMod {
			bestPath = cand
			bestMod = mt
		}
	}
	return bestPath, bestPath != ""
}

// Resolve locates a PLaMo 3 Translate Q4_K_M GGUF model path using precedence:
// 1. Explicit opts.ModelPath
// 2. opts.ModelDir / SOKUYAKU_MODEL_DIR
// 3. Hugging Face hub cache auto-discovery
func Resolve(opts Options) (string, error) {
	if p := strings.TrimSpace(opts.ModelPath); p != "" {
		if !fileExists(p) {
			return "", fmt.Errorf("model file not found: %s", p)
		}
		return p, nil
	}
	size := normalizeSize(opts.Size)
	filename, err := Filename(size)
	if err != nil {
		return "", err
	}
	dir := strings.TrimSpace(opts.ModelDir)
	if dir == "" {
		dir = strings.TrimSpace(os.Getenv("SOKUYAKU_MODEL_DIR"))
	}
	if dir != "" {
		cand := filepath.Join(dir, filename)
		if fileExists(cand) {
			return cand, nil
		}
		return "", fmt.Errorf("model file not found: %s", cand)
	}
	if cand, ok := findInHFCache(size, HFCacheHubDirs()); ok {
		return cand, nil
	}
	return "", fmt.Errorf("model %s (%s) not found; download with: uvx hf download pfnet/plamo-3-translate-%s-GGUF %s",
		size, filename, size, filename)
}
