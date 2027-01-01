package main

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"time"
	"unsafe"

	"github.com/sasasin/sokuyaku/internal/modelpath"
	"github.com/sasasin/sokuyaku/internal/spirv"
	"github.com/sasasin/sokuyaku/internal/vk"
)

const verifiedEnvFile = "verifylogs/last_verified_env.json"

type envFingerprint struct {
	RecordedAt string `json:"recorded_at"`
	GoVersion  string `json:"go_version"`
	OS         string `json:"os"`
	Arch       string `json:"arch"`
	GPUName    string `json:"gpu_name"`
	DriverInfo string `json:"driver_info"`
	APIVersion string `json:"api_version"`
	SpirvVal   string `json:"spirv_val"`
	Hash       string `json:"hash"`
}

func currentFingerprint(ctx *vk.Context) envFingerprint {
	fp := envFingerprint{
		RecordedAt: time.Now().Format(time.RFC3339),
		GoVersion:  runtime.Version(),
		OS:         runtime.GOOS,
		Arch:       runtime.GOARCH,
		GPUName:    ctx.Info.Name,
		APIVersion: vk.FormatAPIVersion(ctx.Info.APIVersion),
		SpirvVal:   "missing",
	}
	if out, err := exec.CommandContext(context.Background(), "spirv-val", "--version").Output(); err == nil {
		if first, _, ok := strings.Cut(strings.TrimSpace(string(out)), "\n"); ok {
			fp.SpirvVal = strings.TrimSpace(first)
		} else {
			fp.SpirvVal = strings.TrimSpace(string(out))
		}
	}
	if devs, err := vk.ListDevices(); err == nil {
		for _, d := range devs {
			if d.Index == ctx.Info.DeviceIndex {
				fp.DriverInfo = fmt.Sprintf("vendor=0x%x device=0x%x api=%s", d.VendorID, d.DeviceID, vk.FormatAPIVersion(d.APIVersion))
				break
			}
		}
	}
	raw := strings.Join([]string{fp.GoVersion, fp.OS, fp.Arch, fp.GPUName, fp.DriverInfo, fp.APIVersion, fp.SpirvVal}, "|")
	sum := sha256.Sum256([]byte(raw))
	fp.Hash = hex.EncodeToString(sum[:8])
	return fp
}

func checkOrWriteFingerprint(fp envFingerprint, record bool) {
	if record {
		if err := os.MkdirAll(filepath.Dir(verifiedEnvFile), 0o755); err != nil {
			fmt.Fprintf(os.Stderr, "WARNING: mkdir %s: %v\n", filepath.Dir(verifiedEnvFile), err)
			return
		}
		b, _ := json.MarshalIndent(fp, "", "  ")
		if err := os.WriteFile(verifiedEnvFile, append(b, '\n'), 0o644); err != nil {
			fmt.Fprintf(os.Stderr, "WARNING: write %s: %v\n", verifiedEnvFile, err)
			return
		}
		fmt.Printf("[env] fingerprint recorded: %s (%s)\n", fp.Hash, verifiedEnvFile)
		return
	}
	data, err := os.ReadFile(verifiedEnvFile)
	if err != nil {
		return
	}
	var prev envFingerprint
	if err := json.Unmarshal(data, &prev); err != nil {
		return
	}
	if prev.Hash != fp.Hash {
		fmt.Fprintf(os.Stderr, "WARNING: environment changed since last --env-check (prev=%s cur=%s); run: go run ./tools/verify gate --env-check\n", prev.Hash, fp.Hash)
	}
}

func runSmokeCopy(ctx *vk.Context) error {
	const n = 256
	byteSize := uint64(n * 4)
	usage := vk.BufUsageStorage | vk.BufUsageBDA
	memReq := vk.MemPropHostVisible | vk.MemPropHostCoherent

	src, err := ctx.CreateBuffer(byteSize, usage, memReq, 0)
	if err != nil {
		return err
	}
	defer ctx.DestroyBuffer(src)
	dst, err := ctx.CreateBuffer(byteSize, usage, memReq, 0)
	if err != nil {
		return err
	}
	defer ctx.DestroyBuffer(dst)

	sp, err := ctx.MapBuffer(src)
	if err != nil {
		return err
	}
	dp, err := ctx.MapBuffer(dst)
	if err != nil {
		return err
	}
	srcSlice := unsafe.Slice((*float32)(sp), n)
	dstSlice := unsafe.Slice((*float32)(dp), n)
	for i := range n {
		srcSlice[i] = float32(i) + 1.5
		dstSlice[i] = -1
	}

	var pc spirv.CopyF32PC
	pipe, err := ctx.CreateComputePipeline(spirv.BuildCopyF32(), uint32(unsafe.Sizeof(pc)), 32)
	if err != nil {
		return err
	}
	defer ctx.DestroyComputePipeline(pipe)
	pool, err := ctx.CreateCommandPool()
	if err != nil {
		return err
	}
	defer ctx.DestroyCommandPool(pool)
	cb, err := ctx.AllocCommandBuffer(pool)
	if err != nil {
		return err
	}
	pc = spirv.CopyF32PC{AddrSrc: src.BDA, AddrDst: dst.BDA, N: n}
	if err := ctx.BeginCmd(cb, vk.CmdUsageOneTime); err != nil {
		return err
	}
	ctx.CmdBindDispatch(cb, pipe, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{1, 1, 1})
	ctx.CmdBarrierAll(cb)
	if err := ctx.EndCmd(cb); err != nil {
		return err
	}
	if err := ctx.SubmitAndWait(0, cb); err != nil {
		return err
	}
	for i := range n {
		if dstSlice[i] != srcSlice[i] {
			return fmt.Errorf("smoke copy mismatch at %d: got %v want %v", i, dstSlice[i], srcSlice[i])
		}
	}
	return nil
}

func runDoctor(opts cliOpts) int {
	devs, err := vk.ListDevices()
	if err != nil {
		fmt.Fprintf(os.Stderr, "ERROR: Vulkan device enumeration failed: %v\n", err)
		return 1
	}
	fmt.Println("=== Vulkan Devices ===")
	for _, d := range devs {
		fmt.Printf("  [%d] %s [%s, Vulkan %s] supported=%v coopF16=%v sg=%d(%d..%d)\n",
			d.Index, d.Name, vk.DeviceTypeName(d.DeviceType), vk.FormatAPIVersion(d.APIVersion),
			d.Supported, d.HasCoopF16, d.SubgroupSize, d.MinSubgroupSize, d.MaxSubgroupSize)
		if !d.Supported && d.Reason != "" {
			fmt.Printf("      reason: %s\n", d.Reason)
		}
	}

	gpuSpec := opts.gpu
	if gpuSpec == "" {
		gpuSpec = os.Getenv("SOKUYAKU_GPU")
	}
	ctx, err := vk.NewContextWithGPU(gpuSpec)
	if err != nil {
		fmt.Fprintf(os.Stderr, "ERROR: Vulkan init failed: %v\n", err)
		return 1
	}
	defer ctx.Close()

	fmt.Printf("\n=== Selected GPU ===\n")
	fmt.Printf("  name=%s api=%s queues=%d timestamp_ns=%.2f coopF16=%v sg=%d ctrl32=%v pipeStats=%v\n",
		ctx.Info.Name, vk.FormatAPIVersion(ctx.Info.APIVersion), ctx.Info.QueueCount,
		ctx.Info.TimestampPeriodNS, ctx.Info.HasCoopMatrix, ctx.Info.SubgroupSize,
		ctx.Info.HasSubgroupSizeControl, ctx.Info.HasPipelineExecProps)

	if err := runSmokeCopy(ctx); err != nil {
		fmt.Fprintf(os.Stderr, "ERROR: GPU smoke POST failed: %v\n", err)
		return 1
	}
	fmt.Println("  compute_post: PASS (BuildCopyF32)")

	fmt.Printf("\n=== Models (Q4_K_M) ===\n")
	foundAny := false
	for _, sz := range modelpath.SupportedSizes {
		p, err := modelpath.Resolve(modelpath.Options{Size: sz, ModelDir: opts.modelDir})
		if err != nil {
			fmt.Printf("  [%s] missing\n", sz)
			continue
		}
		foundAny = true
		fmt.Printf("  [%s] %s\n", sz, p)
	}
	if opts.modelPath != "" {
		if p, err := modelpath.Resolve(modelpath.Options{ModelPath: opts.modelPath}); err == nil {
			foundAny = true
			fmt.Printf("  [explicit] %s\n", p)
		} else {
			fmt.Fprintf(os.Stderr, "ERROR: %v\n", err)
			return 1
		}
	}
	if !foundAny {
		fmt.Println("  hint: uvx hf download pfnet/plamo-3-translate-0.8b-GGUF plamo-3-translate-0.8b-Q4_K_M.gguf")
	}

	fp := currentFingerprint(ctx)
	checkOrWriteFingerprint(fp, opts.recordEnv)
	return 0
}
