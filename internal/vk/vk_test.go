package vk

import (
	"strconv"
	"strings"
	"testing"
)

func TestResolveDeviceIndex(t *testing.T) {
	devs := []PhysicalDeviceSummary{
		{Index: 0, Name: "AMD Radeon AI PRO R9700 (RADV GFX1201)", DeviceType: 2, Supported: true},
		{Index: 1, Name: "AMD Radeon Graphics (RADV RAPHAEL)", DeviceType: 1, Supported: true},
		{Index: 2, Name: "llvmpipe (LLVM 20.1)", DeviceType: 4, Supported: false},
	}

	cases := []struct {
		spec    string
		want    int
		wantErr string
	}{
		{"", -1, ""},
		{"  ", -1, ""},
		{"0", 0, ""},
		{"2", 2, ""},
		{"-1", -1, "out of range"},
		{"3", -1, "out of range"},
		{"r9700", 0, ""},
		{"RAPHAEL", 1, ""},
		{"nonexistent", -1, "no Vulkan device matching"},
		{"Radeon", -1, "ambiguous Vulkan device"},
	}
	for _, tc := range cases {
		got, err := ResolveDeviceIndex(devs, tc.spec)
		if tc.wantErr != "" {
			if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
				t.Fatalf("ResolveDeviceIndex(%q) err=%v, want containing %q", tc.spec, err, tc.wantErr)
			}
			continue
		}
		if err != nil || got != tc.want {
			t.Fatalf("ResolveDeviceIndex(%q) = (%d, %v), want (%d, nil)", tc.spec, got, err, tc.want)
		}
	}
}

func TestListDevicesAndSelect(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU test in -short mode")
	}
	devs, err := ListDevices()
	if err != nil {
		t.Fatalf("ListDevices failed: %v", err)
	}
	if len(devs) == 0 {
		t.Fatal("ListDevices returned 0 devices")
	}
	var target *PhysicalDeviceSummary
	for i := range devs {
		d := &devs[i]
		t.Logf("[%d] %s [%s, Vulkan %s] supported=%v coopF16=%v sg=%d(%d..%d) reason=%q",
			d.Index, d.Name, DeviceTypeName(d.DeviceType), FormatAPIVersion(d.APIVersion),
			d.Supported, d.HasCoopF16, d.SubgroupSize, d.MinSubgroupSize, d.MaxSubgroupSize, d.Reason)
		if target == nil && d.Supported {
			target = d
		}
	}
	if target == nil {
		t.Fatal("no supported Vulkan device found")
	}

	ctxByIdx, err := NewContextWithGPU(strconv.Itoa(target.Index))
	if err != nil {
		t.Fatalf("NewContextWithGPU(%d) failed: %v", target.Index, err)
	}
	if ctxByIdx.Info.DeviceIndex != target.Index {
		t.Fatalf("selected index=%d, want %d", ctxByIdx.Info.DeviceIndex, target.Index)
	}
	ctxByIdx.Close()

	// Select by case-insensitive substring (when unique).
	if idx, rerr := ResolveDeviceIndex(devs, strings.ToLower(target.Name)); rerr == nil && idx == target.Index {
		ctxByName, err := NewContextWithGPU(strings.ToLower(target.Name))
		if err != nil {
			t.Fatalf("NewContextWithGPU(%q) failed: %v", target.Name, err)
		}
		if ctxByName.Info.DeviceIndex != target.Index {
			t.Fatalf("selected index=%d, want %d", ctxByName.Info.DeviceIndex, target.Index)
		}
		ctxByName.Close()
	}

	if _, err := NewContextWithGPU("99"); err == nil {
		t.Fatal("expected error for out-of-range GPU index 99")
	}
	if _, err := NewContextWithGPU("definitely-no-such-gpu-xyz"); err == nil {
		t.Fatal("expected error for unknown GPU name")
	}
}

func TestInitAndLimits(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU test in -short mode")
	}
	ctx, err := NewContext()
	if err != nil {
		t.Fatalf("NewContext failed: %v", err)
	}
	defer ctx.Close()

	t.Logf("GPU: %s (vendor=0x%x device=0x%x api=0x%x)", ctx.Info.Name, ctx.Info.VendorID, ctx.Info.DeviceID, ctx.Info.APIVersion)
	t.Logf("QueueFamily=%d QueueCount=%d TimestampPeriod=%.2f ns MaxPushConst=%d MaxSharedMem=%d",
		ctx.Info.QueueFamily, ctx.Info.QueueCount, ctx.Info.TimestampPeriodNS,
		ctx.Info.MaxPushConstantsSize, ctx.Info.MaxComputeSharedMemorySize)
	t.Logf("Features: F16=%v CoopMat=%v FP8=%v FP8Coop=%v Subgroup(native=%d ctrl32=%v range=%d..%d) DebugUtils=%v PipeExecProps=%v",
		ctx.Info.HasShaderFloat16, ctx.Info.HasCoopMatrix, ctx.Info.HasFloat8, ctx.Info.HasFloat8CoopMatrix,
		ctx.Info.SubgroupSize, ctx.Info.HasSubgroupSizeControl, ctx.Info.MinSubgroupSize, ctx.Info.MaxSubgroupSize,
		ctx.Info.HasDebugUtils, ctx.Info.HasPipelineExecProps)

	if !ctx.Info.HasSubgroupSizeControl && ctx.Info.SubgroupSize != 32 {
		t.Fatalf("subgroup size 32 unsupported: native=%d ctrl32=%v range=%d..%d",
			ctx.Info.SubgroupSize, ctx.Info.HasSubgroupSizeControl, ctx.Info.MinSubgroupSize, ctx.Info.MaxSubgroupSize)
	}

	if ctx.Info.TimestampPeriodNS <= 0 {
		t.Fatalf("unexpected TimestampPeriodNS: %v", ctx.Info.TimestampPeriodNS)
	}
	if ctx.Info.MaxPushConstantsSize < 128 {
		t.Fatalf("unexpected MaxPushConstantsSize: %d", ctx.Info.MaxPushConstantsSize)
	}
	if ctx.Info.MaxComputeSharedMemorySize < 32768 {
		t.Fatalf("unexpected MaxComputeSharedMemorySize: %d", ctx.Info.MaxComputeSharedMemorySize)
	}

	props, err := ctx.QueryCoopMatrixProps()
	if err != nil {
		t.Fatalf("QueryCoopMatrixProps: %v", err)
	}
	t.Logf("CooperativeMatrixProperties count = %d", len(props))
	for i, p := range props {
		t.Logf("  [%2d] %dx%dx%d A=%s B=%s C=%s R=%s sat=%v scope=%s",
			i, p.M, p.N, p.K,
			ComponentTypeName(p.AType), ComponentTypeName(p.BType),
			ComponentTypeName(p.CType), ComponentTypeName(p.ResultType),
			p.SaturatingAccumulation, ScopeName(p.Scope))
	}
}
