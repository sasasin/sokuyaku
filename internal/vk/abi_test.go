package vk

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"testing"
)

const abiCheckC = `#include "vk_loader.h"
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#define CHECK_SIZE(T, want) do { \
    if (sizeof(T) != (want)) { \
        fprintf(stderr, "sizeof(%s) = %zu, want %zu\n", #T, sizeof(T), (size_t)(want)); \
        errs++; \
    } \
} while (0)

#define CHECK_OFF(T, F, want) do { \
    if (offsetof(T, F) != (want)) { \
        fprintf(stderr, "offsetof(%s, %s) = %zu, want %zu\n", #T, #F, offsetof(T, F), (size_t)(want)); \
        errs++; \
    } \
} while (0)

int main(void) {
    int errs = 0;
    if (sizeof(void*) != 8) {
        fprintf(stderr, "expected 64-bit pointers, got %zu\n", sizeof(void*));
        return 1;
    }
    CHECK_SIZE(VkBool32, 4);
    CHECK_SIZE(VkFlags, 4);
    CHECK_SIZE(VkFlags64, 8);
    CHECK_SIZE(VkDeviceSize, 8);
    CHECK_SIZE(VkDeviceAddress, 8);
    CHECK_SIZE(VkResult, 4);
    CHECK_SIZE(VkBuffer, 8);
    CHECK_SIZE(VkDeviceMemory, 8);
    CHECK_SIZE(VkPipeline, 8);

    CHECK_SIZE(VkApplicationInfo, 48);
    CHECK_OFF(VkApplicationInfo, apiVersion, 44);

    CHECK_SIZE(VkInstanceCreateInfo, 64);
    CHECK_OFF(VkInstanceCreateInfo, ppEnabledExtensionNames, 56);

    CHECK_SIZE(VkExtensionProperties, 260);
    CHECK_OFF(VkExtensionProperties, specVersion, 256);

    CHECK_SIZE(VkQueueFamilyProperties, 24);
    CHECK_SIZE(VkPhysicalDeviceProperties, 824);
    CHECK_OFF(VkPhysicalDeviceProperties, limits, 296);
    CHECK_OFF(VkPhysicalDeviceProperties, sparseProperties, 800);

    CHECK_SIZE(VkPhysicalDeviceMemoryProperties, 520);
    CHECK_OFF(VkPhysicalDeviceMemoryProperties, memoryHeapCount, 260);
    CHECK_OFF(VkPhysicalDeviceMemoryProperties, memoryHeaps, 264);

    CHECK_SIZE(VkBufferCreateInfo, 56);
    CHECK_SIZE(VkMemoryRequirements, 24);
    CHECK_SIZE(VkMemoryAllocateInfo, 32);
    CHECK_SIZE(VkMemoryAllocateFlagsInfo, 24);
    CHECK_SIZE(VkBufferDeviceAddressInfo, 24);
    CHECK_SIZE(VkShaderModuleCreateInfo, 40);
    CHECK_SIZE(VkPushConstantRange, 12);
    CHECK_SIZE(VkPipelineLayoutCreateInfo, 48);
    CHECK_SIZE(VkPipelineShaderStageCreateInfo, 48);
    CHECK_SIZE(VkComputePipelineCreateInfo, 96);
    CHECK_SIZE(VkCommandPoolCreateInfo, 24);
    CHECK_SIZE(VkCommandBufferAllocateInfo, 32);
    CHECK_SIZE(VkCommandBufferBeginInfo, 32);
    CHECK_SIZE(VkBufferCopy, 24);
    CHECK_SIZE(VkMemoryBarrier2, 48);
    CHECK_SIZE(VkDependencyInfo, 64);
    CHECK_SIZE(VkSemaphoreCreateInfo, 24);
    CHECK_SIZE(VkSemaphoreTypeCreateInfo, 32);
    CHECK_SIZE(VkSemaphoreWaitInfo, 40);
    CHECK_OFF(VkSemaphoreWaitInfo, pSemaphores, 24);
    CHECK_OFF(VkSemaphoreWaitInfo, pValues, 32);
    CHECK_SIZE(VkSemaphoreSubmitInfo, 48);
    CHECK_OFF(VkSemaphoreSubmitInfo, value, 24);
    CHECK_OFF(VkSemaphoreSubmitInfo, stageMask, 32);
    CHECK_SIZE(VkCommandBufferSubmitInfo, 32);
    CHECK_SIZE(VkSubmitInfo2, 64);
    CHECK_OFF(VkSubmitInfo2, signalSemaphoreInfoCount, 48);
    CHECK_OFF(VkSubmitInfo2, pSignalSemaphoreInfos, 56);
    CHECK_SIZE(VkQueryPoolCreateInfo, 32);
    CHECK_SIZE(VkCooperativeMatrixPropertiesKHR, 56);
    CHECK_SIZE(VkPipelineExecutablePropertiesKHR, 536);
    CHECK_SIZE(VkPipelineExecutableStatisticKHR, 544);
    return errs ? 1 : 0;
}
`

func TestVulkanABIStructLayouts(t *testing.T) {
	cc, err := exec.LookPath("cc")
	if err != nil {
		cc, err = exec.LookPath("gcc")
		if err != nil {
			t.Skip("C compiler not available")
		}
	}
	cwd, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	tmp := t.TempDir()
	srcPath := filepath.Join(tmp, "abi_check.c")
	binPath := filepath.Join(tmp, "abi_check")
	if err := os.WriteFile(srcPath, []byte(abiCheckC), 0o600); err != nil {
		t.Fatal(err)
	}
	buildCmd := exec.CommandContext(context.Background(), cc, "-I"+cwd, "-Wall", "-Wextra", "-o", binPath, srcPath)
	if out, err := buildCmd.CombinedOutput(); err != nil {
		t.Fatalf("compile abi_check.c: %v\n%s", err, string(out))
	}
	runCmd := exec.CommandContext(context.Background(), binPath)
	if out, err := runCmd.CombinedOutput(); err != nil {
		t.Fatalf("vk_abi.h layout check failed: %v\n%s", err, string(out))
	}
}

func TestVulkanLoaderProcCoverage(t *testing.T) {
	hdrBytes, err := os.ReadFile("vk_loader.h")
	if err != nil {
		t.Fatal(err)
	}
	srcBytes, err := os.ReadFile("vk_loader.c")
	if err != nil {
		t.Fatal(err)
	}

	hdr := string(hdrBytes)
	src := string(srcBytes)

	start := strings.Index(hdr, "typedef struct soku_vk_ctx {")
	end := strings.Index(hdr[start:], "} soku_vk_ctx;")
	if start < 0 || end < 0 {
		t.Fatal("could not locate soku_vk_ctx in vk_loader.h")
	}
	body := hdr[start : start+end]

	reFnPtr := regexp.MustCompile(`\(\*([A-Za-z0-9_]+)\)\(`)
	matches := reFnPtr.FindAllStringSubmatch(body, -1)
	if len(matches) == 0 {
		t.Fatal("no function pointer fields found in soku_vk_ctx")
	}

	var missing []string
	for _, m := range matches {
		fn := m[1]
		reAssign := regexp.MustCompile(`ctx->` + regexp.QuoteMeta(fn) + `\s*=`)
		loaded := strings.Contains(src, "LOAD_INST("+fn+")") ||
			strings.Contains(src, "LOAD_DEV("+fn+")") ||
			reAssign.MatchString(src)
		if !loaded {
			missing = append(missing, fn)
		}
	}
	sort.Strings(missing)
	if len(missing) > 0 {
		t.Errorf("soku_vk_ctx function pointers never loaded in vk_loader.c: %v", missing)
	}
	t.Logf("verified %d Vulkan function pointers in soku_vk_ctx", len(matches))
}

func TestVulkanABIMatchesSystemHeaderIfPresent(t *testing.T) {
	const sysHeader = "/usr/include/vulkan/vulkan_core.h"
	if _, err := os.Stat(sysHeader); err != nil {
		t.Skip("system vulkan_core.h not installed")
	}
	cc, err := exec.LookPath("cc")
	if err != nil {
		cc, err = exec.LookPath("gcc")
		if err != nil {
			t.Skip("C compiler not available")
		}
	}
	cwd, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	// Verify matching sizeof/offsetof between vk_abi.h and system vulkan_core.h in separate TUs.
	tmp := t.TempDir()
	probe := `#include <stddef.h>
#include <stdio.h>
#ifdef USE_SYS_VK
#include <vulkan/vulkan_core.h>
#else
#include "vk_abi.h"
#endif
int main(void) {
    printf("%zu %zu %zu %zu %zu %zu %zu\n",
        sizeof(VkApplicationInfo),
        offsetof(VkApplicationInfo, apiVersion),
        sizeof(VkPhysicalDeviceProperties),
        sizeof(VkMemoryAllocateFlagsInfo),
        sizeof(VkSubmitInfo2),
        sizeof(VkCooperativeMatrixPropertiesKHR),
        sizeof(VkPipelineExecutableStatisticKHR));
    return 0;
}
`
	src := filepath.Join(tmp, "probe.c")
	if err := os.WriteFile(src, []byte(probe), 0o600); err != nil {
		t.Fatal(err)
	}
	run := func(name string, extra ...string) string {
		bin := filepath.Join(tmp, name)
		args := append([]string{"-I" + cwd, "-o", bin, src}, extra...)
		if out, err := exec.CommandContext(context.Background(), cc, args...).CombinedOutput(); err != nil {
			t.Fatalf("compile %s: %v\n%s", name, err, string(out))
		}
		out, err := exec.CommandContext(context.Background(), bin).Output()
		if err != nil {
			t.Fatalf("run %s: %v", name, err)
		}
		return strings.TrimSpace(string(out))
	}
	ours := run("ours")
	sys := run("sys", "-DUSE_SYS_VK")
	if ours != sys {
		t.Fatalf("ABI mismatch between vk_abi.h (%q) and %s (%q)", ours, sysHeader, sys)
	}
}
