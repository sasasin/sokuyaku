package engine

import (
	"fmt"
	"math"
	"sort"
	"strings"
	"sync"

	"github.com/sasasin/sokuyaku/internal/vk"
)

// PipelineStaticStat holds RADV compiler statistics queried via VK_KHR_pipeline_executable_properties.
type PipelineStaticStat struct {
	Name             string
	SubgroupSize     uint32
	SGPRs            int64
	VGPRs            int64
	SpilledSGPRs     int64
	SpilledVGPRs     int64
	CodeSize         int64
	LDSSize          int64
	ScratchSize      int64
	SubgroupsPerSIMD int64
	Instructions     int64
	VALU             int64
	SALU             int64
	VMEM             int64
	SMEM             int64
	VOPD             int64
	Latency          int64
	InvThroughput    int64
}

func applyPipelineStatField(st *PipelineStaticStat, name string, v int64) {
	switch name {
	case "SGPRs":
		st.SGPRs = v
	case "VGPRs":
		st.VGPRs = v
	case "Spilled SGPRs":
		st.SpilledSGPRs = v
	case "Spilled VGPRs":
		st.SpilledVGPRs = v
	case "Code size":
		st.CodeSize = v
	case "LDS size":
		st.LDSSize = v
	case "Scratch size":
		st.ScratchSize = v
	case "Subgroups per SIMD", "Max Waves":
		st.SubgroupsPerSIMD = v
	case "Instructions":
		st.Instructions = v
	case "VALU":
		st.VALU = v
	case "SALU":
		st.SALU = v
	case "VMEM":
		st.VMEM = v
	case "SMEM":
		st.SMEM = v
	case "VOPD":
		st.VOPD = v
	case "Latency":
		st.Latency = v
	case "Inverse Throughput":
		st.InvThroughput = v
	}
}

// CollectStaticStats queries RADV compiler statistics for all pipelines created by NewPipelines.
// Requires ctx.SetCapturePipelineStats(true) before calling NewPipelines(ctx).
func (p *Pipelines) CollectStaticStats() ([]PipelineStaticStat, error) {
	if p == nil || p.ctx == nil || !p.ctx.Info.HasPipelineExecProps {
		return nil, fmt.Errorf("VK_KHR_pipeline_executable_properties unavailable")
	}
	out := make([]PipelineStaticStat, 0, len(p.named))
	for _, pipe := range p.named {
		if pipe == nil || pipe.Handle == 0 {
			continue
		}
		raw, sgSize, err := p.ctx.GetPipelineStats(pipe)
		if err != nil {
			return nil, fmt.Errorf("get pipeline stats for %s: %w", pipe.Name, err)
		}
		st := PipelineStaticStat{Name: pipe.Name, SubgroupSize: sgSize}
		for _, s := range raw {
			applyPipelineStatField(&st, s.Name, int64(s.ValueFloat()))
		}
		out = append(out, st)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Name < out[j].Name })
	return out, nil
}

// FormatPipelineStatsTable formats RADV static pipeline statistics with L0-I$ (>32KB) and spill warnings.
func FormatPipelineStatsTable(stats []PipelineStaticStat) string {
	var b strings.Builder
	fmt.Fprintf(&b, "%-16s %4s %4s %5s %7s %6s %4s %5s %5s %5s %5s %5s %s\n",
		"Pipeline", "SGPR", "VGPR", "Spill", "CodeB", "LDSB", "W/SM", "Instr", "VALU", "VMEM", "SMEM", "VOPD", "Flags")
	fmt.Fprintf(&b, "%s\n", strings.Repeat("-", 102))
	for _, s := range stats {
		var flags []string
		if s.SpilledSGPRs > 0 || s.SpilledVGPRs > 0 || s.ScratchSize > 0 {
			flags = append(flags, fmt.Sprintf("SPILL(S=%d,V=%d,Scr=%d)", s.SpilledSGPRs, s.SpilledVGPRs, s.ScratchSize))
		}
		if s.CodeSize > 32768 {
			flags = append(flags, "L0I$>32KB")
		}
		if s.VGPRs > 128 && s.SubgroupsPerSIMD <= 4 {
			flags = append(flags, "LOW_OCC")
		}
		fmt.Fprintf(&b, "%-16s %4d %4d %5d %7d %6d %4d %5d %5d %5d %5d %5d %s\n",
			s.Name, s.SGPRs, s.VGPRs, s.SpilledSGPRs+s.SpilledVGPRs, s.CodeSize, s.LDSSize,
			s.SubgroupsPerSIMD, s.Instructions, s.VALU, s.VMEM, s.SMEM, s.VOPD, strings.Join(flags, ","))
	}
	return b.String()
}

// KernelAgg holds aggregated GPU timing metrics for a single kernel.
type KernelAgg struct {
	Name       string
	Calls      int64
	TotalUS    float64
	MinUS      float64
	MaxUS      float64
	TotalWGs   int64
	TotalFLOPs uint64
	TotalBytes uint64
}

// ScopeAgg holds aggregated GPU timing metrics per execution scope.
type ScopeAgg struct {
	Scope      string
	Dispatches int64
	TotalUS    float64
	TotalFLOPs uint64
	TotalBytes uint64
}

type pendingDispatch struct {
	name       string
	scope      string
	gx, gy, gz uint32
	startQ     uint32
	endQ       uint32
	flops      uint64
	bytes      uint64
}

type pendingCBSpan struct {
	scope  string
	firstQ uint32
	lastQ  uint32
}

// GPUProfiler is a 10 ns-precision Vulkan dispatch timestamp profiler.
// It implements vk.DispatchHook with zero overhead when not attached (ctx.Hook == nil).
type GPUProfiler struct {
	mu            sync.Mutex
	ctx           *vk.Context
	qp            *vk.QueryPool
	maxQueries    uint32
	periodNS      float64
	emitLabels    bool
	needsReset    bool
	nextQ         uint32
	activeCB      *vk.CommandBuffer
	curScope      string
	curFLOPs      uint64
	curBytes      uint64
	hasPrevTS     bool
	prevTSQ       uint32
	cbStartQ      uint32
	hasCBStart    bool
	overflowed    bool
	pending       []pendingDispatch
	cbSpans       []pendingCBSpan
	byKernel      map[string]*KernelAgg
	byScope       map[string]*ScopeAgg
	totalGPUUS    float64
	totalCBWallUS float64
	totalWallMS   float64
	totalFLOPs    uint64
	totalBytes    uint64
	totalBarriers int64
	totalCBs      int64
}

// NewGPUProfiler allocates a Vulkan timestamp QueryPool for dispatch-level profiling.
func NewGPUProfiler(ctx *vk.Context, maxQueries uint32) (*GPUProfiler, error) {
	if maxQueries == 0 {
		maxQueries = 32768
	}
	qp, err := ctx.CreateTimestampPool(maxQueries)
	if err != nil {
		return nil, err
	}
	return &GPUProfiler{
		ctx:        ctx,
		qp:         qp,
		maxQueries: maxQueries,
		periodNS:   float64(ctx.Info.TimestampPeriodNS),
		emitLabels: ctx.Info.HasDebugUtils,
		needsReset: true,
		byKernel:   make(map[string]*KernelAgg),
		byScope:    make(map[string]*ScopeAgg),
	}, nil
}

// Close detaches and releases the timestamp QueryPool.
func (p *GPUProfiler) Close() {
	if p == nil {
		return
	}
	if p.ctx != nil && p.ctx.Hook == p {
		p.ctx.Hook = nil
	}
	if p.ctx != nil && p.qp != nil {
		p.ctx.DestroyQueryPool(p.qp)
		p.qp = nil
	}
}

// Overflowed reports whether the query pool ran out of slots before Flush.
func (p *GPUProfiler) Overflowed() bool {
	if p == nil {
		return false
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.overflowed
}

// Reset clears aggregated timings and flags the query pool for reset on next BeginCB.
func (p *GPUProfiler) Reset() {
	if p == nil {
		return
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	p.pending = p.pending[:0]
	p.cbSpans = p.cbSpans[:0]
	p.byKernel = make(map[string]*KernelAgg)
	p.byScope = make(map[string]*ScopeAgg)
	p.totalGPUUS, p.totalCBWallUS, p.totalWallMS = 0, 0, 0
	p.totalFLOPs, p.totalBytes = 0, 0
	p.totalBarriers, p.totalCBs = 0, 0
	p.overflowed, p.needsReset, p.nextQ = false, true, 0
	p.activeCB, p.hasPrevTS, p.hasCBStart = nil, false, false
}

// SetDetail attaches roofline FLOPs/bytes to the next dispatch or copy.
func (p *GPUProfiler) SetDetail(flops, byteCount uint64) {
	if p == nil {
		return
	}
	p.mu.Lock()
	p.curFLOPs = flops
	p.curBytes = byteCount
	p.mu.Unlock()
}

// BeginCB starts timestamp recording on cb after vkBeginCommandBuffer.
func (p *GPUProfiler) BeginCB(cb *vk.CommandBuffer, scope string) {
	if p == nil || cb == nil {
		return
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	p.activeCB = cb
	p.curScope = scope
	p.curFLOPs, p.curBytes = 0, 0
	p.hasPrevTS, p.hasCBStart = false, false
	if p.needsReset {
		p.ctx.CmdResetQueries(cb, p.qp, 0, p.maxQueries)
		p.needsReset, p.nextQ = false, 0
	}
	if p.nextQ+2 <= p.maxQueries {
		q := p.nextQ
		p.nextQ++
		p.ctx.CmdWriteTimestamp(cb, vk.StageTopOfPipe, p.qp, q)
		p.prevTSQ, p.hasPrevTS = q, true
		p.cbStartQ, p.hasCBStart = q, true
	} else {
		p.overflowed = true
	}
	if p.emitLabels {
		p.ctx.CmdBeginLabel(cb, scope, 0.2, 0.6, 0.9)
	}
}

// EndCB closes timestamp recording on cb right before vkEndCommandBuffer.
func (p *GPUProfiler) EndCB(cb *vk.CommandBuffer) {
	if p == nil || cb == nil {
		return
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.activeCB != cb {
		return
	}
	if p.emitLabels {
		p.ctx.CmdEndLabel(cb)
	}
	if p.hasCBStart && p.hasPrevTS {
		p.cbSpans = append(p.cbSpans, pendingCBSpan{scope: p.curScope, firstQ: p.cbStartQ, lastQ: p.prevTSQ})
	}
	p.totalCBs++
	p.activeCB, p.hasPrevTS, p.hasCBStart = nil, false, false
	p.curFLOPs, p.curBytes = 0, 0
}

// BeforeDispatch implements vk.DispatchHook.
func (p *GPUProfiler) BeforeDispatch(cb *vk.CommandBuffer, pipe *vk.ComputePipeline, _, _, _ uint32) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.activeCB != cb {
		return
	}
	name := "unnamed"
	if pipe != nil && pipe.Name != "" {
		name = pipe.Name
	}
	if p.emitLabels {
		p.ctx.CmdBeginLabel(cb, name, 0.9, 0.5, 0.1)
	}
	if p.hasPrevTS {
		return
	}
	if p.nextQ+2 <= p.maxQueries {
		q := p.nextQ
		p.nextQ++
		p.ctx.CmdWriteTimestamp(cb, vk.StageBottomOfPipe, p.qp, q)
		p.prevTSQ, p.hasPrevTS = q, true
	} else {
		p.overflowed = true
	}
}

// AfterDispatch implements vk.DispatchHook.
func (p *GPUProfiler) AfterDispatch(cb *vk.CommandBuffer, pipe *vk.ComputePipeline, gx, gy, gz uint32) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.activeCB != cb {
		return
	}
	if p.emitLabels {
		p.ctx.CmdEndLabel(cb)
	}
	if !p.hasPrevTS || p.nextQ >= p.maxQueries {
		p.overflowed = true
		p.curFLOPs, p.curBytes = 0, 0
		return
	}
	startQ, endQ := p.prevTSQ, p.nextQ
	p.nextQ++
	p.ctx.CmdWriteTimestamp(cb, vk.StageBottomOfPipe, p.qp, endQ)
	p.prevTSQ, p.hasPrevTS = endQ, true
	name := "unnamed"
	if pipe != nil && pipe.Name != "" {
		name = pipe.Name
	}
	p.pending = append(p.pending, pendingDispatch{
		name: name, scope: p.curScope, gx: gx, gy: gy, gz: gz,
		startQ: startQ, endQ: endQ, flops: p.curFLOPs, bytes: p.curBytes,
	})
	p.curFLOPs, p.curBytes = 0, 0
}

// OnBarrier implements vk.DispatchHook.
func (p *GPUProfiler) OnBarrier(cb *vk.CommandBuffer) {
	p.mu.Lock()
	if p.activeCB == cb {
		p.totalBarriers++
	}
	p.mu.Unlock()
}

// OnCopyBuffer implements vk.DispatchHook.
func (p *GPUProfiler) OnCopyBuffer(cb *vk.CommandBuffer, size uint64) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.activeCB != cb {
		return
	}
	if !p.hasPrevTS || p.nextQ >= p.maxQueries {
		p.overflowed = true
		p.curFLOPs, p.curBytes = 0, 0
		return
	}
	startQ, endQ := p.prevTSQ, p.nextQ
	p.nextQ++
	p.ctx.CmdWriteTimestamp(cb, vk.StageBottomOfPipe, p.qp, endQ)
	p.prevTSQ, p.hasPrevTS = endQ, true
	bytes := p.curBytes
	if bytes == 0 {
		bytes = size * 2
	}
	p.pending = append(p.pending, pendingDispatch{
		name: "vkCmdCopyBuffer", scope: p.curScope,
		startQ: startQ, endQ: endQ, bytes: bytes,
	})
	p.curFLOPs, p.curBytes = 0, 0
}

func (p *GPUProfiler) recordPendingDispatch(d pendingDispatch, ts []uint64, usPerTick float64) {
	if int(d.endQ) >= len(ts) || int(d.startQ) >= len(ts) {
		return
	}
	var dt float64
	if ts[d.endQ] >= ts[d.startQ] {
		dt = float64(ts[d.endQ]-ts[d.startQ]) * usPerTick
	}
	p.totalGPUUS += dt
	p.totalFLOPs += d.flops
	p.totalBytes += d.bytes
	wgs := int64(d.gx) * int64(d.gy) * int64(d.gz)

	ko := p.byKernel[d.name]
	if ko == nil {
		ko = &KernelAgg{Name: d.name, MinUS: math.MaxFloat64}
		p.byKernel[d.name] = ko
	}
	ko.Calls++
	ko.TotalUS += dt
	ko.MinUS, ko.MaxUS = min(ko.MinUS, dt), max(ko.MaxUS, dt)
	ko.TotalWGs += wgs
	ko.TotalFLOPs += d.flops
	ko.TotalBytes += d.bytes

	sa := p.byScope[d.scope]
	if sa == nil {
		sa = &ScopeAgg{Scope: d.scope}
		p.byScope[d.scope] = sa
	}
	sa.Dispatches++
	sa.TotalUS += dt
	sa.TotalFLOPs += d.flops
	sa.TotalBytes += d.bytes
}

// Flush reads back completed timestamps and resets the query pool slot cursor.
func (p *GPUProfiler) Flush() error {
	if p == nil {
		return nil
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.nextQ == 0 {
		p.pending, p.cbSpans = p.pending[:0], p.cbSpans[:0]
		return nil
	}
	ts, err := p.ctx.GetTimestamps(p.qp, 0, p.nextQ)
	if err != nil {
		p.pending, p.cbSpans, p.nextQ, p.needsReset = p.pending[:0], p.cbSpans[:0], 0, true
		return err
	}
	usPerTick := p.periodNS / 1000.0
	for _, d := range p.pending {
		p.recordPendingDispatch(d, ts, usPerTick)
	}
	for _, sp := range p.cbSpans {
		if int(sp.lastQ) < len(ts) && int(sp.firstQ) < len(ts) && ts[sp.lastQ] >= ts[sp.firstQ] {
			p.totalCBWallUS += float64(ts[sp.lastQ]-ts[sp.firstQ]) * usPerTick
		}
	}
	p.pending, p.cbSpans, p.nextQ, p.needsReset = p.pending[:0], p.cbSpans[:0], 0, true
	return nil
}

// SetWallMS sets the outer wall-clock duration used to compute GPU/Wall utilization.
func (p *GPUProfiler) SetWallMS(wallMS float64) {
	if p == nil {
		return
	}
	p.mu.Lock()
	p.totalWallMS = wallMS
	p.mu.Unlock()
}

// KernelStats returns kernel aggregates sorted by total GPU time descending.
func (p *GPUProfiler) KernelStats() []KernelAgg {
	p.mu.Lock()
	defer p.mu.Unlock()
	out := make([]KernelAgg, 0, len(p.byKernel))
	for _, v := range p.byKernel {
		out = append(out, *v)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].TotalUS > out[j].TotalUS })
	return out
}

// FormatSummary renders dispatch timings and roofline metrics.
func (p *GPUProfiler) FormatSummary(title string, topN int) string {
	if topN <= 0 {
		topN = 20
	}
	kernels := p.KernelStats()
	p.mu.Lock()
	totGPU, totCBWall, wallMS := p.totalGPUUS/1000.0, p.totalCBWallUS/1000.0, p.totalWallMS
	totFLOPs, totBytes, barriers, cbs, ovf := p.totalFLOPs, p.totalBytes, p.totalBarriers, p.totalCBs, p.overflowed
	p.mu.Unlock()

	var b strings.Builder
	fmt.Fprintf(&b, "=== GPU Profile: %s ===\n", title)
	gpuUtil := 0.0
	if wallMS > 0 {
		gpuUtil = 100.0 * totGPU / wallMS
	}
	fmt.Fprintf(&b, "Wall=%.2f ms | GPU_DispatchSum=%.2f ms | GPU_CBWall=%.2f ms | GPU/Wall=%.1f%% | CBs=%d | Barriers=%d | GFLOPs=%.2f | Bytes=%.1f MB | Overflow=%v\n",
		wallMS, totGPU, totCBWall, gpuUtil, cbs, barriers, float64(totFLOPs)/1e9, float64(totBytes)/1e6, ovf)
	fmt.Fprintf(&b, "\n%-20s %6s %9s %6s %8s %8s %8s\n", "Kernel", "Calls", "GPU_ms", "Share", "Avg_us", "Min_us", "Max_us")
	for i, k := range kernels {
		if i >= topN {
			break
		}
		pct := 0.0
		if totGPU > 0 {
			pct = 100.0 * (k.TotalUS / 1000.0) / totGPU
		}
		fmt.Fprintf(&b, "%-20s %6d %9.2f %5.1f%% %8.1f %8.1f %8.1f\n",
			k.Name, k.Calls, k.TotalUS/1000.0, pct, k.TotalUS/float64(k.Calls), k.MinUS, k.MaxUS)
	}
	return b.String()
}
