package main

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"os"
	"os/signal"
	"strings"
	"syscall"
	"time"

	"github.com/sasasin/sokuyaku/internal/engine"
	"github.com/sasasin/sokuyaku/internal/modelpath"
	"github.com/sasasin/sokuyaku/internal/profile"
	"github.com/sasasin/sokuyaku/internal/server"
	"github.com/sasasin/sokuyaku/internal/vk"
)

func resolveServeModelPath(opts cliOpts) (string, error) {
	targetPath, err := modelpath.Resolve(modelpath.Options{
		Size:      opts.model,
		ModelPath: opts.modelPath,
		ModelDir:  opts.modelDir,
	})
	if err != nil {
		return "", err
	}
	if opts.draftModel != "" {
		if _, err := modelpath.Resolve(modelpath.Options{
			Size:     opts.draftModel,
			ModelDir: opts.modelDir,
		}); err != nil {
			return "", err
		}
	}
	return targetPath, nil
}

func validateServeGPU(gpuOpt string) error {
	gpuSpec := gpuOpt
	if gpuSpec == "" {
		gpuSpec = os.Getenv("SOKUYAKU_GPU")
	}
	devs, err := vk.ListDevices()
	if err != nil {
		return fmt.Errorf("GPU check failed: %w", err)
	}
	if strings.TrimSpace(gpuSpec) != "" {
		idx, err := vk.ResolveDeviceIndex(devs, gpuSpec)
		if err != nil {
			return fmt.Errorf("GPU check failed: %w", err)
		}
		for _, d := range devs {
			if d.Index == idx {
				if !d.Supported {
					return fmt.Errorf("GPU [%d] %s is unsupported: %s", d.Index, d.Name, d.Reason)
				}
				return nil
			}
		}
		return fmt.Errorf("GPU index %d not found", idx)
	}
	for _, d := range devs {
		if d.Supported {
			return nil
		}
	}
	return errors.New("no supported Vulkan GPU found")
}

func buildSpeculativeServeBackend(opts cliOpts) (server.Backend, func(), error) {
	fmt.Fprintf(os.Stderr, "loading target=%s draft=%s ...\n", opts.model, opts.draftModel)
	se, err := loadSpeculativeFromOpts(opts, true)
	if err != nil {
		return nil, nil, fmt.Errorf("engine init failed: %w", err)
	}
	lp := se.LoadProfile()
	loadMS := lp.ModelOpenMS + lp.TokenizerBuildMS + lp.PipelineBuildMS + lp.WeightUploadMS
	if opts.maxBatch > 1 {
		sched := engine.NewSpeculativeBatchScheduler(se)
		fmt.Fprintf(os.Stderr, "ready on %s (gpu=%s, speculative=%s->%s, max_batch=%d, load=%.1f ms)\n",
			opts.listen, se.Target().GPUName(), opts.draftModel, opts.model, sched.MaxBatch(), loadMS)
		cleanup := func() {
			sched.Close()
			se.Close()
		}
		return server.NewSpeculativeBatchBackend(sched, opts.model), cleanup, nil
	}
	fmt.Fprintf(os.Stderr, "ready on %s (gpu=%s, speculative=%s->%s, load=%.1f ms)\n",
		opts.listen, se.Target().GPUName(), opts.draftModel, opts.model, loadMS)
	return server.NewSpeculativeBackend(se, opts.model), se.Close, nil
}

func loadServeBackend(opts cliOpts, targetPath string) (server.Backend, func(), error) {
	if opts.draftModel != "" {
		return buildSpeculativeServeBackend(opts)
	}
	fmt.Fprintf(os.Stderr, "loading %s ...\n", targetPath)
	eng, err := engine.LoadModel(engine.Options{
		ModelPath:         targetPath,
		GPUSpec:           opts.gpu,
		MaxContext:        opts.maxCtx,
		MaxBatch:          opts.maxBatch,
		EnablePrefixCache: true,
	})
	if err != nil {
		return nil, nil, fmt.Errorf("engine init failed: %w", err)
	}
	sched := engine.NewBatchScheduler(eng)
	lp := eng.LoadProfile()
	fmt.Fprintf(os.Stderr, "ready on %s (gpu=%s, max_batch=%d, load=%.1f ms)\n",
		opts.listen, eng.GPUName(), eng.MaxBatch,
		lp.ModelOpenMS+lp.TokenizerBuildMS+lp.PipelineBuildMS+lp.WeightUploadMS)
	cleanup := func() {
		sched.Close()
		eng.Close()
	}
	return server.NewSchedulerBackend(sched, opts.model), cleanup, nil
}

func initServeBackend(opts cliOpts, targetPath string) (server.Backend, func(), error) {
	useManaged := opts.lazyLoad || opts.idleUnload > 0
	if !useManaged {
		return loadServeBackend(opts, targetPath)
	}
	maxConc := max(1, opts.maxBatch)
	if opts.draftModel != "" && opts.maxBatch <= 1 {
		maxConc = 1
	}
	mb, err := server.NewManagedBackend(server.ManagedConfig{
		ModelIDs:       server.ModelIDsForSize(opts.model),
		MaxContext:     opts.maxCtx,
		MaxConcurrency: maxConc,
		LazyLoad:       opts.lazyLoad,
		IdleUnload:     time.Duration(opts.idleUnload) * time.Second,
		Load: func() (server.Backend, func(), error) {
			return loadServeBackend(opts, targetPath)
		},
		OnUnload: func(d time.Duration) {
			fmt.Fprintf(os.Stderr, "idle timeout (%ds), unloading model\n", int(d/time.Second))
		},
	})
	if err != nil {
		return nil, nil, err
	}
	switch {
	case opts.lazyLoad && opts.idleUnload > 0:
		fmt.Fprintf(os.Stderr, "ready on %s (model=%s, max_batch=%d, lazy-load, idle-unload=%ds)\n",
			opts.listen, opts.model, maxConc, opts.idleUnload)
	case opts.lazyLoad:
		fmt.Fprintf(os.Stderr, "ready on %s (model=%s, max_batch=%d, lazy-load)\n",
			opts.listen, opts.model, maxConc)
	default:
		fmt.Fprintf(os.Stderr, "idle-unload enabled (%ds)\n", opts.idleUnload)
	}
	return mb, mb.Close, nil
}

func runServe(opts cliOpts) int {
	var pprofSrv *http.Server
	if opts.pprofAddr != "" {
		pprofSrv = profile.StartPprofServer(opts.pprofAddr)
		fmt.Fprintf(os.Stderr, "pprof listening on http://%s/debug/pprof/\n", opts.pprofAddr)
	}

	targetPath, err := resolveServeModelPath(opts)
	if err != nil {
		fmt.Fprintf(os.Stderr, "ERROR: %v\n", err)
		return 1
	}
	if opts.lazyLoad {
		if err := validateServeGPU(opts.gpu); err != nil {
			fmt.Fprintf(os.Stderr, "ERROR: %v\n", err)
			return 1
		}
	}

	backend, cleanup, err := initServeBackend(opts, targetPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "ERROR: %v\n", err)
		return 1
	}
	defer cleanup()

	srv := &http.Server{
		Addr:              opts.listen,
		Handler:           server.New(backend),
		ReadHeaderTimeout: 10 * time.Second,
	}

	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, syscall.SIGINT, syscall.SIGTERM)
	errCh := make(chan error, 1)
	go func() {
		errCh <- srv.ListenAndServe()
	}()

	select {
	case sig := <-sigCh:
		fmt.Fprintf(os.Stderr, "received %s, shutting down...\n", sig)
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_ = srv.Shutdown(ctx)
		if pprofSrv != nil {
			_ = pprofSrv.Shutdown(ctx)
		}
		return 0
	case err := <-errCh:
		if err != nil && !errors.Is(err, http.ErrServerClosed) {
			fmt.Fprintf(os.Stderr, "ERROR: server failed: %v\n", err)
			return 1
		}
		return 0
	}
}
