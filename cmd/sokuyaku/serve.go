package main

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/sasasin/sokuyaku/internal/engine"
	"github.com/sasasin/sokuyaku/internal/modelpath"
	"github.com/sasasin/sokuyaku/internal/profile"
	"github.com/sasasin/sokuyaku/internal/server"
)

func runServe(opts cliOpts) int {
	modelPath, err := modelpath.Resolve(modelpath.Options{
		Size:      opts.model,
		ModelPath: opts.modelPath,
		ModelDir:  opts.modelDir,
	})
	if err != nil {
		fmt.Fprintf(os.Stderr, "ERROR: %v\n", err)
		return 1
	}

	var pprofSrv *http.Server
	if opts.pprofAddr != "" {
		pprofSrv = profile.StartPprofServer(opts.pprofAddr)
		fmt.Fprintf(os.Stderr, "pprof listening on http://%s/debug/pprof/\n", opts.pprofAddr)
	}

	fmt.Fprintf(os.Stderr, "loading %s ...\n", modelPath)
	eng, err := engine.LoadModel(engine.Options{
		ModelPath:         modelPath,
		GPUSpec:           opts.gpu,
		MaxContext:        opts.maxCtx,
		MaxBatch:          engine.MaxBatchLimit,
		EnablePrefixCache: true,
	})
	if err != nil {
		fmt.Fprintf(os.Stderr, "ERROR: engine init failed: %v\n", err)
		return 1
	}
	defer eng.Close()

	sched := engine.NewBatchScheduler(eng)
	defer sched.Close()

	lp := eng.LoadProfile()
	fmt.Fprintf(os.Stderr, "ready on %s (gpu=%s, max_batch=%d, load=%.1f ms)\n",
		opts.listen, eng.GPUName(), eng.MaxBatch,
		lp.ModelOpenMS+lp.TokenizerBuildMS+lp.PipelineBuildMS+lp.WeightUploadMS)

	srv := &http.Server{
		Addr:              opts.listen,
		Handler:           server.New(server.NewSchedulerBackend(sched, opts.model)),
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
