package main

import (
	"fmt"
	"os"
	"strconv"
	"strings"
)

// version is optionally set at link time via -ldflags "-X main.version=v0.1.0".
var version = "dev"

type cliOpts struct {
	subcmd    string
	model     string
	modelDir  string
	modelPath string
	gpu       string
	listen    string
	maxCtx    int
	pprofAddr string
	recordEnv bool
	version   bool
	help      bool
}

func printUsage() {
	fmt.Fprintf(os.Stderr, `使い方: sokuyaku [サブコマンド] [オプション]

サブコマンド:
  serve                    raw POST /v1/completions 対応の HTTP サーバを常駐起動する（sakutto 互換）
  doctor                   Vulkan デバイス・Compute POST・モデル検出を確認する

オプション:
  --model SIZE             使用するモデルサイズ: 0.8b（既定）| 2b | 8b
  --model-dir PATH         GGUF モデルのあるディレクトリ（既定: SOKUYAKU_MODEL_DIR または HF キャッシュ自動探索）
  --model-path PATH        GGUF モデルファイルを直接指定する
  --gpu SPEC               使用する Vulkan GPU（デバイス番号または名称の部分一致。既定: SOKUYAKU_GPU または自動選択）
  --listen ADDR            serve の待受アドレス（既定: 127.0.0.1:8080）
  --ctx N                  最大コンテキスト長（既定: 16384）
  --pprof-addr ADDR        serve 時に net/http/pprof を待ち受けるアドレス（任意）
  --record-env             doctor 実行時に環境指紋を verifylogs/last_verified_env.json へ記録する
  --version                バージョン情報を表示して終了する
  -h, --help               このヘルプを表示して終了する
`)
}

func applyFlag(opts *cliOpts, name string, getVal func() (string, error)) error {
	var err error
	switch name {
	case "--model":
		opts.model, err = getVal()
	case "--model-dir":
		opts.modelDir, err = getVal()
	case "--model-path":
		opts.modelPath, err = getVal()
	case "--gpu":
		opts.gpu, err = getVal()
	case "--listen":
		opts.listen, err = getVal()
	case "--ctx":
		var raw string
		if raw, err = getVal(); err == nil {
			var n int
			if n, err = strconv.Atoi(raw); err != nil || n <= 0 {
				return fmt.Errorf("不正な --ctx 値: %s", raw)
			}
			opts.maxCtx = n
		}
	case "--pprof-addr":
		opts.pprofAddr, err = getVal()
	case "--record-env":
		opts.recordEnv = true
	case "--version":
		opts.version = true
	case "-h", "--help":
		opts.help = true
	default:
		return fmt.Errorf("不明なオプション: %s", name)
	}
	return err
}

func parseArgs(args []string) (cliOpts, error) {
	opts := cliOpts{model: "0.8b", listen: "127.0.0.1:8080", maxCtx: 16384}
	for i := 0; i < len(args); i++ {
		arg := args[i]
		if !strings.HasPrefix(arg, "-") || arg == "-" {
			if opts.subcmd == "" && (arg == "doctor" || arg == "serve") {
				opts.subcmd = arg
				continue
			}
			return opts, fmt.Errorf("不明な引数: %s", arg)
		}
		name, val, hasEq := strings.Cut(arg, "=")
		getVal := func() (string, error) {
			if hasEq {
				return val, nil
			}
			if i+1 >= len(args) {
				return "", fmt.Errorf("オプション %s には値が必要です", name)
			}
			i++
			return args[i], nil
		}
		if err := applyFlag(&opts, name, getVal); err != nil {
			return opts, err
		}
	}
	return opts, nil
}

func run(args []string) int {
	opts, err := parseArgs(args)
	if err != nil {
		fmt.Fprintf(os.Stderr, "ERROR: %v\n", err)
		printUsage()
		return 2
	}
	if opts.help {
		printUsage()
		return 0
	}
	if opts.version {
		fmt.Printf("sokuyaku %s\n", version)
		return 0
	}
	switch opts.subcmd {
	case "doctor":
		return runDoctor(opts)
	case "serve":
		return runServe(opts)
	default:
		printUsage()
		return 0
	}
}

func main() {
	os.Exit(run(os.Args[1:]))
}
