package main

import (
	"fmt"
	"os"
	"strconv"
	"strings"

	"github.com/sasasin/sokuyaku/internal/engine"
)

// version is optionally set at link time via -ldflags "-X main.version=v0.1.0".
var version = "dev"

type cliOpts struct {
	subcmd      string
	model       string
	draftModel  string
	modelDir    string
	modelPath   string
	gpu         string
	listen      string
	maxCtx      int
	pprofAddr   string
	from        string
	to          string
	form        string
	format      string
	input       string
	output      string
	maxTokens   int
	maxBatch    int
	lazyLoad    bool
	idleUnload  int
	showProfile bool
	cpuProfile  string
	memProfile  string
	recordEnv   bool
	version     bool
	help        bool
}

func printUsage() {
	fmt.Fprintf(os.Stderr, `使い方: sokuyaku [サブコマンド] [オプション] [入力URLまたはファイルパス]

サブコマンド:
  translate                入力（stdin / URL / ローカルファイル）を翻訳して標準出力またはファイルへ出力する（既定動作）
  serve                    raw POST /v1/completions 対応の HTTP サーバを常駐起動する（sakutto 互換）
  doctor                   Vulkan デバイス・Compute POST・モデル検出を確認する

オプション:
  --model SIZE             使用するモデルサイズ: 0.8b（既定）| 2b | 8b
  --draft-model SIZE       Speculative Decoding 用のドラフトモデルサイズ: 0.8b | 2b | 8b | none（既定: 無効）
  --model-dir PATH         GGUF モデルのあるディレクトリ（既定: SOKUYAKU_MODEL_DIR または HF キャッシュ自動探索）
  --model-path PATH        GGUF モデルファイルを直接指定する
  --gpu SPEC               使用する Vulkan GPU（デバイス番号または名称の部分一致。既定: SOKUYAKU_GPU または自動選択）
  --from LANG              翻訳元言語コード（省略時は自動検出）
  --to LANG                翻訳先言語コード（既定: ja）
  --form STYLE             日本語出力の文体: plain | polite
  --format FMT             出力形式: same（既定）| markdown
  -o, --output PATH        翻訳結果の出力先ファイルパス（省略時は標準出力）
  --max-tokens N           最大生成トークン数（既定: 2048）
  --max-batch N            ドキュメント翻訳・serve の最大並列バッチ数: 1..64（既定: 8）
  --listen ADDR            serve の待受アドレス（既定: 127.0.0.1:8080）
  --lazy-load              serve 起動時にモデルをロードせず、初回リクエスト時にロードする
  --idle-unload SEC        serve で無通信が SEC 秒続いたらモデルを解放する（0 で無効、既定: 0）
  --ctx N                  最大コンテキスト長（既定: 16384）
  --profile                実行後にステージ別プロファイルを標準エラーへ出力する
  --cpuprofile PATH        Go CPU プロファイルを書き出すファイルパス（任意）
  --memprofile PATH        Go ヒーププロファイルを書き出すファイルパス（任意）
  --pprof-addr ADDR        serve 時に net/http/pprof を待ち受けるアドレス（任意）
  --record-env             doctor 実行時に環境指紋を verifylogs/last_verified_env.json へ記録する
  --version                バージョン情報を表示して終了する
  -h, --help               このヘルプを表示して終了する
`)
}

func parsePositiveInt(flagName string, getVal func() (string, error)) (int, error) {
	raw, err := getVal()
	if err != nil {
		return 0, err
	}
	n, err := strconv.Atoi(raw)
	if err != nil || n <= 0 {
		return 0, fmt.Errorf("不正な %s 値: %s", flagName, raw)
	}
	return n, nil
}

func parseNonNegativeInt(flagName string, getVal func() (string, error)) (int, error) {
	raw, err := getVal()
	if err != nil {
		return 0, err
	}
	n, err := strconv.Atoi(raw)
	if err != nil || n < 0 {
		return 0, fmt.Errorf("不正な %s 値: %s（0 以上の整数を指定してください）", flagName, raw)
	}
	return n, nil
}

func parseBoundedInt(flagName string, minVal, maxVal int, getVal func() (string, error)) (int, error) {
	raw, err := getVal()
	if err != nil {
		return 0, err
	}
	n, err := strconv.Atoi(raw)
	if err != nil || n < minVal || n > maxVal {
		return 0, fmt.Errorf("不正な %s 値: %s（%d..%d の整数を指定してください）", flagName, raw, minVal, maxVal)
	}
	return n, nil
}

func parseDraftModel(getVal func() (string, error)) (string, error) {
	raw, err := getVal()
	if err != nil {
		return "", err
	}
	switch raw {
	case "0.8b", "2b", "8b":
		return raw, nil
	case "none":
		return "", nil
	default:
		return "", fmt.Errorf("不正な --draft-model 値: %s（0.8b | 2b | 8b | none を指定してください）", raw)
	}
}

func applyFlag(opts *cliOpts, name string, getVal func() (string, error)) error {
	var err error
	switch name {
	case "--model":
		opts.model, err = getVal()
	case "--draft-model":
		opts.draftModel, err = parseDraftModel(getVal)
	case "--model-dir":
		opts.modelDir, err = getVal()
	case "--model-path":
		opts.modelPath, err = getVal()
	case "--gpu":
		opts.gpu, err = getVal()
	case "--listen":
		opts.listen, err = getVal()
	case "--lazy-load":
		opts.lazyLoad = true
	case "--idle-unload":
		opts.idleUnload, err = parseNonNegativeInt("--idle-unload", getVal)
	case "--ctx":
		opts.maxCtx, err = parsePositiveInt("--ctx", getVal)
	case "--from":
		opts.from, err = getVal()
	case "--to":
		opts.to, err = getVal()
	case "--form":
		opts.form, err = getVal()
	case "--format":
		opts.format, err = getVal()
	case "-o", "--output":
		opts.output, err = getVal()
	case "--max-tokens":
		opts.maxTokens, err = parsePositiveInt("--max-tokens", getVal)
	case "--max-batch":
		opts.maxBatch, err = parseBoundedInt("--max-batch", 1, engine.MaxBatchLimit, getVal)
	case "--profile":
		opts.showProfile = true
	case "--cpuprofile":
		opts.cpuProfile, err = getVal()
	case "--memprofile":
		opts.memProfile, err = getVal()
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
	opts := cliOpts{
		model:     "0.8b",
		listen:    "127.0.0.1:8080",
		maxCtx:    16384,
		to:        "ja",
		format:    "same",
		maxTokens: 2048,
		maxBatch:  8,
	}
	for i := 0; i < len(args); i++ {
		arg := args[i]
		if !strings.HasPrefix(arg, "-") || arg == "-" {
			if opts.subcmd == "" && (arg == "doctor" || arg == "serve" || arg == "translate") {
				opts.subcmd = arg
				continue
			}
			if opts.input == "" && opts.subcmd != "doctor" && opts.subcmd != "serve" {
				opts.input = arg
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
		return runTranslate(opts, os.Stdin, os.Stdout)
	}
}

func main() {
	os.Exit(run(os.Args[1:]))
}
