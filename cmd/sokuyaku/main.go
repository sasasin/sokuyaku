package main

import (
	"fmt"
	"os"
	"strings"
)

// version is optionally set at link time via -ldflags "-X main.version=v0.1.0".
var version = "dev"

type cliOpts struct {
	version bool
	help    bool
}

func printUsage() {
	fmt.Fprintf(os.Stderr, `使い方: sokuyaku [オプション]

オプション:
  --version                バージョン情報を表示して終了する
  -h, --help               このヘルプを表示して終了する
`)
}

func parseArgs(args []string) (cliOpts, error) {
	var opts cliOpts
	for _, arg := range args {
		if !strings.HasPrefix(arg, "-") || arg == "-" {
			return opts, fmt.Errorf("不明な引数: %s", arg)
		}
		name, _, _ := strings.Cut(arg, "=")
		switch name {
		case "--version":
			opts.version = true
		case "-h", "--help":
			opts.help = true
		default:
			return opts, fmt.Errorf("不明なオプション: %s", name)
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
	printUsage()
	return 0
}

func main() {
	os.Exit(run(os.Args[1:]))
}
