# AGENTS.md

`sokuyaku` で作業するエージェント向けの前提・制約・検証手順です。詳細は `docs/` 配下に委譲しています。

## 1. プロジェクト前提と非目標

- **対象特化**: `pfnet/plamo-3-translate-{0.8b,2b,8b}-GGUF`（`Q4_K_M`: 量子化型 `Q4_K` / `Q6_K` / `F32`）に特化した Linux ネイティブ Vulkan 推論エンジン & 翻訳 CLI（一次ターゲット: AMD Radeon AI PRO R9700 + Mesa RADV Vulkan）。
- **2 つのインターフェース**:
  - `sokuyaku serve`: raw `POST /v1/completions` / `GET /v1/models`（ブラウザ拡張 `sakutto` Local server backend 互換）
  - `sokuyaku` CLI: `stdin` / URL / ローカルファイルを受け取り、HTML / TXT / PDF / Markdown を自動判定して `stdout` または `-o` へ出力
- **外部 Go 依存の隔離**: 推論エンジン層（`internal/vk`, `internal/spirv`, `internal/gguf`, `internal/quant`, `internal/tokenizer`, `internal/pfml3`, `internal/oracle`, `internal/engine`, `internal/server`, `internal/profile`）は外部 Go モジュール依存ゼロを維持する。Phase 3 の `internal/docconv` のみ純 Go（CGO なし）の外部ライブラリを許可する。
- **ビルド時 SDK 不要**: Vulkan SDK ヘッダ・`glslc`・ROCm SDK を使わず、`dlopen("libvulkan.so.1")` と純 Go SPIR-V 1.6 直接生成を維持する。
- **歴史的経緯・旧名を書かない**: README・ドキュメント・コメントに過去実装との比較や別プロジェクト名を残さない（出典記載は `THIRD_PARTY_NOTICES.md` のみ）。

## 2. リポジトリ構成

- `cmd/sokuyaku`: 単一バイナリ CLI（既定翻訳・`serve`・`doctor`・`--version`）
- `internal/profile`: 軽量ステージ別プロファイラ（`SessionProfile`）と `runtime/pprof` ヘルパー
- `internal/vk`: `libvulkan.so.1` 動的ローダと ABI 契約検証
- `internal/spirv`: 純 Go SPIR-V 1.6 ビルダー・IR・カーネル群・`spirv-val`・PushConstant 一致・SHA-256 パリティ
- `internal/gguf`: GGUF v3 パーサ・mmap 読込・`PLaMo3Config` 抽出
- `internal/modelpath`: `--model-path` / `--model-dir` / `SOKUYAKU_MODEL_DIR` / Hugging Face キャッシュ自動探索
- `internal/engine`: Vulkan 静的メモリアリーナ・連続バッチ推論 (`B=1..8`)・FP16 CoopMat Prefill・PFML3 プレフィックス KV キャッシュ・10 ns `GPUProfiler` + RADV 静的統計
- `internal/tokenizer` / `internal/pfml3`: Aho-Corasick + reverse Viterbi トークナイザと PFML3 プロンプト整形
- `internal/quant` / `internal/oracle` / `internal/benchdata`: `Q4_K`/`Q6_K`/`F32` 参照実装・FP32 CPU オラクル・ベンチ用コーパス
- `internal/server`: `sakutto` 互換 HTTP サーバ (`GET /health`, `GET /v1/models`, raw `POST /v1/completions` SSE/非 SSE)
- `internal/docconv`: 純 Go・CGO なしの入力取得・形式自動判定・`goldmark` AST 保護翻訳・HTML/PDF/TXT 相互変換（外部依存はこのパッケージに限定）
- `tools/verify`: 排他ロック付き品質ゲート・ベンチマーク・差分集計ランナー（衛生・`short` ガード・3 層デッドコード・構造品質・クラッシュ検知）
- `docs/verification-guide.md`: 検証ポリシー・ベースライン・環境変数仕様・プロファイリング手順
- `docs/code-quality-guide.md`: Go 静的品質基準・リンタ選定・構造上限

## 3. 検証・計測コマンド

```bash
# 高速チェック（モデル・GPU 不要）
gofmt -s -l .
go vet ./...
go run ./tools/verify gate --fast
golangci-lint run ./...

# 環境更新後スモーク
go run ./tools/verify gate --env-check

# 品質ゲート（標準 / フル）
go run ./tools/verify gate
go run ./tools/verify gate --full

# ベンチマーク / フルスタックプロファイル
go run ./tools/verify bench
go run ./tools/verify bench --prof

# 集計・差分比較
go run ./tools/verify report
go run ./tools/verify report --diff verifylogs/<base> verifylogs/latest
```

## 4. GPU・テスト・品質・プロファイルルール

- **GPU テスト・ベンチマークは絶対に並列実行しない**（直列実行、`verifylogs/.lock` で排他、必ず `-count=1`）。
- `power1_cap`（基準計測 `275 W`）を明示指示なく変更しない。
- 性能比較は **同一 `power1_cap`・クリーン条件（`SOKUYAKU_GPUPROF=0`）** 同士で行う。`Overflow=true` の計測は比較に使わない。
- GPU または実モデルを必要とするテストには冒頭に `if testing.Short() { t.Skip(...) }` を必ず入れる（`short_guard_test.go` で強制）。
- 衛生・3 層デッドコード・静的品質ルール（`gofmt -s`、ローカル絶対パス禁止、旧名禁止、CLI↔`README.md` 同期、本番 `os.Getenv` 登録制、`Build*` / `spirv_val_test` / `Pipelines` 網羅、`//nolint` 禁止、`internal/` `fmt.Print*` 禁止、例外なしの構造上限、17 リンタ `.golangci.yml` ハードロック）は `gate --fast` で常時強制する。指摘を `//nolint` や本番除外ルール追加で回避しない。
- 山勘での高速化を禁止し、GPU 側は 10 ns `GPUProfiler` + RADV 静的統計、Go 側は `internal/profile` ステージ計測と `runtime/pprof` の実測に基づいて改善する。
- 最適化サイクルの区切りごとに引き算・衛生チェックを実施し、死蔵カーネル・実験用環境変数を残さない。
- 推測で数値を語らず、`verifylogs/` または実測ログに基づく値だけを報告する。

## 5. Git / PR / ライセンス運用

- 作業は `main` から作成した作業ブランチで行い、PR でマージする。
- PR・Issue のタイトルおよび本文は自然な日本語で書く。
- 他プロジェクト由来のコード・定数・仕様準拠実装を出入りさせた場合は `THIRD_PARTY_NOTICES.md` を更新する。
- `/models/`・`/verifylogs/`・`*.prof`・`*.trace.json`・`*.test` をコミットしない。
