# sokuyaku

`pfnet/plamo-3-translate-{0.8b,2b,8b}-GGUF`（`Q4_K_M`）に特化した Linux ネイティブ Vulkan 推論エンジン・翻訳 CLI です。

- **`sokuyaku serve`**: raw `POST /v1/completions` / `GET /v1/models` を提供する常駐 HTTP サーバ（ブラウザ拡張 `sakutto` Local server backend 互換）
- **`sokuyaku` CLI**: 標準入力・URL・ローカルファイルを翻訳して標準出力またはファイルへ出力

推論コアは外部 Go モジュール依存ゼロで、ビルド時の Vulkan SDK・`glslc`・ROCm SDK も不要です（`libvulkan.so.1` を実行時に動的ロードし、SPIR-V 1.6 を純 Go で生成）。

## 動作要件

- Linux（x86-64）および Vulkan 1.3 以上対応ドライバ（`libvulkan.so.1`）
- Subgroup Size 32（Wave32 / Warp 32）・Buffer Device Address・Vulkan Memory Model・Synchronization2 対応 GPU
- ビルド時：Go 1.26 以上、C コンパイラ（`gcc` 等）
- モデル取得時：`uv`（`uvx hf download` を使用する場合）

## セットアップ

### 1. バイナリのインストール

```bash
go install github.com/sasasin/sokuyaku/cmd/sokuyaku@latest
```

手元のクローンからインストールする場合：

```bash
go install ./cmd/sokuyaku
```

### 2. モデルのダウンロード

利用したいサイズの `Q4_K_M` モデルを `uvx hf download` で取得します。既定モデルは `0.8b` です。

```bash
# 0.8B (約 0.57 GB, 既定)
uvx hf download pfnet/plamo-3-translate-0.8b-GGUF plamo-3-translate-0.8b-Q4_K_M.gguf

# 2B (約 1.81 GB)
uvx hf download pfnet/plamo-3-translate-2b-GGUF plamo-3-translate-2b-Q4_K_M.gguf

# 8B (約 5.28 GB)
uvx hf download pfnet/plamo-3-translate-8b-GGUF plamo-3-translate-8b-Q4_K_M.gguf
```

`sokuyaku` は Hugging Face の既定キャッシュ（`$HF_HOME/hub` または `~/.cache/huggingface/hub`）を自動探索します。任意のディレクトリに置く場合は `--local-dir ./models` 等で保存し、環境変数 `SOKUYAKU_MODEL_DIR` または `--model-dir` で指定してください。

## 使い方

```bash
# 標準入力から日本語へ翻訳（既定動作、翻訳元言語は自動検出）
echo "The sensor did not respond within the timeout window." | sokuyaku

# 言語・文体・モデルサイズ・出力ファイル指定
echo "Hello world." | sokuyaku --model 2b --from en --to ja --form plain -o out.txt
echo "こんにちは。" | sokuyaku --model 8b --to en --output out_en.txt
echo "Software performance engineering starts with reliable measurement." | sokuyaku --model 8b --draft-model 0.8b

# ローカルファイル / URL 翻訳（HTML / TXT / Markdown 自動判定、コードブロック・画像・インラインコード保持）
sokuyaku README.md -o README.ja.md
sokuyaku https://example.com/article.html --format same -o article.ja.html
sokuyaku https://example.com/article.html --format markdown -o article.ja.md
sokuyaku article.md --max-batch 8 -o article.ja.md

# ステージ別プロファイル・pprof 出力
echo "Hello world." | sokuyaku --profile --cpuprofile cpu.prof --memprofile mem.prof

# HTTP サーバ常駐起動（sakutto Local server backend 互換）
sokuyaku serve --model 0.8b --listen 127.0.0.1:8080
sokuyaku serve --model 8b --draft-model 0.8b --listen 127.0.0.1:8080
sokuyaku serve --model 8b --lazy-load --idle-unload 300 --listen 127.0.0.1:8080

# 環境診断（Vulkan デバイス・Compute POST・モデル自動探索の確認）
sokuyaku doctor

# 環境指紋を記録しつつ診断
sokuyaku doctor --record-env

# モデル・GPU の明示指定
sokuyaku doctor --model 0.8b --model-dir ./models --gpu 0
sokuyaku doctor --model-path ./plamo-3-translate-0.8b-Q4_K_M.gguf

# バージョン・ヘルプ表示
sokuyaku --version
sokuyaku --help
```

### `sakutto` との連携

ブラウザ拡張 `sakutto` の Local server backend の接続先に `http://127.0.0.1:8080/v1` を指定し、`sokuyaku serve --model 0.8b` を起動しておきます。

### 主なオプション

- `--model`: 使用するモデルサイズ（`0.8b` 既定 / `2b` / `8b`）
- `--draft-model`: Speculative Decoding 用のドラフトモデルサイズ（`0.8b` / `2b` / `8b` / `none`、既定: 無効。Greedy 一致保証、CLI・`serve` 連続バッチ対応）
- `--model-dir`: GGUF モデル探索ディレクトリ
- `--model-path`: GGUF モデルファイルを直接指定
- `--gpu`: 使用する Vulkan GPU（デバイス番号または名称の部分一致）
- `--from`: 翻訳元言語コード（省略時は自動検出）
- `--to`: 翻訳先言語コード（既定: `ja`）
- `--form`: 日本語出力の文体（`plain` / `polite`）
- `--format`: 出力形式（`same` 既定 / `markdown`）
- `-o`, `--output`: 翻訳結果の出力先ファイルパス（省略時は標準出力）
- `--max-tokens`: 最大生成トークン数（既定: `2048`）
- `--max-batch`: ドキュメント翻訳・`serve` の最大並列バッチ数（`1..64`、既定: `8`）
- `--listen`: `serve` の待受アドレス（既定: `127.0.0.1:8080`）
- `--lazy-load`: `serve` 起動時にモデルをロードせず、初回リクエスト時にロードする
- `--idle-unload`: `serve` で無通信が指定秒数続いたらモデルを解放する（`0` で無効、既定: `0`）
- `--ctx`: 最大コンテキスト長（既定: `16384`）
- `--profile`: 実行後にステージ別プロファイルを標準エラーへ出力
- `--cpuprofile`: Go CPU プロファイル出力先（任意）
- `--memprofile`: Go ヒーププロファイル出力先（任意）
- `--pprof-addr`: `serve` 時に `net/http/pprof` を待ち受けるアドレス（任意）
- `--record-env`: `doctor` 実行時に環境指紋を `verifylogs/last_verified_env.json` に記録
- `--version`: バージョン表示
- `-h`, `--help`: ヘルプ表示

### 環境変数

- `SOKUYAKU_MODEL_DIR`: GGUF モデル探索ディレクトリ
- `SOKUYAKU_GPU`: 使用する Vulkan GPU（デバイス番号または名称の部分一致）
- `HF_HOME`: Hugging Face キャッシュ基点ディレクトリ

## ライセンス

`sokuyaku` 本体は MIT License（[LICENSE](LICENSE)）です。PLaMo 3 Translate のモデル重みは PLaMo Community License の下で配布されており、本リポジトリには含まれません。第三者仕様・互換実装については [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) を参照してください。
