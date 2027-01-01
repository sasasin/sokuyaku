# Go 静的コード品質ガイド

`sokuyaku` の Go コード品質基準・リンタ選定・リファクタリング時の検証手順を定めます。数値の正本は [`tools/verify/quality_limits.go`](../tools/verify/quality_limits.go) と [`.golangci.yml`](../.golangci.yml) に置きます。

---

## 1. 基本方針

- **除外ルール・`//nolint` を設けない**: リンタや構造監査の指摘は、除外設定や抑制コメントで回避せず、コードや構造を直して解消します。
- **推論コアの外部 Go 依存ゼロとの両立**: 常設の静的検査は Go 標準ツール（`gofmt -s`, `go vet`）と [`tools/verify`](../tools/verify/quality.go) の純 Go AST 検査で `gate --fast` に組み込み、`golangci-lint` v2 を単体 CLI として併用します。
- **安全ネットとセットで構造を整理する**: SPIR-V カーネルや推論ホットパスの分割は、SHA-256 バイナリ一致テストまたは品質・速度ゲートで無退行を確認しながら進めます。

---

## 2. ツールと選定基準

### 常設必須ゲート（`tools/verify gate --fast`）

- `gofmt -s` 差分ゼロ（`TestHygieneGofmt`）
- `go vet ./...`
- 純 Go 構造品質・禁止事項検査（`tools/verify/quality_test.go`）: `//nolint` ゼロ、`internal/` 本番 `fmt.Print*` ゼロ、ファイル長・関数 5 指標の上限検査、`.golangci.yml` ハードロック検査

### 単体 CLI リンタ（`golangci-lint` v2）

| 区分 | 対象 | 目的 |
|---|---|---|
| **有効化（17 リンタ）** | `govet`, `staticcheck`（`SA*`/`S1*`/`QF*`）, `errcheck`, `ineffassign`, `unused`, `errorlint`, `bodyclose`, `noctx`, `nilerr`, `unconvert`, `misspell`, `gocritic`, `revive`, `funlen`, `gocyclo`, `gocognit`, `nestif`（構造 4 リンタは本番コード対象） | 正確性・バグ予防・イディオム統一および構造複雑度上限を本番除外ルールなしで強制 |

### 意図的に採用しない検査と理由

| 検査 | 採用しない理由 |
|---|---|
| `govet` の `fieldalignment` | PushConstant や `vk_abi.h` 突合構造体のバイト配置契約を壊すため |
| `gosec` の `G103` (`unsafe`) / `G115`（整数幅変換） | Vulkan CGo ローダ・mmap・PushConstant 転送と構造的に衝突し、契約は `abi_test.go` と `pc_layout_test.go` で直接検証しているため |
| `mnd` | SPIR-V オペコード・GGML 量子化マスク・タイル定数と不適合のため |
| `revive` の `exported` 全強制 / `staticcheck` の `ST*` | `internal/` 主体のコードベースではノイズが大きいため |
| `gocritic` の `commentedOutCode` / `captLocal` / `dupSubExpr` / `uncheckedInlineErr` | 数式コメント、行列次元名（`M`/`N`/`K`/`B`/`T`）、CGo 展開コードで偽陽性を出すため |

---

## 3. 粒度別の構造・複雑度基準

### 本番コード（非 `*_test.go`）

| 粒度 | 指標 | 上限 | 備考 |
|---|---|---:|---|
| 関数 | 最大ネスト深度 | `4` | 早期リターン・ガード節・ヘルパ抽出で解消 |
| 関数 | 認知複雑度 | `25` | ネストと分岐の複合負荷 |
| 関数 | 循環複雑度 | `25` | フェーズ別・Op カテゴリ別の関数分割で解消 |
| 関数 | 関数行数 | `120` | `decl.Pos()`〜`decl.End()` の行数 |
| 関数 | 引数数 | `6` | 超過時は `Config` / `Args` 構造体へ集約 |
| ファイル | ファイル行数 | `1000` | 責務単位のファイル分割で解消 |
| ディレクティブ | `//nolint` | `0` | テストコードを含む全 `.go` で禁止 |
| ログ出力 | `internal/` の `fmt.Print*` | `0` | 本番 `internal/` のみ禁止（CLI `cmd/` は可） |

### テストコード（`*_test.go`）

- フォーマット（`gofmt -s`）・正確性系 13 リンタ・`//nolint` 禁止は本番と同一基準で適用します。
- 構造 4 リンタ（`funlen`, `gocyclo`, `gocognit`, `nestif`）と `tools/verify/quality_test.go` の構造上限は本番コードへ例外ゼロで適用します。

---

## 4. 確認コマンド

```bash
gofmt -s -l .
go vet ./...
go run ./tools/verify gate --fast
golangci-lint run ./...
```
