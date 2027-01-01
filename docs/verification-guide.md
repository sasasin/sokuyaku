# 品質ゲート・ベンチマーク・プロファイル検証ガイド

`sokuyaku` の品質ゲートとベンチマークは、排他ロック付きランナー [`tools/verify`](../tools/verify/main.go) に統一しています。`.env` 自動読込（既存環境変数は非上書き）、衛生・`short` ガード・3 層デッドコード検知、Vulkan/SPIR-V 境界契約検証、クラッシュ/SIGSEGV トップフレーム検知、`verifylogs/` 保存、`summary.md` 生成・差分比較まで 1 コマンドで完結します。

---

## 1. 3 大品質ゲートと検証モード

| コマンド | モード | 用途 | 主な対象 |
| --- | --- | --- | --- |
| `go run ./tools/verify gate --fast` | `gate-fast` | 実装中の確認（モデル・GPU 不要） | `vet`, `short`（全単体・衛生・`short` ガード・3 層デッドコード・構造上限/`.golangci.yml` ハードロック・ABI/PushConstant/`spirv-val`/SHA-256 パリティ） |
| `go run ./tools/verify gate --env-check` | `gate-env-check` | ドライバ・Go・`spirv-val` 更新後の環境確認 | 環境指紋、`sokuyaku doctor`、`vet`、`short`、`vk`、`spirv` |
| `go run ./tools/verify gate` | `gate` | PR マージ前の標準品質ゲート | `gate --fast` + Vulkan / SPIR-V GPU テスト +（Phase 1 以降）トークナイザ / オラクル / `sakutto` 契約 E2E |
| `go run ./tools/verify gate --full` | `gate --full` | リリース前・長文 / 多モデル改修時 | 標準ゲート +（Phase 2 以降）0.8B / 2B / 8B 総合品質検証 |
| `go run ./tools/verify bench` | `bench` | クリーン性能計測（`SOKUYAKU_GPUPROF=0`） | コールドロード・`B=1` Prefill/Decode/TTFT・`B=8` 並列スループット |
| `go run ./tools/verify bench --prof` | `bench-prof` | フルスタックプロファイル計測 | 10 ns `GPUProfiler` + RADV 静的統計 + Go ステージ計測 + `runtime/pprof` |
| `go run ./tools/verify report` | — | 最新 `summary.md` 表示 | — |
| `go run ./tools/verify report --diff <base> <cur>` | — | 過去ランとの差分比較（`power1_cap` / `GPUProf` / `Overflow` 警告付き） | — |

### ログ規約（`verifylogs/`）

- 実行ごとに `verifylogs/<YYYYMMDD_HHMMSS>_<git-sha>_<mode>/` を作成し、`verifylogs/latest` を更新します（`/verifylogs/` は `.gitignore` 対象）。
- 同時実行による GPU 競合は `verifylogs/.lock`（`flock`）で排他します。
- `tools/verify/report.go` は `fatal error:` と `[signal SIG...]`＋トップフレームを自動検知し、`FatalSignals` として `summary.md` に記録します。

---

## 2. 立ち上げ初日から組み込む衛生・掃除チェック

1. **フォーマット / リンタ / 構造上限**: `gofmt -s`、`golangci-lint`（17 リンタ構成・本番除外ゼロ）、関数 5 指標とファイル長上限、`//nolint` ゼロ、`internal/` 本番 `fmt.Print*` ゼロ。
2. **衛生ルール (`hygiene_test.go`)**: ローカル絶対パス禁止、旧名禁止、CLI フラグ・サブコマンド ↔ `README.md` 同期、本番 `os.Getenv` 登録制（`allowedProdEnvVars`）。
3. **3 層デッドコード検知 (`deadcode_test.go`)**: 未使用 `Build*`、`spirv_val_test.go` 収録漏れ、未ディスパッチ `Pipelines.*`、本番未参照の `allowedProdEnvVars`。
4. **ガード / 境界契約**: `short_guard_test.go` による `testing.Short()` 漏れ検知、`vk_abi.h` `sizeof`/`offsetof` 検証、SPIR-V PushConstant ↔ Go `*PC` レイアウト一致、全本番カーネル SHA-256 パリティ。
5. **環境指紋・クラッシュ検知**: `gate --env-check` での環境記録と `verifylogs/last_verified_env.json` 比較、`FatalSignals` トップフレーム抽出。

---

## 3. フルスタックプロファイラ基盤

山勘での性能改善を避けるため、GPU 側と Go 側の両方に計測基盤を持ちます。

- **GPU 側（`internal/engine/gpu_profiler.go`）**: `vk.DispatchHook` 実装の 10 ns タイムスタンププロファイラ（未接続時はオーバーヘッドゼロ）＋ `VK_KHR_pipeline_executable_properties` による RADV 静的統計（VGPR / SGPR / Spill / LDS / Code size / W/SM）。`Overflow=true` が出た計測は比較対象から除外します。
- **Go 側（`internal/profile/`）**:
  - `stage.go`: モデルロード・トークナイズ・推論・HTTP サーバ・ドキュメント変換の各ステージ所要時間と件数を集計する軽量 `SessionProfile`。
  - `pprof.go`: CPU プロファイル（`StartCPUProfile`）・ヒーププロファイル（`WriteHeapProfile`）・任意起動の `pprof` HTTP エンドポイント（`StartPprofServer`）。

---

## 4. 本番環境変数仕様（登録制）

`tools/verify/hygiene_test.go` の `allowedProdEnvVars` で全件管理します。

| 環境変数 | 区分 | 説明 |
| --- | --- | --- |
| `SOKUYAKU_MODEL_DIR` | 利用者向け | GGUF モデル探索ディレクトリ |
| `SOKUYAKU_GPU` | 利用者向け | 使用する Vulkan GPU 番号または名称の部分一致 |
| `HF_HOME` | 標準互換 | Hugging Face キャッシュ基点ディレクトリ（`$HF_HOME/hub` を参照） |

---

## 5. ベースライン計測結果（`llama-server`）

（Sub 0.3 の実測完了後に記録）
