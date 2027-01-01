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
| `SOKUYAKU_GPUPROF` | 検証向け | `1` / `true` で 10 ns `GPUProfiler` と RADV 静的統計を有効化 |
| `HF_HOME` | 標準互換 | Hugging Face キャッシュ基点ディレクトリ（`$HF_HOME/hub` を参照） |

---

## 5. ベースライン計測結果（`llama-server`）

計測環境:
- モデル: `plamo-3-translate-0.8b-Q4_K_M.gguf`（0.57 GB）
- 参照バイナリ: `llama-server 1.2.0-dev (build 13468, commit 87a9305f0)`（`--list-devices` が `(none)` のため **CPU 推論ビルド**）
- ホスト: `AMD Ryzen 9 3900XT 12-Core Processor` / `AMD Radeon AI PRO R9700 (gfx1201)`（`power1_cap`: `275 W` 既定維持）
- 共通設定: `-c 16384`, `temperature=0`, `stop=["<|plamo:tag|>", "<|plamo:bos|>"]`, `stream=true`
- コーパス・参照トークン ID・Greedy 出力: [`internal/benchdata/corpus.go`](../internal/benchdata/corpus.go) / [`internal/benchdata/golden_0.8b.json`](../internal/benchdata/golden_0.8b.json)

### 起動 / ロード時間

| 構成 | 起動〜`/health` 200 まで |
| --- | ---: |
| `-np 1` | `1980.1 ms` |
| `-np 8` | `1769.6 ms` |

### 単発（`B=1`, `-np 1`）

| ケース ID | 入力トークン | 生成トークン | TTFT (ms) | 合計 (ms) | Prefill (tok/s) | Decode (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `en_ja_probe`※ | 25 (未キャッシュ 5) | 2 | 28.4 | 44.8 | 180.1 | 61.4 |
| `en_ja_short` | 31 | 8 | 61.5 | 173.9 | 509.7 | 62.3 |
| `en_ja_tech_code` | 59 | 42 | 91.6 | 744.7 | 648.4 | 62.8 |
| `en_ja_medium` | 75 | 67 | 122.9 | 1175.5 | 613.9 | 62.7 |
| `en_ja_long` | 146 | 145 | 196.0 | 2527.9 | 750.2 | 61.8 |
| `ja_en_short` | 28 | 9 | 55.1 | 184.5 | 525.8 | 61.8 |
| `auto_fr_ja` | 35 | 12 | 66.6 | 242.9 | 537.0 | 62.1 |
| `auto_zh_ja` | 43 | 17 | 75.7 | 329.4 | 573.9 | 63.1 |

※ `en_ja_probe` は直前のウォームアップ実行によりプレフィックス KV キャッシュがヒットした状態（`prompt_n=5`）での計測。

### `sakutto` 想定 8 並列（`B=8`, `-np 8`）

| 指標 | 実測値 |
| --- | ---: |
| 8 件合計所要時間（wall） | `4121.6 ms` |
| 合計入力トークン / 生成トークン | `422` / `302` |
| 集約 Decode スループット | `73.3 tok/s` |
| 平均 TTFT / 最大 TTFT | `619.5 ms` / `632.1 ms` |

---

## 6. `sokuyaku` 最終性能表（Phase 2 完了時点、`00e5e6b`）

計測環境: `AMD Radeon AI PRO R9700 (RADV GFX1201)`（`power1_cap=275 W`、`Overflow=false`、`cos=1.00000000`）。`gate --full` の実測値。

| モデル | ロード (ms) | Prefill (tok/s) | TTFT (ms) | Decode B=1 (tok/s) | B=8 wall (ms) | B=8 集約 (tok/s) | B=1 vs B=8 一致 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `0.8b` (`Q4_K_M`, `MaxTokens=160`) | `415.29` | `3946.16` | `37.00` | `540.33` | `478.84` | `613.99` | 8/8 完全一致 |
| `2b` (`Q4_K_M`, B=8 は `MaxTokens=32`) | `661.66` | `1244.18` | `117.35` | `186.31` | `661.18` | `208.72` | 8/8 完全一致 |
| `8b` (`Q4_K_M`, B=8 は `MaxTokens=32`) | `1363.77` | `463.85` | `314.76` | `66.87` | `1889.24` | `74.10` | 8/8 完全一致 |

### `0.8b` 最適化推移（`en_ja_long`、`B=1` / `B=8`）

| 段階 | `load_ms` | `prefill_tps` | `ttft_ms` | `decode_tps_b1` | `b8_wall_ms` | `b8_agg_decode_tps` | `b8_avg_ttft_ms` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 参照: `llama-server` CPU | `1980.1` | `750.2` | `196.0` | `61.8` | `4121.6` | `73.3` | `619.5` |
| Phase 1 (`#8` 最小動作) | `482.74` | `344.64` | `423.62` | `263.99` | — | — | — |
| `#12` 連続バッチ (`b4e7b66`) | `477.89` | `347.59` | `420.04` | `263.02` | `1456.04` | `201.92` | `406.99` |
| `#13` Part 1 (8-wave/vec4 + 整列ロード) | `497.53` | `684.94` | `213.16` | `515.97` | `748.67` | `392.70` | `199.21` |
| `#13` Part 2 (FP16 CoopMat + Norm 融合) | `518.54` | `3860.90` | `37.81` | `534.33` | `476.96` | `616.41` | `84.45` |
| `#14`〜`#15` (`00e5e6b`, 最終) | **`415.29`** | **`3946.16`** | **`37.00`** | **`540.33`** | **`478.84`** | **`613.99`** | **`102.41`** |
