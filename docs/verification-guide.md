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

---

## 7. `sokuyaku` Phase 4（R9700 限界高速化）最終性能表（`#38`〜`#44`）

計測環境: `AMD Radeon AI PRO R9700 (RADV GFX1201)`（`power1_cap=275 W`、`Overflow=false`、`FatalSignals=0`、`cos=0.99999993`、`B=1 vs B=8` 8/8 完全一致、`gate --full` 13/13 PASS）。

### `bench --all` 最終値（対 Phase 4 ベースライン `10ce7fa`）

| モデル | 指標 | ベースライン (`10ce7fa`) | Phase 4 最終 (`#44`) | 変化 |
| --- | --- | ---: | ---: | ---: |
| **`0.8b`** | `load_ms` | `443.61` | **`213.80`** (`gate-full`: `200.10`) | **`-51.8%` (2.07×)** |
| **`0.8b`** | `prefill_tps` (146 tok) | `3,932.55` | **`10,528.59`** | **`+167.7%` (2.68×)** |
| **`0.8b`** | `prefill_512_tps` / `2048_tps` | `4,842.84` / `3,952.18` | **`13,410.16`** / **`8,632.86`** | **`+176.9%` / `+118.4%`** |
| **`0.8b`** | `decode_tps_b1` / `ttft_ms` | `538.98` / `37.13` | **`726.85`** / **`13.87`** | **`+34.9%` / `-62.6%`** |
| **`0.8b`** | `b8_wall_ms` / `agg` / `uni` / `avg_ttft` | `481.62` / `610.44` / `819.85` / `101.10` | **`347.25`** / **`846.64`** / **`1,362.63`** / **`28.87`** | **`-27.9%` / `+38.7%` / `+66.2%` / `-71.4%`** |
| **`2b`** | `load_ms` | `672.10` | **`446.77`** (`gate-full`: `436.60`) | **`-33.5%` (1.50×)** |
| **`2b`** | `prefill_tps` / `512` / `2048` | `1,201.20` / `1,350.70` / `1,183.70` | **`3,379.94`** / **`3,870.78`** / **`2,811.43`** | **`+181.4%` / `+186.6%` / `+137.5%`** |
| **`2b`** | `decode_tps_b1` / `ttft_ms` | `186.30` / `121.50` | **`267.92`** / **`43.20`** | **`+43.8%` / `-64.4%`** |
| **`2b`** | `b8_wall_ms` / `agg` / `uni` / `avg_ttft` | `974.30` / `216.60` / `253.60` / `263.90` | **`618.65`** / **`341.06`** / **`420.62`** / **`104.96`** | **`-36.5%` / `+57.5%` / `+65.9%` / `-60.2%`** |
| **`8b`** | `load_ms` | `1,372.20` | **`1,113.75`** (`gate-full`: `1,112.42`) | **`-18.8%` (1.23×)** |
| **`8b`** | `prefill_tps` / `512` / `2048` | `435.30` / `468.10` / `430.30` | **`887.31`** / **`1,080.31`** / **`918.21`** | **`+103.8%` / `+130.8%` / `+113.4%`** |
| **`8b`** | `decode_tps_b1` / `ttft_ms` | `66.80` / `335.40` | **`93.42`** / **`164.54`** | **`+39.9%` / `-50.9%`** |
| **`8b`** | `b8_wall_ms` / `agg` / `uni` / `avg_ttft` | `2,801.80` / `76.00` / `88.90` / `918.10` | **`1,819.28`** / **`117.08`** / **`143.41`** / **`341.77`** | **`-35.1%` / `+54.1%` / `+61.3%` / `-62.8%`** |

### `llama-server` CPU 参照比（`0.8b` `Q4_K_M`）

- ロード時間: `1,980.1 ms` → **`213.8 ms`**（**9.26×**）
- Prefill (146 tok): `750.2 tok/s` → **`10,528.6 tok/s`**（**14.03×**）
- Decode `B=1`: `61.8 tok/s` → **`726.9 tok/s`**（**11.76×**）
- `B=8` 集約 Decode: `73.3 tok/s` → **`846.6 tok/s`**（**11.55×**）
- `B=8` 平均 TTFT: `619.5 ms` → **`28.9 ms`**（**21.46×**）

### 主な Phase 4 施策一覧

- **`#39`（PR #45）**: RADV 静的統計テーブル、`prefill_512`/`2048`、`b8_uniform_decode_tps`、`bench --all` を整備。
- **`#40`（PR #46, #47）**: `64×64` FP16 CoopMat（2×2 WMMA、LDS バンク競合解消 `cmStrideU=36`、packed `half2`、Q4_K ヘッダ事前読み込み、`prefillMaxT=512`）。
- **`#41`（PR #48, #49）**: `gate_up_swiglu_q4k` 融合、2 行/wave matvec、FP16 KV キャッシュ（VRAM/帯域半減）、GPU ロード時 Q4_K/Q6_K SoA リパック + 128-bit `LoadVec4U32NT`（常駐 VRAM 増ゼロ、`8b` 実効 **`470 GB/s` = 理論 640 GB/s の 73.4%**）。
- **`#42`（PR #50）**: `meta` バッファ駆動の単一トークンカーネル + 事前記録 `e.decodeCB`（`usage=0`）で CPU 投入ギャップを解消。
- **`#43`（PR #51, #52）**: `ForwardPrefillRagged`（複数スロット一括 Prefill）、SoA `LoadVec4U32NT` バッチ matvec、`32×16×64` 小型 FP16 CoopMat MMVQ（`2b`/`8b` `batch >= 6`）。
- **`#44`**: トークナイザ Aho-Corasick テーブルのバイナリキャッシュ（`tok`: `247 ms → 15〜27 ms`）+ `LoadModel` での並列ロード（`LoadProfile.TotalMS` で実壁時間を計測）。全 28 SPIR-V カーネル `spirv-val` / `Spill=0`。

---

## 8. `sokuyaku` Phase 5（限界高速化 P5-A / P5-B / P5-C / P5-D）最終性能表

計測環境: `AMD Radeon AI PRO R9700 (RADV GFX1201)`（`power1_cap=275 W`、`Overflow=false`、`FatalSignals=0`、`gate --full` **13/13 PASS**、全 32 パイプライン `Spill=0` / `L0I$>32KB=0`）。`bench --all`（`verifylogs/20270101_184556_a645d6c_bench-all`）の実測値。

### `bench --all` 最終値（対 Phase 4 最終 `#44`）

| モデル | 指標 | Phase 4 (`#44`) | Phase 5 最終 (`#69`) | 変化 |
| --- | --- | ---: | ---: | ---: |
| **`0.8b`** | `load_ms` (`open` / `tok` / `pipe` / `upload`) | `213.80` | **`134.49`** (`18.0` / `2.2` / `5.8` / `76.9`) | **`-37.1%` (1.59×)** |
| **`0.8b`** | `prefill_tps` (146 tok) / `ttft_ms` | `10,528.59` / `13.87` | **`13,977.98`** / **`10.45`** | **`+32.8%` / `-24.7%`** |
| **`0.8b`** | `prefill_512` / `2048` / `4096_tps` | `13,410.16` / `8,632.86` / — | **`32,940.87`** / **`29,272.62`** / **`27,350.24`** | **`+145.6%` / `+239.1%`** |
| **`0.8b`** | `decode_tps_b1` | `726.85` | **`873.18`** | **`+20.1%`** |
| **`0.8b`** | `b8_wall_ms` / `agg` / `uni` / `avg_ttft` | `347.25` / `846.64` / `1,362.63` / `28.87` | **`276.87`** / **`1,061.86`** / **`2,311.43`** / **`15.47`** | **`-20.3%` / `+25.4%` / `+69.6%` / `-46.4%`** |
| **`2b`** | `load_ms` (`open` / `tok` / `pipe` / `upload`) | `446.77` | **`185.37`** (`16.0` / `2.2` / `4.2` / `141.7`) | **`-58.5%` (2.41×)** |
| **`2b`** | `prefill_tps` / `ttft_ms` | `3,379.94` / `43.20` | **`4,962.27`** / **`29.42`** | **`+46.8%` / `-31.9%`** |
| **`2b`** | `prefill_512` / `2048` / `4096_tps` | `3,870.78` / `2,811.43` / — | **`10,118.18`** / **`9,208.80`** / **`8,621.02`** | **`+161.4%` / `+227.5%`** |
| **`2b`** | `decode_tps_b1` | `267.92` | **`308.47`** | **`+15.1%`** |
| **`2b`** | `b8_wall_ms` / `agg` / `uni` / `avg_ttft` | `618.65` / `341.06` / `420.62` / `104.96` | **`429.98`** / **`490.72`** / **`792.93`** / **`50.09`** | **`-30.5%` / `+43.9%` / `+88.5%` / `-52.3%`** |
| **`8b`** | `load_ms` (`open` / `tok` / `pipe` / `upload`) | `1,113.75` | **`355.97`** (`15.2` / `2.3` / `4.7` / `312.7`) | **`-68.0%` (3.13×)** |
| **`8b`** | `prefill_tps` / `ttft_ms` | `887.31` / `164.54` | **`1,771.54`** / **`82.41`** | **`+99.7%` / `-49.9%`** |
| **`8b`** | `prefill_512` / `2048` / `4096_tps` | `1,080.31` / `918.21` / — | **`3,121.57`** / **`2,991.40`** / **`2,896.23`** | **`+189.0%` / `+225.8%`** |
| **`8b`** | `decode_tps_b1` | `93.42` | **`101.59`** | **`+8.7%`** |
| **`8b`** | `b8_wall_ms` / `agg` / `uni` / `avg_ttft` | `1,819.28` / `117.08` / `143.41` / `341.77` | **`1,237.91`** / **`172.06`** / **`251.54`** / **`129.76`** | **`-32.0%` / `+47.0%` / `+75.4%` / `-62.0%`** |

### `llama-server` CPU 参照比（`0.8b` `Q4_K_M`）

- ロード時間: `1,980.1 ms` → **`134.49 ms`**（**14.72×**）
- Prefill (146 tok): `750.2 tok/s` → **`13,977.98 tok/s`**（**18.63×**）
- Decode `B=1`: `61.8 tok/s` → **`873.18 tok/s`**（**14.13×**）
- `B=8` 集約 Decode: `73.3 tok/s` → **`1,061.86 tok/s`**（**14.49×**）
- `B=8` 平均 TTFT: `619.5 ms` → **`15.47 ms`**（**40.05×**）

### Speculative Decoding（`0.8b` ドラフト、厳密 FP32 検証、全 5 ケース Greedy 100% 完全一致）

`SOKUYAKU_FULL_GATE=1 TestSpeculative2BAnd8BParityAndSpeed` 実測値。

| 構成 | ケース | 通常 (tok/s) | Speculative (tok/s) | 倍率 | 受理率 | mean_tok/rnd |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `0.8b→2b` | `en_ja_tech_code` | `313.13` | **`372.91`** | **`1.19x`** | `76.2%` | `4.56` |
| `0.8b→2b` | `en_ja_medium` | `310.13` | **`367.82`** | **`1.19x`** | `73.9%` | `4.92` |
| `0.8b→2b` | `en_ja_long` | `306.90` | **`334.40`** | **`1.09x`** | `68.3%` | `4.29` |
| `0.8b→8b` | `en_ja_short` | `102.76` | **`128.31`** | **`1.25x`** | `44.4%` | `2.33` |
| `0.8b→8b` | `en_ja_tech_code` | `102.05` | **`151.84`** | **`1.49x`** | `51.8%` | `3.42` |
| `0.8b→8b` | `en_ja_medium` | `102.19` | **`142.69`** | **`1.40x`** | `52.6%` | `2.71` |
| `0.8b→8b` | `en_ja_long` | `101.66` | **`202.45`** | **`1.99x`** | `74.2%` | `5.17` |

（短出力の `en_ja_probe` は 1 トークン出力のため `2b: 0.73x`・`8b: 0.89x`、`en_ja_short` は `2b: 0.78x`）

### Phase 5 の 4 トラック概要

- **P5-A（`#54`）**: `B=1` / `B=8` リアルタイム翻訳限界高速化（L0 I$ 収束・`nBlocks` 端数パック・`attention_gqa` 最適化）。
- **P5-B（`#58`）**: `128×128×32` FP16 CoopMat + `FlashAttention` + SWA リングバッファ `prefillMaxT` 余白修正 + CLI ドキュメント翻訳並列バッチ化（`#77`）。
- **P5-C（`#62`）**: `ForwardVerify` / O(1) `RollbackKV`、`SpeculativeEngine`、`smemX` LDS キャッシュ付き厳密 FP32 バッチ検証（`worst_cos=1.00000000`）、`--draft-model` CLI / `serve` 統合。
- **P5-D（`#66`）**: `internal/vk` 非同期タイムラインセマフォ API、ReBAR ダブルバッファ非同期 DMA + 直接 SoA リパック + `MADV_WILLNEED`、`SOKUTOK2` ゼロコピー `mmap` トークナイザキャッシュ（`26.6 ms → 2.2 ms`）。

### RADV 静的パイプライン監査（`verifylogs/20270101_184611_a645d6c_bench-prof`）

- 登録パイプライン数: **32**（`Spill=0` 全件、`L0I$>32KB=0` 全件、最大 `CodeB = 19,520 B`）
- `Overflow=false`、`FatalSignals=0`
- `gate --full` Oracle チェック: `model=0.8b cos=0.99999993`（`2b` len=512: `0.99999914`、`8b` len=512: `0.99999944`）

---

## 9. `sokuyaku` Phase 6（P6-A / P6-B / P6-C）最終性能表

計測環境: `AMD Radeon AI PRO R9700 (RADV GFX1201)`（`power1_cap=275 W`、`Overflow=false`、`FatalSignals=0`、`gate --full` **13/13 PASS**、全 **33** パイプライン `Spill=0` / `L0I$>32KB=0`）。`bench --all`（`verifylogs/20270101_200348_66dd004_bench-all`）の実測値。

### `bench --all` 最終値（`B=8` / `B=16` 対応）

| モデル | `load_ms` | `prefill_tps` (`512` / `2048` / `4096`) | `decode_tps_b1` | `b8_agg` / `b8_uni` | `b8_avg_ttft` | `b16_agg` / `b16_uni` | `b16_avg_ttft` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`0.8b`** | `137.43` | `13,647.41` (`33,036.52` / `29,606.93` / `27,689.15`) | `873.89` | `1,052.20` / `2,476.40` | `12.62 ms` | **`1,796.91` / `3,320.29`** | `17.51 ms` |
| **`2b`** | `184.88` | `4,986.68` (`10,185.41` / `9,321.08` / `8,692.04`) | `307.80` | `503.60` / `796.93` | `41.93 ms` | **`718.27` / `1,221.74`** | `50.36 ms` |
| **`8b`** | `355.39` | `1,767.88` (`3,153.16` / `2,992.37` / `2,903.97`) | `101.74` | `178.95` / `259.88` | `97.79 ms` | **`222.89` / `380.30`** | `204.80 ms` |

### 大バッチ CLI（P6-B: `MaxBatchLimit=64` + 自動 `--ctx` サイジング）

- **自動 `--ctx` サイジング（`effectiveCtx`）**:
  - `TestLoadTokenizerReuseAndEffectiveCtxKV08B`: `tok_ms=17.39`, KV VRAM `35,127,296 → 20,971,520 B`（**`40.3%` 削減**、出力完全一致）
  - CLI 短文 stdin スモーク（既定 `--ctx 16384` / `--max-tokens 2048`）: `ctx=2304`, `kv=18,874,368 B`（**`46.3%` 削減**）
- **CoopMat `64×64` K=32 タイル化（`W/SM 4 → 8`, `LOW_OCC` 解消）**:
  - `B=32 uniform` (`0.8b`, `SOKUYAKU_GPUPROF=1`, `gen=512`): `Wall` `238.49 → 223.67 ms` (`-6.2%`), `coop_matmul_q4k` `37.66 → 29.88 ms` (`-20.7%`), `coop_matmul_q6k` `28.36 → 24.11 ms` (`-15.0%`)
  - `B=64 uniform` (`0.8b`, `SOKUYAKU_GPUPROF=1`, `gen=1024`): `Wall` `408.71 → 389.85 ms` (`-4.6%`), `coop_matmul_q4k` `39.28 → 32.06 ms` (`-18.4%`), `coop_matmul_q6k` `39.57 → 30.87 ms` (`-22.0%`, `Max 1061.5 → 639.9 us`)
- **64 チャンク PDF CLI スケーリング（`0.8b`, モデルロード込み, 全バッチでバイト単位完全一致）**:
  - `B=1`: `3,484.06 ms` (`1.00×`)
  - `B=8`: `1,230.88 ms` (`2.83×`)
  - `B=16`: `926.74 ms` (`3.76×`)
  - `B=32`: `749.52 ms` (`4.65×`)
  - `B=64`: **`699.94 ms` (`4.98×`)**

### Batched Speculative Decoding（P6-C: `ForwardVerifyBatch` + `SpeculativeBatchScheduler`）

- **複数スロット一括検証 `ForwardVerifyBatch`（全ケース完全一致）**:
  - `0.8b` `16×8` (`T=128`): `10.142 ms` (`0.079 ms/tok`, `12,621 tok/s`)
  - `2b` `16×6` (`T=96`, `worst_cos=0.99999774`): `23.416 ms` (`0.244 ms/tok`, `4,099 tok/s`)
  - `8b` `16×6` (`T=96`, `worst_cos=0.99999914`): `73.279 ms` (`0.763 ms/tok`, `1,310 tok/s`)
- **`SpeculativeBatchScheduler`（`BatchScheduler` 比, 全シーケンスでトークン単位完全一致）**:

| 構成 | ケース | 通常 (tok/s) | Speculative (tok/s) | 倍率 | 受理率 | mean_tok/rnd |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `0.8b→2b` | `b8_mixed` | `512.18` | **`546.92`** | **`1.07×`** | `72.9%` | `4.35` |
| `0.8b→2b` | `b16_mixed` | `785.67` | **`920.29`** | **`1.17×`** | `73.5%` | `4.35` |
| `0.8b→2b` | `b16_uniform` | `1,688.47` | **`1,846.45`** | **`1.09×`** | `86.0%` | `4.50` |
| `0.8b→8b` | `b8_mixed` | `182.96` | **`198.73`** | **`1.09×`** | `60.7%` | `3.35` |
| `0.8b→8b` | `b16_mixed` | `248.58` | **`342.95`** | **`1.38×`** | `61.2%` | `3.35` |
| `0.8b→8b` | `b16_uniform` | `517.76` | **`875.04`** | **`1.69×`** | `89.3%` | `4.85` |

- **16 ページ `8b` PDF CLI（`--max-batch 16`, モデルロード込み, バイト単位完全一致）**: `base=2,565.93 ms` → `spec=2,350.26 ms`（**`1.09×`**）

### RADV 静的パイプライン監査（`verifylogs/20270101_200346_66dd004_bench-prof`）

- 登録パイプライン数: **33**（`Spill=0` 全件、`L0I$>32KB=0` 全件）
- `coop_matmul_q4k`: `SGPR=108 VGPR=96 Spill=0 CodeB=10496 LDSB=13312 W/SM=8 Flags=""`
- `coop_matmul_q6k`: `SGPR=108 VGPR=96 Spill=0 CodeB=11548 LDSB=14336 W/SM=8 Flags=""`
- `coop_mmvq_gate_up_swiglu_q4k`: `SGPR=108 VGPR=96 Spill=0 CodeB=6720 LDSB=15360 W/SM=8 Flags=""`
- `attention_gqa_batch`: `SGPR=108 VGPR=120 Spill=0 CodeB=3164 LDSB=17408 W/SM=12`
