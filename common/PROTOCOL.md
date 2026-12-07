# PROTOCOL.md：邊緣端（Orin Nano）與伺服器端（5070 Ti）的共用合約

**版本：1.0.0**（與 `dsn_protocol/models.py` 的 `PROTOCOL_VERSION` 一致）

這份文件和 `dsn_protocol/` 套件是兩台機器之間**唯一的真實來源**。兩邊的程式都要 `import dsn_protocol`，不得在本地重新定義任何欄位、單位或檔案格式。

---

## 0. 修改規則

- 欄位、單位、檔案格式、API 有任何變更，都要更新 `PROTOCOL_VERSION`：
  - **major**：不相容的變更。
  - **minor**：新增選填欄位。
  - **patch**：只修文件。
- 版本號改了，兩台機器要同步更新。伺服器收到 major 版本不同的訊息時，回傳 HTTP 409。
- AI 開發工具**不得自行修改** `common/`。需要修改時，寫到 `common/PROPOSALS.md`，由人決定。
- `vocabulary.json` 在開始標註之前可以修改；一旦開始標註就凍結，之後再改等於要重新標註。

---

## 1. 實驗的因果結構

要估計的是在 4G 條件下，VLM 能不能認出走廊裡的地標：

```
P(成功) ≈ P(選到的幀有拍到) × P(壓縮後仍認得出 | 有拍到) × P(在期限前送達)
            └── 選幀策略 ──┘   └──── 畫質：f ────┘   └── 4G：g ──┘
```

這樣拆的根據是：HTTP 走 TCP，掉的封包會重傳，伺服器收到的位元組和邊緣端送出的**逐位元相同**。因此：

- **影像內容**完全由 `EncodeParams`（解析度、JPEG 品質、ROI）決定，與 4G 無關，所以 f 可以離線量。
- **4G 只影響「多久送到」和「期限前到不到」**，所以 g 用探測封包量就好，不需要 VLM。

（例外：如果改用 UDP/RTP 影片串流，掉封包會直接改變畫面，這個拆法就不成立。本專案只傳 JPEG 關鍵幀。）

| Stage | 在哪裡跑 | 需要 4G？ | 需要 VLM？ | 產出 |
|---|---|---|---|---|
| 0 | Nano，離線 | 否 | 否 | 每幀訊號、各策略的選幀結果、Nano 運算成本 |
| 1 | 桌機，離線 | 否 | 是 | **f**：各畫質變體下的辨識率（含 reference 上限） |
| 2 | Nano＋伺服器，真實 4G | 是 | 否 | **g**：不同 payload 大小的送達時間分布 |
| 3 | Nano＋伺服器，真實 4G | 是 | 選用 | 端到端實測，用來驗證 f 和 g 組合起來的預測 |

---

## 2. 時間規則

### 2.1 兩種時鐘

| 用途 | 單位與型別 | 命名 | 怎麼取得 |
|---|---|---|---|
| 時間點 | int，Unix epoch 毫秒 | `*_wall_ms` | `dsn_protocol.timing.wall_ms()` |
| 時間長度 | float，毫秒 | `*_ms` | 同一台機器的 `mono_ns()` 和 `elapsed_ms()` |

- **禁止**直接相減兩台機器的 `*_wall_ms`。必須先用 2.3 節的 offset 換算。
- 耗時一律用 monotonic clock 量。wall clock 可能被 NTP 校正而跳動，不能拿來量耗時。

### 2.2 一次上傳的時間戳定義

| 符號 | 哪台機器 | 何時記錄 |
|---|---|---|
| `t_capture_wall_ms` | edge | 回放時模擬的拍攝時間：`replay_start + frame_idx / fps` |
| `t_enqueue_wall_ms` | edge | 編碼完成、放進上傳佇列 |
| `t1_send_wall_ms` | edge | 送出 HTTP 請求前一刻 |
| `t2_headers_wall_ms` | server | 收到請求標頭（純 ASGI middleware 記錄） |
| `t2_body_wall_ms` | server | 收到完整 body（進入 endpoint 時） |
| `t3_reply_wall_ms` | server | 回覆前一刻 |
| `t4_ack_wall_ms` | edge | 收到回覆 |
| `rtt_ms` | edge | t1 到 t4，用 edge 的 monotonic clock 量 |

### 2.3 時鐘同步（NTP 式四時間戳）

每個 run 開始和結束時，各做 16 次 `POST /v1/clock/sync`。

```
offset = ((t2 - t1) + (t3 - t4)) / 2     # server_clock - edge_clock
delay  = (t4 - t1) - (t3 - t2)
```

- 從 16 次中取 **delay 最小**的那次。
- 誤差上界 `error_bound_ms = max(delay, 0)/2 + 1`。原因：上下行不對稱造成的誤差恰好是單向延遲差的一半，最大不超過 delay/2；整數毫秒截斷再加 1 ms。
- 實作在 `ClockSyncResult.from_samples()`。
- 開始與結束的 offset 差值就是這段時間的時鐘漂移，要記錄下來。
- 單向上行延遲估計為 `uplink_latency_ms(t1, t2_body, offset)`，報告時要一併附上 ± error_bound。
- 主要延遲指標用 edge 自己量的 `rtt_ms`，因為它只用到一個時鐘、沒有同步誤差。
- IMX477、PX4、Nano 之間的微秒級對齊只在機上成立，不適用於跨 4G 的時間比較。

---

## 3. 識別碼與資料配置

### 3.1 識別碼

| 識別碼 | 格式 | 例子 |
|---|---|---|
| `episode_id` | `^[a-z0-9][a-z0-9_]{2,63}$` | `ec3f_corridor_fwd_01` |
| `run_id` | `s{stage}-YYYYMMDD-HHMMSS-xxxx`，由 `new_run_id()` 產生 | `s3-20261215-143000-a1b2` |
| `frame_idx` | 左眼影片的解碼順序，從 0 開始 | `42` |
| `selection_id` | `make_selection_id(strategy, params, signals_version)`，12 碼 hex | `3f9a0c1b22de` |
| `signals_version` | `short_hash(訊號抽取參數 + edge git commit)`，12 碼 hex | |
| `variant_key` | `{codec}_{q<品質>\|ref}_{le<長邊>\|src}_{roi_mode}` | `jpeg_q70_le896_full`、`png_ref_src_full` |

### 3.2 資料夾配置

```
repo/
  annotations/{episode_id}.json              ← 進 git（研究資料）
  docs/encoder_parity/{host}.json            ← 進 git
  reports/{analysis_id}/                     ← 小型彙總表與圖可以進 git
  data/                                      ← 不進 git
    env/edge_env.json | server_env.json
    episodes/{episode_id}/episode.json       (EpisodeSource)
    episodes/{episode_id}/left.mp4 right.mp4 | sbs.mp4
    episodes/{episode_id}/calib/stereo.yaml  (選用)
    signals/{episode_id}/signals.jsonl       (每行一個 FrameSignals)
    signals/{episode_id}/signals_report.json (SignalsReport)
    selections/{episode_id}/{selection_id}.json  (SelectionResult)
    selections/{episode_id}/sweep_summary.csv
    variants/{episode_id}/{frame_idx:06d}/{variant_key}.{jpg|png}
    variants/{episode_id}/variants_index.csv (VariantRecord)
    runs/{run_id}/manifest_edge.json | manifest_server.json  (RunManifest)
    runs/{run_id}/edge_tx.csv | g_probe.csv | radio.csv | server_rx.csv
    runs/{run_id}/frames/{frame_idx:06d}.{jpg|png}
    runs/{run_id}/vlm_calls.jsonl            (每行一個 VlmCallRecord)
```

- Stage 0 的產出要同步到桌機：`rsync -av data/episodes data/signals data/selections <server>:<repo>/data/`。
- 桌機是 Windows 時，用 WSL 的 rsync，或改用 scp。

### 3.3 參考畫質（reference）

- 所有畫質變化都是相對於「錄影檔解碼出來的幀」來比較。錄影本身已經是有損壓縮，所以錄影品質就是 f 曲線的天花板。
- `episode.json` 必須記錄 codec 和位元率。

---

## 4. HTTP API

- 伺服器使用 FastAPI，監聽 `0.0.0.0:8000`。
- 只用 HTTP/1.1 keep-alive（edge 端用 `requests.Session`）。
- 影像一律用 multipart 二進位傳送，**禁止 Base64**（Base64 會讓資料量多約 33%，`n_bytes` 就失真了）。

| Method | Path | 請求 | 回應 |
|---|---|---|---|
| GET | `/v1/health` | – | `HealthReply` |
| POST | `/v1/clock/sync` | `ClockSyncRequest`（JSON） | `ClockSyncReply` |
| POST | `/v1/runs/{run_id}/start` | edge 的 `RunManifest`（JSON） | `{"ok": true}` |
| POST | `/v1/frames` | multipart：`meta`=`FrameMeta` JSON 字串，`image`=二進位 | `FrameAck` |
| POST | `/v1/probe` | multipart：`meta`=`ProbeMeta` JSON 字串，`payload`=隨機位元組 | `ProbeAck` |
| POST | `/v1/runs/{run_id}/finish` | `RunFinish`（JSON） | `{"ok": true, "n_received": int}` |

**伺服器規則：**

1. 先讀 `meta` 裡的 `protocol_version`。major 版本不同時回 409，然後才做完整驗證（驗證失敗回 422）。
2. `run_id` 還沒有 start 就送來的請求，回 404。
3. 收到的位元組**原封不動存檔**：不縮放、不重新編碼、不裁切。
4. 比對 sha256 和 `n_bytes`。不符時回 400，同時寫一筆 `sha256_ok=false` 的紀錄。
5. 回覆要立刻送出。VLM 不在請求路徑上；online 模式也只是把幀放進佇列。

**Run 的生命週期：** start → clock sync ×16 → frames／probes → clock sync ×16 → finish。

---

## 5. 影像編碼

兩台機器**只能**呼叫 `dsn_protocol.encode.encode_image(bgr, params, roi_xywh)` 來編碼。處理順序固定：

1. **ROI 裁切**：座標以來源像素為準。如果 `roi_mode=detector_union` 但沒有偵測框，就用整張，並記錄 `roi_xywh=null`。
2. **縮放**：`INTER_AREA`，長邊縮到 `long_edge`，**不會放大**。
3. **編碼**：
   - JPEG：baseline、不 optimize、不 progressive、4:2:0。
   - PNG：壓縮等級 3。

**Reference 變體：** `png_ref_src_full`，也就是原尺寸、無損，代表上限。

**編碼器一致性檢查**（E0 和 S0 都要做）：

```
python -m dsn_protocol.encode --fingerprint --out docs/encoder_parity/<host>.json
python -m dsn_protocol.encode --compare docs/encoder_parity/<nano>.json docs/encoder_parity/<desktop>.json
```

- JPEG 檔案若不完全相同，再用 `--dump` 和 `--psnr` 量差異。
- 結果寫到 `docs/encoder_parity/README.md`，在論文中作為 f 和 g 可以組合的前提條件。

---

## 6. 詞彙表與 Ground Truth

### 6.1 詞彙表

- 詞彙表是封閉集合：`dsn_protocol/vocabulary.json`，目前版本 `corridor-v1`，共 13 類。
- VLM 只能輸出詞彙表裡的 `id`，由 JSON schema 強制。
- YOLOE 也用同一份表的 `yoloe_prompt` 設定類別。
- 開始標註前，先看過自己的走廊影片，把類別調整到符合實際情況。

### 6.2 「可辨識（identifiable）」的定義

標註的是**可辨識區間**，不是「出現在畫面上」的區間：

- **可辨識**：標註者看 reference 幀（原解析度），不用猜就能認出是什麼。太遠、太小或太糊認不出來的區段，不算進可辨識區間。
- **門牌的 legible 區間**：在 reference 上能逐字讀出內容的區段，必須落在 identifiable 區間之內。
- **`wall_side`**：相對前進方向的牆面（left、right、front）。評分時對應到影像位置：left→left、right→right、front→center。這是近似。

標註檔格式是 `EpisodeAnnotation`（範例見 `examples/annotation_example.json`）。`route_events`（轉彎、岔路）可以不標，是留給之後的拓樸研究用的。

---

## 7. VLM 查詢（prompt v1）

**基本設定：**

- 每次呼叫只放**一張**影像。
- 使用 Instruct 模型（不用 Thinking 版）。
- temperature 0、seed 0、max_tokens 256。
- 用 JSON schema 約束輸出：`vocab.presence_json_schema()` 和 `vocab.sign_text_json_schema()`。

**Prompt 檔案管理：**

- prompt 原文存在 `vlm_server/prompts/{prompt_version}.txt`。
- **已用過的版本不得修改**；要改就新增 `presence-v2` 這類新檔。
- `{VOCABULARY}` 會被替換成 `vocab.vocabulary_prompt_block()` 的輸出。

**presence-v1**（每個變體都跑）：

```
You are looking at one image from a camera on a small drone flying through an indoor corridor.
Task: list every object from the category list below that is CLEARLY visible and identifiable in this image.
Rules:
- Use only category ids from the list. If you are not sure what an object is, do not list it.
- side = where the object is in the image: "left", "center" or "right" third.
- If the same category appears in several thirds, list it once per third.
- If none are visible, answer {"objects": []}.
Categories:
{VOCABULARY}
Answer with JSON only: {"objects": [{"category": "<id>", "side": "left|center|right"}]}
```

**signtext-v1**（只在該幀有任何 `room_sign` 屬於 identifiable 時跑）：

```
You are looking at one image from a camera on a small drone in an indoor corridor.
Task: read the text on every room number plate or door sign that is fully legible in this image.
Rules:
- Copy the text exactly as written (letters, digits, hyphens). Do not guess characters you cannot read.
- If a sign is not fully legible, skip it. If none is legible, answer {"signs": []}.
Answer with JSON only: {"signs": ["<text>", ...]}
```

**失敗處理：**

- 呼叫失敗或 JSON 解析失敗時，寫 `parse_error` 並計入失敗率。
- **不得默默重試或略過**。如果設定允許重試，重試次數要記錄下來。

---

## 8. 指標定義

### 8.1 presence（單位：每個「幀 × 類別」組合）

- GT 為正：類別 ∈ `categories_at(frame)`。
- 預測為正：類別出現在解析出的 `objects` 裡，不分在哪一側。
- 解析失敗時，整幀視為全部預測為負，同時計入 `parse_failure_rate`。

| 指標 | 公式 |
|---|---|
| **辨識成功率（recall）** | ΣTP / (ΣTP + ΣFN) |
| precision | ΣTP / (ΣTP + ΣFP) |
| F1 | 2PR / (P + R) |
| **幻覺率** | ΣFP / (ΣFP + ΣTN) |
| side 正確率 | 在 TP 中，預測的側邊 ∩ GT 側邊 ≠ ∅ 的比例 |

同一幀裡同一類別有多個實例時，只算一次。

### 8.2 sign_text

**正規化**依序做四步：

1. NFKC（全形轉半形）
2. 轉大寫
3. 去掉所有空白
4. 各種破折號統一成 `-`

| 指標 | 計算方式 |
|---|---|
| exact recall | 完全命中的 GT 門牌數 ÷ GT 可讀門牌數 |
| exact precision | 命中數 ÷ 預測數 |
| CER | 每個 GT 門牌取與各預測之間的最小 Levenshtein 距離 ÷ GT 長度；沒有任何預測時記 1.0 |

### 8.3 選幀與 episode 層級

| 指標 | 定義 |
|---|---|
| coverage(S) | `|instances_covered(S)| / |instances|`，只需要 GT，不需要 VLM |
| episode_recall(S, v) | 地標實例中，至少在一張「選到且可辨識」的幀上被認出的比例 |
| 拆解 | episode_recall = coverage × (episode_recall / coverage)；畫質造成的損失 = recall(v) − recall(reference)，在同一批幀上比 |

### 8.4 成本

每幀 bytes、每個 episode 的總 MB、prompt tokens、VLM 延遲、Nano 每幀運算時間（取自 `signals_report`）。

### 8.5 送達

- 結果可用時間 = 上傳完成時間（`t2_body` 換回 edge 時間）＋ VLM 延遲。
- **準時**：結果可用時間 − `t_capture` ≤ `deadline_ms`。

### 8.6 不確定性

- 以幀為單位做 bootstrap，重抽 1000 次，seed 0，取 percentile 95% CI。
- 有 3 段以上 episode 時，改成以 episode 為群集（cluster bootstrap）。

### 8.7 新鮮度評估（stretch）

1. 在回放時間軸上每 Δ 秒設一個決策點 τ。
2. 取「在 τ 之前結果已可用」的最新一幀。
3. 用 τ 當下的 GT 評它的答案，並記錄 staleness = τ − t_capture。

---

## 9. 紀錄檔

- CSV 的欄位名稱和順序等於 model 的欄位順序，用 `dsn_protocol.csvio.CsvLog` 寫入。
- 打開既有檔案時，表頭不一致會直接報錯，避免新舊欄位混在一起。
- 寫入規則：None 寫成空格；bool 寫成 `true`/`false`；enum 寫它的值。

| 檔案 | model | 誰寫 |
|---|---|---|
| `edge_tx.csv` | `EdgeTxRecord` | edge（Stage 3） |
| `g_probe.csv` | `ProbeRecord` | edge（Stage 2） |
| `radio.csv` | `RadioStats` | edge |
| `server_rx.csv` | `ServerRxRecord` | server |
| `variants_index.csv` | `VariantRecord` | server（Stage 1） |
| `vlm_calls.jsonl` | `VlmCallRecord` | server |
| `signals.jsonl` | `FrameSignals` | edge（Stage 0） |

`radio.csv` 的 `raw` 欄位可能含換行或逗號，`csv` 模組會自動加引號處理。

---

## 10. 實驗設定檔與 Manifest

- 每次實驗由一個 YAML 設定檔描述，用 `load_experiment_config()` 讀入並驗證。範例在 `examples/`。
- 選幀參數名稱會對照 `STRATEGY_PARAMS` 檢查，打錯字會直接報錯。
- 每個 run 都要寫 `RunManifest`，內容包括：
  - git commit 與 dirty 狀態
  - 主機資訊（Nano 的 nvpmodel、jetson_clocks 狀態）
  - 完整設定與 hash
  - 網路情境（介面、預設路由、Tailscale 路徑、無線電指標、iperf3、ping）
  - clock sync 結果
  - VLM 設定
- **沒有 manifest 的輸出視為無效。**
- mock 模式產生的輸出一律標 `mock: true`。

---

## 11. 版本紀錄

| 版本 | 日期 | 內容 |
|---|---|---|
| 1.0.0 | 2026-12 | 初版 |
