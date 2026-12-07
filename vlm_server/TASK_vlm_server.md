# 任務規格：vlm_server（RTX 5070 Ti 桌機，16GB VRAM）

> 開始前，先讀 `AGENTS.md` 和 `common/PROTOCOL.md`。本檔是桌機端的完整規格。這三份文件都是硬性規範。

## 0. 你的角色

這台機器負責四件事：

| 工作 | 內容 | 需要 4G？ |
|---|---|---|
| Stage 1 | 量出 **f**：影像畫質 → VLM 辨識成功率（完全離線） | 否 |
| 接收伺服器 | Stage 2／3 的接收端 | 是（被動接收） |
| 標註工具 | 讓人標註 ground truth。這是整個研究的瓶頸 | 否 |
| 分析 | 評估指標、g 分析、f 與 g 的組合預測、端到端驗證 | 否 |

建議的程式結構如下（可以調整，但 CLI 名稱必須和本檔一致）：

```
vlm_server/
  __init__.py
  config/vlm.yaml
  prompts/presence-v1.txt  signtext-v1.txt
  tools/env_check.py
  receiver/      app.py  middleware.py  __main__.py
  annotate/      __main__.py
  stage1/        variants.py  run_vlm.py  vlm_client.py
  analysis/      evaluate.py  compose.py  plots.py
  tests/         fixtures/  test_*.py
  README_server.md
  requirements.txt
```

所有指令都在 repo 根目錄執行：`python -m vlm_server.<模組>`。

---

## 1. 硬體、作業系統與 VLM

**硬體與系統**

- GPU 是 RTX 5070 Ti 16GB（Blackwell 架構，sm_120）。PyTorch 和推論框架都要用支援 CUDA 12.8 以上的版本；S0 會驗證。
- 作業系統可能是 Linux、WSL2 或 Windows，程式必須跨平台。
  - vLLM 官方以 Linux 為主，Windows 通常要透過 WSL2。
  - Ollama 和 llama.cpp server 在 Windows 可以直接跑。

**架構：程式只當 client**

VLM 由獨立的推論框架提供 **OpenAI 相容 API**，本專案的程式只負責呼叫，不在程式內載入模型。這樣做有兩個好處：

- 換推論框架時不用改程式。
- 「用了哪個模型」會成為 manifest 裡明確記錄的固定因子。

**模型選擇**（S0 實測後由**人**決定，然後凍結）

- 首選：Qwen3-VL-8B-Instruct。
  - 不用 Thinking 版：推理過程長、延遲高、輸出也比較不穩定。
  - BF16 權重本身就超過 16GB，放不下，所以用 FP8 或 8-bit（例如 GGUF Q8_0）。只有 8-bit 也放不下時，才退到 4-bit。
- 備選：Qwen3-VL-4B-Instruct，在 8B 延遲太高時使用。
- 選定後寫進 `vlm_server/config/vlm.yaml`（格式對應 `VlmConfig`）。**Stage 1 開始後不得更換**；要換模型，就是另一組新的實驗。

**圖片縮放設定**

推論框架通常有「最大像素數」之類的設定（例如 Qwen 系列處理器的 max_pixels），超過就會自動縮圖。必須把它設到連最大的實驗解析度都不會被縮，並把設定原文寫進 `VlmConfig.image_resize_setting`。S0 會驗證。

---

## 2. 禁止事項（原設計中被移除的部分）

- **不得縮放、重新編碼、裁切或抽樣收到的影像。** 原設計的「長邊縮到 768／1024」和「超過 12 張就均勻抽樣」全部移除。
- **Stage 1 的主實驗一律一次只送一張影像**，不用多圖 prompt。
- **不得把 `side_info` 放進 prompt**，除非該 run 的 config 有開啟（這屬於消融實驗）。
- **VLM 呼叫失敗或 JSON 解析失敗時，不得默默重試或略過。**
- **不得用 0–100 的綜合分數取代分項指標。**
- **不得修改 `common/`。**

---

## 3. 里程碑（一次做一個，做完回報後停下來）

### S0　環境檢查、隱藏縮圖檢查、模型選定

指令：`python -m vlm_server.tools.env_check --vlm-config vlm_server/config/vlm.yaml`

1. **環境**：記錄 OS、GPU、driver、CUDA、torch（若有安裝）、推論框架的名稱與版本、模型 id、量化方式，寫到 `data/env/server_env.json`。

2. **編碼器一致性**
   - 執行 `python -m dsn_protocol.encode --fingerprint --out docs/encoder_parity/<hostname>.json`。
   - 如果 Nano 的 fingerprint 已經在 git 裡，用 `--compare` 比對兩邊。
   - 結果寫進 `docs/encoder_parity/README.md`：JPEG 是否逐位元相同；若不同，列出位元組差異百分比，以及用 `--dump`／`--psnr` 量到的 PSNR。

3. **Token 探測（關鍵）**
   - 測試圖用 `dsn_protocol.encode.synthetic_test_image()`，或一張真實的走廊幀。
   - 長邊依序設為 256、384、512、768、1024、1280、1600、1920（JPEG q90），每個解析度各送一次 presence 查詢。
   - 記錄回應中的 prompt token 數：OpenAI 相容介面看 `usage.prompt_tokens`，Ollama 原生 API 看 `prompt_eval_count`。
   - **驗收：token 數必須隨解析度嚴格增加。** 如果到某個解析度之後就不再增加，代表框架在偷偷縮圖。這時要調整框架設定直到不再縮圖；調不好就停下來回報。

4. **決定性**：同一張圖、同一個 prompt 送 5 次，比較輸出是否完全相同，記錄不一致率。同時確認框架有沒有真的採用 temperature=0 和 seed。

5. **延遲**：每個解析度跑 10 次，記錄延遲的中位數和 p95。之後估算 Stage 1 的總時間要用。

6. **結構化輸出**：確認框架的 JSON schema 約束可以用，並記錄用的是哪一種：
   - vLLM：guided decoding 或 `response_format`
   - Ollama：`format`
   - llama.cpp：`json_schema`

回報時附上候選模型的延遲與 token 表，至少包含 8B（FP8 或 8-bit）和 4B 兩組。**用哪個模型由人決定。**

---

### S1　接收伺服器（FastAPI）

指令：`python -m vlm_server.receiver --mode offline|online|mock --port 8000`

**端點與錯誤碼**

依 PROTOCOL §4 實作全部端點，錯誤碼要符合規格：

- 先檢查版本：major 版本不符回 409；版本相符但格式驗證失敗才回 422。
- run 還沒 start 就送資料，回 404。
- sha 不符，回 400。

FastAPI 處理 multipart 表單需要 `python-multipart`，記得加進 requirements。

**時間戳**

| 欄位 | 記錄時機 |
|---|---|
| `t2_headers_wall_ms` | 請求一進來，由純 ASGI middleware 寫進 `scope["state"]` |
| `t2_body_wall_ms` | 進入 endpoint 時（此時 body 已經完整讀完） |
| `t3_reply_wall_ms` | 回應送出前一刻 |

**存檔與紀錄**

- 影像原封不動寫到 `data/runs/<run_id>/frames/<frame_idx:06d>.<ext>`。
- 每一筆都寫一列 `ServerRxRecord` 到 `server_rx.csv`。
- `/v1/probe`：把 payload 讀完，但不存檔；記錄後回傳 `ProbeAck`。
- `/runs/<id>/start`：存下 `manifest_edge.json`，同時寫自己的 `manifest_server.json`（role=server，內容包含 vlm 設定和 host）。

**三種模式**

| 模式 | 行為 |
|---|---|
| `online` | 收到的幀放進佇列，由背景 worker 依序做 presence 查詢。`VlmCallRecord` 的 `t_received_wall_ms` 填 t2_body，用來量 VLM 排隊時間 |
| `offline` | 只收、不推論 |
| `mock` | 不呼叫 VLM，所有輸出都標 `mock: true` |

**部署細節**

- 啟動時印出本機所有 IP，包含 Tailscale 的 100.x 位址。
- Windows 要設定防火牆：8000 埠（以及 iperf3 用的 5201 埠）只對 Tailscale 介面開放 inbound。
- 在 README 寫上啟動 iperf3 server 的方式：`iperf3 -s`。

**驗收**

用 FastAPI 的 `TestClient`（或 httpx）寫 pytest 契約測試，依序走過：start → clock sync → frames（含正常、sha 錯誤、版本錯誤、未 start 的 run 四種情況）→ probe → finish。檢查存下的檔案位元組和 sha 一致，CSV 欄位正確。

---

### S2　標註工具

指令：`python -m vlm_server.annotate --episode <id>`

標註是整個研究的瓶頸，工具的目標是讓人標得快、又不容易出錯。

**畫面**

- 用 OpenCV 視窗，或簡單的本地網頁。
- 顯示 reference 幀，也就是左眼原解析度。顯示時可以縮小，但不能改動資料本身。
- 同時顯示 frame_idx 和時間。

**按鍵**

| 按鍵 | 功能 |
|---|---|
| ← / → | 前後 1 幀 |
| Shift + ← / → | 前後 10 幀 |
| PgUp / PgDn | 前後 100 幀 |
| 數字鍵或選單 | 選類別 |
| `[` / `]` | 標記目前 instance 可辨識區間的起點／終點 |
| `l` / `r` / `f` | 設定 wall_side |

其他功能：

- 門牌可以輸入文字，並另外標出 legible 區間。
- 可以新增、刪除、列出 instance。
- 可以標 route_events（選填）。

**存檔**

- 存檔前用 `EpisodeAnnotation` 驗證，包含詞彙表版本。
- 寫到 `annotations/<episode_id>.json`，每次存檔都自動備份上一版。

**檢查模式**

提供 `--review`：逐一跳到每個 instance 區間的起點和終點，讓人檢查。

**驗收**

由人實際標註一段 30 秒的影片，檔案要通過驗證。回報平均每分鐘影片要花多少時間標註，用來估算總標註工作量。

---

### S3　Stage 1：產生畫質變體

指令：`python -m vlm_server.stage1.variants --config <stage1.yaml>`

**要處理哪些幀**

config 中所有 selection 選到的幀，再加上每隔 `frame_stride` 取的幀（兩者取聯集）。

**每一幀、每個變體（`VariantGrid.expand()`）的處理流程**

1. 從來源影片解碼左眼的這一幀。
2. 呼叫 `encode_image()`。
3. 存到 `data/variants/<episode>/<frame_idx:06d>/<variant_key>.<ext>`。
4. 寫一列 `VariantRecord` 到 `variants_index.csv`。

ROI 模式下，用 Stage 0 signals 裡的 detections 搭配 `roi_from_detections()` 計算裁切範圍。

**續跑**

變體檔已存在而且 sha 相符時就跳過，所以中斷後可以接著跑。

**開跑前的估算**

先印出預計的 VLM 呼叫次數（幀數 × 變體數 × 查詢數 × 重複次數），再用 S0 量到的延遲估算總時間。

**驗收**

- 同一幀、同一組參數重跑，sha256 不變。
- reference 變體解碼後，和來源幀逐像素相同。

---

### S4　Stage 1：執行 VLM 查詢

指令：`python -m vlm_server.stage1.run_vlm --config <stage1.yaml>`

**Prompt**

- 原文存成 `vlm_server/prompts/presence-v1.txt` 和 `signtext-v1.txt`，內容照抄 PROTOCOL §7。
- 檔中的 `{VOCABULARY}` 用 `vocab.vocabulary_prompt_block()` 的輸出替換。
- 已經用過的 prompt 檔**不得修改**；要改就開新版本。

**哪些幀跑哪種查詢**

- presence：每個變體都跑。
- sign_text：只在 GT 標示該幀有 room_sign 可辨識時才跑。

**送出影像**

影像以 base64 data URL 放進 OpenAI 相容請求，MIME 依副檔名設為 `image/jpeg` 或 `image/png`。這是本機上的 API 呼叫，不經過 4G，和 PROTOCOL 禁止 Base64 的上傳規則無關。

**輸出格式與驗證**

- 用框架的 JSON schema 約束輸出。
- 回應用 `PresenceAnswer` 或 `SignTextAnswer` 驗證，驗證失敗就記下 `parse_error`。

**紀錄與續跑**

- 每次呼叫寫一行 `VlmCallRecord` 到 `data/runs/<run_id>/vlm_calls.jsonl`。
- 用 `cache_key()` 判斷哪些呼叫已經完成，中斷後可以接著跑。

**重複次數**

- 所有呼叫各跑 `repeats` 次。
- 另外隨機（seed 0）抽出 `repeat_subset_fraction` 比例的呼叫，各跑 `repeat_subset_repeats` 次，用來估計非決定性。

**先小規模試跑**

1 個 episode、20 幀、3 個變體。

**驗收**

- 試跑的 JSON 解析失敗率 < 5%。超過的話，有兩個方向：把 prompt 改成新版本號，或檢查 schema 約束是否真的有生效。
- 回報 token 數和延遲如何隨解析度變化。

---

### S5　評估器

指令：`python -m vlm_server.analysis.evaluate --runs <run_id ...> --out reports/<analysis_id>/`

**要計算的指標**（定義見 PROTOCOL §8）

| 類別 | 指標 |
|---|---|
| presence | 辨識成功率、precision、F1、幻覺率、左右位置正確率、解析失敗率 |
| sign_text | exact recall、exact precision、CER |
| 選幀 | selection coverage、episode_recall |
| 成本 | 每幀 bytes、每 episode 的 MB、tokens、VLM 延遲、Nano 每幀運算時間 |

**三段拆解**

依序看三層，才知道損失出在哪一段：

1. coverage：只看 GT，選到的幀有沒有拍到目標。
2. reference 辨識率：用原圖時 VLM 認不認得出來。
3. 各變體相對 reference 的下降幅度（用同一批幀比較）。

**其他**

- 非決定性：計算重複子集中答案不一致的比例。
- 信賴區間：用 bootstrap 算 95% CI（PROTOCOL §8.6）。

**輸出**

- `metrics.csv`：長表格，一列 = 一組 strategy／selection × variant × 指標。
- `summary.md`：重點表格和圖檔路徑。
- 圖：
  - 每個策略畫兩條曲線（含 CI）：「辨識成功率 vs 每幀 KB」和「episode_recall vs 每 episode MB」。
  - 解析度 vs tokens／VLM 延遲。
  - reference 辨識率依類別拆開。

**驗收**

用手造的 GT 和 VLM 回應寫 pytest，確認算出的指標和手算一致，包括解析失敗、門牌文字正規化、CER 這幾種情況。

---

### S6　g 分析、組合預測、端到端驗證

指令：`python -m vlm_server.analysis.compose --stage2-runs ... --stage1-analysis ... [--stage3-runs ...]`

Stage 2／3 的 edge 端紀錄（`g_probe.csv`、`edge_tx.csv`、manifest）要先從 Nano 複製到本機的 `data/runs/<run_id>/`。

**g 分析**

- 讀 `g_probe.csv` 和 `server_rx.csv`，用 manifest 裡的 clock sync 結果換算時間。
- 對每個 payload 大小，給出 RTT 和上行延遲的經驗分布、中位數、p95。
- 擬合 `upload_ms ≈ a + bytes / B`，回報 a、B 和擬合殘差。
- 畫出每個大小的 CDF。

**組合預測（Monte Carlo）**

1. 對指定的 selection × variant，每一幀依它的 bytes，從 g 的經驗分布抽一個上傳時間。
2. 檔案大小落在兩個量測點之間時，用相鄰兩點內插，或保守地取較大的那一點，並在報告中說明用了哪一種。
3. 上傳時間加上 S0／S4 量到的 VLM 延遲，判斷有沒有趕上 `deadline_ms`。
4. 重複 1000 次，得到預期的準時率和 episode_recall 分布。

**端到端驗證**

和 Stage 3 的實測結果（`edge_tx.csv`、`server_rx.csv`、VLM 結果）比較，畫「預測 vs 實測」並附上 CI。

**延伸（stretch）**：新鮮度評估，見 PROTOCOL §8.7。

**驗收**

用合成的 g 分布和已知的 f 寫 pytest，確認 Monte Carlo 的期望值和解析解一致。

---

## 4. 交付物

- `vlm_server/README_server.md`，內容包括：
  - 如何啟動推論框架（實際使用的完整指令和版本）
  - 如何啟動接收伺服器和 iperf3
  - 每個 CLI 的用法
- `vlm_server/requirements.txt`、`vlm_server/config/vlm.yaml`、`vlm_server/prompts/*.txt`
- pytest 全部通過，每個 CLI 都有 `--help`。
