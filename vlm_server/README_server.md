# vlm_server（RTX 5070 Ti 桌機，Windows 11）

規格見 `TASK_vlm_server.md`。所有指令都在 repo 根目錄、啟用 `.venv` 後執行。

## 安裝

```
python -m venv .venv            # Python 3.10
.venv\Scripts\activate
pip install -e ./common
pip install -r vlm_server/requirements.txt
```

## 推論框架：llama.cpp server

**主實驗模型（2026-12-08 由人決定，已凍結）：Qwen3-VL-8B-Instruct-Q8_0**，設定在 `config/vlm.yaml`。Stage 1 開始後不得更換。4B 的設定保留在 `config/candidates/qwen3vl-4b-q8_0.yaml`，供之後的「模型大小 × 壓縮」對照實驗使用。

- 版本：llama.cpp **b13065**（`version: 1.1.1-dev (build 13065, commit 5bc3f57a4)`），官方 Windows 版本 `llama-b13065-bin-win-cuda-13.5-x64.zip` 加 `cudart-llama-bin-win-cuda-13.5-x64.zip`，解壓到 `C:\models\bin\llama-b13065\`。
  - 選 CUDA 13.5 版本，不選 12.4 版本：5070 Ti 是 sm_120，需要 CUDA 12.8 以上。驅動程式 616.92 支援 CUDA 13.4 UMD；`llama-server --list-devices` 可以看到 `CUDA0: NVIDIA GeForce RTX 5070 Ti`。
- 權重（Qwen 官方 GGUF，放在 repo 外）：

| 候選 | LLM | 視覺編碼器（mmproj） |
|---|---|---|
| 8B | `C:\models\qwen3-vl-8b\Qwen3VL-8B-Instruct-Q8_0.gguf` | `mmproj-Qwen3VL-8B-Instruct-F16.gguf` |
| 4B | `C:\models\qwen3-vl-4b\Qwen3VL-4B-Instruct-Q8_0.gguf` | `mmproj-Qwen3VL-4B-Instruct-F16.gguf` |

  來源：`huggingface.co/Qwen/Qwen3-VL-{8B,4B}-Instruct-GGUF`。mmproj 用 F16、不用 Q8_0，以免視覺端的量化成為另一個影響畫質的因子。

### 啟動指令（PowerShell）

8B：

```
C:\models\bin\llama-b13065\llama-server.exe `
  -m C:\models\qwen3-vl-8b\Qwen3VL-8B-Instruct-Q8_0.gguf `
  --mmproj C:\models\qwen3-vl-8b\mmproj-Qwen3VL-8B-Instruct-F16.gguf `
  --alias Qwen3-VL-8B-Instruct-Q8_0 `
  --host 127.0.0.1 --port 8080 -ngl 999 -c 8192 -np 1 `
  --no-cache-prompt `
  --image-min-tokens 16 --image-max-tokens 4096
```

4B 只要把路徑和 `--alias` 換成 4B 的版本。

| 參數 | 為什麼 |
|---|---|
| `--alias` | 等於 `vlm.yaml` 的 `model_id`；env_check 會比對 `/v1/models`，避免載錯模型卻沒發現 |
| `-np 1` | 只開一個 slot，請求依序處理，不會和其他請求一起批次執行（延遲才可比，結果也較穩定） |
| `--no-cache-prompt` | 不重用 KV cache。否則同一張圖重送時延遲會偏低。client 端每個請求也會送 `cache_prompt: false` |
| `--image-max-tokens 4096` | 防止偷偷縮圖。1920×1080 約需 60×34 = 2040 個視覺 token，4096 有餘裕 |
| `--image-min-tokens 16` | 避免小圖被放大（256×144 約 40 個 token） |
| `-c 8192` | 最大影像約 2040 token，加上 prompt 約 300 token，8192 足夠 |

上面兩個 image 參數的原文寫在 `vlm.yaml` 的 `image_resize_setting`。

### 為什麼 `--image-min-tokens` 是 16，而不是 llama.cpp 建議的 1024（2026-12-08 由人決定）

llama-server 啟動時會警告：「Qwen-VL models require at minimum 1024 image tokens to function correctly on grounding tasks」。如果照建議設成 1024，長邊約 1024 以下的影像（1024×576 約 576 個 token）會在進模型前被框架**放大**。

本研究維持 16，理由有兩個：

1. **解析度是本研究的自變數。** 框架不可以縮放影像，放大和縮小都不行，否則「送出的解析度」就不等於「模型看到的解析度」，f 曲線會被框架的行為污染。
2. **我們不做 grounding。** 只判斷物體在影像的左、中、右三等分，不要求精確定位框。

S0 已驗證：在這組設定下，每個解析度的影像 token 數都等於原尺寸應有的數量加 2（`round(w/32)×round(h/32)+2`），256 到 1920 都一樣，代表框架完全沒有縮放。

## S0：環境檢查

```
python -m vlm_server.tools.env_check --vlm-config vlm_server/config/vlm.yaml `
  --framework-bin C:\models\bin\llama-b13065\llama-server.exe
```

- 輸出：`data/env/server_env.json`（最近一次），以及每個模型一份 `data/env/s0_vlm_<model_id>.json`。
- 候選模型設定放在 `vlm_server/config/candidates/*.yaml`。
- `--skip-vlm`：只做環境和編碼器一致性檢查，不需要推論伺服器。
- `--strict`：有任何 problem 時，exit code 為 1。
- 編碼器一致性的結果寫在 `docs/encoder_parity/README.md`。

## S1：接收伺服器（Stage 2／3）

```
python -m vlm_server.receiver --mode offline --port 8000     # 只收、不推論
python -m vlm_server.receiver --mode online  --port 8000     # 收到的幀排進佇列，背景做 presence 查詢（llama-server 要先開）
python -m vlm_server.receiver --mode mock    --port 8000     # 測試用；所有 run 都標 mock: true，不產生任何 VLM 輸出
```

- 啟動時會印出本機所有 IPv4 位址，Tailscale 的 100.x 位址會標記出來；找不到 Tailscale 位址時會警告。
- 資料寫到 `data/runs/<run_id>/`：
  - `manifest_edge.json`：收到的內容原封不動存下。
  - `manifest_server.json`
  - `server_rx.csv`
  - `frames/<frame_idx:06d>.<jpg|png>`：收到的位元組原封不動存下。
  - `vlm_calls.jsonl`：只有 online 模式才有。
- `--keep-alive-s`（預設 600）：uvicorn 預設 5 秒就關閉閒置連線。在 4G 上重新建立 TCP 連線，會把額外的往返時間算進下一次上傳的 `rtt_ms`，所以要設得比任何兩次上傳的間隔都長。
- online 模式啟動時會確認 llama-server 可以連線，而且 model id 和 `vlm.yaml` 一致；不符就直接結束，不會降級成 offline。
- run 的 `config.stage3.vlm_mode` 必須和伺服器的 `--mode` 一致，否則 `/start` 回 422（避免「以為有跑 VLM，其實沒有」）。

**錯誤碼**（PROTOCOL §4）：

| 狀況 | 回應 |
|---|---|
| `protocol_version` 主版本不同 | 409，在完整驗證之前就檢查 |
| JSON 或 multipart 格式錯誤、驗證失敗、mock 旗標不一致、`vlm_mode` 和伺服器模式不一致 | 422 |
| run 還沒 start | 404 |
| sha256 或 n_bytes 不符 | 400。回應內容仍是 `FrameAck`（`sha256_ok=false`），而且會寫一列 server_rx，但不存檔 |
| run 重複 start、run 已 finish、同一個 `frame_idx` 送第二次 | 409，附說明 |

**時間戳**：

- `t2_headers`：純 ASGI middleware 記錄（`receiver/middleware.py`）。
- `t2_body`：endpoint 把整個 body 讀完之後立刻記錄。
- `t3`：幀存檔完成、回覆前一刻。
- `server_rx.csv` 在回覆送出後才寫入（背景工作），所以寫 CSV 的時間不會算進 t2 到 t3 之間。

**時鐘解析度警告**：Windows + Python 3.10 的 `mono_ns()` 只有 15.6 ms 解析度，`wall_ms()` 的名義解析度也是 15.6 ms。伺服器啟動時會實測並警告，實測結果記錄在 manifest 的 `host.clock_resolution`。詳見 `common/PROPOSALS.md` P6。

### iperf3 伺服器（Stage 2 的上行測速）

```
iperf3 -s          # 預設 5201 埠；iperf3 已用 winget 安裝（ar51an.iPerf3）
```

### Windows 防火牆：8000 和 5201 只對 Tailscale 開放（要用**系統管理員** PowerShell 執行）

```
New-NetFirewallRule -DisplayName "dsn receiver 8000 (Tailscale only)" -Direction Inbound -Action Allow `
  -Protocol TCP -LocalPort 8000 -InterfaceAlias Tailscale -Profile Any
New-NetFirewallRule -DisplayName "dsn iperf3 5201 (Tailscale only)" -Direction Inbound -Action Allow `
  -Protocol TCP -LocalPort 5201 -InterfaceAlias Tailscale -Profile Any
# 檢查：不能有其他規則在別的介面放行 python.exe / iperf3.exe
# （第一次監聽時，Windows 可能跳出「允許存取」對話框，自動建立對所有介面放行的程式規則）
Get-NetFirewallApplicationFilter | Where-Object Program -match 'python.exe|iperf3.exe' | Get-NetFirewallRule |
  Select-Object DisplayName, Direction, Action, Enabled, Profile
# 看到 Action=Allow 的規則就停用：Disable-NetFirewallRule -DisplayName "<名稱>"
```

Windows 防火牆預設擋掉所有 inbound 連線，所以只要加上面兩條 Allow 規則，並且沒有其他放行規則，8000 和 5201 就只有 Tailscale 介面連得進來。

## 測試

```
python -m pytest vlm_server/tests -q
```

測試用 `vlm_server/tests/fake_vlm.py`（httpx MockTransport 假伺服器），不需要 GPU，也不需要 llama.cpp。S1 的契約測試（`test_receiver.py`）用 FastAPI `TestClient`。

## 待辦

- [ ] **用真實走廊畫面重測 S0 延遲。** S0 用的是合成測試圖，模型一律回答 `{"objects": []}`（6 個 token），所以 S0 的延遲是下限。等人提供長邊 ≥ 1920 的走廊幀後執行：
  `python -m vlm_server.tools.env_check --vlm-config vlm_server/config/vlm.yaml --framework-bin C:\models\bin\llama-b13065\llama-server.exe --image <走廊幀>`。
  S3 估算 Stage 1 總時間時，要改用這次的結果。
- [ ] **防火牆規則**（見上方 S1 一節，要用系統管理員權限）：AI 沒有系統管理員權限，無法建立或檢查。
- [ ] **時鐘解析度**：等人決定 PROPOSALS P6（改 `mono_ns()`，或桌機改用 Python ≥ 3.13）。
