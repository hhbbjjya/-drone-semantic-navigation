# 從這裡開始（給人看的）

這一包要放進你的 `drone-semantic-navigation` repo 根目錄。兩台機器上的 AI 會讀**同一份**合約和規則，這是為了避免兩邊各寫各的、介面對不上。

```
AGENTS.md                      所有 AI 的共用規則（Codex 直接讀）
CLAUDE.md                      讓 Claude Code 匯入 AGENTS.md
START_HERE.md                  本檔
common/
  PROTOCOL.md                  合約全文：時間、API、編碼、標註、指標
  PROPOSALS.md                 AI 想改合約時寫在這裡，由你決定
  pyproject.toml               pip install -e ./common
  dsn_protocol/                合約程式（pydantic models、時鐘、編碼器、詞彙表、CSV）
  examples/                    四個 Stage 的設定檔範例、標註範例
  tests/                       41 個測試
edge_client/TASK_edge_client.md   給 Nano 上的 AI 的完整任務規格
vlm_server/TASK_vlm_server.md     給桌機上的 AI 的完整任務規格
annotations/                   你的人工標註（要進 git）
docs/encoder_parity/           兩台機器的編碼器一致性結果
```

---

## 1. 放進 repo

1. 先確認 repo 裡有沒有 `AGENTS.md` 或 `CLAUDE.md`。如果已經有，把內容**合併**進去，不要直接覆蓋。
2. 解壓到 repo 根目錄。
3. 把下面幾行加進 `.gitignore`：

```
data/
.venv/
__pycache__/
*.pyc
.pytest_cache/
*.egg-info/
*.pt
*.engine
*.onnx
*.gguf
*.safetensors
```

4. commit 並 push，然後在兩台機器上 `git pull`。

---

## 2. 兩台機器各自安裝合約套件

**Jetson Orin Nano：**

```bash
cd ~/drone-semantic-navigation
python3 -m venv --system-site-packages .venv   # 必須加這個參數，才能用到 JetPack 的 TensorRT 和 OpenCV
source .venv/bin/activate
pip install -e "./common[test]"
python -c "import cv2, numpy; print(cv2.__version__, cv2.__file__, numpy.__version__)"
pytest common/tests
```

注意兩件事：

- 不要在 Nano 上 `pip install opencv-python`。
- JetPack 的 OpenCV 和 TensorRT 是對 NumPy 1.x 編譯的。如果 pip 把 NumPy 升到 2.x，它們會壞掉。

**5070 Ti 桌機（Linux、WSL2 或 Windows 都可以）：**

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/WSL: source .venv/bin/activate
pip install -e "./common[test]" opencv-python
pytest common/tests
```

兩台都顯示 `41 passed` 才繼續下一步。

---

## 3. 先錄影（E1 之前）

- **數量**：至少 3 段不同的走廊，每段 30–90 秒，來回方向各錄一次。之後挑不同時段（光線不同）再錄一輪。
- **方式**：用實際要飛的高度和速度錄，手持或飛行都可以。順便記下大概的前進速度，之後換算「影像過時了幾公尺」會用到。
- **格式**：Orin Nano 沒有硬體影片編碼器，用軟體高位元率 H.264 錄雙目可能掉幀。建議用 **MJPEG（品質 ≥ 90）**，或逐幀存 JPEG／PNG。
- **為什麼畫質要高**：錄影畫質就是 f 曲線的天花板（PROTOCOL §3.3）。
- **錄完檢查**：左右眼的幀數一致，檔案能正常解碼。

---

## 4. 貼給 AI 的開場 prompt

長規格已經放在 repo 裡，開場只需要貼下面這幾句。

**Nano 上：**

```
你在 Jetson Orin Nano 上工作。請依序閱讀 AGENTS.md、common/PROTOCOL.md、edge_client/TASK_edge_client.md，這三份是硬性規範。
從里程碑 E0 開始。完成後依 AGENTS.md 的格式回報，然後停下來等我確認，不要自行進入下一個里程碑。
規格有不合理或做不到的地方，先提出來，不要自己改規格。
```

**桌機上：**

```
你在 RTX 5070 Ti 桌機上工作。請依序閱讀 AGENTS.md、common/PROTOCOL.md、vlm_server/TASK_vlm_server.md，這三份是硬性規範。
從里程碑 S0 開始。完成後依 AGENTS.md 的格式回報，然後停下來等我確認，不要自行進入下一個里程碑。
規格有不合理或做不到的地方，先提出來，不要自己改規格。
```

之後每次確認完，只要說「確認，進行 E2」這類的話即可。

---

## 5. 里程碑順序與同步點

```
           Nano（edge_client）                   桌機（vlm_server）
步驟 1     E0 環境檢查                            S0 環境＋隱藏縮圖檢查＋選定 VLM
           └──── 兩邊的 encoder fingerprint 進 git，互相比對 ────┘
步驟 2     E1 錄影來源                            S1 接收伺服器
           E2 訊號抽取（Stage 0）                 S2 標註工具 → 你開始標註
           E3 選幀策略（Stage 0）
           └──── rsync data/episodes、signals、selections 到桌機 ────┘
步驟 3     （等待）                               S3 變體 → S4 VLM → S5 評估  = f
步驟 4     E4 傳輸客戶端（在 LAN 上對 S1 做契約測試）
步驟 5     E5 網路探測（真實 4G）  = g
步驟 6     E6 端到端回放 ──────────────────────── S6 g 分析＋組合預測＋驗證
```

**建議時程（從 2027/7/31 口試往回推）：**

| 月份 | 工作 |
|---|---|
| 12 月 | 錄影、E0–E3、S0–S2、開始標註 |
| 1 月 | S3–S5（f 曲線）、E4–E5（g） |
| 2 月 | E6＋S6（端到端驗證） |
| 3–5 月 | 研究貢獻：依即時頻寬和 RTT 調整傳輸參數的策略（可以用模糊邏輯） |
| 6–7 月 | 補實驗、寫論文、口試 |

---

## 6. 每個驗收點你要看什麼

| 里程碑 | 一定要確認的證據 |
|---|---|
| E0／S0 | `torch.cuda.is_available()` 為 True；encoder parity 結果；**S0 的 token 探測：token 數隨解析度單調增加**（不增加代表框架在偷偷縮圖） |
| E2 | `signals_report.json` 裡每種訊號的 FPS；stereo 的 `valid_ratio` 分布。如果走廊大多低於 0.3，表示 stereo 訊號不可信 |
| E3 | `sweep_summary.csv` 的幀數範圍合理；`--target-frames` 能收斂 |
| S4 試跑 | JSON 解析失敗率 < 5%；token 數與延遲隨解析度的變化 |
| S5 | **先看 reference（`png_ref_src_full`）的辨識成功率**。如果連原圖都很低，瓶頸在 VLM、prompt 或詞彙，要先處理，否則後面的壓縮實驗量不出差異 |
| E5 | Tailscale 是 direct 不是 DERP；每個大小的延遲 CDF；無線電指標有值 |
| E6／S6 | 組合預測的結果落在實測的信賴區間內 |

---

## 7. 和原本設計的差異

| 原本的設計 | 修正後 | 原因 |
|---|---|---|
| VLM 放在 8GB 筆電；4-bit 量化、長邊縮到 768、超過 12 張就抽樣 | 放在 5070 Ti 桌機；影像原封不動，每次只送一張 | 原本那三個機制會覆蓋掉實驗的自變數 |
| 拓樸＋地圖理解的 0–100 總分 | 逐幀地標辨識（presence）＋門牌讀取（sign_text），分項報告並附 CI | 對壓縮敏感、方便標註、直接對應研究目標 |
| 每個條件都端到端跑 4G | 拆成 Stage 0–3 | TCP 保證位元組不變，f 和 g 可以分開量 |
| 用 COCO 訓練的 YOLOv8n／YOLO11n | YOLOE＋封閉詞彙 | **COCO 沒有門、滅火器、緊急出口標示這些類別** |
| 選幀時即時算訊號 | 訊號算一次就快取，掃門檻時不重算 | 省 Nano 時間，各策略的比較也公平 |
| stereo_hybrid 只傳左眼，還附上摘要 | 所有策略都只傳左眼；摘要改成獨立的消融條件 | 一次只改一個變數，並避免 YOLO 的答案洩題給 VLM |
| 應用層用 sleep 模擬頻寬 | 刪除；真的需要模擬時用 `tc netem` | sleep 模擬不出 TCP 的排隊、抖動和遺失 |
| 在程式裡綁定 4G 網卡 IP | 開跑前檢查預設路由，並關掉 Wi-Fi | 綁 IP 會和 Tailscale 衝突 |
| multipart 或 Base64 二選一 | 只用 multipart | Base64 會多出約 33% 的資料量 |
| 直接相減兩台機器的時間戳 | 四時間戳 clock sync，並附誤差上界 | 兩台機器的時鐘沒有同步 |
| 一次生成全部程式 | 分里程碑、逐一驗收、停下等確認 | 每一步都可控、可驗證 |
