# 協定修改提案

AI 開發工具不能直接修改 `common/`。如果覺得合約需要改，請在下面新增一節，寫完後停下來等人決定。

## 範本

### [日期] 提案標題
- **提出者**：edge_client／vlm_server 的 AI，或人
- **要改什麼**：欄位、檔案或 API
- **為什麼**：遇到什麼問題，沒有改會怎樣
- **影響**：對方那台機器要改什麼；已經產生的資料還能不能用
- **建議的版本號**：major、minor 或 patch
- **決定**：（由人填寫）

---

### [2026-12-07] P1：抽取參數沒有合約內的位置（Stage 0）
- **提出者**：edge_client 的 AI（夜間無人值守，E2）
- **要改什麼**：`Stage0Config` 新增選填 `extract: dict | None`（或專用 model），或在 PROTOCOL 明訂「抽取參數放在 edge 本地 YAML」。
- **為什麼**：AGENTS.md 要求參數寫在 YAML 並用 `load_experiment_config()` 驗證，但 `ExperimentConfig` 是 `extra="forbid"`，放不進光流／SGBM／偵測器參數。目前暫時做法：放在 `edge_client/configs/extract_default.yaml`，由 edge 本地 pydantic 驗證，全部參數連同 edge git commit 與校正檔 sha256 雜湊進 `signals_version`，`signals_report.json` 的 `params` 也完整記錄。
- **影響**：桌機不用改。已產生的 signals 仍有效（參數已完整記在 report）。
- **建議的版本號**：minor（若加選填欄位）／patch（若只改文件）
- **決定**：

### [2026-12-07] P2：E3 統一介面 `select(signals, params, fps)` 沒有 strategy 參數
- **提出者**：edge_client 的 AI
- **要改什麼**：TASK 文件 E3 的介面描述。
- **為什麼**：`params` 只能含 `STRATEGY_PARAMS` 名稱（它會被雜湊成 selection_id），放不下 strategy。暫時做法：`SELECTORS[strategy]` 提供完全符合 `(signals, params, fps)` 的函式；另有 `select(..., *, strategy=)`。
- **影響**：無。
- **建議的版本號**：patch
- **決定**：

### [2026-12-07] P3：幾個規格邊界的解讀（請確認或改寫）
- **提出者**：edge_client 的 AI
- **要改什麼**：TASK E2/E3 的文字（不影響資料格式）。
- **目前採用的解讀**：
  1. `max_gap_s`：「間隔超過」實作為 `gap >= max_gap_s`，保證任兩個關鍵幀間隔都不超過 max_gap_s。
  2. `fixed`：間隔從「上一個關鍵幀」起算（不是絕對時間格點），因此會和 min/max gap 一致。
  3. `stereo_hybrid` 的參考 open_ratio：取「最近一個本身 stereo 有效的關鍵幀」；若上一個關鍵幀 stereo 無效（例如被 max_gap 強制選），就沿用更早的有效關鍵幀。某一區為 null 時，L1 只加總兩邊都有值的區。
  4. `yolo`：類別消失視為相對變化 1；面積佔比的相對變化等於像素面積的相對變化，直接用像素面積算。
  5. `front_min_m`：「前方中央區」= 中間 1/3 欄 × 中間 1/3 列；「最近距離」取有效深度的第 5 百分位（`front_min_percentile`，可設 0 取真正最小值）。原因：SGBM 的極小值多半是雜訊。
  6. motion：小於 640 的來源也會**放大**到長邊 640，讓位移單位一致；第 0 幀 `mean_disp_px=null, n_tracks=0`；加了 forward-backward 檢查（1 px，可關）。
  7. `ReplayClock` 在 `replay_speed != 1`（僅 debug）時，拍攝時間也用縮放後的時間軸：`start + round(idx*1000/(fps*speed))`；speed=1 時與規格公式相同。
- **影響**：無資料格式變更。
- **建議的版本號**：patch
- **決定**：

### [2026-12-07] P4：mock 標記在 Stage 0 產物上的位置
- **提出者**：edge_client 的 AI
- **要改什麼**：`SignalsReport`（以及可能的 `SelectionResult`）新增 `mock: bool = False`。
- **為什麼**：AGENTS.md 規則 6 要求 mock 輸出標 `mock: true`，但這兩個 model 沒有這個欄位。目前只能把 mock 寫在 RunManifest 和 `SignalsReport.detector["mock"]`。
- **影響**：桌機讀 signals/selections 的程式不用改（選填欄位）。
- **建議的版本號**：minor
- **決定**：

### [2026-12-07] P5：公開 `_check_strategy_params`
- **提出者**：edge_client 的 AI
- **要改什麼**：`dsn_protocol.models._check_strategy_params` 改成公開名稱並在 `__init__` 匯出；`MotionSignal`、`StereoSignal`、`SelectionSweep`、`canonical_json` 也在 `__init__` 匯出。
- **為什麼**：edge 目前直接 import 私有函式與子模組名稱，合約內部重構時容易壞。
- **影響**：無。
- **建議的版本號**：patch
- **決定**：
