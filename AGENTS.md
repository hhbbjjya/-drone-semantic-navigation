# AGENTS.md：給所有 AI 開發工具的共用規則

Codex 會直接讀這份檔案，Claude Code 則透過 `CLAUDE.md` 讀到它。開始任何工作前，請依序讀：

1. 本檔
2. `common/PROTOCOL.md`
3. 你所在機器的任務檔：
   - Jetson Orin Nano：`edge_client/TASK_edge_client.md`
   - RTX 5070 Ti 桌機：`vlm_server/TASK_vlm_server.md`

## 這個專案在研究什麼

研究問題是：**4G 傳輸條件**（可用頻寬帶來的畫質限制，以及延遲）**如何影響 VLM 對走廊地標的語意辨識成功率**。

實驗拆成兩個可以分開量的函數：

- **f（畫質→辨識率）**：完全離線量。
- **g（檔案大小→送達時間）**：在真實 4G 上量，不需要 VLM。

最後用少數端到端實驗驗證兩者組合起來的預測。

會這樣拆，是因為 HTTP 走 TCP，影像位元組在傳輸中不會改變。這也是下面很多規則的原因：任何在路上「偷偷改影像」的步驟，都會讓 f 和 g 無法組合，等於毀掉整個實驗設計。

## 資料夾分工

| 路徑 | 內容 | 誰可以改 |
|---|---|---|
| `common/` | 共用合約：`dsn_protocol` 套件和 `PROTOCOL.md` | **只有人**（AI 寫提案到 `common/PROPOSALS.md`） |
| `edge_client/` | Nano 端程式 | Nano 上的 AI |
| `vlm_server/` | 桌機端程式 | 桌機上的 AI |
| `annotations/` | 人工標註（進 git） | 人；桌機的標註工具會寫入 |
| `docs/` | 一致性檢查結果等文件 | 兩邊都可以新增自己的檔案 |
| `data/` | 影片、快取、實驗輸出（不進 git） | 依 PROTOCOL §3.2 |
| 其他既有資料夾（例如離線 room scan 工具） | 不在本任務範圍 | **不要動** |

## 硬性規則

1. **只改你那台機器負責的資料夾。** 需要對方配合時，寫進你的回報裡讓人轉達，不要去改對方的程式。
2. **合約只能 import，不能複製。** 欄位、單位、檔名一律使用 `dsn_protocol`；CSV 用 `dsn_protocol.csvio.CsvLog`。
3. **時間規則：**
   - 時間點用 `dsn_protocol.timing.wall_ms()`（int 毫秒）。
   - 耗時用 `mono_ns()` 和 `elapsed_ms()`。
   - 禁止直接相減兩台機器的 wall clock。
4. **影像規則：**
   - 編碼只能呼叫 `dsn_protocol.encode.encode_image()`。
   - 伺服器收到的影像要原封不動地存檔，也要原封不動地送進 VLM。
5. **不可默默降級。** CUDA、TensorRT、YOLOE engine、數據機、Tailscale 直連等任何一項不可用時，要明確報錯並說明怎麼修，或是把降級狀況寫進 manifest 並在終端機明顯警告。不可以悄悄換成替代方案。
6. **不可產生假數據：**
   - mock 模式的輸出一律標 `mock: true`。
   - 測試資料放在各自的 `tests/fixtures/`。
   - 不可以把模擬、估計或寫死的數值放進 `data/runs/`。
   - 量不到的值就填 null，並記錄原因。
7. **每個 run 都要寫 manifest**（`RunManifest`）。沒有 manifest 的輸出視為無效。
8. **一次只做一個里程碑。** 流程是：寫程式 → 寫並跑 pytest → 回報 → **停下來等人確認**，不要自行進入下一個里程碑。
9. **規格看起來不合理或做不到時，先提出來。** 不要自行改規格，也不要「先做個差不多的」。
10. **依賴套件各自管理：**
    - `edge_client/requirements-jetson.txt`
    - `vlm_server/requirements.txt`
    - 兩邊都用 `pip install -e ./common` 安裝合約套件。
    - 不要在 repo 根目錄放共用的 requirements。

## 程式風格

- 使用 Python 3.10 以上，加上 type hints、`pathlib`、`logging`。正式輸出不要用 `print` 除錯。
- CLI 用 `argparse`。每個指令都要有 `--help`，並以 `python -m <package>.<module>` 執行。
- 設定一律寫在 YAML，讀入後用 `dsn_protocol.load_experiment_config()` 驗證；不要在程式裡寫死實驗參數。
- 程式碼要跨平台。桌機可能是 Windows：路徑用 `pathlib`，不要依賴 bash。Jetson 專用的部分除外。

## Git

- 小步提交，commit message 開頭寫里程碑編號，例如 `E2: stereo signal extraction`。
- 不要提交 `data/`、模型權重（`*.pt`、`*.engine`、`*.onnx`、`*.gguf`、`*.safetensors`）或 `.venv/`。
- 每個 run 的 manifest 會記錄 git commit。有未提交的修改（dirty）時，要在終端機警告。

## 每個里程碑的回報格式

```
## 里程碑 Xn 回報
- 做了什麼：檔案清單，每個一句話
- 怎麼驗證：實際執行的指令
- 結果：pytest 摘要＋關鍵輸出（數字、檔案路徑）
- 偏離規格的地方：沒有就寫「無」；有的話說明原因
- 需要人決定或轉達給另一台機器的事
- 下一個里程碑的前置條件是否滿足
```
