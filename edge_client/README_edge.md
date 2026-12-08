# edge_client（Jetson Orin Nano）

規格在 `edge_client/TASK_edge_client.md`。所有指令都在 repo 根目錄、啟用 `.venv` 之後執行。

## 安裝

```bash
python3 -m venv --system-site-packages .venv   # 一定要加，才看得到 JetPack 的 TensorRT／OpenCV
source .venv/bin/activate
pip install -e ./common
pip install -r edge_client/requirements-jetson.txt
```

- 這台的 venv 是由 `/usr/bin/python3.12`（3.12.3）建立的。
- 測試一律用 `python -m pytest`。直接打 `pytest` 會用到系統的 `/usr/bin/python3`，看不到 venv 裡的套件。
- **torch**：**尚未安裝**（2026-12-07 E0）。本機是 L4T R39.2.1、CUDA 13.2、cuDNN 9.20、TensorRT 10.16、Python 3.12；`nvidia-jetpack` 中繼套件未安裝（apt 候選 7.2.2）。需要的是「CUDA 13.x、aarch64、cp312、含 sm_87」的 torch。候選來源（**都還沒驗證，由人選定後在這裡寫下實際來源與版本**）：
  1. NVIDIA／Jetson AI Lab 為 JetPack 7 提供的 pip index（確認對應 CUDA 13 與 Orin）。
  2. jetson-containers 的 PyTorch 映像（對應 L4T r39 的 tag）。
  3. JetPack 7 改用 SBSA 版 CUDA，PyTorch 官方 cu130 aarch64 wheel 也許可用；裝完用 env_check 確認 `packages.torch.arch_list` 含 `sm_87`（不含時 env_check 會列為 problem）。
  裝完後再 `pip install ultralytics --no-deps`，逐一補齊缺的依賴，每次都重跑 env_check，確認 numpy 仍 < 2、cv2 仍是 `/usr/lib/python3.12/dist-packages`。
- **TensorRT**：使用 JetPack 內建版本，版本以 `edge_env.json` 的 `packages.tensorrt` 為準。
- **YOLOE 匯出指令**（**未驗證**：寫的時候 torch／ultralytics 都還沒裝）：
  ```bash
  # 先確認 extract_default.yaml 的 detector.model（權重檔名以實際 ultralytics 版本為準）與 detector.engine 路徑
  python -m edge_client.stage0.detect --export --extract-config edge_client/configs/extract_default.yaml
  python -m edge_client.stage0.detect --image some_frame.jpg      # 單張試跑，印出框
  ```
  匯出失敗時，把 `detector.backend` 改成 `pytorch`（明確設定，會寫進 `signals_report.json` 的 `detector.backend`）。
- **ffprobe**：`register` 用它讀 codec／位元率（系統已有 `/usr/bin/ffprobe`）；沒有時退回 OpenCV，位元率可能是 null。

## E0 環境檢查

```bash
python -m edge_client.tools.env_check                                           # → data/env/edge_env.json
python -m dsn_protocol.encode --fingerprint --out docs/encoder_parity/$(hostname).json
python -m pytest common/tests
python -m pytest edge_client/tests
```

- 讀不到的項目記為 null，原因寫在 `unavailable`（key 是該項目的路徑，例如 `system.nvpmodel`）。整個檢查不會因為單一項目失敗而中止。
- 需要人處理的狀況列在 `problems`，每項都附修法，終端機也會印成 WARNING。加 `--strict` 時，有 problem 就以 exit code 1 結束（檔案仍會寫出）。
- **jetson_clocks 狀態**：一般使用者執行時，用 sysfs 判斷：每個 CPU cpufreq policy 和 GPU devfreq 都是 min == max 時視為開啟。`method` 欄位會寫明用的是這個判斷法。以 root 執行時，另外附上 `jetson_clocks --show` 的原文。
- **cv2**：記錄實際載入的路徑，並列出 pip 安裝的 `opencv-*` 套件。如果載入的 cv2 和 pip 版在同一個 site-packages，會列為 problem（pip 版可能蓋掉了系統版）。
- **ultralytics**：只讀套件的中繼資料取得版本，不 import。
- **Tailscale**：只記錄摘要，不記錄對端的公網位址。`cur_addr_set` 只代表上一次連線的狀態；直連或走 DERP 的正式判斷是 E4 preflight 的 `tailscale ping`。
- **4G 數據機**：記錄 `mmcli -L`、`lsusb`，以及名稱像行動網路的介面（`wwan*`、`usb*`、`enx*` 等）。用 USB vendor id 比對出的候選只是推測，E5 才決定無線電指標的 backend。

## CLI

| 指令 | 里程碑 | 說明 |
|---|---|---|
| `python -m edge_client.tools.env_check [--out PATH] [--strict]` | E0 | 環境檢查 |
| `python -m edge_client.source.register --episode ID --layout sbs\|dual --files F [F2] [--calib stereo.yaml] [--force]` | E1 | 複製影片到 `data/episodes/ID/`、算 sha256、寫 `episode.json` |
| `python -m edge_client.stage0.extract --config S0.yaml [--extract-config X.yaml] [--force]` | E2 | 每幀訊號 → `signals.jsonl`、`signals_report.json`、run manifest |
| `python -m edge_client.stage0.detect [--export] [--image IMG]` | E2 | YOLOE engine 匯出／單張測試（未驗證） |
| `python -m edge_client.stage0.select --config S0.yaml [--skip-unavailable]` | E3 | 參數掃描＋預算模式 → `data/selections/ID/` |

所有指令都有 `--data-root`（預設 `<repo>/data`），測試用它把輸出導到暫存資料夾。

## E1–E3 重點

- **register**：檔案是「複製」不是搬移。`n_frames` 以 OpenCV 實際解出的左眼幀數為準（和 Stage 0 用同一個解碼器）；dual 左右幀數不同直接報錯。位元率門檻：H.264 1080p 每眼 8 Mbps，依像素數線性縮放，HEVC/AV1 減半，其他 codec 不檢查。sbs 的每眼位元率 = 檔案位元率 / 2（近似）。
- **抽取參數**：`edge_client/configs/extract_default.yaml`（合約的 ExperimentConfig 放不下，見 `common/PROPOSALS.md` P1）。全部參數＋偵測器描述＋校正檔 sha256＋edge git commit 雜湊成 `signals_version`。
- **校正檔的 T 單位**：`stereo.t_unit_m`（公尺為 1.0，公釐為 0.001）。基線換算後不在 (0, 1] m 會直接報錯，不會猜。
- **沒有校正檔** → stereo 訊號全部 null（終端機警告）；**`detector.kind: none`** → detections 全部 null，yolo／stereo_hybrid 選幀會拒絕執行（`--skip-unavailable` 才會跳過並記錄在 manifest）。
- **選幀規則的解讀**（min/max gap 邊界、stereo_hybrid 參考幀等）寫在 `edge_client/stage0/strategies.py` 的 docstring，並列在 `common/PROPOSALS.md` P3 待確認。
- E3 完成後要把 Stage 0 產物同步到桌機：`rsync -av data/episodes data/signals data/selections <server>:<repo>/data/`。
