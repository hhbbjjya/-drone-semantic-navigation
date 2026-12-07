# 任務規格：edge_client（Jetson Orin Nano）

> 開始前，先讀 `AGENTS.md` 和 `common/PROTOCOL.md`。本檔是 Nano 端的完整規格，三份文件都是硬性規範。

## 0. 你的角色

本機負責三件事：

| Stage | 工作 | 需要 4G | 需要 VLM |
|---|---|---|---|
| 0 | 讀錄影、抽取每幀訊號、跑四種選幀策略（離線） | 否 | 否 |
| 2 | 在真實 4G 上量 **g**：payload 大小 → 送達時間 | 是 | 否 |
| 3 | 依真實時間回放 episode，把選中的幀編碼後經 4G 上傳 | 是 | 否 |

本機**不跑 VLM**，也**不做畫質掃描**（那是桌機 Stage 1 的工作）。

### 建議的程式結構

可以依實際需要調整，但 CLI 名稱必須和本檔一致：

```
edge_client/
  __init__.py
  tools/env_check.py
  source/        register.py  video.py  replay.py  rectify.py
  stage0/        extract.py   motion.py  detect.py  stereo.py  strategies.py  select.py
  transport/     client.py    preflight.py  radio.py
  stage2/        netprobe.py
  stage3/        run.py
  tests/         fixtures/  test_*.py
  README_edge.md
  requirements-jetson.txt
```

所有指令都在 repo 根目錄執行：`python -m edge_client.<模組>`。

---

## 1. 硬體與環境（先讀，坑都在這裡）

**硬體**

- Jetson Orin Nano 8GB，ARM64，JetPack 6.x（實際版本由 E0 確認）。
- CPU 和 GPU 共用 8GB 記憶體，**一次只載入一個模型**。
- 沒有硬體影片編碼器。本專案只傳 JPEG 關鍵幀，不做 H.264 串流。

**Python 環境**

- **venv**：`python3 -m venv --system-site-packages .venv`。不加這個參數就用不到 JetPack 的 TensorRT 和 OpenCV binding。
- **NumPy**：JetPack 的 OpenCV 和 TensorRT 是對 NumPy 1.x 編譯的，要保持 `numpy<2`。每次安裝套件後都用 E0 檢查。
- **PyTorch**：必須用 NVIDIA 為這個 JetPack 版本編譯的 wheel，或用 jetson-containers 的映像。PyPI 上一般的 aarch64 torch 不支援 Jetson GPU。
- **ultralytics**：安裝時可能會連帶裝 torch 和 opencv-python，把正確的版本蓋掉。建議用 `pip install ultralytics --no-deps`，再逐一補齊依賴。E0 必須印出最後實際載入的 torch 和 cv2 路徑。
- **OpenCV**：回放錄影檔用 JetPack 版就夠。日後如果要直接接 CSI 攝影機（GStreamer `nvarguscamerasrc`），需要有 GStreamer 支援的 OpenCV；pip 版 opencv-python 沒有。

**電源模式**

- 所有耗時數據都會受電源模式影響。實驗期間固定一種 `nvpmodel` 模式，`jetson_clocks` 也維持同一狀態。
- 兩者都要寫進 manifest 的 `host`。

**偵測器**

- **COCO 訓練的 YOLO11n／YOLOv8n 不能用**：COCO 沒有 door、fire extinguisher、exit sign 這些類別。
- 改用 **YOLOE**（Ultralytics 有支援，例如 `yoloe-11s-seg`，以實際可用的名稱為準）：
  1. 用 `dsn_protocol.vocab.yoloe_prompts()` 設定類別。
  2. 在 Nano 本機匯出 TensorRT engine。engine 不能跨機器使用，也不能跨 TensorRT 版本使用。
  3. 匯出失敗時改用 PyTorch 推論，並在 `signals_report.json` 的 `detector` 欄位寫明實際的 backend。
- 模型大小先從最小的開始，到 E2 再依實測 FPS 決定。

---

## 2. 禁止事項（原設計中被移除的部分）

- **不要用應用層 sleep 模擬頻寬或延遲。** 原本的 `--sim-bandwidth-kbps` 和 `--sim-delay-ms` 已刪除。
  - 沒有 4G 時，直接走 LAN 做功能測試，manifest 的 `network.label` 標成 `lan`。
  - 真的需要模擬時，用核心層的 `tc netem`／`tbf`（先確認 `modprobe sch_netem` 可用），並把完整的 tc 指令寫進 manifest 的 `notes`，`network.label` 也要標明是模擬（例如 `sim_netem_2mbps`）。
- **不要在程式裡綁定網卡 IP**：這樣做會和 Tailscale 衝突，見 E4。
- **不要用 Base64**，只用 multipart 二進位。
- **不要自己寫影像編碼或縮放**，一律呼叫 `dsn_protocol.encode.encode_image()`。
- **不要傳右眼影像。** 所有策略都只傳左眼。
- **`side_info`（偵測和幾何摘要）預設不傳**，只有 Stage 3 設定 `side_info: true` 時才附上。
- **不要修改 `common/`。**

---

## 3. 里程碑（一次一個，做完回報後停下來）

### E0 環境檢查

指令：`python -m edge_client.tools.env_check`

輸出 `data/env/edge_env.json`，至少包含以下項目：

**系統**

- L4T／JetPack 版本（`/etc/nv_tegra_release`、`dpkg -l nvidia-jetpack`）
- `nvpmodel -q`、jetson_clocks 狀態
- Python 版本

**套件**

- torch 版本和 `torch.cuda.is_available()`
- TensorRT 版本
- cv2 的版本和實際路徑，以及 `cv2.getBuildInformation()` 中 CUDA 和 GStreamer 的狀態
- numpy 和 ultralytics 的版本

**網路**

- 介面清單
- `ip route get 1.1.1.1` 的介面
- Wi-Fi 狀態（`nmcli radio wifi`）
- `tailscale status --json` 摘要
- `mmcli -L` 和 `lsusb` 的結果，用來辨識 4G 數據機的類型

**編碼器一致性**

- 執行 `python -m dsn_protocol.encode --fingerprint --out docs/encoder_parity/<hostname>.json`，然後 commit。

**驗收**

- 檔案有產生。某一項取不到時記為 null 並附上原因，不可以整個失敗。
- `torch.cuda.is_available()` 為 False 時，回報要寫清楚原因和修法。
- `pytest common/tests` 全部通過。

---

### E1 錄影來源與回放時鐘（`edge_client/source/`）

**影片格式**

- 支援 `--layout sbs`：左右並排的單一檔案，左半是左眼。
- 支援 `--layout dual`：`left.*` 和 `right.*` 兩個檔案。
- `frame_idx` 是左眼的解碼順序。
- dual 模式要檢查左右幀數一致，不一致就報錯，**不可以默默截短**。

**登錄影片**

指令：`python -m edge_client.source.register --episode <id> --layout ... --files ...`

1. 把影片放進 `data/episodes/<id>/`。
2. 計算 sha256。
3. 用 ffprobe（或 OpenCV）取得 codec、位元率、fps、幀數、解析度。
4. 寫成 `EpisodeSource`，存為 `episode.json`。

位元率偏低時要警告，因為參考畫質已經被錄影壓縮過了。例如 1080p 每眼低於 8 Mbps 的 H.264。

**回放時鐘 `ReplayClock`**

- 拍攝時間公式：`t_capture_wall_ms(frame_idx) = start_wall_ms + round(frame_idx * 1000 / fps)`。
- `realtime` 模式：依時鐘節奏送出幀。處理跟不上時要記錄 lag，**不可以默默跳幀**。
- `as_fast_as_possible` 模式：不等時鐘，盡快處理。

**雙目校正**

- 讀 `calib/stereo.yaml`（OpenCV FileStorage 格式，包含 `K1 D1 K2 D2 R T image_size`）。
- 用 `stereoRectify` 加 `initUndistortRectifyMap` 產生校正映射。
- 沒有校正檔時停用 stereo 訊號，並明確提示。

**驗收**

- pytest 用程式產生的小影片（例如 64 幀、320×240 的 MJPEG）測試：幀數、sbs 切割、ReplayClock。
- 用一段真實 episode 產生 `episode.json`。

---

### E2 Stage 0：訊號抽取（離線，處理全部幀）

指令：`python -m edge_client.stage0.extract --config <stage0.yaml>`，會處理 config 裡的每個 episode。

逐幀計算，每幀寫一行 `FrameSignals` 到 `data/signals/<episode>/signals.jsonl`。

**motion（光流）**

- 左眼轉灰階，縮到長邊 640。
- 用 Lucas-Kanade 稀疏光流。每 10 幀，或追蹤點少於 50 個時，用 `goodFeaturesToTrack` 重新取點。
- 輸出相對上一幀的平均位移（像素，以 640 尺度計），以及追蹤點數。

**detections（偵測）**

- 在左眼原圖上跑 YOLOE。
- conf ≥ 0.05 的框全部存下來，選幀時再用 `conf_min` 篩選。
- 座標用來源像素的 xyxy，類別用詞彙表的 id。

**stereo（雙目，有校正檔才算）**

- 校正後縮到長邊 640，跑 `StereoSGBM`。
- 輸出以下欄位：
  - `valid_ratio`：有效視差的像素比例。
  - 左、中、右三區的中位深度。
  - `open_ratio_lcr`：各區有效像素中，深度大於 `open_depth_m`（預設 4.0 m）的比例。
  - 前方中央區的最近距離。
- **一定要輸出 `valid_ratio`。** 走廊白牆紋理很少，SGBM 會有大片無效視差，這個值是判斷 stereo 訊號能不能信的依據。

**計時**

- 每種訊號各自用 monotonic clock 計時，寫在該幀對應的 `ms` 欄位。解碼時間寫在 `decode_ms`。
- 這一步不需要即時處理：全部幀都算，耗時只用來報告成本。

**Manifest**

Stage 0 的每次執行（E2 和 E3 都算）都要用 `new_run_id(0)` 產生 run_id，並寫一份 `data/runs/<run_id>/manifest_edge.json`。

**報告：`signals_report.json`（`SignalsReport`）**

- 每種訊號耗時的 mean、p50、p95、max，以及換算的 FPS。
- `signals_version` = `short_hash(抽取參數 + edge git commit)`。
- `host`：包含 nvpmodel 和 jetson_clocks 狀態。
- `detector`：模型檔、backend、輸入尺寸、prompts。

**驗收**

- pytest 涵蓋：
  - 靜止的合成影片，光流位移 ≈ 0。
  - 平移的合成影片，位移和真值的誤差 < 10%。
  - jsonl 的每一行都能通過 `FrameSignals` 驗證。
- 在一段真實 episode 上跑完，回報各訊號的 FPS，以及 `valid_ratio` 分布的 p10、p50、p90。

---

### E3 Stage 0：選幀策略（只讀快取的訊號，不重算）

指令：`python -m edge_client.stage0.select --config <stage0.yaml>`

**統一介面**

`select(signals: list[FrameSignals], params: dict, fps: float) -> list[int]`。參數名稱以 `dsn_protocol.models.STRATEGY_PARAMS` 為準。

**所有策略共通的規則**

- 第 0 幀一定選。
- 和上一個關鍵幀的間隔小於 `min_gap_s` 時不選。
- 間隔超過 `max_gap_s` 時，強制選當前幀。

**四種策略**

| 策略 | 什麼時候選這一幀 |
|---|---|
| `fixed` | 每隔 `interval_s` 秒選一幀 |
| `motion` | 從上一個關鍵幀起累積的平均位移 ≥ `disp_threshold_px` |
| `yolo` | 只看 conf ≥ `conf_min` 的框。和上一個關鍵幀相比，出現新的類別，或任一類別的框總面積（佔畫面比例）相對變化 ≥ `novelty` |
| `stereo_hybrid` | 當 `valid_ratio ≥ valid_ratio_min` 時，`open_ratio_lcr` 和上一個關鍵幀的 L1 距離 ≥ `open_space_delta`；或 yolo 條件成立 |

`stereo_hybrid` 遇到 `valid_ratio` 太低的幀時，只看 yolo 條件，並統計這種幀的數量一起回報。

**參數掃描（sweep）**

1. 用 `SelectionSweep.expand()` 展開 config 的參數網格。
2. 每組參數輸出一個 `SelectionResult`，存到 `data/selections/<episode>/<selection_id>.json`。
3. 寫一份 `sweep_summary.csv`，欄位為 selection_id、strategy、params、n_frames、frames_per_min。

**預算模式（`target_frames`）**

- 對每種策略的主要門檻做二分搜尋，找出選幀數最接近目標的參數：
  - fixed：`interval_s`
  - motion：`disp_threshold_px`
  - yolo、stereo_hybrid：`novelty`
- 輸出對應的 `SelectionResult`，並在 summary 標記 `budget_target`。

**驗收**

- pytest 用手造的訊號序列，驗證每個策略的選幀結果、min/max gap 規則、二分搜尋會收斂。
- 真實 episode 的 `sweep_summary.csv` 數字合理。
- 完成後提醒人：把 `data/episodes`、`data/signals`、`data/selections` rsync 到桌機。

---

### E4 傳輸客戶端（`edge_client/transport/`）

**HTTP 連線**

- 用 `requests.Session`（keep-alive）。timeout 設為 `(5 秒連線, 可設定的讀取時間)`。
- multipart 寫法：`files={"meta": (None, meta_json, "application/json"), "image": ("frame.jpg", data, "image/jpeg")}`。
- 用 prepared request 的 body 長度記錄 `http_body_bytes`。

**時鐘同步**

- `sync_clock(n=16) -> ClockSyncResult`，內部用 `ClockSyncResult.from_samples()`。

**上傳 worker**

- 單一 FIFO 佇列，同時只有一個請求在傳。
- 記錄 `queue_wait_ms = t1 − t_enqueue`。
- 上傳到一半不中斷，是否準時由事後分析判斷。
- 可選的 `drop_stale_ms`：送出前如果 `wall_ms() − t_capture > drop_stale_ms`，就不送，記為 `dropped_stale`。

**紀錄**

- 每幀用 `CsvLog` 寫一列 `EdgeTxRecord` 到 `data/runs/<run_id>/edge_tx.csv`。
- ack 的 `sha256_ok` 為 false 時，status 記為 `sha_mismatch`。

**網路前置檢查（preflight）**

為什麼不綁網卡 IP：送往 Tailscale 100.x 位址的封包會走 `tailscale0`，實際用哪張實體網卡由 tailscaled 依照預設路由決定，在程式裡綁 IP 沒有作用。所以改成開跑前檢查三件事：

1. `ip route get 1.1.1.1` 的介面等於 config 指定的 4G 介面（label 為 `lan` 時跳過這項）。
2. Wi-Fi 已經關閉（`nmcli radio wifi` 顯示 disabled）。
3. `tailscale ping -c 5 <server>` 是直連還是 via DERP。走 DERP 時要醒目警告（量到的是 4G 加上中繼伺服器），並寫進 manifest。

任一項不符就拒絕執行。除非加上 `--allow-preflight-fail`，而且要把哪一項沒通過寫進 manifest 的 `notes`。

**驗收（契約測試 `edge_client/tests/test_contract.py`）**

對桌機 S1 的 `--mode mock` 伺服器，在 LAN 上送 20 幀，確認：

- sha 全部正確。
- CSV 欄位完整。
- clock sync 的 `error_bound` 有值。
- 故意送錯 sha 時，收到 400。

---

### E5 Stage 2：網路探測（真實 4G，量 g）

指令：`python -m edge_client.stage2.netprobe --config <stage2.yaml>`

**流程**

1. preflight。
2. 用 `new_run_id(2)` 產生 run_id，呼叫 `/v1/runs/<id>/start` 送出 manifest。
3. clock sync ×16。
4. iperf3 上行測速（`iperf3 -c <server> -t N -J`；伺服器要先開好 `iperf3 -s`），再 ping ×20。
5. 探測。
6. 再做一次 iperf3 和 ping。
7. clock sync ×16。
8. 呼叫 `/finish`。

**探測內容**

- payload 用 `os.urandom` 產生隨機位元組，不可壓縮。
- 大小依 `payload_kb`，每個大小送 `repeats_per_size` 次，用 `shuffle_seed` 打亂順序。
- 每次間隔 `interval_s` 秒。
- 每次寫一列 `ProbeRecord` 到 `g_probe.csv`。

**無線電指標**

先辨識數據機的類型，再實作對應的 backend：

| backend | 適用情況 |
|---|---|
| `mmcli` | 由 ModemManager 管理的數據機（先 `mmcli -m <n> --signal-setup=5`，再 `--signal-get`） |
| `at` | 用序列埠下 AT 指令。指令依晶片廠牌不同，例如 Quectel 是 `AT+QENG="servingcell"` |
| `hilink` | Huawei HiLink 類的 USB 網卡，透過它本機的 HTTP API 讀取信號 |
| `none` | 以上都不行時使用，並在 manifest 註明 |

- 探測期間每 `radio_poll_s` 秒寫一列 `RadioStats` 到 `radio.csv`。
- manifest 的 `radio_start` 和 `radio_end` 分別取第一筆和最後一筆。
- **取不到的欄位填 null，不可以編造。**

**驗收**

1. 先在 LAN 上跑一次（label=`lan`），確認所有檔案和 manifest 都正確產生。
2. 再在 4G 上跑一次 smoke test（每個大小 3 次）。
3. 回報 Tailscale 的路徑（直連或 DERP）、無線電指標，以及各大小的 RTT 中位數。

---

### E6 Stage 3：端到端回放

指令：`python -m edge_client.stage3.run --config <stage3.yaml>`

**流程**

1. preflight。
2. run start，送出 manifest（含 network、host、config）。
3. clock sync ×16。
4. 用 `ReplayClock(realtime)` 回放。遇到 `selection_id` 裡的幀：
   - 用 `encode_image()` 依 `encode` 參數編碼。ROI 模式時，用 signals 裡的偵測框和 `roi_from_detections()` 算出裁切範圍。
   - 放進上傳佇列。
5. 回放結束後，等佇列清空。
6. clock sync ×16。
7. 呼叫 `/finish`。

**其他規則**

- `side_info: true` 時，`FrameMeta.side_info` 要附上該幀的偵測摘要和 stereo 摘要；`false` 時必須是 null。
- 回放落後超過 1 幀時間時要記錄下來，結束時回報最大的 lag。

**驗收**

1. 在 LAN 上完整跑一段 episode，伺服器用 offline 模式。確認 `edge_tx.csv` 和 `server_rx.csv` 的筆數一致，sha 全部正確。
2. 再在 4G 上跑一次。

---

## 4. 交付物

- `edge_client/README_edge.md`：
  - 安裝步驟，包含 torch wheel 的實際來源和版本，以及 YOLOE 的匯出指令。
  - 每個 CLI 的用法。
- `edge_client/requirements-jetson.txt`：列出實際使用的版本。torch、TensorRT、cv2 不列在這裡，改寫在 README 的安裝步驟中。
- pytest 全部通過；每個 CLI 都有 `--help`。
