# 夜間報告：edge_client E0–E3（Jetson Orin Nano，2026-12-07 22:25–22:45）

依今晚規則：沒有安裝任何套件、沒用 sudo、沒改網路、沒改 `common/`（只在 `common/PROPOSALS.md` 新增 P1–P5）、沒有 git commit／push、沒有做 E4 之後的里程碑。目前沒有真實錄影，E1–E3 的測試都用程式產生的合成影片和合成訊號。

> ⚠️ **先看這條：有另一個 agent 同時在寫 `edge_client/`**
> 我開始工作約 1 分鐘後（22:26:30–22:26:32），有程式在 `edge_client/` 寫入了 `tools/env_check.py`（32 KB）、`tests/test_env_check.py`、`README_edge.md`、`requirements-jetson.txt`，以及 `tools/__init__.py`、`tests/__init__.py`、`edge_client/__init__.py`。這些檔案權限都是 0600，而且是在 1.5 秒內一起寫出來的，不是我寫的。本機同時有 Codex app（`/usr/lib/chatgpt/resources/codex app-server`，19:58 啟動）在執行，推測是它。我觀察了 3 分鐘（22:28:30–22:31:28），之後到 22:42 都沒有新的寫入。
> - 我的處理：**沒有覆蓋那份 E0**。我審閱後認為品質良好、符合規格，就直接採用並驗證（下面 E0 的「做了什麼」有分開標示）。`README_edge.md` 是在它的內容後面追加的。
> - **我可能蓋掉的東西**：`mkdir` 時我用 `echo` 寫了 `edge_client/__init__.py`（一行 docstring），那時檔案已經存在（0600），原內容無法復原（未進 git）。推測原本也只是一行 docstring，但無法確認。
> - **請明早確認**：那個 agent 是不是你啟動的？如果它也在做 E1–E3，兩邊的檔案可能互相衝突，請只保留一份。

---

## 里程碑 E0 回報
- **做了什麼**
  - `edge_client/tools/env_check.py`、`edge_client/tests/test_env_check.py`、`edge_client/requirements-jetson.txt`、`edge_client/README_edge.md`：**由另一個 agent 寫的**（見上方）。我審閱並執行驗證，程式沒有修改；README 有追加內容（見 E1–E3）。
  - `docs/encoder_parity/nano.json`：由我執行 `dsn_protocol.encode --fingerprint` 產生（7 個變體，cv2 4.8.0、numpy 1.26.4）。
  - `data/env/edge_env.json`：由我執行 env_check 產生。
- **怎麼驗證**
  ```
  python -m pytest common/tests            # 41 passed
  python -m pytest edge_client/tests       # 當時 25 passed（test_env_check）
  python -m dsn_protocol.encode --fingerprint --out docs/encoder_parity/nano.json
  python -m edge_client.tools.env_check
  ```
- **結果**（取自 `data/env/edge_env.json`）
  | 項目 | 值 |
  |---|---|
  | L4T | R39.2.1（`nvidia-l4t-core 39.2.1-20260806224157`），Ubuntu 24.04.4 |
  | JetPack | `nvidia-jetpack` 中繼套件**未安裝**，記為 null（apt 候選 7.2.2-b56） |
  | CUDA／cuDNN／TensorRT | 13.2.86／9.20.0.46／10.16.2.10（Python binding 在 `/usr/lib/python3.12/dist-packages/tensorrt`） |
  | nvpmodel | 25W（id 1） |
  | jetson_clocks | off（從 sysfs 判斷 min≠max；`--show` 需要 root，記為 null 並附原因） |
  | Python | 3.12.3，venv，system-site-packages = true |
  | numpy | 1.26.4（系統版，< 2 ✔） |
  | cv2 | 4.8.0，`/usr/lib/python3.12/dist-packages/cv2/__init__.py`，**CUDA：NO**，GStreamer：YES 1.24.2；沒有 pip 版 opencv |
  | torch | **未安裝** → `torch.cuda.is_available()` 無法判斷（列為 problem，附修法） |
  | ultralytics／torchvision | 未安裝 |
  | 網路 | 1.1.1.1 走 `wlP1p1s0`（Wi-Fi，enabled）；tailscale Running；`mmcli -L`：No modems；lsusb 只看到 PX4 FMU v5、Realtek hub、藍牙，**沒有 4G 數據機**。`usb0`／`usb1` 是 L4T USB gadget 介面，不是數據機 |
  | encoder fingerprint | `docs/encoder_parity/nano.json`，和目前載入的 cv2／numpy 版本一致 |
- **偏離規格的地方**
  - 規格要求 fingerprint 產生後「然後 commit」：依今晚規則**沒有 commit**。
  - `torch.cuda.is_available()` 為 null（沒裝 torch），不是 False。原因和修法見下。
- **需要人決定或轉達給另一台機器的事**
  - **torch 怎麼裝**（我沒裝）：需要 CUDA 13.x、aarch64、cp312、含 sm_87 的版本。候選來源寫在 `README_edge.md`：(1) NVIDIA／Jetson AI Lab 的 JetPack 7 pip index；(2) jetson-containers 對應 L4T r39 的映像；(3) PyTorch 官方 cu130 aarch64 wheel（JetPack 7 是 SBSA CUDA，可能可用）。三個都沒驗證過。裝完跑 env_check，確認 `arch_list` 含 sm_87（env_check 會自動檢查）。
  - 之後 `pip install ultralytics --no-deps`，再逐一補依賴。每一步之後都重跑 env_check，確認 numpy < 2，且 cv2 路徑沒變。
  - 要不要裝 `nvidia-jetpack` 中繼套件（需要 sudo；不裝的話 manifest 的 JetPack 版本會一直是 null，只有 L4T 版本）。
  - 桌機 S0 做完 fingerprint 後，執行 `python -m dsn_protocol.encode --compare docs/encoder_parity/nano.json docs/encoder_parity/<desktop>.json`，結果寫到 `docs/encoder_parity/README.md`。
- **下一個里程碑的前置條件是否滿足**：E1 是 ✔（只需要 cv2 和 ffprobe，都有）。

---

## 里程碑 E1 回報
- **做了什麼**
  - `edge_client/runinfo.py`：共用工具，包含 repo／data 路徑、git 狀態（dirty 時終端機警告）、host 資訊（nvpmodel、jetson_clocks、L4T），以及 `RunManifest` 的建立與寫入。
  - `edge_client/source/video.py`：ffprobe（退回 OpenCV）讀影片資訊、`count_frames`（以 OpenCV 實際解出的幀數為準）、`StereoVideo` 迭代 sbs／dual、`split_sbs`。dual 左右幀數不一致時報錯，不截短。
  - `edge_client/source/register.py`：CLI `python -m edge_client.source.register`。把影片**複製**到 `data/episodes/<id>/`，算 sha256，寫 `EpisodeSource` 到 `episode.json`。另外做了低位元率警告、episode_id 驗證、可選的 `--calib`，已存在時需要 `--force`。
  - `edge_client/source/replay.py`：`ReplayClock`，有 realtime 和 as_fast_as_possible 兩種模式。落後時記錄 lag 統計，不跳幀。可以注入時鐘，方便測試。
  - `edge_client/source/rectify.py`：讀寫 `stereo.yaml`（FileStorage），用 `stereoRectify` 加 `initUndistortRectifyMap`。T 的單位要明確設定 `t_unit_m`，基線換算後不合理就報錯。沒有校正檔時回傳 None，並顯示「STEREO DISABLED」警告。
  - `edge_client/tests/fixtures/synth.py`：產生合成紋理、已知平移和視差的左右影像、MJPEG 影片，以及理想的校正檔。
  - `edge_client/tests/test_source.py`：21 個測試。
- **怎麼驗證**：`python -m pytest edge_client/tests/test_source.py`
- **結果**：**21 passed**。涵蓋：64 幀 320×240（每眼）MJPEG 的幀數、sbs 切割（右眼 = 左眼平移 6 px）、dual 迭代、dual 幀數不一致時報錯（登錄時和解碼時都會檢查）、奇數寬度報錯、ReplayClock 的拍攝時間公式（29.97 fps）、realtime 的等待和 lag 記錄（落後 150 ms 記為 late，落後 50 ms 不算）、as_fast_as_possible 不 sleep、校正檔讀寫、以公釐寫的 T 會被拒絕，以及 CLI 和 `--help`。
- **偏離規格的地方**
  - 驗收要求「用一段真實 episode 產生 episode.json」：**沒做，因為沒有真實錄影**。
  - `replay_speed != 1`（只限 debug）時，拍攝時間也用縮放後的時間軸；speed = 1 時和規格公式完全一樣（PROPOSALS P3-7）。
  - 低位元率門檻是我的推論：H.264 1080p 每眼 8 Mbps，依像素數線性縮放；HEVC／AV1 門檻減半；其他 codec 不檢查。sbs 的每眼位元率用「檔案位元率 / 2」近似。
  - `recorded_wall_ms` 只在影片的 creation_time 帶時區時才填，否則是 null，不猜時區。
- **需要人決定的事**：錄影到底是 sbs 還是 dual？校正檔裡 T 的單位是公尺還是公釐？（後者要在 `extract_default.yaml` 設定 `stereo.t_unit_m`。）
- **下一個里程碑的前置條件是否滿足**：程式部分 ✔；真實 episode ✘。

---

## 里程碑 E2 回報
- **做了什麼**
  - `edge_client/stage0/params.py` 和 `edge_client/configs/extract_default.yaml`：抽取參數，包括 motion、detector、stereo，用 pydantic 驗證（為什麼不放在合約裡，見 PROPOSALS P1）。
  - `edge_client/stage0/motion.py`：LK 稀疏光流。左眼轉灰階、縮放到長邊 640；每 10 幀或追蹤點少於 50 時重新取點；加了 forward-backward 檢查（1 px）。
  - `edge_client/stage0/detect.py`：`Detector` 介面（`describe()`、`detect()`）。實作有 `YoloeDetector`（TensorRT 或 PyTorch，**未驗證**）、`DisabledDetector`（需要明確設定 `kind: none`）、export 和單張圖片測試的 CLI。如果 ultralytics 不存在、engine 不存在、engine 的類別和詞彙表不一致，或 CUDA 不可用，都會明確報錯並說明修法，不會默默改用 CPU。
  - `edge_client/stage0/stereo.py`：先校正，再縮到長邊 640，跑 SGBM，換算深度。輸出 `valid_ratio`、左中右三區的中位深度、`open_ratio_lcr`、`front_min_m`。
  - `edge_client/stage0/extract.py`：CLI `python -m edge_client.stage0.extract`。先寫 `.tmp`，幀數和 episode.json 一致才換名。輸出包括 `signals_report.json`（各訊號的 mean、p50、p95、max、fps）、`signals_version`（參數＋偵測器描述＋校正檔 sha＋git commit），以及 run manifest（開始時寫一次，結束時更新 notes，notes 裡有 valid_ratio 的 p10、p50、p90）。用假偵測器時 `mock: true`。
  - `edge_client/tests/fixtures/fake_detector.py`：測試用的假偵測器（mock）。
  - `edge_client/tests/test_stage0_extract.py`：17 個測試。
- **怎麼驗證**
  ```
  python -m pytest edge_client/tests/test_stage0_extract.py
  # 合成 720p 的實際 CLI 試跑（輸出在 /tmp/dsn_bench，不在 data/）：
  python -m edge_client.stage0.extract --config /tmp/dsn_bench/s0.yaml --extract-config /tmp/dsn_bench/x.yaml --data-root /tmp/dsn_bench/data
  ```
- **結果**：**17 passed**。
  - 靜止影片：位移最大值 < 0.05 px。
  - 平移影片（dx = 1、3、−2 px／幀，換算到 640 尺度是 2、6、4 px）：每一幀的誤差都 < 10%。經過 MJPEG 壓縮再解碼的 4 px 也 < 10%。
  - 已知視差的平面：中、右兩區的中位深度誤差 < 10%；純白畫面的 `valid_ratio` < 0.05。
  - jsonl 每一行都能通過 `FrameSignals` 驗證；report 和 manifest 都能通過合約 model 驗證；參數或 commit 改變時 `signals_version` 也會變。
  - **合成資料的耗時（不是真實資料，只能當參考）**：1280×720 每眼的 sbs MJPEG，150 幀，偵測器關閉，nvpmodel 25W，jetson_clocks off。

    | 訊號 | mean ms | p95 ms | FPS |
    |---|---|---|---|
    | decode | 26.1 | 27.5 | 38.4 |
    | motion | 10.2 | 18.2 | 97.7 |
    | stereo（校正＋SGBM 96 視差） | 167.3 | 173.7 | **6.0** |
    | total | 203.6 | 212.5 | 4.9 |

    合成紋理的 valid_ratio 約 0.85，不代表真實走廊。
- **偏離規格的地方**
  - **YOLOE 從來沒有執行過**，因為沒有 torch 和 ultralytics。模型檔名 `yoloe-11s-seg.pt`、`YOLO(engine)` 的載入方式、`set_classes`／`get_text_pe`、export 參數，都是依照 ultralytics API 的記憶寫的。
  - 驗收要求「在真實 episode 上跑完，回報各訊號的 FPS 和 valid_ratio 的 p10、p50、p90」：**沒做**（沒有錄影，也沒有偵測器）。
  - `front_min_m` 取第 5 百分位，不是最小值；前方區域定義為中間 1/3 欄 × 中間 1/3 列（P3-5）。
  - 小於 640 的來源也會放大到 640；第 0 幀 `mean_disp_px = null`、`n_tracks = 0`；多了 forward-backward 檢查（P3-6）。
  - `FrameSignals` 和 `SignalsReport` 沒有 `mock` 欄位，所以 mock 只標在 manifest 和 `detector["mock"]`（P4）。
- **需要人決定的事**
  - 裝好 torch 和 ultralytics 之後，確認 YOLOE 權重的實際名稱，再跑 `python -m edge_client.stage0.detect --export` 和 `--image` 驗證。
  - SGBM 在 720p 每眼只有約 6 fps。Stage 0 是離線的所以不影響正確性，但如果之後要即時使用，可能需要降低 `num_disparities` 或長邊。
- **下一個里程碑的前置條件是否滿足**：E3 只讀快取的訊號，可以先用不含偵測的訊號跑 fixed 和 motion。yolo 和 stereo_hybrid 需要偵測器（✘）。

---

## 里程碑 E3 回報
- **做了什麼**
  - `edge_client/stage0/strategies.py`：fixed、motion、yolo、stereo_hybrid 四種策略，加上共通規則（第 0 幀一定選、min_gap、max_gap）；`select_with_stats` 會回傳統計（強制選幀數、被 min_gap 擋掉的數量、低 valid 的幀數等）；`SELECTORS[strategy](signals, params, fps)` 是統一介面；`budget_search` 對主要門檻做二分搜尋。訊號不足以支撐某個策略時（例如沒跑偵測器卻要用 yolo）會報錯。
  - `edge_client/stage0/select.py`：CLI `python -m edge_client.stage0.select`。展開 `SelectionSweep.expand()`，每組參數輸出一個 `SelectionResult`（selection_id 用合約的 `make_selection_id`）。預算模式下，每個 target 對 sweep 中「其他 grid 參數」的每一組組合各搜尋一次。也寫 `sweep_summary.csv` 和 run manifest（含各 selection 的統計，例如 stereo_hybrid 的 `n_low_valid`）。成功後會提醒 rsync。
  - `edge_client/tests/test_stage0_select.py`：32 個測試。
- **怎麼驗證**
  ```
  python -m pytest edge_client/tests/test_stage0_select.py
  python -m edge_client.stage0.select --config /tmp/dsn_bench/s0.yaml --data-root /tmp/dsn_bench/data
  ```
- **結果**：**32 passed**。涵蓋手造序列下每個策略的選幀結果、min_gap（任兩幀間隔 ≥ 3 幀）、max_gap（間隔 ≤ 8 幀）、motion 的累積與 null 處理、yolo 的新類別／面積變化／類別消失／conf_min、stereo_hybrid 的開放空間觸發／低 valid 只用 yolo／參考幀規則、budget 搜尋（fixed 和 motion 對 1 到 25 個目標都精確收斂；novelty 誤差在 ±1 內；達不到的目標回傳最接近值）、CLI 的 sweep＋budget（每個 JSON 都能通過合約驗證，selection_id 可以重算），以及沒有偵測時拒絕執行、加 `--skip-unavailable` 時跳過並記錄。合成 720p 試跑的 `sweep_summary.csv` 數字合理：fixed 0.5 s 選 10 幀、1.0 s 選 5 幀；budget 的 5 幀和 10 幀都精確命中。
- **偏離規格的地方**
  - 驗收要求「真實 episode 的 sweep_summary.csv」：**沒做**（沒有錄影）。
  - 規則解讀：max_gap 用 `>=`、fixed 從上一個關鍵幀起算、stereo_hybrid 的參考是最近一個 stereo 有效的關鍵幀（P3-1 到 P3-4）。
  - 統一介面的寫法（P2）。
  - 預算模式的門檻四捨五入到 6 位有效數字後再重算一次幀數，所以 summary 裡的數字就是實際結果。
- **需要人轉達給桌機的事**：E3 跑完真實資料後，執行 `rsync -av data/episodes data/signals data/selections <server>:<repo>/data/`（目前 `data/` 只有 `env/edge_env.json`，還沒有東西可以同步）。
- **下一個里程碑的前置條件是否滿足**：E4 需要桌機 S1 的 mock 伺服器，以及人確認可以開始。今晚依規則**沒有開始 E4**。

---

## 總結

`python -m pytest common/tests edge_client/tests` → **136 passed**（common 41 個；edge 95 個 = env_check 25、source 21、extract 17、select 32）。所有 CLI 的 `--help` 都正常：`tools.env_check`、`source.register`、`stage0.extract`、`stage0.select`、`stage0.detect`。

`common/` 只有 `PROPOSALS.md` 有追加 P1–P5，其他沒動。未提交的檔案：`edge_client/**`、`docs/encoder_parity/nano.json`、`docs/night_report_E0-E3.md`、`common/PROPOSALS.md`。

## 明早需要人做的事

1. **確認另一個寫入 `edge_client/` 的 agent**（推測是 Codex）是誰啟動的、有沒有還在進行的工作。避免兩份實作互相覆蓋。`edge_client/__init__.py` 的原內容被我覆蓋了。
2. **審閱後 commit**。建議分成：`E0: env check + nano encoder fingerprint`、`E1: episode source, replay clock, rectify`、`E2: stage0 signal extraction`、`E3: stage0 selection strategies`。`docs/encoder_parity/nano.json` 要進 git。
3. **安裝 torch**（CUDA 13、cp312、sm_87；候選來源見 README_edge.md）、torchvision，再 `pip install ultralytics --no-deps` 並補依賴。每一步都重跑 `python -m edge_client.tools.env_check`。
4. 決定要不要安裝 `nvidia-jetpack` 中繼套件（sudo），以及實驗期間 `jetson_clocks` 要開還是關（目前是 off、25W）。
5. **錄一段真實 episode**，再依序跑：`register`（確認 sbs 或 dual、T 的單位）→ `extract` → `select`，補齊 E1、E2、E3 的真實資料驗收（各訊號 FPS、valid_ratio 的 p10／p50／p90、sweep_summary）。
6. 跑 YOLOE 的 export 和單張測試，視實測 FPS 決定模型大小（TASK 要求在 E2 決定）。
7. 審閱 `common/PROPOSALS.md` 的 P1–P5，並填寫「決定」欄。
8. 4G 數據機目前沒有插上（E5 才需要）。

## 未驗證的部分

- `edge_client/stage0/detect.py` 的 **`YoloeDetector`、`export_engine`、`--export`／`--image` CLI**：從來沒有執行過（沒有 torch 和 ultralytics）。測試只涵蓋「沒有 ultralytics 時會明確報錯」這條路徑。具體有疑慮的點：權重檔名、TensorRT engine 載入後的 `names` 是否等於 prompt 字串、`task="segment"`、`predict(half=..., device=...)` 的參數。
- `extract_default.yaml` 預設 `backend: tensorrt`，但 engine 還不存在。直接執行 extract 會明確失敗並提示先 export；目前只有設 `detector.kind: none` 才能跑。
- 所有耗時數字都來自**合成** MJPEG 影片，不代表真實 H.264／H.265 錄影的解碼成本，也不代表真實走廊的 valid_ratio。
- 真實 episode 的 register、extract、select 都沒跑過。ffprobe 對真實 mp4（H.264／HEVC）的位元率、creation_time 解析，只用 MJPEG/AVI 測過。
- 校正檔只用「理想針孔、R=I」的合成檔測過；真實校正的 `stereoRectify`（alpha=0 會裁切）以及深度精度都沒驗證過。
- jetson_clocks 狀態是從 sysfs 推論的（沒有 root），EMC 時脈沒有檢查。
