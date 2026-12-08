# N1：資料與工具盤點（Nano，唯讀）

盤點日期：2026-12-08。機器：Jetson Orin Nano（`uname -r` = 6.8.12-1021-tegra）。repo HEAD `9b88ddd`。

範圍與方法：
- `~/Documents/Codex/` 全程唯讀。只有 `find`／`cat`／`grep`／`ffprobe` 讀取，以及用 `np.memmap(mode="r")` 讀影像，沒有寫入、移動或停止任何程序。
- `~/Documents/Codex/sg2loc-codex-2026-12-08/g.copying` 是 Codex 正在複製的 `2026-12-02/g` 副本，盤點時排除。
- 量測腳本放在 scratchpad（`n1_scan.py`），不進 repo。原始結果 JSON 也在 scratchpad。縮圖拼貼在 `outputs/n1/`（被 `.gitignore` 的 `outputs/` 排除）。
- 表格中的數字都由 `n1_scan.py` 從原始 CSV／影像重算。引用 Codex 報告的地方會附檔案路徑。

## 0. 前置檢查

| 項目 | 結果 | 證據 |
|---|---|---|
| git 是否最新 | `git pull` 後 HEAD = origin/main = `9b88ddd`，工作樹乾淨 | `git log origin/main -1` |
| common 版本是 1.0.1？ | **不是，是 1.0.0**。各分支都沒有 1.0.1 | `common/dsn_protocol/models.py:28 PROTOCOL_VERSION = "1.0.0"`、`common/pyproject.toml:7`、`pip show dsn-protocol` → 1.0.0；`git log --all -S'1.0.1' -- common` 無結果 |
| pytest | `183 passed, 1 skipped in 69.81s` | `.venv/bin/python -m pytest common/tests edge_client/tests -q` |

→ 版本不符已列在「需要人決定的事」第 1 項。因為本任務是唯讀盤點，不受合約版本影響，所以繼續做完。

---

## 1. 錄影

### 1.1 三種格式與時鐘

| 格式 | 產生程式 | 影像 | 時間戳欄位 | 時鐘來源 |
|---|---|---|---|---|
| **A. raw mono8＋`*_sensor.csv`** | LibArgus `dual_argus_sof`（例：`~/Documents/Codex/2026-12-02/g/work/manual-capture/dual_argus_sof.cpp`） | 每目 640×360，只存 Y 平面，逐幀串接成 `*_sensor.csv.mono8`（230400 B/幀）。**不是 JPEG，沒有量化表**；**灰階** | `host_steady_ns`、`frame_time_ns`、`sensor_timestamp_ns`、`sof_tsc_ns`、`sof2_tsc_ns`、`eof_tsc_ns`、`exposure_ns`、`readout_ns`；新版另有 `frame_duration_ns`、`request_tag`（R1 系列再加 gain） | `sof_tsc_ns`：VI 硬體 SOF，**Tegra TSC**（R1 的 `settings.json` 寫明 `"frame_clock": "Tegra TSC, VI hardware SOF"`）。`host_steady_ns`：`std::chrono::steady_clock`（= CLOCK_MONOTONIC，`dual_argus_sof.cpp:121-123`）。TSC 與 MONOTONIC 差一個常數偏移，記在 `camera-clock.txt`（例：hallway-aligned `cntvct_ns − monotonic ≈ 18.757 s`） |
| **B. JPEG 檔＋`*_frames.csv`** | GStreamer `nvarguscamerasrc → nvjpegenc → appsink`（`~/Documents/Codex/2026-11-19/ji3u/outputs/record_stereo.py:71-78`） | 1920×1080 彩色 JPEG。量化表第一個值 = 5 → IJG 品質約 83–85（nvjpegenc 預設） | `pts_ns`、`running_time_ns`（兩欄相同） | **GStreamer running time**（`record_stereo.py:100`：`segment.to_running_time(buffer.pts)`）。兩目在同一個 pipeline，共用 pipeline clock |
| **C. H.264 MKV 分段** | `~/Documents/Codex/2026-11-20/v/work/recording/stereo_video.py`（splitmux，x264） | 1280×720 彩色 H.264，約 2.47 Mbps（`TAG:BITSPS=2469604`），每段約 15 s | Matroska packet PTS | GStreamer PTS（同一 pipeline）。沒有 SOF，也沒有曝光 metadata（`corridor_libsgm/report.md:7`） |

IMU（只有格式 A 的部分錄影有）：
- 格式：`pixhawk/highres_imu.csv`，pymavlink 讀 USB MAVLink `HIGHRES_IMU`，另存原始 `wire.mavlink`。
- 欄位：`sysid, compid, imu_id, mavlink_seq, sensor_time_us, host_read_monotonic_ns, fields_updated, ax..gz`。
- 時鐘有兩個：
  - `sensor_time_us` 是 **PX4 開機時鐘**。`pixhawk/config.json` 寫 `"sensor_clock_epoch": "unverified"`。
  - `host_read_monotonic_ns` 是 Jetson **CLOCK_MONOTONIC** 在 serial read 完成時的取樣值（`config.json`：`"host_timestamp": "MONOTONIC sampled when serial read completes"`）。
- 所以：
  - **IMU 收件時間和影像 `host_steady_ns` 是同一個時鐘**。
  - **影像 SOF（TSC）和 IMU 感測時間（PX4）是不同時鐘**，要靠 `camera-clock.txt` 的常數偏移，加上 `clock-before/after` 的 MAVLink TIMESYNC 映射。

### 1.2 主要錄影（場景都是由縮圖拼貼判讀）

左右偏差的算法：每張左幀找時間最近的右幀，取 |右−左| 的中位數和 p95。格式 A 用 `sof_tsc_ns`，B 用 running time，C 用 PTS。

| 錄影（路徑在 `~/Documents/Codex/` 底下） | 錄製時間（start.txt 或目錄日期） | 左／右幀 | 長度 | 解析度／格式 | 曝光 | L/R 偏差 中位數／p95 | IMU（重疊段） | 場景 |
|---|---|---|---|---|---|---|---|---|
| **2026-12-02/g/outputs/hallway-aligned** | 2026-12-02 15:22:26 → 15:29:59 | 13462／13463 | 448.7 s | 640×360 mono8 | 8 ms | **0.037／0.053 ms**（SOF） | 22588 筆，中位間隔 18.03 ms，重疊段 50.0 Hz，覆蓋 99.98% 影像時間 | **走廊**約 55–245 s，有門、海報、公告欄；其餘是桌面 |
| 2026-12-02/g/outputs/hallway-imu-recalibrated | 2026-12-02 17:24:12 | 11567／11570 | 385.7 s | 640×360 mono8 | 8 ms | 0.036／0.047 ms（SOF） | 19483 筆，中位 19.97 ms，50.0 Hz，99.98% | **走廊**約 30–245 s；約 275 s 後相機放在桌上 |
| 2026-12-01/d/outputs/hallway-stereo-imu-170342 | 2026-12-01 17:03:42 | 3568／3564 | 119.4 s | 640×360 mono8 | 33 ms | **5.815／5.822 ms**（未對準） | 6594 筆，50.0 Hz，100% | 桌面 0–40 s，**走廊** 45–119 s |
| 2026-12-01/d/outputs/hallway-stereo-imu-manual | 2026-12-01 17:05:54 | 3395／3394 | 113.8 s | 640×360 mono8 | 33 ms | 4.008／4.014 ms（未對準） | 5908 筆，50.0 Hz，99.94% | **走廊** 0–75 s，之後是實驗室 |
| 2026-11-20/v/outputs/stereo_video_20261123_163342 | 2026-11-23 16:33（MKV creation_time 08:33:47Z） | 14432／14434（左 35 段、右 34 段） | 481.0 s | 1280×720 **彩色** H.264 | 無 metadata | 3.0／7.0 ms（PTS，最大 32 ms） | **無** | **走廊**約 35–290 s；其餘是桌面 |
| 2026-11-19/ji3u/outputs/handheld_01 | 2026-11-19 14:12 | 1803／1805 | 60.0 s | 1920×1080 JPEG q≈83–85 | 未記錄 | 3.30／8.06 ms | 無 | 實驗室，非走廊 |
| 2026-11-19/ji3u/outputs/handheld_shortexp_211938 | 2026-11-19 21:19 | 1807／1808 | 60.2 s | 1920×1080 JPEG q≈83–85 | 4 ms（settings） | 11.06／12.70 ms | 無 | 實驗室（暗），非走廊 |
| 2026-11-16/…/work/slam/imu-charuco-01…07 | 2026-11-17 16:53 至 11-18 16:46 | 1768–3568 | 59–119 s | 640×360 mono8 | 33 ms | 每段是一個固定值，0.099–6.997 ms（例：07 = 3.697 ms） | 有，各約 50 Hz，覆蓋約 100% | 標定板／台架，非走廊 |
| 2026-11-20/v/outputs/R1_{charuco,aruco}_20261123_* | 2026-11-23 17:20–18:09 | 3860–20388 | 129–680 s | 640×360 mono8 | 8 ms | 0.004–0.027／0.010–0.044 ms（已對準） | **無** | 標定板／實驗室 |
| 2026-11-19/ji3u/outputs/charuco_*、test_01、sync_motion_01 | 2026-11-19 | 154–1954 | 5–65 s | 1920×1080 JPEG q≈83–85 | — | 3.3–12.0／8.1–14.0 ms | 無 | 標定板／實驗室 |
| 2026-11-16/…/work/slam/checkerboard-01/02/04 | 2026-11-17 | 約 2216 | 74 s | 640×360 mono8 | 33 ms | 3.96–8.22 ms | 無 | 棋盤格（**01 讀出來是條紋**，見下方） |
| 2026-12-02/g/work/{live,capture} | 2026-12-02 14:41／14:45 | 865／866 | 29 s | 640×360 mono8 | 33／8 ms | live 7.41 ms；capture 0.006 ms（p95 5.45，包含對準前） | capture 有，50 Hz | 桌面（對準測試） |

短測或冒煙錄影（< 30 s、非走廊；完整數字在 scan JSON）：
- 11-17：jazzy live-capture、calibration-script-smoke、stereo-smoke、stereo-pitch、openvins-camera-live(-repeat)
- 11-20：live/live2/live3
- 11-21：followup fixed/pulse1/pulse2
- 11-23：r1/smoke
- 11-24：factors6/live_static/capture（全黑，鏡頭被蓋住）

其他：
- **讀不出正常影像**：jazzy-live-capture、calibration-script-smoke、stereo-smoke、checkerboard-01 的 mono8 用 640×360 逐列讀取時是條紋雜訊（見各自的 contact sheet）。原因查不到；只記錄現象。
- `2026-11-19/ji3u/work/multiboard_capture_fixture` 是 PNG 測試夾具，不是錄影，已排除。
- repo 外的 `~/slam_vio/dual_test`（11-16，21 張 JPEG）和 `~/camera_test/captures`（空，11-02）不是連續錄影。

### 1.3 「Codex 做過雙目時間戳對準」的那一段

指的是 **`2026-12-02/g/outputs/hallway-aligned`**（同一天的重錄 `hallway-imu-recalibrated` 用同一套方法）。依據：
- 目錄內有 `alignment.json`。
- 產生它的腳本是 `2026-12-02/g/work/manual-capture/run.sh`：呼叫 `dual_argus_sof 0 1 1 align`，結束後跑 `check_alignment.py`。

對準是**在錄影當下改相機相位**，不是事後重算時間戳。做法如下：
1. 左右兩顆 IMX477 各開一個獨立的 LibArgus capture session，沒有硬體同步（`camera.log`：`no hardware synchronization is configured`）。兩邊都請求固定幀長 33,333,334 ns，曝光固定 8 ms（`dual_argus_sof.cpp:79-84`）。
2. 啟動 3 s 後讀兩邊最新的 VI SOF（Tegra TSC），算出相位 `phase = (right_sof − left_sof) mod 33,332,350`，並折到 ±半週期（`dual_argus_sof.cpp:261-269`）。
3. 如果 |phase| ≥ 50 µs，就對**領先的那一眼**送一次幀長 = 33,333,334 + |phase| ns 的單次 capture request，並用 `setClientData(1)` 標記。這一幀被拉長，相位因此被推到接近 0（`:270-280`）。hallway-aligned 的紀錄是 `Measured phase ns=-929000 side=1 requested ns=34262334`（`camera.log`）。
4. 錄完後，`2026-11-20/v/work/followup/check_alignment.py` 用 SOF 最近鄰配對，算 request 前後的相位、漂移和最大差。hallway-aligned 的結果：
   - 對準前中位數 −0.929 ms，對準後 −0.037 ms
   - 對準後最大 56 µs、漂移 −0.12 ppm
   - 對準後 13401 對、446.7 s，`post_tail_passing_100_us: true`
5. 轉 ROS1 bag 時（`2026-12-02/g/work/stereo-convert.py:39-57`），每張左幀用 SOF 找最近的右幀，同一張右幀不重複使用，差距超過 100 µs 的配對丟掉。結果記在 `openvins-imu-recalibrated/pairing.json`：11415 對，中位數 0.036 ms，最大 0.048 ms，跳過 0 張。

本次重算結果：hallway-aligned 全段 SOF 偏差中位數 0.037 ms、p95 0.053 ms、最大 0.929 ms（最大值是對準前的頭 3 s），與 `alignment.json` 一致。

相較之下：
- **12-01 的兩段沒有做對準**。整段都是固定相位差 5.8 ms／4.0 ms，因為兩顆相機自由跑、相位由啟動時機決定。
- 11-17 的 imu-charuco 系列也沒有對準。

### 1.4 IMU 與影像的重疊和時鐘

- 所有帶 IMU 的錄影都有重疊。以同一個 CLOCK_MONOTONIC 比較 IMU `host_read_monotonic_ns` 和影像 `host_steady_ns`，重疊覆蓋 99.4–100% 的影像時間，重疊段約 50 Hz。
- 影像 SOF 和 IMU 感測時間不是同一個時鐘。目前的換算鏈：
  1. TSC → MONOTONIC：`camera-clock.txt` 的常數偏移
  2. MONOTONIC → PX4：TIMESYNC。12-02 兩段錄前錄後各量一次，線性內插；斜率約 −44 ppm（`2026-12-02/g/docs/codex/status/STATUS_REPORT.md:47`）
- 12-01 兩段**只有錄後一次** TIMESYNC：170342 沒有 clock-before／after；manual 只有 clock-after。

---

## 2. 場景（縮圖拼貼）

每段錄影每 5 秒取一張左眼畫面，共 44 張（44 段錄影各一張），存在 `outputs/n1/contact_<錄影名稱>.jpg`。名稱有重複的錄影，前面加上日期。

| 錄影 | 走廊？ | 門／門牌 | 拼貼 |
|---|---|---|---|
| hallway-aligned | 是（約 55–245 s，去回程） | 門很多、門框旁有小牌；以 320 px 縮圖**看不清門牌文字** | `outputs/n1/contact_hallway-aligned.jpg` |
| hallway-imu-recalibrated | 是（約 30–245 s） | 同上；245 s 有一張近拍的門和 QR 公告 | `outputs/n1/contact_hallway-imu-recalibrated.jpg` |
| hallway-stereo-imu-170342 | 是（45–119 s） | 有門 | `outputs/n1/contact_hallway-stereo-imu-170342.jpg` |
| hallway-stereo-imu-manual | 是（0–75 s） | 有門 | `outputs/n1/contact_hallway-stereo-imu-manual.jpg` |
| stereo_video_20261123_163342 | 是（約 35–290 s），**彩色** | 有門、紅色消防標示、禁菸牌（280 s） | `outputs/n1/contact_stereo_video_20261123_163342.jpg` |
| 其他全部 | 否（標定板、實驗室或全黑） | — | `outputs/n1/contact_*.jpg` |

門牌在原解析度能不能辨識，需要人看原始幀判斷。640×360 mono8 下的門牌文字只有幾個像素高，這一點正好會影響 f 的上限。

---

## 3. OpenVINS

| 項目 | 內容 | 證據 |
|---|---|---|
| 原始碼 | `~/Documents/Codex/2026-11-16/agents-md-codex-uav-vio-to/work/p1/open_vins`，commit `6948812`（2025-11-30 rpng master）。**有未提交修改**：`VioManager.cpp`、`UpdaterMSCKF.cpp`、新檔 `StateAudit.h` | `git -C … log -1`、`git status --short` |
| 編譯產物 | `…/work/p1/openvins-offline-build/libov_msckf_lib.so`。這是不依賴 ROS 的 Release library。12-02 另有多個改過的 lib：`2026-12-02/g/work/converge/*-lib/`、`root-cause/*-lib/` | `ldd 2026-12-01/d/work/stereo-run` |
| 回放執行檔 | `2026-12-01/d/work/stereo-run`（原始碼 `stereo.cpp`：用 OpenVINS 和 MINS 的 ROS1 bag decoder 寫的獨立 replay）。輸入是 ROS1 `stereo.bag`（左右整流後並排成 1280×360）＋ `/imu0` | `stereo.cpp:1-11`、`2026-12-02/g/work/replay-imu-recalibrated.sh` |
| ROS 2 | **Jazzy**（`ros-jazzy-ros-base 0.11.0-1noble.20261106`，`/opt/ros/jazzy`）。**OpenVINS 回放沒有用到 ROS 2**：Jazzy 只做過 talker/listener、EuRoC ros2 bag 訂閱和 PX4 IMU topic 測試 | `dpkg -l`、`2026-11-16/…/outputs/reports/P2_jazzy_live_integration.md:3-10` |
| 相機內參 | 整流後 pinhole：fx = fy = 436.0866，cx = 319.5，cy = 179.5，radtan 全 0，640×360。原始標定（2026-11-17 ChArUco）：左 fx/fy/cx/cy = 437.492/438.029/317.956/171.567，右 434.136/434.690/323.679/174.485；基線 80.27 mm | `2026-12-02/g/work/converge/recalibrated-.15-frameguard/kalibr_imucam_chain.yaml`；`2026-11-16/…/outputs/slam/imx477-calibration/calibration_rectified.json` |
| T_imu_cam（cam0） | 旋轉 ≈ [[0.0414, −0.0063, 0.9991], [−0.9991, 0.0005, 0.0414], [−0.0008, −1.0000, −0.0062]]，平移 (−0.0407, −0.0119, +0.0788) m（模長 89.5 mm）。cam1 = cam0 加上整流基線。來源是第 04 輪板＋IMU 的**診斷擬合**，不是 Kalibr 標定；光心到 IMU 實際尺量查不到 | 同上 yaml；`2026-11-16/…/work/px4-debug/motion-04-fit.json`；`STATUS_REPORT.md:49,55` |
| 相機–IMU 時間偏移 | `timeshift_cam_imu = −0.009527 s`（第 04 輪擬合），`calib_cam_timeoffset: false`（不線上估計） | 同上 yaml |
| IMU 雜訊 | accel noise 2.0e-3、accel rw 3.0e-3、gyro noise 1.6968e-4、gyro rw 1.9393e-5（EuRoC 值）。12-01 的 `input_summary.json` 明寫 **"EuRoC placeholders for diagnostic replay, not measured PX4 parameters"**。另外 `update_rate: 200.0`，但實際 IMU 是 **50 Hz** | `…/frameguard/kalibr_imu_chain.yaml`；`2026-12-01/d/outputs/hallway-stereo-imu-manual/openvins/input_summary.json` |
| use_stereo 和其他設定 | `use_stereo: true`、`max_cameras: 2`、`use_klt: true`、`num_pts: 200`、`max_clones: 11`、`max_slam: 50`、`up_msckf_sigma_px: 3`、`up_slam_sigma_px: 3`、`try_zupt: true`（`zupt_only_at_beginning: true`）、`init_dyn_use: true` | `…/frameguard/estimator_config.yaml` |
| 輸出 | 最終版是 Codex 修改過的 frame-guard／速度輔助版：<br>• hallway-aligned 有 13264 個位姿；最大單幀位移 0.134 m；**桌面回訪位置誤差中位數 4.46 m**<br>• recalibrated 有 11310 個位姿；終點離起點 13.10 m<br>軌跡與 state 在 `2026-12-02/g/outputs/openvins-*/trajectory.txt`、`state.csv`，以及 `converge/*/trajectory.txt` | `2026-12-02/g/outputs/openvins-semantic/validation-report.md:7-31` |
| 原版設定的結果 | 原視覺設定（1 px、原卡方門檻）**發散到 475 m／35,619 m**（第 89 s）。只改 3 px 的全程回放也會在約 317 s／181 s 超過 1 km | `2026-12-02/g/outputs/openvins-root-cause/diagnosis.txt:9-30` |
| 垂直漂移紀錄 | (1) 11-18 第 07 輪板資料：55–110 s **垂直 +7.15 m**、水平 1.02 m，垂直速度 +0.138 → +0.721 m/s。歸因是早期遺留的垂直速度加上視覺約束不足，不是單一的 IMU 噪聲或 ZUPT 問題（`2026-11-16/…/outputs/reports/P2_openvins_state_trace.md:3-21`、`P2_openvins_velocity_history.md`、`P2_openvins_capture07_imu_audit.md`、`P2_openvins_observation_gaps.md`）。(2) 12-02 走廊：用天花板平面做去回程一致性檢查，原錄影高度差中位數 0.24 m；**重錄回程全部偏低，中位數 2.62 m、p95 4.11 m**（`validation-report.md:35-41`） | 左列 |

---

## 4. YOLO

| 實驗 | 模型 | 輸入解析度 | Nano 上的速度 | 輸出位置 |
|---|---|---|---|---|
| repo YOLOE engine（12-08 15:24 匯出） | `yoloe-11s-seg`（.pt → ONNX opset 18 → TensorRT 10.16.2.10 FP16），13 類 corridor-v1：door, room_sign, fire_extinguisher, fire_hose_cabinet, exit_sign, elevator, stairs, water_dispenser, trash_bin, chair, bulletin_board, window, person | 640×640 | **查不到**：只有匯出紀錄，沒有推論計時 | `models/yoloe-11s-seg_corridor-v1.engine`（23.2 MB）、`~/yoloe_export.log` |
| edge_client detect | `edge_client/stage0/detect.py` 的 `YoloeDetector`；設定 `edge_client/configs/extract_default.yaml:14-19`（model `models/yoloe-11s-seg.pt`、engine 同上、imgsz 640） | 640 | **查不到**：程式註解和 `docs/night_report_E0-E3.md:104` 都寫「從來沒有執行過」。engine 是後來才匯出的，之後是否跑過，查不到紀錄 | 設計上寫到 signals 快取（E2）；`data/` 目前是空的 |
| Codex 11-20 走廊 YOLOE vs CLIPSeg | `yoloe-26n-seg.pt`＋MobileCLIP2，3 個提示 | imgsz 640，640×360 整流彩色左目 | **CPU**（torch 2.9.1+cpu，4 執行緒）：55 張中位數 302 ms、p95 332 ms，RSS 約 659 MB | `2026-11-20/v/work/corridor_semantics/benchmark/yoloe/runtime.json`、`2026-11-20/v/outputs/corridor_clipseg_yoloe/report.md` |
| Codex 12-02 語意地圖（`converge/infer.py`） | `yoloe-26n-seg.pt` | 640×360 | 查不到彙整數字（每張 elapsed 寫在各筆結果，但沒有彙總）；CPU 2 執行緒 | `2026-12-02/g/outputs/openvins-semantic/maps/` |
| Codex 12-08 OpenVINS＋YOLOE 影片 | `yoloe-26n-seg`（`samples.py`：有 CUDA 時用 `device=0, half=True`，conf 0.15） | imgsz 640 | **查不到**：`detect.log` 只記錄「1523 frames」 | `2026-12-02/g/outputs/openvins-semantic/openvins-yoloe-corridor*.mp4`、`2026-12-02/g/work/openvins-yoloe-video/predictions/` |

---

## 結論

1. 真正的**走廊雙目＋IMU**錄影有 4 段（12-01 兩段、12-02 兩段），都是 640×360 **灰階** mono8。另有 1 段**彩色** 1280×720 H.264 走廊錄影（11-23），但沒有 IMU，也沒有 SOF。
2. **只有 12-02 的兩段做過左右相位對準**，L/R 偏差約 0.04 ms。12-01 兩段有固定 4–6 ms 的偏差。
3. OpenVINS 在這台 Nano 上只有 **Codex 的 ROS-free 改版**能在走廊上不發散。它放在 Codex 的唯讀資料夾裡，原始碼也有未提交的修改。原版設定在走廊上會發散。外參、時間偏移和 IMU 雜訊都是診斷值或 EuRoC 佔位值。
4. repo 的 YOLOE-11s engine 已經匯出，但**在 Nano 上的速度從沒量過**。Codex 量過的只有 YOLOE-26n 在 CPU 上約 300 ms/張。

## 建議用哪一段錄影跑 N2，以及理由

**建議用 `~/Documents/Codex/2026-12-02/g/outputs/hallway-aligned`，並截取走廊段（約 50–250 s，確切邊界由人看 contact sheet 決定）。**

理由：
- **左右同步最好**：SOF 偏差中位數 0.037 ms、p95 0.053 ms。12-01 兩段有 4–6 ms 的固定偏差，在走廊手持晃動下會汙染雙目深度。
- **IMU 完整**：50 Hz，覆蓋 99.98% 影像時間；**錄前和錄後都有** TIMESYNC，可以做線性時鐘映射。12-01 只有錄後一次。
- **走廊段最長**（約 190 s，去回程都有），而且有門和公告欄。
- **Codex 已有一組能跑完、不發散的回放**（設定、軌跡、state 都在），可以當對照。
- **有已知回訪點**（出發和返回都拍到同一張桌面，Codex 測得 OpenVINS 回訪誤差 4.46 m），可以用來量 N2 自己的漂移。

次選是 `hallway-imu-recalibrated`：已知有 2.62 m 的垂直漂移，275 s 後相機放在桌上，而且沒有同錄影回環。

注意：這兩段都是**灰階 640×360**，詳見下一節第 2 項。

## 跑 N2 之前需要人決定的事

1. **合約版本**：任務說 common 應為 1.0.1，實際是 1.0.0，沒有任何分支有 1.0.1。是 1.0.1 還沒推上來，還是任務寫錯？
2. **影像來源 vs 研究問題**：
   - 走廊＋IMU 錄影只有 640×360 灰階。f 的 reference 上限會被限制在這個畫質，門牌文字可能只有幾個像素。
   - `encode_image()` 只收 3 通道 BGR（`common/dsn_protocol/encode.py:148`），所以灰階要先轉成三通道 BGR。這個轉換由誰做、要不要記進 manifest？
   - 另一個選項是彩色 1280×720 的 11-23 MKV。它已經被 H.264 壓縮過一次，而且沒有 IMU，跑不了 VIO。
   - 還是要重錄一段「彩色高解析度＋IMU＋SOF 對準」的走廊？
3. **用哪一份 OpenVINS**：
   - (a) 直接呼叫 Codex 資料夾裡的 `stereo-run` 和改版 lib。必須維持唯讀，而且依賴 Codex 的工作區。
   - (b) 在 `edge_client/` 底下用 upstream 加我們自己的設定重新編譯。原版在走廊會發散。
   - (c) 把 Codex 的修改整理成 patch，由人審核後再編譯。
   - 另外，ROS 2 Jazzy 有裝，但 OpenVINS 沒有 ROS 2 版本的 build。要不要走 ROS 2？
4. **校正參數是否接受診斷值**：
   - 外參 T_imu_cam 和時間偏移 −9.527 ms 來自 11-17 第 04 輪的擬合，當時的時鐘映射條件和現在不同。
   - IMU 雜訊是 EuRoC 佔位值，而且 `update_rate: 200` 與實際 50 Hz 不符。
   - N2 要沿用，還是先重新標定？
5. **N2 的位姿精度要求**：關鍵幀決策器需要多準的位姿？已知回訪誤差有 4.46 m，垂直漂移也有公尺級。要不要只用相對位姿（短窗）？
6. **YOLOE engine 量速**：需要在 Nano 上量 `yoloe-11s-seg_corridor-v1.engine` 的推論速度。這要用 GPU，可能和 Codex 正在跑的程序搶資源。請決定什麼時候量。
7. **讀不出影像的 4 段 11-17 mono8**（條紋）：要不要請 Codex 說明它們的實際記憶體格式？這不影響 N2。
