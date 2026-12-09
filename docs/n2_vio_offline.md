# N2：離線 OpenVINS 回放（hallway-aligned，**未校正**）

執行日期：2026-12-09（Nano，nvpmodel 25W／mode 1，jetson_clocks off；執行前後各記一次，都沒有變）。
- Run A：`outputs/n2/n2_A_20261209T063525Z`
- Run B：`outputs/n2/n2_B_20261209T063922Z`

這些輸出都不進 git。

## 一句話結論

- **upstream OpenVINS 6948812（不加 patch）＋Codex 的設定**跑完整段錄影：13310 幀全部送入，沒有掉幀。
- **走廊段（50–250 s）內，1 秒旋轉誤差 p95 0.77°，200 個窗口沒有一個超過 1.5°**，所以依任務給的判準「可以給決策器用」。
- **但位置在 267 s 之後發散**：最遠離起點 14.4 km，回訪誤差 383 m（Codex 是 4.46 m）。
- 走廊段內的高度漂移為 −4.57 m（−1.37 m/min）。
- **B 組（IMU 頻率改 50 Hz）的軌跡和 A 逐位元相同**，因為 upstream 根本不讀 `update_rate`。
- 每幀處理時間 p95 約 23 ms，低於 33 ms。

## 1. 做法

### 1.1 由人決定的範圍（N2 開工前確認）

| 項目 | 決定 |
|---|---|
| A 組的定義 | upstream 6948812 **不加 patch**，搭配 Codex「能跑完」那次的三個 yaml，逐位元複製。Codex 的修改已匯出成 patch，但要**審過才套用**。說明見 `edge_client/vio/patches/README.md` |
| 回放範圍 | 和 Codex 一樣跑完整段（第一幀後 4 s 到最後一幀前 1 s）。旋轉、高度、耗時只在走廊段 50–250 s 評估（以第一個左眼 SOF 為 0）。回訪誤差用 Codex 的桌面配對 |
| 相依套件 | `apt-get download` 下載後解到 `~/thirdparty/sysroot`，不改系統、不用 sudo |

### 1.2 OpenVINS 與 runner

- **原始碼**：`~/thirdparty/open_vins`，commit `69488123ed93…`，`git status` 乾淨。
- **編譯**：Release、`ENABLE_ROS=OFF`、`ENABLE_ARUCO_TAGS=OFF`，`make -j2`。
  - 關掉 ArUco 是因為本機 OpenCV 4.8 沒有 contrib 的 aruco；Codex 也是這樣編。設定檔裡 `use_aruco: false`。
  - 開工前記憶體有 2.2 GiB 可用、swap 5.9 GiB，沒有發生 OOM。
- **相依**：37 個 deb，清單和 Codex 的 `work/p1/debs` 相同，但沒有 eigen（系統已有）。
  - Boost 的 runtime `.so.1.83.0` 用系統版，在 sysroot 放 symlink。
  - dev 套件是 1.83.0-2.1ubuntu3.3，系統 runtime 是 …3.2，soname 相同。
- **Runner**：`edge_client/vio/runner/ov_replay.cpp`，我自己寫的，不依賴 ROS 或 MINS。餵資料的邏輯照 Codex 的 `2026-12-01/d/work/stereo.cpp`：
  - 依時間合併 IMU 與影像，同一時間戳時影像在前。
  - IMU 時間超過「影像時間＋時間偏移」才送入該幀。
  - 強制 `num_opencv_threads=1`。
  - 使用 `--include-zupt-start`。
  - 任何一幀沒送入就以非 0 結束。
- **函式庫雜湊**：`libov_msckf_lib.so` 的 sha256 是 `7cbe491b…`；runner 是 `7667d2f8…`。完整值在 manifest。

### 1.3 轉換（`python -m edge_client.vio.convert_hallway`）

照 Codex 的 `make_openvins_bench_bag.py`、`replay-hallway.sh` 的時鐘模型和 `stereo-convert.py`，逐步重做，但輸出成一般檔案，不是 ROS bag：
- 左右影像各自整流（R1/P1、R2/P2）。
- 每張左幀找 SOF 最近的右幀，差距超過 100 µs 就丟，同一張右幀不重用。
- IMU 只取 1/1/0 來源、時間嚴格遞增、收件時間和模型差 100 ms 以內、六軸都有更新的樣本。
- PX4 時間用 TIMESYNC 前後兩個錨點做線性映射，斜率 −44.457 ppm，四捨五入方式和 Codex 相同。

**和 Codex 的唯一差別：時間軸改成相機的 Tegra TSC**，也就是 `left_sensor.csv` 的 `sof_tsc_ns`。Codex 用的是 MONOTONIC。兩者只差常數 18,757,023,856 ns，濾波器看不出來，因為它只用時間差。

| 核對項目 | 本次轉換 | Codex（`replay-hallway-affine/bag/input_summary.json`） |
|---|---|---|
| 雙目配對數 | 13310（拒絕 0 張） | 13310 |
| IMU 樣本數 | 22234 | 22234 |
| TSC − MONOTONIC | 18,757,023,856 ns | 18,757,023,856 ns |
| PX4 時鐘斜率 | −44.4569 ppm | −44.4569 ppm |
| L/R SOF 差 | 中位數 0.037 ms，最大 0.056 ms | — |

10 個輸入檔和 4 個轉換輸出的 sha256 記在 `outputs/n2/input/conversion.json`，也複製到每個 run 的 `manifest.json`。

### 1.4 兩組的差異

- **A**：Codex `converge/original-.15-frameguard/` 的 `estimator_config.yaml`、`kalibr_imucam_chain.yaml`、`kalibr_imu_chain.yaml` 三個檔案原樣複製（sha256 `e98b6979…`、`dfca1ae9…`、`408ea8b6…`）。這份設定和 upstream EuRoC 有 11 個鍵不同：calib 全關、ZUPT 只在起步、3 px、單執行緒等。
- **B**：和 A 完全相同，只有 `kalibr_imu_chain.yaml` 的 `update_rate: 200.0 → 50.0` 這一行不同（`manifest.json` → `variant_changes`）。
- 兩組都標記 `calibration_status: "uncalibrated"`：
  - 外參和時間偏移 −9.527 ms 是 11-17 第 04 輪的診斷擬合。
  - IMU 雜訊是 EuRoC 的佔位值。
- 沒有調整任何其他參數。

### 1.5 時間戳是不是同一個時鐘（檢查）

- `traj_tum.txt` 每一行的 `t`，就是該幀左眼的 `sof_tsc_ns`，以 `秒.奈秒` 九位小數寫出。
- `run_replay.clock_check()` 把每個 t 解析回整數 ns，逐一比對原始 `hallway-aligned/left_sensor.csv` 的 `sof_tsc_ns` 欄。
- 結果：A **13264／13264 全部吻合**，而且嚴格遞增。B 也相同（`clock_check.json`）。
- 姿態是 OpenVINS 在該影像時刻的 IMU 狀態，也就是 IMU 時鐘的 t + timeshift。標記的時間是影像本身的 TSC。

## 2. 結果（A、B 並排；最右欄是 Codex 帶 patch 的版本，供參考）

Codex 那欄是用**同一支** `metrics.py` 去算 Codex 的 `trajectory.txt`。它的回訪中位數算出 4.4612 m，和 Codex 自己報告的 4.4612 m 相同，代表我的指標實作和 Codex 一致。

| 指標（走廊 50–250 s，除非另外註明） | A（upstream＋Codex 設定） | B（只改 50 Hz） | Codex frameguard（4 層修改，參考） |
|---|---|---|---|
| 送入幀數／掉幀 | 13310／0 | 13310／0 | — |
| 位姿數 | 13264 | 13264 | 13264 |
| **1 s 旋轉 vs 陀螺儀：中位數／p95／最大** | **0.274°／0.770°／1.494°** | 同 A | 0.231°／0.920°／2.019° |
| 大於 1.5° 的窗口比例 | **0／200** | 同 A | 3／200（1.5%） |
| 高度：Δz（走廊）、範圍 | **−4.57 m**、4.58 m | 同 A | −2.22 m、3.03 m |
| 高度漂移率（走廊） | **1.37 m/min** | 同 A | 0.67 m/min |
| 高度：Δz（全程 7.37 min） | **−500.5 m**（67.9 m/min） | 同 A | −2.57 m |
| 走廊內 1 s 位移：中位數／p95／最大 | 0.61／0.76／2.18 m | 同 A | 0.59／0.70／0.88 m |
| 最遠離起點 | **14,427 m** | 同 A | 57.4 m |
| 首次離起點超過 100 m／1 km | 267.5 s／319.1 s | 同 A | 從未 |
| **回訪誤差（27 對桌面），中位數／p95** | **383.2 m／803.0 m** | 同 A | 4.46 m／4.64 m |
| 每幀處理 p50／p95（全部幀） | 15.9／23.6 ms ※ | 15.6／22.5 ms | — |
| 每幀處理 p50／p95（走廊） | 18.8／24.4 ms ※ | 18.4／23.5 ms | — |
| 超過 33.3 ms 的幀比例 | 0.32% ※ | 0.17% | — |

※ A 執行期間，前約 67 s（06:35:42–06:36:49 UTC）和我跑的 pytest（nice 15）重疊，耗時可能略為偏高。**B 沒有任何重疊，耗時以 B 為準。**

指標的定義（`edge_client/vio/metrics.py`）：
- **旋轉**：走廊內連續、不重疊的 1 s 窗口。VIO 的相對旋轉 R(t0)ᵀR(t1)，對比原始陀螺儀在 [t0+dt, t1+dt] 的直接積分（不扣偏差），取兩者差的角度。200 個窗口全部有位姿，沒有被略過的窗口。
- **回訪**：Codex `original-metric-revisit.json` 的 27 對桌面配對（14.4 s 對 273–277 s，經雙目幾何驗證，實際相機位移約 2 cm）。算法和 Codex 的 `metric-revisit.py` 相同：比較 VIO 相機位移和雙目量到的位移。
- **耗時**：只計 `feed_measurement_camera()` 這一個呼叫，不含整流（已在轉換時先做）和讀檔。

### 2.1 交叉驗證：A 重現了 Codex 自己的消融結果

Codex 的 `openvins-root-cause/diagnosis.txt` 對同一份「3 px、原版程式碼」的設定報告了兩個數字，我們的 A 都對得上：

| Codex 報告 | A 實測 |
|---|---|
| 第 89 s（從 bag 起點算）離起點 18.1 m | 18.0 m（第一個 SOF 後 93 s，等於 bag 起點後 89 s） |
| 約 317 s 首次離起點超過 1 km | 319.1 s |

因此 A 的發散不是我們的轉換或 runner 出錯，而是 upstream 在這段錄影上的實際行為。

## 3. 這條軌跡能不能給決策器用？

**依任務給的判準（1 秒窗口旋轉誤差 < 1.5°）：可以。** 走廊段 200 個窗口 p95 0.77°、最大 1.49°，沒有窗口超標，A、B 結果相同。

需要人知道的限制：
1. **這個判準只檢查旋轉，看不出位置發散。** VIO 的旋轉主要來自同一顆陀螺儀，短窗口內本來就很難偏。全程位置已經發散到 14 km，旋轉指標仍然通過。
   - 如果決策器只用「1 s 內轉了多少」（例如判斷轉頭或視角變化），走廊段可以用。
   - 如果要用位移、位置、高度（例如「走了幾公尺再拍一張」），**走廊段的位移量級雖然合理（中位數 0.61 m/s，和 Codex 的 0.59 相近），但沒有獨立參考可以驗證**。高度在 3.3 分鐘內漂了 −4.6 m，走廊之後更完全不可用。
2. **走廊段之外（> 250 s）不能用**：267 s 起位置發散。這和 Codex 記錄的「相機放下後視差、重疊不足」同一個時段。
3. **這是單一錄影、未校正的結果**：外參、時間偏移、IMU 雜訊都不是量測值。
4. **即時性**：在 25W、單執行緒 OpenCV 的條件下，每幀 p95 約 22.5–23.5 ms，低於 33 ms。但這不包含整流（實機要加上）和 YOLO、上傳等其他負載，所以「能即時」只適用於 VIO 單獨執行。

## 4. B 組為什麼和 A 一樣

- `grep -rn update_rate ~/thirdparty/open_vins --include=*.h --include=*.cpp` 沒有任何結果。upstream 的 `VioManagerOptions` 只從 `imu0` 讀四個雜訊密度（`VioManagerOptions.h:159-162`）。
- OpenVINS 用每筆 IMU 的實際 dt 做離散化，不需要也不讀名目頻率。
- 實測：A、B 的 `poses.csv` 用 `cmp` 比對完全相同；兩者只有耗時不同，那是量測雜訊。
- 結論：「IMU 頻率 200→50 Hz」在這份程式碼裡是**沒有作用的參數**。如果要測 IMU 取樣率的影響，要改的是雜訊密度（因為白雜訊是連續時間單位），或真的降採樣 IMU。這屬於調參數，需要人決定。

## 5. 偏離與限制

- A 不等於「重現 Codex 能跑完的結果」，原因見 `edge_client/vio/patches/README.md`：
  - 任務指定匯出的 git diff 只是追蹤紀錄，不改變行為。
  - 讓 Codex 跑完的是另外三層：幾何檢查、限幅閘加手調速度增益、外部 VO 速度。
  - 這些都還沒審查，所以沒有套用。
- 每個 run 的 `manifest.json` 是 N2 專用格式，不是 `dsn_protocol.RunManifest`：後者需要 Stage 0–3 的 `ExperimentConfig`，而離線 VIO 不屬於任何一個 stage。輸出放在任務指定的 `outputs/n2/`，不是 `data/runs/`。
- `edge_client/configs/vio_n2.yaml` 用 PyYAML 讀，沒有經過 `load_experiment_config()`，理由同上。
- `requirements-jetson.txt` 新增 `scipy==1.11.4`、`PyYAML==6.0.1`，都是 .venv 裡已裝的版本，這次沒有安裝任何東西。

## 6. 重現步驟

```
pip install -e ./common && pip install -r edge_client/requirements-jetson.txt
# OpenVINS（一次）：見 edge_client/vio/runner/CMakeLists.txt 開頭；lib 用 -DENABLE_ROS=OFF -DENABLE_ARUCO_TAGS=OFF
python -m edge_client.vio.convert_hallway                  # → outputs/n2/input/
python -m edge_client.vio.run_replay --variant A           # → outputs/n2/n2_A_<UTC>/
python -m edge_client.vio.run_replay --variant B
python -m edge_client.vio.metrics outputs/n2/n2_A_* outputs/n2/n2_B_*
```

## 7. 需要人決定的事

1. **審查 `edge_client/vio/patches/README.md`**，決定要套哪幾層：只套 1、套 1＋2，或 1–4 全部。全部套用等於要搬入 Codex 的 Python VO 管線，並接受非標準的 EKF（手調增益、丟棄量測）。
2. **B 組要不要重新定義**：例如改用降採樣的 IMU，或依 50 Hz 調整雜訊密度。這兩種都屬於調參數，需要你同意。
3. **決策器實際要用的量**：只用旋轉，還是要用位移或位置？如果要用位移，需要另外的驗證方式。這段錄影沒有地面真值，只有桌面這一個回訪點，而且在走廊段之外。
4. 要不要在決策器裡**標記 267 s 之後為不可信**（依 `vio_health.csv` 或位移量判定）？還是只截取走廊段來用？
