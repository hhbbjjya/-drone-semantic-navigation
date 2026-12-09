# Codex 對 OpenVINS 的修改：審查用說明（**尚未套用**）

狀態：**未套用**。N2 的 A、B 兩組都用沒有 patch 的 upstream `6948812`（`~/thirdparty/open_vins`，`git status` 乾淨）。依人的決定（N2 任務），這些修改要等人審過才會套用。

## 先講結論

Codex 在 hallway-aligned 上「能跑完」的那次是 `~/Documents/Codex/2026-12-02/g/work/converge/original-.15-frameguard`，靠的是**四層修改**，不是只有 git diff：

| 層 | 檔案 | 會改變濾波器行為嗎？ | 本目錄的檔案 |
|---|---|---|---|
| 1. 工作樹未提交的修改（任務指定匯出的 `git diff`） | VioManager.cpp、UpdaterMSCKF.cpp、新檔 StateAudit.h | **不會**，純粹是追蹤紀錄 | `codex_ov.patch` |
| 2. 換掉的 lib 原始檔（不在 git 裡） | TrackKLT.cpp（epi-lib）、StateHelper.cpp（frame-guard-lib）、UpdaterMSCKF.cpp（trace-lib） | **會**（TrackKLT、StateHelper） | `codex_frameguard_lib.patch` |
| 3. 自訂回放程式 | `converge/aided-stationary.cpp`（相對於 Codex 的 `2026-12-01/d/work/stereo.cpp`） | **會**：每幀注入外部速度量測 | `codex_aided_runner.diff`（只供閱讀） |
| 4. 外部輸入與環境變數 | `converge/original-motion-with-still.csv`（另一條 Python 雙目 VO 管線的產物）、`CONVERGE_*`、`OPENVINS_RECTIFIED_Y_GATE` | **會** | 沒有 patch，見最後一節 |

我推測真正讓 Codex 跑完的是第 2–4 層：讓跨眼配對變乾淨、限制單次修正量、再加上外部速度。第 1 層本身不改變任何結果。

這次執行的確切指令是從 Codex 的 session 紀錄還原的（`~/.codex/sessions/2026/12/02/rollout-2026-12-02T14-39-33-*.jsonl`，唯讀）：

```
export CONVERGE_BINARY=$w/aided-stationary CONVERGE_LIBRARY=$w/frame-guard-lib CONVERGE_VELOCITY_MODE=4 \
       CONVERGE_POSE_GUARD=.10 CONVERGE_FRAME_POSE_BUDGET=.14 RUN_SUFFIX=-frameguard
CONVERGE_MOTION_FILE=$w/original-motion-with-still.csv CONVERGE_POSE_GUARD_LOG=$w/original-frameguard-veto.csv \
  bash $w/run-motion.sh original .15
# run-motion.sh 另外設了 OPENVINS_RECTIFIED_Y_GATE=2.5、OPENVINS_REPLAY_STATE_TRACE，
# 參數 --include-zupt-start --motion ... --velocity-sigma .15 --export ... --export-period 2.2
```

套用順序：先 `codex_ov.patch`，再套 `codex_frameguard_lib.patch`，但要排除它的 `UpdaterMSCKF.cpp` 部分。trace-lib 的 UpdaterMSCKF 是第 1 層的超集，只多了 3 行追蹤，兩者直接疊加會衝突。已在 scratch 副本上驗證：

```
git apply codex_ov.patch
git apply --exclude=ov_msckf/src/update/UpdaterMSCKF.cpp codex_frameguard_lib.patch
```

檔案雜湊記在每個 run 的 `manifest.json` → `patches_not_applied_sha256`。

---

## 第 1 層：`codex_ov.patch`

來源：`~/Documents/Codex/2026-11-16/agents-md-codex-uav-vio-to/work/p1/open_vins`。指令是 `git --no-optional-locks diff`，再對 untracked 的 StateAudit.h 做 `diff --no-index`。

| 區段 | 改了什麼 | 影響 |
|---|---|---|
| `StateAudit.h`（新檔，42 行） | `trace_replay_state()`：環境變數 `OPENVINS_REPLAY_STATE_TRACE` 有設定時，把位置、速度、四元數、偏差、NIS 等寫成一行 CSV；沒設就直接 return | 不影響行為 |
| `VioManager.cpp` +8 行 | 在 ZUPT 判斷前後、傳播前後、MSCKF／SLAM 更新後、SLAM 延遲初始化後，各呼叫一次 `trace_replay_state` | 不影響行為 |
| `UpdaterMSCKF.cpp` ±2 行 | 把 `if (chi2 > multiplier*chi2_check)` 改寫成 `const bool rejected = ...; trace(...); if (rejected)` | 不影響行為：條件式與原本完全相同 |

推測：這一層是 Codex 用來找發散原因的工具（產出 `P2_openvins_state_trace.md`、`openvins-root-cause/diagnosis.txt` 這些分析），不是讓結果變好的原因。

## 第 2 層：`codex_frameguard_lib.patch`

做法是把 upstream 檔案和 Codex 的替換檔逐一 diff：
- `converge/frame-guard-lib/StateHelper.cpp`
- `root-cause/epi-lib/TrackKLT.cpp`
- `trace-lib/UpdaterMSCKF.cpp`

Codex 並沒有改原始碼樹，而是用 `build-frame-guard.py` 把這三個 `.o` 換進 `libov_msckf_lib.so` 重新連結。

### 2a. `TrackKLT.cpp`：整流幾何檢查（環境變數 `OPENVINS_RECTIFIED_Y_GATE=2.5`）

- `sane_rectified_pair()`：左右對應點必須滿足 |y_L − y_R| ≤ 2.5 px，而且 x_L − x_R > 0.2 px（視差為正）。
- 檢查用在兩個地方：
  - **跨眼 KLT 追蹤**（`feed_stereo` 迴圈）：不合格時左點保留成單目 track，右點丟掉，並加入 `incompatible_right`，避免它之後被當成右眼單目 track 再補回來。
  - **新特徵偵測時的左右配對**：不合格就不產生這對雙目特徵。
- 另有 `OPENVINS_RECTIFIED_TRACKS_CSV`：只是紀錄。

推測原因：Codex 量到原版 KLT 在 20–40 s 的跨眼配對中，有 **34.3%**（本段錄影）不符合整流幾何（垂直差 > 2.5 px 或視差 ≤ 0.2 px）（`openvins-root-cause/diagnosis.txt:21`）。走廊的重複紋理（磁磚、燈條、海報框）很容易讓 KLT 在右眼跳到錯的那一格。錯誤的雙目深度會給出錯誤的尺度與速度，這是發散鏈的第一環。

### 2b. `StateHelper.cpp`：EKF 更新的限幅閘（`CONVERGE_POSE_GUARD=.10`、`CONVERGE_FRAME_POSE_BUDGET=.14`）以及給速度量測用的「velocity mode」

- **一般視覺更新**（`velocity_mode == 0`）：先算出這次更新要把狀態移動多少（`K*res`）。下列任一情況成立，就**整筆更新不做**，直接 return：
  - 位置移動 > 0.10 m
  - 姿態移動 > 0.12 rad
  - 同一幀累計位置 > 0.14 m（或累計姿態 > 0.12 rad）
  - 數值不是有限值

  協方差也不更新。被否決的紀錄寫到 `CONVERGE_POSE_GUARD_LOG`。
- **速度量測更新**（由第 3 層的回放程式呼叫 `openvins_velocity_mode(4)` 觸發）：
  - 增益 K 不用卡爾曼公式，直接設成 `K = 0` 再把速度列設為 `0.45 * R_IG^T`，也就是**手調的固定增益**，只修正速度。
  - 各狀態另有上限：姿態 0.004 rad、速度 0.35 m/s、ba 0.004、bg 0.0002、位置 0.06 m。
  - 協方差改用 Joseph 形式：`P += K S K^T − K M^T − M K^T`，以配合非最佳的 K。
  - mode 1/2/3/5/6/7 是其他實驗用的分支，這次執行用的是 mode 4。

推測原因：Codex 的消融指出「速度一錯，更多特徵變負深度或被拒，速度更加失去約束」的正回饋（`diagnosis.txt:4-7,30-36`）。限幅閘擋掉單幀的大跳變，打斷這個循環。固定增益的速度注入則把速度一直拉回外部 VO 的估計值。

**這已經不是標準的 MSCKF**：被否決的更新等於量測被丟掉，手調增益也讓協方差不再代表真實的不確定度。

### 2c. `UpdaterMSCKF.cpp`（trace-lib 版）

和第 1 層相同的 `msckf_gate` 改寫，加上 3 個 `trace_replay_state` 呼叫（candidates、with_clones、triangulated）。**不影響行為。**

## 第 3 層：`codex_aided_runner.diff`（只供閱讀，不會套用到 OpenVINS）

`aided-stationary.cpp` 相對於 `stereo.cpp` 新增了：

- `--motion CSV`：讀外部雙目 VO 的每段運動，欄位是 `start, end, segment(<0 表示靜止), inliers, tracked, error, spread, rotation[3], translation[3]`。
- 每個相機時刻，在 VIO 已初始化而且剛好有一段 motion 結束時：
  1. 拿這段時間的 IMU 樣本算陀螺儀旋轉，和 VO 的旋轉比對（`gyro_error_rad`），不一致就不用。
  2. 一致的話，用 `openvins_velocity_mode(4)` 對速度做一次 EKF 更新，σ = `--velocity-sigma .15` m/s。
  3. 靜止段（segment < 0）當成零速。
- `--export`：每 2.2 s 匯出一次特徵點和影像（給語意地圖用），不影響狀態。
- `--seed-state`：用外部狀態初始化。這次執行沒有用到。

推測原因：Codex 的晚段重啟實驗顯示，「只把錯的速度（6.55 m/s）換成 VO 估的速度（0.61 m/s）」就能讓 58 s 的漂移從 7,975 m 降到約 30 m（`diagnosis.txt:30-33`）。所以外部速度是能跑完的**主因之一**。

## 第 4 層：外部輸入（沒有 patch）

- `converge/original-motion-with-still.csv`：由 Codex 的 Python 管線產生，包括 `sparse-vo.py`、`still.py`、`near-motion.py`、`merge-near.py`，以及 SGBM 雙目、PnP、靜止判定。
- 這等於**第二套視覺里程計**，而且在離線時看得到整段影像。依 `validation-report.md:61`，速度只用當下和更早的量測，但 SGBM、PnP 的門檻是在同一段錄影上調出來的。

## 審查時請決定

1. 只套第 1 層？那就是追蹤工具，不會改變結果。
2. 套第 1＋2 層，但不加速度注入？可以看出幾何檢查加限幅閘單獨的效果。
3. 全部重現（第 1–4 層）？這需要把 Codex 的 Python VO 管線搬進 `edge_client/vio/`，而且要接受「手調增益＋丟棄量測」的非標準濾波器。

不論哪一種，參數（2.5 px、0.10/0.14 m、0.12 rad、0.45、各上限）都是 Codex 在**同一段錄影**上調出來的。用同一段錄影評估，會有自我驗證的偏差。
