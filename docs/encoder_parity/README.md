# 編碼器一致性檢查（PROTOCOL §5）

f（畫質→辨識率）在桌機上離線量，g（大小→送達時間）和 Stage 3 的影像在 Nano 上編碼。兩者能組合的前提是：**同一幀、同一組 `EncodeParams`，兩台機器編出來的位元組相同**（或差異可忽略）。這份文件記錄這個前提的實測結果。

## 結果（2026-12-08，S0）

**兩台機器的 7 個指紋變體全部逐位元相同**：6 個 JPEG 加上 PNG reference，檔案 sha256 和解碼後像素 sha256 都一致。位元組差異 0%，所以不需要再用 `--dump` 和 `--psnr` 量（PSNR = ∞）。

| variant_key | Nano bytes | 桌機 bytes | 檔案相同 | 像素相同 |
|---|---:|---:|:-:|:-:|
| jpeg_q90_src_full   | 535049 | 535049 | ✔ | ✔ |
| jpeg_q50_src_full   | 203497 | 203497 | ✔ | ✔ |
| jpeg_q15_src_full   |  93792 |  93792 | ✔ | ✔ |
| jpeg_q90_le640_full | 159412 | 159412 | ✔ | ✔ |
| jpeg_q50_le640_full |  63569 |  63569 | ✔ | ✔ |
| jpeg_q15_le640_full |  30448 |  30448 | ✔ | ✔ |
| png_ref_src_full    | 893738 | 893738 | ✔ | ✔ |

`all_jpeg_identical = true`，`max_abs_bytes_diff_pct = 0.0`。

## 兩台機器

| | Nano（`nano.json`） | 桌機（`desktop.json`） |
|---|---|---|
| 平台 | Linux 6.8.12-tegra, aarch64 | Windows 11 (10.0.26200), AMD64 |
| Python | 3.12.3 | 3.10.14 |
| OpenCV | 4.8.0（JetPack） | 5.1.0（opencv-python 5.1.0.95 wheel，內建 libjpeg-turbo 3.1.2、libpng 1.6.57） |
| numpy | 1.26.4 | 2.2.6 |

OpenCV 主版本不同（4.8 對 5.1）、CPU 架構不同（ARM NEON 對 x86 AVX2），結果仍然逐位元相同。

## 範圍與限制

- 指紋只涵蓋 `synthetic_test_image()`（1280×720）的 7 種參數：q ∈ {90, 50, 15}，長邊 ∈ {原尺寸, 640}，加上 PNG reference。Stage 1 用到的其他品質和長邊沒有逐一驗證。由於兩邊在 `INTER_AREA` 縮放和 JPEG 編碼路徑上都已逐位元一致，預期其他參數也相同，但這是推論，不是實測。
- 任何一台機器更換 OpenCV 版本（包含 JetPack 升級或 pip 升級）時，都要重跑指紋並更新本檔。

## 重現方式

```
# 桌機（repo 根目錄，.venv）
python -m dsn_protocol.encode --fingerprint --host-label desktop --out docs/encoder_parity/desktop.json
python -m dsn_protocol.encode --compare docs/encoder_parity/nano.json docs/encoder_parity/desktop.json
```

`python -m vlm_server.tools.env_check` 也會做同樣的事，並把比對結果寫進 `data/env/server_env.json` 的 `encoder_parity`。
