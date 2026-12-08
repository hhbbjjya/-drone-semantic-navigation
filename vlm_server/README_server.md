# vlm_server（RTX 5070 Ti 桌機，Windows 11）

規格見 `TASK_vlm_server.md`。所有指令都在 repo 根目錄、啟用 `.venv` 後執行。

## 安裝

```
python -m venv .venv            # Python 3.10
.venv\Scripts\activate
pip install -e ./common
pip install -r vlm_server/requirements.txt
```

## 推論框架：llama.cpp server（S0 選定的框架，模型待人決定）

- 版本：llama.cpp **b13065**（`version: 1.1.1-dev (build 13065, commit 5bc3f57a4)`），官方 Windows 版本 `llama-b13065-bin-win-cuda-13.5-x64.zip` 加 `cudart-llama-bin-win-cuda-13.5-x64.zip`，解壓到 `C:\models\bin\llama-b13065\`。
  - 選 CUDA 13.5 版本，不選 12.4 版本：5070 Ti 是 sm_120，需要 CUDA 12.8 以上。驅動程式 616.92 支援 CUDA 13.4 UMD；`llama-server --list-devices` 可以看到 `CUDA0: NVIDIA GeForce RTX 5070 Ti`。
- 權重（Qwen 官方 GGUF，放在 repo 外）：

| 候選 | LLM | 視覺編碼器（mmproj） |
|---|---|---|
| 8B | `C:\models\qwen3-vl-8b\Qwen3VL-8B-Instruct-Q8_0.gguf` | `mmproj-Qwen3VL-8B-Instruct-F16.gguf` |
| 4B | `C:\models\qwen3-vl-4b\Qwen3VL-4B-Instruct-Q8_0.gguf` | `mmproj-Qwen3VL-4B-Instruct-F16.gguf` |

  來源：`huggingface.co/Qwen/Qwen3-VL-{8B,4B}-Instruct-GGUF`。mmproj 用 F16、不用 Q8_0，以免視覺端的量化成為另一個影響畫質的因子。

### 啟動指令（PowerShell）

8B：

```
C:\models\bin\llama-b13065\llama-server.exe `
  -m C:\models\qwen3-vl-8b\Qwen3VL-8B-Instruct-Q8_0.gguf `
  --mmproj C:\models\qwen3-vl-8b\mmproj-Qwen3VL-8B-Instruct-F16.gguf `
  --alias Qwen3-VL-8B-Instruct-Q8_0 `
  --host 127.0.0.1 --port 8080 -ngl 999 -c 8192 -np 1 `
  --no-cache-prompt `
  --image-min-tokens 16 --image-max-tokens 4096
```

4B 只要把路徑和 `--alias` 換成 4B 的版本。

| 參數 | 為什麼 |
|---|---|
| `--alias` | 等於 `vlm.yaml` 的 `model_id`；env_check 會比對 `/v1/models`，避免載錯模型卻沒發現 |
| `-np 1` | 只開一個 slot，請求依序處理，不會和其他請求一起批次執行（延遲才可比，結果也較穩定） |
| `--no-cache-prompt` | 不重用 KV cache。否則同一張圖重送時延遲會偏低。client 端每個請求也會送 `cache_prompt: false` |
| `--image-max-tokens 4096` | 防止偷偷縮圖。1920×1080 約需 60×34 = 2040 個視覺 token，4096 有餘裕 |
| `--image-min-tokens 16` | 避免小圖被放大（256×144 約 40 個 token） |
| `-c 8192` | 最大影像約 2040 token，加上 prompt 約 300 token，8192 足夠 |

上面兩個 image 參數的原文寫在 `vlm.yaml` 的 `image_resize_setting`。

## S0：環境檢查

```
python -m vlm_server.tools.env_check --vlm-config vlm_server/config/vlm.yaml `
  --framework-bin C:\models\bin\llama-b13065\llama-server.exe
```

- 輸出：`data/env/server_env.json`（最近一次），以及每個模型一份 `data/env/s0_vlm_<model_id>.json`。
- 候選模型設定放在 `vlm_server/config/candidates/*.yaml`。
- `--skip-vlm`：只做環境和編碼器一致性檢查，不需要推論伺服器。
- `--strict`：有任何 problem 時，exit code 為 1。
- 編碼器一致性的結果寫在 `docs/encoder_parity/README.md`。

## 測試

```
python -m pytest vlm_server/tests -q
```

測試用 `vlm_server/tests/fake_vlm.py`（httpx MockTransport 假伺服器），不需要 GPU，也不需要 llama.cpp。
