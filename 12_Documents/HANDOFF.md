# 交接文件

適用對象：任何接手本 repo 的程式模型或開發者。更新日期：2026-12-22。分支：`main`。
本文件只引用 repo 內已存在的檔案；數字皆可在 `07_Experiments/` 或 `09_Results/` 對到。

## 1. 現在做哪一段
- 階段一（預訓練 ASR 模型比較與選型）：CPU 上的公開測試集比較已完成，下一步是在實驗主機（Windows 11、RTX 5080）上驗證 GPU 環境。

## 2. 已驗證
- 共同介面與共用工具
  - 檔案：`04_Shared/Interfaces/asr_interface.py`、`04_Shared/Utils/`、`04_Shared/Config/`、`13_Tests/`
  - 指令：`python -m pytest`、`python main.py`
  - 結果：pytest 全部通過；`main.py` 印出 `Config OK: mode=simulation, ASR adapter=whisper (baseline).`（Linux、CPU）
- Whisper 冒煙測試（1 句 AISHELL-1 語音＋靜音＋白噪音）
  - 檔案：`07_Experiments/EXP-ASR-001_whisper_baseline.md`
  - 結果：CER tiny 0.250、base 0.167、small 0.083、medium 0、turbo 0；turbo 在靜音與白噪音上輸出幻覺文字；固定 `temperature=0` 時 base／small／medium 在靜音上重複幻覺，改回官方溫度回退後為 `no_speech`
- Zipformer 冒煙測試
  - 檔案：`07_Experiments/EXP-ASR-002_zipformer_smoke.md`
  - 結果：fp32 greedy CER 0.083；fp32 modified_beam_search CER 0；int8 greedy CER 0.333（截斷）；靜音輸出「嗯」
- SenseVoice 冒煙測試
  - 檔案：`07_Experiments/EXP-ASR-003_sensevoice_smoke.md`
  - 結果：CER 0、延遲中位數 182 ms；靜音與白噪音皆輸出「我」
- 公開測試集比較（4 核心 CPU、無 GPU）
  - 檔案：`07_Experiments/EXP-ASR-004_public_pretrained_comparison.md`；逐句結果與摘要在 `09_Results/ASR/aishell1_test500/<執行名稱>/`、`09_Results/ASR/fleurs_cmn_test/<執行名稱>/`
  - 指令：`python evaluate_asr.py <manifest> --model <模型> ...`、`python 08_Evaluation/ASR/compare.py 09_Results/ASR/fleurs_cmn_test 09_Results/ASR/aishell1_test500`
  - 結果（AISHELL-1 500 句 CER）：zipformer_beam 2.92%、sensevoice_small 3.07%、zipformer_greedy 3.09%、whisper_medium 9.24%、whisper_small 12.27%、whisper_base 20.21%、whisper_tiny 27.94%
  - 結果（FLEURS 945 句，純中文句 CER）：sensevoice_small 3.26%、zipformer_beam 3.54%、zipformer_greedy 3.67%、whisper_small 8.51%、whisper_base 16.56%、whisper_tiny 24.24%
  - 結果（峰值記憶體，AISHELL-1）：zipformer 523–524 MB、sensevoice_small 2658 MB、whisper_medium 4969 MB
- 環境安裝（Linux、CPU）
  - 檔案：`14_Environments/<模型>/verified_linux_cpu.json`（五個模型各一份）
  - 指令：`bash 14_Environments/setup_env.sh <模型>`
  - 結果：whisper、sensevoice、zipformer 可安裝並推論；wenet 可安裝、可匯入

## 3. 未驗證
- 還沒在 Windows 上執行過 `14_Environments/setup_env.ps1`。
- 還沒在任何 GPU 上執行過推論；adapter 的 `device='cuda'` 路徑沒有被執行過。
- 還沒確認 `cu128` 版 PyTorch 在 RTX 5080 上可實際運算（目前只是依 PyTorch 發行說明）。
- 還沒取得 WeNet／WeNet 2.0 權重，兩者都還沒推論。
- 還沒跑 Whisper turbo 的 AISHELL-1 評估（背景工作逾時中止，無結果），還沒跑 Whisper medium／turbo 的 FLEURS 評估。
- 還沒量測 GPU 顯示記憶體；`summary.json` 的峰值記憶體是主記憶體 RSS。
- 還沒確認 sherpa-onnx（Zipformer）的 CUDA 版安裝方式。
- 還沒實作 VAD 前級，還沒量測誤觸發率（目前只有冒煙測試的定性結果）。
- 還沒錄製 `05_Datasets/ASR_Commands`（句表為草稿，尚未審閱）。
- 還沒建立負樣本測試集，還沒下載 Common Voice zh-TW。
- 還沒在清單中加入 train／dev／test 欄位。
- 還沒在 Windows 上重建 `05_Datasets/ASR_Public` 的音訊，也還沒比對重建後的 `manifest.jsonl` 與 Git 版本是否一致。

## 4. 禁止改動
- `04_Shared/Config/system.yaml` 的 `safety.allow_real_robot`：必須維持 `false`；實體手臂控制尚未實作。
- `04_Shared/Config/system.yaml` 的 `system.mode`：必須維持 `simulation`。
- `04_Shared/Config/loader.py` 的設定檢查：它負責拒絕非模擬模式與實體控制，不得移除或放寬。
- `05_Datasets/ASR_Public/*/manifest.jsonl`：各階段必須用同一份測試集，改了就無法和既有結果比較。
- `09_Results/ASR/aishell1_test500/`、`09_Results/ASR/fleurs_cmn_test/`：既有 CPU 結果，新結果寫到新資料夾，不得覆蓋。
- `04_Shared/Schemas/asr_result.schema.json`：所有 adapter 與評估程式依賴此格式。
- `run_asr.py`、`evaluate_asr.py` 的位置：必須留在專案根目錄（原因見第 6 段）。
- `03_Modules/ASR/whisper/adapter.py` 的溫度設定：不得固定 `temperature=0`（EXP-ASR-001 已證實會造成靜音幻覺）。
- `.gitignore` 中排除權重、音訊、`.venvs/` 的規則：這些檔案不得進 Git。

## 5. 下一步（只做這一件）：在實驗主機驗證 Whisper 的 GPU 環境
- 要改的檔案
  - 新增 `14_Environments/whisper/verified_windows_gpu.json`
  - 更新 `14_Environments/README.md` 表格中 whisper 的「Windows／GPU」欄
- 要下的指令（PowerShell，專案根目錄）
  ```powershell
  .\14_Environments\setup_env.ps1 -Model whisper -TorchIndex https://download.pytorch.org/whl/cu128
  .\.venvs\whisper\Scripts\python.exe 14_Environments\check_env.py whisper | Out-File -Encoding utf8 14_Environments\whisper\verified_windows_gpu.json
  .\.venvs\whisper\Scripts\python.exe -m pip install pytest
  .\.venvs\whisper\Scripts\python.exe -m pytest
  .\.venvs\whisper\Scripts\python.exe -c "import numpy as n, scipy.io.wavfile as w; t=n.arange(48000)/16000; w.write('gpu_test.wav', 16000, (0.1*n.sin(2*n.pi*440*t)*32767).astype('int16'))"
  .\.venvs\whisper\Scripts\python.exe run_asr.py gpu_test.wav --model whisper --model-name small --device cuda
  ```
- 怎樣算做完
  - `verified_windows_gpu.json` 中所有 `imports` 為 `ok`，`cuda_available` 為 `true`，`gpu` 為 RTX 5080
  - pytest 全部通過
  - `run_asr.py` 輸出的 JSON 通過 Schema 驗證，`status` 為 `success` 或 `no_speech`（不是 `error`），執行中沒有 CUDA 相關錯誤或警告
  - `14_Environments/README.md` 已更新，兩個檔案已提交；`gpu_test.wav` 不提交

## 6. 已知的坑
- 匯入路徑：編號資料夾不是套件，匯入寫 `Interfaces.*`、`Utils.*`、`ASR.*`；`ASR` 是跨 `03_Modules` 與 `08_Evaluation` 的命名空間套件，不要加 `__init__.py`；根目錄腳本若移進 `03_Modules/ASR/`，`import whisper` 會解析到同名 adapter 資料夾。
- 環境：每個模型一個虛擬環境（`.venvs/<模型>`）；RTX 50 系列需要 `cu128` 以上的 PyTorch；`check_env.py` 回報 `cuda_available: true` 不代表能運算，必須實際推論一次。
- 權重：Zipformer 要用 `--option encoder=encoder-epoch-20-avg-1.onnx` 等三個選項指定 fp32 檔，否則可能取到 int8 版（EXP-ASR-002 中 int8 greedy 會截斷）；WeNet 的 `wenet.load_model('wenetspeech')` 向 ModelScope 查詢時回傳空清單，需另尋下載來源。

## 7. 回報格式
完成任何工作後只回報以下四項，不得重寫架構與研究動機：
- 做完了：改了哪些檔案、跑了哪些指令
- 數字：實際量到的數字與其所在檔案（`07_Experiments/` 或 `09_Results/` 或 `14_Environments/`）
- 沒做：本來要做但沒做的事與原因
- 下一步：只寫一件
