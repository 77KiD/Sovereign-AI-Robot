# 主權 AI 機械手臂（Sovereign AI Robot）

以自然語言控制六軸工業手臂（RA605），推論全部在本地執行。目標邊緣裝置 Jetson Orin Nano 8GB，下游語言模型 TAIDE-8B。目前有兩條研究線：本地 ASR 選型（第一階段），以及 **JEPA 從零訓練**（自行撰寫模型，不載入預訓練權重）。

**接手前先讀 [`12_Documents/HANDOFF.md`](12_Documents/HANDOFF.md)**：目前進度、已驗證與未驗證項目、在本機重建環境的步驟。

JEPA 研究線先讀 [`01_Research/jepa_research_plan.md`](01_Research/jepa_research_plan.md)（工作清單 P01–P10 與進度）與 [`01_Research/MODEL_ARCHITECTURE.md`](01_Research/MODEL_ARCHITECTURE.md)（自主模型設計）。

## 規則
- 與使用者以繁體中文溝通；文件以繁體中文撰寫。
- 預設模擬模式，**禁止控制實體手臂**（`04_Shared/Config/system.yaml` 的 `safety.allow_real_robot` 維持 `false`，`loader.py` 會拒絕其他設定）。
- 不提交 Git：模型權重、音訊（`*.wav`、`05_Datasets/**/raw/`）、虛擬環境（`.venvs/`）、機敏資訊。`.gitignore` 已涵蓋。
- 每次實驗在 `07_Experiments/` 新增紀錄（依 `template.md`），結果放 `09_Results/`，並更新 `01_Research/progress.md`。
- 數據只寫實際量測到的；未驗證的事項明確標示「未驗證」。
- ASR 輸入固定為 WAV 16 kHz 單聲道 PCM16；輸出須通過 `04_Shared/Schemas/asr_result.schema.json`。

## 目錄
| 目錄 | 用途 |
|---|---|
| `01_Research` | 研究計畫、進度、決策紀錄 |
| `02_Papers/01_ASR` | 五篇論文筆記與共同介面研究筆記 |
| `02_Papers/02_JEPA` | JEPA 閱讀筆記與 INTACT 原始碼解析 |
| `03_Modules/ASR` | 各模型 adapter（`whisper`、`sensevoice`、`zipformer`、`wenet`、`wenet2`、`mock`）與 `registry.py` |
| `04_Shared` | 共同介面 `Interfaces/`、Schema、`Utils/`、設定 `Config/` |
| `05_Datasets` | 測試集清單與重建說明（音訊不在 Git） |
| `06_Models` | 權重紀錄（權重不在 Git） |
| `07_Experiments`、`09_Results` | 實驗紀錄與結果 |
| `08_Evaluation/ASR` | 指標、清單工具、公開資料前處理、比較表 |
| `08_Evaluation/JEPA` | JEPA 評估與檢查腳本 |
| `13_Tests` | pytest |
| `14_Environments` | 各模型獨立環境的需求檔與安裝腳本 |

## 常用指令
```powershell
.\14_Environments\setup_env.ps1 -Model whisper -TorchIndex https://download.pytorch.org/whl/cu128
.\.venvs\whisper\Scripts\Activate.ps1
python -m pytest                       # 需已裝 pytest 與 14_Environments/common.txt
python main.py                         # 檢查設定檔
python run_asr.py sample.wav --model whisper --model-name small --device cuda
python evaluate_asr.py 05_Datasets/ASR_Public/aishell1_test500/manifest.jsonl --model whisper --model-name small --device cuda --out 09_Results/ASR/<資料集>_gpu/whisper_small
python 08_Evaluation/ASR/compare.py 09_Results/ASR/<資料夾> [...]
python 04_Shared/Utils/audio_utils.py -h      # 音訊檢查與轉檔
python 04_Shared/Utils/json_validator.py -h   # JSON／JSONL 驗證
```

## 容易踩到的地方
- **`run_asr.py`、`evaluate_asr.py` 必須留在專案根目錄。** 放進 `03_Modules/ASR/` 會讓 `import whisper` 解析到同名的 adapter 資料夾。
- 編號開頭的資料夾不是 Python 套件。匯入路徑由 `pyproject.toml` 的 pytest `pythonpath`（`04_Shared`、`03_Modules`、`08_Evaluation`）與兩支根目錄腳本設定；匯入寫法為 `Interfaces.asr_interface`、`Utils.audio_utils`、`ASR.registry`、`ASR.metrics`。`ASR` 是跨 `03_Modules` 與 `08_Evaluation` 的命名空間套件，**不要加 `__init__.py`**。
- 每個模型一個虛擬環境，不要把五個模型裝進同一個環境。
- adapter 只實作 `_load`／`_infer`／`_release`；WAV 檢查、音量門檻、計時、標籤去除、簡轉繁、例外轉 `status: error` 都在基底類別，不要在 adapter 重做。
- Whisper adapter 不可固定 `temperature=0`：會使 base／small／medium 在靜音上重複幻覺。
- RTX 50 系列需要 CUDA 12.8 以上建置的 PyTorch（`cu128`）。
- 比較模型看「純中文句 CER」，FLEURS 的整體 CER 受英數寫法影響。
