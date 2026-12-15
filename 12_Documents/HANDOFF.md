# 交接文件：雲端工作階段 → 本機 Claude Code

撰寫日期：2026-12-15。對象：在使用者本機（Windows 11、RTX 5080 16 GB、64 GB RAM）接手的 Claude Code。
專案規則與指令見根目錄 [`CLAUDE.md`](../CLAUDE.md)。分支：`claude/sleepy-hypatia-3g22kt`。

## 1. 研究計畫與目前位置
三階段（[`01_Research/asr_research_plan.md`](../01_Research/asr_research_plan.md)）：
1. **預訓練模型比較並選型 ← 目前在這裡**
2. 選定模型微調
3. 消融實驗

五個候選：Whisper、SenseVoice-Small、Zipformer、WeNet（以 U2++ 權重搭配 `reverse_weight=0` 近似 U2，使用者已同意）、WeNet 2.0。
測試集為三層：A 公開通用語音、B 自錄手臂指令、C 負樣本與雜訊。

## 2. 已完成
| 項目 | 位置 | 驗證情形 |
|---|---|---|
| ASR 共同介面、輸出 Schema v1.1 | `04_Shared/Interfaces`、`04_Shared/Schemas` | pytest 25 項通過（Linux） |
| 音訊前處理、JSON 驗證、設定檔與載入器 | `04_Shared/Utils`、`04_Shared/Config` | 同上 |
| 六個 adapter 與註冊表 | `03_Modules/ASR` | whisper、sensevoice、zipformer 已實際推論；wenet、wenet2 只確認可匯入 |
| 評估工具 | `evaluate_asr.py`、`08_Evaluation/ASR` | 已用於 EXP-ASR-004 |
| 五個模型環境定義 | `14_Environments` | 僅 Linux CPU 驗證 |
| A 層測試集清單（FLEURS 945 句、AISHELL-1 500 句） | `05_Datasets/ASR_Public` | 清單在 Git，音訊須重新下載 |
| B 層句表（36 句） | `05_Datasets/ASR_Commands/sentences.tsv` | 草稿，使用者尚未審閱，尚未錄音 |
| 公開語料調查 | `05_Datasets/public_sources.md` | — |
| CPU 比較結果 | `09_Results/ASR`、[`EXP-ASR-004`](../07_Experiments/EXP-ASR-004_public_pretrained_comparison.md) | — |

### 目前的比較結論（CPU，詳見 EXP-ASR-004）
| 模型 | AISHELL-1 CER | FLEURS 純中文句 CER | 峰值記憶體 |
|---|---|---|---|
| Zipformer（greedy／beam） | 3.09%／2.92% | 3.67%／3.54% | 約 0.5–0.85 GB |
| SenseVoice-Small | 3.07% | 3.26% | 約 2.7 GB |
| Whisper medium | 9.24% | 未跑 | 約 5.0 GB |
| Whisper small | 12.27% | 8.51% | 約 2.0 GB |

SenseVoice 與 Zipformer 準確率分不出高下，差別在記憶體；Whisper 落後。**這還不是選型結論**：延遲與記憶體是 CPU 數字，資料不是手臂指令，也還沒量誤觸發率。

## 3. 未驗證或未完成（接手後優先處理）
1. **`setup_env.ps1` 從未在 Windows 執行過。** 先跑一個模型確認腳本可用再跑其他。
2. **GPU 完全未驗證。** 雲端容器沒有 GPU。`cu128` 的說法來自 PyTorch 發行說明。adapter 的 `device='cuda'` 路徑沒被執行過。
3. **Zipformer 的 GPU**：adapter 以 `provider=<device>` 傳給 sherpa-onnx；PyPI 的 `sherpa-onnx` 是 CPU 版，CUDA 版的安裝方式未確認（查 sherpa-onnx 官方文件）。CPU 上已夠快，可先以 CPU 比較。
4. **WeNet／WeNet 2.0 無權重**：`wenet.load_model('wenetspeech')` 向 ModelScope 查下載清單時回傳空白（`StopIteration`）。需改從 WeNet 官方文件的預訓練模型連結手動下載，再把本機路徑傳給 `--model-name`；adapter 是否能直接吃本機路徑未測。另外 `wenet` 套件在 Windows 上能否安裝未測，不行就用 WSL2。
5. **Whisper turbo** 未跑完（雲端背景工作逾時）；medium 未跑 FLEURS；large-v3 未跑。
6. **誤觸發**：冒煙測試中 Whisper turbo、Zipformer、SenseVoice 對靜音或白雜訊都會輸出文字（EXP-ASR-001 至 003）。`min_rms_dbfs: -60` 只擋得住數位靜音。需要共用 VAD 前級，尚未選定也未實作。
7. **數字寫法**：Whisper 會把中文數字寫成阿拉伯數字，目前的 CER 正規化不處理。錄 B 層前要先定標註規則。
8. C 層負樣本未建立；Common Voice zh-TW 需使用者以帳號下載。
9. 清單尚無 train／dev／test 欄位（階段二需要，測試集語者不可出現在訓練集）。

## 4. 在本機重建的步驟
前置：Python 3.11（雲端以 3.11 驗證 sensevoice／zipformer／wenet，3.13 驗證 whisper）、Git、NVIDIA 驅動（`nvidia-smi` 可用）、ffmpeg 非必要（adapter 自行讀 WAV）。

```powershell
git clone https://github.com/77KiD/Sovereign-AI-Robot.git
cd Sovereign-AI-Robot
git checkout claude/sleepy-hypatia-3g22kt

# 4.1 先建一個環境，確認腳本與 GPU
.\14_Environments\setup_env.ps1 -Model whisper -TorchIndex https://download.pytorch.org/whl/cu128
.\.venvs\whisper\Scripts\Activate.ps1
pip install pytest
python -m pytest            # 預期 25 passed
python main.py              # 預期 Config OK
python 14_Environments\check_env.py whisper > 14_Environments\whisper\verified_windows_gpu.json
```
`check_env.py` 的 `cuda_available` 須為 `true`，且要**實際跑一次 GPU 推論**才算驗證（RTX 50 系列用舊版 CUDA 套件時 `is_available()` 可能為真但運算失敗）。若 PowerShell 擋腳本：`Set-ExecutionPolicy -Scope Process RemoteSigned`。若 `> ` 重導輸出成 UTF-16，改用 `| Out-File -Encoding utf8`。

```powershell
# 4.2 其他環境
.\14_Environments\setup_env.ps1 -Model sensevoice -TorchIndex https://download.pytorch.org/whl/cu128
.\14_Environments\setup_env.ps1 -Model zipformer
.\14_Environments\setup_env.ps1 -Model wenet -TorchIndex https://download.pytorch.org/whl/cu128
```

### 4.3 資料（音訊不在 Git）
依 [`05_Datasets/ASR_Public/README.md`](../05_Datasets/ASR_Public/README.md)：
- FLEURS：`https://storage.googleapis.com/xtreme_translations/FLEURS102/cmn_hans_cn.tar.gz`（2.5 GB）→ `prepare_public.py fleurs`
- AISHELL-1：<https://www.openslr.org/33/> 的 `data_aishell.tgz`（15 GB，內含每位語者一個 tar.gz，需再解一層）→ `prepare_public.py aishell1 ... --limit 500`

重建後 `manifest.jsonl` 應與 Git 內的完全相同（`git diff` 無差異）；有差異就代表抽樣或轉換不一致，先查明再評估。

### 4.4 權重
| 模型 | 取得方式 |
|---|---|
| Whisper | 第一次 `load_model` 自動下載到 `~/.cache/whisper` |
| SenseVoice | funasr 自動從 ModelScope 下載 `iic/SenseVoiceSmall`（約 0.9 GB） |
| Zipformer | 從 k2-fsa/sherpa-onnx 的 GitHub Releases（標籤 `asr-models`）下載 `sherpa-onnx-zipformer-multi-zh-hans-2023-9-2.tar.bz2`，解到 `06_Models/` 下，路徑傳給 `--model-name` |
| WeNet | 見第 3 節第 4 點 |

取得後在 `06_Models/README.md` 記錄來源、版本、授權、SHA256。

### 4.5 重跑評估（GPU）
指令範本見 EXP-ASR-004 與 `CLAUDE.md`，加上 `--device cuda`，輸出到新資料夾（例如 `09_Results/ASR/aishell1_test500_gpu/`），不要覆蓋 CPU 結果。Zipformer 的三個檔名選項（`encoder-epoch-20-avg-1.onnx` 等）必須帶，否則會找不到檔案或取到 int8 版；int8 版在冒煙測試中會截斷句子。
完成後新增 `EXP-ASR-005`，記錄 GPU 型號、驅動、顯示記憶體用量（`summary.json` 的峰值記憶體是主記憶體 RSS，不含 VRAM；需另以 `torch.cuda.max_memory_allocated()` 或 `nvidia-smi` 量測，評估程式尚未支援）。

## 5. 等使用者決定的事
- 選型準則與門檻（`asr_research_plan.md` 內是草稿）
- 階段一是否一律不用熱詞
- B 層句表審閱、錄音人數與每人遍數、數字的標註寫法
- 是否有商用需求（影響可否使用非商用授權語料）
- VAD 方案
- Zipformer 正式採用哪一份權重、WeNet 權重來源
- 階段二若選 Zipformer 或 WeNet，訓練框架（icefall、wenet）在 Windows 上多半需 WSL2，未驗證

## 6. 雲端環境留下但帶不走的東西
雲端容器的虛擬環境、下載的權重與音訊都不會保留。Git 內有的是程式、清單、設定、文件與 `09_Results` 的逐句結果，足以重建。
