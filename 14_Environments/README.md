# 執行環境

每個模型使用獨立的 Python 虛擬環境（`.venvs/<模型>`，不提交 Git），避免套件版本互相衝突。

## 建立環境
```powershell
# Windows PowerShell；GPU 需指定與驅動相符的 PyTorch 索引
.\14_Environments\setup_env.ps1 -Model whisper -TorchIndex https://download.pytorch.org/whl/cu124
.\.venvs\whisper\Scripts\Activate.ps1
python run_asr.py sample.wav
```
```bash
# Linux
bash 14_Environments/setup_env.sh whisper https://download.pytorch.org/whl/cu124
```
不指定索引時安裝 PyPI 預設的 PyTorch。腳本最後執行 `check_env.py`，印出套件版本與 GPU 資訊；請把輸出存成 `14_Environments/<模型>/verified_<平台>.json`，實驗紀錄引用該檔。

## GPU 前置條件（須在實驗主機確認）
1. 安裝 NVIDIA 驅動，`nvidia-smi` 可顯示 GPU 與驅動版本。
2. 依驅動支援的 CUDA 版本選擇 PyTorch 索引（`cu118`、`cu121`、`cu124` 等，見 <https://pytorch.org/get-started/locally/>）。
3. `check_env.py` 的 `cuda_available` 為 `true`。
4. `04_Shared/Config/system.yaml` 的 `hardware.device` 改為 `cuda`。

Zipformer 使用 sherpa-onnx，不需 PyTorch；其 GPU 版需另裝含 CUDA 的 sherpa-onnx 套件，安裝方式待確認。

## 各環境內容與驗證狀態
| 模型 | 主要套件 | Linux CPU 驗證（2026-12-14） | Windows／GPU |
|---|---|---|---|
| whisper | `openai-whisper` | 已安裝並實際推論（EXP-ASR-001） | 未驗證 |
| zipformer | `sherpa-onnx` | 已安裝並實際推論（EXP-ASR-002） | 未驗證 |
| sensevoice | `funasr`、`torchaudio` | 已安裝並實際推論（EXP-ASR-003） | 未驗證 |
| wenet | `wenet`（自 GitHub 安裝）、`torchaudio` | 已安裝、可匯入；權重下載失敗，未推論 | 未驗證 |
| wenet2 | 同 wenet | 同 wenet | 未驗證 |

驗證紀錄為各資料夾的 `verified_linux_cpu.json`。`setup_env.ps1` 尚未在 Windows 上執行過。

## 權重下載來源
| 模型 | 來源主機 |
|---|---|
| whisper | `openaipublic.azureedge.net` |
| sensevoice | `www.modelscope.cn`（`iic/SenseVoiceSmall`） |
| zipformer | GitHub Releases（k2-fsa/sherpa-onnx，`asr-models`） |
| wenet／wenet2 | `wenet` 套件自 `modelscope.cn` 查詢下載清單；2026-12-15 清單回傳空白，須手動下載 |

權重存放與紀錄方式見 `06_Models/README.md`。
