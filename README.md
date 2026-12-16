# Sovereign AI Robot｜主權 AI 機械手臂

本地端自然語言控制六軸工業機械手臂的研究與實作框架。以電腦主機驗證語音、影像、語意解析及運動規劃，後期評估 Jetson Orin Nano 8GB 與 RA605 整合。預設模擬模式，禁止實體控制。

## 研究文件
- [研究目的與預期產出](01_Research/research_objective.md)
- [系統架構與功能介面](01_Research/system_architecture.md)
- [ASR 三階段研究計畫](01_Research/asr_research_plan.md)
- [JEPA 從零訓練研究工作清單](01_Research/jepa_research_plan.md)
- [自主 JEPA 模型架構](01_Research/MODEL_ARCHITECTURE.md)
- [JEPA 閱讀筆記](02_Papers/02_JEPA/README.md)
- [研究進度](01_Research/progress.md)
- [技術決策紀錄](01_Research/decision_log.md)
- [五篇 ASR 候選論文](02_Papers/01_ASR/README.md)
- [共用資料規格](04_Shared/README.md)

## 系統概覽
```mermaid
flowchart TD
  A["語音辨識"] --> C["LLM 語意解析"]
  B["視覺辨識與空間定位"] --> C
  C --> D["任務與座標轉換"]
  B --> D
  D --> E["逆向運動學"]
  E --> F["RRT 路徑規劃"]
  B --> F
  F --> G["軌跡生成與安全驗證"]
  G -->|通過| H["模擬／後期實機控制"]
  G -->|不通過| I["拒絕／重新規劃"]
```

## 研究流程
定義功能與輸入輸出 → 搜尋及比較論文 → 重現候選方法 → 共用評估 → 選型 → 介面測試 → 整合。

目前為第一階段 ASR：Whisper、SenseVoice-Small、Zipformer、WeNet、WeNet 2.0。使用相同 WAV 與標註測試，各方法輸出共用 JSON；評估 CER、RTF、關鍵語意及資源用量。尚無實測結果。

## 專案目錄
| 目錄 | 用途 |
|---|---|
| 01_Research | 研究文件 |
| 02_Papers | 論文與比較 |
| 03_Modules | 候選功能實作 |
| 04_Shared | 介面、Schema、設定、工具 |
| 05_Datasets | 資料集清單與規格 |
| 06_Models | 模型權重管理 |
| 07_Experiments | 實驗與參數 |
| 08_Evaluation | 評估工具 |
| 09_Results | 實驗結果 |
| 10_Integration | 功能串接 |
| 11_Deployment | 部署 |
| 12_Documents | 技術文件 |
| 13_Tests | 測試 |
| 14_Environments | 獨立環境 |

## 開始使用（Windows PowerShell）
```powershell
git clone https://github.com/77KiD/Sovereign-AI-Robot.git
cd Sovereign-AI-Robot
python -m pip install -e ".[test,asr]"          # 僅共用骨架與測試
.\14_Environments\setup_env.ps1 -Model whisper   # 模型環境，建立於 .venvs\whisper
.\.venvs\whisper\Scripts\Activate.ps1
python -m pytest
python main.py
```
主程式僅檢查設定，不控制手臂。單檔辨識用 `python run_asr.py sample.wav`；環境建立見 [14_Environments](14_Environments/README.md)。Python 3.10 以上為共用骨架需求，各模型的 Python、CUDA、PyTorch 版本須另行確認。

## 共同開發原則
各候選方法使用獨立環境與 adapter；共用資料格式與測試集。每次實驗記錄資料、模型、程式版本、硬體及參數。模型權重、大型音訊與敏感資訊不提交 Git。正式控制前須驗證安全機制及硬體協定。

## 狀態
共用介面、Schema、前處理與驗證工具、系統設定、五個模型環境定義、測試集規格及評估程式已建立。Whisper、Zipformer 與 SenseVoice 已在 CPU 上實際推論（各 1 句冒煙測試）；WeNet、WeNet 2.0 的實際推論、測試集錄音、GPU 驗證、實體控制與 Jetson 部署尚未完成。
