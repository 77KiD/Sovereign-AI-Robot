# 研究進度

本專案有兩條研究線：ASR（下方第一節）與 JEPA 從零訓練（第二節）。

## ASR

階段劃分見 [ASR 三階段研究計畫](asr_research_plan.md)。目前為階段一。

- [x] 定義 ASR 候選方法
- [x] ASR 共同介面、輸出 Schema v1.1、五個 adapter 骨架與介面測試
- [x] 音訊前處理、JSON 驗證工具、共用系統設定檔
- [x] 五篇論文資料夾與筆記
- [x] 五種模型的獨立環境定義與安裝腳本（Linux CPU 已驗證安裝）
- [ ] 在實驗主機確認 GPU 環境（Windows、CUDA）
- [x] 共用語音測試集規格、句表、檢查與評估工具
- [ ] 錄製共用語音測試集
- [x] Whisper 首次實際推論（CPU 冒煙測試，EXP-ASR-001）
- [x] Zipformer 首次實際推論（CPU 冒煙測試，EXP-ASR-002）
- [x] SenseVoice 首次實際推論（CPU 冒煙測試，EXP-ASR-003）
- [ ] WeNet、WeNet 2.0 實際推論（官方權重下載清單回傳空白，須改用其他來源）
- [ ] 評估共用 VAD 前級（三種方法在無語音輸入時皆輸出文字）
- [x] 公開語音資料庫調查
- [x] 三種方法在公開測試集（FLEURS、AISHELL-1）上的 CPU 評估（EXP-ASR-004）
- [ ] 在實驗主機以 GPU 重跑並補齊 Whisper medium／turbo、WeNet、WeNet 2.0
- [ ] 五種方法在自錄指令測試集（B 層）與負樣本（C 層）上的評估
- [ ] 訂定選型準則與指標門檻
- [x] 評估程式補上 P95 延遲與峰值記憶體
- [ ] 階段一：比較與選型
- [ ] 階段二：選定模型微調（需 train／dev 語料）
- [ ] 階段三：消融實驗
- [ ] LLM 介面整合

## JEPA 從零訓練
階段與細項見 [JEPA 從零訓練研究工作清單](jepa_research_plan.md)。目前完成 P01，等待使用者確認架構設計。

- [x] P01 閱讀 I-JEPA、LeJEPA、LeWorldModel、INTACT-JEPA（依官方程式庫；論文本文未讀，雲端無法連 arxiv.org）
- [x] P01 INTACT 官方模型張量維度與參數量實測（CPU、隨機輸入，EXP-JEPA-001）
- [x] P01 定義自主 JEPA 模型架構與各功能輸入輸出（[MODEL_ARCHITECTURE](MODEL_ARCHITECTURE.md)，設計稿，待確認）
- [ ] P02 本機訓練環境建置（RTX 5080）
- [ ] P03 自主資料生成（二維物體移動環境）
- [ ] P04 JEPA 核心模型建構（Mini-JEPA）
- [ ] P05 模型訓練系統與第一輪從零訓練
- [ ] P06 基礎模型驗證
- [ ] P07 進階世界模型
- [ ] P08 動作推導模型
- [ ] P09 三維空間研究
- [ ] P10 研究成果整理
