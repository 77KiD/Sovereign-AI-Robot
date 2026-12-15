# 研究進度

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
