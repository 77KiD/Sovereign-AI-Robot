# 技術決策紀錄

| 日期 | 決策 | 理由 | 證據 | 狀態 |
|---|---|---|---|---|
| 2026-12-14 | 初期使用電腦主機 | 先驗證方法 | 研究討論 | 已定 |
| 2026-12-14 | ASR 共同流程集中於 `ASRInterface.transcribe()`，adapter 只實作模型呼叫 | 前處理、計時、後處理一致，比較只反映模型 | `02_Papers/01_ASR/common_interface.md` | 已定 |
| 2026-12-14 | Zipformer 以 sherpa-onnx 推論 | icefall 為訓練 recipe，官方指定 sherpa 系列部署 | icefall README | 已定 |
| 2026-12-14 | WeNet（2021）以 U2++ 權重關閉反向評分近似 | 官方中文預訓練權重皆為 U2++ | WeNet `docs/pretrained_models.md` | 暫定 |
| 2026-12-14 | WeNet（2021）以 U2++ 權重關閉反向評分近似 | 使用者確認接受 | 研究討論 | 已定 |
| 2026-12-14 | Whisper 採官方預設溫度回退，不固定 temperature=0 | 固定為 0 時 base、small、medium 在靜音輸出重複幻覺 | EXP-ASR-001 | 已定 |
| 2026-12-14 | 共同介面加入音量門檻 `min_rms_dbfs`（暫定 −60 dBFS） | Whisper turbo、Zipformer 對全零靜音輸出文字，模型指標無法攔截 | EXP-ASR-001、002 | 暫定 |
| 2026-12-15 | ASR 研究分三階段：預訓練模型比較並選型、選定模型微調、消融實驗 | 先以相同條件比較，再集中資源於單一模型 | `01_Research/asr_research_plan.md` | 已定 |
| 2026-12-15 | 階段一不使用熱詞、不調參；熱詞列為階段三消融項目 | 避免各方法的熱詞機制差異混入基準比較 | 同上 | 建議，待確認 |
| 2026-12-21 | VAD 前級列為必做；前端降噪不預設採用，列為階段三消融項目，與訓練時加噪比較 | 誤觸發是已觀察到的問題；降噪失真可能使未以降噪語音訓練的模型變差 | `01_Research/asr_research_plan.md` | 建議，待確認 |
