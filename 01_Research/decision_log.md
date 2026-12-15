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
