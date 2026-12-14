# 技術決策紀錄

| 日期 | 決策 | 理由 | 證據 | 狀態 |
|---|---|---|---|---|
| 2026-12-14 | 初期使用電腦主機 | 先驗證方法 | 研究討論 | 已定 |
| 2026-12-14 | ASR 共同流程集中於 `ASRInterface.transcribe()`，adapter 只實作模型呼叫 | 前處理、計時、後處理一致，比較只反映模型 | `02_Papers/01_ASR/common_interface.md` | 已定 |
| 2026-12-14 | Zipformer 以 sherpa-onnx 推論 | icefall 為訓練 recipe，官方指定 sherpa 系列部署 | icefall README | 已定 |
| 2026-12-14 | WeNet（2021）以 U2++ 權重關閉反向評分近似 | 官方中文預訓練權重皆為 U2++ | WeNet `docs/pretrained_models.md` | 暫定 |
