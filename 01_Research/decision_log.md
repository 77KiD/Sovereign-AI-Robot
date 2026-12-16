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
| 2026-12-16 | 新增 JEPA 研究線：自行撰寫 JEPA 模型並從零訓練，不載入預訓練權重 | 使用者指示 | `01_Research/jepa_research_plan.md` | 已定 |
| 2026-12-16 | JEPA 工作清單採第二版（P01–P10，自建環境與 Mini-JEPA）；第一版「重現 INTACT-JEPA」不執行 | 使用者以第二版清單取代 | 同上 | 已定 |
| 2026-12-16 | 防止表徵崩塌只用 SIGReg，不用 EMA 目標編碼器與 stop-gradient | LeJEPA、LeWM、INTACT 官方程式皆如此；少一套網路與動量排程 | `02_Papers/02_JEPA/README.md` | 建議，待確認 |
| 2026-12-16 | V0 起始設計：64×64 影像、CNN Encoder、MLP Predictor、潛在維度 64、損失 MSE＋λ·SIGReg | 先做最小可驗證版本 | `01_Research/MODEL_ARCHITECTURE.md` | 建議，待確認 |
| 2026-12-16 | SIGReg 依數學式自行撰寫，不複製 LeJEPA 官方程式 | LeJEPA 官方程式為 CC BY-NC 4.0 | LeJEPA `LICENSE` | 建議，待確認 |
