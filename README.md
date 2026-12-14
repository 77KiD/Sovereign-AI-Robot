# Sovereign AI Robot｜主權 AI 機械手臂

以本地端自然語言控制六軸機械手臂的研究專案。

目前階段：電腦主機 ASR 候選方法驗證（Whisper、SenseVoice、Zipformer、WeNet、WeNet 2.0）。後續才進行 Jetson 移植。

研究流程：定義介面 → 論文比較 → 預訓練模型推論重現 → 共用測試 → 選型 → 整合。

預設僅允許離線研究與模擬，不啟用實體手臂。

詳見 `01_Research/README.md` 與 `04_Shared/README.md`。
