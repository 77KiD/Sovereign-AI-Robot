# 研究計畫管理

- [研究目的](research_objective.md)：動機、研究範圍、預期產出及驗證指標。
- [系統架構](system_architecture.md)：系統資料流、模組介面、ASR 候選架構及安全限制。
- [ASR 三階段研究計畫](asr_research_plan.md)：預訓練模型比較、微調、消融實驗。
- [JEPA 從零訓練研究工作清單](jepa_research_plan.md)：自行撰寫 JEPA 並從零訓練，P01–P10。
- [自主 JEPA 模型架構](MODEL_ARCHITECTURE.md)：Mini-JEPA 各版本的架構、損失與輸入輸出定義（設計稿）。
- [研究進度](progress.md)：目前任務及完成狀態。
- [技術決策](decision_log.md)：選型及研究決策紀錄。

每階段：定義功能與 I/O → 比較 3–5 篇論文 → 實作驗證 → 選型 → 介面驗收 → 整合。
初期電腦主機，後期 Jetson。ASR 與 Vision 為感知分支，並非必須依序執行。
