# JEPA 從零訓練研究工作清單（P01–P10）

日期：2026-12-16｜依據：使用者提供的工作清單（同日第二版，取代第一版「重現 INTACT-JEPA」的規劃）。
方向：**自己撰寫 JEPA 模型並從零訓練**；I-JEPA、LeJEPA、LeWorldModel、INTACT-JEPA 是閱讀與設計的參考，不是重現對象。
狀態標記：`[x]` 已完成並有證據；`[~]` 部分完成（說明缺什麼）；`[ ]` 未開始。

## 總覽
| 階段 | 內容 | 交付成果 | 狀態 | 執行地點 |
|---|---|---|---|---|
| P01 | 研究與架構設計 | [MODEL_ARCHITECTURE.md](MODEL_ARCHITECTURE.md) | 完成（論文本文未讀；架構待使用者確認） | 雲端 |
| P02 | 本機訓練環境建置 | requirements.txt、環境測試紀錄 | 未開始 | **本機 RTX 5080** |
| P03 | 自主資料生成 | 可重複生成的影像及動作資料集 | 未開始 | 雲端或本機（不需 GPU） |
| P04 | JEPA 核心模型建構 | 可前向傳播的 Mini-JEPA | 未開始 | 雲端或本機（CPU 可驗證） |
| P05 | 模型訓練系統 | 自主訓練權重及 Loss 紀錄 | 未開始 | 程式可在雲端寫；混合精度、GPU 監控、正式訓練須本機 |
| P06 | 基礎模型驗證 | JEPA 基礎模型驗證報告 | 未開始 | 本機 |
| P07 | 進階世界模型 | Action-Conditioned JEPA | 未開始 | 本機 |
| P08 | 動作推導模型 | 自主 Intent-to-Action 模型 | 未開始 | 本機 |
| P09 | 三維空間研究 | 三維空間 JEPA 實驗模型 | 未開始 | 本機 |
| P10 | 研究成果整理 | 完整可重現研究專案 | 未開始 | — |

## P01｜研究與架構設計
- [~] 閱讀 I-JEPA 核心架構（讀官方程式庫 `facebookresearch/ijepa` 的 README、設定與訓練程式；論文本文未讀）
- [~] 閱讀 LeJEPA 表徵學習方法（讀官方程式庫 `rbalestr-lab/lejepa` 的 README 與最小範例；論文本文未讀）
- [~] 閱讀 LeWorldModel 訓練方法（讀官方程式庫 `lucas-maes/le-wm` 的模型、訓練程式與設定；論文本文未讀）
- [x] 閱讀 INTACT-JEPA 動作推導方法（完整解析官方程式，見 [INTACT 解析](../02_Papers/02_JEPA/intact_architecture.md)；並以隨機輸入實測張量維度，[EXP-JEPA-001](../07_Experiments/EXP-JEPA-001_intact_shape_check.md)）
- [x] 定義自主 JEPA 模型架構（設計稿，待確認）
- [x] 定義各功能輸入與輸出

交付成果：[MODEL_ARCHITECTURE.md](MODEL_ARCHITECTURE.md)｜閱讀筆記：[02_Papers/02_JEPA](../02_Papers/02_JEPA/README.md)

論文本文未讀的原因：雲端環境無法連 arxiv.org。四篇的 arXiv 編號列在閱讀筆記，建議在本機補讀，特別是 LeJEPA 的理論部分與各篇作者自述的限制。

## P02｜本機訓練環境建置
- [ ] 建立 Python 虛擬環境
- [ ] 安裝 PyTorch 與 CUDA 相容版本
- [ ] 測試 RTX 5080 張量運算
- [x] 建立 GitHub 版本控制（既有儲存庫 `77KiD/Sovereign-AI-Robot`）
- [ ] 建立 YAML 訓練設定系統

交付成果：requirements.txt、環境測試紀錄

備註：RTX 50 系列需要 CUDA 12.8 以上建置的 PyTorch（`cu128`），此說法來自 PyTorch 發行說明，本專案尚未在實機驗證。`is_available()` 為真不代表可運算，須實際做一次 GPU 張量運算與反向傳播。

## P03｜自主資料生成
- [ ] 建立二維物體移動環境
- [ ] 建立影像渲染功能
- [ ] 建立隨機動作生成器
- [ ] 建立環境邊界限制
- [ ] 建立影像及動作同步紀錄
- [ ] 生成第一批訓練資料
- [ ] 完成軌跡層級資料集分割
- [ ] 建立 Dataset 及 DataLoader

交付成果：可重複生成的影像及動作資料集｜規格草案：MODEL_ARCHITECTURE 第 5 節

## P04｜JEPA 核心模型建構
- [ ] 自行撰寫 CNN Encoder
- [ ] 自行撰寫 Action Encoder
- [ ] 自行撰寫 MLP Predictor
- [ ] 完成模型參數隨機初始化
- [ ] 建立模型張量維度測試
- [ ] 建立 Prediction Loss
- [ ] 實作 SIGReg 正規化
- [ ] 建立完整 JEPA 模型類別

交付成果：可前向傳播的 Mini-JEPA｜規格草案：MODEL_ARCHITECTURE 第 4 節

## P05｜模型訓練系統
- [ ] 建立 Training Loop
- [ ] 建立 AdamW Optimizer
- [ ] 完成梯度反向傳播測試
- [ ] 進行小批次過擬合測試
- [ ] 加入混合精度訓練
- [ ] 建立 GPU 資源監控
- [ ] 建立 Checkpoint 儲存及載入
- [ ] 建立訓練與驗證 Loss 紀錄
- [ ] 完成第一輪從零訓練

交付成果：自主訓練權重及 Loss 紀錄

## P06｜基礎模型驗證
- [ ] 確認表徵未崩塌
- [ ] 執行潛在表徵視覺化
- [ ] 建立座標預測 Linear Probe
- [ ] 測試單步預測準確性
- [ ] 測試不同動作的預測差異
- [ ] 與靜止預測 Baseline 比較
- [ ] 與不含動作的模型比較
- [ ] 測試未知初始位置
- [ ] 使用三組隨機種子重複實驗

交付成果：JEPA 基礎模型驗證報告｜判準草案：MODEL_ARCHITECTURE 第 10 節

## P07｜進階世界模型
- [ ] 加入歷史影像序列
- [ ] 加入速度及物理變化
- [ ] 建立多步預測功能
- [ ] 建立障礙物與碰撞環境
- [ ] 比較 MLP 與 Transformer Predictor
- [ ] 執行 TwoRoom 導航測試
- [ ] 執行 Push-T 物體互動測試

交付成果：Action-Conditioned JEPA

## P08｜動作推導模型
- [ ] 定義物理意圖向量
- [ ] 定義目標意圖向量
- [ ] 建立動作推導模組
- [ ] 建立動作分布學習損失
- [ ] 建立目標導向控制介面
- [ ] 比較直接動作推導與規劃方法
- [ ] 執行閉迴路控制測試

交付成果：自主 Intent-to-Action 模型

須先解決：隨機動作資料不足以訓練目標意圖（MODEL_ARCHITECTURE 第 7 節）。

## P09｜三維空間研究
- [ ] 建立三維物體移動環境
- [ ] 定義 XYZ 動作向量
- [ ] 加入物體旋轉及深度資訊
- [ ] 建立三維訓練資料
- [ ] 執行三維模型訓練
- [ ] 測試未知三維環境

交付成果：三維空間 JEPA 實驗模型

## P10｜研究成果整理
- [ ] 整理各版本模型架構
- [ ] 整理訓練參數及實驗紀錄
- [ ] 製作模型效能比較表
- [ ] 完成消融實驗
- [ ] 整理研究限制與失敗案例
- [ ] 完成研究報告及 README

交付成果：完整可重現研究專案

## 待使用者決定
見 MODEL_ARCHITECTURE 第 12 節。
