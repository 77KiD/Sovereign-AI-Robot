# INTACT-JEPA 模型架構與原始碼解析（P01 閱讀筆記）

日期：2026-12-16｜原始碼：[zju3dv/INTACT-JEPA](https://github.com/zju3dv/INTACT-JEPA) commit `f0907464299f29a19844fdcae835f8a47749e5d9`（2026-12-01），MIT 授權。
本文內容來自直接閱讀該版本的程式與設定檔；張量形狀與參數量為 [EXP-JEPA-001](../../07_Experiments/EXP-JEPA-001_intact_shape_check.md) 在 CPU 以隨機輸入實測。**未執行任何真實資料的訓練或評估。**

## 1. 一句話說明
INTACT 是在 LeWM（從像素端到端訓練的 JEPA 世界模型）上，加一個「意圖 → 動作」的 Actor。世界模型回答「做這個動作會變怎樣」，Actor 回答「要變成那樣該做什麼動作」，兩者共用同一個從零訓練的編碼器，一次訓練完成。部署時 Actor 直接輸出動作，不需要 CEM 搜尋。

## 2. 專案目錄
| 路徑 | 內容 |
|---|---|
| `jepa.py` | 模型主體 `JEPA`：`encode`、`predict`、`action_nll`、`get_action`（Direct 控制）、`rollout`／`get_cost`（CEM 用） |
| `module.py` | 各神經網路模組：`SIGReg`、`ARPredictor`、`ConditionalBlock`、`Embedder`、`MLP`、`IntentActionActor` |
| `train.py` | 單任務訓練：資料載入、損失計算（`intact_forward`）、Lightning 訓練器 |
| `train_multitask.py` | 四任務共享編碼器訓練（每任務一張 GPU，共四張） |
| `eval.py`、`evaluation_contract.py`、`history_policy.py` | 評估入口、評估協定、動作歷史的因果處理 |
| `direct_solver.py`、`cem_solvers.py`、`abcd_solvers.py` | 三種推論方式：Direct（零搜尋）、CEM、Guarded A（小範圍 CEM） |
| `utils.py` | 影像前處理、z-score 正規化、`PreviousActionDataset`、存檔與進度 callback |
| `config/train`、`config/eval` | Hydra 設定：模型、資料、損失權重、求解器 |
| `scripts/` | 安裝、訓練、評估、下載權重的 bash 腳本與檢查程式 |
| `paper_runtime/` | 論文權重專用的舊版相容程式（Actor 為五槽輸入，**不可**與根目錄的新版混用） |
| `tests/` | 四支契約測試（訓練、評估、動作歷史、Guarded A） |
| `docs/` | 方法、安裝、結果、重現規範；其餘為專案網頁 |

`jepa.py`、`module.py`、`train.py`、`eval.py`、`utils.py` 衍生自 LeWM（`NOTICE.md`）。

## 3. 程式依賴
```mermaid
flowchart LR
  T["train.py"] --> J["jepa.py：JEPA"]
  T --> M["module.py"]
  T --> U["utils.py"]
  J --> M
  T --> SP["stable-pretraining 0.1.7<br/>ViT 骨幹、訓練模組、資料轉換"]
  T --> SW["stable-worldmodel 0.1.0<br/>資料集、模擬環境、CEM、存檔"]
  T --> L["Lightning 2.6.4 ＋ Hydra 1.3.2"]
  SP --> TF["transformers：ViTModel"]
  SW --> ENV["MuJoCo 3.8.1、ogbench 1.2.1、<br/>gymnasium、pymunk、pygame"]
  E["eval.py"] --> J
  E --> S["direct／cem／abcd solvers"]
  S --> SW
```
官方鎖定環境：Ubuntu 22.04、Python 3.10、PyTorch 2.6.0＋CUDA 12.4（`requirements-cu124.lock`）。資料與模擬環境都透過 `stable-worldmodel` 取得，模型本身只依賴 PyTorch、einops 與 transformers。

## 4. 整體資料流
```mermaid
flowchart TD
  O["影像片段 o_1..o_8<br/>[B, 8, 3, 224, 224]"] --> ENC["Encoder：ViT-Tiny/14（從零訓練）<br/>取 CLS token → Projector MLP"]
  ENC --> Z["潛在狀態 z_1..z_8<br/>[B, 8, 192]"]
  A["動作區塊 a_1..a_8<br/>[B, 8, 5×動作維度]"] --> AE["Action Encoder（Embedder）"]
  AE --> AEMB["動作嵌入 [B, 8, 192]"]
  Z --> P["Predictor：6 層因果 Transformer<br/>動作嵌入以調變方式注入"]
  AEMB --> P
  P --> ZH["預測 ẑ_2..ẑ_8 [B, 7, 192]"]
  ZH --> LF["L_forward：與 z_2..z_8 的 MSE"]
  Z --> LS["L_SIGReg：潛在分布正則化"]
  Z --> IL["local 意圖：z_{t+1} − z_t（保留梯度）"]
  Z --> IG["goal 意圖：sg(z_8) − z_t（目標端停止梯度）"]
  PA["前一個動作區塊 a_{t−1}"] --> AE2["同一個 Action Encoder"]
  IL --> ACT["Intent-to-Action Actor（同一組參數呼叫兩次）"]
  IG --> ACT
  AE2 --> ACT
  Z --> ACT
  ACT --> NLL["L_local_NLL、L_goal_NLL：<br/>示範動作 a_t 的高斯負對數似然"]
```

## 5. Encoder 特徵編碼器
- 建構函式：`stable_pretraining.backbone.utils.vit_hf(size="tiny", patch_size=14, image_size=224, pretrained=False)`，內部是 Hugging Face `ViTModel`，隨機初始化，**不載入任何預訓練權重**。
- 規格：隱藏維度 192、12 層、3 個注意力頭、MLP 維度 768。224×224 影像切成 16×16＝256 個 patch，加 CLS 共 257 個 token。
- `JEPA.encode`：把 `[B, T, 3, H, W]` 攤平成 `[B·T, 3, H, W]` 逐幀編碼，只取 **CLS token**（`last_hidden_state[:, 0]`），經 Projector 後還原成 `[B, T, 192]`。
- Projector：`Linear(192→2048) → BatchNorm1d → GELU → Linear(2048→192)`。
- 影像前處理：ImageNet 均值與標準差正規化、縮放到 224（`utils.get_img_preprocessor`）。
- 每一幀最後只剩一個 192 維向量，這是整個模型的「狀態」。本體感覺不輸入模型。

## 6. Predictor 潛在狀態預測器
- `module.ARPredictor`：可學習位置編碼 `[1, 3, 192]`（最多看 3 幀歷史）＋ `ConditionalTransformer`。
- 6 個 `ConditionalBlock`，每個含因果自注意力（16 頭 × 每頭 64 維）與 MLP（2048）。
- 動作的注入方式：動作嵌入經 `SiLU → Linear(192 → 6×192)` 產生六組 shift／scale／gate，分別調變注意力與 MLP 兩條支路的輸入與殘差（類似 AdaLN-Zero；調變層初始化為零，訓練開始時每個區塊等同恆等映射）。
- 輸出經 `pred_proj`（結構同 Projector）得到下一步潛在向量；`predict_residual: false`，直接預測 $z_{t+1}$ 而非差值。
- Action Encoder（`module.Embedder`）：`Conv1d(A, A, kernel=1) → Linear(A→768) → SiLU → Linear(768→192)`，其中 $A$＝動作區塊維度。

對齊方式：位置 $t$ 的輸入是 $z_t$，條件是同一位置的動作區塊 $a_t$，輸出是 $\hat z_{t+1}$。

$$\hat z_{t+1} = F_\psi\big(z_{t-2:t},\, A(a_{t-2:t})\big)$$

訓練時 8 幀片段的 7 個相鄰轉移全部監督（`predict_adjacent_latents`）：前 3 個位置一次算完（因果遮罩使其分別只看 1、2、3 幀），後 4 個各取完整 3 幀視窗、併入 batch 維度再算一次，共兩次 Predictor 呼叫。

## 7. Intent-to-Action 動作推導模組
`module.IntentActionActor`：一個 MLP，輸入固定是四個槽位的串接：

$$x_t(m_t) = \big[\, z_t,\; m_t,\; z_t \odot m_t,\; A(a_{t-1}) \,\big] \in \mathbb{R}^{4 \times 192 = 768}$$

- $z_t$：目前狀態；$m_t$：意圖（潛在空間中的位移向量）；$z_t \odot m_t$：兩者逐元素相乘的固定雙線性特徵；$A(a_{t-1})$：前一個動作區塊的嵌入（與 Predictor 共用 Action Encoder）。
- 網路：`Linear(768→1024) → LayerNorm → GELU`，再兩層 `Linear(1024→1024) → LayerNorm → GELU`，最後 `Linear(1024 → 2A)`。
- 輸出：對角高斯的均值 $\mu$ 與對數標準差 $\log\sigma$（夾在 $[-5, 2]$），各 $A$ 維。

同一個 Actor 用兩種意圖各呼叫一次，參數完全共用，差別只在 $m_t$ 的值與梯度路徑：

| | 定義 | 梯度 | 作用 |
|---|---|---|---|
| local（物理意圖） | $m_t^{\text{local}} = z_{t+1} - z_t$ | $z_t$、$z_{t+1}$ 都保留梯度 | 逆動力學：讓表徵保留「能反推出動作」的變化 |
| goal（部署意圖） | $m_t^{\text{goal}} = \mathrm{sg}(z_g) - z_t$，$z_g$ 為片段最後一幀 | 目標端停止梯度 | 訓練部署時真正會遇到的查詢：只知道目標，還沒動作 |

兩者的監督目標都是同一個示範動作 $a_t$。**兩種意圖之間沒有任何直接對齊的損失**，只透過共用的 Actor 與似然產生關聯。另有 `waypoint` 模式把 goal 意圖除以剩餘步數，官方結果顯示不如預設的 `goal_displacement`。

「前一個動作」的邊界處理（`utils.PreviousActionDataset`）：片段在軌跡中間時取真實的前一個區塊；在軌跡開頭、沒有歷史時，補原始值 0 再做正規化。

### 部署：Direct 控制（`JEPA.get_action`）
```mermaid
flowchart LR
  OBS["目前影像（3 幀歷史）"] --> E1["Encoder"] --> ZC["z_t"]
  G["目標影像"] --> E2["Encoder"] --> ZG["z_g"]
  ZC --> INT["m = z_g − z_t"]
  ZG --> INT
  INT --> AC["Actor 取均值"]
  PREV["實際執行過的前一個動作"] --> AC
  AC --> ACT["動作區塊 a_t"]
  ACT --> PR["Predictor 推進一步 → ẑ_{t+1}"]
  PR -->|重複至 horizon| INT
```
一次求解產生 `horizon=5` 個動作區塊（每區塊 5 步原始動作，共 25 步），執行完再以真實觀測重新規劃。全程零條候選序列。`Guarded A` 模式則以 Direct 計畫為中心，用 128 樣本 × 3 輪的小型 CEM 做局部驗證；`pure_cem` 模式關閉 Actor，退回 LeWM 的 300 × 30 CEM。

## 8. 損失函數與防止表徵崩塌
單任務官方設定（`config/train/intact_goal.yaml`）：

$$\mathcal{L} = 1.0\,\mathcal{L}_{\text{forward}} + 0.02\,\mathcal{L}_{\text{SIGReg}} + 0.10\,\mathcal{L}^{\text{local}}_{\text{NLL}} + 0.05\,\mathcal{L}^{\text{goal}}_{\text{NLL}}$$

- $\mathcal{L}_{\text{forward}} = \operatorname{mean}\big(\lVert \hat z_{t+1} - z_{t+1} \rVert^2\big)$，7 個轉移。**目標 $z_{t+1}$ 沒有停止梯度，也沒有 EMA 目標編碼器**。
- $\mathcal{L}_{\text{NLL}} = \operatorname{mean}_d\, \tfrac12\Big[(a_{t,d}-\mu_d)^2 e^{-2\log\sigma_d} + 2\log\sigma_d\Big]$，local 與 goal 各 7 個轉移。
- $\mathcal{L}_{\text{SIGReg}}$（Sketched Isotropic Gaussian Regularizer，`module.SIGReg`）：

為什麼需要它：預測損失的兩端都來自同一個可訓練的編碼器，若編碼器把所有影像都映到同一個點，預測誤差就是零——這就是表徵崩塌。SIGReg 強迫一個 batch 的潛在向量分布接近各向同性標準高斯，使其無法縮成一點。

作法：每次隨機抽 1024 個單位方向 $u$，把潛在向量投影成純量 $p = z^\top u$，在 17 個節點 $s \in [0, 3]$ 上比較投影的經驗特徵函數與標準高斯的特徵函數 $e^{-s^2/2}$：

$$\mathcal{L}_{\text{SIGReg}} = \operatorname{mean}_{u,\,t}\; N \sum_{k} w_k \Big[\big(\overline{\cos(s_k p)} - e^{-s_k^2/2}\big)^2 + \overline{\sin(s_k p)}^{\,2}\Big]$$

上橫線是對 batch 內 $N$ 個樣本取平均，$w_k$ 是梯形積分權重乘上高斯窗。統計量對每個時間步分別計算，並強制以 fp32 計算（訓練本身用 bf16）。

其餘與訓練穩定性有關的設定：AdamW、學習率固定 5e-4、weight decay 1e-3、梯度裁剪 1.0、`bf16-mixed`、batch 256、注意力後端固定為 Math SDPA。四任務共享編碼器版把 SIGReg 權重改為 0.03、訓練 5 epochs。

與 LeWM 的差異（比對 `lucas-maes/le-wm` commit `8edfeb3`）：

| | LeWM | INTACT |
|---|---|---|
| 模型模組 | Encoder、Projector、Predictor、pred_proj、Action Encoder | 相同，另加 `IntentActionActor` |
| 損失 | 預測 MSE ＋ 0.09 × SIGReg | 預測 MSE ＋ 0.02 × SIGReg ＋ 兩項動作 NLL |
| 預測監督 | 前 3 幀作脈絡的預測 | 8 幀片段內全部 7 個轉移 |
| 預設訓練 | lr 5e-5、batch 128、100 epochs | lr 5e-4、batch 256、1 epoch |
| 動作來源 | CEM 300 × 30 | Actor 直接輸出 |

## 9. 張量維度（實測）
設定：PushT（原始動作 2 維、`frameskip=5` → 動作區塊 10 維）、batch 2。來源：`09_Results/JEPA/intact_shape_check/pusht_cpu.json`。

| 張量 | 形狀 | 說明 |
|---|---|---|
| `pixels` | `[2, 8, 3, 224, 224]` | 8 幀片段；相鄰兩幀相隔 5 個原始時間步 |
| `action` | `[2, 8, 10]` | 每幀對應一個動作區塊（5 步 × 2 維），已 z-score 正規化 |
| `previous_action` | `[2, 8, 10]` | 每幀的前一個動作區塊 |
| `emb` | `[2, 8, 192]` | 編碼後的潛在狀態 |
| `act_emb` | `[2, 8, 192]` | 動作嵌入 |
| Predictor 輸出／目標 | `[2, 7, 192]` | 7 個相鄰轉移 |
| local／goal 意圖 | `[2, 7, 192]` | 各 7 個 |
| Actor 輸入特徵 | 768 維 | 4 × 192 |
| Actor 輸出（均值、對數標準差） | 各 `[14, 1, 10]` | 單一意圖族 2 × 7 列；訓練時兩族併成 28 列一次算完 |
| Direct 計畫 | `[2, 5, 10]` | 5 個動作區塊 |

| 模組 | 參數量（PushT，區塊 10 維） | 六維動作（區塊 30 維） |
|---|---:|---:|
| Encoder（ViT-Tiny/14） | 5,501,376 | 5,501,376 |
| Projector | 792,768 | 792,768 |
| Predictor | 10,791,360 | 10,791,360 |
| pred_proj | 792,768 | 792,768 |
| Action Encoder | 156,206 | 172,386 |
| Intent Actor | 2,913,300 | 2,954,300 |
| **合計** | **20,947,778** | **21,004,958** |

隨機初始化、隨機輸入下一次完整的損失計算與反向傳播：所有參數都有梯度、梯度皆為有限值。動作維度只影響 Action Encoder 的輸入層與 Actor 的輸出層，換成六軸手臂不需改架構。

## 10. 輸入輸出規格
**訓練樣本**（一個片段）
| 欄位 | 型別與形狀 | 來源 |
|---|---|---|
| `pixels` | float，`[8, 3, 224, 224]` | 每隔 `frameskip=5` 個原始步取一幀，ImageNet 正規化 |
| `action` | float，`[8, 5×d]` | 連續 5 步原始動作串接，以資料集的均值與標準差做 z-score；NaN 以 0 取代 |
| `previous_action` | float，`[8, 5×d]` | 由 `PreviousActionDataset` 附加 |

資料格式為 HDF5（PushT 訓練時轉為 Lance）。各任務讀取的欄位：PushT `pixels／action／proprio／state`；Cube `pixels／action／observation`；Reacher 同 Cube；TwoRoom `pixels／action／proprio`。`proprio`、`state` 只用於評估時重設環境，不進模型。訓練與驗證以 9:1 在**片段層級**隨機切分。

**推論**（`JEPA.get_action`）
| | 內容 |
|---|---|
| 輸入 | `pixels`：`[B, ≤3, 3, 224, 224]` 目前與歷史影像；`goal`：目標影像；`action`：至少一個真實的前一動作區塊 |
| 輸出 | `[B, horizon, 5×d]` 正規化後的動作區塊，須以資料集統計量反正規化後再拆成原始動作 |
| 評估協定（官方） | 從資料集軌跡取起點，目標為 25 個原始步之後的狀態，預算 50 步；每次規劃 5 個區塊並全部執行後再重規劃 |

## 11. 官方結果（未重現）
來源：`docs/RESULTS.md`。成功率（%），三個訓練種子的平均 ± 樣本標準差；每個權重以 3 個評估種子、各 100 回合評估。**本專案未重現，也不以重現為目標。**

| 設定 | 推論 | 候選序列數 | PushT | Cube | Reacher | TwoRoom | 平均 |
|---|---|---:|---:|---:|---:|---:|---:|
| 單任務、1 epoch | Direct | 0 | 87.44 ± 1.26 | 100.00 ± 0.00 | 97.33 ± 0.00 | 97.67 ± 1.20 | 95.61 ± 0.59 |
| 單任務、1 epoch | 關閉 Actor 的 CEM 300×30 | 9,000 | 88.44 ± 1.17 | 68.44 ± 0.77 | 83.67 ± 0.67 | 82.89 ± 0.84 | 80.86 ± 0.51 |
| 單任務、1 epoch | Guarded A 128×3 | 384 | 91.56 ± 0.69 | 99.67 ± 0.33 | 97.56 ± 0.51 | 97.56 ± 1.26 | 96.58 ± 0.44 |
| 單任務、1 epoch、不用前一動作 | Direct | 0 | 85.33 ± 0.58 | 99.44 ± 0.38 | 93.44 ± 0.38 | 98.78 ± 0.69 | 94.25 ± 0.08 |
| 共享編碼器、5 epochs | Direct | 0 | 86.11 ± 0.96 | 100.00 ± 0.00 | 97.22 ± 0.84 | 81.56 ± 3.67 | 91.22 ± 0.51 |
| 共享編碼器 LeWM、5 epochs | CEM 300×30 | 9,000 | 74.56 ± 3.67 | 67.33 ± 1.86 | 83.11 ± 0.96 | 39.67 ± 8.39 | 66.17 ± 2.67 |

## 12. 對本專案自主模型的參考價值
本專案不重現 INTACT，而是自己撰寫模型（見 [MODEL_ARCHITECTURE](../../01_Research/MODEL_ARCHITECTURE.md)）。從這份程式得到的設計依據與應避免的問題：
1. **Actor 的四槽輸入、兩種意圖、高斯 NLL**：V2 動作推導模組直接採用這個設計。
2. **示範資料**：Actor 以示範動作為監督；本專案 P03 產生的是隨機動作資料，P08 之前須另備目標導向資料。
3. **軌跡層級切分**：官方 `random_split` 在片段層級切分，同一條軌跡會同時出現在訓練與驗證集。本專案 P03 明訂以整條軌跡切分。
4. **可續訓的 checkpoint**：官方 `enable_checkpointing=False`，只在 epoch 結束存模型權重，不存 optimizer 狀態。本專案 P05 的 checkpoint 要包含 optimizer、步數與設定。
5. **SIGReg 以 fp32 計算**：官方在混合精度訓練中特別把這一項轉成 fp32，本專案照做。
6. **動作區塊**：官方把 5 步動作串成一個區塊；本專案 V0 先用單步動作，是否改用區塊留待 V1 決定。
7. **動作維度與架構無關**：實測顯示動作維度只影響 Action Encoder 輸入層與 Actor 輸出層。

## 13. 未涵蓋
- 論文本文（arXiv 2607.26056）未讀到；理論部分（conditional action quotient）只依 `docs/METHOD.md` 理解，本文未展開。
- `train_multitask.py`、`eval.py`、`clear_eval.py`、`abcd_solvers.py` 只讀了與介面相關的部分，未逐行解析。
- SADL（官方 2026-12-01 建議搭配使用的訓練方法）未閱讀。
