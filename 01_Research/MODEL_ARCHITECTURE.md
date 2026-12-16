# 自主 JEPA 模型架構（MODEL_ARCHITECTURE）

日期：2026-12-16｜對應計畫：[JEPA 從零訓練研究工作清單](jepa_research_plan.md) P01 交付成果。
狀態：**設計稿，尚未實作**。文中所有尺寸、層數、權重都是起始設計值，沒有任何一項經過訓練驗證；標「待定」者須由使用者決定。

閱讀依據見 [JEPA 閱讀筆記](../02_Papers/02_JEPA/README.md)。四篇論文的本文在雲端環境讀不到（無法連 arxiv.org），設計依據是四個官方程式庫的程式與設定檔。

## 1. 設計原則
1. **全部自己寫、全部從零訓練。** Encoder、Action Encoder、Predictor、損失函數都在本專案內實作，參數隨機初始化，不載入任何預訓練權重，不依賴 `stable-pretraining`／`stable-worldmodel`。
2. **先做最小可驗證的版本，再逐步加功能。** 每個版本只比前一版多一件事，才能知道效果來自哪裡。
3. **不用 EMA 目標編碼器、不用 stop-gradient。** 防止表徵崩塌只靠 SIGReg 一項正則化（LeJEPA、LeWM 的作法）。
4. **資料自己生成、可重複。** 環境的真實狀態（座標）跟著影像一起存，只用於驗證（linear probe），不進模型。

## 2. 從四篇論文各取什麼
| 論文 | 核心作法（依官方程式） | 本專案採用 | 本專案不採用 |
|---|---|---|---|
| I-JEPA | 在**潛在空間**預測而不重建像素；以 context 區塊預測同一張影像被遮住的 target 區塊；目標由 EMA 目標編碼器產生（動量 0.996→1.0），損失為 smooth L1 | 「在潛在空間預測、不做像素重建」的基本框架 | 遮罩策略、EMA 目標編碼器、ViT-H 規模（ImageNet 300 epochs） |
| LeJEPA | 提出 SIGReg：把嵌入在隨機方向上的投影分布拉向標準高斯；單一超參數 λ；不需要 stop-gradient、teacher-student | SIGReg 作為唯一的防崩塌機制 | 多視角影像增強（2 global＋6 local）：本專案的兩個「視角」是時間上相鄰的兩幀 |
| LeWorldModel | 把 LeJEPA 用到動作條件世界模型：Encoder 與 Predictor 端到端從零訓練，損失 ＝ 下一步潛在向量 MSE ＋ λ·SIGReg；每幀一個向量；動作以 5 步為一個區塊 | 整體訓練目標；每幀一個潛在向量；Projector 用 BatchNorm | ViT 編碼器（改成自寫 CNN）；CEM 規劃留到 V2 當對照 |
| INTACT-JEPA | 在 LeWM 上加 Intent-to-Action Actor：輸入 $[z_t, m_t, z_t\odot m_t, A(a_{t-1})]$，輸出動作的高斯分布；同一個 Actor 用 local 與 goal 兩種意圖各訓練一次 | V2 的動作推導模組與兩項 NLL 損失 | 官方的評估協定與四任務共享編碼器設定 |

授權注意：I-JEPA 與 LeJEPA 的官方程式是 **CC BY-NC 4.0（非商用）**；LeWM 與 INTACT 是 MIT。本專案的 SIGReg 依數學式自行撰寫，不複製 LeJEPA 的程式碼。

## 3. 版本路線
| 版本 | 對應階段 | 比前一版多了什麼 | 環境 |
|---|---|---|---|
| **V0 Mini-JEPA** | P03–P06 | 基本款：單幀 → CNN Encoder；動作 → Action Encoder；MLP Predictor；MSE＋SIGReg | 二維單一物體，位置直接受動作控制 |
| **V1 Action-Conditioned JEPA** | P07 | 歷史影像序列、速度與慣性、多步預測、Transformer Predictor（與 MLP 比較）、障礙物 | 加速度與碰撞；TwoRoom；Push-T |
| **V2 Intent-to-Action** | P08 | Actor、local／goal 意圖、動作 NLL、閉迴路控制；與 CEM 規劃比較 | 同 V1 |
| **V3 三維** | P09 | XYZ 動作、旋轉、深度線索 | 三維物體移動 |

## 4. V0 Mini-JEPA
### 4.1 資料流
```mermaid
flowchart LR
  O1["影像 o_t<br/>[B, 3, 64, 64]"] --> E["CNN Encoder ＋ Projector"]
  O2["影像 o_{t+1}<br/>[B, 3, 64, 64]"] --> E
  E --> Z1["z_t [B, D]"]
  E --> Z2["z_{t+1} [B, D]"]
  A["動作 a_t [B, 2]"] --> AE["Action Encoder"]
  AE --> EA["e_t [B, D_a]"]
  Z1 --> P["MLP Predictor"]
  EA --> P
  P --> ZH["預測 ẑ_{t+1} [B, D]"]
  ZH --> LP["Prediction Loss：MSE(ẑ_{t+1}, z_{t+1})"]
  Z2 --> LP
  Z1 --> SR["SIGReg"]
  Z2 --> SR
```
兩幀影像走**同一個** Encoder（共用參數）。$z_{t+1}$ 不做 stop-gradient。

### 4.2 模組定義（起始設計值）
| 模組 | 結構 | 輸入 | 輸出 |
|---|---|---|---|
| CNN Encoder | 4 個區塊，每個為 `Conv 3×3, stride 2 → GroupNorm → GELU`，通道 3→32→64→128→256，特徵圖 64→32→16→8→4；接全域平均池化與 `Linear(256→D)` | `[B, 3, 64, 64]`，float，數值 0–1 | `[B, D]` |
| Projector | `Linear(D→4D) → BatchNorm1d → GELU → Linear(4D→D)` | `[B, D]` | $z$：`[B, D]` |
| Action Encoder | `Linear(2→64) → GELU → Linear(64→D_a)` | `[B, 2]`，已正規化 | $e$：`[B, D_a]` |
| MLP Predictor | 串接 $[z_t, e_t]$ 後 `Linear(D+D_a→512) → LayerNorm → GELU → Linear(512→512) → LayerNorm → GELU → Linear(512→D)` | `[B, D]`、`[B, D_a]` | $\hat z_{t+1}$：`[B, D]` |

起始值 $D = 64$、$D_a = 32$。$D$ 是主要的消融對象（32／64／128；LeWM 與 INTACT 用 192）。
初始化：使用 PyTorch 各層的預設隨機初始化，固定亂數種子並記錄；不載入任何權重。

### 4.3 損失函數
$$\mathcal{L} = \underbrace{\frac{1}{BD}\sum \lVert \hat z_{t+1} - z_{t+1} \rVert^2}_{\mathcal{L}_{\text{pred}}} + \lambda\,\mathcal{L}_{\text{SIGReg}}(z)$$

**為什麼需要 SIGReg。** 預測損失的兩端都來自同一個可訓練的 Encoder。如果 Encoder 把所有影像映到同一個點，預測誤差就是零，但表徵完全沒有資訊——這就是表徵崩塌。SIGReg 要求一個 batch 的 $z$ 的分布接近各向同性的標準高斯，$z$ 就不可能縮成一點或只用到少數幾個維度。

**SIGReg 的計算。** 對一個 batch 的 $N$ 個潛在向量：
1. 隨機抽 $M$ 個單位方向 $u_j \in \mathbb{R}^D$，計算投影 $p_{ij} = z_i^\top u_j$。
2. 在 $K$ 個節點 $s_k \in [0, 3]$ 上，比較投影的經驗特徵函數與標準高斯的特徵函數 $\phi(s) = e^{-s^2/2}$：

$$\mathcal{L}_{\text{SIGReg}} = \frac{1}{M}\sum_{j=1}^{M} N \sum_{k=1}^{K} w_k \left[\Big(\frac{1}{N}\sum_i \cos(s_k p_{ij}) - \phi(s_k)\Big)^2 + \Big(\frac{1}{N}\sum_i \sin(s_k p_{ij})\Big)^2\right]$$

$w_k$ ＝ 梯形積分權重 × $\phi(s_k)$。起始值 $K = 17$、$M = 1024$（LeWM、INTACT 的設定；LeJEPA 最小範例用 256）。此項一律以 fp32 計算，即使其他部分使用混合精度。
3. $\lambda$ 起始值 0.05，為待調參數（LeWM 0.09、INTACT 0.02）。

### 4.4 需要先知道的設計風險
- **環境的真實自由度只有 2（x、y），潛在空間卻有 $D$ 維。** SIGReg 要求 $D$ 維都呈高斯分布，但影像之間真正的差異只有兩個自由度，這兩個要求有張力：SIGReg 不可能降到零，Encoder 可能把 2 維資訊以非線性方式攤到多維。這不一定是壞事（LeWM 在同樣是二維狀態的 TwoRoom 上用 192 維），但 P06 判讀「是否崩塌」時不能只看 SIGReg 數值，要同時看 linear probe 與有效秩。
- **V0 的環境太簡單時，「預測下一幀等於目前這幀」就已經很準。** 因此 P06 必須與靜止預測 baseline、不含動作的模型比較，確認模型真的用到了動作。

## 5. V0 的環境與資料（P03）
| 項目 | 定義（起始設計值） |
|---|---|
| 場景 | 64×64 RGB 畫布，單色背景上一個實心圓 |
| 狀態 | 圓心座標 $(x, y) \in [0, 1]^2$ |
| 動作 | $a = (\Delta x, \Delta y) \in [-1, 1]^2$，實際位移 ＝ $a \times$ 最大步長（起始值 0.05） |
| 動力學 | $s_{t+1} = \operatorname{clip}(s_t + 0.05\,a_t)$；邊界以夾限處理，圓不會離開畫布 |
| 動作生成 | 每步獨立均勻取樣 |
| 軌跡 | 起始位置均勻取樣；每條 32 步；第一批 2,000 條（64,000 個轉移） |
| 同步紀錄 | 第 $t$ 列存 $(o_t, s_t, a_t)$：$a_t$ 是在 $o_t$ 之後執行、造成 $o_{t+1}$ 的動作；每條軌跡最後一列的動作無效並標記 |
| 儲存格式 | 每個分割一個 `.npz`：`pixels` uint8 `[N, T, 64, 64, 3]`、`action` float32 `[N, T, 2]`、`state` float32 `[N, T, 2]`；另存產生參數與亂數種子的 JSON |
| 分割 | **以整條軌跡為單位** 80／10／10 切成 train／val／test；另外保留一個「未知初始位置」測試集（例如訓練時不從畫布某一象限出發） |
| 正規化 | 影像除以 255；動作以訓練集統計量做 z-score，統計量隨資料集一起存 |

資料檔不提交 Git（放在 `05_Datasets/**/raw/`，已被 `.gitignore` 涵蓋）；提交的是產生程式、參數與種子，任何人都能重新生成完全相同的資料。

## 6. V1 Action-Conditioned JEPA（P07）
相對 V0 的改動：
- **歷史序列**：Predictor 的輸入由 $(z_t, a_t)$ 改為最近 $H$ 步 $(z_{t-H+1:t},\, a_{t-H+1:t})$，起始值 $H = 3$。單幀看不出速度，有慣性的環境必須有歷史。
- **環境加入速度**：動作改為加速度（或力），狀態含速度；再加入障礙物與碰撞。
- **Predictor 兩種實作並列比較**：(a) MLP：把歷史串接成一個向量；(b) 因果 Transformer：每個時間步一個 token，動作以調變（AdaLN 式）或相加方式注入。
- **多步預測**：把預測出的 $\hat z$ 餵回 Predictor 連續展開 $k$ 步，量測誤差隨步數的成長；訓練時是否加入多步展開損失，列為消融項目。
- **標準任務**：TwoRoom（導航）、Push-T（物體互動）。

待定：TwoRoom 與 Push-T 要**自己重寫環境**，還是使用現成環境（`stable-worldmodel` 內含兩者，LeWM 與 INTACT 的官方資料即由此而來）。自己寫符合「自主」原則，但結果無法與論文數字直接對照；用現成環境可以對照，但多一個相依套件。

## 7. V2 Intent-to-Action（P08）
```mermaid
flowchart LR
  ZT["z_t"] --> X["串接 [z_t, m_t, z_t⊙m_t, A(a_{t-1})]"]
  M["意圖 m_t"] --> X
  AP["前一個動作 a_{t-1}"] --> AE["Action Encoder（與 Predictor 共用）"] --> X
  X --> ACT["Actor MLP"]
  ACT --> MU["動作均值 μ"]
  ACT --> SG["對數標準差 log σ"]
```
| 項目 | 定義 |
|---|---|
| 物理意圖（local） | $m_t^{\text{local}} = z_{t+1} - z_t$，兩端都保留梯度 |
| 目標意圖（goal） | $m_t^{\text{goal}} = \mathrm{sg}(z_g) - z_t$，$z_g$ 是同一條軌跡中較晚的一幀，目標端停止梯度 |
| Actor 輸入 | $[z_t,\; m_t,\; z_t \odot m_t,\; A(a_{t-1})]$ |
| Actor 輸出 | 對角高斯的 $\mu$、$\log\sigma$，各為動作維度；$\log\sigma$ 夾限在固定範圍 |
| 動作分布損失 | $\mathcal{L}_{\text{NLL}} = \operatorname{mean}_d \tfrac12\big[(a_{t,d}-\mu_d)^2 e^{-2\log\sigma_d} + 2\log\sigma_d\big]$，local 與 goal 各一項 |
| 總損失 | $\mathcal{L}_{\text{pred}} + \lambda\mathcal{L}_{\text{SIGReg}} + \lambda_{\text{local}}\mathcal{L}^{\text{local}}_{\text{NLL}} + \lambda_{\text{goal}}\mathcal{L}^{\text{goal}}_{\text{NLL}}$（INTACT 的權重為 1、0.02、0.10、0.05） |
| 目標導向控制介面 | 輸入：目前影像（含歷史）、目標影像、前一個動作；輸出：下一個動作。每步重新觀測後再算一次（閉迴路） |
| 對照的規劃方法 | CEM：取樣多條動作序列，用 Predictor 展開，選終點潛在向量最接近 $z_g$ 的那條 |

**與 P03 的隨機動作資料有衝突，須在 P08 之前解決。** INTACT 的 goal 項是用「示範動作」監督的：資料裡的動作本來就朝著目標走。隨機動作資料沒有這個性質。在 V0 的無障礙環境中問題不大（給定 $k$ 步後的總位移，每一步動作的條件期望值正好是總位移除以 $k$，Actor 仍學得到正確方向）；但在有障礙物或 Push-T 這類環境，隨機軌跡幾乎不會完成任務，goal 項學不到有用的東西。P08 需要另外準備目標導向的資料（寫一個簡單的腳本控制器），local 項則可以繼續用隨機資料。

## 8. V3 三維（P09）
- 動作：$(\Delta x, \Delta y, \Delta z)$；狀態加入深度與物體姿態。
- 影像須帶有深度線索（透視投影造成的大小變化、陰影），否則單一攝影機看不出 $z$ 方向的移動。
- 模型架構沿用 V1／V2，只改動作維度與影像內容；影像解析度是否需要提高，待 V1 結果決定。

待定：三維算繪方式（自寫簡易透視投影，或使用 MuJoCo）。

## 9. 各功能輸入與輸出總表
| 功能 | 輸入 | 輸出 | 版本 |
|---|---|---|---|
| 環境 `step` | 狀態、動作 | 下一個狀態 | V0 |
| 影像算繪 | 狀態 | uint8 影像 `[64, 64, 3]` | V0 |
| 動作生成器 | 亂數產生器 | 動作 `[2]` | V0 |
| 資料集生成 | 軌跡數、長度、種子 | `.npz`（pixels、action、state）＋參數 JSON | V0 |
| Dataset／DataLoader | 分割名稱、片段長度 | `pixels [B, T, 3, 64, 64]`、`action [B, T, 2]`、`state [B, T, 2]`（state 僅供評估） | V0 |
| Encoder（含 Projector） | `[B, 3, 64, 64]` | $z$ `[B, D]` | V0 |
| Action Encoder | `[B, 動作維度]` | $e$ `[B, D_a]` | V0 |
| Predictor | $z_t$、$e_t$（V1 起為最近 $H$ 步） | $\hat z_{t+1}$ `[B, D]` | V0／V1 |
| Prediction Loss | $\hat z_{t+1}$、$z_{t+1}$ | 純量 | V0 |
| SIGReg | $z$ `[N, D]` | 純量 | V0 |
| JEPA 模型類別 | 一個 batch 的片段 | 損失字典（total、pred、sigreg）、$z$、$\hat z$ | V0 |
| 訓練迴圈 | YAML 設定 | checkpoint（模型、optimizer、步數、設定、種子）、train／val 損失紀錄 | V0 |
| 多步展開 `rollout` | 起始歷史、動作序列 `[B, k, 動作維度]` | $\hat z$ 序列 `[B, k, D]` | V1 |
| Intent Actor | $z_t$、$m_t$、$a_{t-1}$ | $\mu$、$\log\sigma$ | V2 |
| 控制介面 `act` | 目前影像、目標影像、前一個動作 | 動作 | V2 |
| CEM 規劃器 | 目前影像、目標影像 | 動作序列 | V2 |

## 10. 驗證方式（P06 的判準，先定義）
| 問題 | 量測 | 對照 |
|---|---|---|
| 表徵是否崩塌 | $z$ 各維度的標準差；共變異數矩陣的有效秩；SIGReg 數值 | 隨機初始化、未訓練的 Encoder |
| 表徵是否含位置資訊 | 凍結 Encoder，訓練一個線性層由 $z$ 預測 $(x, y)$，報告測試集 $R^2$ 與平均誤差（像素） | 隨機初始化 Encoder 的 probe |
| 預測是否準確 | 測試集單步預測 MSE；把 $\hat z_{t+1}$ 送進 probe 得到的座標誤差 | 靜止預測（$\hat z_{t+1} = z_t$） |
| 是否真的用到動作 | 同一個 $z_t$ 給不同動作，預測是否往對應方向移動 | 不含動作輸入的模型 |
| 泛化 | 未知初始位置測試集上的上述指標 | 一般測試集 |
| 穩定性 | 三組亂數種子的平均與標準差 | — |

## 11. 程式放置位置（提議）
| 內容 | 位置 |
|---|---|
| 模型（Encoder、Action Encoder、Predictor、SIGReg、JEPA 類別） | `03_Modules/JEPA/` |
| 環境與資料生成 | `05_Datasets/JEPA_Toy2D/`（程式與參數提交；`raw/` 內的資料不提交） |
| 訓練設定 YAML | `04_Shared/Config/jepa/` |
| 訓練腳本 | 專案根目錄 `train_jepa.py` |
| 評估（probe、崩塌檢查、baseline） | `08_Evaluation/JEPA/` |
| 環境需求檔 | `14_Environments/jepa/` |
| 測試（張量維度、損失、資料分割） | `13_Tests/` |

沿用既有慣例：編號資料夾不是 Python 套件，`JEPA` 為跨 `03_Modules` 與 `08_Evaluation` 的命名空間套件，不加 `__init__.py`。

## 12. 待使用者決定
1. V0 的起始尺寸：影像 64×64、$D = 64$ 是否同意作為起點。
2. P07 的 TwoRoom、Push-T：自己重寫或使用現成環境（第 6 節）。
3. P08 的目標導向資料來源（第 7 節）。
4. P09 的三維算繪方式（第 8 節）。
5. 這條 JEPA 研究線與既有手臂系統（ASR → 語意解析 → IK → RRT）的關係；新工作清單沒有手臂整合階段，目前視為獨立研究線。
