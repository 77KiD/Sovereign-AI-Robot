# JEPA 閱讀筆記（P01）

日期：2026-12-16。本專案的目標是自己撰寫 JEPA 並從零訓練；這裡整理設計時參考的論文。自主模型的定義見 [MODEL_ARCHITECTURE](../../01_Research/MODEL_ARCHITECTURE.md)。

## 資料來源與可信度
雲端環境連不到 arxiv.org，**所有論文的本文都沒有讀到**。本文的依據分三級，以符號標示：

- **〔碼〕** 直接讀官方程式庫的程式、設定檔與 README（版本見下表），可信度最高。
- **〔摘〕** 官方 README 收錄的論文摘要或結果表。
- **〔次〕** 網路搜尋回傳的摘要，未讀原文，**視為未驗證**。

| 類別 | 論文 | arXiv | 官方程式庫（讀取的 commit、日期） | 程式授權 |
|---|---|---|---|---|
| 核心 | I-JEPA: Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture（Meta，CVPR 2023） | [2301.08243](https://arxiv.org/abs/2301.08243) | [facebookresearch/ijepa](https://github.com/facebookresearch/ijepa)（`52c1ae9`，2023-06-13） | **CC BY-NC 4.0（非商用）** |
| 核心 | LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics（Balestriero、LeCun） | [2511.08544](https://arxiv.org/abs/2511.08544) | [rbalestr-lab/lejepa](https://github.com/rbalestr-lab/lejepa)（`c293d29`，2026-01-25） | **CC BY-NC 4.0（非商用）** |
| 核心 | LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels（LeWM；Maes、Le Lidec、Scieur、LeCun、Balestriero） | [2603.19312](https://arxiv.org/abs/2603.19312) | [lucas-maes/le-wm](https://github.com/lucas-maes/le-wm)（`8edfeb3`，2026-05-22） | MIT |
| 核心 | INTACT: Isomorphic Intent-to-Action Learning for Search-Free World Models（Sun、Zhao、Zhang；浙江大學、清華 AIR） | [2607.26056](https://arxiv.org/abs/2607.26056) | [zju3dv/INTACT-JEPA](https://github.com/zju3dv/INTACT-JEPA)（`f090746`，2026-12-01） | MIT |
| 補充 | V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning（Meta FAIR） | [2506.09985](https://arxiv.org/abs/2506.09985) | [facebookresearch/vjepa2](https://github.com/facebookresearch/vjepa2)（`204698b`，2026-03-23） | 主要 MIT，三個檔案 Apache 2.0 |
| 補充 | DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning（Zhou、Pan、LeCun、Pinto；NYU、Meta） | [2411.04983](https://arxiv.org/abs/2411.04983) | [gaoyuezhou/dino_wm](https://github.com/gaoyuezhou/dino_wm)（`0a9492f`，2025-03-24） | MIT |
| 補充 | What Drives Success in Physical Planning with Joint-Embedding Predictive World Models?（JEPA-WMs；Meta FAIR） | [2512.24497](https://arxiv.org/abs/2512.24497) | [facebookresearch/jepa-wms](https://github.com/facebookresearch/jepa-wms)（`13cf1d9`，2026-04-11） | **CC BY-NC 4.0（非商用）** |

論文 PDF 不提交 Git。在可連 arxiv.org 的機器上應補讀本文，核對標示〔次〕與「未取得」的內容。

## 四篇核心論文

### 1. I-JEPA：在潛在空間預測，而不是重建像素
- **問題**：自監督學習若重建像素，模型會把容量花在細節上；若靠人工設計的影像增強，學到的不變性偏向特定任務。
- **作法**〔碼〕：一張影像切成 patch。context encoder 只看未被遮住的部分；predictor 根據 context 的表徵，預測被遮住的 4 個 target 區塊（各占影像 15–20%）的**表徵**。target 的表徵由 target encoder 對整張影像編碼後取出。
- **損失**〔碼〕：預測表徵與目標表徵的 smooth L1；目標表徵先做 layer norm，並在 `no_grad` 下計算。
- **如何避免崩塌**〔碼〕：target encoder 不靠梯度更新，而是 context encoder 參數的指數移動平均（EMA），動量由 0.996 線性升到 1.0。
- **規模**〔碼〕：ViT-H/14、predictor 12 層寬 384、ImageNet-1K 300 epochs、等效 batch 2048、bf16。
- **對本專案**：採用「預測表徵而非像素」這個框架。不採用 EMA 與遮罩：EMA 多一套網路與動量排程，LeJEPA／LeWM 顯示可以不需要；本專案預測的對象是「下一個時間點」而不是「被遮住的區塊」。

### 2. LeJEPA：用 SIGReg 取代各種防崩塌技巧
- **問題**：既有 JEPA 靠 stop-gradient、teacher-student（EMA）、排程等經驗技巧避免崩塌，超參數多、不穩定。
- **作法**〔碼〕：損失只有兩項——不同視角嵌入之間的預測（一致性）損失，加上 **SIGReg**（Sketched Isotropic Gaussian Regularization）。SIGReg 把嵌入的分布拉向各向同性高斯；README 稱此分布能使下游預測風險最小（理論在論文中，未讀）。
- **SIGReg 的計算**〔碼，`MINIMAL.md`〕：隨機抽若干方向，把嵌入投影成一維，在 17 個節點上比較經驗特徵函數與標準高斯特徵函數的加權平方差（Epps–Pulley 檢定）。成本與樣本數、維度成線性關係。
- **特點**〔摘〕：單一超參數 λ；不需要 stop-gradient、teacher-student、排程；README 稱訓練損失與下游表現高度相關，可用來選模型。
- **官方建議設定**〔碼〕：AdamW、lr 5e-4、weight decay ViT 5e-2／ResNet 5e-4、bf16、線性暖身後餘弦衰減；projector 使用 BatchNorm。
- **對本專案**：SIGReg 是唯一的防崩塌機制。差別在「視角」：LeJEPA 用同一張影像的多種增強（2 個 global＋6 個 local），本專案用時間上相鄰的兩幀。
- **注意**：官方程式為非商用授權，本專案依數學式自行撰寫 SIGReg。

### 3. LeWorldModel：把 LeJEPA 用在動作條件世界模型
- **問題**〔摘〕：既有的 JEPA 世界模型不穩定，要靠多項損失、EMA、預訓練編碼器或額外監督來避免崩塌。
- **作法**〔碼〕：Encoder（ViT-Tiny/14，隨機初始化）把每一幀編碼成一個 192 維向量；Predictor（6 層因果 Transformer）根據最近 3 幀的潛在向量與動作，預測下一幀的潛在向量。兩者端到端一起訓練。
- **損失**〔碼〕：`pred_loss + 0.09 × sigreg_loss`，即下一步潛在向量的 MSE 加 SIGReg。**沒有 EMA，目標也沒有 stop-gradient。**
- **動作**〔碼〕：連續 5 步原始動作串接成一個區塊（`frameskip=5`），z-score 正規化後嵌入；以調變方式（類似 AdaLN）注入 Predictor 每一層。
- **取得動作的方式**〔碼〕：規劃。CEM 每次取樣 300 條動作序列、迭代 30 輪，選預測終點最接近目標影像潛在向量的那條。
- **規模**：約 15M 參數，單張 GPU 數小時可訓練〔摘〕；預設 batch 128、lr 5e-5、100 epochs、bf16〔碼〕。任務：PushT、OGBench Cube、Reacher、TwoRoom〔碼〕。
- **對本專案**：V0 的訓練目標直接採用這個形式（MSE＋λ·SIGReg、每幀一個向量、Projector 用 BatchNorm）。Encoder 改為自寫的 CNN，Predictor 先用 MLP。

### 4. INTACT-JEPA：讓世界模型直接輸出動作
- **問題**〔摘〕：世界模型回答「做這個動作會怎樣」，但部署時要問的是「要達到這個目標該做什麼動作」；用 CEM 搜尋來回答很慢，而且訓練與推論之間沒有學到對應關係。
- **作法**〔碼〕：在 LeWM 上加一個 Actor。輸入固定為 $[z_t,\; m_t,\; z_t \odot m_t,\; A(a_{t-1})]$，輸出動作的對角高斯分布。$m_t$ 是「意圖」，即潛在空間中的位移：
  - 物理意圖 $m^{\text{local}}_t = z_{t+1} - z_t$：實際發生的變化，兩端都保留梯度。
  - 目標意圖 $m^{\text{goal}}_t = \mathrm{sg}(z_g) - z_t$：到未來某個目標的位移，目標端停止梯度。
  - 兩者用同一個 Actor、同一個示範動作 $a_t$ 當監督；兩種意圖之間沒有直接對齊的損失。
- **損失**〔碼〕：`1.0 × forward + 0.02 × SIGReg + 0.10 × local NLL + 0.05 × goal NLL`。
- **部署**〔碼〕：編碼目前影像與目標影像，Actor 直接給動作（Direct，零搜尋）；可選擇以 Direct 的結果為中心做小範圍 CEM 驗證。
- **官方結果**〔摘，未重現〕：單任務訓練 1 epoch，Direct 平均成功率 95.61%；關掉 Actor 改用 CEM 為 80.86%。
- **對本專案**：V2 的動作推導模組採用這個設計。須注意它依賴示範品質的動作資料。
- **完整解析**：[INTACT 架構與原始碼解析](intact_architecture.md)（含實測張量維度）。

### 四篇的關係
```mermaid
flowchart LR
  I["I-JEPA（2023）<br/>潛在空間預測<br/>EMA 防崩塌"] --> L["LeJEPA（2025）<br/>SIGReg 取代 EMA"]
  L --> W["LeWorldModel（2026）<br/>加入動作與時間<br/>成為世界模型"]
  W --> N["INTACT（2026）<br/>加入 Actor<br/>直接輸出動作"]
  W -.-> V0["本專案 V0、V1"]
  N -.-> V2["本專案 V2"]
```

# 補充：動作條件 JEPA 世界模型比較
以下比較五個用於操控任務的動作條件世界模型，供了解「從零訓練」與「使用預訓練編碼器」兩條路線的差異。V-JEPA 2-AC、DINO-WM、JEPA-WMs 都依賴預訓練編碼器，不是本專案的實作對象。

## 核心架構
| | V-JEPA 2-AC | DINO-WM | JEPA-WMs | LeWM | INTACT |
|---|---|---|---|---|---|
| 視覺編碼器 | ViT-g/16（README 列 1B 參數）〔碼〕 | DINOv2 ViT-S/14，取 patch tokens〔碼〕 | 模擬任務 DINOv2 ViT-S/14；DROID 用 DINOv3 ViT-L/16〔碼〕 | ViT-Tiny/14，取 CLS → MLP 投影〔碼〕 | 與 LeWM 相同〔碼〕 |
| 編碼器是否從零訓練 | **否**：載入網路影片預訓練權重，動作條件階段凍結（`requires_grad = False`）〔碼〕 | **否**：`train_encoder: False`〔碼〕 | **否**：使用預訓練 DINO〔碼〕；是否凍結未確認 | **是**：`pretrained: false`〔碼〕 | **是**：`pretrained: false`〔碼，已實際建立模型〕 |
| 潛在狀態形式 | 每幀多個 patch token | 每幀多個 patch token，proprio 與動作嵌入串接在每個 token 的特徵維度上（`concat_dim: 1`）〔碼〕 | patch token | **每幀一個 192 維向量**〔碼〕 | 同 LeWM〔碼，實測〕 |
| 預測器 | Transformer 24 層、寬 1024、16 頭、frame-causal〔碼〕；約 3 億參數〔次〕 | ViT 6 層、16 頭〔碼〕 | 6 層（模擬）／12 層（DROID）〔碼〕 | 自回歸 Transformer 6 層、16 頭，動作以 AdaLN 式調變注入〔碼〕 | 同 LeWM〔碼〕 |
| 動作如何產生 | 規劃（MPC）〔次〕 | 規劃：CEM（範例 `opt_steps=30`）〔碼〕 | 規劃（論文主題即比較規劃器）〔次〕 | 規劃：CEM 300 樣本 × 30 輪〔碼〕 | **直接輸出**：Intent-to-Action Actor，零搜尋；可選小範圍 CEM 驗證〔碼〕 |
| 影像解碼器 | 無 | 有（VQ-VAE，可關，只供視覺化）〔碼〕 | 可選〔碼〕 | 無 | 無 |
| 總參數量 | 編碼器約 1B＋預測器 | 未取得 | 未取得 | 約 15M〔摘〕 | 約 20.9M（PushT 設定，**本專案實測**） |

## 輸入與輸出格式
| | V-JEPA 2-AC | DINO-WM | JEPA-WMs | LeWM | INTACT |
|---|---|---|---|---|---|
| 影像 | 256×256、8 幀、4 fps、單一攝影機〔碼〕 | 224×224〔碼〕 | 224 或 256〔碼〕 | 224×224 RGB，ImageNet 正規化〔碼〕 | 同 LeWM〔碼〕 |
| 歷史長度 | — | 3 幀（`num_hist`）〔碼〕 | 未取得 | 3 幀（`history_size`）〔碼〕 | 預測器 3 幀；訓練片段 8 幀〔碼〕 |
| 動作 | 機器人動作（格式未取得） | 動作經正規化後嵌入，`frameskip=5`〔碼〕 | 未取得 | 連續 5 步原始動作串接成一個區塊（維度 = 5 × 原始維度），z-score 正規化〔碼〕 | 同 LeWM；另需「前一個動作區塊」〔碼〕 |
| 本體感覺 | 有（格式未取得） | 有（proprio token）〔碼〕 | 可選（有 noprop 版）〔碼〕 | 不輸入模型〔碼〕 | 不輸入模型〔碼〕 |
| 目標指定 | 目標影像〔摘〕 | 目標影像（由資料集狀態產生）〔碼〕 | 目標影像 | 目標影像〔碼〕 | 目標影像〔碼〕 |
| 輸出 | 預測的下一步潛在表徵 | 同左（＋可選重建影像） | 同左 | 預測的下一步潛在向量 | 預測潛在向量＋**動作區塊的高斯分布（均值、對數標準差）** |

五篇都**沒有語言輸入**；任務以目標影像指定。

## 訓練方法與損失函數
| | V-JEPA 2-AC | DINO-WM | JEPA-WMs | LeWM | INTACT |
|---|---|---|---|---|---|
| 階段數 | 二：影片自監督預訓練 → 動作條件後訓練〔碼〕 | 一（編碼器現成） | 一（編碼器現成） | **一，端到端** | **一，端到端** |
| 預測損失 | 潛在空間 L1：teacher-forcing 項＋自回歸展開項（`auto_steps: 2`）〔碼〕 | 潛在空間預測誤差，目標 `detach`〔碼〕 | 未取得（論文比較多步展開）〔次〕 | 下一步潛在向量 MSE〔碼〕 | 同 LeWM，但涵蓋 8 幀片段內全部 7 個相鄰轉移〔碼〕 |
| 其他損失 | 無（`reg_coeff: 0`）〔碼〕 | 解碼器重建＋VQ（不回傳到預測器）〔碼〕 | 未取得 | SIGReg，權重 0.09〔碼〕 | SIGReg 0.02＋local NLL 0.10＋goal NLL 0.05〔碼〕 |
| 防止表徵崩塌 | 預訓練階段：遮罩潛在預測〔摘〕搭配 EMA 目標〔次〕；後訓練編碼器凍結〔碼〕 | 編碼器凍結，不會崩塌 | 編碼器為預訓練 | **SIGReg**：把潛在向量在隨機方向上的投影分布正則化為標準高斯〔碼〕 | SIGReg＋動作似然對編碼器的梯度〔碼〕 |
| 需要的標註 | 預訓練無；後訓練需動作 | 影像＋動作（＋proprio），無獎勵 | 同左 | 影像＋動作，無獎勵 | 影像＋動作，無獎勵；**動作必須是示範品質**（Actor 以示範動作為監督） |

## 資料量與運算資源
| | V-JEPA 2-AC | DINO-WM | JEPA-WMs | LeWM | INTACT |
|---|---|---|---|---|---|
| 資料 | 網路規模影片預訓練〔摘〕；後訓練用 DROID 不到 62 小時〔次〕 | 各環境離線軌跡（PointMaze、PushT、Wall、Rope、Granular）〔碼〕；筆數未取得 | Metaworld、PushT、PointMaze、Wall、DROID、RoboCasa〔碼〕 | PushT、OGBench Cube、Reacher（DMC）、TwoRoom〔碼〕 | 與 LeWM 相同的四份資料；合計約 230 GB〔碼〕 |
| 官方訓練設定 | 4 節點 × 8 GPU、batch 8／GPU、315 epochs、bf16〔碼〕 | 單 GPU（設定檔寫 H100）、batch 32、100 epochs〔碼〕 | 未取得 | 單 GPU、batch 128、100 epochs（預設值）、lr 5e-5、bf16〔碼〕；「單 GPU 數小時」〔摘〕 | 單 GPU、batch 256、**1 epoch**、lr 5e-4、bf16-mixed〔碼〕；四任務共享編碼器版需 4 GPU、5 epochs〔碼〕 |
| GPU 型號與時數 | 未取得 | 未取得 | 未取得 | 未取得 | 未取得 |
| 推論成本 | 每步需規劃搜尋 | 每步需 CEM | 每步需規劃 | CEM 每次求解 9,000 條候選序列〔碼〕；「比基礎模型式世界模型快 48 倍」〔摘〕 | Direct 0 條候選；Guarded A 384 條；延遲 3.9–4.8 ms〔摘，硬體未註明〕 |
| RTX 5080 16 GB 是否可行 | 從零訓練不可行（預訓練規模） | 可訓練預測器，但非從零 | 同左 | 預期可行，**未驗證** | 預期可行，**未驗證** |

## 官方報告的結果
以下皆為作者自述，本專案**尚未重現任何一項**。

- **V-JEPA 2-AC**〔摘〕：Franka 實機，零樣本。Reach 100%、Grasp Cup 60%、Grasp Box 20%、Pick-and-Place Cup 80%、Box 50%；對照 Octo 為 100／10／0／10／10%。
- **LeWM**〔摘〕：約 15M 參數，四個任務與基準方法相當；逐任務成功率未取得。
- **INTACT**〔摘，`docs/RESULTS.md`〕：各任務單獨訓練 1 epoch、零搜尋 Direct：PushT 87.44、Cube 100.00、Reacher 97.33、TwoRoom 97.67，平均 95.61 ± 0.59%。同一協定下共享編碼器的 LeWM（CEM 300×30）平均 66.17%，但 README 註明 LeWM 原論文數字採不同協定，不是配對對照。
- DINO-WM、JEPA-WMs：成功率未取得。

## 優缺點與限制
| 模型 | 優點 | 缺點與限制 |
|---|---|---|
| V-JEPA 2-AC | 已在實體 Franka 手臂零樣本驗證；權重公開 | 編碼器 1B 參數、依賴網路規模預訓練，**無法從零訓練**；8 GB 邊緣裝置難以容納；每步需規劃 |
| DINO-WM | 架構單純、不會崩塌；有解碼器可視覺化 | 依賴預訓練 DINOv2，**不符從零訓練**；patch token 表徵使規劃成本高；每步 CEM |
| JEPA-WMs | 系統化比較編碼器、預測器、規劃器等設計；提供 DINO-WM 與 V-JEPA 2-AC 的對照權重 | 依賴預訓練編碼器；**程式為非商用授權**；是設計研究而非單一可部署模型 |
| LeWM | 真正端到端從零訓練；模型小；損失只有兩項、一個超參數；MIT | 仍需 CEM 搜尋才能得到動作；只在四個模擬任務驗證；無實機結果 |
| INTACT | 端到端從零訓練；零搜尋直接輸出動作，推論為毫秒級；官方稱 1 epoch 即可；可關閉 Actor 退回 CEM，方便消融；MIT、權重與設定完整 | 發表僅數月，尚無第三方重現紀錄可查；需示範品質動作資料；只有目標影像條件，無語言；只在四個模擬任務驗證；鎖定 PyTorch 2.6＋CUDA 12.4，與 RTX 50 系列不相容 |

各論文作者自述的限制章節未讀到。

## 相關文件
- [自主 JEPA 模型架構](../../01_Research/MODEL_ARCHITECTURE.md)
- [INTACT 架構與原始碼解析](intact_architecture.md)
- [JEPA 從零訓練研究工作清單](../../01_Research/jepa_research_plan.md)
