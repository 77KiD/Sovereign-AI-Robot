# EXP-JEPA-001：INTACT-JEPA 張量維度與參數量實測（CPU、隨機輸入）

日期：2026-12-16｜對應計畫：P01「閱讀 INTACT-JEPA 動作推導方法」。對象是 INTACT 官方程式，不是本專案的自主模型。

## 目的與假設
確認依官方設定建立的 INTACT 模型：(1) 編碼器確實是隨機初始化（從零訓練）；(2) 各階段張量形狀與閱讀程式得到的理解一致；(3) 官方訓練步驟的損失計算與反向傳播可以走通；(4) 動作維度換成六維時不需改架構。
**這不是訓練，也不是評估**：輸入是隨機張量，損失數值沒有意義，不代表任何準確率。

## 模型及資料版本
- INTACT-JEPA：commit `f0907464299f29a19844fdcae835f8a47749e5d9`（2026-12-01）
- 設定：`config/train/intact_goal.yaml` ＋ `config/train/model/intact.yaml`，`frameskip` 取自 `config/train/data/pusht.yaml`
- 資料：無（`torch.randn`）；權重：無（隨機初始化，seed 0）

## 硬體與環境
雲端 Linux 容器，CPU，無 GPU。Python 3.13.18、PyTorch 2.15.0+cu132（以 CPU 執行）、stable-pretraining 0.1.7、stable-worldmodel 0.1.0（`--no-deps` 安裝，僅為了能匯入官方 `train.py`）。
**與官方鎖定環境（Python 3.10、PyTorch 2.6.0＋CUDA 12.4）不同**；未使用 `bf16-mixed`，未設定 Math SDPA。

## 參數及執行指令
```bash
git clone --depth 1 https://github.com/zju3dv/INTACT-JEPA <路徑>
python 08_Evaluation/JEPA/intact_shape_check.py <路徑> --out 09_Results/JEPA/intact_shape_check/pusht_cpu.json
python 08_Evaluation/JEPA/intact_shape_check.py <路徑> --action-dim 6 --out 09_Results/JEPA/intact_shape_check/arm6_cpu.json
```
腳本以 Hydra 建立官方模型，呼叫官方 `train.predict_adjacent_latents`、`train.construct_intents`、`train.intact_forward` 與 `JEPA.get_action`。batch 2、8 幀、224×224。

## 評估指標
張量形狀、各模組參數量、梯度是否全部存在且為有限值。

## 結果及限制
| 項目 | 原始動作 2 維（PushT） | 原始動作 6 維 |
|---|---|---|
| 動作區塊維度（× frameskip 5） | 10 | 30 |
| 總參數量 | 20,947,778 | 21,004,958 |
| Encoder／Predictor／Actor | 5,501,376／10,791,360／2,913,300 | 5,501,376／10,791,360／2,954,300 |
| `emb` | `[2, 8, 192]` | 同左 |
| Predictor 輸出 | `[2, 7, 192]` | 同左 |
| Direct 計畫 | `[2, 5, 10]` | `[2, 5, 30]` |
| 所有參數皆有梯度且有限 | 是 | 是 |
| 單步耗時（含反向傳播，CPU，batch 2） | 1.10 s | 1.01 s |

- `encoder.pretrained` 為 `false`，模型建立過程沒有下載任何權重。
- 四項損失（forward、SIGReg、local NLL、goal NLL）都算得出來並可反向傳播；完整形狀見結果 JSON 與[架構文件](../02_Papers/02_JEPA/intact_architecture.md)第 9 節。
- 六維動作只改變 Action Encoder 輸入層與 Actor 輸出層的大小。

限制：
- CPU、batch 2、隨機資料。GPU、`bf16-mixed`、batch 256 的記憶體用量與速度**未驗證**。
- 單步耗時只是 CPU 上的參考值，不能外推到 GPU。
- 沒有經過 `stable-worldmodel` 的資料載入與 `PreviousActionDataset`；`previous_action` 是隨機張量。
- PyTorch 版本與官方不同，結果只能說明模型程式在較新版本可執行，不能保證數值行為相同。
