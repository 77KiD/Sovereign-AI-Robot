# EXP-ASR-004 預訓練模型在公開測試集上的比較（階段一，CPU）

## 目的與假設
以共同介面在 A 層公開測試集上比較預訓練模型，取得階段一選型的第一批數據。不使用熱詞、不微調。

## 模型及資料版本
| 執行名稱 | adapter | 權重 | 解碼 |
|---|---|---|---|
| `whisper_tiny/base/small/medium` | whisper | openai-whisper 20250625 官方權重 | 預設（beam 未開，溫度回退） |
| `sensevoice_small` | sensevoice | ModelScope `iic/SenseVoiceSmall` | CTC，`use_itn=False` |
| `zipformer_greedy` | zipformer | `sherpa-onnx-zipformer-multi-zh-hans-2023-9-2`（fp32） | greedy_search |
| `zipformer_beam` | zipformer | 同上 | modified_beam_search |

資料：`05_Datasets/ASR_Public/fleurs_cmn_test`（945 句）、`05_Datasets/ASR_Public/aishell1_test500`（500 句，種子 0）。

未納入：WeNet、WeNet 2.0（權重未取得）；Whisper turbo 在 AISHELL-1 的執行因背景工作時限被中止，無結果；Whisper medium 未跑 FLEURS。

## 硬體與環境
雲端容器，4 核心 x86_64 CPU、無 GPU、Linux。各執行的套件版本與 Git commit 記錄於對應的 `summary.json`。

## 參數及執行指令
```bash
python evaluate_asr.py <manifest> --model whisper --model-name small --out 09_Results/ASR/<資料集>/whisper_small
python evaluate_asr.py <manifest> --model sensevoice --out 09_Results/ASR/<資料集>/sensevoice_small
python evaluate_asr.py <manifest> --model zipformer --model-name <權重資料夾> \
  --option encoder=encoder-epoch-20-avg-1.onnx --option decoder=decoder-epoch-20-avg-1.onnx \
  --option joiner=joiner-epoch-20-avg-1.onnx --option num_threads=4 \
  [--option decoding_method=modified_beam_search] --out 09_Results/ASR/<資料集>/zipformer_greedy
python 08_Evaluation/ASR/compare.py 09_Results/ASR/fleurs_cmn_test 09_Results/ASR/aishell1_test500
```
其餘參數沿用 `04_Shared/Config/system.yaml`（`language: zh`、`chinese_variant: s2tw`、`min_rms_dbfs: -60`、暖機 1 次）。

## 評估指標
CER（NFKC、轉小寫、去標點與空白後計算）、整句正確率、延遲中位數與 P95、RTF、峰值記憶體、載入時間。「純中文句」指標註不含英文字母與阿拉伯數字的句子。

## 結果及限制
### fleurs_cmn_test

945 句；其中純中文 654 句、標註含英數 291 句。依 CER 由低至高排列。

| 執行 | CER | 純中文句 CER | 含英數句 CER | 替換 | 刪除 | 插入 | 整句正確率 | 延遲中位數 ms | 延遲 P95 ms | RTF | 峰值記憶體 MB | 載入 s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sensevoice_small | 10.21% | 3.26% | 21.71% | 4.79% | 4.45% | 0.98% | 33.23% | 391 | 684 | 0.035 | 2662 | 18.4 |
| zipformer_beam | 10.57% | 3.54% | 22.19% | 4.61% | 5.05% | 0.90% | 32.38% | 392 | 677 | 0.035 | 851 | 1.1 |
| zipformer_greedy | 10.71% | 3.67% | 22.34% | 4.73% | 5.13% | 0.84% | 31.53% | 277 | 441 | 0.025 | 850 | 1.1 |
| whisper_small | 12.90% | 8.51% | 20.17% | 7.74% | 4.43% | 0.73% | 14.18% | 2000 | 3127 | 0.182 | 1978 | 5.4 |
| whisper_base | 20.65% | 16.56% | 27.43% | 14.90% | 4.73% | 1.03% | 3.92% | 670 | 1097 | 0.063 | 1015 | 2.7 |
| whisper_tiny | 28.28% | 24.24% | 34.96% | 21.57% | 5.42% | 1.29% | 0.63% | 404 | 763 | 0.037 | 843 | 3.3 |

### aishell1_test500

500 句；其中純中文 499 句、標註含英數 1 句。依 CER 由低至高排列。

| 執行 | CER | 純中文句 CER | 含英數句 CER | 替換 | 刪除 | 插入 | 整句正確率 | 延遲中位數 ms | 延遲 P95 ms | RTF | 峰值記憶體 MB | 載入 s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| zipformer_beam | 2.92% | 2.92% | 4.17% | 1.81% | 1.05% | 0.07% | 71.40% | 189 | 277 | 0.040 | 523 | 1.0 |
| sensevoice_small | 3.07% | 3.08% | 0.00% | 2.91% | 0.10% | 0.07% | 72.20% | 192 | 257 | 0.040 | 2658 | 11.2 |
| zipformer_greedy | 3.09% | 3.08% | 4.17% | 1.87% | 1.16% | 0.06% | 70.00% | 145 | 211 | 0.031 | 524 | 1.1 |
| whisper_medium | 9.24% | 9.14% | 37.50% | 8.04% | 0.85% | 0.34% | 49.60% | 3839 | 4630 | 0.815 | 4969 | 14.9 |
| whisper_small | 12.27% | 12.17% | 41.67% | 11.17% | 0.81% | 0.29% | 38.00% | 1174 | 1447 | 0.250 | 1978 | 3.6 |
| whisper_base | 20.21% | 20.12% | 45.83% | 18.87% | 0.92% | 0.41% | 18.20% | 410 | 531 | 0.087 | 1008 | 2.0 |
| whisper_tiny | 27.94% | 27.80% | 70.83% | 26.00% | 0.98% | 0.96% | 9.40% | 188 | 245 | 0.041 | 841 | 1.7 |


### 觀察
1. **SenseVoice-Small 與 Zipformer 準確率相當**：純中文句 CER 在 FLEURS 為 3.3%–3.7%，在 AISHELL-1 為 2.9%–3.1%，彼此差距小於 0.5 個百分點，兩份資料的排名還互換，不足以分出高下。
2. **兩者的差別在記憶體**：Zipformer 峰值約 0.5–0.85 GB，SenseVoice 約 2.7 GB（PyTorch＋funasr 執行環境；改用 ONNX 匯出後可能下降，未測）。
3. **Whisper 在相同延遲下準確率明顯較低**：medium 的 CER 9.2% 仍是前兩者的三倍，CPU 上 RTF 0.82。
4. **Whisper 的錯誤有一部分是數字寫法**：AISHELL-1 上 medium 的 505 個替換中，約 120 個是「二→2」這類中文數字被寫成阿拉伯數字（約 1.6 個百分點的 CER）。扣除後 Whisper 仍落後。手臂指令含數量與距離，B 層測試集須先定義數字的標註寫法與正規化規則。
5. **Zipformer 的 beam search 效益小**：CER 改善 0.1–0.2 個百分點，延遲增加約 30%–40%。
6. **FLEURS 的整體 CER 不適合直接比較**：291 句標註含英數，各模型在這些句子的 CER 都超過 20%，主要是寫法不一致。

### 限制
- 延遲、RTF、記憶體皆為 4 核心 CPU 的數字，不代表 RTX 5080 或 Jetson Orin Nano；Whisper 在 GPU 上的相對位置可能改變。
- 峰值記憶體為行程 RSS，含 Python 與框架本身，各 adapter 的執行環境不同（PyTorch 對 ONNX Runtime）。
- AISHELL-1 的訓練集可能在候選模型的訓練資料內（Zipformer multi-zh-hans 確定包含），分數偏樂觀。
- 兩份資料皆為朗讀、大陸口音、非指令內容；選型最終須以 B 層自錄指令與 C 層負樣本為準。
- Zipformer 權重為測試用，授權與是否為最終候選未確認。
- 每個設定只跑一次，未估計變異。
- 本實驗無負樣本，未量測誤觸發率（冒煙測試中三種模型對靜音或雜訊皆有輸出文字的情形，見 EXP-ASR-001 至 003）。

### 待在實驗主機（RTX 5080）補做
Whisper medium／turbo／large-v3 的兩份資料、所有模型的 GPU 延遲與顯示記憶體、WeNet 與 WeNet 2.0。
