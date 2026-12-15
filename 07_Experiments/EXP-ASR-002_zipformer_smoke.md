# EXP-ASR-002　Zipformer 經共同介面的首次實際推論（CPU 冒煙測試）

日期：2026-12-14｜結論效力：**僅確認流程可用與定性現象，不可作為選型依據**（語音樣本只有 1 句）。

## 目的與假設
確認 Zipformer adapter（sherpa-onnx）經共同介面可完成推論；觀察量化、解碼方式與熱詞的影響。

## 模型及資料版本
- 模型：`sherpa-onnx-zipformer-multi-zh-hans-2023-9-2`（k2-fsa/sherpa-onnx GitHub Releases `asr-models`），由 icefall `multi-zh-hans` Zipformer Transducer 轉出；簡體、BPE 詞元。fp32 編碼器 260 MB，int8 編碼器 69 MB。**此權重為測試用，尚未確認授權與是否為最終候選。**
- 語音與無語音樣本同 EXP-ASR-001。

## 硬體與環境
同 EXP-ASR-001（4 核心 CPU、無 GPU）。Python 3.11.18、sherpa-onnx 2.0.4、numpy 2.4.6。環境檢查輸出：`14_Environments/zipformer/verified_linux_cpu.json`。

## 參數及執行指令
`num_threads=4`、簡轉繁 `s2tw`、音量門檻停用。暖機 1 次後量 3 次取中位數。

## 評估指標
CER、延遲中位數、無語音輸入的 `status`。

## 結果及限制
| 權重 | 解碼 | 輸出 | CER | 延遲 ms |
|---|---|---|---|---|
| fp32 | greedy_search | 廣州市房地產中介會分析（漏「協」） | 0.083 | 216 |
| fp32 | modified_beam_search | 廣州市房地產中介協會分析 | 0 | 283（含熱詞） |
| int8 | greedy_search | 廣州市房地產中介**匯**（後半截斷） | 0.333 | 127 |
| int8 | modified_beam_search | 廣州市房地產中介協會分析 | 0 | 174（含熱詞） |

無語音：靜音輸出「嗯」（`status: success`，屬誤判）；白噪音為 `no_speech`。

### 發現
1. **流程可用**：輸出通過 Schema 驗證；adapter 的熱詞格式（字元以空白分隔）可被 BPE 模型接受。
2. **此句的改善來自 beam search，不是熱詞**：不加熱詞、僅改用 `modified_beam_search` 即可得到正確結果。熱詞本身的效果需以含領域詞彙的語音另行測試。
3. **int8 量化搭配 greedy 解碼出現截斷**，改用 beam search 後正常。Jetson 若採 int8，解碼方式須一併評估。
4. **靜音誤判**：全零靜音輸出「嗯」。`min_rms_dbfs` 門檻可擋下此情況。
5. 延遲約為 Whisper small 的六分之一（同機 CPU，1 句，僅供數量級參考）。

### 限制
同 EXP-ASR-001：樣本 1 句、CPU、未量測記憶體。
