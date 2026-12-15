# EXP-ASR-003　SenseVoice-Small 經共同介面的首次實際推論（CPU 冒煙測試）

日期：2026-12-15｜結論效力：**僅確認流程可用與定性現象，不可作為選型依據**（語音樣本只有 1 句）。

## 目的與假設
確認 SenseVoice adapter（FunASR `AutoModel`）經共同介面可完成推論，並觀察無語音輸入的行為。

## 模型及資料版本
- 模型：`iic/SenseVoiceSmall`，自 ModelScope 下載，`model.pt` 936 MB。授權待確認。
- 語音與無語音樣本同 EXP-ASR-001。

## 硬體與環境
同 EXP-ASR-001（4 核心 CPU、無 GPU）。Python 3.11.18、funasr 1.4.29、torch 2.15.0、torchaudio 2.11.1。環境檢查輸出：`14_Environments/sensevoice/verified_linux_cpu.json`。

## 參數及執行指令
`language=zh`、`use_itn=False`、不掛 VAD、簡轉繁 `s2tw`、音量門檻停用。暖機 1 次後量 3 次取中位數。

## 評估指標
CER、延遲中位數、無語音輸入的 `status`。

## 結果及限制
| 輸入 | 原始輸出 | 共同介面輸出 | status |
|---|---|---|---|
| 語音 1 句 | `<\|zh\|><\|NEUTRAL\|><\|Speech\|><\|woitn\|>广州市房地产中介协会分析` | 廣州市房地產中介協會分析 | success，CER 0 |
| 3 秒靜音 | `<\|zh\|><\|NEUTRAL\|><\|Speech\|><\|woitn\|>我` | 我 | success（誤判） |
| 3 秒白噪音 | 同上 | 我 | success（誤判） |

延遲中位數 182 ms（RTF 約 0.04），模型載入 11.7 秒。

### 發現
1. **流程可用**：輸出通過 Schema 驗證；標記正確移除並保存於 `extras.tags`，簡體正確轉為繁體。
2. **靜音與噪音皆誤判為語音**：兩者都輸出「我」，且事件標記為 `Speech`，無法靠標記分辨。指定 `language=zh` 時模型不會自行輸出 `nospeech` 標記。音量門檻可擋靜音，擋不住噪音。
3. 至此 Whisper turbo、Zipformer、SenseVoice 三者都在無語音輸入時輸出文字，**共用 VAD 前級應列為必要項目**，而非選配。
4. 延遲與 Whisper tiny 同級，此句辨識結果與 Whisper medium 相同（1 句，僅供參考）。

### 限制
同 EXP-ASR-001：樣本 1 句、CPU、未量測記憶體。
