# EXP-ASR-001　Whisper 經共同介面的首次實際推論（CPU 冒煙測試）

日期：2026-12-14｜結論效力：**僅確認流程可用與定性現象，不可作為選型依據**（語音樣本只有 1 句）。

## 目的與假設
1. 確認 Whisper adapter 經共同介面可完成載入、推論、後處理並輸出符合 Schema 的 JSON。
2. 觀察投影片所列風險「噪音時可能產生幻覺」是否出現。
3. 觀察 `hotwords`（對應 Whisper 的 `initial_prompt`）是否影響結果。

## 模型及資料版本
- 模型：openai-whisper 20250625；權重 tiny、base、small、medium、turbo（官方下載）。
- 語音：AISHELL-1 測試句 `BAC009S0724W0121`，4.28 秒，取自 WeNet 程式庫 `test/resources`。標註「廣州市房地產中介協會分析」已於 2026-12-15 對照 AISHELL-1 官方標註檔確認（此句屬官方開發集）。
- 無語音：程式產生的 3 秒全零靜音；3 秒高斯白噪音（RMS 約 −41 dBFS）。

## 硬體與環境
雲端容器，Intel Xeon 2.10 GHz、4 核心、15 GB RAM、**無 GPU**。Python 3.13.18、torch 2.15.0（CPU 執行）、numpy 2.5.5。

## 參數及執行指令
`language=zh`、`task=transcribe`、`condition_on_previous_text=False`、`fp16=False`、簡轉繁 `s2tw`、音量門檻停用。每個設定先暖機 1 次，再量 3 次取中位數。熱詞為「房地產、中介」。

## 評估指標
CER（正規化後）、延遲中位數、RTF、無語音輸入的 `status`。

## 結果及限制

### 語音樣本（1 句）
| 權重 | 無熱詞輸出 | CER | 加熱詞後 CER | 延遲 ms | RTF | 原始輸出字體 |
|---|---|---|---|---|---|---|
| tiny | 廣州市**發**地產**終結**協會分析 | 0.250 | 0 | 182 | 0.04 | 繁體 |
| base | 廣州市**佛**地產中**間**協會分析 | 0.167 | 0 | 415 | 0.10 | 繁體 |
| small | 廣州市**法**地產中介協會分析 | 0.083 | 0 | 1248 | 0.29 | 繁體 |
| medium | 廣州市房地產中介協會分析 | 0 | 0 | 約 4500 | 約 1.0 | 繁體 |
| turbo | 廣州市房地產中介協會分析 | 0 | 0 | 約 7000 | 約 1.6 | 簡體（加熱詞後為繁體） |

medium 與 turbo 的延遲在量測期間受同機其他工作干擾，僅供數量級參考。

### 無語音輸入
| 權重 | 靜音，溫度固定 0 | 靜音，官方預設溫度回退 | 白噪音，官方預設 |
|---|---|---|---|
| tiny | no_speech | no_speech | no_speech |
| base | **幻覺**：「我認為你」重複 29 次 | no_speech | no_speech |
| small | **幻覺**：「我看你很想念你」重複 14 次 | no_speech | no_speech |
| medium | **幻覺**：「我就是想要你」重複 | no_speech | no_speech |
| turbo | **幻覺**：「請不吝點贊 訂閱 轉發 打賞支持明鏡與點點欄目」 | **幻覺**（同左） | **幻覺**（無意義文字） |

### 發現
1. **流程可用**：五種權重的所有輸出皆通過 `asr_result` Schema 驗證。
2. **幻覺已重現，且與解碼設定有關**。adapter 初版固定 `temperature=0`，使 base、small、medium 在靜音時輸出重複文字（`compression_ratio` 8 至 13，`no_speech_prob` 0.76 至 0.85）。改回官方預設的溫度回退後消失。adapter 已修正。
3. **turbo 的幻覺無法由 Whisper 自身指標攔截**：靜音時 `no_speech_prob=0.00`、`avg_logprob=−0.10`，與正常語音無法區分。須在模型之前擋下。
4. 因第 3 點，共同介面新增**音量門檻**（`min_rms_dbfs`，`system.yaml` 暫定 −60 dBFS）：低於門檻直接回傳 `no_speech`。此門檻可擋下數位靜音，**擋不住白噪音**；工廠環境仍需 VAD。
5. **熱詞提示有效但會改變輸出格式**：加入 `initial_prompt` 後，tiny、base、small 的錯字全部修正；但 tiny、base 的輸出多了空白或頓號（CER 正規化後不受影響）。只有 1 句，不能推論到一般情況。
6. **簡繁輸出不固定**：同一句，turbo 輸出簡體，其餘輸出繁體；共同介面的簡轉繁因此是必要步驟。

### 限制
- 語音樣本僅 1 句朗讀語料，非手臂指令，無噪音。CER 數值無統計意義。
- CPU 環境；GPU 與 Jetson 上的延遲、記憶體用量尚未量測。
- 未量測記憶體用量。

### 後續
- 錄製 `05_Datasets/ASR_Commands` 後以 `evaluate_asr.py` 重新評估。
- 評估 VAD（例：Silero VAD）作為所有方法共用的前級。
- 在 GPU 主機上重跑，記錄 `14_Environments/check_env.py` 的輸出。
