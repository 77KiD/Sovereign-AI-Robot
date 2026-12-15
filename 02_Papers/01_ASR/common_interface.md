# ASR 共同介面研究筆記

日期：2026-12-14｜狀態：Whisper 與 Zipformer 已經共同介面實際推論（CPU，見 EXP-ASR-001、EXP-ASR-002）；SenseVoice 亦已推論（EXP-ASR-003）；WeNet、WeNet 2.0 的 adapter 已寫成但**尚未實際推論**（權重下載失敗）。

## 1. 為什麼先做共同介面
五篇論文的解碼方式不同（自回歸、CTC、Transducer、CTC＋重新評分），官方程式的輸入、輸出也不同。若各自量測，前處理、計時範圍、簡繁與標點處理的差異會混進 CER 與 RTF。共同介面把這些步驟固定下來，使比較只反映模型本身。

## 2. 介面設計
程式：`04_Shared/Interfaces/asr_interface.py`；輸出格式：`04_Shared/Schemas/asr_result.schema.json`（v1.1）。

```
WAV ─ validate_wav ─┬─ 音量門檻 ─ _infer()（各 adapter）─ strip_tags ─ 簡轉繁 ─ 結果 dict
                    └──────────────── latency_ms 計時範圍 ────────────────┘
```

| 由共同層負責 | 由 adapter 負責 |
|---|---|
| 檢查 WAV 為 16 kHz、單聲道、PCM16 | 載入模型（`_load`） |
| 計時、音訊長度、RTF | 呼叫官方 API，回傳原始文字（`_infer`） |
| 音量門檻：低於 `min_rms_dbfs` 直接回傳 `no_speech` | |
| 移除 `<\|…\|>` 標記、簡轉繁（OpenCC `s2tw`） | 把共用設定轉成該模型的參數 |
| 例外轉成 `status: error`，不中斷下游 | 釋放資源（`_release`） |

輸出欄位：

| 欄位 | 說明 |
|---|---|
| `request_id`、`model`、`schema_version` | 追蹤用 |
| `status` | `success`／`no_speech`／`error` |
| `text` | 後處理後文字，交給語意解析；非 `success` 時為空字串 |
| `is_final` | 整段辨識固定 `true`；串流暫時結果為 `false`，下游只用 `true` |
| `raw_text` | 模型原始輸出，除錯與重新後處理用 |
| `latency_ms`、`audio_duration_s`、`rtf` | 不含模型載入；載入時間另存於 adapter 的 `load_time_ms` |
| `language`、`segments`、`error`、`extras` | 選填；`extras` 為模型專屬資訊，下游不得依賴 |

設計取捨：
- `transcribe()` 不拋例外。語意解析只需判斷 `status`，手臂流程不會因 ASR 失敗而中斷。
- 音量門檻來自實測：Whisper turbo 與 Zipformer 對全零靜音會輸出文字，且模型自身指標無法分辨（EXP-ASR-001、002）。門檻擋不住噪音，工廠環境仍需 VAD。
- 第一階段只評估整段辨識。`StreamingASRInterface` 已定義但未實作，選型後再決定是否需要。
- 領域詞彙以 `ASRConfig.hotwords` 統一輸入，各方法的實際作用不同（見下表），記錄於 `capabilities.hotwords`。

## 3. 五種方法對應共同介面
以下 API 皆於 2026-12-14 對照官方程式庫原始碼確認。

| 方法 | adapter 呼叫的官方 API | 原始輸出 | 領域詞彙 | adapter 內的處理 |
|---|---|---|---|---|
| Whisper | `whisper.load_model()`、`model.transcribe(波形, language, initial_prompt…)` | `dict(text, segments, language)` | `initial_prompt`，僅軟性提示 | 直接傳波形，免 ffmpeg；溫度用官方預設回退、不延續前文 |
| SenseVoice-Small | `funasr.AutoModel().generate(input, cache={}, language, use_itn)` | `[{"key","text"}]`，文字帶語言、情緒、事件標記 | 無 | 不掛 VAD、`use_itn=False`；標記存入 `extras.tags` |
| Zipformer | `sherpa_onnx.OfflineRecognizer.from_transducer(encoder, decoder, joiner, tokens…)` | `stream.result.text／tokens／timestamps` | `create_stream(hotwords=…)`，需 `modified_beam_search` | 熱詞轉成「字 字/字 字」格式 |
| WeNet | `wenet.load_model()`、`model.decode(['attention_rescoring'], …)` | `DecodeResult(tokens, confidence, times)` | 不使用 | 固定 `reverse_weight=0` |
| WeNet 2.0 | 同上，加 `reverse_weight`、`context_graph=ContextGraph(…)` | 同上 | `ContextGraph`，CTC 搜尋階段加分 | `reverse_weight=0.3`（暫定） |

## 4. 對照原始碼時的發現
1. **SenseVoice 程式庫位置**：`QwenAudio/SenseVoice` 與 `FunAudioLLM/SenseVoice` 的 README 內容相同，文中連結均指向 QwenAudio；判斷為同一程式庫改名，授權 MIT。
2. **icefall 不是推論套件**：icefall 是訓練 recipe，其 README 指定以 sherpa／sherpa-onnx 部署。Zipformer adapter 因此採 sherpa-onnx；Jetson 部署也走同一路徑。
3. **WeNet 與 WeNet 2.0 共用一個程式庫**，且內建中文權重 `wenetspeech` 是 U2++（`wenetspeech_u2pp_conformer_exp`）。官方預訓練清單中的中文模型皆為 U2++。目前 WeNet adapter 以 U2++ 權重關閉反向評分來近似 U2，**並非 2021 論文的原始 U2 權重**。
4. **WeNet Python API 文件不一致**：README 寫 `result.text`，`docs/python_package.md` 寫 `result['text']`；原始碼回傳 `DecodeResult` 物件，以前者為準。內建的 `model.transcribe()` 無法傳入語境偏置，所以 adapter 直接呼叫 `model.decode()`。
5. **WeNet 的 n-gram／WFST 與原生串流只在 C++ runtime**，Python 套件不提供。投影片所列「外部語言模型增加 RAM」的風險，須另建 runtime 才能量測。
6. **Whisper 的 `load_audio()` 依賴 ffmpeg**；`transcribe()` 可直接接受波形，adapter 以標準函式庫讀 WAV 避開此相依。
7. **資料夾與套件同名**：`03_Modules/ASR/whisper`、`wenet` 與官方套件同名。執行檔若放在 `03_Modules/ASR` 內會匯入錯誤的模組，因此 `run_asr.py` 放在專案根目錄。

## 5. 待決事項
| 項目 | 說明 |
|---|---|
| WeNet（2021）基準 | 已決定：以 U2++ 關閉反向評分近似，報告須註明 |
| Zipformer 中文權重 | 冒煙測試暫用 `sherpa-onnx-zipformer-multi-zh-hans-2023-9-2`；正式候選、授權、fp32 或 int8 待定 |
| Zipformer 解碼方式 | greedy 在 int8 出現截斷；是否統一採 `modified_beam_search` 待定 |
| VAD 前級 | Whisper turbo、Zipformer、SenseVoice 在無語音輸入時皆輸出文字，音量門檻擋不住噪音；建議列為必要，採用哪種 VAD 待定 |
| 熱詞的簡繁 | 權重多以簡體訓練；熱詞可能須以簡體輸入才會生效，待實測 |
| 數字寫法 | 測試集標註一律用國字（見 `05_Datasets/ASR_Commands`）；模型輸出阿拉伯數字時仍算錯，是否在評估前正規化待定 |
| 簡轉繁設定 | 暫用 `s2tw`（逐字）；`s2twp` 會改寫詞彙，可能影響 CER |
| WeNet 解碼參數 | `ctc_weight=0.5`、`reverse_weight=0.3`、`beam_size=10` 為暫定值，須對照權重所附設定 |
| 暖機 | GPU 首次推論較慢；RTF 量測前須先暖機，次數待定 |
| 各權重授權 | 程式授權：Whisper、SenseVoice 為 MIT，WeNet、icefall 為 Apache-2.0；WeNet 權重授權依訓練資料集而定 |

## 6. 使用方式
先依 `14_Environments/README.md` 建立模型環境並啟用。
```powershell
python -m pytest                                    # 介面與工具測試
python main.py                                      # 檢查 system.yaml
python run_asr.py sample.wav                        # 依 system.yaml 的 asr 設定辨識
python run_asr.py --model whisper --model-name tiny --hotwords 齒輪 夾爪 sample.wav
python 04_Shared/Utils/audio_utils.py 原始.wav 轉換後.wav
python 04_Shared/Utils/json_validator.py asr_result 結果.json
python evaluate_asr.py 05_Datasets/ASR_Commands/manifest.jsonl --model whisper
```
