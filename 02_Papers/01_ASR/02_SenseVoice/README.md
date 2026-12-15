# FunAudioLLM: Voice Understanding and Generation Foundation Models（SenseVoice-Small）

## 來源與版本
An et al., arXiv 2024（預印本）。<https://arxiv.org/abs/2407.04051>

## 核心架構
語音 → 聲學特徵 → Encoder → CTC 解碼 → 文字與標記。非自回歸：Encoder 同時建立各時間位置的特徵，CTC 平行預測各位置的符號，再合併連續重複符號並移除空白符號。另輸出語言、情緒與音訊事件標記。

## 輸入與輸出
- 輸入：音訊檔路徑或波形；官方說明單次輸入上限 30 秒。
- 輸出：`[{"key", "text"}]`，`text` 開頭帶 `<|語言|><|情緒|><|事件|><|itn|>` 標記。
- 共同介面移除標記後輸出，標記保留於 `extras.tags`。

## 優缺點及限制
| 優點 | 限制 | 部署風險 |
|---|---|---|
| 支援華語；短句低延遲 | CTC 語言建模有限 | 非原生串流 |

官方 API 無領域詞彙加權。

## 官方程式與權重
- 程式：<https://github.com/QwenAudio/SenseVoice>（與 FunAudioLLM/SenseVoice 內容相同），MIT。經 `funasr` 套件的 `AutoModel` 呼叫。
- 權重：`iic/SenseVoiceSmall`，自 ModelScope 下載；授權待確認。

## 重現步驟
環境見 `14_Environments/sensevoice`；adapter 見 `03_Modules/ASR/sensevoice/adapter.py`。短句不掛 VAD、`use_itn=False`。

## 實驗證據與結論
[EXP-ASR-003](../../../07_Experiments/EXP-ASR-003_sensevoice_smoke.md)：CPU 冒煙測試，流程可用；靜音與白噪音皆被誤判為語音。
