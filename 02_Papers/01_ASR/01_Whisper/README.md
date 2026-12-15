# Robust Speech Recognition via Large-Scale Weak Supervision（Whisper）

## 來源與版本
Radford et al., ICML 2023。<https://proceedings.mlr.press/v202/radford23a.html>

## 核心架構
語音 → Log-Mel 特徵 → Transformer 編碼器 → 自回歸解碼器 → 文字 Token。以約 68 萬小時語音與文字配對資料做弱監督訓練。解碼器依已輸出的 Token 逐步預測下一個，直到結束符號。

## 輸入與輸出
- 輸入：16 kHz 波形，內部切成 30 秒視窗並轉 Log-Mel。
- 輸出：`dict(text, segments, language)`；每個 segment 附 `avg_logprob`、`no_speech_prob`、`compression_ratio`。
- 中文輸出的簡繁不固定：實測 tiny 至 medium 輸出繁體，turbo 輸出簡體（EXP-ASR-001）。

## 優缺點及限制
| 優點 | 限制 | 部署風險 |
|---|---|---|
| 多語言泛化；工具成熟 | 逐步解碼增加延遲 | 靜音或噪音時產生幻覺文字 |

幻覺已實測重現，見 EXP-ASR-001。

## 官方程式與權重
- 程式：<https://github.com/openai/whisper>，MIT。套件 `openai-whisper`。
- 權重：`whisper.load_model()` 自 `openaipublic.azureedge.net` 下載，快取於 `~/.cache/whisper`。

## 重現步驟
環境見 `14_Environments/whisper`；adapter 見 `03_Modules/ASR/whisper/adapter.py`。
```powershell
python run_asr.py --model whisper --model-name small sample.wav
```

## 實驗證據與結論
[EXP-ASR-001](../../../07_Experiments/EXP-ASR-001_whisper_baseline.md)：CPU 冒煙測試，共同介面流程可用。尚未以共用測試集評估。
