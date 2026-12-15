# Zipformer: A Faster and Better Encoder for Automatic Speech Recognition

## 來源與版本
Yao et al., ICLR 2024。<https://arxiv.org/abs/2310.11230>

## 核心架構
聲學特徵 → 高時間解析度 → 降採樣 → 升採樣與整合 → 解碼器。U-Net 式架構在中間層降低時間解析度以減少運算；重用注意力權重；使用 BiasNorm 與 Swoosh。Zipformer 只是編碼器，文字由 Transducer 解碼器產生。

## 輸入與輸出
- 輸入：16 kHz 波形，內部轉 80 維 fbank。
- 輸出（sherpa-onnx）：`stream.result.text`、`tokens`、`timestamps`。

## 優缺點及限制
| 優點 | 限制 | 部署風險 |
|---|---|---|
| 運算效率導向 | 僅為編碼器架構 | 需整合解碼器等元件 |

## 官方程式與權重
- 訓練程式：<https://github.com/k2-fsa/icefall>，Apache-2.0。icefall 是訓練 recipe，README 指定以 sherpa 系列部署。
- 推論：`sherpa-onnx`，`OfflineRecognizer.from_transducer(encoder, decoder, joiner, tokens)`；支援熱詞（需 `modified_beam_search`）。
- 權重：中文 Zipformer Transducer 的 ONNX 模型**尚未選定**；須確認訓練資料、簡繁、授權與大小。

## 重現步驟
環境見 `14_Environments/zipformer`；adapter 見 `03_Modules/ASR/zipformer/adapter.py`，`model_name` 指向模型目錄。

## 實驗證據與結論
[EXP-ASR-002](../../../07_Experiments/EXP-ASR-002_zipformer_smoke.md)：CPU 冒煙測試，流程可用；int8 搭配 greedy 解碼出現截斷。
