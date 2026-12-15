# WeNet: Production Oriented Streaming and Non-Streaming End-to-End Speech Recognition Toolkit

## 來源與版本
Yao et al., INTERSPEECH 2021。<https://arxiv.org/abs/2102.01547>

## 核心架構
聲學特徵 → 共用 Encoder → CTC 候選搜尋 → Attention 重新評分 → 最終文字。U2 以動態區塊注意力讓同一模型支援串流與非串流。第一階段 CTC prefix beam search 產生 N-best，第二階段 Attention Decoder 重新評分。

## 輸入與輸出
- 輸入：WAV 路徑，內部轉 fbank。
- 輸出：`DecodeResult(tokens, confidence, times)`，經 tokenizer 還原文字。

## 優缺點及限制
| 優點 | 限制 | 部署風險 |
|---|---|---|
| 原生串流；模式統一 | 重評增加等待時間 | 須管理分塊與 final |

## 官方程式與權重
- 程式：<https://github.com/wenet-e2e/wenet>，Apache-2.0。與 WeNet 2.0 共用同一程式庫。
- 權重：官方中文預訓練模型皆為 U2++。**本研究以 `wenetspeech` U2++ 權重關閉反向評分（`reverse_weight=0`）近似 U2**（2026-12-14 決策）；報告須註明此差異。權重授權依訓練資料集而定。
- 原生串流僅 C++ runtime 提供。

## 重現步驟
環境見 `14_Environments/wenet`；adapter 見 `03_Modules/ASR/wenet/adapter.py`。

## 實驗證據與結論
尚未實際推論。2026-12-15 嘗試時，`wenet` 套件查詢的 ModelScope 下載清單回傳空白（`TotalCount: 0`），無法自動取得 `wenetspeech` 權重；須自 WeNet 文件所列的其他來源手動下載後以 `model_name` 指向本機目錄。
