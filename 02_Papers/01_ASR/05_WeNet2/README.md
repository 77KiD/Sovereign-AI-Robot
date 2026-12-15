# WeNet 2.0: More Productive End-to-End Speech Recognition Toolkit

## 來源與版本
Zhang et al., INTERSPEECH 2022。<https://arxiv.org/abs/2203.15455>

## 核心架構
聲學特徵 → 共用 Encoder → CTC／WFST 候選搜尋 → 雙向注意力重新評分 → 最終文字。U2++ 在重新評分時同時使用由左至右與由右至左的解碼器。另支援 n-gram 語言模型（WFST 解碼）與語境偏置，可提高指定詞彙的候選分數。

## 輸入與輸出
同 WeNet。語境偏置輸入為詞彙清單檔，每行一詞。

## 優缺點及限制
| 優點 | 限制 | 部署風險 |
|---|---|---|
| 專業詞彙適應潛力 | 需管理詞彙與權重 | 外部語言模型增加 RAM |

## 官方程式與權重
- 程式：同 WeNet。Python 端以 `model.decode(..., reverse_weight, context_graph=ContextGraph(...))` 使用雙向評分與語境偏置。
- 權重：`wenetspeech`（`wenetspeech_u2pp_conformer_exp`）。
- n-gram／WFST 解碼僅 C++ runtime 提供，Python adapter 無法量測其 RAM 用量。

## 重現步驟
環境見 `14_Environments/wenet2`（與 wenet 相同套件）；adapter 見 `03_Modules/ASR/wenet2/adapter.py`。`reverse_weight=0.3`、`context_score=6.0` 為暫定值。

## 實驗證據與結論
尚未實際推論。2026-12-15 嘗試時，`wenet` 套件查詢的 ModelScope 下載清單回傳空白（`TotalCount: 0`），無法自動取得 `wenetspeech` 權重；須自 WeNet 文件所列的其他來源手動下載後以 `model_name` 指向本機目錄。
