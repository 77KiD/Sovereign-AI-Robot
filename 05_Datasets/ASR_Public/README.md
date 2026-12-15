# ASR 公開測試集（三層架構的 A 層：通用語音）

音訊存於各資料夾的 `raw/`，不提交 Git；清單 `manifest.jsonl` 提交 Git。依下列步驟可由原始資料重建完全相同的測試集。

| 資料夾 | 來源 | 句數 | 時數 | 授權 | 狀態 |
|---|---|---|---|---|---|
| `fleurs_cmn_test` | FLEURS `cmn_hans_cn` 官方測試集（全部） | 945 | 3.07 小時 | CC BY 4.0 | 已建立 |
| `aishell1_test500` | AISHELL-1 官方測試集，亂數種子 0 抽 500 句 | 500（20 位語者） | 0.69 小時 | Apache 2.0 | 已建立 |
| Common Voice zh-TW | 官方測試集抽樣 | 500（暫定） | — | CC0 | 未開始：需帳號下載 |

## 重建步驟
```bash
# FLEURS（2.5 GB）
curl -LO https://storage.googleapis.com/xtreme_translations/FLEURS102/cmn_hans_cn.tar.gz
tar xzf cmn_hans_cn.tar.gz
python 08_Evaluation/ASR/prepare_public.py fleurs cmn_hans_cn 05_Datasets/ASR_Public/fleurs_cmn_test

# AISHELL-1（15 GB，https://www.openslr.org/33/）
tar xzf data_aishell.tgz
python 08_Evaluation/ASR/prepare_public.py aishell1 data_aishell 05_Datasets/ASR_Public/aishell1_test500 --limit 500
```

## 處理方式
- 音訊轉成 16 kHz 單聲道 PCM16（FLEURS 原為 32-bit 浮點 WAV）。
- `text` 為 OpenCC `s2tw` 轉換後的繁體標註，`text_original` 為來源標註。
- FLEURS 採來源的正規化標註欄（已去標點、英文轉小寫），並移除中文字之間的空白。

## 已知限制
- 兩者皆為朗讀語料、大陸口音、簡體標註；內容為新聞與百科句子，與手臂指令差異大。
- FLEURS 標註含英文人名與阿拉伯數字，模型若輸出不同寫法會計入 CER。
- FLEURS 同一句由多位語者錄製，945 筆並非 945 個不同句子。
- AISHELL-1：候選模型可能以其訓練集訓練，分數偏樂觀。
