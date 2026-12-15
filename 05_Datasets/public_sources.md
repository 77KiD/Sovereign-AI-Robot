# 公開語音資料庫調查（中文優先）

日期：2026-12-15｜方法：網路搜尋與官方頁面摘要。**授權與時數以各官方頁面為準；標示「待確認」者尚未在官方頁面核對。尚未下載任何資料。**

## 1. 結論
沒有找到可直接使用的「中文機械手臂語音指令」公開資料集。建議測試集分三層：

| 層 | 內容 | 來源 | 用途 |
|---|---|---|---|
| A 通用語音 | 台灣華語與普通話朗讀句 | Common Voice zh-TW、AISHELL-1 測試集 | 取得有統計意義的 CER、RTF；可與論文數字對照 |
| B 領域指令 | 手臂指令 36 句 | 自行錄音（`ASR_Commands`） | 領域詞彙、短指令、關鍵詞命中率 |
| C 無語音與噪音 | 靜音、環境噪音、加噪語音 | DEMAND、MUSAN、工廠噪音 | 幻覺與誤判率、噪音下的 CER |

A 層可立即進行，不必等錄音；B 層仍須自行錄製。

## 2. 中文語音（可作 A 層）
| 資料集 | 內容 | 規模 | 授權 | 評估 |
|---|---|---|---|---|
| **Common Voice zh-TW**（Mozilla） | 台灣華語朗讀，繁體標註，群眾錄音 | v24：131 小時，其中 79 小時已驗證，2304 位語者 | CC0-1.0 | **首選**。口音與繁體標註最符合本研究；錄音品質不一，接近實際麥克風條件。下載需 Mozilla Data Collective 帳號 |
| **AISHELL-1**（OpenSLR 33） | 普通話朗讀，簡體標註 | 約 170 小時，400 位語者；官方劃分訓練、開發、測試集 | Apache 2.0 | **建議**。中文 ASR 最常用的基準，五篇論文多有其數字。大陸口音；候選模型多以它訓練，分數會偏樂觀 |
| FLEURS `cmn_hans_cn`（Google） | 普通話朗讀，簡體 | 測試集 945 句 | CC BY 4.0 | 可用。句數少、下載快；各模型較不可能以它訓練 |
| WenetSpeech 測試集 | 網路影音（TEST_NET 23 小時）、會議（TEST_MEETING 15 小時） | 總計 1 萬小時以上 | CC BY 4.0，限非商業 | 暫不採用。內容離指令情境遠；WeNet 與 Zipformer 候選權重以它訓練 |
| THCHS-30（OpenSLR 18） | 普通話朗讀 | 約 30 小時，50 位語者 | 學術免費，條款待確認 | 備用。句子為新聞文體，較舊 |
| ST-CMDS（OpenSLR 38） | 網路聊天與智慧裝置語音指令 | 102,600 句，855 位語者 | CC BY-NC-ND 4.0 | 內容最接近指令，但授權禁止衍生作品，加噪混音可能違反，**使用前須確認** |
| MAGICDATA（OpenSLR 68） | 普通話朗讀 | 約 755 小時，1080 位語者 | CC BY-NC-ND 4.0 | 暫不採用，理由同上 |
| Primewords（OpenSLR 47） | 普通話朗讀 | 296 位語者，時數待確認 | 學術免費，條款待確認 | 備用 |
| KeSpeech | 普通話與八種方言口音 | 待確認 | 自訂授權，限非商業 | 備用；若需測口音穩健性再評估 |
| Formosa Speech in the Wild（NER-Trs-Vol1～4） | 台灣華語廣播，自然語流 | 610 小時 | 限非商業研究與教育；須向國立臺北科技大學申請 | 備用。台灣口音量最大，但需申請，且為廣播內容 |
| TCC-300（ACLCLP） | 台灣華語朗讀 | 待確認 | 待確認，經計算語言學學會取得 | 備用 |

## 3. 指令類資料
| 資料集 | 內容 | 授權 | 評估 |
|---|---|---|---|
| SynTTS-Commands | TTS 合成的指令詞，中文 25 類、英文 23 類 | 待確認（GitHub） | 合成語音且為關鍵詞分類，不適合作 ASR 測試集 |
| Google Speech Commands | 英文單詞 | CC BY 4.0 | 非中文；其錄音收集工具開源，可參考流程 |
| Nexdata 中文指令語音 | 藍牙耳機錄製的中文指令 | 商業授權 | 付費，不採用 |

## 4. 噪音（C 層）
| 資料集 | 內容 | 授權 | 評估 |
|---|---|---|---|
| **DEMAND** | 多種真實環境噪音，提供 16 kHz 版本 | CC BY-SA 3.0（Zenodo 頁面；另有鏡像標示 CC BY 4.0，以原始頁面為準） | **建議**。可直接作為 negative 樣本並用於加噪 |
| MUSAN（OpenSLR 17） | 噪音、音樂、人聲 | Creative Commons，確切版本待確認 | 建議。ASR 加噪的常用來源 |
| Fraunhofer IDMT「Sounding Industry」 | 含工廠環境背景錄音 | CC BY 4.0 | **建議**。最接近工廠情境；內容與格式待下載後確認 |
| MIMII | 工廠機械運轉聲（閥、泵、風扇、滑軌） | 待確認（Zenodo） | 可用作機械噪音來源 |

## 5. 建議的 A 層組成（暫定）
| 子集 | 來源 | 句數 | 說明 |
|---|---|---|---|
| `cv_zhtw` | Common Voice zh-TW 官方測試集隨機抽樣 | 500 | 固定亂數種子，清單提交 Git |
| `aishell1` | AISHELL-1 官方測試集隨機抽樣 | 500 | 標註轉繁體後比對 |
| `fleurs` | FLEURS `cmn_hans_cn` 測試集 | 945（全部） | 標註轉繁體後比對 |

注意事項：
- 公開資料的標註含阿拉伯數字、英文與標點，須沿用 `normalize_for_cer`，並另行決定數字正規化方式。
- 簡體標註以 OpenCC `s2tw` 轉繁體後才與辨識結果比對，與共同介面一致。
- AISHELL-1 的分數須註明「候選模型可能以其訓練集訓練」。
- 音訊不提交 Git；Git 只保存清單與抽樣腳本。

## 6. 待決事項
1. 是否採用上述三層架構與 A 層組成。
2. Common Voice 需帳號下載，須由研究成員取得後放入本機資料夾。
3. 研究成果是否有商業用途；若有，CC BY-NC 類資料不可使用。

## 來源
- AISHELL-1：<https://www.openslr.org/33>、<https://arxiv.org/abs/1709.05522>
- MAGICDATA：<https://openslr.org/68>；ST-CMDS：<https://openslr.org/38>
- Common Voice zh-TW v24：<https://datacollective.mozillafoundation.org/datasets/cmj8u3q2y00vpnxxbv6pv55hn>
- FLEURS：<https://huggingface.co/datasets/google/fleurs>
- WenetSpeech：<https://github.com/wenet-e2e/WenetSpeech>
- Formosa Speech in the Wild：<https://link.springer.com/article/10.1007/s11265-019-01483-4>、<https://github.com/kaldi-asr/kaldi/tree/master/egs/formosa>
- SynTTS-Commands：<https://arxiv.org/abs/2511.07821>
- DEMAND：<https://zenodo.org/records/1227121>
- MIMII：<https://arxiv.org/abs/1909.09347>
