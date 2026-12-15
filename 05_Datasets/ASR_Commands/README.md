# ASR 共用語音測試集（ASR_Commands）

狀態：規格、錄音句表與檢查工具已建立；**尚未錄音**。句表為草案，請依實際工件與動作清單修改。

## 與三階段計畫的關係
本資料夾目前只規劃**測試集**。階段二微調另需 train 與 dev，且語者不得與 test 重複；三個階段使用同一份 test。分割規則見 [ASR 三階段研究計畫](../../01_Research/asr_research_plan.md)，清單格式的分割欄位尚未加入。

## 目的
五種 ASR 方法使用相同音訊與標註，評估 CER、RTF、關鍵詞命中率與無語音誤判率。僅作測試，不用於調參。

## 資料夾
```
05_Datasets/ASR_Commands/
├─ sentences.tsv        錄音句表（提交 Git）
├─ manifest.jsonl       測試集清單（提交 Git）
└─ raw/                 WAV 檔（不提交 Git）
```

## 音訊規格
WAV、16 kHz、單聲道、PCM 16-bit。其他格式先以 `python 04_Shared/Utils/audio_utils.py 輸入.wav 輸出.wav` 轉換。每檔一句，前後各留約 0.3 秒靜音，不做降噪或增益。

## 句表類別
| 類別 | 句數 | 用途 |
|---|---|---|
| pick_place | 10 | 取放指令，含顏色、方位、物件名稱 |
| motion | 8 | 移動與旋轉，含數字與單位 |
| gripper | 5 | 夾爪控制 |
| system | 8 | 停止、復歸等短指令 |
| out_of_domain | 5 | 非手臂指令，供語意解析拒絕測試 |
| negative | 無句子 | 靜音、環境噪音；正確結果為 `no_speech` |

## 建議錄製量（暫定）
至少 3 位語者 × 36 句 × 2 種環境（quiet、factory_noise），另加 20 段 negative（每段 3 至 5 秒），約 236 筆。語者須簽署錄音同意。

## 清單格式
`manifest.jsonl` 每行一筆，格式見 `04_Shared/Schemas/asr_manifest.schema.json`：
```json
{"id": "spk01_quiet_P01", "wav": "raw/spk01_quiet_P01.wav", "text": "把齒輪放到托盤上", "category": "pick_place", "sentence_id": "P01", "speaker": "spk01", "condition": "quiet", "keywords": ["齒輪", "托盤"]}
```

## 標註規範
- 繁體中文，不加標點。
- 數字一律寫國字（五公分、九十度、三號），與句表一致。
- negative 的 `text` 為空字串。

## 工具
```powershell
# 依句表與 raw/ 內的檔名（語者_環境_句號.wav）產生清單
python 08_Evaluation/ASR/dataset.py build 05_Datasets/ASR_Commands
# 檢查清單格式、WAV 規格、重複編號、缺檔
python 08_Evaluation/ASR/dataset.py check 05_Datasets/ASR_Commands/manifest.jsonl
# 以共同介面評估
python evaluate_asr.py 05_Datasets/ASR_Commands/manifest.jsonl --model whisper --model-name small
```
