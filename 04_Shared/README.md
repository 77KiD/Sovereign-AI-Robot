# 共用規格

| 項目 | 檔案 | 說明 |
|---|---|---|
| ASR 共用介面 | `Interfaces/asr_interface.py` | 所有 ASR adapter 繼承 `ASRInterface` |
| ASR 輸出 Schema | `Schemas/asr_result.schema.json` | UTF-8 JSON，v1.1 |
| 測試集清單 Schema | `Schemas/asr_manifest.schema.json` | `manifest.jsonl` 每行一筆 |
| 音訊前處理 | `Utils/audio_utils.py` | 格式檢查、轉成 16 kHz 單聲道 PCM16、音量統計 |
| 文字後處理 | `Utils/text_utils.py` | 移除標記、簡轉繁 |
| JSON 驗證 | `Utils/json_validator.py` | 以 Schema 檢查 `.json`／`.jsonl` |
| 系統設定 | `Config/system.yaml`、`Config/loader.py` | 模式、硬體、音訊規格、ASR 設定、安全開關 |

ASR 輸入 WAV、16 kHz、單聲道、PCM16。設計說明見 [ASR 共同介面研究筆記](../02_Papers/01_ASR/common_interface.md)。

位置 m、關節角 rad、Quaternion XYZW、座標系 frame_id。後續規格為暫定，須與各模組確認。
