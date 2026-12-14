# 共用規格

ASR 輸入 WAV、16 kHz、單聲道、PCM16；輸出 UTF-8 JSON（`Schemas/asr_result.schema.json`）。所有 ASR adapter 繼承 `Interfaces/asr_interface.py` 的 `ASRInterface`，說明見 [ASR 共同介面研究筆記](../02_Papers/01_ASR/common_interface.md)。

位置 m、關節角 rad、Quaternion XYZW、座標系 frame_id。後續規格為暫定，須與各模組確認。
