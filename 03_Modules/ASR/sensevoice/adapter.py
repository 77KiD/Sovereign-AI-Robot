"""SenseVoice-Small adapter（FunASR AutoModel，非自回歸 Encoder + CTC）。

依據 SenseVoice README：AutoModel(...).generate(input, cache={}, language, use_itn) 回傳
[{"key", "text"}]，text 開頭帶 <|語言|><|情緒|><|事件|><|itn|> 標記。
短句指令不掛 VAD（README：掛 VAD 時推論時間含 VAD），use_itn 預設關閉以利 CER 比較。
"""
from pathlib import Path

from Interfaces.asr_interface import ASRCapabilities, ASRInterface, RawOutput
from Utils.text_utils import extract_tags


class SenseVoiceAdapter(ASRInterface):
    name = 'sensevoice'
    capabilities = ASRCapabilities(decoding='ctc')

    def _load(self) -> None:
        from funasr import AutoModel
        self._model = AutoModel(model=self.config.model_name or 'iic/SenseVoiceSmall',
                                device=self.config.device, disable_update=True)

    def _infer(self, audio_path: Path) -> RawOutput:
        opts = {'language': self.config.language, 'use_itn': False, **self.config.options}
        res = self._model.generate(input=str(audio_path), cache={}, **opts)
        raw = res[0]['text'] if res else ''
        tags = extract_tags(raw)
        return RawOutput(text=raw, no_speech='nospeech' in tags,
                         language=tags[0] if tags else None, extras={'tags': tags})

    def _release(self) -> None:
        del self._model
