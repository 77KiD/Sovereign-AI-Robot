"""Whisper adapter（openai/whisper，自回歸 Transformer）。

依據 whisper/transcribe.py：transcribe() 接受 np.ndarray，回傳 dict(text, segments, language)。
直接傳入波形可避開 load_audio() 對 ffmpeg 的相依。
溫度沿用官方預設的回退序列：實測固定 temperature=0 時，base、small 在靜音輸入會輸出
重複幻覺文字（EXP-ASR-001）。
"""
from pathlib import Path

from Interfaces.asr_interface import ASRCapabilities, ASRInterface, RawOutput
from Utils.audio_utils import read_wav_float32


class WhisperAdapter(ASRInterface):
    name = 'whisper'
    capabilities = ASRCapabilities(decoding='autoregressive', hotwords='prompt')

    def _load(self) -> None:
        import whisper
        self._model = whisper.load_model(self.config.model_name or 'small', device=self.config.device)

    def _infer(self, audio_path: Path) -> RawOutput:
        opts = {
            'language': self.config.language,
            'task': 'transcribe',
            'condition_on_previous_text': False,   # 單句指令，降低幻覺延續
            'fp16': self.config.device.startswith('cuda'),
            **self.config.options,
        }
        if self.config.hotwords and 'initial_prompt' not in opts:
            opts['initial_prompt'] = '、'.join(self.config.hotwords)
        out = self._model.transcribe(read_wav_float32(audio_path), **opts)
        keys = ('start', 'end', 'text', 'avg_logprob', 'no_speech_prob', 'compression_ratio')
        segments = [{k: s[k] for k in keys} for s in out['segments']]
        return RawOutput(text=out['text'], no_speech=not segments,
                         language=out.get('language'), segments=segments)

    def _release(self) -> None:
        del self._model
        if self.config.device.startswith('cuda'):
            import torch
            torch.cuda.empty_cache()
