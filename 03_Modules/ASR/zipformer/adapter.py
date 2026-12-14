"""Zipformer adapter（icefall 訓練之 Zipformer Transducer，經 sherpa-onnx 推論）。

icefall 為訓練 recipe，其 README 指定以 sherpa / sherpa-onnx 部署。
依據 sherpa_onnx.OfflineRecognizer.from_transducer(encoder, decoder, joiner, tokens, ...)。
model_name 為模型目錄；檔名可由 options 的 encoder / decoder / joiner / tokens 覆寫。
熱詞需 decoding_method=modified_beam_search；格式為字元以空白分隔、詞以 / 分隔。
"""
from pathlib import Path

from Interfaces.asr_interface import ASRCapabilities, ASRInterface, RawOutput
from Utils.audio_utils import read_wav_float32


class ZipformerAdapter(ASRInterface):
    name = 'zipformer'
    capabilities = ASRCapabilities(decoding='transducer', hotwords='biasing', token_timestamps=True)

    def _load(self) -> None:
        import sherpa_onnx
        if not self.config.model_name:
            raise ValueError('ZipformerAdapter needs config.model_name = model directory')
        opts = dict(self.config.options)
        model_dir = Path(self.config.model_name)
        files = {k: str(model_dir / opts.pop(k, default)) for k, default in (
            ('encoder', 'encoder.onnx'), ('decoder', 'decoder.onnx'),
            ('joiner', 'joiner.onnx'), ('tokens', 'tokens.txt'))}
        if self.config.hotwords:
            opts.setdefault('decoding_method', 'modified_beam_search')
        self._hotwords = '/'.join(' '.join(word) for word in self.config.hotwords) or None
        self._recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
            **files, provider='cuda' if self.config.device.startswith('cuda') else 'cpu', **opts)

    def _infer(self, audio_path: Path) -> RawOutput:
        stream = self._recognizer.create_stream(hotwords=self._hotwords)
        stream.accept_waveform(16000, read_wav_float32(audio_path))
        self._recognizer.decode_stream(stream)
        result = stream.result
        return RawOutput(text=result.text, extras={
            'tokens': list(result.tokens), 'timestamps': list(result.timestamps)})

    def _release(self) -> None:
        del self._recognizer
