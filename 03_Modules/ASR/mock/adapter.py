"""測試用假模型：不載入權重，回傳固定原始文字，用來驗證共同介面流程。"""
from pathlib import Path

from Interfaces.asr_interface import ASRCapabilities, ASRInterface, RawOutput


class MockAdapter(ASRInterface):
    name = 'mock'
    capabilities = ASRCapabilities(decoding='none')

    def _load(self) -> None:
        self._text = self.config.options.get('text', '<|zh|><|NEUTRAL|><|Speech|>把齿轮放到托盘')

    def _infer(self, audio_path: Path) -> RawOutput:
        if self.config.options.get('fail'):
            raise RuntimeError('mock failure')
        return RawOutput(text=self._text, no_speech=self.config.options.get('no_speech', False))
