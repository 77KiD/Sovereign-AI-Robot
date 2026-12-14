"""ASR adapter 登錄表：延遲匯入，各模型的相依套件只在使用時才需要安裝。"""
from importlib import import_module

from Interfaces.asr_interface import ASRConfig, ASRInterface

ADAPTERS = {
    'whisper': 'ASR.whisper.adapter:WhisperAdapter',
    'sensevoice': 'ASR.sensevoice.adapter:SenseVoiceAdapter',
    'zipformer': 'ASR.zipformer.adapter:ZipformerAdapter',
    'wenet': 'ASR.wenet.adapter:WenetAdapter',
    'wenet2': 'ASR.wenet2.adapter:Wenet2Adapter',
    'mock': 'ASR.mock.adapter:MockAdapter',
}


def create(name: str, config: ASRConfig | None = None, **kwargs) -> ASRInterface:
    module, cls = ADAPTERS[name].split(':')
    return getattr(import_module(module), cls)(config, **kwargs)
