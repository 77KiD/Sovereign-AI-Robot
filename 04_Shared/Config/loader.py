"""讀取並檢查共用系統設定（system.yaml）。"""
from pathlib import Path
from typing import Optional

import yaml

DEFAULT_PATH = Path(__file__).resolve().parent / 'system.yaml'
AUDIO_SPEC = {'sample_rate': 16000, 'channels': 1, 'sample_width_bytes': 2}


def load_config(path: Optional[Path] = None) -> dict:
    cfg = yaml.safe_load(Path(path or DEFAULT_PATH).read_text(encoding='utf-8'))
    if cfg['system']['mode'] != 'simulation' or cfg['safety']['allow_real_robot']:
        raise RuntimeError('Physical robot control is not implemented')
    if cfg.get('audio', AUDIO_SPEC) != AUDIO_SPEC:
        raise ValueError(f'audio must be {AUDIO_SPEC}: adapters and audio_utils assume this format')
    return cfg


def asr_config(cfg: dict):
    """由設定建立 (adapter 名稱, ASRConfig)。"""
    from Interfaces.asr_interface import ASRConfig
    asr = cfg['asr']
    return asr['adapter'], ASRConfig(
        model_name=asr.get('model_name') or '',
        device=asr.get('device') or cfg['hardware']['device'],
        language=asr.get('language', 'zh'),
        hotwords=list(asr.get('hotwords') or []),
        chinese_variant=asr.get('chinese_variant'),
        min_rms_dbfs=asr.get('min_rms_dbfs'),
        options=dict(asr.get('options') or {}),
    )
