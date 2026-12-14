import json
import wave
from pathlib import Path

import jsonschema
import pytest

from ASR.metrics import cer, normalize_for_cer
from ASR.registry import ADAPTERS, create
from Interfaces.asr_interface import ASRConfig
from Utils.text_utils import extract_tags, strip_tags

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = json.loads((ROOT / '04_Shared/Schemas/asr_result.schema.json').read_text(encoding='utf-8'))


def write_wav(path: Path, rate: int = 16000, seconds: float = 1.0) -> Path:
    with wave.open(str(path), 'wb') as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(rate)
        audio.writeframes(b'\x00\x00' * int(rate * seconds))
    return path


def run(tmp_path, wav=None, **options):
    config = ASRConfig(chinese_variant=None, options=options)
    with create('mock', config) as asr:
        result = asr.transcribe(wav or write_wav(tmp_path / 'a.wav'), request_id='t1')
    jsonschema.validate(result, SCHEMA)
    return result


def test_success_strips_tags_and_reports_timing(tmp_path):
    result = run(tmp_path)
    assert result['status'] == 'success' and result['is_final'] is True
    assert result['text'] == '把齿轮放到托盘'
    assert result['raw_text'].startswith('<|zh|>')
    assert result['audio_duration_s'] == pytest.approx(1.0)
    assert result['rtf'] == pytest.approx(result['latency_ms'] / 1000)
    assert result['request_id'] == 't1' and result['model'] == 'mock'


def test_converter_is_applied(tmp_path):
    asr = create('mock', converter=lambda text: text.replace('齿轮', '齒輪').replace('托盘', '托盤'))
    with asr:
        assert asr.transcribe(write_wav(tmp_path / 'a.wav'))['text'] == '把齒輪放到托盤'


def test_default_conversion_uses_opencc(tmp_path):
    pytest.importorskip('opencc')
    with create('mock') as asr:
        assert asr.transcribe(write_wav(tmp_path / 'a.wav'))['text'] == '把齒輪放到托盤'


@pytest.mark.parametrize('options', [{'no_speech': True}, {'text': '<|nospeech|><|EMO_UNKNOWN|>'}])
def test_no_speech_has_empty_text(tmp_path, options):
    result = run(tmp_path, **options)
    assert result['status'] == 'no_speech' and result['text'] == ''


def test_model_failure_becomes_error_result(tmp_path):
    result = run(tmp_path, fail=True)
    assert result['status'] == 'error' and result['text'] == ''
    assert result['error'] == {'type': 'RuntimeError', 'message': 'mock failure'}


def test_wrong_sample_rate_is_rejected(tmp_path):
    result = run(tmp_path, wav=write_wav(tmp_path / 'b.wav', rate=8000))
    assert result['status'] == 'error' and '16 kHz' in result['error']['message']


def test_transcribe_before_load_is_error(tmp_path):
    result = create('mock').transcribe(write_wav(tmp_path / 'a.wav'))
    jsonschema.validate(result, SCHEMA)
    assert result['status'] == 'error'


def test_registry_covers_five_candidates():
    assert {'whisper', 'sensevoice', 'zipformer', 'wenet', 'wenet2'} <= set(ADAPTERS)


def test_tag_helpers():
    raw = '<|zh|><|NEUTRAL|><|Speech|><|woitn|>把齒輪放好'
    assert strip_tags(raw) == '把齒輪放好'
    assert extract_tags(raw) == ['zh', 'NEUTRAL', 'Speech', 'woitn']


def test_cer_normalization_ignores_punctuation_and_width():
    assert normalize_for_cer('把齒輪，放到 Ａ 區。') == '把齒輪放到a區'
    assert cer(normalize_for_cer('把齒輪放好'), normalize_for_cer('把齒輪，放好！')) == 0
