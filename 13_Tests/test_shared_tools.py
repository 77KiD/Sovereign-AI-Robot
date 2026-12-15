import json
import math
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

from ASR.registry import create
from Config.loader import asr_config, load_config
from Interfaces.asr_interface import ASRConfig
from Utils.audio_utils import audio_stats, convert_to_asr_wav, validate_wav
from Utils.json_validator import validate, validate_file, validation_errors

ROOT = Path(__file__).resolve().parents[1]


def write(path, samples, rate=16000, channels=1, width=2):
    dtype = {1: np.uint8, 2: '<i2', 4: '<i4'}[width]
    with wave.open(str(path), 'wb') as audio:
        audio.setnchannels(channels)
        audio.setsampwidth(width)
        audio.setframerate(rate)
        audio.writeframes(np.asarray(samples).astype(dtype).tobytes())
    return path


def tone(rate, seconds=1.0, freq=440, amp=0.5):
    return amp * np.sin(2 * np.pi * freq * np.arange(int(rate * seconds)) / rate)


@pytest.mark.parametrize('rate,channels,width', [(44100, 2, 2), (48000, 1, 4), (8000, 1, 1), (16000, 2, 2)])
def test_convert_produces_asr_format(tmp_path, rate, channels, width):
    pytest.importorskip('scipy')
    wave_f = np.repeat(tone(rate), channels)
    scale, offset = {1: (127, 128), 2: (32767, 0), 4: (2**31 - 1, 0)}[width]
    src = write(tmp_path / 'in.wav', wave_f * scale + offset, rate, channels, width)
    stats = convert_to_asr_wav(src, tmp_path / 'out/converted.wav')
    validate_wav(tmp_path / 'out/converted.wav')
    assert stats['duration_s'] == pytest.approx(1.0, abs=0.01)
    assert stats['rms_dbfs'] == pytest.approx(20 * math.log10(0.5 / math.sqrt(2)), abs=0.5)
    assert not stats['clipped']


def test_convert_accepts_float_wav(tmp_path):
    wavfile = pytest.importorskip('scipy.io.wavfile')
    wavfile.write(str(tmp_path / 'f.wav'), 16000, tone(16000).astype(np.float32))   # FLEURS 的格式
    stats = convert_to_asr_wav(tmp_path / 'f.wav', tmp_path / 'o.wav')
    validate_wav(tmp_path / 'o.wav')
    assert stats['rms_dbfs'] == pytest.approx(20 * math.log10(0.5 / math.sqrt(2)), abs=0.1)


def test_stats_of_silence_and_clipping(tmp_path):
    assert audio_stats(write(tmp_path / 's.wav', np.zeros(1600)))['rms_dbfs'] == -math.inf
    assert audio_stats(write(tmp_path / 'c.wav', np.full(1600, 32767)))['clipped']


def test_rms_gate_skips_model(tmp_path):
    quiet = write(tmp_path / 'q.wav', np.zeros(16000))
    loud = write(tmp_path / 'l.wav', tone(16000) * 32767)
    with create('mock', ASRConfig(chinese_variant=None, min_rms_dbfs=-60, options={'fail': True})) as asr:
        skipped = asr.transcribe(quiet)
        assert skipped['status'] == 'no_speech' and skipped['extras'] == {'skipped': 'below_min_rms_dbfs'}
        assert asr.transcribe(loud)['status'] == 'error'   # 高於門檻才會呼叫模型
    validate(skipped, 'asr_result')


def test_validator_reports_field_paths():
    good = {'request_id': 'a', 'status': 'no_speech', 'text': '', 'is_final': True, 'model': 'm'}
    assert validation_errors(good, 'asr_result') == []
    errors = validation_errors({**good, 'status': 'success', 'latency_ms': -1}, 'asr_result')
    assert any(e.startswith('latency_ms:') for e in errors) and any('audio_duration_s' in e for e in errors)
    with pytest.raises(ValueError):
        validate({**good, 'status': 'done'}, 'asr_result')


def test_validator_cli_on_jsonl(tmp_path):
    good = {'request_id': 'a', 'status': 'no_speech', 'text': '', 'is_final': True, 'model': 'm'}
    path = tmp_path / 'r.jsonl'
    path.write_text(json.dumps(good) + '\n{bad json\n' + json.dumps({**good, 'text': 'x'}) + '\n', encoding='utf-8')
    errors = validate_file(path, 'asr_result')
    assert [e.split(':')[0] for e in errors] == ['line 2', 'line 3']
    cli = [sys.executable, str(ROOT / '04_Shared/Utils/json_validator.py'), 'asr_result', str(path)]
    assert subprocess.run(cli, capture_output=True).returncode == 1


def test_system_config_loads_and_builds_asr_config():
    cfg = load_config()
    name, config = asr_config(cfg)
    assert name in {'whisper', 'sensevoice', 'zipformer', 'wenet', 'wenet2'}
    assert config.device == (cfg['asr']['device'] or cfg['hardware']['device'])


def test_config_rejects_real_robot_and_wrong_audio(tmp_path):
    import yaml
    cfg = yaml.safe_load((ROOT / '04_Shared/Config/system.yaml').read_text(encoding='utf-8'))
    unsafe = tmp_path / 'unsafe.yaml'
    unsafe.write_text(yaml.safe_dump({**cfg, 'safety': {'allow_real_robot': True}}), encoding='utf-8')
    with pytest.raises(RuntimeError):
        load_config(unsafe)
    wrong = tmp_path / 'wrong.yaml'
    wrong.write_text(yaml.safe_dump({**cfg, 'audio': {**cfg['audio'], 'sample_rate': 8000}}), encoding='utf-8')
    with pytest.raises(ValueError):
        load_config(wrong)


def test_dataset_build_check_and_evaluate(tmp_path):
    import shutil
    from ASR.dataset import build_manifest, check_manifest, load_manifest
    shutil.copy(ROOT / '05_Datasets/ASR_Commands/sentences.tsv', tmp_path)
    (tmp_path / 'raw').mkdir()
    write(tmp_path / 'raw/spk01_quiet_P01.wav', tone(16000) * 16000)
    write(tmp_path / 'raw/spk01_factory_noise_N01.wav', np.zeros(16000))
    assert build_manifest(tmp_path) == 2
    manifest = tmp_path / 'manifest.jsonl'
    assert check_manifest(manifest) == []
    items = {i['id']: i for i in load_manifest(manifest)}
    assert items['spk01_quiet_P01']['keywords'] == ['齒輪', '托盤']
    assert items['spk01_factory_noise_N01'] == {
        'id': 'spk01_factory_noise_N01', 'wav': 'raw/spk01_factory_noise_N01.wav', 'speaker': 'spk01',
        'condition': 'factory_noise', 'text': '', 'category': 'negative'}

    cli = [sys.executable, str(ROOT / 'evaluate_asr.py'), str(manifest), '--model', 'mock', '--out', str(tmp_path / 'out')]
    run = subprocess.run(cli, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    summary = json.loads((tmp_path / 'out/summary.json').read_text(encoding='utf-8'))
    # mock 固定輸出「把齒輪放到托盤」：對 P01「把齒輪放到托盤上」少一字；靜音被音量門檻擋下
    assert summary['by_category']['pick_place']['cer'] == pytest.approx(1 / 8)
    assert summary['by_category']['pick_place']['keyword_accuracy'] == 1.0
    assert summary['by_category']['negative']['false_accept_rate'] == 0.0


def test_dataset_check_reports_problems(tmp_path):
    from ASR.dataset import check_manifest
    write(tmp_path / 'a.wav', tone(8000) * 16000, rate=8000)
    rows = [{'id': 'a', 'wav': 'a.wav', 'text': '停止', 'category': 'system'},
            {'id': 'a', 'wav': 'missing.wav', 'text': '停止', 'category': 'system'},
            {'id': 'n', 'wav': 'a.wav', 'text': '不該有字', 'category': 'negative'}]
    (tmp_path / 'm.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in rows), encoding='utf-8')
    problems = check_manifest(tmp_path / 'm.jsonl')
    assert any('16 kHz' in p for p in problems) and any('duplicate id' in p for p in problems)
    assert any(p.startswith('line 3:') for p in problems)


def test_compare_edit_ops_and_table(tmp_path):
    from ASR.compare import edit_ops, table
    assert edit_ops('把齒輪放好', '把齒輪放好') == (0, 0, 0)
    assert edit_ops('把齒輪放好', '把尺輪放') == (1, 1, 0)
    assert edit_ops('停止', '請停止') == (0, 0, 1)
    run = tmp_path / 'set/run_a'
    run.mkdir(parents=True)
    rows = [{'category': 'general', 'text': '把齒輪放好', 'result': {'text': '把尺輪放好'}},
            {'category': 'general', 'text': '移到3號', 'result': {'text': '移到三號'}}]
    (run / 'results.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in rows), encoding='utf-8')
    (run / 'summary.json').write_text(json.dumps({'adapter': 'mock', 'overall': {'count': 2, 'errors': 0}}), encoding='utf-8')
    text = table(tmp_path / 'set')
    assert '| run_a | 22.22% | 20.00% | 25.00% |' in text
