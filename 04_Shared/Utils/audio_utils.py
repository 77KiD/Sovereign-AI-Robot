import wave
from pathlib import Path


def validate_wav(path: Path) -> None:
    with wave.open(str(path), 'rb') as audio:
        if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth(), audio.getcomptype()) != (16000, 1, 2, 'NONE'):
            raise ValueError('Expected 16 kHz mono PCM16 WAV')


def read_wav_float32(path: Path):
    """讀取已通過 validate_wav 的檔案，回傳 [-1, 1) 的 float32 波形。不需 ffmpeg。"""
    import numpy as np
    with wave.open(str(path), 'rb') as audio:
        pcm = audio.readframes(audio.getnframes())
    return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
