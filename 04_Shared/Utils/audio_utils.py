"""音訊前處理工具。ASR 共同輸入規格：WAV、16 kHz、單聲道、PCM 16-bit。

命令列：python 04_Shared/Utils/audio_utils.py 輸入.wav 輸出.wav
"""
import math
import wave
from pathlib import Path

TARGET_RATE = 16000


def validate_wav(path: Path) -> None:
    with wave.open(str(path), 'rb') as audio:
        if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth(), audio.getcomptype()) != (TARGET_RATE, 1, 2, 'NONE'):
            raise ValueError('Expected 16 kHz mono PCM16 WAV')


def read_wav_float32(path: Path):
    """讀取已通過 validate_wav 的檔案，回傳 [-1, 1) 的 float32 波形。不需 ffmpeg。"""
    import numpy as np
    with wave.open(str(path), 'rb') as audio:
        pcm = audio.readframes(audio.getnframes())
    return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0


def audio_stats(path: Path) -> dict:
    """回傳長度、峰值與 RMS（dBFS）。全零訊號的 dBFS 為 -inf。"""
    import numpy as np
    samples = read_wav_float32(path)
    if samples.size == 0:
        return {'duration_s': 0.0, 'peak_dbfs': -math.inf, 'rms_dbfs': -math.inf, 'clipped': False}
    peak = float(np.abs(samples).max())
    rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
    to_db = lambda x: 20 * math.log10(x) if x > 0 else -math.inf  # noqa: E731
    return {'duration_s': samples.size / TARGET_RATE, 'peak_dbfs': to_db(peak),
            'rms_dbfs': to_db(rms), 'clipped': peak >= 32767 / 32768}


def convert_to_asr_wav(src: Path, dst: Path) -> dict:
    """把 WAV（8/16/24/32-bit 整數或 32/64-bit 浮點、任意取樣率與聲道數）轉成共同輸入規格。

    多聲道取平均；重新取樣使用 scipy.signal.resample_poly（含抗混疊濾波）。
    不做增益或降噪，避免前處理改變各模型的比較條件。回傳轉換後的 audio_stats。
    """
    import numpy as np
    from scipy.io import wavfile
    rate, data = wavfile.read(str(src))
    if data.dtype == np.uint8:          # 8-bit WAV 為無號數
        data = (data.astype(np.float64) - 128) / 128
    elif data.dtype.kind == 'i':        # scipy 把 24-bit 讀成靠左對齊的 int32
        data = data.astype(np.float64) / float(1 << (8 * data.dtype.itemsize - 1))
    elif data.dtype.kind == 'f':
        data = data.astype(np.float64)
    else:
        raise ValueError(f'Unsupported sample type: {data.dtype}')
    channels = 1 if data.ndim == 1 else data.shape[1]
    data = data.reshape(-1, channels).mean(axis=1)
    if rate != TARGET_RATE and data.size:
        from scipy.signal import resample_poly
        divisor = math.gcd(TARGET_RATE, rate)
        data = resample_poly(data, TARGET_RATE // divisor, rate // divisor)
    out = np.clip(np.round(data * 32768), -32768, 32767).astype('<i2')
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(dst), 'wb') as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(TARGET_RATE)
        audio.writeframes(out.tobytes())
    return audio_stats(dst)


if __name__ == '__main__':
    import argparse
    import json
    parser = argparse.ArgumentParser(description='轉成 16 kHz 單聲道 PCM16 WAV')
    parser.add_argument('src', type=Path)
    parser.add_argument('dst', type=Path)
    args = parser.parse_args()
    print(json.dumps(convert_to_asr_wav(args.src, args.dst), ensure_ascii=False, indent=2))
