"""以共同介面辨識單一 WAV 並輸出 JSON。

須放在專案根目錄：若放在 03_Modules/ASR 內，該目錄的 whisper、wenet 資料夾會遮蔽同名套件。

範例：python run_asr.py --model whisper --device cuda --hotwords 齒輪 夾爪 sample.wav
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / '04_Shared'), str(ROOT / '03_Modules')]

from ASR.registry import ADAPTERS, create  # noqa: E402
from Interfaces.asr_interface import ASRConfig  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('wav', type=Path)
    parser.add_argument('--model', required=True, choices=sorted(ADAPTERS))
    parser.add_argument('--model-name', default='', help='權重名稱或本機模型目錄')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--hotwords', nargs='*', default=[])
    parser.add_argument('--no-convert', action='store_true', help='不做簡轉繁')
    args = parser.parse_args()
    config = ASRConfig(model_name=args.model_name, device=args.device, hotwords=args.hotwords,
                       chinese_variant=None if args.no_convert else 's2tw')
    with create(args.model, config) as asr:
        print(json.dumps(asr.transcribe(args.wav), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
