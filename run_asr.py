"""以共同介面辨識單一 WAV 並輸出 JSON。

須放在專案根目錄：若放在 03_Modules/ASR 內，該目錄的 whisper、wenet 資料夾會遮蔽同名套件。

未指定的參數沿用 04_Shared/Config/system.yaml 的 asr 區段。
範例：python run_asr.py sample.wav
      python run_asr.py --model whisper --model-name tiny --hotwords 齒輪 夾爪 sample.wav
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / '04_Shared'), str(ROOT / '03_Modules')]

from ASR.registry import ADAPTERS, create  # noqa: E402
from Config.loader import asr_config, load_config  # noqa: E402
from Utils.json_validator import validate  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('wav', type=Path)
    parser.add_argument('--model', choices=sorted(ADAPTERS))
    parser.add_argument('--model-name', help='權重名稱或本機模型目錄')
    parser.add_argument('--device')
    parser.add_argument('--hotwords', nargs='*')
    parser.add_argument('--option', action='append', default=[], metavar='KEY=VALUE',
                        help='模型專屬參數，可重複；值以 JSON 解析，失敗則視為字串')
    parser.add_argument('--no-convert', action='store_true', help='不做簡轉繁')
    args = parser.parse_args()
    name, config = asr_config(load_config())
    if args.model and args.model != name:
        name, config.model_name, config.options = args.model, '', {}
    if args.model_name is not None:
        config.model_name = args.model_name
    if args.device:
        config.device = args.device
    if args.hotwords is not None:
        config.hotwords = args.hotwords
    for pair in args.option:
        key, _, value = pair.partition('=')
        try:
            config.options[key] = json.loads(value)
        except json.JSONDecodeError:
            config.options[key] = value
    if args.no_convert:
        config.chinese_variant = None
    with create(name, config) as asr:
        result = asr.transcribe(args.wav)
    validate(result, 'asr_result')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
