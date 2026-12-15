import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / '04_Shared'))

from Config.loader import load_config  # noqa: E402


def main() -> None:
    cfg = load_config()
    print(f"Config OK: mode={cfg['system']['mode']}, ASR adapter={cfg['asr']['adapter']} ({cfg['modules']['asr']}).")


if __name__ == '__main__':
    main()
