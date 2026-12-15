"""共用語音測試集工具：產生與檢查 manifest.jsonl。

python 08_Evaluation/ASR/dataset.py build 05_Datasets/ASR_Commands
python 08_Evaluation/ASR/dataset.py check 05_Datasets/ASR_Commands/manifest.jsonl
"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / '04_Shared'))

from Utils.audio_utils import audio_stats, validate_wav  # noqa: E402
from Utils.json_validator import validation_errors  # noqa: E402


def load_manifest(path: Path) -> list[dict]:
    lines = Path(path).read_text(encoding='utf-8').splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def check_manifest(path: Path) -> list[str]:
    """回傳問題清單；空清單表示測試集可用。"""
    path = Path(path)
    problems, seen = [], set()
    for number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            problems.append(f'line {number}: invalid JSON: {exc}')
            continue
        errors = validation_errors(item, 'asr_manifest')
        problems += [f'line {number}: {e}' for e in errors]
        if errors:
            continue
        if item['id'] in seen:
            problems.append(f"line {number}: duplicate id {item['id']}")
        seen.add(item['id'])
        wav = path.parent / item['wav']
        try:
            validate_wav(wav)
            stats = audio_stats(wav)
            if stats['clipped']:
                problems.append(f"line {number}: {item['wav']} is clipped")
            if stats['duration_s'] < 0.3:
                problems.append(f"line {number}: {item['wav']} is shorter than 0.3 s")
        except (OSError, EOFError, ValueError) as exc:
            problems.append(f"line {number}: {item['wav']}: {exc}")
    return problems


def build_manifest(dataset_dir: Path) -> int:
    """由 sentences.tsv 與 raw/<語者>_<環境>_<句號>.wav 產生 manifest.jsonl。

    句號以 N 開頭（例：spk01_quiet_N01.wav）視為 negative。回傳筆數。
    """
    dataset_dir = Path(dataset_dir)
    with open(dataset_dir / 'sentences.tsv', encoding='utf-8', newline='') as handle:
        sentences = {row['sentence_id']: row for row in csv.DictReader(handle, delimiter='\t')}
    items = []
    for wav in sorted((dataset_dir / 'raw').glob('*.wav')):
        parts = wav.stem.split('_')
        if len(parts) < 3:
            raise ValueError(f'{wav.name}: expected <speaker>_<condition>_<sentence_id>.wav')
        speaker, sentence_id, condition = parts[0], parts[-1], '_'.join(parts[1:-1])
        item = {'id': wav.stem, 'wav': f'raw/{wav.name}', 'speaker': speaker, 'condition': condition}
        if sentence_id.startswith('N'):
            item.update(text='', category='negative')
        else:
            row = sentences[sentence_id]
            item.update(text=row['text'], category=row['category'], sentence_id=sentence_id)
            if row['keywords']:
                item['keywords'] = row['keywords'].split(',')
        items.append(item)
    lines = [json.dumps(item, ensure_ascii=False) for item in items]
    (dataset_dir / 'manifest.jsonl').write_text('\n'.join(lines) + '\n' if lines else '', encoding='utf-8')
    return len(items)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=['build', 'check'])
    parser.add_argument('path', type=Path)
    args = parser.parse_args()
    if args.command == 'build':
        print(f'{build_manifest(args.path)} items written to {args.path / "manifest.jsonl"}')
        args.path = args.path / 'manifest.jsonl'
    found = check_manifest(args.path)
    print('\n'.join(found) if found else f'OK: {len(load_manifest(args.path))} items')
    sys.exit(1 if found else 0)
