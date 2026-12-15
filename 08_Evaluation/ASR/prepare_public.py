"""把公開語音資料集轉成共用測試集格式（manifest.jsonl + raw/*.wav）。

python 08_Evaluation/ASR/prepare_public.py fleurs   <cmn_hans_cn 目錄>  05_Datasets/ASR_Public/fleurs_cmn_test
python 08_Evaluation/ASR/prepare_public.py aishell1 <data_aishell 目錄> 05_Datasets/ASR_Public/aishell1_test500 --limit 500

- 音訊統一轉成 16 kHz 單聲道 PCM16，存於 <輸出>/raw/（不提交 Git）。
- 標註以 OpenCC s2tw 轉繁體存於 text，原始標註存於 text_original。
- --limit 以固定亂數種子抽樣；同一種子與來源資料可重現相同清單。
"""
import argparse
import csv
import io
import json
import random
import re
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / '04_Shared'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from Utils.audio_utils import convert_to_asr_wav  # noqa: E402
from Utils.text_utils import make_converter  # noqa: E402
from dataset import check_manifest  # noqa: E402

_CJK_SPACE = re.compile(r'(?<=[㐀-鿿·]) +| +(?=[㐀-鿿·])')


def sample(items: list, limit, seed: int) -> list:
    items = sorted(items)
    return sorted(random.Random(seed).sample(items, limit)) if limit and limit < len(items) else items


def fleurs(src: Path, out: Path, split: str, limit, seed: int) -> list[dict]:
    """FLEURS：<split>.tsv 欄位為 句號、檔名、原始標註、正規化標註、音素、樣本數、性別。"""
    with open(src / f'{split}.tsv', encoding='utf-8', newline='') as handle:
        rows = [tuple(r) for r in csv.reader(handle, delimiter='\t', quoting=csv.QUOTE_NONE)]
    items = []
    for row in sample(rows, limit, seed):
        stem = Path(row[1]).stem
        wav = src / 'audio' / split / row[1]
        if not wav.exists():        # 清單有列但壓縮檔內缺音訊者略過
            continue
        convert_to_asr_wav(wav, out / 'raw' / f'fleurs_{split}_{stem}.wav')
        items.append({'id': f'fleurs_{split}_{stem}', 'wav': f'raw/fleurs_{split}_{stem}.wav',
                      'text_original': _CJK_SPACE.sub('', row[3]).strip(), 'category': 'general',
                      'sentence_id': row[0], 'condition': 'unknown', 'source': f'fleurs/cmn_hans_cn/{split}'})
    return items


def aishell1(src: Path, out: Path, split: str, limit, seed: int) -> list[dict]:
    """AISHELL-1：wav/<語者>.tar.gz 內為 <split>/<語者>/<句號>.wav；標註在 transcript/。"""
    transcript = {}
    for line in (src / 'transcript/aishell_transcript_v0.8.txt').read_text(encoding='utf-8').splitlines():
        key, _, text = line.partition(' ')
        transcript[key] = ''.join(text.split())
    available = {}       # 句號 -> (語者壓縮檔, 檔內路徑)
    for archive in sorted((src / 'wav').glob('S*.tar.gz')):
        with tarfile.open(archive) as tar:
            for member in tar.getmembers():
                parts = Path(member.name).parts
                if member.isfile() and parts[0] == split and Path(member.name).stem in transcript:
                    available[Path(member.name).stem] = (archive, member.name)
    chosen = sample(list(available), limit, seed)
    by_archive = {}
    for key in chosen:
        by_archive.setdefault(available[key][0], []).append(key)
    items = []
    with tempfile.TemporaryDirectory() as tmp:
        for archive, keys in sorted(by_archive.items()):
            with tarfile.open(archive) as tar:
                for key in keys:
                    tmp_wav = Path(tmp) / f'{key}.wav'
                    tmp_wav.write_bytes(tar.extractfile(available[key][1]).read())
                    convert_to_asr_wav(tmp_wav, out / 'raw' / f'aishell1_{key}.wav')
                    tmp_wav.unlink()
                    items.append({'id': f'aishell1_{key}', 'wav': f'raw/aishell1_{key}.wav',
                                  'text_original': transcript[key], 'category': 'general',
                                  'speaker': archive.name.split('.')[0], 'condition': 'quiet',
                                  'source': f'aishell1/{split}'})
    return sorted(items, key=lambda item: item['id'])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('dataset', choices=['fleurs', 'aishell1'])
    parser.add_argument('src', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--split', default='test')
    parser.add_argument('--limit', type=int, help='抽樣句數；省略則全部')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    items = globals()[args.dataset](args.src, args.out, args.split, args.limit, args.seed)
    to_traditional = make_converter('s2tw')
    lines = []
    for item in items:
        item['text'] = to_traditional(item['text_original'])
        lines.append(json.dumps(item, ensure_ascii=False))
    manifest = args.out / 'manifest.jsonl'
    manifest.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    problems = check_manifest(manifest)
    print('\n'.join(problems[:20]) if problems else f'OK: {len(items)} items -> {manifest}')
    sys.exit(1 if problems else 0)


if __name__ == '__main__':
    main()
