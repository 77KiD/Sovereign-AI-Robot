"""彙整 09_Results/ASR/<測試集>/<執行名稱>/ 的結果，輸出 Markdown 比較表。

python 08_Evaluation/ASR/compare.py 09_Results/ASR/fleurs_cmn_test 09_Results/ASR/aishell1_test500

除 summary.json 的指標外，另由 results.jsonl 計算：
- 純中文句 CER：標註不含英文字母與阿拉伯數字的句子，排除寫法差異造成的錯誤。
- 含英數句 CER：其餘句子。
- 替換／刪除／插入的字數比例。
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from metrics import normalize_for_cer  # noqa: E402

_ALNUM = re.compile(r'[A-Za-z0-9]')


def edit_ops(ref: str, hyp: str) -> tuple[int, int, int]:
    """回傳最小編輯距離下的（替換, 刪除, 插入）字數。"""
    rows = [[(j, 0, 0, j) for j in range(len(hyp) + 1)]]     # (總數, 替換, 刪除, 插入)
    for i, r in enumerate(ref, 1):
        row = [(i, 0, i, 0)]
        for j, h in enumerate(hyp, 1):
            diag, up, left = rows[-1][j - 1], rows[-1][j], row[-1]
            options = [
                diag if r == h else (diag[0] + 1, diag[1] + 1, diag[2], diag[3]),
                (up[0] + 1, up[1], up[2] + 1, up[3]),
                (left[0] + 1, left[1], left[2], left[3] + 1),
            ]
            row.append(min(options))
        rows.append(row)
    return rows[-1][-1][1:]


def analyse(run: Path) -> dict:
    summary = json.loads((run / 'summary.json').read_text(encoding='utf-8'))
    totals = {'all': [0, 0], 'cjk': [0, 0], 'alnum': [0, 0]}
    counts = {'cjk': 0, 'alnum': 0}
    ops = [0, 0, 0]
    for line in (run / 'results.jsonl').read_text(encoding='utf-8').splitlines():
        row = json.loads(line)
        if row['category'] == 'negative':
            continue
        ref, hyp = normalize_for_cer(row['text']), normalize_for_cer(row['result']['text'])
        sub, dele, ins = edit_ops(ref, hyp)
        group = 'alnum' if _ALNUM.search(ref) else 'cjk'
        counts[group] += 1
        for key in ('all', group):
            totals[key][0] += sub + dele + ins
            totals[key][1] += len(ref)
        ops = [ops[0] + sub, ops[1] + dele, ops[2] + ins]
    rate = lambda pair: pair[0] / pair[1] if pair[1] else None  # noqa: E731
    overall = summary['overall']
    chars = totals['all'][1]
    return {
        'run': run.name, 'adapter': summary['adapter'], 'count': overall['count'], 'errors': overall['errors'],
        'cer': rate(totals['all']), 'cer_cjk': rate(totals['cjk']), 'cer_alnum': rate(totals['alnum']),
        'n_cjk': counts['cjk'], 'n_alnum': counts['alnum'],
        'sub': ops[0] / chars if chars else None, 'del': ops[1] / chars if chars else None,
        'ins': ops[2] / chars if chars else None,
        'sentence_accuracy': overall.get('sentence_accuracy'), 'missed_speech': overall.get('missed_speech'),
        'latency_ms_median': overall.get('latency_ms_median'), 'latency_ms_p95': overall.get('latency_ms_p95'),
        'rtf_median': overall.get('rtf_median'), 'peak_memory_mb': summary.get('peak_memory_mb'),
        'load_time_ms': summary.get('load_time_ms'),
    }


def pct(value) -> str:
    return '—' if value is None else f'{value * 100:.2f}%'


def num(value, digits: int = 0) -> str:
    return '—' if value is None else f'{value:.{digits}f}'


def table(dataset: Path) -> str:
    runs = sorted(p for p in dataset.iterdir() if (p / 'summary.json').exists())
    rows = sorted((analyse(run) for run in runs), key=lambda r: (r['cer'] is None, r['cer']))
    if not rows:
        return f'### {dataset.name}\n\n（無結果）\n'
    first = rows[0]
    lines = [
        f'### {dataset.name}',
        '',
        f"{first['count']} 句；其中純中文 {first['n_cjk']} 句、標註含英數 {first['n_alnum']} 句。依 CER 由低至高排列。",
        '',
        '| 執行 | CER | 純中文句 CER | 含英數句 CER | 替換 | 刪除 | 插入 | 整句正確率 | 延遲中位數 ms | 延遲 P95 ms | RTF | 峰值記憶體 MB | 載入 s |',
        '|---|---|---|---|---|---|---|---|---|---|---|---|---|',
    ]
    for r in rows:
        lines.append('| ' + ' | '.join([
            r['run'], pct(r['cer']), pct(r['cer_cjk']), pct(r['cer_alnum']), pct(r['sub']), pct(r['del']),
            pct(r['ins']), pct(r['sentence_accuracy']), num(r['latency_ms_median']), num(r['latency_ms_p95']),
            num(r['rtf_median'], 3), num(r['peak_memory_mb']),
            num(r['load_time_ms'] / 1000 if r['load_time_ms'] else None, 1)]) + ' |')
        if r['errors'] or r['missed_speech']:
            lines.append(f"| ↳ {r['run']}：執行錯誤 {r['errors']} 句、有語音但未輸出文字 {r['missed_speech']} 句 | | | | | | | | | | | | |")
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    print('\n'.join(table(Path(arg)) for arg in sys.argv[1:]))
