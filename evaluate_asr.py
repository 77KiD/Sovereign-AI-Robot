"""以共同介面在共用測試集上評估一種 ASR 方法。

輸出：<out>/results.jsonl（每筆辨識結果與標註）、<out>/summary.json（指標與執行環境）。
未指定的參數沿用 04_Shared/Config/system.yaml 的 asr 區段。
範例：python evaluate_asr.py 05_Datasets/ASR_Commands/manifest.jsonl --model whisper --model-name small
"""
import argparse
import json
import math
import platform
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / '04_Shared'), str(ROOT / '03_Modules'), str(ROOT / '08_Evaluation')]

from ASR.dataset import check_manifest, load_manifest  # noqa: E402
from ASR.metrics import edit_distance, normalize_for_cer  # noqa: E402
from ASR.registry import ADAPTERS, create  # noqa: E402
from Config.loader import asr_config, load_config  # noqa: E402
from Utils.json_validator import validate  # noqa: E402

PACKAGES = ('torch', 'openai-whisper', 'funasr', 'sherpa-onnx', 'wenet', 'onnxruntime', 'numpy',
            'opencc-python-reimplemented')


def environment() -> dict:
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=ROOT, capture_output=True, text=True)
    info = {'python': platform.python_version(), 'platform': platform.platform(),
            'processor': platform.processor() or platform.machine(), 'packages': versions,
            'git_commit': commit.stdout.strip() or None}
    try:
        import torch
        info['cuda'] = torch.cuda.is_available()
        if info['cuda']:
            info['gpu'] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return info


def peak_memory_mb():
    """本行程的峰值常駐記憶體（MB）；含模型與執行環境。無法取得時回傳 None。"""
    try:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak / 2**20 if sys.platform == 'darwin' else peak / 1024
    except ImportError:      # Windows 無 resource 模組
        try:
            import psutil
            return psutil.Process().memory_info().peak_wset / 2**20
        except (ImportError, AttributeError):
            return None


def percentile(values: list, q: float) -> float:
    """最近序位法（nearest-rank）百分位數。"""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(len(ordered) * q / 100) - 1)]


def summarize(rows: list[dict]) -> dict:
    """rows：每筆含 category、text（標註）、keywords 與 result（共同介面輸出）。"""
    def group_metrics(group: list[dict]) -> dict:
        speech = [r for r in group if r['category'] != 'negative']
        negative = [r for r in group if r['category'] == 'negative']
        out = {'count': len(group), 'errors': sum(r['result']['status'] == 'error' for r in group)}
        if speech:
            edits = chars = exact = 0
            for r in speech:
                ref, hyp = normalize_for_cer(r['text']), normalize_for_cer(r['result']['text'])
                edits += edit_distance(ref, hyp)
                chars += len(ref)
                exact += ref == hyp
            out['cer'] = edits / chars if chars else None
            out['sentence_accuracy'] = exact / len(speech)
            out['missed_speech'] = sum(r['result']['status'] != 'success' for r in speech)
            with_keywords = [r for r in speech if r.get('keywords')]
            if with_keywords:
                out['keyword_accuracy'] = sum(
                    all(k in r['result']['text'] for k in r['keywords']) for r in with_keywords) / len(with_keywords)
        if negative:
            out['false_accept_rate'] = sum(r['result']['status'] == 'success' for r in negative) / len(negative)
        timed = [r['result'] for r in group if 'rtf' in r['result']]
        if timed:
            out['rtf_median'] = statistics.median(t['rtf'] for t in timed)
            out['rtf_p95'] = percentile([t['rtf'] for t in timed], 95)
            out['rtf_max'] = max(t['rtf'] for t in timed)
            out['latency_ms_median'] = statistics.median(t['latency_ms'] for t in timed)
            out['latency_ms_p95'] = percentile([t['latency_ms'] for t in timed], 95)
            out['latency_ms_max'] = max(t['latency_ms'] for t in timed)
        return out

    by_category = defaultdict(list)
    for row in rows:
        by_category[row['category']].append(row)
    return {'overall': group_metrics(rows),
            'by_category': {name: group_metrics(group) for name, group in sorted(by_category.items())}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--model', choices=sorted(ADAPTERS))
    parser.add_argument('--model-name')
    parser.add_argument('--device')
    parser.add_argument('--hotwords', nargs='*')
    parser.add_argument('--option', action='append', default=[], metavar='KEY=VALUE',
                        help='模型專屬參數，可重複；值以 JSON 解析，失敗則視為字串')
    parser.add_argument('--warmup', type=int, default=1, help='計時前以第一筆音訊暖機的次數')
    parser.add_argument('--limit', type=int, help='只評估前 N 筆（試跑用）')
    parser.add_argument('--out', type=Path, help='預設 09_Results/ASR/<模型>_<時間>/')
    args = parser.parse_args()

    problems = check_manifest(args.manifest)
    if problems:
        sys.exit('Manifest problems:\n' + '\n'.join(problems))
    items = load_manifest(args.manifest)[:args.limit]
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

    rows = []
    with create(name, config) as asr:
        for _ in range(args.warmup if items else 0):
            asr.transcribe(args.manifest.parent / items[0]['wav'])
        for item in items:
            result = asr.transcribe(args.manifest.parent / item['wav'], request_id=item['id'])
            validate(result, 'asr_result')
            rows.append({**item, 'result': result})
        load_time_ms = asr.load_time_ms
        peak_mb = peak_memory_mb()

    out = args.out or ROOT / '09_Results/ASR' / f"{name}_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    (out / 'results.jsonl').write_text(
        ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
    summary = {'adapter': name, 'config': vars(config), 'manifest': str(args.manifest), 'warmup': args.warmup,
               'load_time_ms': load_time_ms, 'peak_memory_mb': peak_mb, 'environment': environment(), **summarize(rows)}
    (out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: summary[k] for k in ('adapter', 'peak_memory_mb', 'overall')}, ensure_ascii=False, indent=2))
    print(f'Written to {out}')


if __name__ == '__main__':
    main()
