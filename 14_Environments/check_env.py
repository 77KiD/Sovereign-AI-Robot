"""檢查模型環境並輸出版本資訊（JSON）：python 14_Environments/check_env.py <模型>

把輸出存成 14_Environments/<模型>/verified_<平台>.json，作為實驗紀錄的環境依據。
匯入失敗時結束代碼為 1。
"""
import importlib
import json
import platform
import sys
from importlib import metadata

IMPORTS = {
    'whisper': ['whisper'],
    'sensevoice': ['funasr'],
    'zipformer': ['sherpa_onnx'],
    'wenet': ['wenet', 'wenet.utils.context_graph'],
    'wenet2': ['wenet', 'wenet.utils.context_graph'],
}
PACKAGES = ['torch', 'torchaudio', 'openai-whisper', 'funasr', 'modelscope', 'sherpa-onnx', 'wenet',
            'onnxruntime', 'numpy', 'scipy', 'opencc-python-reimplemented', 'jsonschema', 'PyYAML']


def main() -> int:
    model = sys.argv[1] if len(sys.argv) > 1 else ''
    if model not in IMPORTS:
        print(f'usage: check_env.py <{"|".join(IMPORTS)}>', file=sys.stderr)
        return 2
    info = {'model': model, 'python': platform.python_version(), 'platform': platform.platform(),
            'packages': {}, 'imports': {}}
    for name in PACKAGES:
        try:
            info['packages'][name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    for module in IMPORTS[model] + ['opencc', 'jsonschema', 'yaml', 'scipy.signal']:
        try:
            importlib.import_module(module)
            info['imports'][module] = 'ok'
        except Exception as exc:  # 匯入時的任何錯誤都要回報
            info['imports'][module] = f'{type(exc).__name__}: {exc}'
    try:
        import torch
        info['cuda_available'] = torch.cuda.is_available()
        if info['cuda_available']:
            info['gpu'] = torch.cuda.get_device_name(0)
            info['cuda_version'] = torch.version.cuda
            info['gpu_memory_gb'] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)
    except ImportError:
        info['cuda_available'] = None
    print(json.dumps(info, ensure_ascii=False, indent=2))
    return 0 if all(v == 'ok' for v in info['imports'].values()) else 1


if __name__ == '__main__':
    sys.exit(main())
