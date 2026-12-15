"""JSON 驗證工具：以 04_Shared/Schemas 內的 JSON Schema 檢查模組輸出。

命令列：python 04_Shared/Utils/json_validator.py asr_result 結果.json [結果.jsonl ...]
.jsonl 檔逐行驗證；全部通過時結束代碼為 0，否則為 1。
"""
import json
from functools import lru_cache
from pathlib import Path

import jsonschema

SCHEMA_DIR = Path(__file__).resolve().parents[1] / 'Schemas'


@lru_cache(maxsize=None)
def _validator(schema_name: str) -> jsonschema.Draft202012Validator:
    schema = json.loads((SCHEMA_DIR / f'{schema_name}.schema.json').read_text(encoding='utf-8'))
    jsonschema.Draft202012Validator.check_schema(schema)
    return jsonschema.Draft202012Validator(schema)


def validation_errors(data, schema_name: str) -> list[str]:
    """回傳錯誤訊息清單（「欄位路徑: 原因」）；空清單表示通過。"""
    errors = sorted(_validator(schema_name).iter_errors(data), key=lambda e: list(e.absolute_path))
    return [f"{'/'.join(map(str, e.absolute_path)) or '(root)'}: {e.message}" for e in errors]


def validate(data, schema_name: str) -> None:
    errors = validation_errors(data, schema_name)
    if errors:
        raise ValueError(f'{schema_name} validation failed: ' + '; '.join(errors))


def validate_file(path: Path, schema_name: str) -> list[str]:
    """驗證 .json（單一物件）或 .jsonl（每行一個物件）；錯誤訊息含行號。"""
    text = Path(path).read_text(encoding='utf-8')
    if Path(path).suffix != '.jsonl':
        try:
            return validation_errors(json.loads(text), schema_name)
        except json.JSONDecodeError as exc:
            return [f'invalid JSON: {exc}']
    errors = []
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            errors += [f'line {number}: {e}' for e in validation_errors(json.loads(line), schema_name)]
        except json.JSONDecodeError as exc:
            errors.append(f'line {number}: invalid JSON: {exc}')
    return errors


if __name__ == '__main__':
    import argparse
    import sys
    parser = argparse.ArgumentParser(description='以 JSON Schema 驗證模組輸出')
    parser.add_argument('schema', help='Schema 名稱，例：asr_result')
    parser.add_argument('files', nargs='+', type=Path)
    args = parser.parse_args()
    failed = False
    for file in args.files:
        problems = validate_file(file, args.schema)
        failed |= bool(problems)
        print(f"{'FAIL' if problems else 'OK  '} {file}")
        for problem in problems:
            print(f'     {problem}')
    sys.exit(1 if failed else 0)
