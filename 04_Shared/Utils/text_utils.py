"""ASR 文字後處理：所有 adapter 經過相同步驟，避免後處理差異影響比較。"""
import re
from typing import Callable, Optional

_TAG = re.compile(r'<\|[^|>]*\|>')   # SenseVoice / Whisper 特殊標記，例：<|zh|><|NEUTRAL|>


def strip_tags(text: str) -> str:
    return _TAG.sub('', text)


def extract_tags(text: str) -> list[str]:
    return [t[2:-2] for t in _TAG.findall(text)]


def make_converter(variant: Optional[str]) -> Callable[[str], str]:
    """回傳簡轉繁函式。variant 為 OpenCC 設定名稱（預設 s2tw：逐字轉換，不改寫詞彙）。"""
    if not variant:
        return lambda text: text
    try:
        from opencc import OpenCC
    except ImportError as exc:
        raise RuntimeError(
            'Chinese conversion needs OpenCC: pip install opencc-python-reimplemented '
            '(or set chinese_variant=None)') from exc
    try:
        converter = OpenCC(variant)
    except Exception:  # 官方 OpenCC 套件舊版需要 .json 副檔名
        converter = OpenCC(variant + '.json')
    return converter.convert
