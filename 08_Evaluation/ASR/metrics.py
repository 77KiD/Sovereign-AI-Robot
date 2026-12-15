import unicodedata


def normalize_for_cer(text: str) -> str:
    """CER 前的共同正規化：NFKC（全形轉半形）、轉小寫、移除標點與空白。

    不處理數字寫法（3 與 三）及簡繁差異；簡繁由共同介面統一，數字寫法待資料集規範。
    """
    text = unicodedata.normalize('NFKC', text).lower()
    return ''.join(c for c in text if unicodedata.category(c)[0] not in 'PZSC')


def edit_distance(a: str, b: str) -> int:
    row = list(range(len(b)+1))
    for i, x in enumerate(a, 1):
        new = [i]
        for j, y in enumerate(b, 1):
            new.append(min(new[-1]+1, row[j]+1, row[j-1]+(x != y)))
        row = new
    return row[-1]

def cer(reference: str, hypothesis: str) -> float:
    if not reference:
        raise ValueError('Empty reference: evaluate separately')
    return edit_distance(reference, hypothesis)/len(reference)

def rtf(process_seconds: float, audio_seconds: float) -> float:
    if audio_seconds <= 0 or process_seconds < 0:
        raise ValueError('Invalid duration')
    return process_seconds/audio_seconds
