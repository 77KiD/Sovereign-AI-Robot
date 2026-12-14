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
