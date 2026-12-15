"""ASR 共同介面。

五種候選方法（Whisper、SenseVoice-Small、Zipformer、WeNet、WeNet 2.0）皆以 adapter
繼承 ASRInterface。共同流程（WAV 檢查、計時、文字後處理、錯誤轉換、輸出欄位）集中
在 transcribe()，adapter 只實作 _load() / _infer() / _release()，確保比較條件一致。
輸出符合 04_Shared/Schemas/asr_result.schema.json。
"""
from __future__ import annotations

import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from Utils.audio_utils import audio_stats, validate_wav
from Utils.text_utils import make_converter, strip_tags

SCHEMA_VERSION = '1.1'


@dataclass
class ASRConfig:
    """各 adapter 共用設定；模型專屬參數放 options。"""
    model_name: str = ''            # 權重名稱或本機路徑，空字串表示 adapter 預設
    device: str = 'cpu'             # 'cpu' 或 'cuda'
    language: str = 'zh'
    hotwords: list[str] = field(default_factory=list)   # 領域詞彙，例：齒輪、夾爪、復歸
    chinese_variant: Optional[str] = 's2tw'             # OpenCC 設定；None 表示不轉換
    min_rms_dbfs: Optional[float] = None                # 音量門檻；低於則回傳 no_speech，不呼叫模型
    options: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ASRCapabilities:
    """各方法的固有差異，供評估與選型時記錄，不影響共同輸出格式。"""
    decoding: str                   # autoregressive / ctc / transducer / ctc+rescoring
    streaming: bool = False         # 此 adapter 是否提供原生串流（非僅模型理論上支援）
    hotwords: str = 'none'          # none / prompt（軟性提示）/ biasing（解碼加權）
    token_timestamps: bool = False


@dataclass
class RawOutput:
    """adapter 的 _infer() 回傳值：模型原始文字加上選填資訊。"""
    text: str
    no_speech: bool = False
    language: Optional[str] = None
    segments: list[dict] = field(default_factory=list)
    extras: dict[str, Any] = field(default_factory=dict)


class ASRInterface(ABC):
    name: str = 'unnamed'
    capabilities: ASRCapabilities

    def __init__(self, config: Optional[ASRConfig] = None,
                 converter: Optional[Callable[[str], str]] = None) -> None:
        self.config = config or ASRConfig()
        self._converter = converter
        self._loaded = False
        self.load_time_ms: Optional[float] = None

    # ---- adapter 必須實作 ----
    @abstractmethod
    def _load(self) -> None: ...

    @abstractmethod
    def _infer(self, audio_path: Path) -> RawOutput: ...

    def _release(self) -> None:
        """釋放模型與 GPU 記憶體；預設不做事。"""

    # ---- 共同流程 ----
    def load_model(self) -> None:
        if self._loaded:
            return
        start = time.perf_counter()
        if self._converter is None:
            self._converter = make_converter(self.config.chinese_variant)
        self._load()
        self.load_time_ms = (time.perf_counter() - start) * 1000
        self._loaded = True

    def release(self) -> None:
        if self._loaded:
            self._release()
            self._loaded = False

    def __enter__(self) -> 'ASRInterface':
        self.load_model()
        return self

    def __exit__(self, *exc) -> None:
        self.release()

    def transcribe(self, audio_path: Path, request_id: Optional[str] = None) -> dict:
        """辨識單一語句（整段 WAV），永遠回傳符合 Schema 的 dict，不拋出例外。

        latency_ms 涵蓋音量檢查、特徵擷取、推論與文字後處理，不含模型載入。
        """
        result: dict[str, Any] = {
            'schema_version': SCHEMA_VERSION,
            'request_id': request_id or uuid.uuid4().hex,
            'status': 'error',
            'text': '',
            'is_final': True,
            'model': self.name,
        }
        try:
            if not self._loaded:
                raise RuntimeError('Model not loaded: call load_model() first')
            audio_path = Path(audio_path)
            validate_wav(audio_path)
            start = time.perf_counter()
            stats = audio_stats(audio_path)
            duration = stats['duration_s']
            gate = self.config.min_rms_dbfs
            if gate is not None and stats['rms_dbfs'] < gate:
                raw = RawOutput(text='', no_speech=True, extras={'skipped': 'below_min_rms_dbfs'})
            else:
                raw = self._infer(audio_path)
            text = self._converter(strip_tags(raw.text)).strip()
            latency = time.perf_counter() - start
        except Exception as exc:  # 介面約定：錯誤以 status 表示，不中斷下游流程
            result['error'] = {'type': type(exc).__name__, 'message': str(exc)}
            return result

        result.update(
            status='no_speech' if raw.no_speech or not text else 'success',
            text='' if raw.no_speech else text,
            raw_text=raw.text,
            latency_ms=latency * 1000,
            audio_duration_s=duration,
        )
        if duration > 0:
            result['rtf'] = latency / duration
        if raw.language:
            result['language'] = raw.language
        if raw.segments:
            result['segments'] = raw.segments
        if raw.extras:
            result['extras'] = raw.extras
        return result


class StreamingASRInterface(ASRInterface):
    """選用：原生串流方法（WeNet、串流版 Zipformer）在第一階段選型後再實作。

    accept_chunk() 回傳 is_final=False 的暫時結果；finish() 回傳 is_final=True。
    下游語意解析只可使用 is_final=True 的結果。
    """

    @abstractmethod
    def start(self, request_id: Optional[str] = None) -> None: ...

    @abstractmethod
    def accept_chunk(self, pcm16: bytes) -> dict: ...

    @abstractmethod
    def finish(self) -> dict: ...
