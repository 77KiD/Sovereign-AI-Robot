from abc import ABC, abstractmethod
from pathlib import Path

class ASRInterface(ABC):
    @abstractmethod
    def load_model(self) -> None: ...

    @abstractmethod
    def transcribe(self, audio_path: Path) -> dict: ...

    @abstractmethod
    def release(self) -> None: ...
