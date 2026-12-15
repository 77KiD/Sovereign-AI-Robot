"""WeNet adapter（U2：共用 Encoder，CTC prefix beam search + Attention 重新評分）。

依據 wenet/cli/model.py 的 load_model() 與 wenet/models/transformer/asr_model.py 的
decode(methods, speech, speech_lengths, beam_size, ctc_weight, reverse_weight, context_graph)。
本類別固定 reverse_weight=0 且不使用語境偏置，對應 WeNet（2021）論文的雙階段解碼；
WeNet 2.0 的雙向重評與語境偏置見 wenet2/adapter.py。
Python 套件為整段解碼；原生串流需 runtime（C++），不在此 adapter 範圍。
"""
from pathlib import Path

from Interfaces.asr_interface import ASRCapabilities, ASRInterface, RawOutput


class WenetAdapter(ASRInterface):
    name = 'wenet'
    capabilities = ASRCapabilities(decoding='ctc+rescoring', token_timestamps=True)
    method = 'attention_rescoring'
    defaults = {'beam_size': 10, 'ctc_weight': 0.5, 'reverse_weight': 0.0}

    def _load(self) -> None:
        import wenet
        self._model = wenet.load_model(self.config.model_name or 'wenetspeech', device=self.config.device)
        self._model.eval()
        self._context_graph = self._build_context_graph()

    def _build_context_graph(self):
        return None

    def _decode_options(self) -> dict:
        return {**self.defaults, **self.config.options, 'reverse_weight': 0.0}

    def _infer(self, audio_path: Path) -> RawOutput:
        import torch
        model = self._model
        device = next(model.parameters()).device
        speech = model.compute_feature(str(audio_path)).to(device)
        lengths = torch.tensor([speech.size(0)], device=device)
        with torch.no_grad():
            results = model.decode([self.method], speech.unsqueeze(0), lengths,
                                   context_graph=self._context_graph, **self._decode_options())
        best = results[self.method][0]
        text = model.tokenizer.detokenize(best.tokens)[0]
        return RawOutput(text=text, extras={'confidence': best.confidence, 'times': best.times})

    def _release(self) -> None:
        del self._model
        if self.config.device.startswith('cuda'):
            import torch
            torch.cuda.empty_cache()
