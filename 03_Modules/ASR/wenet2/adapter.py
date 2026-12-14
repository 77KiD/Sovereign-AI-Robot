"""WeNet 2.0 adapter（U2++：雙向 Attention 重新評分 + 語境偏置）。

與 WeNet adapter 共用推論流程，差異：
- reverse_weight > 0：加入由右至左解碼器的評分（需 U2++ 權重，例：wenetspeech）。
- hotwords：以 wenet.utils.context_graph.ContextGraph 在 CTC 搜尋階段加分。
n-gram 語言模型與 WFST 解碼屬 runtime（C++），不在此 Python adapter 範圍。
"""
import tempfile
from pathlib import Path

from Interfaces.asr_interface import ASRCapabilities
from ASR.wenet.adapter import WenetAdapter


class Wenet2Adapter(WenetAdapter):
    name = 'wenet2'
    capabilities = ASRCapabilities(decoding='ctc+rescoring', hotwords='biasing', token_timestamps=True)
    defaults = {'beam_size': 10, 'ctc_weight': 0.5, 'reverse_weight': 0.3}

    def _build_context_graph(self):
        if not self.config.hotwords:
            return None
        from wenet.utils.context_graph import ContextGraph
        score = self.config.options.get('context_score', 6.0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'context.txt'
            path.write_text('\n'.join(self.config.hotwords) + '\n', encoding='utf-8')
            return ContextGraph(str(path), self._model.tokenizer.symbol_table, None, score)

    def _decode_options(self) -> dict:
        opts = {**self.defaults, **self.config.options}
        opts.pop('context_score', None)
        return opts
