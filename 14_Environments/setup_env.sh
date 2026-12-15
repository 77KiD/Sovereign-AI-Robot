#!/usr/bin/env bash
# 建立單一模型的獨立環境：bash 14_Environments/setup_env.sh <模型> [PyTorch 索引網址]
# 模型：whisper / sensevoice / zipformer / wenet / wenet2
# GPU 範例：bash 14_Environments/setup_env.sh whisper https://download.pytorch.org/whl/cu124
set -euo pipefail
MODEL="${1:?usage: setup_env.sh <model> [torch-index-url]}"
TORCH_INDEX="${2:-}"
HERE="$(cd "$(dirname "$0")" && pwd)"
VENV="$HERE/../.venvs/$MODEL"
"${PYTHON:-python3}" -m venv "$VENV"
"$VENV/bin/python" -m pip install --upgrade pip
if [ -n "$TORCH_INDEX" ] && [ "$MODEL" != zipformer ]; then
  "$VENV/bin/python" -m pip install torch torchaudio --index-url "$TORCH_INDEX"
fi
"$VENV/bin/python" -m pip install -r "$HERE/$MODEL/requirements.txt"
"$VENV/bin/python" "$HERE/check_env.py" "$MODEL"
