#!/usr/bin/env bash
# Create .venv with torch + transformers and pre-download the three Pythia models.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
if [ ! -d .venv ]; then
  "$PY" -m venv .venv
fi
source .venv/bin/activate
pip install -q --upgrade pip
if ! python -c "import torch" 2>/dev/null; then
  pip install -q torch
fi
pip install -q -r requirements.txt
python - <<'EOF'
import torch, transformers
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), "transformers", transformers.__version__)
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"gpu{i}: {p.name} {p.total_memory/2**30:.0f} GiB bf16={torch.cuda.is_bf16_supported()}")
from transformers import AutoTokenizer, GPTNeoXForCausalLM
for s in ("70m", "160m", "410m"):
    AutoTokenizer.from_pretrained(f"EleutherAI/pythia-{s}")
    GPTNeoXForCausalLM.from_pretrained(f"EleutherAI/pythia-{s}")
    print("cached pythia", s)
EOF
