import re
from pathlib import Path

# Values accepted by transformers' `attn_implementation` argument of
# `AutoModelForCausalLM.from_pretrained` (see src/train.py).
VALID_ATTN_IMPLEMENTATIONS = {"eager", "sdpa", "flash_attention_2"}


def test_train_sh_uses_valid_attn_implementation():
    train_sh = (Path(__file__).resolve().parent.parent / "train.sh").read_text()
    match = re.search(r'--attn_implementation\s+"([^"]+)"', train_sh)
    assert match is not None, "train.sh must set --attn_implementation"
    assert match.group(1) in VALID_ATTN_IMPLEMENTATIONS
