"""E50: check each model is not gated, then download it to the /coc HF cache.  Gated models are skipped and reported."""
import sys
from huggingface_hub import HfApi, snapshot_download
REPOS = ["google/siglip2-so400m-patch14-384", "Qwen/Qwen2.5-VL-7B-Instruct", "llava-hf/llava-onevision-qwen2-7b-ov-hf"]
api = HfApi()
for r in REPOS:
    info = api.model_info(r)
    print(r, "gated =", info.gated, "license =", getattr(info, "card_data", None) and info.card_data.get("license"), flush=True)
    if info.gated:
        print("SKIP (gated):", r, flush=True); continue
    p = snapshot_download(r, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja", "tokenizer*"])
    print("downloaded", p, flush=True)
