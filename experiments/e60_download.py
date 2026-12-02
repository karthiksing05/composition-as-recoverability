"""E60 helper: download Mamba-2.8b-hf and LLaDA-8B-Base (ungated only; any gated/licence error -> SKIP)."""
from huggingface_hub import snapshot_download
for repo, pats in (("state-spaces/mamba-2.8b-hf", ["*.json", "*.safetensors", "*.txt", "tokenizer*", "*.model"]),
                   ("GSAI-ML/LLaDA-8B-Base", ["*.json", "*.safetensors", "*.py", "*.txt", "tokenizer*", "*.model"])):
    try:
        p = snapshot_download(repo, allow_patterns=pats)
        print("OK", repo, p, flush=True)
    except Exception as e:
        print("SKIP", repo, type(e).__name__, str(e)[:300], flush=True)
