"""E65 helper: download the two embedders and Qwen2-7B (ungated only; any gated/licence error -> SKIP)."""
from huggingface_hub import snapshot_download
for repo in ("intfloat/e5-mistral-7b-instruct", "Alibaba-NLP/gte-Qwen2-7B-instruct", "Qwen/Qwen2-7B"):
    try:
        p = snapshot_download(repo, allow_patterns=["*.json", "*.safetensors", "*.py", "*.txt", "tokenizer*", "*.model", "*.tiktoken", "*.md"])
        print("OK", repo, p, flush=True)
    except Exception as e:
        print("SKIP", repo, type(e).__name__, str(e)[:300], flush=True)
