"""E56 helper: download Qwen2.5-7B and Mistral-7B-v0.1 only if ungated (no license acceptance)."""
import os, sys
from huggingface_hub import snapshot_download
for repo in ("Qwen/Qwen2.5-7B", "mistralai/Mistral-7B-v0.1"):
    try:
        p = snapshot_download(repo, allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "tokenizer*"])
        print("OK", repo, p, flush=True)
    except Exception as e:
        print("SKIP", repo, type(e).__name__, str(e)[:200], flush=True)
