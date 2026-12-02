"""Smaller image batches for 12 GB cards: V.embed with the same computation as e8_vision.embed but chunks of `bs` (outputs identical up to float reduction order)."""
import numpy as np
import torch
from PIL import Image
import e8_vision as V


def patch(bs):
    def embed(m, ims, dev):
        mod, size, mean, std, kind = m
        out = {}
        with torch.no_grad():
            for s in range(0, len(ims), bs):
                x = np.stack([(np.asarray(im.resize((size, size), Image.BICUBIC), np.float32) / 255 - mean) / std for im in ims[s:s + bs]])
                o = mod(pixel_values=torch.from_numpy(x).permute(0, 3, 1, 2).to(dev), output_hidden_states=True)
                hs = o.hidden_states
                L = len(hs) - 1
                for li in sorted({L // 4, L // 2, (3 * L) // 4, L}):
                    out.setdefault(f"L{li}", []).append(hs[li].mean(1).float().cpu().numpy())
                out.setdefault("pooled", []).append(o.pooler_output.float().cpu().numpy())
        return {k: np.concatenate(v) for k, v in out.items()}
    V.embed = embed
