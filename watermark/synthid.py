"""SynthID-Text (Dathathri et al., 2024) via the Hugging Face logits processor.

Detection uses the untrained weighted-mean g-value score, standardised by the
number of scored tokens so texts of different lengths are comparable.
"""

import math

import torch
from transformers.generation.logits_process import SynthIDTextWatermarkLogitsProcessor


class PortableSynthID(SynthIDTextWatermarkLogitsProcessor):
    """The HF processor, but with a device-independent g-value table.

    HF seeds the table with a generator on the target device, and CPU, CUDA and
    MPS generators disagree. Drawing it on the CPU keeps detection portable.
    """

    def __init__(self, cfg, device):
        super().__init__(
            ngram_len=cfg.ngram_len,
            keys=cfg.synthid_keys,
            sampling_table_size=cfg.sampling_table_size,
            sampling_table_seed=cfg.sampling_table_seed,
            context_history_size=cfg.context_history_size,
            device=device,
        )
        generator = torch.Generator().manual_seed(cfg.sampling_table_seed)
        table = torch.randint(0, 2, (cfg.sampling_table_size,), generator=generator)
        self.sampling_table = table.to(device)


def layer_weights(depth):
    """Linearly decreasing weights: early tournament layers carry more signal."""
    return torch.linspace(10.0, 1.0, depth, dtype=torch.float64)


class SynthIDDetector:
    def __init__(self, cfg):
        self.processor = PortableSynthID(cfg, torch.device("cpu"))
        self.ngram_len = cfg.ngram_len

    def detect(self, ids):
        """Score a continuation. Repeated contexts were never watermarked, so skip them."""
        if len(ids) < self.ngram_len:
            return {"z": 0.0, "mean_g": 0.5, "total": 0}
        x = torch.tensor([list(ids)], dtype=torch.long)
        g = self.processor.compute_g_values(x)[0].to(torch.float64)  # (T, depth)
        mask = self.processor.compute_context_repetition_mask(x)[0].to(torch.float64)
        total = int(mask.sum())
        if total == 0:
            return {"z": 0.0, "mean_g": 0.5, "total": 0}
        w = layer_weights(g.shape[1])
        mean_g = float((g @ w * mask).sum() / (total * w.sum()))
        null_sd = 0.5 * math.sqrt(float((w ** 2).sum())) / (float(w.sum()) * math.sqrt(total))
        return {"z": (mean_g - 0.5) / null_sd, "mean_g": mean_g, "total": total}
