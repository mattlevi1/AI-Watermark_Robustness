"""Generate continuations: unwatermarked, green-list, and SynthID-Text."""

import time
import zlib

import torch

from .config import CONDITIONS
from .data import decode
from .greenlist import GreenList, GreenListLogitsProcessor
from .synthid import PortableSynthID
from .utils import append_jsonl, get_device, read_jsonl


def load_model(cfg):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = get_device()
    dtype = torch.float32 if device == "cpu" else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(cfg.model)
    model = AutoModelForCausalLM.from_pretrained(cfg.model, dtype=dtype).to(device).eval()
    return model, tokenizer, device


@torch.no_grad()
def generate_batch(model, tokenizer, prompt_ids, condition, cfg, greenlist):
    """Pure multinomial sampling of exactly cfg.gen_tokens tokens per prompt."""
    device = model.device
    inputs = torch.tensor(prompt_ids, device=device)  # all prompts share one length
    processors = []
    if condition == "greenlist":
        processors.append(GreenListLogitsProcessor(greenlist, cfg.delta))
    elif condition == "synthid":
        processors.append(PortableSynthID(cfg, device))  # stateful: new one per batch
    out = model.generate(
        input_ids=inputs,
        attention_mask=torch.ones_like(inputs),
        do_sample=True,
        temperature=1.0,
        top_k=0,
        top_p=1.0,
        min_new_tokens=cfg.gen_tokens,
        max_new_tokens=cfg.gen_tokens,
        logits_processor=processors,
        pad_token_id=tokenizer.pad_token_id,
    )
    return out[:, inputs.shape[1]:].tolist()


def generate_all(cfg, run_dir, batch_size, conditions=CONDITIONS):
    data = read_jsonl(run_dir / "data.jsonl")
    if not data:
        raise RuntimeError("run the data stage first")

    model = None
    for condition in conditions:
        path = run_dir / "generations" / f"{condition}.jsonl"
        done = {row["id"] for row in read_jsonl(path)}
        todo = [ex for ex in data if ex["id"] not in done]
        if not todo:
            print(f"generate[{condition}]: complete")
            continue
        if model is None:
            model, tokenizer, device = load_model(cfg)
            greenlist = GreenList(model.config.vocab_size, cfg.gamma, cfg.hash_key)
            print(f"generate: {cfg.model} on {device}")

        start = time.time()
        for i in range(0, len(todo), batch_size):
            batch = todo[i:i + batch_size]
            torch.manual_seed(cfg.seed + zlib.crc32(f"{condition}:{batch[0]['id']}".encode()))
            outputs = generate_batch(
                model, tokenizer, [ex["prompt_ids"] for ex in batch], condition, cfg, greenlist
            )
            append_jsonl(path, [
                {"id": ex["id"], "split": ex["split"], "token_ids": ids,
                 "text": decode(tokenizer, ids)}
                for ex, ids in zip(batch, outputs)
            ])
            n = i + len(batch)
            eta = (time.time() - start) / n * (len(todo) - n) / 60
            print(f"generate[{condition}]: {n}/{len(todo)}  ~{eta:.0f} min left", flush=True)
