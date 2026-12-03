"""C4 RealNewsLike prompts and human continuations, split into calibration and test."""

import random

from .utils import read_jsonl, write_jsonl


def make_example(text, tokenizer, cfg):
    """Cut an article into (BOS + prompt, real continuation). None if too short."""
    ids = tokenizer(text, truncation=True, max_length=2048)["input_ids"]
    start = cfg.prompt_tokens + (1 if ids and ids[0] == tokenizer.bos_token_id else 0)
    if len(ids) < start + cfg.human_tokens:
        return None
    human_ids = ids[start:start + cfg.human_tokens]
    return {
        "prompt_ids": ids[:start],
        "prompt_text": decode(tokenizer, ids[:start]),
        "human_text": decode(tokenizer, human_ids[:cfg.gen_tokens]),
        "human_text_long": decode(tokenizer, human_ids),
    }


def decode(tokenizer, ids):
    return tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)


def assign_splits(examples, cfg):
    """Shuffle with a fixed seed, then the first n_calib are calibration."""
    order = list(range(len(examples)))
    random.Random(cfg.seed).shuffle(order)
    out = []
    for new_id, old in enumerate(order):
        split = "calib" if new_id < cfg.n_calib else "test"
        out.append({"id": new_id, "split": split, **examples[old]})
    return out


def prepare_data(cfg, run_dir):
    path = run_dir / "data.jsonl"
    n = cfg.n_calib + cfg.n_test
    if len(read_jsonl(path)) == n:
        print(f"data: already prepared ({n} examples)")
        return

    from datasets import load_dataset
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(cfg.model)
    stream = load_dataset("allenai/c4", "realnewslike", split="train", streaming=True)

    examples, seen = [], set()
    for record in stream:
        example = make_example(record["text"], tokenizer, cfg)
        if example is None or example["prompt_text"] in seen:
            continue
        seen.add(example["prompt_text"])
        examples.append(example)
        if len(examples) == n:
            break
    if len(examples) < n:
        raise RuntimeError(f"only found {len(examples)} long-enough articles, need {n}")

    write_jsonl(path, assign_splits(examples, cfg))
    print(f"data: wrote {cfg.n_calib} calibration + {cfg.n_test} test examples")
