"""Score every text, set thresholds on calibration humans, report TPR@FPR and ROC AUC."""

import csv
import math

from sklearn.metrics import roc_auc_score

from .attacks import attack_path, synonym_name
from .config import SCHEMES
from .greenlist import GreenList
from .synthid import SynthIDDetector
from .utils import read_jsonl, write_jsonl


def threshold_at_fpr(negative_scores, target_fpr):
    """Lowest threshold whose rule `score > threshold` flags at most target_fpr of negatives."""
    ranked = sorted(negative_scores, reverse=True)
    allowed = int(math.floor(target_fpr * len(ranked) + 1e-9))
    return ranked[min(allowed, len(ranked) - 1)]


def rate_above(scores, threshold):
    return sum(s > threshold for s in scores) / len(scores)


def wilson_interval(p, n, z=1.96):
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def make_detectors(cfg):
    """Detectors work from raw text: whoever checks a document has no token ids."""
    from transformers import AutoConfig, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(cfg.model)
    greenlist = GreenList(AutoConfig.from_pretrained(cfg.model).vocab_size, cfg.gamma, cfg.hash_key)
    synthid = SynthIDDetector(cfg)

    def encode(text):
        return tokenizer(text, add_special_tokens=False)["input_ids"]

    return {
        "greenlist": lambda text: greenlist.detect(encode(text))["z"],
        "synthid": lambda text: synthid.detect(encode(text))["z"],
    }, greenlist


def evaluate_scheme(cfg, run_dir, scheme, score):
    data = read_jsonl(run_dir / "data.jsonl")
    human = {s: [score(ex["human_text"]) for ex in data if ex["split"] == s]
             for s in ("calib", "test")}
    threshold = threshold_at_fpr(human["calib"], cfg.target_fpr)

    attacks = [("none", 0.0, run_dir / "generations" / f"{scheme}.jsonl")]
    attacks += [(synonym_name(r), r, attack_path(run_dir, scheme, synonym_name(r)))
                for r in cfg.synonym_rates]
    attacks += [("backtranslation", None, attack_path(run_dir, scheme, "backtranslation"))]

    metrics, raw = [], []
    raw += [{"scheme": scheme, "set": f"human_{s}", "score": v} for s in human for v in human[s]]
    unmarked = [score(r["text"]) for r in read_jsonl(run_dir / "generations" / "none.jsonl")
                if r["split"] == "test"]
    raw += [{"scheme": scheme, "set": "unwatermarked_model", "score": v} for v in unmarked]

    for name, strength, path in attacks:
        rows = read_jsonl(path)
        if name == "none":
            rows = [r for r in rows if r["split"] == "test"]
        if not rows:
            print(f"evaluate[{scheme}]: no texts for '{name}', skipped")
            continue
        if len(rows) != cfg.n_test:
            raise RuntimeError(f"{path.name}: {len(rows)}/{cfg.n_test} test texts, finish that stage")
        scores = [score(r["text"]) for r in rows]
        raw += [{"scheme": scheme, "set": name, "id": r["id"], "score": s}
                for r, s in zip(rows, scores)]
        tpr = rate_above(scores, threshold)
        low, high = wilson_interval(tpr, len(scores))
        achieved = [r["achieved"] for r in rows if "achieved" in r]
        metrics.append({
            "scheme": scheme,
            "attack": name,
            "requested_strength": strength,
            "achieved_strength": sum(achieved) / len(achieved) if achieved else strength,
            "n": len(scores),
            "threshold": threshold,
            "tpr": tpr,
            "tpr_ci_low": low,
            "tpr_ci_high": high,
            "auc": roc_auc_score([0] * len(human["test"]) + [1] * len(scores),
                                 human["test"] + scores),
            "fpr_test_human": rate_above(human["test"], threshold),
            "fpr_unwatermarked_model": rate_above(unmarked, threshold) if unmarked else None,
        })
    return metrics, raw


def evaluate_all(cfg, run_dir):
    detectors, _ = make_detectors(cfg)
    metrics, raw = [], []
    for scheme in SCHEMES:
        if not (run_dir / "generations" / f"{scheme}.jsonl").exists():
            continue
        m, r = evaluate_scheme(cfg, run_dir, scheme, detectors[scheme])
        metrics += m
        raw += r
    if not metrics:
        raise RuntimeError("nothing to evaluate")

    results = run_dir / "results"
    results.mkdir(exist_ok=True)
    write_jsonl(results / "scores.jsonl", raw)
    with open(results / "metrics.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)

    print(f"\n{'scheme':<10} {'attack':<16} {'achieved':>8} {'TPR':>6} {'95% CI':>15} "
          f"{'AUC':>6} {'FPR(test)':>9}")
    for m in metrics:
        achieved = "-" if m["achieved_strength"] is None else f"{m['achieved_strength']:.3f}"
        ci = f"[{m['tpr_ci_low']:.3f},{m['tpr_ci_high']:.3f}]"
        print(f"{m['scheme']:<10} {m['attack']:<16} {achieved:>8} {m['tpr']:>6.3f} {ci:>15} "
              f"{m['auc']:>6.3f} {m['fpr_test_human']:>9.3f}")
