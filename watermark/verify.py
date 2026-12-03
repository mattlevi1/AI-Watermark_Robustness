"""Compare our green-list implementation with the published results.

Kirchenbauer et al. (2023): OPT-1.3B, C4 RealNewsLike, multinomial sampling,
T = 200, gamma = 0.25, delta = 2.0. Error rates from Table 2, AUC from Figure 4.
"""

from sklearn.metrics import roc_auc_score

from .evaluate import make_detectors, rate_above
from .utils import read_jsonl

PUBLISHED = {"TPR at z=4": 0.994, "TPR at z=5": 0.988, "FPR at z=4": 0.0, "ROC AUC": 0.998}
TOLERANCE = {"TPR at z=4": 0.02, "TPR at z=5": 0.03, "FPR at z=4": 0.005, "ROC AUC": 0.01}


def verify(cfg, run_dir):
    _, greenlist = make_detectors(cfg)
    data = {ex["id"]: ex for ex in read_jsonl(run_dir / "data.jsonl")}
    marked = read_jsonl(run_dir / "generations" / "greenlist.jsonl")
    if not marked:
        raise RuntimeError("no green-list generations to verify")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(cfg.model)

    # As in the paper: score the generated token ids, seeded by the last prompt token.
    pos = [greenlist.detect(r["token_ids"], prefix_token=data[r["id"]]["prompt_ids"][-1])["z"]
           for r in marked]
    neg = []
    for r in marked:
        ex = data[r["id"]]
        ids = tokenizer(ex["human_text"], add_special_tokens=False)["input_ids"]
        neg.append(greenlist.detect(ids, prefix_token=ex["prompt_ids"][-1])["z"])

    ours = {
        "TPR at z=4": rate_above(pos, 4.0),
        "TPR at z=5": rate_above(pos, 5.0),
        "FPR at z=4": rate_above(neg, 4.0),
        "ROC AUC": roc_auc_score([0] * len(neg) + [1] * len(pos), neg + pos),
    }

    comparable = (cfg.model == "facebook/opt-1.3b" and cfg.gen_tokens == 200
                  and cfg.gamma == 0.25 and cfg.delta == 2.0 and len(marked) >= 200)
    lines = [
        "# Green-list verification",
        "",
        f"Model {cfg.model}, gamma={cfg.gamma}, delta={cfg.delta}, T={cfg.gen_tokens}, "
        f"n={len(marked)} (paper: n=505).",
        "",
        "| Metric | Ours | Published | Within tolerance |",
        "|---|---|---|---|",
    ]
    for key, value in ours.items():
        ok = abs(value - PUBLISHED[key]) <= TOLERANCE[key]
        status = ("yes" if ok else "NO") if comparable else "n/a (settings differ)"
        lines.append(f"| {key} | {value:.3f} | {PUBLISHED[key]:.3f} +/- {TOLERANCE[key]} | {status} |")
    lines += ["", f"Mean z: watermarked {sum(pos) / len(pos):.2f}, human {sum(neg) / len(neg):.2f}."]

    results = run_dir / "results"
    results.mkdir(exist_ok=True)
    report = "\n".join(lines) + "\n"
    (results / "verification.md").write_text(report)
    print(report)
