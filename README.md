# AI-Watermark_Robustness

How robust are watermarks on AI-generated text? CS 445 (Machine Learning I), James Madison University.
Matthew Levi and Prince Ezeonyim.

We watermark OPT-1.3B continuations of C4 RealNewsLike prompts with the green-list method
(Kirchenbauer et al., 2023) and SynthID-Text (Dathathri et al., 2024), edit the text, and measure
how often each watermark is still detected at a 1% false-positive rate.

## Run it

In Jupyter Lab or on Colab (T4): open `notebooks/checkpoint.ipynb`. On Colab it clones this repository, so
push your changes first.

Locally (CUDA, Apple Silicon, or slowly on CPU):

```bash
pip install -r requirements.txt
python -m pytest -q tests                       # no downloads, a few seconds
python run_pipeline.py all --out runs/main --batch-size 8
```

A quick end-to-end check with a small model:

```bash
python run_pipeline.py all --out runs/smoke --model facebook/opt-125m \
    --n-calib 8 --n-test 8 --gen-tokens 80 --human-tokens 80
```

Stages (`data`, `generate`, `attack`, `evaluate`, `plot`, `verify`) can be run one at a time.
Every stage saves its output and skips finished items, so rerunning after a crash is safe.
A run directory keeps the settings it was created with (`config.json`).

## Layout

| File | Contents |
|---|---|
| `watermark/data.py` | C4 loading, prompt/human-continuation cut, calibration/test split |
| `watermark/greenlist.py` | Green-list logits processor and z-test detector |
| `watermark/synthid.py` | Hugging Face SynthID-Text processor and weighted-mean detector |
| `watermark/generate.py` | Generation: unwatermarked, green-list, SynthID-Text |
| `watermark/attacks.py` | WordNet synonym substitution, EN→FR→EN back-translation |
| `watermark/evaluate.py` | Thresholds, TPR at 1% FPR, ROC AUC |
| `watermark/verify.py` | Comparison with the published green-list results |
| `watermark/plot.py` | Detection rate against attack strength |

## Outputs (`runs/<name>/results/`)

`metrics.csv`, `scores.jsonl`, `verification.md`,
`greenlist_detection_vs_strength.png`, `both_detection_vs_strength.png`.

## Method details and choices

- **Split:** 200 calibration and 800 test articles. Prompt = first 100 tokens, human control = the
  next 200 real tokens. Each article has at least 400 continuation tokens, saved for the length
  experiment.
- **Generation:** multinomial sampling, temperature 1, no top-k/top-p, exactly 200 new tokens.
- **Green-list:** γ = 0.25, δ = 2.0, seeded by the previous token.
- **SynthID-Text:** 30 layers, 5-gram context. The g-value table is drawn on the CPU so that text
  generated on one device can be detected on another. Detection is the weighted-mean score, which
  needs no training, standardised by length.
- **Detection** re-tokenizes raw text. `verify` instead scores generated token ids, as the paper does.
- **Thresholds** come from calibration-set human text. With 200 examples the 1% threshold rests on
  the top two or three scores, so the realised test-set FPR is reported next to every TPR.
- **Synonym attack:** only lowercase, non-function words with a WordNet synonym are replaced, with no
  word-sense disambiguation, so meaning is often only loosely preserved. The achieved replacement
  rate is reported and plotted; the 50% setting is usually not reached.

## Not done yet (after the checkpoint)

Paraphrase and splicing attacks, text-length and watermark-strength experiments, the perplexity
detector baseline, and quality (OPT-2.7B perplexity) measurements.
