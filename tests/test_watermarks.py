"""Fast checks that need no model download: a uniform "language model" over a small vocabulary."""

import random

import torch

from watermark.attacks import synonym_substitute
from watermark.config import Config
from watermark.evaluate import threshold_at_fpr, rate_above
from watermark.greenlist import GreenList, GreenListLogitsProcessor
from watermark.synthid import PortableSynthID, SynthIDDetector

VOCAB, LENGTH = 2000, 200


def sample(processor, seed):
    generator = torch.Generator().manual_seed(seed)
    ids = torch.tensor([[7]])
    for _ in range(LENGTH):
        scores = torch.zeros(1, VOCAB)
        if processor is not None:
            scores = processor(ids, scores)
        nxt = torch.multinomial(scores.softmax(-1), 1, generator=generator)
        ids = torch.cat([ids, nxt], dim=1)
    return ids[0, 1:].tolist()


def test_greenlist_detects_its_own_watermark():
    greenlist = GreenList(VOCAB, gamma=0.25, hash_key=15485863)
    marked = sample(GreenListLogitsProcessor(greenlist, delta=2.0), seed=1)
    plain = sample(None, seed=2)
    assert greenlist.detect(marked, prefix_token=7)["z"] > 8
    assert abs(greenlist.detect(plain, prefix_token=7)["z"]) < 3.5
    assert greenlist.detect(marked)["total"] == LENGTH - 1
    assert greenlist.detect([5])["z"] == 0.0


def test_greenlist_size_and_ignore_repeated():
    greenlist = GreenList(VOCAB, gamma=0.25, hash_key=15485863)
    assert int(greenlist.mask(3).sum()) == VOCAB // 4
    assert greenlist.detect([1, 2] * 20, ignore_repeated=True)["total"] == 2


def test_greenlist_processor_leaves_extra_logits_alone():
    greenlist = GreenList(VOCAB, gamma=0.25, hash_key=15485863)
    out = GreenListLogitsProcessor(greenlist, 2.0)(torch.tensor([[3]]), torch.zeros(1, VOCAB + 8))
    assert out[0, VOCAB:].sum() == 0 and out[0, :VOCAB].sum() == 2.0 * (VOCAB // 4)


def test_synthid_detects_its_own_watermark():
    cfg = Config()
    marked = sample(PortableSynthID(cfg, torch.device("cpu")), seed=1)
    plain = sample(None, seed=2)
    detector = SynthIDDetector(cfg)
    assert detector.detect(marked)["z"] > 8
    assert abs(detector.detect(plain)["z"]) < 3.5
    assert detector.detect([1, 2])["total"] == 0


def test_threshold_respects_target_fpr():
    negatives = list(range(200))
    threshold = threshold_at_fpr(negatives, 0.01)
    assert rate_above(negatives, threshold) == 0.01
    assert rate_above(negatives[:50], threshold_at_fpr(negatives[:50], 0.01)) == 0.0


def test_synonym_substitution():
    text = " The quick brown fox jumps over the lazy dog near London."
    fake = lambda word: [word.upper()]
    low, low_rate = synonym_substitute(text, 0.2, random.Random(0), fake)
    high, high_rate = synonym_substitute(text, 1.0, random.Random(0), fake)
    assert abs(low_rate - 2 / 11) < 1e-9
    assert high_rate < 1.0  # stopwords and capitalised words stay
    assert "London" in high and " The " in high and "FOX" in high
    changed = lambda t: {w for w in t.split() if w.rstrip(".").isupper()}
    assert changed(low) <= changed(high)
