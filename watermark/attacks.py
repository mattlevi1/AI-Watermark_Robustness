"""Meaning-preserving edits: WordNet synonym substitution and EN->FR->EN back-translation.

Attacks run on the test split only; thresholds come from unattacked human text.
"""

import random
import re

from .config import SCHEMES
from .utils import append_jsonl, get_device, read_jsonl

WORD = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)*")

# Function words: WordNet offers nonsense for these ("a" -> "vitamin A").
STOPWORDS = set("""
a about above after again against all also am an and any are as at be because been before
being below between both but by can cannot could did do does doing down during each few for
from further had has have having he her here hers herself him himself his how i if in into is
it its itself just may me might more most must my myself no nor not now of off on once one only
or other our ours ourselves out over own same shall she should so some such than that the their
theirs them themselves then there these they this those through to too under until up us very
was we were what when where which while who whom why will with would you your yours yourself
""".split())


def ensure_wordnet():
    import nltk

    try:
        nltk.data.find("corpora/wordnet.zip")
    except LookupError:
        nltk.download("wordnet", quiet=True)


def wordnet_synonyms(word):
    from nltk.corpus import wordnet

    names = {
        lemma.name().replace("_", " ")
        for synset in wordnet.synsets(word)
        for lemma in synset.lemmas()
    }
    return sorted(n for n in names if n.lower() != word.lower())


def synonym_substitute(text, rate, rng, synonyms=wordnet_synonyms):
    """Replace `rate` of all words with a random synonym.

    Only lowercase content words with a synonym are eligible (capitalised words are
    often names), so the achieved rate can fall short of the requested one.
    With the same rng seed, higher rates replace a superset of the lower rates' words.
    Returns (new_text, achieved_rate).
    """
    words = list(WORD.finditer(text))
    if not words:
        return text, 0.0
    order = list(range(len(words)))
    rng.shuffle(order)
    picks = [rng.random() for _ in words]  # drawn up front so choices don't depend on rate
    target = round(rate * len(words))

    replacements = {}
    for i in order:
        if len(replacements) >= target:
            break
        word = words[i].group()
        if len(word) < 3 or not word.islower() or word in STOPWORDS:
            continue
        options = synonyms(word)
        if options:
            replacements[i] = options[int(picks[i] * len(options))]

    pieces, last = [], 0
    for i in sorted(replacements):
        pieces += [text[last:words[i].start()], replacements[i]]
        last = words[i].end()
    pieces.append(text[last:])
    return "".join(pieces), len(replacements) / len(words)


def split_sentences(text):
    parts = re.split(r"(?<=[.!?])[\"”')\]]*\s+|\n+", text.strip())
    return [p.strip() for p in parts if p and p.strip()]


class BackTranslator:
    def __init__(self, cfg, batch_size=16):
        from transformers import MarianMTModel, MarianTokenizer

        self.device = get_device()
        self.batch_size = batch_size
        self.stages = [
            (MarianTokenizer.from_pretrained(name),
             MarianMTModel.from_pretrained(name).to(self.device).eval())
            for name in (cfg.en_fr_model, cfg.fr_en_model)
        ]

    def _translate(self, sentences, tokenizer, model):
        import torch

        out = []
        for i in range(0, len(sentences), self.batch_size):
            batch = tokenizer(sentences[i:i + self.batch_size], return_tensors="pt",
                              padding=True, truncation=True, max_length=512).to(self.device)
            with torch.no_grad():
                ids = model.generate(**batch, max_length=512)
            out += tokenizer.batch_decode(ids, skip_special_tokens=True)
        return out

    def __call__(self, texts):
        """Translate sentence by sentence (Marian drops content on long inputs)."""
        split = [split_sentences(t) for t in texts]
        flat = [s for sentences in split for s in sentences]
        for tokenizer, model in self.stages:
            flat = self._translate(flat, tokenizer, model)
        results, k = [], 0
        for text, sentences in zip(texts, split):
            joined = " ".join(flat[k:k + len(sentences)])
            k += len(sentences)
            results.append((" " if text[:1].isspace() else "") + joined)
        return results


def attack_path(run_dir, scheme, name):
    return run_dir / "attacks" / f"{scheme}__{name}.jsonl"


def synonym_name(rate):
    return f"synonym{round(rate * 100):02d}"


def run_attacks(cfg, run_dir, schemes=SCHEMES, batch_size=8):
    ensure_wordnet()
    translator = None
    for scheme in schemes:
        rows = [r for r in read_jsonl(run_dir / "generations" / f"{scheme}.jsonl")
                if r["split"] == "test"]
        if len(rows) < cfg.n_test:
            raise RuntimeError(f"{scheme}: generation incomplete ({len(rows)}/{cfg.n_test} test)")

        for rate in cfg.synonym_rates:
            path = attack_path(run_dir, scheme, synonym_name(rate))
            done = {r["id"] for r in read_jsonl(path)}
            new = []
            for r in rows:
                if r["id"] in done:
                    continue
                rng = random.Random(f"{cfg.seed}:{scheme}:{r['id']}")
                text, achieved = synonym_substitute(r["text"], rate, rng)
                new.append({"id": r["id"], "text": text, "achieved": achieved})
            append_jsonl(path, new)
            print(f"attack[{scheme} {synonym_name(rate)}]: complete")

        path = attack_path(run_dir, scheme, "backtranslation")
        done = {r["id"] for r in read_jsonl(path)}
        todo = [r for r in rows if r["id"] not in done]
        if todo and translator is None:
            translator = BackTranslator(cfg)
        for i in range(0, len(todo), batch_size):
            batch = todo[i:i + batch_size]
            texts = translator([r["text"] for r in batch])
            append_jsonl(path, [{"id": r["id"], "text": t} for r, t in zip(batch, texts)])
            print(f"attack[{scheme} backtranslation]: {i + len(batch)}/{len(todo)}", flush=True)
        print(f"attack[{scheme} backtranslation]: complete")
