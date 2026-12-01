"""NLU dataset pipeline (Stage 3.1 and 3.3), CPU only.

    python -m pipelines.nlu.build generate --catalog data/raw/catalog_<date>.json
    python -m pipelines.nlu.build clean
    python -m pipelines.nlu.build split
    python -m pipelines.nlu.build all --catalog ...      # the three steps above

Inputs: a catalog export of the website (never the synthetic fixtures), the
templates in `templates.py`, the hand-written test set
`data/nlu/handwritten_test.jsonl`, and optionally paraphrases from Kaggle in
`data/interim/paraphrase/*.jsonl`. Outputs in `data/processed/`:
`nlu_{train,val,test}.jsonl`, `nlu_test_handwritten.jsonl`, `manifest.json`.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import typer

from pipelines.fixture_store import read_json, write_json
from pipelines.nlu.augment import EMOJI, Noise, apply_literal, apply_value
from pipelines.nlu.sample import Sample, SampleBuilder, parse_markup
from pipelines.nlu.templates import CLOSERS, OPENERS, TEMPLATES
from pipelines.nlu.values import CatalogVocab, ValueSampler
from shared.config import REPO_ROOT
from shared.scope import Intent, Slot
from shared.text import fold_vietnamese, nfc

INTERIM = REPO_ROOT / "data" / "interim" / "nlu"
PROCESSED = REPO_ROOT / "data" / "processed"
HANDWRITTEN = REPO_ROOT / "data" / "nlu" / "handwritten_test.jsonl"
PARAPHRASE_DIR = REPO_ROOT / "data" / "interim" / "paraphrase"
PLACEHOLDER = re.compile(r"\{([a-z_]+)\}")

app = typer.Typer(add_completion=False, help=__doc__)


class SyntheticCatalogError(ValueError):
    """Training data must come from a real catalog export, not hand-made fixtures."""


def load_catalog(path: Path) -> dict:
    snapshot = read_json(path)
    if "slot_values" not in snapshot or "meta" not in snapshot:
        raise SyntheticCatalogError(f"{path} is not a catalog export (pipelines.export_catalog)")
    return snapshot


def render_template(
    template: str, intent: Intent, sampler: ValueSampler, rng: random.Random, template_id: str
) -> Sample:
    noise = Noise.sample(rng)
    builder = SampleBuilder()
    opener = "" if intent is Intent.CHAO_HOI else rng.choice(OPENERS)
    builder.text(apply_literal(opener, noise, rng))
    pos = 0
    for m in PLACEHOLDER.finditer(template):
        builder.text(apply_literal(template[pos : m.start()], noise, rng))
        slot = Slot(m.group(1))
        builder.slot(slot, apply_value(sampler.sample(slot), noise))
        pos = m.end()
    builder.text(apply_literal(template[pos:], noise, rng))
    builder.text(apply_literal(rng.choice(CLOSERS), noise, rng))
    if noise.emoji:
        builder.text(" " + rng.choice(EMOJI))
    sample = builder.build(intent, template_id=template_id, meta={"noise": noise.tag()})
    if noise.upper_first and sample.text:
        sample.text = sample.text[0].upper() + sample.text[1:]
        sample.spans = [
            type(s)(s.slot, s.start, s.end, sample.text[s.start : s.end]) for s in sample.spans
        ]
    return sample


def generate(snapshot: dict, *, per_intent: int, seed: int) -> list[Sample]:
    rng = random.Random(seed)
    sampler = ValueSampler(CatalogVocab.from_snapshot(snapshot), rng)
    out: list[Sample] = []
    for intent in Intent:
        templates = TEMPLATES[intent]
        for i in range(per_intent):
            k = i % len(templates) if i < len(templates) else rng.randrange(len(templates))
            out.append(render_template(templates[k], intent, sampler, rng, f"{intent.value}:{k}"))
    return out


def skeleton(sample: Sample) -> str:
    """Text with slot values replaced by their slot name: near-duplicate key."""
    text = sample.text
    for span in sorted(sample.spans, key=lambda s: s.start, reverse=True):
        text = text[: span.start] + f"<{span.slot.value}>" + text[span.end :]
    return re.sub(r"\s+", " ", fold_vietnamese(text)).strip(" ?.!")


def clean(samples: list[Sample], *, max_per_skeleton: int = 4) -> tuple[list[Sample], dict]:
    """NFC, drop empty/invalid, exact duplicates, and cap near-duplicates."""
    seen_exact: set[str] = set()
    per_skeleton: Counter[str] = Counter()
    kept: list[Sample] = []
    stats = Counter()
    for s in samples:
        s.text = nfc(s.text)
        if not s.text.strip() or any(s.text[sp.start : sp.end] != sp.text for sp in s.spans):
            stats["invalid"] += 1
            continue
        exact = fold_vietnamese(s.text).strip(" ?.!")
        if exact in seen_exact:
            stats["exact_duplicate"] += 1
            continue
        key = f"{s.intent.value}|{skeleton(s)}"
        if per_skeleton[key] >= max_per_skeleton:
            stats["near_duplicate"] += 1
            continue
        seen_exact.add(exact)
        per_skeleton[key] += 1
        kept.append(s)
    stats["kept"] = len(kept)
    return kept, dict(stats)


def split(samples: list[Sample], *, seed: int, ratios=(0.8, 0.1, 0.1)) -> dict[str, list[Sample]]:
    """Stratified by intent, deterministic for a seed."""
    rng = random.Random(seed)
    by_intent: dict[Intent, list[Sample]] = defaultdict(list)
    for s in samples:
        by_intent[s.intent].append(s)
    parts: dict[str, list[Sample]] = {"train": [], "val": [], "test": []}
    for intent in sorted(by_intent, key=lambda i: i.value):
        group = by_intent[intent][:]
        rng.shuffle(group)
        n = len(group)
        n_val, n_test = round(n * ratios[1]), round(n * ratios[2])
        parts["val"] += group[:n_val]
        parts["test"] += group[n_val : n_val + n_test]
        parts["train"] += group[n_val + n_test :]
    for rows in parts.values():
        rng.shuffle(rows)
    return parts


def load_handwritten(path: Path = HANDWRITTEN) -> list[Sample]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            item = json.loads(line)
            rows.append(parse_markup(item["text"], Intent(item["intent"]), source="handwritten"))
    return rows


def load_paraphrases(folder: Path = PARAPHRASE_DIR) -> list[Sample]:
    rows: list[Sample] = []
    for path in sorted(folder.glob("*.jsonl")) if folder.is_dir() else []:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(Sample.from_json(json.loads(line)))
    return rows


def write_jsonl(path: Path, samples: list[Sample]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(s.to_json(), ensure_ascii=False) + "\n" for s in samples)
    path.write_text(text, encoding="utf-8", newline="\n")
    return hashlib.sha256(text.encode()).hexdigest()


def read_jsonl(path: Path) -> list[Sample]:
    return [
        Sample.from_json(json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def slot_coverage(samples: list[Sample]) -> dict[str, int]:
    return dict(sorted(Counter(sp.slot.value for s in samples for sp in s.spans).items()))


# ---- CLI ---------------------------------------------------------------------


@app.command("generate")
def generate_cmd(
    catalog: Annotated[Path, typer.Option(help="data/raw/catalog_<date>.json")],
    per_intent: Annotated[int, typer.Option()] = 500,
    seed: Annotated[int, typer.Option()] = 13,
    out: Annotated[Path, typer.Option()] = INTERIM / "generated.jsonl",
) -> None:
    snapshot = load_catalog(catalog)
    samples = generate(snapshot, per_intent=per_intent, seed=seed)
    write_jsonl(out, samples)
    vocab = CatalogVocab.from_snapshot(snapshot)
    write_json(
        out.with_suffix(".meta.json"),
        {
            "catalog": catalog.name,
            "catalog_business_date": snapshot["meta"]["business_date"],
            "policy_version": snapshot["meta"]["policy_version"],
            "seed": seed,
            "per_intent": per_intent,
            "ward_source": vocab.ward_source,
            "short_names": len(vocab.short_names),
        },
    )
    typer.echo(f"generated {len(samples)} samples -> {out}")


@app.command("clean")
def clean_cmd(
    inp: Annotated[Path, typer.Option("--in")] = INTERIM / "generated.jsonl",
    out: Annotated[Path, typer.Option()] = INTERIM / "clean.jsonl",
    max_per_skeleton: Annotated[int, typer.Option()] = 4,
) -> None:
    samples = read_jsonl(inp) + load_paraphrases()
    kept, stats = clean(samples, max_per_skeleton=max_per_skeleton)
    write_jsonl(out, kept)
    write_json(out.with_suffix(".stats.json"), stats)
    typer.echo(f"clean: {stats}")


@app.command("split")
def split_cmd(
    inp: Annotated[Path, typer.Option("--in")] = INTERIM / "clean.jsonl",
    out_dir: Annotated[Path, typer.Option()] = PROCESSED,
    seed: Annotated[int, typer.Option()] = 13,
) -> None:
    samples = read_jsonl(inp)
    parts = split(samples, seed=seed)
    meta_path = INTERIM / "generated.meta.json"
    gen_meta = read_json(meta_path) if meta_path.is_file() else {}
    clean_stats_path = inp.with_suffix(".stats.json")
    hashes = {
        name: write_jsonl(out_dir / f"nlu_{name}.jsonl", rows) for name, rows in parts.items()
    }
    handwritten = load_handwritten()
    hashes["test_handwritten"] = write_jsonl(out_dir / "nlu_test_handwritten.jsonl", handwritten)
    manifest = {
        "dataset": "nlu",
        "created_at": datetime.now(UTC).isoformat(),
        "seed": seed,
        "counts": {name: len(rows) for name, rows in parts.items()}
        | {"test_handwritten": len(handwritten)},
        "intent_distribution": {
            name: dict(sorted(Counter(s.intent.value for s in rows).items()))
            for name, rows in parts.items()
        },
        "slot_coverage": slot_coverage(samples),
        "sources": dict(Counter(s.source for s in samples)),
        "sha256": hashes,
        "generation": gen_meta,
        "clean": read_json(clean_stats_path) if clean_stats_path.is_file() else {},
        "notes": [
            "Catalog demo (data_scrape): names and sizes are demo data, not the store's.",
            "Hand-written test set is an agent draft until reviewed by a person.",
        ],
    }
    write_json(out_dir / "manifest.json", manifest)
    typer.echo(f"split: {manifest['counts']}")


@app.command("all")
def all_cmd(
    catalog: Annotated[Path, typer.Option(help="data/raw/catalog_<date>.json")],
    per_intent: Annotated[int, typer.Option()] = 500,
    seed: Annotated[int, typer.Option()] = 13,
) -> None:
    generate_cmd(catalog=catalog, per_intent=per_intent, seed=seed, out=INTERIM / "generated.jsonl")
    clean_cmd(inp=INTERIM / "generated.jsonl", out=INTERIM / "clean.jsonl", max_per_skeleton=4)
    split_cmd(inp=INTERIM / "clean.jsonl", out_dir=PROCESSED, seed=seed)


if __name__ == "__main__":
    app()
