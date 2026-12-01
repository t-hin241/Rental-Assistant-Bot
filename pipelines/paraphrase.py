"""Paraphrase NLU samples with an open instruct LLM on Kaggle (Stage 3).

Runs on a Kaggle T4 (`kaggle_setup.py --job paraphrase`). Every paraphrase must
keep each slot value verbatim; the code checks it and drops the sentence
otherwise, then recomputes the slot spans. Results are written in shards of
`--shard-size` sentences; existing shards are skipped, and with `--hub-repo`
the shard folder is pushed after each shard so a cut session loses nothing.

Laptop, once:  python -m pipelines.paraphrase --upload-input data/interim/nlu/clean.jsonl \
                   --hub-repo <user>/ra-paraphrase
Kaggle:        python -m pipelines.paraphrase --hub-repo <user>/ra-paraphrase --revision run-1 \
                   --model <instruct model id, license checked>
Then download the shards into data/interim/paraphrase/ and run
`python -m pipelines.nlu.build clean` again.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from collections.abc import Callable
from pathlib import Path

from pipelines.nlu.sample import Sample, SlotSpan
from shared.checkpoint import CheckpointState, push_checkpoint, resume_from_hub, should_stop
from shared.scope import Intent

INPUT_PATH_IN_REPO = "inputs/nlu_clean.jsonl"
PROMPT = (
    "Viết lại câu sau của khách nhắn cho cửa hàng cho thuê trang phục, theo cách nói "
    "tự nhiên khác của người Việt, giữ nguyên ý. BẮT BUỘC giữ nguyên từng cụm sau, "
    "đúng chính tả và dấu: {keep}. Chỉ trả về một câu, không giải thích.\n\nCâu: {text}"
)

Generate = Callable[[list[str]], list[str]]


def select(samples: list[Sample], *, ratio: float, seed: int) -> list[Sample]:
    """A seeded subset, skipping intents without content worth paraphrasing."""
    rng = random.Random(seed)
    pool = [s for s in samples if s.intent is not Intent.CHAO_HOI]
    return [s for s in pool if rng.random() < ratio]


def build_prompt(sample: Sample) -> str:
    keep = ", ".join(f'"{s.text}"' for s in sample.spans) or "(không có)"
    return PROMPT.format(keep=keep, text=sample.text)


def align(sample: Sample, output: str) -> Sample | None:
    """Paraphrase as a Sample, or None if a slot value was lost, changed or repeated."""
    text = " ".join(output.strip().strip('"').splitlines()[:1]).strip()
    if not text or text == sample.text or len(text) > 3 * len(sample.text) + 40:
        return None
    spans: list[SlotSpan] = []
    for span in sample.spans:
        if text.count(span.text) != 1:
            return None
        start = text.index(span.text)
        spans.append(SlotSpan(span.slot, start, start + len(span.text), span.text))
    spans.sort(key=lambda s: s.start)
    if any(a.end > b.start for a, b in zip(spans, spans[1:], strict=False)):
        return None
    return Sample(
        text=text,
        intent=sample.intent,
        spans=spans,
        source="paraphrase",
        template_id=sample.template_id,
    )


def run_shards(
    samples: list[Sample],
    out_dir: Path,
    generate: Generate,
    *,
    shard_size: int = 500,
    after_shard: Callable[[int], None] | None = None,
    stop: Callable[[], bool] = should_stop,
) -> dict[str, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = {"shards_done": 0, "shards_skipped": 0, "kept": 0, "dropped": 0, "stopped": 0}
    for n, start in enumerate(range(0, len(samples), shard_size)):
        path = out_dir / f"shard-{n:05d}.jsonl"
        if path.exists():
            stats["shards_skipped"] += 1
            continue
        if stop():
            stats["stopped"] = 1  # deadline: the next session resumes at this shard
            break
        chunk = samples[start : start + shard_size]
        outputs = generate([build_prompt(s) for s in chunk])
        kept = [p for s, o in zip(chunk, outputs, strict=True) if (p := align(s, o))]
        stats["kept"] += len(kept)
        stats["dropped"] += len(chunk) - len(kept)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(
            "".join(json.dumps(p.to_json(), ensure_ascii=False) + "\n" for p in kept),
            encoding="utf-8",
        )
        tmp.replace(path)  # a shard is either complete or absent
        stats["shards_done"] += 1
        if after_shard:
            after_shard(n)
    return stats


def transformers_generator(model_id: str, *, batch_size: int, max_new_tokens: int) -> Generate:
    """Batch `generate` with transformers in fp16 (Kaggle GPUs have no bf16)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.float16, device_map="auto"
    )
    model.eval()

    def generate(prompts: list[str]) -> list[str]:
        out: list[str] = []
        for i in range(0, len(prompts), batch_size):
            chats = [
                tok.apply_chat_template(
                    [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True
                )
                for p in prompts[i : i + batch_size]
            ]
            enc = tok(chats, return_tensors="pt", padding=True).to(model.device)
            with torch.no_grad():
                gen = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=0.8,
                    top_p=0.95,
                    pad_token_id=tok.pad_token_id or tok.eos_token_id,
                )
            new = gen[:, enc["input_ids"].shape[1] :]
            out.extend(tok.batch_decode(new, skip_special_tokens=True))
        return out

    return generate


def _read_samples(path: Path) -> list[Sample]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [Sample.from_json(json.loads(line)) for line in lines if line.strip()]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--hub-repo", required=True)
    p.add_argument("--revision", default=None)
    p.add_argument("--resume", action="store_true", help="accepted for the runner; always on")
    p.add_argument("--upload-input", type=Path, default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--ratio", type=float, default=0.3)
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--shard-size", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-new-tokens", type=int, default=64)
    args = p.parse_args(argv)

    from huggingface_hub import HfApi, hf_hub_download

    if args.upload_input:
        api = HfApi()
        api.create_repo(args.hub_repo, private=True, exist_ok=True, repo_type="model")
        api.upload_file(
            path_or_fileobj=str(args.upload_input),
            path_in_repo=INPUT_PATH_IN_REPO,
            repo_id=args.hub_repo,
        )
        print(f"[paraphrase] uploaded {args.upload_input} to {args.hub_repo}")
        return 0
    if not args.model:
        raise SystemExit("--model is required (an instruct model whose license you checked)")

    from training.common.runtime import load_run_env, outputs_dir, seed_everything

    load_run_env()
    seed_everything(args.seed)
    source = Path(hf_hub_download(args.hub_repo, INPUT_PATH_IN_REPO, revision=None))
    samples = select(_read_samples(source), ratio=args.ratio, seed=args.seed)
    out_dir = outputs_dir() / "paraphrase"
    resumed = resume_from_hub(args.hub_repo, outputs_dir() / "paraphrase_resume", args.revision)
    if resumed is not None:
        for shard in resumed[0].glob("shard-*.jsonl"):
            out_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy(shard, out_dir / shard.name)
        print(f"[paraphrase] resumed {resumed[1].global_step} shards")

    def push(n: int) -> None:
        push_checkpoint(out_dir, args.hub_repo, args.revision, state=CheckpointState(n + 1))

    generate = transformers_generator(
        args.model, batch_size=args.batch_size, max_new_tokens=args.max_new_tokens
    )
    stats = run_shards(samples, out_dir, generate, shard_size=args.shard_size, after_shard=push)
    print(f"[paraphrase] {json.dumps(stats)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
