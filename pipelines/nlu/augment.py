"""Realistic Vietnamese noise (Stage 3.1, step 3).

Noise is applied to each piece (literal text or slot value) before the pieces
are joined, so slot spans and BIO labels stay exact. Teencode and typos only
touch literal text; dropping diacritics applies to the whole sentence, slot
values included, as customers do.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass

from shared.text import fold_vietnamese

TEENCODE: dict[str, list[str]] = {
    "không": ["ko", "k", "hông", "khum", "hok"],
    "được": ["dc", "đc", "đk"],
    "bao nhiêu": ["bn", "bao nhiu", "nhiêu"],
    "size": ["sz", "sai"],
    "vậy": ["v", "z", "zậy"],
    "mình": ["mk", "mik", "mh"],
    "bạn": ["b", "bn"],
    "shop": ["sop", "s", "shopp"],
    "gì": ["j", "gi"],
    "với": ["vs", "vớiii"],
    "rồi": ["r", "rùi"],
    "trước": ["trc"],
    "biết": ["bít"],
    "muốn": ["mún"],
    "thì": ["thì", "thi"],
    "nhé": ["nhá", "nha", "nhe"],
    "cảm ơn": ["cảm ơn", "cám ơn", "thanks", "tks"],
    "ạ": ["ạ", "a", "ạaa"],
    "giúp": ["giùm", "dùm"],
    "tiền": ["tiền", "xiền"],
}
EMOJI = ["😊", "🥰", "🙏", "😅", "❤️", "👍", ":)", "^^", "🤔"]
_TEEN_RE = re.compile(
    r"(?<!\w)(" + "|".join(sorted(map(re.escape, TEENCODE), key=len, reverse=True)) + r")(?!\w)"
)


@dataclass(frozen=True)
class Noise:
    fold: bool = False
    teencode: bool = False
    typo: bool = False
    emoji: bool = False
    upper_first: bool = False

    @classmethod
    def sample(cls, rng: random.Random) -> Noise:
        return cls(
            fold=rng.random() < 0.3,
            teencode=rng.random() < 0.35,
            typo=rng.random() < 0.1,
            emoji=rng.random() < 0.08,
            upper_first=rng.random() < 0.2,
        )

    def tag(self) -> str:
        return "".join(k[0] for k, v in self.__dict__.items() if v) or "-"


def teencode(text: str, rng: random.Random, rate: float = 0.6) -> str:
    def swap(m: re.Match[str]) -> str:
        word = m.group(1)
        return rng.choice(TEENCODE[word]) if rng.random() < rate else word

    return _TEEN_RE.sub(swap, text)


def typo(text: str, rng: random.Random) -> str:
    """Swap two adjacent letters inside one word longer than 3 characters."""
    words = text.split(" ")
    candidates = [i for i, w in enumerate(words) if len(w) > 3 and w.isalpha()]
    if not candidates:
        return text
    i = rng.choice(candidates)
    w = words[i]
    j = rng.randrange(len(w) - 1)
    words[i] = w[:j] + w[j + 1] + w[j] + w[j + 2 :]
    return " ".join(words)


def apply_literal(text: str, noise: Noise, rng: random.Random) -> str:
    if noise.teencode:
        text = teencode(text, rng)
    if noise.typo:
        text = typo(text, rng)
    if noise.fold:
        text = fold_vietnamese(text)
    return text


def apply_value(text: str, noise: Noise) -> str:
    return fold_vietnamese(text) if noise.fold else text
