"""The judge's load shape (check result `shape`, GET /serving `rungs`).

13 turns a conversation; turn 1 is 74,160 prompt tokens; each later turn adds
the 220-token reply and 753 new user tokens, so turn k's prompt is
74,160 + 973 (k - 1). Fresh tokens 83,196 of 1,039,974: cache hit 0.92.
A user slot runs its conversations one after another; all slots start at once.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List

RUNGS = {  # users -> (conversations a slot, reps); GET /serving
    1: (2, 3),
    4: (2, 3),
    16: (2, 1),
    32: (1, 1),
}


@dataclass
class Load:
    users: int
    convs_per_slot: int = 2
    turns: int = 13
    first: int = 74160
    new: int = 753
    out: int = 220
    jitter: float = 0.0  # +- fraction on first and new lengths ("varied")
    stagger: float = 0.0  # seconds between slot starts
    seed: int = 7

    @classmethod
    def judge(cls, users: int, **kw) -> "Load":
        cps, _ = RUNGS.get(users, (2, 1))
        return cls(users=users, convs_per_slot=cps, **kw)


@dataclass
class ConvSpec:
    slot: int
    index: int  # order within the slot
    prompts: List[int]  # prompt tokens of each turn
    out: int


def build(load: Load) -> List[ConvSpec]:
    rng = random.Random(load.seed)

    def j(x: int) -> int:
        if load.jitter <= 0:
            return x
        return max(1, int(round(x * (1 + rng.uniform(-load.jitter, load.jitter)))))

    convs = []
    for s in range(load.users):
        for c in range(load.convs_per_slot):
            p = j(load.first)
            prompts = [p]
            for _ in range(load.turns - 1):
                p = p + load.out + j(load.new)
                prompts.append(p)
            convs.append(ConvSpec(slot=s, index=c, prompts=prompts, out=load.out))
    return convs


def total_tokens(convs: List[ConvSpec]) -> int:
    return sum(sum(c.prompts) + c.out * len(c.prompts) for c in convs)
