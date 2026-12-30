"""Compact nuclear observations for the shared guided assignment law."""
from __future__ import annotations

import numpy as np

from . import solver as S


def _unstained_from_stats(K, threads: int, top: np.ndarray, tall: np.ndarray,
                          many: np.ndarray, alive: np.ndarray,
                          has_in: np.ndarray, has_out: np.ndarray,
                          mass_hill: np.ndarray,
                          n_h: np.ndarray, n_bare: np.ndarray,
                          sign_all: np.ndarray, sign_bare: np.ndarray,
                          known_num: np.ndarray, has_pairs: bool) -> tuple[np.ndarray, int]:
    nh = int(alive.size)
    chance = np.zeros(nh, dtype=np.float64)
    given = many > 0
    free = np.nonzero(alive & (many == 0))[0]
    alone = (many == 1) if int(np.count_nonzero(many == 1)) > 1 else given
    n = int(alone.sum())
    if not free.size:
        return chance, n
    seen = alone & has_in & has_out

    if has_pairs:
        sign = sign_all.copy()
        sign /= 1.0 + n_h / S._witnesses(sign[seen], sign_bare[seen], n_h[seen], n_bare[seen])
        known = known_num / np.maximum(n_h, 1e-300)
        like_all = 1.0 - known + known * np.exp(np.clip(sign, -700.0, 700.0))
    else:
        like_all = np.ones(nh, dtype=np.float64)
    like = like_all[free]

    return S._missing_probability(K, threads, top, mass_hill, tall, like, alone, free, chance)


class Population:
    """One physical eligibility set at one proposed nuclear width."""

    def __init__(self, frame, source, width: float, layers: int):
        self.field = frame
        self.input = source
        self.width = float(width)
        self.layers = int(layers)
        self.depth = frame.depth if layers > 1 else 0.0
        self.step = self.width / 8.0
        self.kept, self.missing = source.totals(self.width, frame.core ** 2, self.depth, np.dot)

    def law(self, omit: np.ndarray, bridge: float) -> tuple[dict, float]:
        amounts, table, places, _ = self.input.survey(omit, np.dot, np.sum)
        n_in, own, n_out, share, _, _ = amounts
        base = own / max(n_in, 1e-9)
        m, same, hits, mistaken, other, against, around = table

        def rest():
            if not places.size:
                raise ValueError("missing physical places")
            around[0] += n_in
            return other, places, around, against

        law = S._radial(self.step, bridge, self.missing, base, m, same, hits, mistaken, rest)
        precise = min(float(share / max(n_out, 1e-9)) / max(base, 1e-9), 1.0)
        return law, precise

    def calibrate_and_score(self, allow_unstained: bool = True) -> tuple[float, dict, float, np.ndarray, int]:
        f = self.field
        bridge = self.input.gap()
        single = (np.ones(1, dtype=np.float32) / self.step).dtype == np.float32
        self.input.first(self.step, self.depth, S.FAR, single, f.gone.sheets)
        pick0 = np.empty(0, dtype=np.int64)
        law, precise = self.law(pick0, bridge)
        stats = self.input.unstained_stats(law["told"], self.width, np.log)
        if not allow_unstained:
            top, tall, many, alive, *rest = stats
            stats = (top, tall, many, alive & (many > 0), *rest)
        sure, n_alone = _unstained_from_stats(f.K, f.work.threads, *stats)
        return bridge, law, precise, sure, n_alone

    def finish(self, bridge: float, law: dict, precise: float, sure: np.ndarray,
               info: dict, fresh: int) -> tuple[int, int]:
        f = self.field
        pick = np.empty(0, dtype=np.int64)
        saved = np.empty(0, dtype=np.float64)
        if np.any(sure > 0.0):
            pick = S._additional(law, precise, sure,
                                 lambda chance, reach: self.input.pick_stats(sure, chance, reach))
            if pick.size:
                saved = sure[pick]
                law, _ = self.law(pick, bridge)

        S._record_law(info, law, int(pick.size), self.width, f.scale)
        self.input.deliver(pick, saved, fresh, law["told"], law["reach"])
        return fresh + int(pick.size), int(self.kept)
