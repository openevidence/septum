"""Which cells without a given nucleus are called: the F1 to expect counts molecules and cells alike."""
from __future__ import annotations

import numpy as np

from septum import solver as S


def called(sure, size, old, lost, given=100):
    law = dict(told=np.r_[np.linspace(0.95, 0.25, 16), np.zeros(S.FAR - 15)], doubtful=24.0)
    m = np.r_[0.0, np.full(24, 200.0), np.zeros(S.FAR - 24)]
    return S._additional(law, m, given, np.asarray(sure, float), lambda chance, reach: tuple(np.asarray(v, float) for v in (size, old, lost))).tolist()


def test_a_given_cell_is_not_split_for_nothing():
    """What lies within reach is called anyway, so in molecules a split seems to be free.  In cells it is one more that is called."""
    missing, pieces = np.arange(5), np.arange(5, 25)
    sure = np.r_[np.full(5, 0.95), np.full(20, 0.45)]
    size, old, lost = np.full(25, 50.0), np.r_[np.zeros(5), np.full(20, 50.0)], np.r_[np.zeros(5), np.full(20, 25.0)]
    assert called(sure, size, old, lost) == missing.tolist()
    sure[pieces] = 0.9                            # but if they are cells as good as surely, they are called
    assert called(sure, size, old, lost) == list(range(25))


def test_the_choice_is_no_worse_than_its_neighbors():
    """No single cell more or less makes the sum of both F1 greater, and the scale of the masses does not matter."""
    for seed in range(20):
        rng = np.random.default_rng(seed)
        n = 30
        sure, size = rng.random(n), rng.uniform(5.0, 80.0, n)
        old = size * rng.choice([0.0, 0.5, 1.0], n)
        lost = old * rng.random(n)
        pick = called(sure, size, old, lost, given=40)
        law = dict(told=np.r_[np.linspace(0.95, 0.25, 16), np.zeros(S.FAR - 15)], doubtful=24.0)
        m, used = np.full(24, 200.0), np.arange(1, 25)
        ends = S._reach(used, m, law["told"], 1.0)[0]
        chance = np.interp(np.arange(S.FAR + 1) * min(ends / 24.0, 1.0), np.arange(S.FAR + 1), law["told"])
        right, all_of = float(m[:-1] @ chance[used[:-1]]), float(m[:-1].sum() + m @ chance[used] + sure @ size)

        def both(on):
            on = np.asarray(sorted(on), dtype=np.int64)
            gain = sure[on] * size[on] - (1.0 - sure[on]) * lost[on]
            return (2.0 * (right + gain.sum()) / (all_of + (size - old)[on].sum())
                    + 2.0 * (40 + (gain / size[on]).sum()) / (80.0 + sure.sum() + on.size))

        best = both(pick)
        assert best >= both([])
        assert all(both(set(pick) ^ {k}) <= best + 1e-9 for k in range(n))
