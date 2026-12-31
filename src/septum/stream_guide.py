"""What the shared law of guided assignment asks about hills and molecules that are kept on disk."""
from __future__ import annotations

import numpy as np

from . import solver as S


class Population:
    """The hills of one width, and the molecules on them."""

    def __init__(self, frame, source, width: float, layers: int):
        self.field, self.input, self.width = frame, source, float(width)
        self.depth = frame.depth if layers > 1 else 0.0
        self.kept = source.totals(self.width, frame.core ** 2, self.depth, np.dot)

    def hills(self) -> tuple[np.ndarray, ...]:
        """Where the top of every hill lies, how high it is, how many nuclei are given on it, whether it lies in tissue, and what it holds."""
        return self.input.hills(self.width)

    def near(self, step: float, places: bool) -> tuple[np.ndarray, ...]:
        """The nearest nuclei of every molecule, and what the hills say by the distance to them, in steps; and how many even `places` there
        are at every distance, if they are asked for."""
        # Distances are single precision, as in memory (`around_fast`), whatever type of number the step is.
        self.input.first(step, self.depth, S.FAR, True, self.field.gone.sheets, places)
        told = self.input.survey(np.dot, np.sum)
        self.beside = told[1][0]
        return told

    def learned(self, step: float, missing: float, inside: np.ndarray, beside: np.ndarray, places: np.ndarray) -> dict:
        """The chance to be of the cell of the nearest nucleus by the distance."""
        (n_in, own), (m, same, hits, mistaken, other, against) = inside, beside

        def rest():
            if not places.size:
                raise ValueError("missing physical places")
            around = m.copy()
            around[0] += n_in
            return other, places, around, against

        return S._radial(step, self.input.gap(), missing, own / max(n_in, 1e-9), m, same, hits, mistaken, rest)

    def by_gene(self) -> np.ndarray:
        """The mass of every gene inside of the given nuclei, beside them, and in all."""
        table = self.input.by_gene(self.field.core ** 2)
        return table[:, :int(np.flatnonzero(table[2])[-1]) + 1]     # a part of a field may lack the rarest genes

    def unstained(self, told: np.ndarray, many: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """What every hill holds that no nucleus of another one explains, how much of it lies in the nuclei given on it, and how many
        times likelier a whole cell makes its genes than one without its nucleus."""
        (mass, n, n_bare, sign, bare, known), (inside, outside), told_apart = self.input.unstained_stats(told, many, np.log)
        if not told_apart:
            return mass, mass - n_bare, np.ones(many.size, dtype=np.float64)
        seen = S._on_its_own(many) & inside & outside
        sign /= 1.0 + n / S._witnesses(sign[seen], bare[seen], n[seen], n_bare[seen])
        known /= np.maximum(n, 1e-300)
        return mass, mass - n_bare, 1.0 - known + known * np.exp(np.clip(sign, -700.0, 700.0))

    def finish(self, law: dict, step: float, sure: np.ndarray, info: dict, fresh: int) -> tuple[int, int]:
        """Call the cells without a given nucleus that are worth it, and deal out the molecules."""
        pick = np.empty(0, dtype=np.int64)
        if np.any(sure > 0.0):
            pick = S._additional(law, self.beside, int(self.kept), sure, lambda chance, reach: self.input.pick_stats(sure, chance, reach))
        S._record_law(info, law, int(pick.size), step, self.field.scale)
        sheet = []                              # in one layer: how far a cell goes above and below its middle
        if self.depth <= 0.0 and self.field.Z is not None:
            *sheet, g0, g1 = self.input.sheet_stats(pick, S.COARSE, S.FAR)
            sheet.append(S._sheet_z_keep_rz(g0, g1, *sheet[2:]))
        self.input.deliver(pick, sure[pick], fresh, law["told"], law["reach"], *sheet)
        return fresh + int(pick.size), int(self.kept)
