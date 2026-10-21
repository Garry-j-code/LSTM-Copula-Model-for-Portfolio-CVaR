"""Walk-forward folds: train up to a date, early-stop on the next year, score the year after.

Each fold scores one calendar year with models that never saw it, and whose
early-stopping epoch was chosen on the year before it, not on the scored year.
"""

from dataclasses import dataclass

import pandas as pd

from cvar.data.dataset import Split, load_splits


@dataclass(frozen=True)
class Fold:
    score_year: int

    @property
    def train_end(self) -> str:
        return f"{self.score_year - 2}-12-31"

    @property
    def stop_end(self) -> str:
        return f"{self.score_year - 1}-12-31"

    @property
    def score_end(self) -> str:
        return f"{self.score_year}-12-31"


def make_folds(first_score_year: int, last_score_year: int) -> list[Fold]:
    return [Fold(year) for year in range(first_score_year, last_score_year + 1)]


def fold_splits(table: pd.DataFrame, spec: str | list[str], fold: Fold) -> dict[str, Split]:
    """Train, early-stopping and scored windows for one fold.

    The scaler is fit on the fold's training rows only.
    """
    splits, _ = load_splits(table, spec, train_end=fold.train_end,
                            val_end=fold.stop_end, end=fold.score_end)
    return {"train": splits["train"], "stop": splits["val"], "score": splits["test"]}
