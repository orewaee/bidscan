import json
from collections.abc import Callable

import pandas as pd

from .metrics import macro_f1


def evaluate(
    path: str,
    predict: Callable[[list[dict]], str],
) -> dict[str, float]:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)

    dialogues = df["payload"].map(json.loads)
    df["prediction"] = dialogues.map(predict)

    return macro_f1(df)
