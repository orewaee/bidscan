import json
from collections.abc import Callable

import pandas as pd

from .metrics import macro_f1


def evaluate(
    path: str,
    predict: Callable[[list[dict]], str],
) -> dict[str, float]:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)

    df["prediction"] = df["payload"].apply(
        lambda payload: predict(json.loads(payload)))

    return macro_f1(df)
