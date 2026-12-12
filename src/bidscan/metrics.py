from typing import cast

import pandas as pd

VERTICALS = ("Goods", "Transport", "Realty", "Services")


def exact_match_f1(
    targets: pd.Series,
    predictions: pd.Series,
) -> float:
    predicted = (predictions != "NONE").sum()
    expected = (targets != "NONE").sum()
    correct = ((predictions == targets) & (targets != "NONE")).sum()

    return float(2 * correct / (predicted + expected)) if predicted + expected else 0.0


def macro_f1(df: pd.DataFrame) -> dict[str, float]:
    scores = {}

    for vertical in VERTICALS:
        subset = df[df["vertical"] == vertical]
        scores[vertical] = exact_match_f1(
            cast(pd.Series, subset["target"]),
            cast(pd.Series, subset["prediction"]),
        )

    scores["Macro F1"] = sum(scores.values()) / len(VERTICALS)
    return scores
