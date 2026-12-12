from .evaluate import evaluate
from .naive import predict


def main() -> None:
    scores = evaluate("data/processed/val.csv", predict)
    for name, score in scores.items():
        print(f"{name}: {score:.4f}")
