import re


def predict(dialogue: list[dict]) -> str:
    candidates: list[str] = []

    for message in dialogue:
        if message["side"]:
            continue

        candidates.extend(re.findall(r"\d+", message["text"]))

    return max(candidates, key=int, default="NONE")
