import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from transformers import DataCollatorWithPadding

from .metrics import macro_f1
from .rules import ARTIFACT_PATTERN, extract_spans, normalize_price

SEED = 100
MODEL = "cointegrated/rubert-tiny2"
REVISION = "2ce1adccbe025d151d8ea9e0b7b7dae79237db28"
THRESHOLD = 0.29
VERTICALS = {
    "Goods": "Товары",
    "Transport": "Транспорт",
    "Realty": "Недвижимость",
    "Services": "Услуги",
}


def load_data(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path, dtype=str, keep_default_na=False)
    data["payload"] = data["payload"].map(json.loads)
    return data


def build_candidates(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for row in data.itertuples(index=False):
        for idx, start, end in extract_spans(row.payload):
            text = row.payload[idx]["text"]
            candidate = text[start:end]
            rows.append({
                "chat_id": row.chat_id,
                "vertical": row.vertical,
                "text": text,
                "start": start,
                "end": end,
                "candidate": candidate,
                "label": int(candidate == getattr(row, "target", "NONE")),
            })
    return pd.DataFrame(rows, columns=[
        "chat_id", "vertical", "text", "start", "end", "candidate", "label",
    ])


def tokenize_candidates(data: pd.DataFrame, tokenizer) -> list[dict]:
    encoded = []
    for row in data.itertuples(index=False):
        left = ARTIFACT_PATTERN.sub(" ", row.text[:row.start])
        right = ARTIFACT_PATTERN.sub(" ", row.text[row.end:])
        left_ids = tokenizer.encode(left, add_special_tokens=False)[-80:]
        price_ids = tokenizer.encode(row.candidate, add_special_tokens=False)
        right_ids = tokenizer.encode(right, add_special_tokens=False)[:80]
        prefix = tokenizer.encode(
            "Категория: " + VERTICALS[row.vertical], add_special_tokens=False,
        )
        sep = tokenizer.sep_token_id
        ids = [tokenizer.cls_token_id, *prefix, sep, *left_ids, sep,
               *price_ids, sep, *right_ids, sep]
        if len(ids) > 256:
            raise ValueError("Последовательность превышает 256 токенов")
        encoded.append({
            "input_ids": ids,
            "attention_mask": [1] * len(ids),
            "labels": row.label,
        })
    return encoded


def predict_candidates(model, loader, device) -> list[float]:
    probabilities = []
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            logits = model(**batch).logits
            probabilities.extend(torch.softmax(logits, dim=-1)[:, 1].cpu().tolist())
    return probabilities


def select_answers(data: pd.DataFrame, candidates: pd.DataFrame) -> pd.Series:
    if candidates.empty:
        return pd.Series("NONE", index=data.index, dtype="string")

    accepted = candidates[candidates["probability"] >= THRESHOLD].copy()
    accepted["value"] = accepted["candidate"].map(normalize_price)
    accepted = accepted.sort_values(
        ["value", "probability"], ascending=[False, False], kind="stable",
        na_position="last",
    ).drop_duplicates("chat_id")
    predictions = accepted.set_index("chat_id")["candidate"]
    return data["chat_id"].map(predictions).astype("string").fillna("NONE")


def main() -> None:
    data_path = Path("data/processed")
    train = load_data(data_path / "train.csv")
    test = load_data(data_path / "test.csv")

    strata = train["vertical"] + "_" + (train["target"] != "NONE").astype(str)
    fit, dev = train_test_split(
        train, test_size=0.2, random_state=SEED, stratify=strata,
    )
    fit_candidates = build_candidates(fit)
    dev_candidates = build_candidates(dev)
    test_candidates = build_candidates(test)

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    collator = DataCollatorWithPadding(tokenizer=tokenizer, return_tensors="pt")
    fit_tokens = tokenize_candidates(fit_candidates, tokenizer)
    train_loader = DataLoader(
        fit_tokens, batch_size=16, shuffle=True, collate_fn=collator,
        generator=torch.Generator().manual_seed(SEED),
    )

    dev_tokens = tokenize_candidates(dev_candidates, tokenizer)
    dev_loader = DataLoader(dev_tokens, batch_size=32, collate_fn=collator)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, revision=REVISION, num_labels=2,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)

    for epoch in range(4):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad()
            loss = model(**batch).loss
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        dev_candidates["probability"] = predict_candidates(model, dev_loader, device)
        dev_predictions = dev[["chat_id", "vertical", "target"]].copy()
        dev_predictions["prediction"] = select_answers(dev, dev_candidates)
        score = macro_f1(dev_predictions)["Macro F1"]
        print(
            f"Эпоха {epoch + 1} - loss {total_loss / len(train_loader):.4f}, "
            f"dev Macro F1 {score:.4f}", flush=True,
        )

    if not test_candidates.empty:
        test_tokens = tokenize_candidates(test_candidates, tokenizer)
        test_loader = DataLoader(test_tokens, batch_size=32, collate_fn=collator)
        test_candidates["probability"] = predict_candidates(model, test_loader, device)
    answers = select_answers(test, test_candidates)

    answer = pd.DataFrame({"chat_id": test["chat_id"], "target_price": answers})
    if not answer["chat_id"].is_unique or answer["target_price"].isna().any():
        raise ValueError("В ответе есть дубликаты идентификаторов или пропуски")
    answer.to_csv("answer.csv", index=False)
    print(f"Сохранен answer.csv - {len(answer)} строк")
