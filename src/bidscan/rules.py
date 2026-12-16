import re

SPACE = r"[ \t\u00a0\u202f]*"
NUMBER = r"\d+(?:[.,]\d+|[ \u00a0\u202f]\d{3}(?!\d))*"
SCALE = r"(?:тысяч(?:а|и|у)?|тыс|миллион(?:ов|а)?|млн|млрд|к|т\.?)"
CURRENCY = r"(?:рублей|рубля|рубль|руб|р|₽)"
THOUSAND_RUBLES = rf"т\.{SPACE}р\.?"

PRICE_PATTERN = re.compile(
    rf"{NUMBER}(?:{SPACE}(?:"
    rf"{THOUSAND_RUBLES}|"
    rf"{SCALE}(?:{SPACE}{CURRENCY})?|"
    rf"{CURRENCY}"
    rf")(?!\w))?",
    re.IGNORECASE)

ARTIFACT_PATTERN = re.compile(
    r"<[A-Z_]+-#\d+>|\\u[0-9a-fA-F]{4}"
)

UNIT_PATTERN = re.compile(
    rf"{SPACE}(?:кг|грамм(?:ов|а)?|тонн(?:а|ы|у)?|см|мм|"
    r"метр(?:ов|а)?|м[²³]|час(?:а|ов)?|минут(?:а|ы|у)?|"
    r"секунд(?:а|ы|у)?|шт\.?|штук(?:а|и|у)?|"
    r"пал{1,2}ет(?:а|ы|ов)?)(?!\w)",
    re.IGNORECASE,
)

DIMENSION_LEFT = re.compile(
    rf"\d{SPACE}[xх×]{SPACE}$",
    re.IGNORECASE,
)

DIMENSION_RIGHT = re.compile(
    rf"{SPACE}[xх×]{SPACE}\d",
    re.IGNORECASE,
)


def is_non_price(text: str, match: re.Match[str]) -> bool:
    if re.fullmatch(NUMBER, match.group()) is None:
        return False

    before = text[:match.start()]
    after = text[match.end():]

    return bool(
        UNIT_PATTERN.match(after)
        or DIMENSION_LEFT.search(before)
        or DIMENSION_RIGHT.match(after)
    )


def extract_candidates(dialogue: list[dict]) -> list[str]:
    return [
        dialogue[idx]["text"][start:end]
        for idx, start, end in extract_spans(dialogue)
    ]


def normalize_price(candidate: str) -> float | None:
    match = re.match(NUMBER, candidate)

    if match is None:
        return None

    number = re.sub(r"\s+", "", match.group())
    suffix = candidate[match.end():].strip().lower()

    multiplier = 1

    if suffix.startswith("млрд"):
        multiplier = 1_000_000_000
    elif suffix.startswith(("млн", "миллион")):
        multiplier = 1_000_000
    elif suffix.startswith(("к", "т")):
        multiplier = 1_000

    grouped = re.fullmatch(
        r"\d{1,3}([.,])\d{3}(?:\1\d{3})*",
        number,
    )

    if grouped and (
        multiplier == 1 or number.count(grouped.group(1)) > 1
    ):
        number = number.replace(grouped.group(1), "")
    else:
        number = number.replace(",", ".")

    try:
        return float(number) * multiplier
    except ValueError:
        return None


def predict(dialogue: list[dict]) -> str:
    best_candidate = "NONE"
    best_value = None

    for candidate in extract_candidates(dialogue):
        value = normalize_price(candidate)

        if value is None:
            continue

        if best_value is None or value > best_value:
            best_candidate = candidate
            best_value = value

    return best_candidate


def extract_spans(
    dialogue: list[dict],
    filtered: bool = True,
) -> list[tuple[int, int, int]]:
    spans = []

    for idx, message in enumerate(dialogue):
        if message["side"] is True:
            continue

        raw = message["text"]
        text = ARTIFACT_PATTERN.sub("\n", raw)

        positions = []
        cursor = 0

        for artifact in ARTIFACT_PATTERN.finditer(raw):
            positions.extend(range(cursor, artifact.start()))
            positions.append(artifact.start())
            cursor = artifact.end()

        positions.extend(range(cursor, len(raw)))

        for match in PRICE_PATTERN.finditer(text):
            if filtered and is_non_price(text, match):
                continue

            start = positions[match.start()]
            end = positions[match.end() - 1] + 1

            spans.append((idx, start, end))

    return spans
