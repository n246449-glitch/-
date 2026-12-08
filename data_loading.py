"""KazFakeCorpus жинағындағы қазақ тіліндегі жаңалықтарды жүктейді."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

import pandas as pd


ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = ROOT / "data" / "kazfake_kz.json"
CORPUS_URL = (
    "https://raw.githubusercontent.com/Anargul-Aimuratovna/news-veracity-corpus/"
    "bd9bdd36d1171f0031cc448c808ebee6ecacd6d0/data/external_validation_set.json"
)
MAX_DOWNLOAD_BYTES = 1_048_576
KAZAKH_LANGUAGE = "kk"
REAL_LABEL = 0
FAKE_LABEL = 1
LABEL_NAMES = {REAL_LABEL: "Шынайы", FAKE_LABEL: "Жалған"}
ARTICLE_COLUMNS = ["article_id", "title", "text", "subject", "date", "label"]
KAZAKH_LETTERS = re.compile(r"[әғқңөұүһі]", re.IGNORECASE)
CYRILLIC_WORDS = re.compile(r"[а-яёәғқңөұүһі]+")
KAZAKH_WORDS = {"және", "мен", "бұл", "бар", "жоқ", "болды", "болып", "жылы", "ел", "ол"}


class DatasetLoadError(ValueError):
    """Қазақша дерек файлының жолы, құрамы немесе пішімі жарамсыз."""


def require_kazakh(text: str) -> None:
    """Қазақша кирилл мәтінінің негізгі тіл белгілерін тексереді."""
    if not isinstance(text, str) or not text.strip() or len(text) > 50_000:
        raise ValueError("50 000 таңбаға дейінгі қазақша мәтін енгізіңіз.")
    words = CYRILLIC_WORDS.findall(text.casefold())
    cyrillic_count = sum(map(len, words))
    letter_count = sum(character.isalpha() for character in text)
    has_kazakh_marks = KAZAKH_LETTERS.search(text) or len(KAZAKH_WORDS.intersection(words)) >= 2
    if cyrillic_count * 2 <= letter_count or not has_kazakh_marks:
        raise ValueError("Жаңалық мәтінін қазақша, кирилл әліпбиімен жазыңыз.")


def validate_kazakh_texts(texts) -> None:
    """Оқытуға немесе сақтауға берілген әр мәтінді тексереді."""
    for index, text in enumerate(texts, start=1):
        try:
            require_kazakh(text)
        except ValueError as error:
            raise DatasetLoadError(
                f"{index}-жолда қазақша кирилл мәтіні қажет. Қазақша деректер қорын таңдаңыз."
            ) from error


def _kazakh_rows(data: object) -> list[dict]:
    """Ресми JSON экспортынан KZ белгісі бар жазбаларды іріктейді."""
    if not isinstance(data, list) or any(not isinstance(row, dict) for row in data):
        raise DatasetLoadError("Деректер KazFakeCorpus JSON тізімі түрінде болуы керек.")
    return [row for row in data if row.get("Language") == "KZ"]


def _to_articles(rows: list[dict]) -> pd.DataFrame:
    labels = {"REAL": REAL_LABEL, "FAKE": FAKE_LABEL}
    articles = []
    try:
        for row in rows:
            text = row["TEXT"].strip()
            title = " ".join(text.split())[:100]
            articles.append((
                f"kazfake-kz-{row['№']}", title, text, row["Source"], "", labels[row["Class"]]
            ))
    except (AttributeError, KeyError, TypeError) as error:
        raise DatasetLoadError("Қазақша жазбаның мәтіні, нөмірі немесе сынып белгісі жарамсыз.") from error

    frame = pd.DataFrame.from_records(articles, columns=ARTICLE_COLUMNS)
    if not frame["article_id"].is_unique or set(frame["label"]) != set(LABEL_NAMES):
        raise DatasetLoadError("Қазақша жазбалардың нөмірлері бірегей болып, екі сынып та қамтылуы керек.")
    validate_kazakh_texts(frame["text"])
    return frame


def load_kazakh(data_path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """KazFakeCorpus JSON файлынан тек қазақша деректерді оқиды."""
    path = Path(data_path).expanduser()
    if path.suffix.lower() != ".json":
        raise DatasetLoadError("Қазақша KazFakeCorpus үшін data/kazfake_kz.json файлын көрсетіңіз.")
    if not path.is_file() and path.resolve() == DEFAULT_DATA_PATH:
        return ensure_corpus()
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, ValueError) as error:
        raise DatasetLoadError(f"Қазақша дерек файлын оқу мүмкін болмады — {path}.") from error
    return _to_articles(_kazakh_rows(data))


def ensure_corpus() -> pd.DataFrame:
    """Жергілікті файлды оқиды немесе GitHub-тан қазақша бөлігін жүктеп сақтайды."""
    if DEFAULT_DATA_PATH.is_file():
        return load_kazakh(DEFAULT_DATA_PATH)
    request = Request(CORPUS_URL, headers={"User-Agent": "KazakhNewsCoursework/1.0"})
    try:
        with urlopen(request, timeout=35) as response:
            contents = response.read(MAX_DOWNLOAD_BYTES + 1)
    except OSError as error:
        raise DatasetLoadError(
            "Дерек файлын жүктеу сәтсіз болды. KazFakeCorpus файлын "
            "data/kazfake_kz.json жолына сақтап, импортты қайталаңыз."
        ) from error
    if len(contents) > MAX_DOWNLOAD_BYTES:
        raise DatasetLoadError("Дерек файлының көлемі күтілгеннен үлкен.")
    try:
        data = json.loads(contents.decode("utf-8-sig"))
    except (UnicodeError, ValueError) as error:
        raise DatasetLoadError("Жүктелген дерек файлы JSON ретінде оқылмады.") from error

    rows = _kazakh_rows(data)
    frame = _to_articles(rows)
    DEFAULT_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=DEFAULT_DATA_PATH.parent) as directory:
        temporary = Path(directory) / DEFAULT_DATA_PATH.name
        temporary.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(DEFAULT_DATA_PATH)
    return frame


def main() -> int:
    """Қазақша деректерді командалық жолдан жүктеп тексереді."""
    args = sys.argv[1:]
    usage = "Іске қосу үлгісі\n  python data_loading.py [қазақша_JSON_файлы]"
    if args in (["-h"], ["--help"]):
        print(usage)
        return 0
    if len(args) > 1:
        print(usage, file=sys.stderr)
        return 2
    try:
        frame = load_kazakh(args[0] if args else DEFAULT_DATA_PATH)
    except (DatasetLoadError, OSError) as error:
        print(f"Қазақша деректерді жүктеу мүмкін болмады. {error}", file=sys.stderr)
        return 1
    print(f"Қазақша жаңалықтар — {len(frame)}.")
    for label, name in LABEL_NAMES.items():
        print(f"{name} — {int(frame['label'].eq(label).sum())}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
