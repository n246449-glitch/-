"""Қазақша деректерді, тәжірибелерді және жеке болжамдарды SQLite қорына жазады."""

from __future__ import annotations

import json
import os
import sqlite3
import sys
from contextlib import closing, contextmanager
from hashlib import sha256
from pathlib import Path, PureWindowsPath

import pandas as pd

from data_loading import (
    ARTICLE_COLUMNS, DEFAULT_DATA_PATH, KAZAKH_LANGUAGE, LABEL_NAMES,
    load_kazakh, require_kazakh, validate_kazakh_texts,
)


DB_ENV = "KURSOVOI_KK_DB"
DEFAULT_DB_PATH = Path(__file__).resolve().parent / "kursovoi_kk.db"
LABEL_CODES = {name: code for code, name in LABEL_NAMES.items()}

SCHEMA = """
CREATE TABLE IF NOT EXISTS fnd_datasets (
    dataset_id TEXT PRIMARY KEY,
    article_count INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS fnd_articles (
    dataset_id TEXT NOT NULL REFERENCES fnd_datasets(dataset_id),
    article_id TEXT NOT NULL,
    title TEXT NOT NULL,
    text TEXT NOT NULL,
    subject TEXT NOT NULL,
    published_date TEXT NOT NULL,
    label INTEGER NOT NULL CHECK (label IN (0, 1)),
    PRIMARY KEY (dataset_id, article_id)
);
CREATE TABLE IF NOT EXISTS fnd_runs (
    run_id TEXT PRIMARY KEY,
    dataset_id TEXT NOT NULL REFERENCES fnd_datasets(dataset_id),
    mode TEXT NOT NULL CHECK (mode IN ('full', 'smoke')),
    metadata_json TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (run_id, dataset_id)
);
CREATE TABLE IF NOT EXISTS fnd_splits (
    run_id TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    article_id TEXT NOT NULL,
    split TEXT NOT NULL CHECK (split IN ('train', 'validation', 'test')),
    PRIMARY KEY (run_id, article_id),
    FOREIGN KEY (run_id, dataset_id) REFERENCES fnd_runs(run_id, dataset_id),
    FOREIGN KEY (dataset_id, article_id) REFERENCES fnd_articles(dataset_id, article_id)
);
CREATE TABLE IF NOT EXISTS fnd_metrics (
    run_id TEXT NOT NULL REFERENCES fnd_runs(run_id),
    model_id TEXT NOT NULL,
    test_rows INTEGER NOT NULL,
    accuracy REAL NOT NULL,
    precision REAL NOT NULL,
    recall REAL NOT NULL,
    f1 REAL NOT NULL,
    macro_f1 REAL NOT NULL,
    roc_auc REAL NOT NULL,
    validation_macro_f1 REAL NOT NULL,
    PRIMARY KEY (run_id, model_id)
);
CREATE TABLE IF NOT EXISTS fnd_test_predictions (
    run_id TEXT NOT NULL,
    model_id TEXT NOT NULL,
    article_id TEXT NOT NULL,
    predicted_label INTEGER NOT NULL CHECK (predicted_label IN (0, 1)),
    fake_probability REAL NOT NULL CHECK (fake_probability BETWEEN 0 AND 1),
    PRIMARY KEY (run_id, model_id, article_id),
    FOREIGN KEY (run_id, model_id) REFERENCES fnd_metrics(run_id, model_id),
    FOREIGN KEY (run_id, article_id) REFERENCES fnd_splits(run_id, article_id)
);
CREATE TABLE IF NOT EXISTS fnd_manual_predictions (
    prediction_id INTEGER PRIMARY KEY,
    run_id TEXT NOT NULL,
    model_id TEXT NOT NULL,
    text TEXT NOT NULL,
    predicted_label INTEGER NOT NULL CHECK (predicted_label IN (0, 1)),
    fake_probability REAL NOT NULL CHECK (fake_probability BETWEEN 0 AND 1),
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
"""


class DatabaseError(RuntimeError):
    """SQLite дерекқорын ашу немесе жазу қатесі."""


class SQLiteStore:
    """Жеке операцияларды транзакциямен орындайтын SQLite қоймасы."""

    def __init__(self, path: str | Path):
        if os.name != "nt" and PureWindowsPath(path).drive:
            raise DatabaseError("Windows дерекқор жолы осы ортада қолжетімсіз. Жергілікті жолды беріңіз.")
        self.path = Path(path).expanduser().resolve()
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self._transaction() as connection:
                connection.executescript("BEGIN;\n" + SCHEMA)
        except OSError as error:
            raise DatabaseError(f"Дерекқор бумасын ашу мүмкін болмады — {self.path}.") from error

    @contextmanager
    def _transaction(self):
        try:
            with closing(sqlite3.connect(self.path, timeout=30)) as connection:
                connection.execute("PRAGMA foreign_keys = ON")
                with connection:
                    yield connection
        except sqlite3.Error as error:
            raise DatabaseError(f"SQLite дерекқорындағы операция орындалмады — {self.path}.") from error

    def save_articles(self, raw: pd.DataFrame) -> str:
        """Бастапқы жазбаларды сақтап, деректер нұсқасының идентификаторын береді."""
        validate_kazakh_texts(raw["text"])
        rows = list(raw[ARTICLE_COLUMNS].itertuples(index=False, name=None))
        digest = sha256()
        for row in rows:
            contents = json.dumps(row, ensure_ascii=False, separators=(",", ":"))
            digest.update((contents + "\n").encode("utf-8"))
        dataset_id = digest.hexdigest()

        with self._transaction() as connection:
            inserted = connection.execute(
                "INSERT INTO fnd_datasets VALUES (?, ?) ON CONFLICT(dataset_id) DO NOTHING",
                (dataset_id, len(rows)),
            )
            if inserted.rowcount:
                connection.executemany(
                    "INSERT INTO fnd_articles VALUES (?, ?, ?, ?, ?, ?, ?)",
                    ((dataset_id, *row) for row in rows),
                )
        return dataset_id

    def load_articles(self) -> pd.DataFrame:
        """Соңғы импортталған деректер нұсқасын бастапқы ретімен оқиды."""
        with self._transaction() as connection:
            dataset = connection.execute(
                "SELECT dataset_id FROM fnd_datasets ORDER BY rowid DESC LIMIT 1"
            ).fetchone()
            if dataset is None:
                raise DatabaseError("Алдымен қазақша жазбаларды SQLite қорына импорттаңыз.")
            rows = connection.execute(
                "SELECT article_id, title, text, subject, published_date, label "
                "FROM fnd_articles WHERE dataset_id = ? ORDER BY rowid",
                dataset,
            ).fetchall()
        frame = pd.DataFrame.from_records(rows, columns=ARTICLE_COLUMNS)
        validate_kazakh_texts(frame["text"])
        return frame

    def save_experiment(self, dataset_id: str, manifest_path: str | Path) -> None:
        """Аяқталған тәжірибенің бөлінісін, метрикалары мен тест болжамдарын бірге жазады."""
        manifest = Path(manifest_path)
        folder = manifest.parent
        run_id = folder.name
        dataset = json.loads((folder / "dataset.json").read_text(encoding="utf-8"))
        trained = json.loads(manifest.read_text(encoding="utf-8"))
        if trained.get("language") != KAZAKH_LANGUAGE:
            raise DatabaseError("SQLite қорына қазақша оқытылған тәжірибені тіркеңіз.")
        metadata = json.dumps({
            "dataset": dataset,
            "manifest": trained,
            "histories": {
                code: json.loads((folder / row["history"]).read_text(encoding="utf-8"))
                for code, row in trained["models"].items() if "history" in row
            },
        }, ensure_ascii=False)
        splits = pd.read_csv(folder / "splits.csv", dtype={"article_id": str})
        metrics = pd.read_csv(folder / "evaluation/model_comparison.csv", float_precision="round_trip")
        predictions = pd.read_csv(folder / "evaluation/predictions.csv", float_precision="round_trip")
        metric_columns = [
            "Модель коды", "Тест жазбалары", "Дәлдік (accuracy)", "Нақтылық (precision)",
            "Толықтық (recall)", "F1", "macro-F1", "ROC-AUC", "Валидация macro-F1",
        ]
        prediction_columns = [
            "Модель коды", "Жазба коды", "Болжанған сынып", "Жалған сыныбының ықтималдығы",
        ]

        with self._transaction() as connection:
            inserted = connection.execute(
                "INSERT INTO fnd_runs (run_id, dataset_id, mode, metadata_json) VALUES (?, ?, ?, ?) "
                "ON CONFLICT(run_id) DO NOTHING",
                (run_id, dataset_id, dataset["mode"], metadata),
            )
            if not inserted.rowcount:
                previous = connection.execute(
                    "SELECT dataset_id FROM fnd_runs WHERE run_id = ?", (run_id,)
                ).fetchone()[0]
                if previous != dataset_id:
                    raise DatabaseError("Тәжірибе идентификаторы басқа деректерге тіркелген.")
                return
            connection.executemany(
                "INSERT INTO fnd_splits VALUES (?, ?, ?, ?)",
                ((run_id, dataset_id, article, split) for article, split in
                 splits[["article_id", "split"]].itertuples(index=False, name=None)),
            )
            connection.executemany(
                "INSERT INTO fnd_metrics VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                ((run_id, *row) for row in metrics[metric_columns].itertuples(index=False, name=None)),
            )
            connection.executemany(
                "INSERT INTO fnd_test_predictions VALUES (?, ?, ?, ?, ?)",
                ((run_id, model, article, LABEL_CODES[label], probability)
                 for model, article, label, probability in
                 predictions[prediction_columns].itertuples(index=False, name=None)),
            )

    def save_prediction(
        self, run_id: str, model_id: str, text: str, label: int, fake_probability: float
    ) -> None:
        """Пайдаланушы енгізген мәтінді және модельдің болжамын тіркейді."""
        require_kazakh(text)
        with self._transaction() as connection:
            connection.execute(
                "INSERT INTO fnd_manual_predictions "
                "(run_id, model_id, text, predicted_label, fake_probability) VALUES (?, ?, ?, ?, ?)",
                (run_id, model_id, text, label, fake_probability),
            )


def open_database(path: str | Path | None = None) -> SQLiteStore:
    """Көрсетілген жолдан немесе қазақша дерекқордың әдепкі жолынан ашады."""
    target = path if path is not None else os.environ.get(DB_ENV) or DEFAULT_DB_PATH
    return SQLiteStore(target)


def main() -> int:
    """Бұрын оқытылған модельдерді қайта оқытпай, дайын деректерді импорттайды."""
    args = sys.argv[1:]
    usage = "Іске қосу үлгісі\n  python database.py [деректер_жолы] [манифест_жолы]"
    if args in (["-h"], ["--help"]):
        print(usage)
        return 0
    if len(args) > 2:
        print(usage, file=sys.stderr)
        return 2
    try:
        articles = load_kazakh(args[0] if args else DEFAULT_DATA_PATH)
        store = open_database()
        dataset_id = store.save_articles(articles)
        if len(args) == 2:
            store.save_experiment(dataset_id, args[1])
    except (OSError, ValueError, KeyError, DatabaseError) as error:
        print(f"Деректерді импорттау мүмкін болмады. {error}", file=sys.stderr)
        return 1
    print(f"{len(articles)} жаңалық SQLite қорына тіркелді — {store.path}.")
    if len(args) == 2:
        print("Тәжірибе нәтижелері SQLite қорына тіркелді.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
