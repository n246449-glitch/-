"""Жалған жаңалықтарды жіктеу тәжірибесін басынан аяғына дейін орындайды."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from collections.abc import Sequence
from dataclasses import asdict, replace
from pathlib import Path

import pandas as pd

from data_loading import DEFAULT_DATA_PATH, KAZAKH_LANGUAGE, LABEL_NAMES, load_kazakh
from database import DB_ENV, DatabaseError, SQLiteStore, open_database
from evaluate import evaluate_models
from models import DEFAULT_BERT_CHECKPOINT, MODEL_NAMES
from preprocessing import (
    DEFAULT_SEED,
    CleaningStats,
    DataSplits,
    clean_news,
    split_news,
)
from train import DEFAULT_RUNS_DIR, TrainingConfig, train_models


MODEL_CODES = tuple(MODEL_NAMES)


class ProjectParser(argparse.ArgumentParser):
    """Командалық жолдың анықтамасы мен қателерін қазақ тілінде береді."""

    def format_help(self) -> str:
        text = super().format_help().replace("usage: ", "Іске қосу үлгісі\n  ", 1)
        return text.replace("\nПараметрлер:\n", "\nПараметрлер\n")

    def error(self, message: str) -> None:
        self.exit(2, "Пәрмен параметрлері жарамсыз. python main.py --help пәрменін қолданыңыз.\n")


def _smoke_config(config: TrainingConfig) -> TrainingConfig:
    """Шағын тексеруге арналған есептеу көлемін белгілейді."""
    return replace(
        config,
        baseline_max_features=3_000,
        baseline_min_df=1,
        keras_epochs=1,
        keras_batch_size=8,
        keras_max_tokens=1_500,
        keras_sequence_length=32,
        keras_embedding_dim=16,
        keras_lstm_units=8,
        keras_conv_filters=12,
        keras_dense_units=8,
        bert_epochs=1,
        bert_batch_size=8,
        bert_max_length=32,
    )


def _save_dataset_record(
    folder: Path,
    source: str | Path,
    stats: CleaningStats,
    splits: DataSplits,
    *,
    smoke: bool,
    seed: int,
) -> None:
    """Тәжірибенің дереккөзін, тазалау есебін және жазбалардың бөлінісін сақтайды."""
    partition_info = {}
    assignments = []
    for name, frame in (
        ("train", splits.train), ("validation", splits.validation), ("test", splits.test)
    ):
        counts = frame["label"].value_counts()
        partition_info[name] = {
            "rows": len(frame),
            "labels": {str(label): int(counts.get(label, 0)) for label in LABEL_NAMES},
        }
        assignments.append(pd.DataFrame({
            "article_id": frame["article_id"],
            "split": name,
            "label": frame["label"],
        }))

    dataset_record = {
        "data_source": str(Path(source).expanduser().resolve()),
        "language": KAZAKH_LANGUAGE,
        "mode": "smoke" if smoke else "full",
        "seed": seed,
        "cleaning": asdict(stats),
        "splits": partition_info,
    }
    (folder / "dataset.json").write_text(
        json.dumps(dataset_record, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    pd.concat(assignments, ignore_index=True).to_csv(
        folder / "splits.csv", index=False, encoding="utf-8-sig"
    )


def run_experiment(
    data_path: str | Path = DEFAULT_DATA_PATH,
    output_dir: str | Path = DEFAULT_RUNS_DIR,
    *,
    model_ids: str | Sequence[str] = MODEL_CODES,
    config: TrainingConfig = TrainingConfig(),
    smoke: bool = False,
    database_path: str | Path | None = None,
) -> Path:
    """Деректерді дайындап, модельдерді оқытады және тест нәтижесін сақтайды."""
    selected = (model_ids,) if isinstance(model_ids, str) else tuple(model_ids)
    if not selected or not set(selected).issubset(MODEL_CODES):
        raise ValueError(f"Жарамды модель кодтарын көрсетіңіз — {', '.join(MODEL_CODES)}.")
    if not 0 <= config.seed < 2**32:
        raise ValueError("Кездейсоқ сандар генераторының бастапқы мәні 0 мен 2³² − 1 аралығында болуы керек.")

    source = Path(data_path).expanduser()
    if source.suffix.lower() in {".db", ".sqlite", ".sqlite3"} and not source.is_dir():
        if not source.is_file():
            raise DatabaseError(f"SQLite дереккөзі табылмады — {source}.")
        source_store = SQLiteStore(source)
        raw = source_store.load_articles()
        store = source_store
        if database_path is not None or os.environ.get(DB_ENV):
            store = open_database(database_path)
    else:
        raw = load_kazakh(source)
        store = open_database(database_path)
    cleaned, stats = clean_news(raw)
    if set(cleaned["label"]) != set(LABEL_NAMES):
        raise ValueError("Тазалаудан кейін екі сыныпта да жазбалар сақталуы керек.")

    print(f"Қазақша жазбалар — {stats.input_rows}. Тазалаудан кейін — {stats.output_rows}.")
    print(
        f"Мазмұны бос — {stats.empty_rows}. "
        f"Белгісі қайшы — {stats.conflicting_rows}. Қайталанған — {stats.duplicate_rows}."
    )
    destination = Path(output_dir).expanduser()
    splits = split_news(cleaned, seed=config.seed)
    if smoke:
        # Іріктеу бөліністен кейін жасалады, сондықтан ұқсас мәтіндер бірге қалады.
        sampled = []
        for part, limit in zip((splits.train, splits.validation, splits.test), (16, 4, 4)):
            rows_per_class = min(limit, int(part["label"].value_counts().min()))
            sampled.append(part.groupby("label").sample(n=rows_per_class, random_state=config.seed))
        splits = DataSplits(*sampled)
        config = _smoke_config(config)
        destination /= "smoke"
        print("Шағын тексеру режимі.")
    else:
        print("Толық тәжірибе режимі.")

    print(
        f"Оқыту — {len(splits.train)}, валидация — {len(splits.validation)}, "
        f"тест — {len(splits.test)} жазба.",
        flush=True,
    )

    from eda import run_eda

    dataset_id = store.save_articles(raw)
    manifest = train_models(
        splits.train, splits.validation, destination, model_ids=selected, config=config
    )
    run_dir = manifest.parent
    _save_dataset_record(run_dir, data_path, stats, splits, smoke=smoke, seed=config.seed)
    eda_dir = run_eda(raw, splits.train, run_dir / "eda", seed=config.seed)
    print(f"Барлау талдауының нәтижелері — {eda_dir.resolve()}.", flush=True)

    comparison = evaluate_models(splits.test, manifest)
    store.save_experiment(dataset_id, manifest)
    print(f"Жаңалықтар мен тәжірибе нәтижелері SQLite қорына жазылды — {store.path}.")
    summary_columns = ["Модель", "Дәлдік (accuracy)", "macro-F1", "ROC-AUC"]
    print("Тест жиынындағы модельдер салыстыруы")
    print(comparison[summary_columns].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"Тәжірибе нәтижелері — {run_dir.resolve()}.", flush=True)
    return manifest


def _parser() -> ProjectParser:
    """Командалық жолдағы тәжірибе параметрлерін сипаттайды."""
    parser = ProjectParser(
        prog="python main.py",
        add_help=False,
        allow_abbrev=False,
        description="Қазақша жаңалықтарды дайындау, модельдерді оқыту және бағалау.",
    )
    options = parser.add_argument_group("Параметрлер")
    options.add_argument("-h", "--help", action="help", help="Анықтаманы көрсету.")
    options.add_argument(
        "--data", type=Path, default=DEFAULT_DATA_PATH, metavar="ЖОЛ",
        help="Қазақша KazFakeCorpus JSON немесе SQLite файлы. Әдепкі файл — data/kazfake_kz.json.",
    )
    options.add_argument(
        "--output", type=Path, default=DEFAULT_RUNS_DIR, metavar="БУМА",
        help="Нәтижелер сақталатын бума. Әдепкі бума — artifacts_kk.",
    )
    options.add_argument(
        "--models", nargs="+", choices=MODEL_CODES, default=MODEL_CODES, metavar="КОД",
        help=f"Модель кодтары — {', '.join(MODEL_CODES)}. Әдепкіде барлығы таңдалады.",
    )
    options.add_argument(
        "--seed", type=int, default=DEFAULT_SEED, metavar="САН",
        help=f"Кездейсоқ сандар генераторының бастапқы мәні. Әдепкі мәні — {DEFAULT_SEED}.",
    )
    options.add_argument(
        "--bert-checkpoint", default=DEFAULT_BERT_CHECKPOINT, metavar="ЖОЛ",
        help="Көптілді BERT салмақтарының бумасы немесе Hugging Face атауы.",
    )
    options.add_argument(
        "--smoke", action="store_true",
        help="Бөліністі ықшамдап, нейрондық модельдерді бір дәуір оқыту.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Тәжірибені командалық жолдан іске қосады."""
    args = _parser().parse_args(argv)
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    logging.getLogger("tensorflow").setLevel(logging.ERROR)

    config = TrainingConfig(seed=args.seed, bert_checkpoint=args.bert_checkpoint)
    try:
        run_experiment(
            args.data, args.output, model_ids=args.models, config=config, smoke=args.smoke
        )
    except ValueError as error:
        print(f"Тәжірибені орындау мүмкін болмады. {error}", file=sys.stderr)
        return 1
    except RuntimeError as error:
        print(f"Орындау кезінде қате шықты. {error}", file=sys.stderr)
        return 1
    except ImportError:
        print("Жобаның Python тәуелділіктерін орнатыңыз.", file=sys.stderr)
        return 1
    except OSError:
        print("Деректерді оқу немесе нәтижелерді сақтау кезінде файлдық қате шықты.", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nТәжірибе тоқтатылды.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
