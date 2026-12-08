"""Модельдерді оқыту, валидациялау және бақылау нүктелерін сақтау."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score

from data_loading import FAKE_LABEL, KAZAKH_LANGUAGE, LABEL_NAMES, validate_kazakh_texts
from models import (
    BASELINE_MODEL,
    BERT_MODEL,
    DEFAULT_BERT_CHECKPOINT,
    DEFAULT_BERT_MAX_LENGTH,
    KERAS_MODELS,
    MODEL_NAMES,
    build_baseline,
    build_bert_model,
    build_keras_model,
    tokenize_bert_batch,
)
from preprocessing import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_SEED,
    DEFAULT_SEQUENCE_LENGTH,
    build_text_vectorizer,
)

if TYPE_CHECKING:
    from tensorflow.keras.layers import TextVectorization


DEFAULT_RUNS_DIR = Path(__file__).resolve().parent / "artifacts_kk"
THRESHOLD = 0.5


@dataclass(frozen=True)
class TrainingConfig:
    """Оқыту параметрлері мен тәжірибені қайталауға арналған бастапқы мәндер."""

    seed: int = DEFAULT_SEED
    patience: int = 2
    baseline_c_values: tuple[float, ...] = (0.1, 1.0, 5.0)
    baseline_max_features: int = 60_000
    baseline_min_df: int = 2
    keras_epochs: int = 8
    keras_batch_size: int = 64
    keras_max_tokens: int = DEFAULT_MAX_TOKENS
    keras_sequence_length: int = DEFAULT_SEQUENCE_LENGTH
    keras_embedding_dim: int = 128
    keras_lstm_units: int = 64
    keras_conv_filters: int = 96
    keras_kernel_size: int = 5
    keras_dense_units: int = 64
    keras_learning_rate: float = 1e-3
    keras_dropout: float = 0.30
    bert_checkpoint: str = DEFAULT_BERT_CHECKPOINT
    bert_epochs: int = 3
    bert_batch_size: int = 8
    bert_max_length: int = DEFAULT_BERT_MAX_LENGTH
    bert_learning_rate: float = 2e-5


def _write_json(path: Path, data: dict | list) -> None:
    """JSON файлын жазып болған соң ғана оны тұрақты атауға ауыстырады."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _scores(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    """0,5 шегі бойынша жалпы дәлдік пен екі сыныптың орташа F1 мәнін есептейді."""
    predictions = (probabilities > THRESHOLD).astype(np.int8)
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(
            labels, predictions, labels=list(LABEL_NAMES), average="macro", zero_division=0
        )),
    }


def _log_epoch(epoch: int, val_loss: float, val_f1: float) -> None:
    print(
        f"  {epoch}-дәуір. Валидация шығыны — {val_loss:.4f}, macro-F1 — {val_f1:.4f}.",
        flush=True,
    )


def _train_baseline(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    folder: Path,
    config: TrainingConfig,
) -> dict:
    """C мәндерін бірдей TF-IDF белгілерінде салыстырады."""
    if not config.baseline_c_values or any(c <= 0 for c in config.baseline_c_values):
        raise ValueError("Логистикалық регрессияға кемінде бір оң C мәнін беріңіз.")

    pipeline = build_baseline(
        min_df=config.baseline_min_df, max_features=config.baseline_max_features, seed=config.seed
    )
    tfidf = pipeline.named_steps["tfidf"]
    train_vectors = tfidf.fit_transform(train["model_text"])
    val_vectors = tfidf.transform(validation["model_text"])
    train_labels = train["label"].to_numpy(dtype=np.int64)
    val_labels = validation["label"].to_numpy(dtype=np.int64)

    trials = []
    best_classifier = None
    best_trial = None
    for c_value in config.baseline_c_values:
        classifier = clone(pipeline.named_steps["classifier"]).set_params(C=c_value)
        classifier.fit(train_vectors, train_labels)
        fake_column = classifier.classes_.tolist().index(FAKE_LABEL)
        probabilities = classifier.predict_proba(val_vectors)[:, fake_column]
        scores = _scores(val_labels, probabilities)
        trial = {"c": c_value, "validation": scores}
        trials.append(trial)
        print(
            f"  C = {c_value:g}. Валидация macro-F1 — {scores['macro_f1']:.4f}.",
            flush=True,
        )
        if best_trial is None or scores["macro_f1"] > best_trial["validation"]["macro_f1"]:
            best_trial = trial
            best_classifier = classifier

    pipeline.set_params(classifier=best_classifier)
    joblib.dump(pipeline, folder / "model.joblib")
    return {
        "artifact": "model.joblib",
        "regularization_c": best_trial["c"],
        "validation": best_trial["validation"],
        "trials": trials,
    }


def _neural_result(folder: Path, artifact: str, history: list[dict]) -> dict:
    """Оқыту тарихын сақтап, валидацияда үздік болған дәуірді белгілейді."""
    _write_json(folder / "history.json", history)
    best = max(history, key=lambda row: row["val_macro_f1"])
    return {
        "artifact": artifact,
        "history": "history.json",
        "best_epoch": best["epoch"],
        "validation": {
            "loss": best["val_loss"],
            "accuracy": best["val_accuracy"],
            "macro_f1": best["val_macro_f1"],
        },
    }


def _train_keras(
    model_id: str,
    vectorizer: TextVectorization,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    folder: Path,
    config: TrainingConfig,
) -> dict:
    """Keras моделін оқытып, валидация macro-F1 мәні жоғары нұсқаны сақтайды."""
    import tensorflow as tf

    keras = tf.keras
    keras.utils.set_random_seed(config.seed)
    model = build_keras_model(
        model_id,
        vectorizer,
        embedding_dim=config.keras_embedding_dim,
        lstm_units=config.keras_lstm_units,
        conv_filters=config.keras_conv_filters,
        kernel_size=config.keras_kernel_size,
        dense_units=config.keras_dense_units,
        dropout=config.keras_dropout,
        learning_rate=config.keras_learning_rate,
    )
    # Мәтіндік қабатпен үйлесімді болуы үшін XLA жинақтауы өшіріледі.
    model.compile(
        optimizer=model.optimizer,
        loss=model.loss,
        metrics=[
            keras.metrics.BinaryAccuracy(name="accuracy", threshold=THRESHOLD),
            keras.metrics.TruePositives(name="tp", thresholds=THRESHOLD),
            keras.metrics.TrueNegatives(name="tn", thresholds=THRESHOLD),
            keras.metrics.FalsePositives(name="fp", thresholds=THRESHOLD),
            keras.metrics.FalseNegatives(name="fn", thresholds=THRESHOLD),
        ],
        jit_compile=False,
    )

    def make_batches(frame: pd.DataFrame, *, shuffle: bool) -> tf.data.Dataset:
        dataset = tf.data.Dataset.from_tensor_slices((
            frame["model_text"].tolist(), frame["label"].to_numpy(dtype=np.float32)
        ))
        if shuffle:
            dataset = dataset.shuffle(min(len(frame), 4096), seed=config.seed)
        return dataset.batch(config.keras_batch_size).prefetch(tf.data.AUTOTUNE)

    class ValidationMacroF1(keras.callbacks.Callback):
        """Валидацияның қателер матрицасынан екі сыныптың F1 мәнін шығарады."""

        def on_epoch_end(self, epoch, logs=None):
            tp, tn, fp, fn = (float(logs[f"val_{key}"]) for key in ("tp", "tn", "fp", "fn"))
            positive_f1 = 2 * tp / (2 * tp + fp + fn)
            negative_f1 = 2 * tn / (2 * tn + fp + fn)
            logs["val_macro_f1"] = (positive_f1 + negative_f1) / 2
            _log_epoch(epoch + 1, logs["val_loss"], logs["val_macro_f1"])

    # Алғашқы кері шақыру macro-F1 мәнін қалған екі кері шақыруға береді.
    callbacks = [
        ValidationMacroF1(),
        keras.callbacks.ModelCheckpoint(
            folder / "model.keras", monitor="val_macro_f1", mode="max", save_best_only=True
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_macro_f1", mode="max", patience=config.patience
        ),
    ]
    fitted = model.fit(
        make_batches(train, shuffle=True),
        validation_data=make_batches(validation, shuffle=False),
        epochs=config.keras_epochs,
        callbacks=callbacks,
        shuffle=False,
        verbose=0,
    )
    keys = ("loss", "accuracy", "val_loss", "val_accuracy", "val_macro_f1")
    history = [
        {"epoch": index + 1, **{key: float(fitted.history[key][index]) for key in keys}}
        for index in range(len(fitted.epoch))
    ]
    return _neural_result(folder, "model.keras", history)


def _bert_epoch(model, batches, device, optimizer=None, scheduler=None) -> dict[str, float]:
    """PyTorch арқылы бір оқыту немесе валидация дәуірін орындайды."""
    import torch

    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    labels_seen = []
    probabilities = []
    with torch.set_grad_enabled(training):
        for batch in batches:
            labels = batch["labels"]
            if training:
                optimizer.zero_grad(set_to_none=True)
            result = model(**batch.to(device))
            if training:
                result.loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
            total_loss += result.loss.detach().item() * len(labels)
            scores = result.logits.detach().softmax(dim=1)[:, FAKE_LABEL]
            probabilities.append(scores.cpu().numpy())
            labels_seen.append(labels.numpy())

    all_labels = np.concatenate(labels_seen)
    metrics = _scores(all_labels, np.concatenate(probabilities))
    metrics["loss"] = total_loss / len(all_labels)
    return metrics


def _train_bert(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    folder: Path,
    config: TrainingConfig,
) -> dict:
    """BERT салмақтарын жаңалықтарды жіктеу міндетіне бейімдейді."""
    import torch
    from torch.utils.data import DataLoader
    from transformers import get_linear_schedule_with_warmup

    torch.manual_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Есептеу құрылғысы — {device.type.upper()}.", flush=True)
    tokenizer, model = build_bert_model(config.bert_checkpoint)
    model.to(device)

    def collate(rows):
        texts, labels = zip(*rows)
        batch = tokenize_bert_batch(tokenizer, texts, max_length=config.bert_max_length)
        batch["labels"] = torch.tensor(labels, dtype=torch.long)
        return batch

    def make_batches(frame: pd.DataFrame, *, shuffle: bool) -> DataLoader:
        records = list(frame[["model_text", "label"]].itertuples(index=False, name=None))
        return DataLoader(
            records,
            batch_size=config.bert_batch_size,
            shuffle=shuffle,
            collate_fn=collate,
            generator=torch.Generator().manual_seed(config.seed),
        )

    training_batches = make_batches(train, shuffle=True)
    validation_batches = make_batches(validation, shuffle=False)
    total_steps = config.bert_epochs * len(training_batches)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.bert_learning_rate, weight_decay=0.01
    )
    scheduler = get_linear_schedule_with_warmup(optimizer, total_steps // 10, total_steps)

    checkpoint = folder / "checkpoint"
    best_f1 = -1.0
    missed_epochs = 0
    history = []
    for epoch in range(1, config.bert_epochs + 1):
        train_scores = _bert_epoch(model, training_batches, device, optimizer, scheduler)
        val_scores = _bert_epoch(model, validation_batches, device)
        history.append({
            "epoch": epoch,
            "loss": train_scores["loss"],
            "accuracy": train_scores["accuracy"],
            "val_loss": val_scores["loss"],
            "val_accuracy": val_scores["accuracy"],
            "val_macro_f1": val_scores["macro_f1"],
        })
        _log_epoch(epoch, val_scores["loss"], val_scores["macro_f1"])

        if val_scores["macro_f1"] > best_f1:
            best_f1 = val_scores["macro_f1"]
            missed_epochs = 0
            model.save_pretrained(checkpoint, safe_serialization=True)
            tokenizer.save_pretrained(checkpoint)
        else:
            missed_epochs += 1
            if missed_epochs >= config.patience:
                break

    return _neural_result(folder, "checkpoint", history)


def train_models(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    output_dir: str | Path = DEFAULT_RUNS_DIR,
    *,
    model_ids: str | Sequence[str] = tuple(MODEL_NAMES),
    config: TrainingConfig = TrainingConfig(),
) -> Path:
    """Таңдалған модельдерді оқытып, тәжірибе манифесінің жолын қайтарады."""
    requested = (model_ids,) if isinstance(model_ids, str) else tuple(model_ids)
    unknown = sorted(set(requested) - set(MODEL_NAMES))
    if unknown:
        raise ValueError(f"Белгісіз модельдер — {', '.join(unknown)}.")
    if not requested:
        raise ValueError("Оқыту үшін кемінде бір модельді таңдаңыз.")
    if min(
        config.patience,
        config.keras_epochs,
        config.keras_batch_size,
        config.bert_epochs,
        config.bert_batch_size,
    ) < 1:
        raise ValueError("Дәуір саны, топтама көлемі және ерте тоқтату шегі оң болуы керек.")

    required = {"article_id", "model_text", "label"}
    for frame in (train, validation):
        if not required.issubset(frame.columns) or set(frame["label"]) != set(LABEL_NAMES):
            raise ValueError("Оқыту мен валидацияға тазаланған мәтіндер және екі сынып қажет.")
        validate_kazakh_texts(frame["model_text"])
    if set(train["article_id"]) & set(validation["article_id"]):
        raise ValueError("Оқыту мен валидация жиындарында ортақ жазбалар бар.")

    run_dir = Path(output_dir).expanduser() / f"run-{uuid4().hex[:12]}"
    run_dir.mkdir(parents=True)
    manifest_path = run_dir / "manifest.json"
    records = {}
    manifest = {
        "language": KAZAKH_LANGUAGE, "config": asdict(config),
        "threshold": THRESHOLD, "models": records,
    }
    print(f"Тәжірибе бумасы — {run_dir.resolve()}.", flush=True)

    vectorizer = None
    for model_id in MODEL_NAMES:
        if model_id not in requested:
            continue
        folder = run_dir / "models" / model_id
        folder.mkdir(parents=True)
        print(f"{MODEL_NAMES[model_id]} моделін оқыту басталды.", flush=True)

        if model_id == BASELINE_MODEL:
            record = _train_baseline(train, validation, folder, config)
        elif model_id in KERAS_MODELS:
            if vectorizer is None:
                import tensorflow as tf

                # TensorFlow жеделдеткіш жадын жұмыс көлеміне қарай бөледі.
                for gpu in tf.config.list_physical_devices("GPU"):
                    if not tf.config.experimental.get_memory_growth(gpu):
                        try:
                            tf.config.experimental.set_memory_growth(gpu, True)
                        except (RuntimeError, ValueError):
                            # Іске қосылған не виртуалды құрылғының баптауы сақталады.
                            pass
                vectorizer = build_text_vectorizer(
                    train["model_text"],
                    max_tokens=config.keras_max_tokens,
                    sequence_length=config.keras_sequence_length,
                )
            record = _train_keras(model_id, vectorizer, train, validation, folder, config)
        elif model_id == BERT_MODEL:
            record = _train_bert(train, validation, folder, config)

        # Жүктеуші жолдарды манифест тұрған бумадан бастап іздейді.
        for key in ("artifact", "history"):
            if key in record:
                record[key] = (folder.relative_to(run_dir) / record[key]).as_posix()
        records[model_id] = record
        _write_json(manifest_path, manifest)

    print(f"Оқыту аяқталды. Тәжірибе манифесі — {manifest_path.resolve()}.", flush=True)
    return manifest_path
