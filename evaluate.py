"""Сақталған модельдерді бағалау және қате болжамдарды талдау."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)

from data_loading import FAKE_LABEL, KAZAKH_LANGUAGE, LABEL_NAMES, REAL_LABEL, validate_kazakh_texts
from models import (
    BASELINE_MODEL,
    BERT_MODEL,
    DEFAULT_BERT_MAX_LENGTH,
    KERAS_MODELS,
    MODEL_NAMES,
    build_bert_model,
    tokenize_bert_batch,
)
from preprocessing import standardize_kazakh


@dataclass(frozen=True)
class RunManifest:
    """Оқыту манифесі және оның артефактілеріне апаратын жолдар."""

    path: Path
    threshold: float
    config: dict
    models: dict

    def resolve_artifact(self, relative_path: str) -> Path:
        folder = self.path.parent
        path = (folder / relative_path).resolve()
        if not path.is_relative_to(folder) or not path.exists():
            raise ValueError(f"Тәжірибе бумасынан артефакт табылмады — {relative_path}.")
        return path


def read_manifest(path: str | Path) -> RunManifest:
    """Оқыту кезінде жазылған манифесті оқып, негізгі өрістерін тексереді."""
    path = Path(path).expanduser().resolve()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        threshold = float(data["threshold"])
        config = data["config"]
        models = data["models"]
    except (OSError, ValueError, TypeError, KeyError) as error:
        raise ValueError(f"Тәжірибе манифесін оқу мүмкін болмады — {path}.") from error

    if not 0 < threshold < 1 or not isinstance(config, dict) or not isinstance(models, dict):
        raise ValueError("Манифестегі жіктеу шегі, конфигурация немесе модельдер пішімі жарамсыз.")
    if data.get("language") != KAZAKH_LANGUAGE:
        raise ValueError("Қазақша оқытылған тәжірибенің манифесін таңдаңыз.")
    if not models or set(models) - set(MODEL_NAMES):
        raise ValueError("Манифесте жобаның кемінде бір оқытылған моделі болуы керек.")
    return RunManifest(path, threshold, config, models)


@dataclass(frozen=True)
class LoadedModel:
    """Сақталған модельдің ортақ ықтималдық интерфейсі."""

    model_id: str
    model: Any
    tokenizer: Any = None
    bert_max_length: int = DEFAULT_BERT_MAX_LENGTH
    device: str | None = None

    def predict_probabilities(
        self, texts: str | Sequence[str], *, batch_size: int = 32
    ) -> np.ndarray:
        """Тазаланған мәтіндер үшін жалған сынып ықтималдықтарын қайтарады."""
        if batch_size < 1:
            raise ValueError("Топтама көлемі кемінде бір болуы керек.")
        items = [texts] if isinstance(texts, str) else list(texts)
        if not items:
            return np.empty(0, dtype=float)

        scores = []
        if self.model_id == BASELINE_MODEL:
            fake_column = self.model.classes_.tolist().index(FAKE_LABEL)
        for offset in range(0, len(items), batch_size):
            batch = items[offset:offset + batch_size]
            if self.model_id == BASELINE_MODEL:
                probability = self.model.predict_proba(batch)[:, fake_column]
            elif self.model_id in KERAS_MODELS:
                import tensorflow as tf

                probability = self.model(tf.constant(batch), training=False).numpy().ravel()
            else:
                import torch

                inputs = tokenize_bert_batch(
                    self.tokenizer, batch, max_length=self.bert_max_length
                )
                with torch.inference_mode():
                    logits = self.model(**inputs.to(self.device)).logits
                    probability = logits.softmax(dim=1)[:, FAKE_LABEL].cpu().numpy()
            scores.append(probability)

        result = np.concatenate(scores).astype(float, copy=False)
        valid = np.isfinite(result) & (result >= 0) & (result <= 1)
        if result.size != len(items) or not np.all(valid):
            raise ValueError("Модель қайтарған ықтималдықтар саны немесе мәндері жарамсыз.")
        return result


def load_trained_model(
    run: RunManifest, model_id: str, *, bert_device: str | None = None
) -> LoadedModel:
    """Базалық, Keras немесе BERT артефактісін манифест бойынша жүктейді."""
    record = run.models.get(model_id)
    if not isinstance(record, dict) or not isinstance(record.get("artifact"), str):
        raise ValueError(f"Модельдің сақталған нұсқасы табылмады — {model_id}.")
    artifact = run.resolve_artifact(record["artifact"])

    if model_id == BASELINE_MODEL:
        return LoadedModel(model_id, joblib.load(artifact))
    if model_id in KERAS_MODELS:
        import tensorflow as tf

        # Бөлек бағалау процесінде де TensorFlow жадты қажеттілігіне қарай алады.
        for gpu in tf.config.list_physical_devices("GPU"):
            try:
                tf.config.experimental.set_memory_growth(gpu, True)
            except (RuntimeError, ValueError):
                pass
        model = tf.keras.models.load_model(
            artifact, compile=False,
            custom_objects={"kursovoi>standardize_kazakh": standardize_kazakh},
        )
        return LoadedModel(model_id, model)

    import torch

    device = bert_device or ("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer, model = build_bert_model(artifact, local_files_only=True)
    model.to(device).eval()
    return LoadedModel(model_id, model, tokenizer, int(run.config["bert_max_length"]), device)


def _metric_row(labels: np.ndarray, predicted: np.ndarray, probabilities: np.ndarray) -> dict:
    """Жалған сыныпқа және екі сыныпқа ортақ сапа өлшемдерін есептейді."""
    precision, recall, fake_f1, _ = precision_recall_fscore_support(
        labels, predicted, average="binary", pos_label=FAKE_LABEL, zero_division=0
    )
    return {
        "Дәлдік (accuracy)": accuracy_score(labels, predicted),
        "Нақтылық (precision)": precision,
        "Толықтық (recall)": recall,
        "F1": fake_f1,
        "macro-F1": f1_score(
            labels, predicted, labels=list(LABEL_NAMES), average="macro", zero_division=0
        ),
        "ROC-AUC": roc_auc_score(labels, probabilities),
    }


def _prediction_rows(
    model_id: str, test: pd.DataFrame, predicted: np.ndarray, probabilities: np.ndarray
) -> pd.DataFrame:
    """Әр жазбаның сыныбы, ықтималдығы және қате түрі сақталатын кесте құрады."""
    labels = test["label"].to_numpy()
    false_positive = (labels == REAL_LABEL) & (predicted == FAKE_LABEL)
    false_negative = (labels == FAKE_LABEL) & (predicted == REAL_LABEL)
    return pd.DataFrame({
        "Модель коды": model_id,
        "Модель": MODEL_NAMES[model_id],
        "Жазба коды": test["article_id"],
        "Нақты сынып": test["label"].map(LABEL_NAMES),
        "Болжанған сынып": pd.Series(predicted).map(LABEL_NAMES),
        "Жалған сыныбының ықтималдығы": probabilities,
        "Болжанған сыныптың ықтималдығы": np.where(
            predicted == FAKE_LABEL, probabilities, 1 - probabilities
        ),
        "Қате түрі": np.select(
            [false_positive, false_negative], ["Жалған оң", "Жалған теріс"], default=""
        ),
    })


def _excerpt(text: str, limit: int = 320) -> str:
    """Мәтінді бір жолға келтіріп, қысқа үзінді жасайды."""
    compact = " ".join(text.split())
    return compact if len(compact) <= limit else compact[:limit].rstrip() + "…"


def _error_examples(predictions: pd.DataFrame, test: pd.DataFrame, count: int) -> pd.DataFrame:
    """Әр қате түрінен ықтималдығы ең жоғары болжамдардың мысалдарын іріктейді."""
    errors = predictions.loc[predictions["Қате түрі"].ne("")]
    errors = errors.sort_values("Болжанған сыныптың ықтималдығы", ascending=False, kind="stable")
    samples = errors.groupby("Қате түрі", sort=False).head(count).copy()
    samples["Тақырып"] = test.loc[samples.index, "title"].fillna("")
    samples["Мәтін үзіндісі"] = test.loc[samples.index, "text"].fillna("").map(_excerpt)
    return samples


def _save_figure(figure, path: Path) -> None:
    """Графикті сақтап, оған бөлінген жадты босатады."""
    import matplotlib.pyplot as plt

    try:
        figure.savefig(path, dpi=160, bbox_inches="tight")
    finally:
        plt.close(figure)


def _plot_confusion(matrix: np.ndarray, name: str, path: Path) -> None:
    """Қателер матрицасын нақты және болжанған сыныптар бойынша көрсетеді."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    figure, axis = plt.subplots(figsize=(5.2, 4.6), layout="constrained")
    classes = list(LABEL_NAMES.values())
    sns.heatmap(
        matrix, annot=True, fmt="d", cmap="Blues", cbar=False, square=True,
        xticklabels=classes, yticklabels=classes, vmin=0, ax=axis,
    )
    axis.set(xlabel="Болжанған сынып", ylabel="Нақты сынып", title=name)
    axis.tick_params(axis="y", labelrotation=0)
    _save_figure(figure, path)


def _plot_history(history: pd.DataFrame, best_epoch: int, name: str, path: Path) -> None:
    """Шығын, дәлдік және валидация macro-F1 қисықтарын салады."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    figure, (loss, quality) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for axis, columns, ylabel in (
        (loss, (("loss", "Оқыту"), ("val_loss", "Валидация")), "Шығын"),
        (quality, (("accuracy", "Оқыту дәлдігі"), ("val_accuracy", "Валидация дәлдігі"),
                   ("val_macro_f1", "Валидация macro-F1")), "Көрсеткіш мәні"),
    ):
        for column, label in columns:
            axis.plot(history["epoch"], history[column], marker="o", label=label)
        axis.axvline(best_epoch, color="0.55", linestyle="--", linewidth=1)
        axis.set(xlabel="Оқыту дәуірі", ylabel=ylabel)
        axis.xaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))
        axis.grid(alpha=0.25)
        axis.legend()
    quality.set_ylim(0, 1.03)
    figure.suptitle(f"{name} · таңдалған дәуір — {best_epoch}")
    _save_figure(figure, path)


def _plot_roc(curves: list[tuple], path: Path) -> None:
    """Барлық модельдің ROC қисықтарын ортақ графикте салыстырады."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    figure, axis = plt.subplots(figsize=(11, 5.5), layout="constrained")
    colors = sns.color_palette("colorblind", n_colors=len(curves))
    styles = ("-", (0, (8, 3)), (0, (3, 2)), (0, (8, 2, 2, 2)), ":", "-.")
    for (name, fpr, tpr, auc), color, style in zip(curves, colors, styles):
        axis.plot(
            fpr, tpr, color=color, linestyle=style, linewidth=2, label=f"{name} ({auc:.3f})"
        )
    axis.plot([0, 1], [0, 1], linestyle="--", color="0.55", label="Кездейсоқ жіктеу")
    axis.set(
        xlim=(-0.01, 1.01), ylim=(-0.01, 1.03), title="Тест жиынындағы ROC қисықтары",
        xlabel="Жалған оң болжамдар үлесі (FPR)", ylabel="Дұрыс оң болжамдар үлесі (TPR)",
    )
    axis.grid(alpha=0.25)
    axis.legend(title="Модель және ROC-AUC", loc="center left", bbox_to_anchor=(1.02, 0.5))
    _save_figure(figure, path)


def evaluate_models(
    test: pd.DataFrame,
    manifest_path: str | Path,
    output_dir: str | Path | None = None,
    *,
    batch_size: int = 32,
    errors_per_type: int = 5,
    bert_device: str | None = None,
) -> pd.DataFrame:
    """Бір тест жиынында бағалап, салыстыру кестесін және графиктерді сақтайды."""
    required = {"article_id", "label", "model_text", "title", "text"}
    if not required.issubset(test.columns) or set(test["label"]) != set(LABEL_NAMES):
        raise ValueError("Бағалау үшін екі сынып бар тазаланған тест жиыны қажет.")
    validate_kazakh_texts(test["model_text"])
    if not test["article_id"].is_unique or test["article_id"].isna().any():
        raise ValueError("Тест жазбаларының идентификаторлары бірегей және бос емес болуы керек.")
    if batch_size < 1 or errors_per_type < 0:
        raise ValueError("Топтама көлемі оң, ал қате мысалдарының саны теріс емес болуы керек.")

    run = read_manifest(manifest_path)
    folder = run.path.parent / "evaluation" if output_dir is None else Path(output_dir).expanduser()
    confusion_dir = folder / "confusion"
    history_dir = folder / "training"
    confusion_dir.mkdir(parents=True, exist_ok=True)
    test = test.reset_index(drop=True)
    labels = test["label"].to_numpy(dtype=np.int64)
    texts = test["model_text"].tolist()

    rows, all_predictions, all_errors, curves = [], [], [], []
    for model_id, record in run.models.items():
        name = MODEL_NAMES[model_id]
        model = load_trained_model(run, model_id, bert_device=bert_device)
        probabilities = model.predict_probabilities(texts, batch_size=batch_size)
        predicted = (probabilities > run.threshold).astype(np.int64)
        metrics = _metric_row(labels, predicted, probabilities)
        rows.append({
            "Модель коды": model_id,
            "Модель": name,
            "Тест жазбалары": len(test),
            **metrics,
            "Валидация macro-F1": record["validation"]["macro_f1"],
        })
        print(f"{name}. Тест macro-F1 — {metrics['macro-F1']:.4f}.", flush=True)

        predictions = _prediction_rows(model_id, test, predicted, probabilities)
        all_predictions.append(predictions)
        all_errors.append(_error_examples(predictions, test, errors_per_type))
        fpr, tpr, _ = roc_curve(labels, probabilities, pos_label=FAKE_LABEL)
        curves.append((name, fpr, tpr, metrics["ROC-AUC"]))
        matrix = confusion_matrix(labels, predicted, labels=list(LABEL_NAMES))
        _plot_confusion(matrix, name, confusion_dir / f"{model_id}.png")

        if "history" in record:
            history_dir.mkdir(parents=True, exist_ok=True)
            history_path = run.resolve_artifact(record["history"])
            history = pd.DataFrame(json.loads(history_path.read_text(encoding="utf-8")))
            _plot_history(history, record["best_epoch"], name, history_dir / f"{model_id}.png")
        del model

    comparison = pd.DataFrame(rows).sort_values("macro-F1", ascending=False, kind="stable")
    tables = {
        "model_comparison.csv": comparison,
        "predictions.csv": pd.concat(all_predictions, ignore_index=True),
        "error_examples.csv": pd.concat(all_errors, ignore_index=True),
    }
    for filename, table in tables.items():
        table.to_csv(folder / filename, index=False, encoding="utf-8-sig")
    _plot_roc(curves, folder / "roc_curves.png")
    print(f"Бағалау нәтижелері {folder.resolve()} бумасына сақталды.", flush=True)
    return comparison.reset_index(drop=True)
