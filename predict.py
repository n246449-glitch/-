"""Бір жаңалық мәтінін жіктеу және базалық болжамды түсіндіру."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

import numpy as np
from sklearn.pipeline import Pipeline

from data_loading import FAKE_LABEL, LABEL_NAMES, REAL_LABEL, require_kazakh
from database import DatabaseError, open_database
from evaluate import LoadedModel, load_trained_model, read_manifest
from models import BASELINE_MODEL, MODEL_NAMES
from preprocessing import normalize_text


@dataclass(frozen=True)
class WordContribution:
    """Белгінің жалған сынып логитіне қосқан үлесі."""

    term: str
    value: float

    @property
    def direction(self) -> str:
        label = FAKE_LABEL if self.value > 0 else REAL_LABEL
        return LABEL_NAMES[label]


@dataclass(frozen=True)
class Prediction:
    """Болжанған сынып, екі ықтималдық және сөздердің үлесі."""

    model_id: str
    label: int
    fake_probability: float
    contributions: tuple[WordContribution, ...] = ()

    @property
    def model_name(self) -> str:
        return MODEL_NAMES[self.model_id]

    @property
    def label_name(self) -> str:
        return LABEL_NAMES[self.label]

    @property
    def real_probability(self) -> float:
        return 1.0 - self.fake_probability

    @property
    def predicted_probability(self) -> float:
        if self.label == FAKE_LABEL:
            return self.fake_probability
        return self.real_probability


def _baseline_contributions(
    pipeline: Pipeline, text: str, top_k: int
) -> tuple[WordContribution, ...]:
    """TF-IDF мәні мен модель коэффициентінің көбейтіндісін есептейді."""
    vectorizer = pipeline.named_steps["tfidf"]
    classifier = pipeline.named_steps["classifier"]
    features = vectorizer.transform([text]).tocsr()
    if features.nnz == 0:
        return ()

    # Логистикалық регрессияның коэффициенттері classes_[1] сыныбына қатысты.
    sign = 1.0 if classifier.classes_[1] == FAKE_LABEL else -1.0
    weights = sign * features.data * classifier.coef_[0, features.indices]
    strongest = np.argsort(-np.abs(weights), kind="stable")[:top_k]
    vocabulary = vectorizer.get_feature_names_out()
    return tuple(
        WordContribution(str(vocabulary[features.indices[index]]), float(weights[index]))
        for index in strongest
        if weights[index] != 0
    )


class NewsPredictor:
    """Манифестен модель таңдап, терминал мен Gradio үшін болжам жасайды."""

    def __init__(
        self, manifest_path: str | Path, *, bert_device: str | None = None,
        database_path: str | Path | None = None,
    ):
        self.run = read_manifest(manifest_path)
        self.bert_device = bert_device
        self._store = open_database(database_path)
        try:
            scores = {
                model_id: float(record["validation"]["macro_f1"])
                for model_id, record in self.run.models.items()
            }
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                "Манифестегі валидация көрсеткіштерін оқу мүмкін болмады."
            ) from error
        if not all(0 <= score <= 1 for score in scores.values()):
            raise ValueError("Валидациядағы macro-F1 мәні 0 мен 1 аралығында болуы керек.")

        # Бірнеше модель бірдей ұпай алса, манифестегі алғашқы модель таңдалады.
        self.default_model_id = max(scores, key=scores.__getitem__)
        self._loaded: LoadedModel | None = None
        self._lock = Lock()

    @property
    def available_models(self) -> dict[str, str]:
        """Тәжірибеде сақталған модель кодтары мен атауларын береді."""
        return {model_id: MODEL_NAMES[model_id] for model_id in self.run.models}

    def predict(
        self, text: str, model_id: str | None = None, *, top_k: int = 8
    ) -> Prediction:
        """Бір мәтінді ортақ тәртіппен тазалап, оның сыныбын болжайды."""
        if not isinstance(text, str):
            raise ValueError("Жаңалық мәтіні жол түрінде берілуі керек.")
        cleaned = normalize_text(text)
        require_kazakh(cleaned)
        if top_k < 0:
            raise ValueError("Көрсетілетін сөздер мен тіркестер саны теріс болмауы керек.")

        selected = self.default_model_id if model_id is None else model_id
        if selected not in self.run.models:
            codes = ", ".join(self.run.models)
            raise ValueError(f"{selected} моделі сақталмаған. Қолжетімді модельдер — {codes}.")

        contributions = ()
        with self._lock:
            # Қайталанған сұрауларда сол модель жадтан алынады.
            if self._loaded is None or self._loaded.model_id != selected:
                self._loaded = None
                self._loaded = load_trained_model(
                    self.run, selected, bert_device=self.bert_device
                )
            probability = float(self._loaded.predict_probabilities(cleaned)[0])
            if selected == BASELINE_MODEL and top_k:
                contributions = _baseline_contributions(self._loaded.model, cleaned, top_k)

        label = FAKE_LABEL if probability > self.run.threshold else REAL_LABEL
        if self._store is not None:
            self._store.save_prediction(self.run.path.parent.name, selected, text, label, probability)
        return Prediction(selected, label, probability, contributions)


def main() -> int:
    """Жаңалық мәтінін терминалдан немесе стандартты кірістен оқиды."""
    args = sys.argv[1:]
    usage = (
        "Іске қосу үлгісі\n"
        "  python predict.py <манифест_жолы> [модель_коды]\n"
        "Мәтінді сұрау шыққанда енгізіңіз немесе стандартты кіріс арқылы беріңіз."
    )
    if args in (["-h"], ["--help"]):
        print(usage)
        return 0
    if not 1 <= len(args) <= 2:
        print(usage, file=sys.stderr)
        return 2

    try:
        predictor = NewsPredictor(args[0])
        if sys.stdin.isatty():
            text = input("Қазақ тіліндегі жаңалық мәтінін бір жолға енгізіңіз.\n")
        else:
            text = sys.stdin.read()
        result = predictor.predict(text, args[1] if len(args) == 2 else None)
    except EOFError:
        print("Мәтін енгізілмеді.", file=sys.stderr)
        return 1
    except (ValueError, DatabaseError) as error:
        print(f"Болжам жасау мүмкін болмады. {error}", file=sys.stderr)
        return 1
    except OSError:
        print(
            "Сақталған модельді немесе кіріс мәтінін оқу кезінде файлдық қате шықты.",
            file=sys.stderr,
        )
        return 1

    print(f"Модель — {result.model_name}.")
    print(f"Болжанған сынып — {result.label_name} ({result.predicted_probability:.2%}).")
    print(f"«Шынайы» — {result.real_probability:.2%}. «Жалған» — {result.fake_probability:.2%}.")
    if result.contributions:
        print("Болжамға ықпал еткен сөздер мен тіркестер")
        for item in result.contributions:
            print(f"  {item.term} · {item.value:+.4f} · «{item.direction}»")
    elif result.model_id == BASELINE_MODEL:
        print("Мәтіннен үлесі есептелетін сөздер мен тіркестер табылмады.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
