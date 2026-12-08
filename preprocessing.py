"""Мәтінді тазалау, деректерді бөлу және Keras сөздігін құру."""

from __future__ import annotations

import html
import re
import string
import unicodedata
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold

from data_loading import FAKE_LABEL, REAL_LABEL

if TYPE_CHECKING:
    from tensorflow.keras.layers import TextVectorization


DEFAULT_SEED = 42
DEFAULT_MAX_TOKENS = 30_000
DEFAULT_SEQUENCE_LENGTH = 256
HTML_TAG = re.compile(r"</?[A-Za-z][^<>]*>")
URL = re.compile(r"\b(?:https?://|www\.)[^\s<>]+", re.IGNORECASE)
WHITESPACE = re.compile(r"\s+")
APOSTROPHES = str.maketrans({"‘": "'", "’": "'", "ʼ": "'"})
LEXICAL_TOKEN_PATTERN = r"(?u)\b[^\W_]+(?:'[^\W_]+)*\b"


@dataclass(frozen=True)
class CleaningStats:
    """Тазалаудың әр кезеңінде алынып тасталған жазбалар саны."""

    input_rows: int
    empty_rows: int
    conflicting_rows: int
    duplicate_rows: int
    output_rows: int


@dataclass(frozen=True)
class DataSplits:
    """Оқыту, валидация және тест кестелері."""

    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


def normalize_text(text: str) -> str:
    """Оқыту мен болжам жасауға ортақ мәтіндік қалыптандыруды орындайды."""
    text = unicodedata.normalize("NFKC", html.unescape(text)).translate(APOSTROPHES)
    text = HTML_TAG.sub(" ", text).strip()
    text = URL.sub(" ", text)
    # Тыныс белгілері мен сандар мәтіндегі мағыналық белгілер ретінде сақталады.
    return WHITESPACE.sub(" ", text).strip()


def clean_news(
    dataset: pd.DataFrame, *, normalizer: Callable[[str], str] = normalize_text
) -> tuple[pd.DataFrame, CleaningStats]:
    """Жарамсыз және қайталанған жазбаларды өңдеп, model_text бағанын қосады."""
    required = {"article_id", "text", "label"}
    missing = sorted(required - set(dataset.columns))
    if missing:
        raise ValueError(f"Міндетті бағандар жетіспейді — {', '.join(missing)}.")
    article_ids = dataset["article_id"].astype("string")
    if article_ids.fillna("").str.strip().eq("").any() or not article_ids.is_unique:
        raise ValueError("Әр жазбаның бос емес, бірегей идентификаторы болуы керек.")
    if not dataset["label"].isin([REAL_LABEL, FAKE_LABEL]).all():
        raise ValueError("Сынып белгісі 0 немесе 1 болуы керек.")

    table = dataset.reset_index(drop=True)
    table["model_text"] = table["text"].astype("string").fillna("").map(normalizer)
    # Кемінде бір әрпі немесе саны бар мәтіндер іріктеледі.
    has_content = table["model_text"].str.contains(r"[^\W_]", regex=True, na=False)
    empty_rows = int((~has_content).sum())
    table = table.loc[has_content]

    # Кілт регистрді ескермейді. Қайшы белгісі бар топ толық алынып тасталады.
    keys = table["model_text"].str.casefold()
    conflicts = table.groupby(keys)["label"].transform("nunique").gt(1)
    table = table.loc[~conflicts]
    repeated = keys.loc[table.index].duplicated(keep="first")
    cleaned = table.loc[~repeated].reset_index(drop=True)
    stats = CleaningStats(
        input_rows=len(dataset),
        empty_rows=empty_rows,
        conflicting_rows=int(conflicts.sum()),
        duplicate_rows=int(repeated.sum()),
        output_rows=len(cleaned),
    )
    return cleaned, stats


def split_news(dataset: pd.DataFrame, *, seed: int = DEFAULT_SEED) -> DataSplits:
    """Сынып үлестерін сақтап, ұқсас мәтіндерді бір бөлікке орналастырады."""
    counts = dataset["label"].value_counts().reindex([REAL_LABEL, FAKE_LABEL], fill_value=0)
    if counts.min() < 3:
        raise ValueError("Оқыту, валидация және тест үшін әр сыныптан кемінде үш жазба керек.")

    # Бұл векторлар тек ұқсас мәтіндерді топтастыруға қолданылады.
    vectors = TfidfVectorizer(
        analyzer="char", ngram_range=(4, 5), dtype=np.float32
    ).fit_transform(dataset["model_text"])
    similarities = (vectors @ vectors.T).tocsr()
    similarities.data = (similarities.data >= 0.82).astype(np.int8)
    similarities.eliminate_zeros()
    group_count, groups = connected_components(similarities, directed=False)
    fold_count = min(7, int(counts.min()), group_count)
    if fold_count < 3:
        raise ValueError("Деректерді бөлу үшін өзара ұқсастығы аз мәтіндер жеткіліксіз.")

    splitter = StratifiedGroupKFold(n_splits=fold_count, shuffle=True, random_state=seed)
    folds = list(splitter.split(dataset, dataset["label"], groups))
    train_index, validation_index = folds[0]
    test_index = folds[1][1]
    train = dataset.iloc[np.setdiff1d(train_index, test_index)]
    validation = dataset.iloc[validation_index]
    test = dataset.iloc[test_index]
    for part in (train, validation, test):
        if set(part["label"]) != {REAL_LABEL, FAKE_LABEL}:
            raise ValueError("Оқыту, валидация және тест жиындарында екі сынып та болуы керек.")

    return DataSplits(
        train=train.reset_index(drop=True),
        validation=validation.reset_index(drop=True),
        test=test.reset_index(drop=True),
    )


def standardize_kazakh(text):
    """Keras токендеуінде қазақша бас әріптерді кіші әріпке ауыстырады."""
    import tensorflow as tf

    lowered = tf.strings.lower(text, encoding="utf-8")
    return tf.strings.regex_replace(lowered, f"[{re.escape(string.punctuation)}]", "")


def build_text_vectorizer(
    train_texts: Iterable[str],
    *,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    sequence_length: int = DEFAULT_SEQUENCE_LENGTH,
) -> TextVectorization:
    """Оқыту мәтіндерінен сөздік құрып, тізбек ұзындығын бекітеді."""
    import tensorflow as tf

    texts = list(train_texts)
    if not texts:
        raise ValueError("Сөздік құру үшін оқыту мәтіндері қажет.")
    if max_tokens < 3 or sequence_length < 1:
        raise ValueError("Сөздік шегі кемінде 3, ал тізбек ұзындығы кемінде 1 болуы керек.")

    # Сақталған модель осы атаумен қазақша қалыптандыру функциясын табады.
    tf.keras.utils.register_keras_serializable(package="kursovoi")(standardize_kazakh)
    # 0 индексі нөлмен толықтыруға, 1 индексі белгісіз токенге арналған.
    vectorizer = tf.keras.layers.TextVectorization(
        max_tokens=max_tokens,
        standardize=standardize_kazakh,
        split="whitespace",
        output_mode="int",
        output_sequence_length=sequence_length,
        name="text_vectorization",
    )
    batches = tf.data.Dataset.from_tensor_slices(texts).batch(128)
    vectorizer.adapt(batches)
    return vectorizer
