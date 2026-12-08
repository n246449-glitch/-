"""Жаңалық мәтінін екі сыныпқа жіктейтін модельдерді құру."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from data_loading import LABEL_NAMES
from preprocessing import DEFAULT_SEED, LEXICAL_TOKEN_PATTERN

if TYPE_CHECKING:
    from tensorflow.keras import Model
    from tensorflow.keras.layers import TextVectorization
    from transformers import BatchEncoding, PreTrainedModel, PreTrainedTokenizerBase


BASELINE_MODEL = "baseline"
BERT_MODEL = "bert"
KERAS_MODELS = ("lstm", "bilstm", "cnn", "cnn_lstm")
MODEL_NAMES = {
    BASELINE_MODEL: "TF-IDF және логистикалық регрессия",
    "lstm": "LSTM",
    "bilstm": "Екібағытты LSTM (BiLSTM)",
    "cnn": "Бірөлшемді CNN",
    "cnn_lstm": "CNN және LSTM буданы",
    BERT_MODEL: "BERT",
}
DEFAULT_BERT_CHECKPOINT = "google-bert/bert-base-multilingual-cased"
DEFAULT_BERT_MAX_LENGTH = 256


def build_baseline(
    *,
    max_features: int = 60_000,
    min_df: int = 2,
    regularization_c: float = 1.0,
    seed: int = DEFAULT_SEED,
) -> Pipeline:
    """TF-IDF пен логистикалық регрессияны бір оқыту тізбегіне біріктіреді."""
    vectorizer = TfidfVectorizer(
        token_pattern=LEXICAL_TOKEN_PATTERN,
        ngram_range=(1, 2),
        min_df=min_df,
        max_features=max_features,
        sublinear_tf=True,
        dtype=np.float32,
    )
    classifier = LogisticRegression(
        C=regularization_c,
        solver="liblinear",
        max_iter=1_000,
        random_state=seed,
    )
    # Сөздік пен IDF салмақтары fit әдісіне берілген мәтіндерден есептеледі.
    return Pipeline([("tfidf", vectorizer), ("classifier", classifier)])


def build_keras_model(
    model_id: str,
    vectorizer: TextVectorization,
    *,
    embedding_dim: int = 128,
    lstm_units: int = 64,
    conv_filters: int = 96,
    kernel_size: int = 5,
    dense_units: int = 64,
    dropout: float = 0.30,
    learning_rate: float = 1e-3,
) -> Model:
    """Тазаланған мәтінді қабылдайтын және жалған сынып ықтималдығын беретін модель құрады."""
    if model_id not in KERAS_MODELS:
        raise ValueError(f"Белгісіз Keras моделі — {model_id}.")
    vocabulary_size = vectorizer.vocabulary_size()
    if vocabulary_size <= 2:
        raise ValueError("Keras моделін құру үшін оқыту мәтіндерінен сөздік құрыңыз.")

    from tensorflow import keras

    layers = keras.layers
    inputs = keras.Input(shape=(), dtype="string", name="news_text")
    token_ids = vectorizer(inputs)
    recurrent_only = model_id in ("lstm", "bilstm")
    embedded = layers.Embedding(
        input_dim=vocabulary_size,
        output_dim=embedding_dim,
        mask_zero=recurrent_only,
        name="embedding",
    )(token_ids)

    if model_id == "lstm":
        features = layers.LSTM(lstm_units, name="lstm_encoder")(embedded)
    elif model_id == "bilstm":
        features = layers.Bidirectional(
            layers.LSTM(lstm_units), name="bilstm_encoder"
        )(embedded)
    else:
        # Конволюцияға дейін толықтыру позицияларындағы векторлар нөлденеді.
        valid_tokens = keras.ops.not_equal(token_ids, 0)
        token_weights = keras.ops.cast(
            keras.ops.expand_dims(valid_tokens, axis=-1), embedded.dtype
        )
        local_features = layers.Conv1D(
            filters=conv_filters,
            kernel_size=kernel_size,
            padding="same",
            activation="relu",
            name="local_features",
        )(embedded * token_weights)

        if model_id == "cnn":
            # ReLU шығысы үшін нөл максимумды есептеудегі бейтарап мән болады.
            features = layers.GlobalMaxPooling1D(name="max_pooling")(
                local_features * token_weights
            )
        else:
            # Конволюция тізбек ұзындығын сақтайды, сондықтан бастапқы маска қолданылады.
            features = layers.LSTM(lstm_units, name="hybrid_lstm")(
                local_features, mask=valid_tokens
            )

    hidden = layers.Dense(dense_units, activation="relu", name="hidden")(features)
    hidden = layers.Dropout(dropout, name="dropout")(hidden)
    probability = layers.Dense(
        1, activation="sigmoid", dtype="float32", name="fake_probability"
    )(hidden)
    model = keras.Model(inputs, probability, name=f"{model_id}_classifier")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss=keras.losses.BinaryCrossentropy(),
        metrics=[keras.metrics.BinaryAccuracy(name="accuracy")],
    )
    return model


def build_bert_model(
    checkpoint: str | Path = DEFAULT_BERT_CHECKPOINT,
    *,
    local_files_only: bool = False,
) -> tuple[PreTrainedTokenizerBase, PreTrainedModel]:
    """BERT токенизаторын және екі сыныпқа арналған PyTorch моделін жүктейді."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    source = str(checkpoint)
    tokenizer = AutoTokenizer.from_pretrained(
        source, use_fast=True, local_files_only=local_files_only
    )
    # Алғашқы жүктеуде жіктеу қабаты жаңадан инициалданады.
    # Жоба сақтаған бақылау нүктесінен осы қабаттың үйретілген салмақтары оқылады.
    model = AutoModelForSequenceClassification.from_pretrained(
        source,
        num_labels=len(LABEL_NAMES),
        id2label=LABEL_NAMES.copy(),
        label2id={name: label for label, name in LABEL_NAMES.items()},
        use_safetensors=True,
        local_files_only=local_files_only,
    )
    return tokenizer, model


def tokenize_bert_batch(
    tokenizer: PreTrainedTokenizerBase,
    texts: str | Sequence[str],
    *,
    max_length: int = DEFAULT_BERT_MAX_LENGTH,
) -> BatchEncoding:
    """Топтаманы BERT кірісіне түрлендіріп, бір ұзындыққа келтіреді."""
    if not 2 <= max_length <= tokenizer.model_max_length:
        raise ValueError(
            "BERT тізбегінің шегі токенизатордың рұқсат етілген ауқымында болуы керек."
        )
    batch = [texts] if isinstance(texts, str) else list(texts)
    if not batch:
        raise ValueError("BERT топтамасында кемінде бір мәтін болуы керек.")

    # Қысқа тізбектер осы топтамадағы ең ұзын тізбекке дейін толықтырылады.
    return tokenizer(
        batch,
        truncation=True,
        max_length=max_length,
        padding=True,
        return_tensors="pt",
    )
