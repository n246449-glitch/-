"""Қазақша деректерді барлау талдауы және нәтижелерді файлға сақтау."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter, StrMethodFormatter
from nltk.tokenize import RegexpTokenizer
from wordcloud import WordCloud

from data_loading import DEFAULT_DATA_PATH, FAKE_LABEL, LABEL_NAMES, REAL_LABEL, load_kazakh
from preprocessing import (
    DEFAULT_SEED,
    LEXICAL_TOKEN_PATTERN,
    clean_news,
    split_news,
)


DEFAULT_EDA_PATH = Path("artifacts_kk/eda")
TOKENIZER = RegexpTokenizer(LEXICAL_TOKEN_PATTERN)
WORD_FREQUENCY_COLUMN = "1 000 іріктелген токенге шаққандағы жиілік"
CLASS_PALETTE = {
    LABEL_NAMES[REAL_LABEL]: "#236084",
    LABEL_NAMES[FAKE_LABEL]: "#A44737",
}


def _save_figure(figure: Figure, path: Path) -> None:
    """Суретті сақтап, оған бөлінген жадты босатады."""
    try:
        figure.savefig(path, dpi=160, bbox_inches="tight")
    finally:
        plt.close(figure)


def _class_balance(raw: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    """Бастапқы деректер мен оқыту жиынындағы сыныптар үлесін есептейді."""
    rows = []
    for name, frame in (("Бастапқы деректер", raw), ("Оқыту жиыны", train)):
        counts = frame["label"].value_counts()
        for label, class_name in LABEL_NAMES.items():
            count = int(counts.get(label, 0))
            rows.append({
                "Жиын": name,
                "Сынып": class_name,
                "Жазба саны": count,
                "Үлес (%)": round(100 * count / len(frame), 2),
            })
    return pd.DataFrame(rows)


def _plot_class_balance(balance: pd.DataFrame, path: Path) -> None:
    """Екі жиындағы сыныптар санын ортақ тік шкалада көрсетеді."""
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    for axis, (name, group) in zip(axes, balance.groupby("Жиын", sort=False)):
        bars = axis.bar(
            group["Сынып"], group["Жазба саны"], color=group["Сынып"].map(CLASS_PALETTE)
        )
        labels = [
            f"{count:,} ({share:.1f}%)".replace(",", " ")
            for count, share in zip(group["Жазба саны"], group["Үлес (%)"])
        ]
        axis.bar_label(bars, labels=labels, padding=4)
        axis.set_title(name)
        axis.margins(y=0.18)
    axes[0].set_ylabel("Жазба саны")
    axes[0].yaxis.set_major_formatter(StrMethodFormatter("{x:.0f}"))
    _save_figure(figure, path)


def _token_profiles(train: pd.DataFrame) -> tuple[pd.DataFrame, dict[int, Counter[str]]]:
    """Оқыту мәтіндерінің токен санын және сыныптық сөз жиілігін есептейді."""
    lengths = []
    counts: dict[int, Counter[str]] = {label: Counter() for label in LABEL_NAMES}
    for label, text in train[["label", "model_text"]].itertuples(index=False, name=None):
        tokens = TOKENIZER.tokenize(text.lower())
        lengths.append(len(tokens))
        # Сөз жиілігін есептеу алдында бір таңбалы және таза сандық токендер сүзіледі.
        counts[label].update(
            token for token in tokens
            if len(token) > 1 and not token.isdecimal()
        )

    classes = train["label"].map(LABEL_NAMES).to_numpy()
    return pd.DataFrame({"Сынып": classes, "Токен саны": lengths}), counts


def _length_summary(lengths: pd.DataFrame) -> pd.DataFrame:
    """Мәтін ұзындығының сыныптар бойынша сипаттамалық статистикасын шығарады."""
    groups = lengths.groupby("Сынып")["Токен саны"]
    summary = groups.agg(["size", "mean", "median", "max"])
    summary["p95"] = groups.quantile(0.95)
    summary = summary.reindex(list(LABEL_NAMES.values())).round(2)
    return summary.rename(columns={
        "size": "Жазба саны",
        "mean": "Орташа ұзындық",
        "median": "Медиана",
        "max": "Ең үлкен ұзындық",
        "p95": "95-процентиль",
    }).reset_index()


def _plot_token_lengths(lengths: pd.DataFrame, path: Path) -> None:
    """Әр сыныптағы мәтін ұзындығының жинақталған таралуын бейнелейді."""
    figure, axis = plt.subplots(figsize=(8, 4.5), layout="constrained")
    sns.ecdfplot(
        data=lengths,
        x="Токен саны",
        hue="Сынып",
        hue_order=list(LABEL_NAMES.values()),
        palette=CLASS_PALETTE,
        linewidth=2,
        ax=axis,
    )
    # Ұзын мәтіндерді де қамту үшін көлденең оське сызықтық-логарифмдік шкала қолданылады.
    axis.set_xscale("symlog", linthresh=10)
    axis.set_xlim(left=0)
    axis.set_ylim(0, 1.02)
    axis.yaxis.set_major_formatter(PercentFormatter(1.0))
    axis.set(
        title="Оқыту жиынындағы мәтін ұзындығы",
        xlabel="Токен саны (сызықтық-логарифмдік шкала)",
        ylabel="Жинақталған мәтін үлесі",
    )
    _save_figure(figure, path)


def _top_words_table(counts: dict[int, Counter[str]], top_n: int) -> pd.DataFrame:
    """Жиі сөздерді, олардың саны мен салыстырмалы жиілігін кестеге жинайды."""
    rows = []
    for label, class_name in LABEL_NAMES.items():
        total = sum(counts[label].values())
        for word, count in counts[label].most_common(top_n):
            rows.append((class_name, word, count, round(1000 * count / total, 4)))
    return pd.DataFrame(rows, columns=[
        "Сынып", "Сөз", "Кездесу саны", WORD_FREQUENCY_COLUMN
    ])


def _plot_top_words(words: pd.DataFrame, path: Path, top_n: int) -> None:
    """Жиі сөздерді екі сыныпқа ортақ жиілік шкаласында салыстырады."""
    height = max(4, 0.25 * top_n + 1.5)
    figure, axes = plt.subplots(
        1, 2, figsize=(12, height), sharex=True, layout="constrained"
    )
    for axis, class_name in zip(axes, LABEL_NAMES.values()):
        top = words.loc[words["Сынып"].eq(class_name)].iloc[::-1]
        axis.set_title(class_name)
        if top.empty:
            axis.text(0.5, 0.5, "Көрсетілетін сөздер жоқ", ha="center", transform=axis.transAxes)
        else:
            axis.barh(top["Сөз"], top[WORD_FREQUENCY_COLUMN], color=CLASS_PALETTE[class_name])
    figure.supxlabel(WORD_FREQUENCY_COLUMN)
    _save_figure(figure, path)


def _plot_word_clouds(counts: dict[int, Counter[str]], path: Path, seed: int) -> None:
    """Екі сыныптың сөз бұлттарын жиілік кестелерінен құрады."""
    figure, axes = plt.subplots(1, 2, figsize=(12, 3.5), layout="constrained")
    for axis, (label, class_name) in zip(axes, LABEL_NAMES.items()):
        axis.set_title(class_name)
        axis.set_axis_off()
        if counts[label]:
            cloud = WordCloud(
                width=800,
                height=400,
                max_words=80,
                background_color="white",
                colormap="Blues" if label == REAL_LABEL else "Oranges",
                random_state=seed,
            ).generate_from_frequencies(counts[label])
            axis.imshow(cloud, interpolation="bilinear")
        else:
            axis.text(0.5, 0.5, "Көрсетілетін сөздер жоқ", ha="center", transform=axis.transAxes)
    _save_figure(figure, path)


def run_eda(
    raw: pd.DataFrame,
    train: pd.DataFrame,
    output_dir: str | Path = DEFAULT_EDA_PATH,
    *,
    top_n: int = 20,
    seed: int = DEFAULT_SEED,
) -> Path:
    """Барлау кестелері мен графиктерін сақтап, нәтиже бумасын қайтарады."""
    if raw.empty or train.empty:
        raise ValueError("Барлау талдауы үшін бастапқы деректер мен оқыту жиыны қажет.")
    if "label" not in raw or not {"label", "model_text"}.issubset(train.columns):
        raise ValueError("Талдауға сынып белгілері мен тазаланған оқыту мәтіндері қажет.")
    if not all(frame["label"].isin(LABEL_NAMES).all() for frame in (raw, train)):
        raise ValueError("Сынып белгісі 0 немесе 1 болуы керек.")
    if top_n < 1:
        raise ValueError("Жиі сөздер саны кемінде бір болуы керек.")

    balance = _class_balance(raw, train)
    lengths, counts = _token_profiles(train)
    words = _top_words_table(counts, top_n)

    folder = Path(output_dir).expanduser()
    folder.mkdir(parents=True, exist_ok=True)
    balance.to_csv(folder / "class_balance.csv", index=False, encoding="utf-8-sig")
    _length_summary(lengths).to_csv(
        folder / "text_length_summary.csv", index=False, encoding="utf-8-sig"
    )
    words.to_csv(folder / "top_words.csv", index=False, encoding="utf-8-sig")
    with sns.axes_style("whitegrid"):
        _plot_class_balance(balance, folder / "class_balance.png")
        _plot_token_lengths(lengths, folder / "text_length.png")
        _plot_top_words(words, folder / "top_words.png", top_n)
        _plot_word_clouds(counts, folder / "word_clouds.png", seed)
    return folder


def main() -> int:
    """Барлау талдауын командалық жолдан іске қосады."""
    args = sys.argv[1:]
    usage = (
        "Іске қосу үлгісі\n"
        "  python eda.py [деректер_жолы] [нәтиже_бумасы]\n"
        "Әдепкі жолдар — data/kazfake_kz.json және artifacts_kk/eda."
    )
    if args in (["-h"], ["--help"]):
        print(usage)
        return 0
    if len(args) > 2:
        print(usage, file=sys.stderr)
        return 2

    try:
        raw = load_kazakh(args[0] if args else DEFAULT_DATA_PATH)
        cleaned, _ = clean_news(raw)
        splits = split_news(cleaned)
        folder = run_eda(raw, splits.train, args[1] if len(args) == 2 else DEFAULT_EDA_PATH)
    except (ValueError, RuntimeError) as error:
        print(f"Барлау талдауын аяқтау мүмкін болмады. {error}", file=sys.stderr)
        return 1
    except OSError:
        print("Барлау нәтижелерін сақтау кезінде файлдық қате шықты.", file=sys.stderr)
        return 1

    print(f"Барлау талдауының нәтижелері {folder.resolve()} бумасына сақталды.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
