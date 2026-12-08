"""Жаңалық мәтінін жіктеуге арналған Gradio интерфейсі."""

from __future__ import annotations

import sys
from html import escape
from pathlib import Path
from threading import Event

import gradio as gr

from data_loading import FAKE_LABEL, LABEL_NAMES, REAL_LABEL
from models import BASELINE_MODEL
from predict import NewsPredictor, Prediction


TITLE = "Қазақша жалған жаңалықтарды анықтау"
CSS = """
#news-demo {
    max-width: 1080px;
    margin-inline: auto;
    padding: clamp(12px, 3vw, 32px) 0;
}
#news-demo #news-heading {
    padding-bottom: 12px;
    margin-bottom: 10px;
    border-bottom: 1px solid var(--border-color-primary);
}
#news-demo .prediction-card {
    padding: clamp(14px, 3vw, 24px);
    min-height: 156px;
    border: 1px solid var(--border-color-primary);
    border-radius: 14px;
    background: var(--background-fill-secondary);
}
#news-demo .prediction-card h2 { margin: 0 0 10px; font-size: 1.25rem; }
#news-demo .prediction-card p { margin: 0 0 12px; }
#news-demo .prediction-model { color: var(--body-text-color); opacity: 0.85; }
#news-demo .prediction-label { display: block; font-size: 1.6rem; margin: 0 0 14px; }
#news-demo .score-row { margin-top: 8px; }
#news-demo .score-text {
    display: flex;
    gap: 8px;
    justify-content: space-between;
    font-variant-numeric: tabular-nums;
}
#news-demo .score-meter {
    appearance: none;
    display: block;
    width: 100%;
    height: 8px;
    margin-top: 3px;
    border: 0;
    border-radius: 999px;
    overflow: hidden;
    background: var(--border-color-primary);
}
#news-demo .score-real { --score-color: #137d6e; }
#news-demo .score-fake { --score-color: #b24f38; }
#news-demo .score-meter::-webkit-progress-bar { background: var(--border-color-primary); }
#news-demo .score-meter::-webkit-progress-value { background: var(--score-color); }
#news-demo .score-meter::-moz-progress-bar { background: var(--score-color); }
#news-demo .contribution-card { margin-top: 12px; min-height: 0; }
#news-demo .contribution-table { width: 100%; border-collapse: collapse; font-size: 0.875rem; }
#news-demo .contribution-table th,
#news-demo .contribution-table td {
    text-align: left;
    padding: 6px;
    border: 0;
    border-bottom: 1px solid var(--border-color-primary);
    overflow-wrap: anywhere;
}
#news-demo .contribution-table td:nth-child(2) { font-variant-numeric: tabular-nums; }
"""


def _status_card(message: str, *, error: bool = False) -> str:
    """Бастапқы күйді немесе енгізу қатесін көрсетеді."""
    role = "alert" if error else "status"
    return (
        '<section class="prediction-card">'
        '<h2>Болжам</h2>'
        f'<p role="{role}">{escape(message)}</p>'
        '</section>'
    )


def _score_row(label: str, probability: float, color_class: str) -> str:
    """Бір сыныптың ықтималдығын мәтінмен және жолақпен береді."""
    safe_label = escape(label)
    return (
        '<div class="score-row">'
        f'<div class="score-text"><span>{safe_label}</span><strong>{probability:.2%}</strong></div>'
        f'<progress class="score-meter {color_class}" aria-label="{safe_label}" '
        f'max="1" value="{probability:.12f}"></progress>'
        '</div>'
    )


def _result_card(result: Prediction) -> str:
    """Таңдалған модельді, болжамды және екі ықтималдықты шығарады."""
    real = _score_row(LABEL_NAMES[REAL_LABEL], result.real_probability, "score-real")
    fake = _score_row(LABEL_NAMES[FAKE_LABEL], result.fake_probability, "score-fake")
    return (
        '<section class="prediction-card" aria-live="polite">'
        '<h2>Болжам</h2>'
        f'<p class="prediction-model">{escape(result.model_name)}</p>'
        f'<strong class="prediction-label">{escape(result.label_name)}</strong>'
        f'{real}{fake}'
        '</section>'
    )


def _explanation_card(result: Prediction) -> str:
    """Базалық модельдің сөздер мен тіркестерге берген үлесін кестелейді."""
    heading = '<section class="prediction-card contribution-card"><h2>Болжамға ықпал еткен белгілер</h2>'
    if not result.contributions:
        return heading + '<p>Үлесі есептелетін сөздер мен тіркестер табылмады.</p></section>'

    rows = "".join(
        f'<tr><td>{escape(item.term)}</td><td>{item.value:+.6g}</td>'
        f'<td>{escape(item.direction)}</td></tr>'
        for item in result.contributions
    )
    return (
        heading
        + '<p>Үлес TF-IDF мәні мен модель коэффициентінің көбейтіндісіне тең. '
        'Оң үлес «Жалған», теріс үлес «Шынайы» сыныбына қарай әсер етеді.</p>'
        '<table class="contribution-table"><thead><tr>'
        '<th scope="col">Сөз немесе тіркес</th><th scope="col">Логитке үлесі</th>'
        '<th scope="col">Ықпал бағыты</th></tr></thead>'
        f'<tbody>{rows}</tbody></table></section>'
    )


def create_demo(manifest_path: str | Path, *, bert_device: str | None = None) -> gr.Blocks:
    """Графикалық интерфейс пен болжам оқиғасын құрады."""
    predictor = NewsPredictor(manifest_path, bert_device=bert_device)
    choices = [(name, code) for code, name in predictor.available_models.items()]
    idle_card = _status_card("Жіктеу нәтижесі осында көрсетіледі.")

    def classify(text: str, model_id: str) -> str:
        try:
            result = predictor.predict(text, model_id)
        except ValueError as error:
            return _status_card(str(error), error=True)
        except (ImportError, OSError, RuntimeError):
            return _status_card("Модельді жүктеу немесе болжам жасау кезінде қате шықты.", error=True)

        card = _result_card(result)
        if result.model_id == BASELINE_MODEL:
            card += _explanation_card(result)
        return card

    def clear() -> tuple[str, str]:
        return "", idle_card

    with gr.Blocks(title=TITLE, analytics_enabled=False) as demo:
        with gr.Column(elem_id="news-demo"):
            gr.Markdown(f"# {TITLE}", elem_id="news-heading")
            with gr.Row(equal_height=False):
                with gr.Column(scale=6, min_width=270):
                    text_input = gr.Textbox(
                        label="Жаңалық мәтіні",
                        placeholder="Қазақ тіліндегі жаңалықтың негізгі мәтінін енгізіңіз.",
                        lines=10,
                        max_lines=16,
                    )
                    model = gr.Dropdown(
                        choices=choices,
                        value=predictor.default_model_id,
                        label="Жіктеу моделі",
                        interactive=True,
                    )
                    with gr.Row():
                        submit = gr.Button("Жіктеу", variant="primary", scale=2)
                        reset = gr.Button("Тазалау", scale=1)

                with gr.Column(scale=5, min_width=270):
                    result_view = gr.HTML(value=idle_card, elem_id="prediction-result")

            submit.click(
                classify,
                inputs=[text_input, model],
                outputs=result_view,
                api_name="predict",
                api_description="Жаңалық мәтінінің сыныбы мен ықтималдықтарын болжайды.",
                concurrency_id="news-prediction",
                show_progress="minimal",
            )
            reset.click(
                clear,
                outputs=[text_input, result_view],
                api_visibility="private",
                concurrency_id="news-prediction",
                show_progress="hidden",
            )
        # Құжат тілі интерфейс жүктелген соң экрандық оқу құралдарына беріледі.
        demo.load(
            fn=None,
            js="() => { document.documentElement.lang = 'kk'; return []; }",
            queue=False,
            api_visibility="private",
            show_progress="hidden",
        )
    return demo.queue(default_concurrency_limit=1)


def launch_demo(
    manifest_path: str | Path,
    *,
    share: bool = False,
    bert_device: str | None = None,
    server_port: int | None = None,
) -> gr.Blocks:
    """Интерфейсті іске қосып, браузерде ашылатын мекенжайды шығарады."""
    demo = create_demo(manifest_path, bert_device=bert_device)
    theme = gr.themes.Soft(
        primary_hue="teal", neutral_hue="slate", font=["system-ui", "sans-serif"]
    ).set(
        button_primary_background_fill="#0f766e",
        button_primary_background_fill_hover="#115e59",
        button_primary_text_color="#ffffff",
        block_label_text_color="#0f766e",
    )
    try:
        _, local_url, shared_url = demo.launch(
            server_name="127.0.0.1",
            server_port=server_port,
            share=share,
            quiet=True,
            footer_links=[],
            prevent_thread_lock=True,
            theme=theme,
            css=CSS,
        )
    except (ValueError, RuntimeError, OSError) as error:
        demo.close(verbose=False)
        raise RuntimeError("Gradio серверін іске қосу мүмкін болмады.") from error

    if share and not shared_url:
        demo.close(verbose=False)
        raise RuntimeError("Gradio ортақ сілтеме шығара алмады.")
    print(f"Жергілікті мекенжай — {local_url}", flush=True)
    if shared_url:
        print(f"Ортақ сілтеме — {shared_url}", flush=True)
    return demo


def main() -> int:
    """Интерфейсті командалық жолдан іске қосады."""
    args = sys.argv[1:]
    usage = "Іске қосу үлгісі\n  python app.py <манифест_жолы> [--share]"
    if args in (["-h"], ["--help"]):
        print(usage)
        return 0

    paths = [arg for arg in args if arg != "--share"]
    if len(paths) != 1 or args.count("--share") > 1:
        print(usage, file=sys.stderr)
        return 2

    try:
        demo = launch_demo(paths[0], share="--share" in args)
    except (ValueError, RuntimeError) as error:
        print(error, file=sys.stderr)
        return 1
    try:
        Event().wait()
    except KeyboardInterrupt:
        demo.close(verbose=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
