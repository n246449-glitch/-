"""Қазақша жаңалықтарды браузерден оқытуға және жіктеуге арналған интерфейс."""

from __future__ import annotations

import csv
import json
import os
import secrets
import sqlite3
import subprocess
import sys
import threading
import webbrowser
from collections import deque
from contextlib import closing
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit


ROOT = Path(__file__).resolve().parent
ARTIFACTS_ENV = "KURSOVOI_KK_ARTIFACTS"

ACTIONS = {
    "download": "Қазақша деректерді жүктеу",
    "import": "Қазақша жаңалықтарды SQLite қорына жазу",
    "train": "Қазақша модельдерді оқыту және бағалау",
}

CHARTS = {
    "evaluation/roc_curves.png": "ROC қисықтары",
    "eda/class_balance.png": "Сыныптар теңгерімі",
    "eda/text_length.png": "Мәтін ұзындығы",
    "eda/top_words.png": "Жиі кездесетін сөздер",
    "eda/word_clouds.png": "Сөз бұлттары",
}

EXPORTS = {
    "evaluation/model_comparison.csv": "Метрикалар CSV",
    "evaluation/predictions.csv": "Болжамдар CSV",
    "evaluation/error_examples.csv": "Қате мысалдары CSV",
    "splits.csv": "Деректер бөлінісі CSV",
}

CSS = """
:root {
  color-scheme: dark;
  --page: #101722;
  --panel: #192231;
  --ink: #f1f5f9;
  --muted: #afbed2;
  --line: #334154;
  --accent: #b7f06b;
  --error: #ff9f91;
  font: 16px/1.5 system-ui, "Segoe UI", sans-serif;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  background: radial-gradient(ellipse at top, #203042, var(--page) 42%);
  color: var(--ink);
}
main {
  width: min(1180px, calc(100% - 36px));
  margin: 0 auto 48px;
}
header {
  display: flex;
  justify-content: space-between;
  align-items: end;
  gap: 20px;
  padding: 36px 0 22px;
}
h1, h2, p { margin: 0; }
h1 {
  font-size: clamp(2rem, 4.8vw, 3.5rem);
  line-height: 1.08;
  letter-spacing: -.045em;
}
h2 { font-size: 1.28rem; letter-spacing: -.02em; }
summary, button, input, textarea, select { font: inherit; }
a { color: var(--accent); }
.hint {
  color: var(--muted);
  font-size: .9rem;
  margin-top: 6px;
  overflow-wrap: anywhere;
}
.stats, .grid { display: grid; gap: 14px; }
.stats { grid-template-columns: repeat(3, 1fr); margin-bottom: 14px; }
.grid { grid-template-columns: 1fr 1fr; align-items: start; }
.card, .stat {
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: 16px;
  padding: 20px;
}
.stat strong {
  display: block;
  font-size: 1.7rem;
  font-variant-numeric: tabular-nums;
}
.stat span, label { font-size: .92rem; color: var(--muted); }
.stack { display: grid; gap: 14px; }
.wide { grid-column: 1 / -1; }
.row { display: flex; flex-wrap: wrap; gap: 9px; align-items: center; }
.space { margin-top: 14px; }
button, select, input[type=text], textarea {
  min-height: 42px;
  border-radius: 9px;
  border: 1px solid var(--line);
  background: #111a26;
  color: var(--ink);
}
button { padding: 8px 13px; cursor: pointer; font-weight: 650; }
button.primary { background: var(--accent); border-color: var(--accent); color: #142016; }
button:hover:not(:disabled) { filter: brightness(1.13); }
button:disabled { cursor: not-allowed; opacity: .62; }
:focus-visible { outline: 2px solid var(--accent); outline-offset: 3px; }
select, input[type=text], textarea { width: 100%; padding: 8px 10px; }
textarea { resize: vertical; min-height: 118px; }
.field { display: grid; gap: 5px; }
.checks { display: grid; grid-template-columns: 1fr 1fr; gap: 7px; margin: 9px 0; }
.checks label {
  padding: 7px 8px;
  border: 1px solid var(--line);
  border-radius: 8px;
  color: var(--ink);
}
input[type=checkbox], progress { accent-color: var(--accent); }
.badge {
  border: 1px solid var(--line);
  padding: 5px 9px;
  border-radius: 8px;
  white-space: nowrap;
}
pre {
  height: 232px;
  overflow: auto;
  margin: 12px 0 0;
  padding: 12px;
  background: #101823;
  border-radius: 8px;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
  color: #cbd8e8;
  font-size: .83rem;
}
.scroll { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-size: .9rem; }
th, td { padding: 8px 10px; text-align: left; border-bottom: 1px solid var(--line); }
th { color: var(--muted); white-space: nowrap; }
td { overflow-wrap: anywhere; }
.plot {
  max-width: 100%;
  display: block;
  margin-top: 10px;
  background: white;
  border-radius: 8px;
}
progress { display: block; width: 100%; height: 12px; }
.error { color: var(--error); }
#notice { min-height: 24px; margin-bottom: 8px; }
summary { cursor: pointer; color: var(--accent); }
[hidden] { display: none !important; }
@media (max-width: 780px) {
  main { width: calc(100% - 24px); }
  header { align-items: start; flex-direction: column; padding-top: 24px; gap: 8px; }
  .grid { grid-template-columns: 1fr; }
  .card, .stat { padding: 14px; }
}
@media (max-width: 420px) {
  .stats { grid-template-columns: 1fr; }
  .stat { display: flex; justify-content: space-between; align-items: center; }
  .checks { grid-template-columns: 1fr; }
}
"""

HTML = """
<!doctype html>
<html lang="kk">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Қазақша жалған жаңалықтарды анықтау</title>
  <style>__STYLE__</style>
</head>
<body>
<main>
  <header>
    <h1>Қазақша жалған жаңалықтарды анықтау</h1>
    <div class="row">
      <span class="badge" id="connection">SQLite қосылуда</span>
      <button id="closeButton" type="button">Жабу</button>
    </div>
  </header>
  <p id="notice" aria-live="polite"></p>
  <section class="stats" aria-label="Дерекқор статистикасы">
    <div class="stat"><span>Қазақша жаңалықтар</span><strong id="articles">—</strong></div>
    <div class="stat"><span>Аяқталған тәжірибелер</span><strong id="runsCount">—</strong></div>
    <div class="stat"><span>Жеке болжамдар</span><strong id="historyCount">—</strong></div>
  </section>
  <div class="grid">
    <div class="stack">
      <section class="card">
        <h2>Деректер</h2>
        <p class="hint" id="dbPath"></p>
        <p class="hint" id="dataState"></p>
        <div class="row space">
          <button data-action="download">Қазақша деректерді жүктеу</button>
          <button class="primary" data-action="import">SQLite-қа импорттау</button>
        </div>
      </section>
      <section class="card">
        <h2>Модельдерді оқыту</h2>
        <form id="trainForm">
          <label class="field space">Тәжірибе көлемі
            <select id="mode">
              <option value="smoke">Шағын тексеру</option>
              <option value="full">Толық қазақша жиын</option>
            </select>
          </label>
          <div class="checks" id="models"></div>
          <label class="field">BERT салмақтарының жергілікті бумасы
            <input id="checkpoint" type="text" placeholder="Әдепкіде көптілді BERT жүктеледі">
          </label>
          <div class="row space">
            <button id="selectAll" type="button">Барлығын таңдау</button>
            <button class="primary" id="trainButton" type="submit">Оқытуды бастау</button>
          </div>
        </form>
      </section>
    </div>
    <div class="stack">
      <section class="card">
        <h2>Жұмыс барысы</h2>
        <p class="hint" id="jobState" aria-live="polite">Тапсырма күтілуде.</p>
        <pre id="logs"></pre>
      </section>
      <section class="card">
        <h2>Жаңалықты жіктеу</h2>
        <form id="predictForm">
          <label class="field space">Сақталған модель
            <select id="predictionModel"></select>
          </label>
          <label class="field space">Қазақ тіліндегі жаңалық мәтіні
            <textarea id="news" required maxlength="50000"></textarea>
          </label>
          <button class="primary space" id="predictButton" type="submit">Жіктеу</button>
        </form>
        <div id="prediction" class="space" aria-live="polite" hidden>
          <strong id="label"></strong>
          <div id="probabilities"></div>
          <div class="scroll"><table id="words" hidden></table></div>
        </div>
      </section>
    </div>
    <section class="card wide">
      <h2>Тәжірибе нәтижелері</h2>
      <label class="field space">Тәжірибе<select id="runs"></select></label>
      <p id="noResults" class="hint">Алдымен модельдерді оқытыңыз.</p>
      <div id="results" hidden>
        <div class="scroll space"><table id="metrics"></table></div>
        <div class="row space" id="exports"></div>
        <label class="field space">График<select id="charts"></select></label>
        <img id="plot" class="plot" alt="Тәжірибе графигі" hidden>
        <details class="space" id="errorDetails" hidden>
          <summary>Қате болжамдардың мысалдары</summary>
          <div class="scroll"><table id="errors"></table></div>
        </details>
      </div>
    </section>
    <section class="card wide">
      <h2>Соңғы болжамдар</h2>
      <div class="scroll space"><table id="history"></table></div>
    </section>
  </div>
</main>
<script>__SCRIPT__</script>
</body>
</html>
"""

JS = r"""
const token = "__TOKEN__";
const el = id => document.getElementById(id);
const headers = ["Модель", "Дәлдік (accuracy)", "Нақтылық (precision)",
  "Толықтық (recall)", "F1", "macro-F1", "ROC-AUC"];
const errorHeaders = ["Модель", "Қате түрі", "Нақты сынып",
  "Болжанған сынып", "Мәтін үзіндісі"];
const statusNames = {
  idle: "Тапсырма күтілуде",
  running: "Орындалып жатыр",
  done: "Аяқталды",
  error: "Қате шықты"
};
const number = new Intl.NumberFormat("kk-KZ");
const pct = score => number.format(Math.round(score * 1000) / 10) + "%";
let runs = [];
let currentRun = "", selectedResult = 0;
let busy = false, predicting = false, refreshing = false, stopped = false;

function notice(message, error = false) {
  el("notice").textContent = message;
  el("notice").classList.toggle("error", error);
}

async function api(path, payload = null) {
  const options = payload === null ? {} : {
    method: "POST",
    headers: {"Content-Type": "application/json", "X-Local-Token": token},
    body: JSON.stringify(payload)
  };
  const response = await fetch(path, options);
  const value = await response.json();
  if (!response.ok) throw new Error(value.error || "Сұрау орындалмады.");
  return value;
}

function table(id, names, data) {
  const head = document.createElement("thead");
  const heading = head.insertRow();
  for (const name of names) {
    const cell = document.createElement("th");
    cell.scope = "col";
    cell.textContent = name;
    heading.append(cell);
  }
  const body = document.createElement("tbody");
  for (const row of data) {
    const line = body.insertRow();
    for (const value of row) line.insertCell().textContent = value;
  }
  el(id).replaceChildren(head, body);
}

function buttons() {
  for (const button of document.querySelectorAll("[data-action], #trainButton"))
    button.disabled = busy || stopped;
  el("predictButton").disabled =
    stopped || busy || predicting || !el("predictionModel").value;
  el("closeButton").disabled = busy || predicting || stopped;
}

function loadChoices(models) {
  if (el("models").children.length) return;
  for (const [id, name] of Object.entries(models)) {
    const label = document.createElement("label");
    const input = document.createElement("input");
    input.type = "checkbox";
    input.value = id;
    input.checked = id === "baseline" || id === "cnn";
    label.append(input, " " + name);
    el("models").append(label);
  }
}

function updatePlot() {
  const plot = el("plot");
  const select = el("charts");
  plot.hidden = !select.value;
  if (select.value) {
    plot.src = select.value;
    plot.alt = select.selectedOptions[0].textContent;
  }
}

async function showRun(id) {
  const request = ++selectedResult;
  currentRun = id;
  el("prediction").hidden = true;
  el("predictionModel").replaceChildren();
  el("results").hidden = true;
  el("noResults").hidden = Boolean(id);
  buttons();

  if (!id) return;
  const data = await api("/api/results?run=" + encodeURIComponent(id));
  if (request !== selectedResult) return;

  el("predictionModel").replaceChildren(
    ...data.models.map(model => new Option(model.name, model.id))
  );
  el("predictionModel").value = data.default_model;

  table("metrics", headers, data.metrics.map(row => headers.map(key =>
    key === "Модель" ? row[key] : Number(row[key]).toFixed(4)
  )));
  table("errors", errorHeaders, data.errors.map(row =>
    errorHeaders.map(key => row[key])
  ));
  el("errorDetails").hidden = !data.errors.length;

  el("exports").replaceChildren(...data.files.map(file => {
    const link = document.createElement("a");
    link.href = file.url;
    link.textContent = file.label;
    link.download = file.filename;
    return link;
  }));
  el("charts").replaceChildren(
    ...data.charts.map(file => new Option(file.label, file.url))
  );
  el("results").hidden = false;
  updatePlot();
  buttons();
}

async function refresh() {
  if (refreshing || stopped) return;
  refreshing = true;
  try {
    const state = await api("/api/state");
    el("connection").textContent = "SQLite қосулы";
    el("dbPath").textContent = state.database;
    el("articles").textContent = number.format(state.articles);
    el("runsCount").textContent = number.format(state.finished);
    el("historyCount").textContent = number.format(state.predictions);
    el("dataState").textContent =
      state.data_ready ? "Қазақша дерек файлы дайын" : "Қазақша дерек файлын жүктеңіз";
    busy = state.job.status === "running";
    el("jobState").textContent = statusNames[state.job.status] +
      (state.job.title ? " · " + state.job.title : "");

    const logs = el("logs");
    const nextLog = state.job.lines.join("\n");
    if (logs.textContent !== nextLog) {
      const atEnd = logs.scrollHeight - logs.scrollTop - logs.clientHeight < 28;
      logs.textContent = nextLog;
      if (atEnd) logs.scrollTop = logs.scrollHeight;
    }

    loadChoices(state.models);
    table("history", ["Уақыты (UTC)", "Модель", "Мәтін үзіндісі", "Сынып", "P(жалған)"],
      state.history.map(row => [row.time, row.model, row.text, row.label, pct(row.score)])
    );

    if (JSON.stringify(runs) !== JSON.stringify(state.runs)) {
      const latest = state.runs[0]?.id || "";
      const newRun = latest !== runs[0]?.id;
      runs = state.runs;
      el("runs").replaceChildren(...runs.map(run => new Option(run.name, run.id)));
      const next = newRun || !runs.some(run => run.id === currentRun) ? latest : currentRun;
      el("runs").value = next;
      await showRun(next);
    }
    buttons();
  } catch (error) {
    notice(error.message, true);
  } finally {
    refreshing = false;
  }
}

async function start(action, settings = {}) {
  notice("");
  busy = true;
  buttons();
  try {
    await api("/api/job", {action, ...settings});
  } catch (error) {
    busy = false;
    buttons();
    notice(error.message, true);
  }
  await refresh();
}

for (const button of document.querySelectorAll("[data-action]"))
  button.addEventListener("click", () => start(button.dataset.action));

el("selectAll").addEventListener("click", () => {
  for (const input of el("models").querySelectorAll("input")) input.checked = true;
});

el("trainForm").addEventListener("submit", event => {
  event.preventDefault();
  const models = Array.from(el("models").querySelectorAll("input:checked"), input => input.value);
  if (!models.length) return notice("Кемінде бір модель таңдаңыз.", true);
  start("train", {
    models,
    mode: el("mode").value,
    checkpoint: el("checkpoint").value.trim()
  });
});

el("runs").addEventListener("change", () =>
  showRun(el("runs").value).catch(error => notice(error.message, true))
);
el("charts").addEventListener("change", updatePlot);

el("closeButton").addEventListener("click", async () => {
  try {
    await api("/api/close", {});
    stopped = true;
    buttons();
    el("connection").textContent = "Сервер жабылды";
    notice("Қайта ашу үшін web_app.py файлын іске қосыңыз.");
  } catch (error) {
    notice(error.message, true);
  }
});

el("predictForm").addEventListener("submit", async event => {
  event.preventDefault();
  notice("");
  predicting = true;
  buttons();
  el("prediction").hidden = true;
  try {
    const data = await api("/api/predict", {
      run: currentRun,
      model: el("predictionModel").value,
      text: el("news").value
    });
    el("label").textContent = data.label + " · " + data.model;

    const meters = [["Жалған", data.fake], ["Шынайы", data.real]].map(([name, value]) => {
      const label = document.createElement("label");
      const bar = document.createElement("progress");
      bar.max = 1;
      bar.value = value;
      label.append(name + " " + pct(value), bar);
      return label;
    });
    el("probabilities").replaceChildren(...meters);
    table("words", ["Сөз немесе тіркес", "Логитке үлесі", "Ықпал бағыты"], data.words);
    el("words").hidden = !data.words.length;
    el("prediction").hidden = false;
    await refresh();
  } catch (error) {
    notice(error.message, true);
  } finally {
    predicting = false;
    buttons();
  }
});

refresh();
setInterval(refresh, 1500);
"""


class UiError(ValueError):
    """Интерфейсте көрсетілетін қате."""


class Dashboard:
    """Жоба модульдерін браузер әрекеттерімен байланыстырады."""

    def __init__(self):
        from data_loading import DEFAULT_DATA_PATH, LABEL_NAMES
        from database import open_database
        from models import MODEL_NAMES
        from train import DEFAULT_RUNS_DIR

        self.labels = LABEL_NAMES
        self.models = MODEL_NAMES
        self.data_file = DEFAULT_DATA_PATH
        self.root = Path(os.environ.get(ARTIFACTS_ENV, DEFAULT_RUNS_DIR)).expanduser().resolve()
        self.db = open_database()
        self.token = secrets.token_urlsafe(32)
        self.lock = threading.Lock()
        self.prediction_lock = threading.Lock()
        self.lines = deque(maxlen=200)
        self.status, self.title = "idle", ""
        self.predictor = None
        self.predictor_run = None

    def log(self, message: str) -> None:
        with self.lock:
            self.lines.append(message.strip())

    def completed(self) -> dict[str, Path]:
        from evaluate import read_manifest

        paths = list(self.root.glob("run-*/manifest.json"))
        paths += list(self.root.glob("smoke/run-*/manifest.json"))
        valid = []
        for path in paths:
            if not (path.parent / "evaluation/model_comparison.csv").is_file():
                continue
            try:
                read_manifest(path)
            except ValueError:
                continue
            valid.append(path.parent)
        return {
            path.relative_to(self.root).as_posix(): path
            for path in sorted(valid, key=lambda path: path.stat().st_mtime, reverse=True)
        }

    def state(self) -> dict:
        with closing(sqlite3.connect(self.db.path, timeout=5)) as connection:
            row = connection.execute(
                "SELECT article_count FROM fnd_datasets ORDER BY rowid DESC LIMIT 1"
            ).fetchone()
            count = connection.execute(
                "SELECT COUNT(*) FROM fnd_manual_predictions"
            ).fetchone()[0]
            recent = connection.execute(
                "SELECT created_at, model_id, substr(text, 1, 90), "
                "predicted_label, fake_probability "
                "FROM fnd_manual_predictions ORDER BY prediction_id DESC LIMIT 8"
            ).fetchall()

        with self.lock:
            job = {"status": self.status, "title": self.title, "lines": list(self.lines)}

        runs = self.completed()
        return {
            "database": str(self.db.path),
            "articles": row[0] if row else 0,
            "finished": len(runs),
            "predictions": count,
            "data_ready": self.data_file.is_file(),
            "job": job,
            "models": self.models,
            "runs": [
                {
                    "id": code,
                    "name": (
                        ("Шағын · " if code.startswith("smoke/") else "Толық · ")
                        + datetime.fromtimestamp(path.stat().st_mtime).strftime("%d.%m.%Y %H:%M")
                        + " · " + path.name
                    ),
                }
                for code, path in runs.items()
            ],
            "history": [
                {
                    "time": time,
                    "model": self.models.get(model, model),
                    "text": snippet,
                    "label": self.labels[label],
                    "score": score,
                }
                for time, model, snippet, label, score in recent
            ],
        }

    def run_folder(self, run: str) -> Path:
        folder = self.completed().get(run)
        if folder is None:
            raise UiError("Аяқталған тәжірибені таңдаңыз.")
        return folder

    def files(self, folder: Path) -> tuple[dict, dict]:
        charts, files = CHARTS.copy(), EXPORTS.copy()
        for model, name in self.models.items():
            charts[f"evaluation/confusion/{model}.png"] = f"Қателер матрицасы · {name}"
            charts[f"evaluation/training/{model}.png"] = f"Оқыту қисықтары · {name}"

        def available(collection):
            return {
                path: label
                for path, label in collection.items()
                if (folder / path).is_file()
                and (folder / path).resolve().is_relative_to(folder.resolve())
            }

        return available(charts), available(files)

    def results(self, run: str) -> dict:
        folder = self.run_folder(run)
        data = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        models = data["models"]
        charts, files = self.files(folder)

        def links(items):
            return [
                {
                    "label": label,
                    "filename": Path(name).name,
                    "url": "/file?" + urlencode({"run": run, "name": name}),
                }
                for name, label in items.items()
            ]

        def read_table(name):
            if name not in files:
                return []
            with (folder / name).open(encoding="utf-8-sig", newline="") as report:
                return list(csv.DictReader(report))

        return {
            "metrics": read_table("evaluation/model_comparison.csv"),
            "errors": read_table("evaluation/error_examples.csv")[:16],
            "charts": links(charts),
            "files": links(files),
            "models": [{"id": key, "name": self.models[key]} for key in models],
            "default_model": max(
                models, key=lambda key: models[key]["validation"]["macro_f1"]
            ),
        }

    def predict(self, payload: dict) -> dict:
        from predict import NewsPredictor

        text = payload.get("text")
        if not isinstance(text, str) or not text.strip() or len(text) > 50000:
            raise UiError(
                "50 000 таңбаға дейінгі қазақша жаңалық мәтінін енгізіңіз."
            )
        folder = self.run_folder(payload.get("run", ""))

        with self.prediction_lock:
            with self.lock:
                if self.status == "running":
                    raise UiError("Белсенді тапсырма аяқталған соң болжам жасаңыз.")

            if self.predictor_run != folder:
                self.predictor = NewsPredictor(
                    folder / "manifest.json", bert_device="cpu", database_path=self.db.path,
                )
                self.predictor_run = folder

            result = self.predictor.predict(text, payload.get("model"))

        return {
            "label": result.label_name,
            "model": result.model_name,
            "fake": result.fake_probability,
            "real": result.real_probability,
            "words": [
                [word.term, f"{word.value:+.6g}", word.direction]
                for word in result.contributions
            ],
        }

    def start(self, payload: dict) -> dict:
        action = payload.get("action")
        if action not in ACTIONS:
            raise UiError("Белгісіз тапсырма.")

        with self.lock:
            if self.status == "running":
                raise UiError("Белсенді тапсырманың аяқталуын күтіңіз.")
            self.status, self.title = "running", ACTIONS[action]
            self.lines.clear()

        threading.Thread(
            target=self.perform, args=(action, payload), daemon=True
        ).start()
        return {"accepted": True}

    def command(self, script: str, *args: str) -> None:
        from database import DB_ENV

        executable = Path(sys.executable)
        if executable.name.lower() == "pythonw.exe":
            executable = executable.with_name("python.exe")

        env = dict(
            os.environ,
            PYTHONUTF8="1",
            PYTHONIOENCODING="utf-8",
            MPLBACKEND="Agg",
        )
        env[DB_ENV] = str(self.db.path)
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        with subprocess.Popen(
            [str(executable), "-u", script, *args],
            cwd=ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=flags,
        ) as process:
            for line in process.stdout:
                if line.strip():
                    self.log(line)
            if process.wait() != 0:
                raise UiError("Тапсырма үзіліп қалды. Соңғы жолдарды қараңыз.")

    def train(self, payload: dict) -> None:
        selected = payload.get("models")
        mode = payload.get("mode")
        checkpoint = payload.get("checkpoint", "")

        if (
            not isinstance(selected, list)
            or not selected
            or any(not isinstance(model, str) or model not in self.models for model in selected)
            or mode not in {"smoke", "full"}
            or not isinstance(checkpoint, str)
        ):
            raise UiError("Оқыту параметрлерін тексеріңіз.")

        if not self.state()["articles"]:
            raise UiError("Алдымен жаңалықтарды SQLite қорына импорттаңыз.")

        args = [
            "--data", str(self.db.path),
            "--output", str(self.root),
            "--models", *selected,
        ]
        if mode == "smoke":
            args.append("--smoke")
        if checkpoint:
            local_checkpoint = Path(checkpoint).expanduser()
            if not local_checkpoint.is_dir():
                raise UiError("BERT салмақтарының жергілікті бумасы табылмады.")
            args += ["--bert-checkpoint", str(local_checkpoint)]

        with self.prediction_lock:
            self.predictor = self.predictor_run = None
        self.command("main.py", *args)

    def perform(self, action: str, payload: dict) -> None:
        try:
            self.log(ACTIONS[action] + " басталды.")
            if action == "download":
                self.command("data_loading.py")
            elif action == "import":
                self.command("database.py")
            else:
                self.train(payload)
        except Exception as error:
            self.log(f"Қате шықты. {error}")
            with self.lock:
                self.status = "error"
        else:
            with self.lock:
                self.status = "done"


class Handler(BaseHTTPRequestHandler):
    """Жергілікті HTTP сұрауларын өңдейді."""

    def log_message(self, format, *args):
        pass

    def send(self, status: int, data: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def json(self, payload: dict, status: int = 200) -> None:
        data = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send(status, data, "application/json; charset=utf-8")

    def host_allowed(self) -> bool:
        return self.headers.get("Host") in self.server.local_hosts

    def do_GET(self) -> None:
        if not self.host_allowed():
            return self.json({"error": "Жергілікті мекенжайды ашыңыз."}, 403)

        app = self.server.dashboard
        url = urlsplit(self.path)
        query = parse_qs(url.query)
        run = query.get("run", [""])[0]

        try:
            if url.path == "/":
                page = HTML.replace("__STYLE__", CSS).replace(
                    "__SCRIPT__", JS.replace("__TOKEN__", app.token)
                )
                return self.send(200, page.encode("utf-8"), "text/html; charset=utf-8")
            if url.path == "/api/state":
                return self.json(app.state())
            if url.path == "/api/results":
                return self.json(app.results(run))
            if url.path == "/file":
                folder = app.run_folder(run)
                name = query.get("name", [""])[0]
                charts, files = app.files(folder)
                if name not in charts and name not in files:
                    raise UiError("Тәжірибе файлы табылмады.")
                content_type = "image/png" if name in charts else "text/csv; charset=utf-8"
                return self.send(200, (folder / name).read_bytes(), content_type)
            return self.json({"error": "Бет табылмады."}, 404)
        except (ValueError, OSError, RuntimeError, sqlite3.Error) as error:
            return self.json({"error": str(error)}, 400)

    def do_POST(self) -> None:
        app = self.server.dashboard
        token = self.headers.get("X-Local-Token", "")
        if not self.host_allowed() or not secrets.compare_digest(token, app.token):
            return self.json({"error": "Сұрауға рұқсат берілмеді."}, 403)

        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 512_000:
                raise UiError("Сұрау көлемі жарамсыз.")
            payload = json.loads(self.rfile.read(size).decode("utf-8"))
            if not isinstance(payload, dict):
                raise UiError("Сұрау пішімі жарамсыз.")

            if self.path == "/api/job":
                return self.json(app.start(payload), 202)
            if self.path == "/api/predict":
                return self.json(app.predict(payload))
            if self.path == "/api/close":
                with app.lock:
                    if app.status == "running" or app.prediction_lock.locked():
                        raise UiError("Белсенді тапсырманың аяқталуын күтіңіз.")
                self.json({"closed": True})
                threading.Thread(target=self.server.shutdown, daemon=True).start()
                return

            return self.json({"error": "Әрекет табылмады."}, 404)
        except (ValueError, KeyError, TypeError, OSError, RuntimeError, sqlite3.Error) as error:
            return self.json({"error": str(error)}, 400)


def serve(port: int = 0, open_browser: bool = True) -> None:
    """Дерекқорды басқарумен бірге жергілікті серверді іске қосады."""
    from db_manager import AdminDashboard, AdminHandler

    with ThreadingHTTPServer(("127.0.0.1", port), AdminHandler) as server:
        server.dashboard = AdminDashboard()
        server.local_hosts = {
            f"127.0.0.1:{server.server_port}",
            f"localhost:{server.server_port}",
        }
        address = f"http://127.0.0.1:{server.server_port}/"
        if sys.stdout is not None:
            print(f"Браузердегі мекенжай — {address}", flush=True)
        if open_browser:
            webbrowser.open(address)
        server.serve_forever()


def start() -> None:
    """Windows-та жобаның Python ортасымен автоматты түрде қайта іске қосады."""
    venv = ROOT / ".venv"
    executable = venv / "Scripts" / "pythonw.exe"
    if not executable.is_file():
        executable = venv / "Scripts" / "python.exe"

    if os.name == "nt" and executable.is_file() and Path(sys.prefix).resolve() != venv.resolve():
        subprocess.Popen([str(executable), str(Path(__file__).resolve())], cwd=ROOT)
        return

    serve()


def main() -> None:
    """Бұл файлды және бұрын қолданылған іске қосқыштарды қолдайды."""
    try:
        start()
    except KeyboardInterrupt:
        pass
    except Exception as error:
        message = f"Интерфейсті іске қосу мүмкін болмады.\n{error}"
        if os.name == "nt":
            import ctypes

            ctypes.windll.user32.MessageBoxW(
                None, message, "Жалған жаңалықтарды анықтау", 16
            )
        else:
            raise


if __name__ == "__main__":
    main()
