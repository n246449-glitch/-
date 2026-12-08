"""Жобаның веб-интерфейсіне SQLite деректерін басқару бетін қосады."""

from __future__ import annotations

import json
import sqlite3
from secrets import compare_digest
from contextlib import closing, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import parse_qs, urlsplit

import web_app
import fact_check


SCHEMA = """
CREATE TABLE IF NOT EXISTS fnd_admin_base (
    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
    dataset_id TEXT NOT NULL REFERENCES fnd_datasets(dataset_id)
);
CREATE TABLE IF NOT EXISTS fnd_article_changes (
    dataset_id TEXT NOT NULL,
    article_id TEXT NOT NULL,
    title TEXT NOT NULL,
    text TEXT NOT NULL,
    label INTEGER NOT NULL CHECK (label IN (0, 1)),
    removed INTEGER NOT NULL DEFAULT 0 CHECK (removed IN (0, 1)),
    PRIMARY KEY (dataset_id, article_id),
    FOREIGN KEY (dataset_id, article_id) REFERENCES fnd_articles(dataset_id, article_id)
);
CREATE TABLE IF NOT EXISTS fnd_removed_runs (
    run_id TEXT PRIMARY KEY
);
CREATE TABLE IF NOT EXISTS fnd_article_predictions (
    dataset_id TEXT NOT NULL,
    article_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    model_id TEXT NOT NULL,
    predicted_label INTEGER NOT NULL CHECK (predicted_label IN (0, 1)),
    fake_probability REAL NOT NULL CHECK (fake_probability BETWEEN 0 AND 1),
    PRIMARY KEY (dataset_id, article_id),
    FOREIGN KEY (dataset_id, article_id) REFERENCES fnd_articles(dataset_id, article_id)
);
CREATE TABLE IF NOT EXISTS fnd_fact_checks (
    check_id INTEGER PRIMARY KEY,
    claim TEXT NOT NULL,
    verdict TEXT NOT NULL CHECK (verdict IN ('true', 'false', 'unknown')),
    evidence_json TEXT NOT NULL,
    checked_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
"""
FIELDS = (
    "a.article_id, COALESCE(c.title,a.title), COALESCE(c.text,a.text), "
    "a.subject, a.published_date, COALESCE(c.label,a.label)"
)
ARTICLE_JOIN = (
    " FROM fnd_articles a LEFT JOIN fnd_article_changes c "
    "ON a.dataset_id = c.dataset_id AND a.article_id = c.article_id "
)
ARTICLES = ARTICLE_JOIN + "WHERE a.dataset_id = ?"
PAGE_SIZE = 20

HTML = """
<!doctype html>
<html lang="kk">
<head>
  <meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Дерекқорды басқару</title>
  <style>__CSS__
    .bar {display:grid;grid-template-columns:1fr 2fr auto;gap:10px;align-items:end}
    .active {color:var(--accent)} .actions {white-space:nowrap}
    .rows td:nth-last-child(2) {max-width:420px;white-space:pre-wrap}
    dialog {width:min(600px,calc(100% - 28px));border:1px solid var(--line);border-radius:14px;
      background:var(--panel);color:var(--ink);padding:20px}
    dialog::backdrop {background:#0009}
    @media(max-width:720px) {.bar {grid-template-columns:1fr}}
  </style>
</head>
<body><main>
  <header><h1>Дерекқорды басқару</h1>
    <nav class="row"><a href="/fact-check">Интернеттен тексеру</a><a href="/">Жобаның басты беті</a></nav>
  </header>
  <section class="card">
    <div class="bar">
      <label class="field">Кесте
        <select id="kind">
          <option value="predictions">Жеке болжамдар</option>
          <option value="articles">Қазақша жаңалықтар</option>
          <option value="runs">Тәжірибелер</option>
          <option value="fact_checks">Интернет-тексерулер</option>
        </select>
      </label>
      <form id="searchForm" class="field">
        <label for="search">Іздеу</label><input type="text" id="search" maxlength="120">
      </form>
      <button id="searchButton" form="searchForm">Іздеу</button>
    </div>
    <label id="removedLabel" class="space" hidden>
      <input type="checkbox" id="removed"> Өшірілген жаңалықтар
    </label>
    <p id="message" class="hint space" role="status" aria-live="polite"></p>
    <div class="scroll space"><table id="rows" class="rows"></table></div>
    <div class="row space">
      <button id="prev">Алдыңғы бет</button><span id="page"></span><button id="next">Келесі бет</button>
    </div>
  </section>
  <dialog id="editor">
    <form id="editForm">
      <h2 id="editTitle">Жазбаны өзгерту</h2>
      <label id="titleLabel" class="field space">Тақырып
        <input id="title" type="text" maxlength="1000">
      </label>
      <label class="field space">Мәтін
        <textarea id="text" required maxlength="50000"></textarea>
      </label>
      <label id="labelField" class="field space">Деректер жиынындағы сынып
        <select id="label"><option value="0">Шынайы</option><option value="1">Жалған</option></select>
      </label>
      <p class="hint space" id="currentPrediction" hidden></p>
      <p class="hint" id="editHint" role="status" aria-live="polite"></p>
      <div class="row space">
        <button type="button" id="cancelEdit">Бас тарту</button>
        <button class="primary" id="saveEdit">Сақтау</button>
      </div>
    </form>
  </dialog>
</main><script>__JS__</script></body>
</html>
"""
JS = r"""
const token = "__TOKEN__";
const $ = name => document.getElementById(name);
const labels = ["Шынайы", "Жалған"];
const percent = new Intl.NumberFormat("kk-KZ", {
  style:"percent", minimumFractionDigits:2, maximumFractionDigits:4
});
let page = 1, pages = 1, edit = null, request = 0, saving = false;
const kind = () => $("kind").value;

async function api(route, data) {
  const response = await fetch(route, data === undefined ? {} : {
    method: "POST",
    headers: {"Content-Type":"application/json","X-Local-Token":token},
    body: JSON.stringify(data)
  });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || "Сұрау орындалмады.");
  return result;
}

function message(text, error = false) {
  $("message").textContent = text;
  $("message").classList.toggle("error", error);
}

function setPage(value) {
  page = value;
  load().catch(error => message(error.message, true));
}

function button(label, action) {
  const control = document.createElement("button");
  control.type = "button";
  control.textContent = label;
  control.addEventListener("click", action);
  return control;
}

function predictionText(label, probability) {
  return label === null || label === undefined ? "—" :
    `«${labels[label]}» · Жалған ықтималдығы ${percent.format(probability)}`;
}

function startEdit(row) {
  edit = {kind:kind(), row};
  const article = edit.kind === "articles";
  $("titleLabel").hidden = $("labelField").hidden = !article;
  $("editTitle").textContent = article ? "Жаңалықты өзгерту" : "Болжам мәтінін өзгерту";
  $("title").value = row.title || "";
  $("label").value = row.label;
  $("text").value = row.text;
  const current = article ? row.prediction : row.label;
  $("currentPrediction").hidden = current === null || current === undefined;
  $("currentPrediction").textContent = "Қазіргі болжам — " + predictionText(current, row.probability);
  $("editHint").classList.remove("error");
  $("editHint").textContent = article
    ? "Сақтағанда модель жаңалық мәтіні бойынша болжам жасайды. Деректер жиынындағы сыныпты осы жерден өңдей аласыз."
    : "Сақтағанда бастапқы модель жаңа мәтін бойынша болжамды қайта есептейді.";
  $("editor").showModal();
}

async function remove(row, restore = false) {
  const selected = kind();
  const prompt = selected === "runs"
    ? "Тәжірибені және оның дерекқордағы тест нәтижелерін өшіресіз бе?"
    : "Осы жазбаны өшіресіз бе?";
  if (!restore && !window.confirm(prompt)) return;
  try {
    await api("/api/manage", {
      kind:selected, id:row.id, dataset:row.dataset, action:restore ? "restore" : "delete"
    });
    await load();
    message(restore ? "Жазба қалпына келтірілді." : "Жазба өшірілді.");
  } catch(error) { message(error.message, true); }
}

function render(rows, selected) {
  const columns = {
    predictions:["Уақыт (UTC)", "Модель", "Модель болжамы", "Мәтін", "Әрекеттер"],
    articles:["Код", "Деректер жиынындағы сынып", "Модель болжамы", "Тақырып және мәтін", "Әрекеттер"],
    runs:["Код", "Режим", "Модельдер саны", "Уақыт (UTC)", "Әрекеттер"],
    fact_checks:["Уақыт (UTC)", "Қорытынды", "Мәлімдеме", "Әрекеттер"]
  };
  const head = document.createElement("thead");
  const header = head.insertRow();
  for (const name of columns[selected]) {
    const cell = document.createElement("th");
    cell.scope = "col"; cell.textContent = name; header.append(cell);
  }
  const body = document.createElement("tbody");
  for (const row of rows) {
    const line = body.insertRow();
    const preview = text => text.length > 140 ? text.slice(0,140) + "…" : text;
    const values = selected === "predictions"
      ? [row.time, row.model, predictionText(row.label, row.probability), preview(row.text)]
      : selected === "articles"
      ? [row.id, labels[row.label], predictionText(row.prediction, row.probability),
         row.title + "\n" + preview(row.text)]
      : selected === "fact_checks"
      ? [row.time, row.label, preview(row.text)]
      : [row.id, row.mode === "smoke" ? "Шағын" : "Толық", row.models, row.time];
    for (const value of values) line.insertCell().textContent = value;
    const actions = line.insertCell();
    actions.className = "actions";
    if (row.removed) {
      actions.append(button("Қалпына келтіру", () => remove(row, true)));
    } else {
      if (selected === "predictions" || selected === "articles") {
        actions.append(button("Өзгерту", () => startEdit(row)), " ");
      }
      actions.append(button("Өшіру", () => remove(row)));
    }
  }
  $("rows").replaceChildren(head, body);
}

async function load() {
  const id = ++request;
  const selected = kind();
  $("removedLabel").hidden = selected !== "articles";
  const args = new URLSearchParams({
    kind:selected, page, q:$("search").value, removed:$("removed").checked ? "1" : "0"
  });
  const data = await api("/api/manage?" + args);
  if (id !== request) return;
  page = data.page; pages = data.pages;
  $("page").textContent = page + " / " + pages + " бет · " + data.total + " жазба";
  $("prev").disabled = page <= 1;
  $("next").disabled = page >= pages;
  render(data.rows, selected);
  message(data.rows.length ? "" : "Жазба табылмады.");
}

$("kind").addEventListener("change", () => {
  $("removed").checked = false;
  setPage(1);
});
$("removed").addEventListener("change", () => setPage(1));
$("searchForm").addEventListener("submit", event => {event.preventDefault();setPage(1);});
$("prev").addEventListener("click", () => setPage(page - 1));
$("next").addEventListener("click", () => setPage(page + 1));
$("cancelEdit").addEventListener("click", () => {if (!saving) $("editor").close();});
$("editor").addEventListener("cancel", event => {if (saving) event.preventDefault();});
$("editForm").addEventListener("submit", async event => {
  event.preventDefault();
  if (saving) return;
  saving = true; $("saveEdit").disabled = true;
  const hint = $("editHint");
  hint.classList.remove("error"); hint.textContent = "Болжам есептеліп, өзгеріс сақталып жатыр…";
  let result;
  try {
    result = await api("/api/manage", {
      kind:edit.kind, id:edit.row.id, dataset:edit.row.dataset, action:"edit",
      title:$("title").value, text:$("text").value, label:Number($("label").value)
    });
  } catch(error) {
    hint.textContent = error.message;
    hint.classList.add("error");
    return;
  } finally {
    saving = false; $("saveEdit").disabled = false;
  }
  $("editor").close();
  const next = result.prediction;
  const before = result.previous;
  let notice = "Өзгерістер SQLite қорына сақталды.";
  if (next) {
    notice += ` ${next.model} қайта есептеген болжам — ${predictionText(next.label, next.probability)}.`;
    if (before) notice += ` Бұрынғы болжам — ${predictionText(before.label, before.probability)}.`;
  } else if (result.needs_model) {
    notice += " Болжам есептеу үшін басты беттен модель оқытыңыз.";
  }
  try {
    await load();
    message(notice);
  } catch (error) {
    message(notice + " Кестені жаңарту мүмкін болмады. " + error.message, true);
  }
});
setPage(1);
"""


class AdminDashboard(web_app.Dashboard):
    """Бар жобаны деректерді басқару қызметімен толықтырады."""

    def __init__(self):
        super().__init__()
        with self.connection() as conn:
            conn.executescript(SCHEMA)
            self.pin_source(conn)

    @contextmanager
    def connection(self, *, write=False):
        with closing(sqlite3.connect(self.db.path, timeout=30)) as conn, conn:
            conn.execute("PRAGMA foreign_keys = ON")
            # SQLite-тің әдепкі lower функциясы қазақша бас әріптерді өңдемейді.
            conn.create_function("lower", 1, str.casefold, deterministic=True)
            conn.row_factory = sqlite3.Row
            if write:
                conn.execute("BEGIN IMMEDIATE")
            yield conn

    @staticmethod
    def pin_source(conn):
        """Алғашқы деректер нұсқасын жұмыс жиыны ретінде бекітеді."""
        conn.execute(
            "INSERT INTO fnd_admin_base SELECT 1,dataset_id FROM fnd_datasets "
            "ORDER BY rowid DESC LIMIT 1 ON CONFLICT(singleton) DO NOTHING"
        )

    @staticmethod
    def source(conn):
        row = conn.execute("SELECT dataset_id FROM fnd_admin_base").fetchone()
        return row[0] if row else None

    def completed(self):
        runs = super().completed()
        with self.connection() as conn:
            removed = {row[0] for row in conn.execute("SELECT run_id FROM fnd_removed_runs")}
        return {key: path for key, path in runs.items() if path.name not in removed}

    def state(self):
        result = super().state()
        with self.connection() as conn:
            source = self.source(conn)
            result["articles"] = conn.execute(
                "SELECT COUNT(*)" + ARTICLES + " AND COALESCE(c.removed,0) = 0", (source,)
            ).fetchone()[0]
        return result

    def command(self, script, *args):
        """Оқытуға жаңалықтардың өңделген жұмыс жиынын береді."""
        if script == "database.py":
            super().command(script, *args)
            with self.connection(write=True) as conn:
                self.pin_source(conn)
            return
        if script != "main.py":
            super().command(script, *args)
            return

        with self.connection() as conn:
            source = self.source(conn)
            latest = conn.execute(
                "SELECT dataset_id FROM fnd_datasets ORDER BY rowid DESC LIMIT 1"
            ).fetchone()
            changes = conn.execute(
                "SELECT EXISTS(SELECT 1 FROM fnd_article_changes WHERE dataset_id = ?)",
                (source,),
            ).fetchone()[0]
            if changes or (latest and source != latest[0]):
                records = conn.execute(
                    "SELECT " + FIELDS + ARTICLES
                    + " AND COALESCE(c.removed,0)=0 ORDER BY a.rowid", (source,)
                ).fetchall()
            else:
                records = None

        if records is None:
            super().command(script, *args)
            return

        import pandas as pd
        from database import ARTICLE_COLUMNS, SQLiteStore

        frame = pd.DataFrame.from_records(records, columns=ARTICLE_COLUMNS)
        if set(frame["label"]) != set(self.labels):
            raise web_app.UiError("Оқыту үшін екі сыныпта да жаңалық қалуы керек.")
        self.log(f"Оқытуға {len(frame)} өңделген жаңалық берілді.")
        with TemporaryDirectory(prefix="fnd-") as directory:
            snapshot = Path(directory) / "dataset.sqlite3"
            SQLiteStore(snapshot).save_articles(frame)
            options = list(args)
            options[options.index("--data") + 1] = str(snapshot)
            super().command(script, *options)

    def list_rows(self, query):
        def param(name, default):
            return query.get(name, [default])[0]

        kind = param("kind", "predictions")
        if kind not in {"articles", "predictions", "runs", "fact_checks"}:
            raise web_app.UiError("Кесте табылмады.")
        page = max(1, int(param("page", "1")))
        term = param("q", "")[:120].strip()
        removed = param("removed", "0") == "1"

        with self.connection() as conn:
            if kind == "articles":
                source = self.source(conn)
                where = ARTICLE_JOIN + (
                    "LEFT JOIN fnd_article_predictions p ON p.dataset_id=a.dataset_id "
                    "AND p.article_id=a.article_id WHERE a.dataset_id=? "
                    "AND COALESCE(c.removed,0)=? AND "
                    "instr(lower(COALESCE(c.title,a.title)||' '||COALESCE(c.text,a.text)),lower(?))>0"
                )
                args = (source, int(removed), term)
                fields = (
                    "a.article_id AS id, a.dataset_id AS dataset, "
                    "COALESCE(c.title,a.title) AS title, COALESCE(c.text,a.text) AS text, "
                    "COALESCE(c.label,a.label) AS label, COALESCE(c.removed,0) AS removed, "
                    "p.predicted_label AS prediction, p.fake_probability AS probability"
                )
                order = "a.rowid"
            elif kind == "predictions":
                where = " FROM fnd_manual_predictions WHERE instr(lower(text),lower(?))>0"
                args = (term,)
                fields = (
                    "prediction_id AS id, created_at AS time, model_id AS model, "
                    "text, predicted_label AS label, fake_probability AS probability"
                )
                order = "prediction_id DESC"
            elif kind == "fact_checks":
                conn.create_function("casefold", 1, str.casefold, deterministic=True)
                where = " FROM fnd_fact_checks WHERE instr(casefold(claim),?)>0"
                args = (term.casefold(),)
                fields = "check_id AS id, checked_at AS time, claim AS text, verdict"
                order = "check_id DESC"
            else:
                where = " FROM fnd_runs r WHERE instr(lower(run_id),lower(?))>0"
                args = (term,)
                fields = (
                    "run_id AS id, mode, created_at AS time, "
                    "(SELECT COUNT(*) FROM fnd_metrics m WHERE m.run_id=r.run_id) AS models"
                )
                order = "r.rowid DESC"

            total = conn.execute("SELECT COUNT(*)" + where, args).fetchone()[0]
            pages = max(1, (total + PAGE_SIZE - 1) // PAGE_SIZE)
            page = min(page, pages)
            rows = [
                dict(row) for row in conn.execute(
                    "SELECT " + fields + where + " ORDER BY " + order + " LIMIT ? OFFSET ?",
                    (*args, PAGE_SIZE, (page - 1) * PAGE_SIZE),
                )
            ]
        if kind == "fact_checks":
            for row in rows:
                row["label"] = fact_check.VERDICTS[row["verdict"]]
        return {"rows": rows, "page": page, "pages": pages, "total": total}

    def verify_fact(self, claim):
        """Интернет тексеруінің нәтижесі мен дереккөзін SQLite қорына жазады."""
        result = fact_check.verify_claim(claim)
        with self.connection(write=True) as conn:
            conn.execute(
                "INSERT INTO fnd_fact_checks (claim, verdict, evidence_json) VALUES (?,?,?)",
                (claim.strip(), result["code"], json.dumps(result, ensure_ascii=False)),
            )
        return result

    def classify_text(self, text, manifest, model_id):
        """Өңделген мәтінді сақталған модельмен, оның бастапқы шегімен жіктейді."""
        from data_loading import FAKE_LABEL, REAL_LABEL, require_kazakh
        from evaluate import load_trained_model
        from preprocessing import normalize_text

        cleaned = normalize_text(text)
        require_kazakh(cleaned)
        loaded = load_trained_model(manifest, model_id, bert_device="cpu")
        probability = float(loaded.predict_probabilities(cleaned)[0])
        return {
            "label": FAKE_LABEL if probability > manifest.threshold else REAL_LABEL,
            "probability": probability,
            "model": self.models[model_id],
        }

    def update_article_prediction(self, conn, dataset, article, text):
        """Жаңа болжамды жаңалықтың оқыту белгісінен бөлек сақтайды."""
        from evaluate import read_manifest

        previous = conn.execute(
            "SELECT run_id,model_id,predicted_label AS label,fake_probability AS probability "
            "FROM fnd_article_predictions WHERE dataset_id=? AND article_id=?",
            (dataset, article),
        ).fetchone()
        folders = {path.name: path for path in self.completed().values()}
        folder = folders.get(previous["run_id"]) if previous is not None else None
        if folder is None:
            folder = next(iter(folders.values()), None)
        if folder is None:
            conn.execute(
                "DELETE FROM fnd_article_predictions WHERE dataset_id=? AND article_id=?",
                (dataset, article),
            )
            return {"needs_model": True}

        manifest = read_manifest(folder / "manifest.json")
        same_run = previous is not None and folder.name == previous["run_id"]
        if same_run and previous["model_id"] in manifest.models:
            model_id = previous["model_id"]
            before = {"label": previous["label"], "probability": previous["probability"]}
        else:
            model_id = max(manifest.models, key=lambda key: manifest.models[key]["validation"]["macro_f1"])
            before = None
        result = self.classify_text(text, manifest, model_id)
        conn.execute(
            "INSERT INTO fnd_article_predictions "
            "(dataset_id,article_id,run_id,model_id,predicted_label,fake_probability) VALUES (?,?,?,?,?,?) "
            "ON CONFLICT(dataset_id,article_id) DO UPDATE SET run_id=excluded.run_id, "
            "model_id=excluded.model_id,predicted_label=excluded.predicted_label, "
            "fake_probability=excluded.fake_probability",
            (dataset, article, folder.name, model_id, result["label"], result["probability"]),
        )
        return {"prediction": result, "previous": before}

    def edit_article(self, conn, data):
        dataset = self.source(conn)
        if dataset is None or data.get("dataset") != dataset:
            raise web_app.UiError("Деректер жиыны өзгерді. Бетті жаңартыңыз.")
        article = conn.execute(
            "SELECT " + FIELDS + ",COALESCE(c.removed,0)" + ARTICLES + " AND a.article_id=?",
            (dataset, data.get("id")),
        ).fetchone()
        if article is None:
            raise web_app.UiError("Жаңалық табылмады.")
        article_id, title, text, _, _, label, removed = article
        action = data["action"]
        if action == "edit":
            from data_loading import require_kazakh
            from preprocessing import normalize_text

            if removed:
                raise web_app.UiError("Алдымен жаңалықты қалпына келтіріңіз.")
            title, text, label = data.get("title"), data.get("text"), data.get("label")
            if (
                not isinstance(title, str) or len(title) > 1000
                or not isinstance(text, str) or not text.strip() or len(text) > 50000
                or type(label) is not int or label not in self.labels
            ):
                raise web_app.UiError("Тақырыпты, мәтінді және сыныпты тексеріңіз.")
            require_kazakh(normalize_text(text))
        elif action == "restore":
            removed = 0
        else:
            removed = 1

        conn.execute(
            "INSERT INTO fnd_article_changes VALUES (?,?,?,?,?,?) "
            "ON CONFLICT(dataset_id,article_id) DO UPDATE SET "
            "title=excluded.title,text=excluded.text,label=excluded.label,removed=excluded.removed",
            (dataset, article_id, title, text, label, removed),
        )
        if action == "edit":
            return self.update_article_prediction(conn, dataset, article_id, text)
        return {}

    def edit_prediction(self, conn, data):
        row = conn.execute(
            "SELECT run_id,model_id,predicted_label,fake_probability "
            "FROM fnd_manual_predictions WHERE prediction_id=?",
            (data.get("id"),),
        ).fetchone()
        if row is None:
            raise web_app.UiError("Болжам табылмады.")
        if data["action"] == "delete":
            conn.execute("DELETE FROM fnd_manual_predictions WHERE prediction_id=?", (data["id"],))
            return {}

        from evaluate import read_manifest

        text = data.get("text")
        if not isinstance(text, str) or len(text) > 50000:
            raise web_app.UiError("50 000 таңбаға дейінгі мәтінді енгізіңіз.")
        folders = super().completed()
        folder = next((path for path in folders.values() if path.name == row["run_id"]), None)
        if folder is None:
            raise web_app.UiError("Болжамды қайта есептеуге қажет модель файлы табылмады.")
        manifest = read_manifest(folder / "manifest.json")
        result = self.classify_text(text, manifest, row["model_id"])
        conn.execute(
            "UPDATE fnd_manual_predictions SET text=?,predicted_label=?,fake_probability=? "
            "WHERE prediction_id=?",
            (text, result["label"], result["probability"], data["id"]),
        )
        return {
            "prediction": result,
            "previous": {"label": row["predicted_label"], "probability": row["fake_probability"]},
        }

    @staticmethod
    def delete_run(conn, run):
        if conn.execute("SELECT 1 FROM fnd_runs WHERE run_id=?", (run,)).fetchone() is None:
            raise web_app.UiError("Тәжірибе табылмады.")
        for table in ("fnd_test_predictions", "fnd_metrics", "fnd_splits", "fnd_runs"):
            conn.execute(f"DELETE FROM {table} WHERE run_id=?", (run,))
        conn.execute("INSERT OR IGNORE INTO fnd_removed_runs VALUES (?)", (run,))

    def manage(self, data):
        kind, action = data.get("kind"), data.get("action")
        allowed = {
            "articles": ("edit", "delete", "restore"),
            "predictions": ("edit", "delete"),
            "runs": ("delete",),
            "fact_checks": ("delete",),
        }
        if not isinstance(kind, str) or action not in allowed.get(kind, ()):
            raise web_app.UiError("Таңдалған әрекет жарамсыз.")

        changes = {}
        with self.prediction_lock, self.lock:
            if self.status == "running":
                raise web_app.UiError("Белсенді тапсырма аяқталған соң жазбаны өзгертіңіз.")
            with self.connection(write=True) as conn:
                if kind == "articles":
                    changes = self.edit_article(conn, data)
                elif kind == "predictions":
                    changes = self.edit_prediction(conn, data)
                elif kind == "fact_checks":
                    deleted = conn.execute("DELETE FROM fnd_fact_checks WHERE check_id=?", (data.get("id"),))
                    if not deleted.rowcount:
                        raise web_app.UiError("Тексеру жазбасы табылмады.")
                else:
                    self.delete_run(conn, data.get("id"))
        return {"saved": True, **changes}


class AdminHandler(web_app.Handler):
    def do_GET(self):
        url = urlsplit(self.path)
        dashboard = self.server.dashboard
        if url.path not in {"/", "/manage", "/api/manage", "/fact-check"}:
            return super().do_GET()
        if not self.host_allowed():
            return self.json({"error": "Жергілікті мекенжайды ашыңыз."}, 403)
        try:
            if url.path == "/api/manage":
                return self.json(dashboard.list_rows(parse_qs(url.query)))
            if url.path == "/fact-check":
                page = fact_check.render_page(web_app.CSS, dashboard.token)
            elif url.path == "/manage":
                page = HTML.replace("__CSS__", web_app.CSS).replace(
                    "__JS__", JS.replace("__TOKEN__", dashboard.token)
                )
            else:
                menu = '<nav class="row" aria-label="Жоба бөлімдері">' + fact_check.NAV_LINK
                menu += '<a href="/manage">Дерекқорды басқару</a></nav>'
                page = web_app.HTML.replace("</header>", "</header>" + menu, 1)
                page = page.replace(
                    '<h2>Жаңалықты жіктеу</h2>',
                    '<h2>Жаңалықты жіктеу</h2><p class="hint">Мәтіндік модельдің болжамы. '
                    'Нақты дерек үшін «Интернеттен тексеру» бөлімін пайдаланыңыз.</p>',
                    1,
                )
                page = page.replace("__STYLE__", web_app.CSS + fact_check.NAV_CSS).replace(
                    "__SCRIPT__", web_app.JS.replace("__TOKEN__", dashboard.token)
                )
            return self.send(200, page.encode("utf-8"), "text/html; charset=utf-8")
        except (ValueError, sqlite3.Error) as error:
            return self.json({"error": str(error)}, 400)

    def do_POST(self):
        if self.path not in {"/api/manage", "/api/fact-check"}:
            return super().do_POST()
        dashboard = self.server.dashboard
        token = self.headers.get("X-Local-Token", "")
        if not self.host_allowed() or not token.isascii() or not compare_digest(token, dashboard.token):
            return self.json({"error": "Сұрауға рұқсат берілмеді."}, 403)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            size_limit = 8192 if self.path == "/api/fact-check" else 512_000
            if not 0 < size <= size_limit:
                raise web_app.UiError("Сұрау көлемі жарамсыз.")
            payload = json.loads(self.rfile.read(size).decode("utf-8"))
            if not isinstance(payload, dict):
                raise web_app.UiError("Сұрау пішімі жарамсыз.")
            if self.path == "/api/fact-check":
                return self.json(dashboard.verify_fact(payload.get("claim")))
            return self.json(dashboard.manage(payload))
        except (ValueError, KeyError, TypeError, OSError, RuntimeError, sqlite3.Error) as error:
            return self.json({"error": str(error)}, 400)


if __name__ == "__main__":
    web_app.main()

