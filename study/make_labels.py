"""Draw 150 random headlines (5 per company) and build a page to label them.

Open data/label_headlines.html in a browser. It works offline and shows no
model scores: this script never runs a model. Everything stays in data/, which
git ignores.
"""
import json
from pathlib import Path

import pandas as pd

from companies import COMPANIES

DATA = Path(__file__).parents[1] / "data"
SEED = 2026  # fixed, so the same headlines are drawn every time

PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Label headlines</title>
<style>
body{font:18px/1.5 Georgia,serif;max-width:680px;margin:40px auto;padding:0 20px;color:#222;background:#fff}
h1{font-size:22px} #title{font-size:26px;line-height:1.35;min-height:110px;margin:8px 0 24px}
button{font:16px Georgia,serif;padding:10px 18px;margin:0 8px 8px 0;border:1px solid #777;background:#fff;color:#222;cursor:pointer}
button.on{background:#222;color:#fff} .small{font-size:15px;color:#555}
</style>
<h1>Is this headline good or bad news for the company?</h1>
<ul class="small">
<li>Judge only the words, for the company named. Don't look up the story or the share price.</li>
<li><b>Good</b>: the words sound good for it. <b>Bad</b>: they sound bad for it.</li>
<li><b>Neutral</b>: plain facts, mixed, unclear, or mostly about someone else.</li>
</ul>
<p class="small" id="count"></p>
<div>Company: <b id="company"></b></div>
<div id="title"></div>
<div id="choices">
<button data-label="good">Good (G)</button><button data-label="neutral">Neutral (N)</button><button data-label="bad">Bad (B)</button>
</div>
<p><button id="back">&larr; Back</button><button id="next">Next &rarr;</button><button id="save">Save labels file</button></p>
<p class="small" id="note">Your answers are kept in this browser, so you can close the page and come back.</p>
<script>
const items = __ITEMS__;
const key = "finsight-labels-__SEED__";
const labels = JSON.parse(localStorage.getItem(key) || "{}");
const el = id => document.getElementById(id);
const firstOpen = () => items.findIndex(x => !labels[x.id]);
let i = Math.max(firstOpen(), 0);
function show() {
  el("company").textContent = items[i].company;
  el("title").textContent = items[i].title;
  el("count").textContent = `Headline ${i + 1} of ${items.length}. Labelled: ${Object.keys(labels).length}.`;
  document.querySelectorAll("[data-label]").forEach(b => b.classList.toggle("on", labels[items[i].id] === b.dataset.label));
}
function move(step) { i = Math.min(Math.max(i + step, 0), items.length - 1); show(); }
function choose(label) {
  labels[items[i].id] = label;
  localStorage.setItem(key, JSON.stringify(labels));
  move(1);
  if (firstOpen() < 0) el("note").textContent = "All done. Press 'Save labels file'.";
}
document.querySelectorAll("[data-label]").forEach(b => b.onclick = () => choose(b.dataset.label));
el("back").onclick = () => move(-1);
el("next").onclick = () => move(1);
document.onkeydown = e => {
  if (e.ctrlKey || e.metaKey || e.altKey || e.repeat) return;
  const k = e.key.toLowerCase();
  if ("gnb".includes(k)) choose({g: "good", n: "neutral", b: "bad"}[k]);
  if (e.key === "ArrowLeft") move(-1);
  if (e.key === "ArrowRight") move(1);
};
el("save").onclick = () => {
  const left = items.length - Object.keys(labels).length;
  if (left && !confirm(`${left} headlines are not labelled yet. Save anyway?`)) return;
  const csv = "id,label\\n" + items.map(x => `${x.id},${labels[x.id] || ""}`).join("\\n") + "\\n";
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([csv], {type: "text/csv"}));
  a.download = "my_labels.csv";
  a.click();
  el("note").textContent = "Saved as my_labels.csv in your Downloads folder.";
};
show();
</script></html>
"""


def main():
    news = pd.read_parquet(DATA / "fnspid_headlines.parquet")
    news = news.sort_values(["ticker", "date", "title"])
    # A headline about two companies, or a repeated one, can be drawn only once.
    news = news.sample(frac=1, random_state=SEED).drop_duplicates("title")
    sample = news.groupby("ticker").head(5).sample(frac=1, random_state=SEED)
    sample = sample.reset_index(drop=True)
    sample.insert(0, "id", range(1, len(sample) + 1))
    assert len(sample) == 150 and set(sample["ticker"]) == set(COMPANIES)

    sample[["id", "ticker", "date", "title"]].to_csv(DATA / "label_sample.csv", index=False)
    items = [{"id": r.id, "company": COMPANIES[r.ticker][0], "title": r.title}
             for r in sample.itertuples()]
    # "<" is escaped so that no headline can be read as page code.
    text = json.dumps(items).replace("<", "\\u003c")
    page = PAGE.replace("__SEED__", str(SEED)).replace("__ITEMS__", text)
    (DATA / "label_headlines.html").write_text(page, encoding="utf-8")
    print(f"{len(sample)} headlines ready: {DATA / 'label_headlines.html'}")


if __name__ == "__main__":
    main()
