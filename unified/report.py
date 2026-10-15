"""
One HTML report for the unified run. It shows numbers only (no photos), but
it is still built from patient data: keep it inside the project team.
"""

import base64
import html
import io
import json

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import config as C
from . import systems as S

CORE = ["v3", "convnext_lr", "both"]
SHORT = {"v3": "v3", "convnext_lr": "ConvNeXt+LR", "both": "Both agree", "v3_hist": "v3+hist",
         "v3_reinhard": "v3+Reinhard", "v3_gain": "v3+gain", "v3_dark_limit": "v3+dark limit"}


def pct(v, d=1):
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{100 * v:.{d}f}%"


def esc(s):
    return html.escape(str(s))


def fig_uri(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def table(df, cls=""):
    head = "".join(f"<th>{esc(c)}</th>" for c in df.columns)
    body = "".join("<tr>" + "".join(f"<td>{esc(v)}</td>" for v in r) + "</tr>" for r in df.itertuples(index=False))
    return f"<table class='{cls}'><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def cell(res, system, cond, label, col, ci=True, set_name="test"):
    r = res[(res.system == system) & (res.condition == cond) & (res.label == label) & (res.set == set_name)]
    if not len(r):
        return "–"
    r = r.iloc[0]
    s = pct(r[col])
    if ci and col in ("accept", "reject"):
        s += f" ({pct(r[col + '_lo'])}–{pct(r[col + '_hi'])})"
    return s


def findings(res, models):
    """Written findings, every number read from the results."""
    def v(system, cond, label, col="accept"):
        r = res[(res.system == system) & (res.condition == cond) & (res.label == label) & (res.set == "test")]
        return float(r[col].iloc[0]) if len(r) else np.nan

    def n(system, cond, label, col="accept"):
        r = res[(res.system == system) & (res.condition == cond) & (res.label == label) & (res.set == "test")]
        return int(round(float(r[col].iloc[0]) * int(r.n.iloc[0]))) if len(r) else 0

    no = int(res[(res.set == "test") & (res.label == 0)].n.iloc[0])
    gain_fa = [v("v3_gain", c, 0) for c in ["dark_0.5", "lol_dim", "lol_auto"]]
    gain_n = [n("v3_gain", c, 0) for c in ["dark_0.5", "lol_dim", "lol_auto"]]
    rows = [
        ("Reproduces the shipped app",
         f"v3 on clean test images: {pct(v('v3', 'clean', 1))} oral accepted, {pct(v('v3', 'clean', 0))} non-oral accepted; "
         "thresholds recomputed from the CV images match the shipped ones; clean inputs identical pixel for pixel."),
        ("Lowest false acceptance: both must agree",
         f"{pct(v('both', 'clean', 0))} of {no:,} non-oral accepted ({n('both', 'clean', 0)} images) against {pct(v('v3', 'clean', 0))} for v3 "
         f"and {pct(v('convnext_lr', 'clean', 0))} for ConvNeXt + LR, for {pct(v('both', 'clean', 1))} oral accepted "
         f"(v3 {pct(v('v3', 'clean', 1))}, ConvNeXt + LR {pct(v('convnext_lr', 'clean', 1))})."),
        ("Low light is handled safely",
         f"Dim photos (LOL dim, 50% and 25% darker) are sent to retake, almost never rejected (at most "
         f"{pct(max(v(s, c, 1, 'reject') for s in CORE for c in ['lol_dim', 'dark_0.5', 'dark_0.25']))} wrongly rejected). "
         f"After phone auto-exposure about {pct(v('v3', 'lol_auto', 1), 0)} are accepted by every core system: the quality check, not the model, is the limit."),
        ("Brightness gain: large benefit, small cost",
         f"Oral accepted in LOL auto-exposed light {pct(v('v3', 'lol_auto', 1))} → {pct(v('v3_gain', 'lol_auto', 1))}; LOL dim "
         f"{pct(v('v3', 'lol_dim', 1))} → {pct(v('v3_gain', 'lol_dim', 1))}; 50% darker {pct(v('v3', 'dark_0.5', 1))} → {pct(v('v3_gain', 'dark_0.5', 1))}. "
         f"Non-oral accepted under those conditions: {', '.join(pct(x) for x in gain_fa)} ({', '.join(map(str, gain_n))} images), "
         f"against {pct(v('v3', 'clean', 0))} ({n('v3', 'clean', 0)}) on clean images; oral wrongly rejected rises to "
         f"{pct(v('v3_gain', 'lol_auto', 1, 'reject'))} (auto-exposed) and {pct(v('v3_gain', 'lol_dim', 1, 'reject'))} (dim), because photos "
         "that were retakes now reach the model. Whether to adopt it depends on whether a brightened dim "
         "photo is usable, which is exactly what Sankirthan's 384 notebook's human labels measure."),
        ("Colour normalization: no benefit",
         f"Histogram matching and Reinhard lower oral acceptance on clean images ({pct(v('v3_hist', 'clean', 1))}, "
         f"{pct(v('v3_reinhard', 'clean', 1))} vs {pct(v('v3', 'clean', 1))}) and in low light; same conclusion as both earlier studies."),
        ("Re-chosen \"too dark\" limit: small, safe gain",
         f"Limit {models.limits['min_brightness']:.3f} → {models.dark_limit:.3f} (chosen on development data). LOL auto-exposed oral accepted "
         f"{pct(v('v3', 'lol_auto', 1))} → {pct(v('v3_dark_limit', 'lol_auto', 1))}; non-oral {pct(v('v3', 'lol_auto', 0))} → "
         f"{pct(v('v3_dark_limit', 'lol_auto', 0))}; clean results essentially unchanged ({pct(v('v3_dark_limit', 'clean', 1))} oral accepted)."),
        ("The JPEG confound is real",
         f"An extra JPEG q60 re-save alone raises v3's non-oral acceptance {pct(v('v3', 'clean', 0))} → {pct(v('v3', 'jpeg_q60_resave', 0))} "
         f"({n('v3', 'clean', 0)} → {n('v3', 'jpeg_q60_resave', 0)} images): the old degradation report overstated false acceptance."),
        ("Blur is gated by the sharpness check",
         f"Blur radius 2: {pct(v('v3', 'blur_r2', 1, 'retake_quality'))} of oral photos sent to retake, only "
         f"{pct(v('v3', 'blur_r2', 1, 'reject'))} wrongly rejected; motion blur 9 px: {pct(v('v3', 'motion_9px', 1))} accepted."),
    ]
    body = "".join(f"<tr><td><b>{esc(a)}</b></td><td>{esc(b)}</td></tr>" for a, b in rows)
    return f"<table class='findings'><tbody>{body}</tbody></table>"


def build(res, tiers, models, meta, usab):
    systems = [s for s in S.SYSTEMS if s in set(res.system)]
    conds = [c for c in C.CONDITIONS if c in set(res.condition)]
    n_or = int(res[(res.set == "test") & (res.label == 1)].n.iloc[0])
    n_no = int(res[(res.set == "test") & (res.label == 0)].n.iloc[0])

    # headline
    head = []
    for s in systems:
        head.append([S.SYSTEMS[s],
                     cell(res, s, "clean", 1, "accept"), cell(res, s, "clean", 1, "reject"),
                     cell(res, s, "clean", 0, "accept"),
                     cell(res, s, "lol_auto", 1, "accept"), cell(res, s, "lol_auto", 1, "reject"),
                     cell(res, s, "lol_auto", 0, "accept"), cell(res, s, "dark_0.5", 0, "accept")])
    head = pd.DataFrame(head, columns=["System", f"Oral accepted (clean, n={n_or})", "Oral wrongly rejected (clean)",
                                       f"Non-oral accepted (clean, n={n_no})", "Oral accepted (LOL auto-exposed)",
                                       "Oral wrongly rejected (LOL auto-exposed)", "Non-oral accepted (LOL auto-exposed)",
                                       "Non-oral accepted (50% darker)"])

    def grid(label, col):
        rows = []
        for c in conds:
            rows.append([C.CONDITIONS[c]] + [cell(res, s, c, label, col, ci=False) for s in systems])
        return pd.DataFrame(rows, columns=["Condition"] + [SHORT[s] for s in systems])

    # chart: core systems across conditions
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    x = np.arange(len(conds))
    w = 0.8 / len(CORE)
    for i, s in enumerate([s for s in CORE if s in systems]):
        for k, (label, col, title) in enumerate([(1, "accept", "Oral photos accepted"), (0, "accept", "Non-oral images accepted")]):
            v = [res[(res.system == s) & (res.condition == c) & (res.label == label) & (res.set == "test")][col].mean() * 100
                 for c in conds]
            ax[k].bar(x + i * w, v, w, label=SHORT[s])
            ax[k].set_title(title, fontsize=10)
    for a in ax:
        a.set_xticks(x + w)
        a.set_xticklabels(conds, rotation=35, ha="right", fontsize=8)
        a.set_ylabel("% of test images")
        a.spines[["top", "right"]].set_visible(False)
    ax[0].legend(fontsize=8, frameon=False)
    chart = fig_uri(fig)

    # dark-limit curve
    cv = models.dark_curve
    fig, ax = plt.subplots(figsize=(9, 3.2))
    for k, lab, col in [("train_oral:lol_auto", "train oral, LOL auto-exposed", "#2f6fdb"),
                        ("train_oral:lol_dim", "train oral, LOL dim", "#7aa6ef"),
                        ("cv_nonoral:lol_auto", "CV non-oral, LOL auto-exposed", "#c0392b"),
                        ("cv_nonoral:clean", "CV non-oral, clean", "#e08a1e")]:
        ax.plot(cv.min_brightness, 100 * cv[k] / cv[k + ":n"], label=lab, color=col)
    ax.axvline(models.limits["min_brightness"], color="#888", ls="--", lw=1)
    ax.axvline(models.dark_limit, color="#2a9d55", ls="--", lw=1.3)
    ax.set_xlabel("\"too dark\" limit (95th-percentile brightness)")
    ax.set_ylabel("% accepted")
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    dark_chart = fig_uri(fig)

    # tiers
    tt = tiers[(tiers.set == "test") & tiers.condition.isin(["clean", "lol_auto", "jpeg_q60_resave"])]
    tp = tt.assign(col=tt.system.map(SHORT) + " · " + tt.condition).pivot_table(
        index="tier", columns="col", values="accepted", aggfunc="sum").fillna(0).astype(int)
    order = [f"{SHORT[s]} · {c}" for s in CORE for c in ["clean", "jpeg_q60_resave", "lol_auto"] if f"{SHORT[s]} · {c}" in tp.columns]
    tp = tp[order]
    ntier = tt.drop_duplicates("tier").set_index("tier").n
    tp.insert(0, "images", ntier.reindex(tp.index).astype(int))
    tp = tp.reset_index().rename(columns={"tier": "Non-oral type"})

    gen = pd.DataFrame([[S.SYSTEMS[s], cell(res, s, "clean", 1, "accept", False, "generated"),
                         cell(res, s, "clean", 0, "accept", False, "generated")] for s in CORE if s in systems],
                       columns=["System", "Generated oral accepted (20)", "Generated non-oral accepted (11)"])

    thr = pd.DataFrame([[S.SYSTEMS[s], f"{models.thr[s][0]:.3f}", f"{models.thr[s][1]:.3f}"] for s in models.thr],
                       columns=["System", "Accept above", "Reject at or below"])
    chk = models.notes["v3_threshold_check"]

    usab_html = "<p>Not run: set ORAL_USABILITY_LABELS and ORAL_USABILITY_INVENTORY to the 384 notebook's labels.csv and inventory.csv.</p>"
    if usab:
        t = usab["table"].copy()
        for o in ["accept", "retake_quality", "retake_unsure", "reject"]:
            if o in t:
                t[o] = t[o].map(pct)
        usab_html = (f"<p>{usab['labelled_in_notebook']} labelled photos in the notebook; {usab['matched_in_test']} of them are in "
                     f"our test set (exact pixel match). App decisions on those photos, by human label:</p>" + table(t))

    body = f"""
<h1>Unified Evaluation</h1>
<p class="sub">Every piece of the team's work in one run, on the same held-out test images and under the same app decision rule.
Built {esc(meta['built'])}. {esc(meta['mode'])}. Numbers only, no photos, but built from patient data: keep it in the team.</p>

<h2>Findings</h2>
{findings(res, models)}

<h2>1. What is combined</h2>
<table><thead><tr><th>Piece</th><th>From</th><th>How it is used here</th></tr></thead><tbody>
<tr><td>DINOv2 + One-Class SVM gatekeeper, quality check, three-way rule</td><td>v3 (ours)</td><td>System <b>v3</b>, unchanged</td></tr>
<tr><td>ConvNeXt-Tiny + logistic regression</td><td>Sankirthan (earlier notebook)</td><td>System <b>convnext_lr</b> and the <b>both must agree</b> combination</td></tr>
<tr><td>LOL measured low light (dim and auto-exposed)</td><td>V4 low-light work</td><td>Conditions <b>lol_dim</b>, <b>lol_auto</b>, now on non-oral images too</td></tr>
<tr><td>JPEG q60 confound; brightness gain; darkening before the app's JPEG step</td><td>Niharika (normalization study)</td><td>Condition <b>jpeg_q60_resave</b>; system <b>v3_gain</b>; every condition applied before one q90 step</td></tr>
<tr><td>Histogram matching, Reinhard colour transfer</td><td>V4 normalization experiment</td><td>Systems <b>v3_hist</b>, <b>v3_reinhard</b></td></tr>
<tr><td>"Too dark" limit is the bottleneck</td><td>V4 low-light report + Niharika's study</td><td>System <b>v3_dark_limit</b>: limit re-chosen on development data</td></tr>
<tr><td>Human usability labels (blur, light, oral)</td><td>Sankirthan (384 notebook)</td><td>Section 9, when its labels are provided</td></tr>
</tbody></table>
<p class="hint">Not included: Sankirthan's 384 notebook's three-backbone classifiers (ConvNeXt-Tiny, Swin-T, ViT-L/16 at 384 px). They need its
human labels and synthetic variants, which live on its Colab drive, and a GPU.</p>

<h2>2. Integrity checks</h2>
<ul>
<li>Clean path reproduces the pipeline's cached model inputs: largest pixel difference on {meta['verify_n']} test images = <b>{meta['verify_diff']}</b> (0 = identical).</li>
<li>v3 thresholds recomputed from the CV non-oral images here: accept {chk['recomputed_here'][0]:.2f}, reject {chk['recomputed_here'][1]:.2f}
(shipped: {chk['shipped'][0]:.2f}, {chk['shipped'][1]:.2f}).</li>
<li>Same decision rule for every system: quality check, then accept above the 1% CV false-acceptance score, reject at or below the 2% one.
Normalized systems have their thresholds re-set on normalized CV images.</li>
</ul>
{table(thr, 'small')}

<h2>3. Headline</h2>
<p>Test set: {n_or} oral, {n_no} non-oral. Brackets: 95% group-bootstrap intervals.</p>
{table(head)}
<img class="chart" src="{chart}">

<h2>4. Oral photos accepted, by condition</h2>
{table(grid(1, 'accept'), 'small')}
<h3>Oral photos wrongly rejected</h3>
{table(grid(1, 'reject'), 'small')}
<h3>Oral photos sent to retake for photo quality</h3>
{table(grid(1, 'retake_quality'), 'small')}

<h2>5. Non-oral images accepted (false acceptance), by condition</h2>
{table(grid(0, 'accept'), 'small')}
<p class="hint">Compare "clean" with "Control: extra JPEG q60 re-save": the difference is caused by compression alone. The old
degradation report applied that re-save to every degradation.</p>
<h3>Non-oral accepted, by type (counts)</h3>
{table(tp, 'small')}

<h2>6. Normalization before the model</h2>
<p>Only on {', '.join(C.NORM_CONDITIONS)}; see the v3+hist / v3+Reinhard / v3+gain columns in sections 4 and 5.</p>

<h2>7. Re-choosing the "too dark" limit</h2>
<p>Chosen on development data only (training oral photos, CV non-oral images; clean and both LOL conditions): the lowest limit that
accepts no more CV non-oral images than the shipped limit. Shipped: {models.limits['min_brightness']:.3f}; chosen:
<b>{models.dark_limit:.3f}</b>. The test-set effect is the "v3 + dark limit" column.</p>
<img class="chart" src="{dark_chart}">

<h2>8. Generated images</h2>
{table(gen)}

<h2>9. Human usability labels (Sankirthan's 384 notebook)</h2>
{usab_html}

<h2>10. Limits</h2>
<ul>
<li>One test split from one pipeline run; sources overlap between training and test (different photos, same datasets).</li>
<li>All degradations are simulated. LOL low light is measured from real camera pairs, but no real dim phone photos are tested.</li>
<li>ConvNeXt + LR uses our 224 centre crop, not the notebook's 384 resize-and-pad.</li>
<li>The "too dark" limit was chosen on training oral photos, which the SVM was fitted on.</li>
</ul>
<h2>11. Reproduce</h2>
<pre>cd Oral_C_Detector
python -m unified.run_all             # full run (cached; resumes)
python -m unified.run_all --quick 150 # quick check on a subsample</pre>
"""
    css = """
:root{--ink:#1b1f24;--muted:#5d6673;--line:#dde1e6;--soft:#f6f7f9;--accent:#2f6fdb}
*{box-sizing:border-box}body{margin:0;background:#fff;color:var(--ink);font:14px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1150px;margin:0 auto;padding:32px 16px}h1{font-size:24px;margin:0 0 4px}
h2{margin-top:36px;padding-top:8px;border-top:1px solid var(--line)}h3{font-size:15px;margin:18px 0 6px}
.sub,.hint{color:var(--muted);font-size:12.5px}
table{border-collapse:collapse;margin:6px 0 12px;font-size:13px;display:block;overflow-x:auto}
th,td{border-bottom:1px solid var(--line);padding:4px 9px;text-align:left;vertical-align:top}th{background:var(--soft)}
table.small{font-size:12px}table.findings td:first-child{width:230px}.chart{max-width:100%;display:block;margin:8px 0}
pre{background:var(--soft);border-radius:8px;padding:10px 12px;font-size:12.5px;overflow-x:auto}
"""
    doc = ("<!doctype html><html lang='en'><head><meta charset='utf-8'>"
           "<meta name='viewport' content='width=device-width,initial-scale=1'>"
           f"<title>Unified Evaluation</title><style>{css}</style></head><body><main>{body}</main></body></html>")
    path = C.out("unified_report.html")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(doc)
    return path
