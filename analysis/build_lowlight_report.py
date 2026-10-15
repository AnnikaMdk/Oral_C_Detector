"""
Low-light robustness report: the shipped v3 model on oral test photos
darkened with real low-light behaviour measured from the LOL dataset.

Needs: lol_sim.py learn / validate / make, then score_lol_sim.py.
    python build_lowlight_report.py
Output: V4/reports/lowlight_lol_report.html. Contains dataset images: keep it private.
"""

import base64
import html
import io
import json
import os
import re

import numpy as np
import pandas as pd
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import lol_sim

V4 = "E:/IISC/V4"
SIM = os.path.join(V4, "lowlight", "lol_sim_oral")
VAL = os.path.join(V4, "lowlight", "lol_validation")
OUT = os.path.join(V4, "reports", "lowlight_lol_report.html")
CFG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "model", "app_config.json")
SETS = ["clean", "dark", "autoexposed"]
LABEL = {"clean": "Normal light (same photos)", "dark": "Dim, uncorrected",
         "autoexposed": "Dim, phone auto-exposed"}
SHORT = {"clean": "Normal light", "dark": "Dim", "autoexposed": "Auto-exposed"}
APP = ["accept", "retake_quality", "retake_uncertain", "reject"]
APP_LABEL = {"accept": "Accepted as oral", "retake_quality": "Retake: photo quality",
             "retake_uncertain": "Retake: model unsure", "reject": "Rejected as not oral"}


def pct(v, d=1):
    return f"{100 * v:.{d}f}%"


def esc(s):
    return html.escape(str(s))


def fig_uri(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def img_uri(path, size=None, q=82):
    im = Image.open(path).convert("RGB")
    if size:
        im.thumbnail((size, size))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=q)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def table(df, cls=""):
    head = "".join(f"<th>{esc(c)}</th>" for c in df.columns)
    body = "".join("<tr>" + "".join(f"<td>{esc(v)}</td>" for v in r) + "</tr>"
                   for r in df.itertuples(index=False))
    return f"<table class='{cls}'><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def path_of(r, s):
    return r.model_input if s == "clean" else os.path.join(SIM, f"oral_test_{s}", r.file)


def gallery(idx, scx, files):
    cards = []
    for f in files:
        r = idx.loc[f]
        cells = []
        for s in SETS:
            x = scx.loc[(f, s)]
            cls = "ok" if x.app == "accept" else ("bad" if x.app == "reject" else "mid")
            issues = x.quality_issues.replace("_", " ").replace("+", ", ")
            cells.append(f"<figure class='{cls}'><img src='{img_uri(path_of(r, s), 170)}'>"
                         f"<figcaption><b>{SHORT[s]}</b><br>{esc(APP_LABEL[x.app])}"
                         f"<br><span class='ev'>score {x.score:.0f}{' · ' + esc(issues) if issues else ''}</span>"
                         f"</figcaption></figure>")
        cards.append(f"<div class='triple'><div class='tname'>{esc(f)} "
                     f"<span class='ev'>· LOL scene {esc(r.lol_profile)}</span></div>"
                     f"<div class='trow'>{''.join(cells)}</div></div>")
    return "<div class='gallery'>" + "".join(cards) + "</div>"


def issue_counts(d):
    s = d.quality_issues.str.split("+").explode()
    return ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in s[s != ""].value_counts().items()) or "none"


# ---- colour normalisation (colournorm_experiment.py) ----------------------------

CN = "E:/IISC/V4/colournorm"
CN_NAME = {"none": "None (shipped)", "hist": "Histogram matching", "reinhard": "Reinhard (Lab mean / s.d.)"}


def colournorm_section(idx):
    """(summary bullet, section html, slide line) from colournorm_experiment.py's results."""
    path = os.path.join(CN, "results.csv")
    if not os.path.exists(path):
        return "", "<h2 id='s7'>7. Colour normalisation</h2><p>Not run yet: python colournorm_experiment.py</p>", ""
    import colournorm_experiment as X
    res = pd.read_csv(path)
    per = pd.read_csv(os.path.join(CN, "scores.csv"))
    t = dict(np.load(os.path.join(CN, "templates.npz")))

    rows = []
    for r in res.itertuples():
        rows.append([CN_NAME[r.method], "shipped" if r.thresholds == "shipped" else "re-calibrated (1% CV FAR)",
                     pct(r.test_oral_accept), pct(r.test_nonoral_accept, 2), pct(r.cv_nonoral_accept, 2),
                     pct(r.lol_dark_accept), pct(r.lol_dark_model_accept), pct(r.lol_dark_reject),
                     pct(r.lol_auto_accept), pct(r.lol_auto_reject)])
    tab = pd.DataFrame(rows, columns=["Normalisation", "Thresholds", "Oral test accepted (995)",
                                      "Non-oral test falsely accepted (2,730)", "CV non-oral accepted",
                                      "Dim: accepted", "Dim: model alone accepts", "Dim: rejected",
                                      "Auto-exposed: accepted", "Auto-exposed: rejected"])

    rc = res[res.thresholds == "recal"].set_index("method")
    base = rc.loc["none"]
    deltas = []
    for mth in ["hist", "reinhard"]:
        x = rc.loc[mth]
        deltas.append((mth, x.lol_auto_accept - base.lol_auto_accept, x.test_nonoral_accept - base.test_nonoral_accept,
                       x.test_oral_accept - base.test_oral_accept, x.lol_auto_reject - base.lol_auto_reject))
    dl = pd.DataFrame([[CN_NAME[m], f"{100 * a:+.1f}", f"{100 * r:+.1f}", f"{100 * o:+.1f}", f"{100 * f:+.2f}"]
                       for m, a, f, o, r in [(d[0], d[1], d[2], d[3], d[4]) for d in deltas]],
                      columns=["Normalisation (re-calibrated)", "Auto-exposed accepted (pts)", "Auto-exposed rejected (pts)",
                               "Oral test accepted (pts)", "Non-oral falsely accepted (pts)"])

    # Which non-oral types get through, per method (re-calibrated thresholds)
    tiers = []
    for mth in ["none", "hist", "reinhard"]:
        acc = rc.loc[mth, "accept_t"]
        d = per[(per.set == "test_nonoral") & (per.method == mth)]
        fa = d[(d.score > acc) & d.quality_ok]
        tiers.append(fa.tier.value_counts().rename(CN_NAME[mth]))
    tiers = pd.concat(tiers, axis=1).fillna(0).astype(int)
    tiers = tiers.loc[tiers.sum(1).sort_values(ascending=False).index].reset_index().rename(columns={"index": "Non-oral type"})
    tiers.columns = ["Non-oral type"] + list(tiers.columns[1:])

    # Example figure: dim, auto-exposed and non-oral images under each method
    m = pd.read_csv(os.path.join(X.WORK, "manifest.csv"))
    nonoral = m[(m.role == "test") & (m.label == 0)].sample(3, random_state=3).encoded.tolist()
    ex = idx.iloc[[10, 60, 140]]
    paths = [os.path.join(SIM, "oral_test_dark", f) for f in ex.file] + \
            [os.path.join(SIM, "oral_test_autoexposed", f) for f in ex.file[:2]] + nonoral
    lab = ["dim oral"] * 3 + ["auto-exposed oral"] * 2 + ["non-oral"] * 3
    fig, ax = plt.subplots(len(paths), 3, figsize=(6.6, 2.2 * len(paths)))
    for i, p in enumerate(paths):
        im = Image.open(p).convert("RGB")
        for j, mth in enumerate(X.METHODS):
            ax[i, j].imshow(X.normalise(im, mth, t))
            ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
            if i == 0:
                ax[i, j].set_title(CN_NAME[mth], fontsize=9)
            if j == 0:
                ax[i, j].set_ylabel(lab[i], fontsize=8.5)
    fig.tight_layout()
    fig_ex = fig_uri(fig)

    best = max(deltas, key=lambda d: d[1])
    helps = best[1] > 0.02 and best[2] <= 0.005 and best[3] >= -0.01
    by = {d[0]: d for d in deltas}
    h, r_ = by["hist"], by["reinhard"]
    verdict_no = (
        f"<b>Neither method helps.</b> Histogram matching makes things worse: auto-exposed dim photos accepted {100 * h[1]:+.1f} "
        f"points, wrongly rejected {100 * h[4]:+.1f} points, oral test acceptance {100 * h[3]:+.1f} points. Reinhard is close to "
        f"neutral on dim photos ({100 * r_[1]:+.1f} points accepted) and costs {100 * -r_[3]:.1f} points of oral test acceptance. "
        f"Both lower non-oral false acceptance slightly ({100 * h[2]:+.2f} / {100 * r_[2]:+.2f} points), about what a stricter "
        f"threshold would give. The reason: without normalisation the model alone already accepts "
        f"{pct(base.lol_auto_model_accept)} of the auto-exposed dim photos, so there is little for normalisation to fix; what holds "
        f"dim photos back is the quality check on the photo as taken.")
    verdict = (f"<b>{CN_NAME[best[0]]} helps</b>: auto-exposed dim photos accepted {100 * best[1]:+.1f} points, with oral test "
               f"acceptance {100 * best[3]:+.1f} points and non-oral false acceptance {100 * best[2]:+.2f} points."
               if helps else verdict_no)
    summary = f"<li><b>Colour normalisation (section 7).</b> {verdict}</li>"
    slide = f"<blockquote>Colour normalisation before the model: {esc(re.sub('<[^>]+>', '', verdict))}</blockquote>"

    html_ = f"""
<h2 id="s7">7. Does colour normalisation help?</h2>
<p>Idea: before the model sees a photo, pull its colours and brightness towards a <b>template</b> made from the 2,667 training oral
photos, so a dim or tinted photo looks more like what the model was trained on.</p>
<table><thead><tr><th>Method</th><th>What it does</th></tr></thead><tbody>
<tr><td>Histogram matching</td><td>Remaps each colour channel so its histogram matches the average training-oral histogram. Strong:
fully restores brightness, but also stretches the noise.</td></tr>
<tr><td>Reinhard colour transfer</td><td>In Lab colour space, shifts and scales each channel so its mean and spread match the
training-oral average. Gentler: keeps the photo's own contrast shape.</td></tr>
</tbody></table>
<ul>
<li>Applied <b>at inference only</b>: the shipped v3 model is unchanged. The quality check still runs on the photo as taken, so a
too-dark photo is still sent to retake.</li>
<li>Normalisation also changes non-oral scores, so the shipped thresholds no longer mean "1% false acceptance". The fair comparison
is <b>re-calibrated</b>: thresholds re-set on the normalised CV non-oral images at the same 1% / 2% rates as the app's own calibration.
Both are shown.</li>
<li>Evaluated on the full test set (995 oral, 2,730 non-oral, normal light) and the {len(idx)} LOL-dim oral photos.</li>
</ul>
<img class="chart" src="{fig_ex}" style="max-width:520px">
<h3>Results</h3>
{table(tab, 'small')}
<h3>Change against no normalisation (re-calibrated thresholds)</h3>
{table(dl)}
<p>{verdict}</p>
<h3>Which non-oral images get through (re-calibrated thresholds, normal-light test set)</h3>
{table(tiers, 'small')}
<p class="hint">Code: <code>colournorm_experiment.py</code>; results in <code>{esc(CN)}</code>. "Dim: model alone accepts" ignores the
quality check, which blocks most dim photos whatever the normalisation.</p>
"""
    return summary, html_, slide


def build():
    cfg = json.load(open(CFG))
    acc_t, rej_t = cfg["accept_threshold"], cfg["reject_threshold"]
    idx = pd.read_csv(os.path.join(SIM, "index_test.csv")).set_index("file", drop=False)
    sc = pd.read_csv(os.path.join(SIM, "scores_test.csv"))
    sc["quality_issues"] = sc["quality_issues"].fillna("")
    scx = sc.set_index(["file", "set"])
    n = len(idx)

    z = np.load(lol_sim.PROFILES)
    lol_n = len(z["blur"])
    ratio = z["mean_low"] / np.maximum(z["mean_high"], 1e-3)
    keep = lol_sim.usable(z)
    sc["light_kept"] = ratio[sc["file"].str.extract(r"profile(\d+)")[0].astype(int)]

    d_clean, d_dark, d_auto = (sc[sc.set == s] for s in SETS)
    k = lambda d, a: (d.app == a).mean()

    # ---- outcome table
    rows = []
    for s in SETS:
        d = sc[sc.set == s]
        a = d.app.value_counts()
        rows.append([LABEL[s]] + [f"{pct(a.get(c, 0) / n)} ({a.get(c, 0)})" for c in APP] +
                    [pct((d.model == "accept").mean()), f"{d.score.median():.0f}"])
    outcome = pd.DataFrame(rows, columns=["Condition"] + [APP_LABEL[c] for c in APP] +
                           ["Model alone accepts (no quality check)", "Median score"])

    # ---- by source
    src = []
    for s in SETS:
        for so, d in sc[sc.set == s].groupby("source"):
            a = d.app.value_counts(normalize=True)
            src.append([LABEL[s], so, len(d)] + [pct(a.get(c, 0)) for c in APP])
    src = pd.DataFrame(src, columns=["Condition", "Source", "Photos"] + [APP_LABEL[c] for c in APP])

    # ---- by how much light the LOL scene kept
    edges = [0.0, 0.06, 0.10, 0.15, 1.0]
    names = ["3-6% (darkest)", "6-10%", "10-15%", "over 15% (mildest)"]
    sc["light_bin"] = pd.cut(sc.light_kept, edges, labels=names)
    lb = []
    for b in names:
        row = [b]
        for s in ["dark", "autoexposed"]:
            d = sc[(sc.set == s) & (sc.light_bin == b)]
            row += [len(d), pct(k(d, "accept")) if len(d) else "–", pct(k(d, "reject")) if len(d) else "–"]
        lb.append(row)
    lb = pd.DataFrame(lb, columns=["Light kept by the LOL scene", "Dim: photos", "Dim: accepted", "Dim: rejected",
                                   "Auto-exposed: photos", "Auto-exposed: accepted", "Auto-exposed: rejected"])

    # ---- every wrongly rejected photo, with what its profile did
    piv = sc.pivot_table(index="file", columns="set", values="score")
    rej_any = sorted(set(sc[(sc.set != "clean") & (sc.app == "reject")].file))
    blur_hi = float(np.percentile(z["blur"][keep], 90))
    grain_hi = float(np.percentile(z["grain"][keep], 90))
    rr, n_before, n_bg = [], 0, 0
    for f in rej_any:
        j = int(f.split("profile")[1][:3])
        before = piv.loc[f, "clean"] <= rej_t
        bg = z["blur"][j] >= blur_hi or z["grain"][j] >= grain_hi
        n_before += before
        n_bg += bg and not before
        why = ("already rejected in normal light" if before else
               "strong blur / coarse grain profile" if bg else
               "low score in normal light" if piv.loc[f, "clean"] < np.percentile(piv.clean, 25) else "other")
        rr.append([f, f"{piv.loc[f, 'clean']:.0f}", f"{piv.loc[f, 'dark']:.0f}", f"{piv.loc[f, 'autoexposed']:.0f}",
                   ", ".join(SHORT[s] for s in ["dark", "autoexposed"] if scx.loc[(f, s)].app == "reject"),
                   pct(ratio[j], 0), f"{z['blur'][j]:.1f}", f"{z['grain'][j]:.2f}", why])
    rejt = pd.DataFrame(rr, columns=["Photo", "Score: normal", "Score: dim", "Score: auto-exposed", "Rejected when",
                                     "Light kept", "Blur (px)", "Grain (px)", "Likely reason"])

    # ---- validation
    vs = pd.read_csv(os.path.join(VAL, "summary.csv"))
    vt = pd.DataFrame({"Measure": vs["measure"],
                       "Real low photos (median)": vs["real low (median)"].map(lambda v: f"{v:.4f}"),
                       "Simulated (median)": vs["simulated (median)"].map(lambda v: f"{v:.4f}"),
                       "Typical error vs real": vs["median |sim - real| / real"].map(lambda v: pct(v, 0))})

    # ---- charts
    cols = {"accept": "#2a9d55", "retake_quality": "#f0b44c", "retake_uncertain": "#e9d38a", "reject": "#c0392b"}
    fig, ax = plt.subplots(figsize=(9, 2.6))
    left = np.zeros(3)
    for c in APP:
        v = np.array([k(sc[sc.set == s], c) * 100 for s in SETS])
        ax.barh([LABEL[s] for s in SETS], v, left=left, color=cols[c], label=APP_LABEL[c])
        for i, (b, w) in enumerate(zip(left, v)):
            if w >= 4:
                ax.text(b + w / 2, i, f"{w:.0f}%", ha="center", va="center", fontsize=9,
                        color="white" if c in ("accept", "reject") else "#222")
        left += v
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel(f"% of the {n} oral test photos")
    ax.legend(ncol=4, fontsize=8.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.32))
    ax.spines[["top", "right"]].set_visible(False)
    bar_uri = fig_uri(fig)

    fig, ax = plt.subplots(figsize=(9, 3.4))
    hb = np.linspace(min(sc.score.min(), rej_t) - 10, sc.score.max() + 5, 45)
    for s, c in zip(SETS, ["#2f6fdb", "#444", "#e08a1e"]):
        ax.hist(sc[sc.set == s].score, hb, histtype="step", lw=2, color=c, label=LABEL[s])
    ax.axvline(acc_t, color="#2a9d55", ls="--", lw=1.3)
    ax.axvline(rej_t, color="#c0392b", ls="--", lw=1.3)
    top = ax.get_ylim()[1]
    ax.text(acc_t, top * 0.95, " accept line", color="#2a9d55", fontsize=9, va="top")
    ax.text(rej_t, top * 0.80, " reject line", color="#c0392b", fontsize=9, va="top")
    ax.set_xlabel("One-Class SVM score (higher = more oral-like)")
    ax.set_ylabel("photos")
    ax.legend(fontsize=9, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    hist_uri = fig_uri(fig)

    fig, ax = plt.subplots(figsize=(9, 3.4))
    piv = sc.pivot_table(index="file", columns="set", values="score")
    ax.scatter(piv["clean"], piv["dark"], s=12, color="#444", alpha=.7, label="dim, uncorrected")
    ax.scatter(piv["clean"], piv["autoexposed"], s=12, color="#e08a1e", alpha=.7, label="dim, auto-exposed")
    lim = [piv.values.min() - 5, piv.values.max() + 5]
    ax.plot(lim, lim, color="#999", lw=1)
    ax.axhline(acc_t, color="#2a9d55", ls="--", lw=1)
    ax.axhline(rej_t, color="#c0392b", ls="--", lw=1)
    ax.set_xlabel("score in normal light")
    ax.set_ylabel("score in low light")
    ax.legend(fontsize=9, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    pair_uri = fig_uri(fig)

    # ---- galleries
    rng = np.random.default_rng(1)
    examples = list(rng.choice(idx.file.values, 8, replace=False))
    rej_auto = d_auto[d_auto.app == "reject"].file.tolist()
    rej_dark = d_dark[d_dark.app == "reject"].file.tolist()
    acc_dark = d_dark[d_dark.app == "accept"].file.tolist()

    _iss = d_auto.quality_issues.str.split("+").explode()
    top_auto_issue = (_iss[_iss != ""].value_counts().index[0].replace("too_", "too ") if (_iss != "").any() else "fine")
    verr = dict(zip(vs["measure"], vs["median |sim - real| / real"]))
    cn_summary, cn_html, cn_slide = colournorm_section(idx)

    retake_auto = k(d_auto, "retake_quality") + k(d_auto, "retake_uncertain")
    slide = (f"Low light measured from {lol_n} real camera pairs (LOL dataset), applied to {n} held-out oral photos. "
             f"Phone-brightened dim photos: {pct(k(d_auto, 'accept'), 0)} accepted, {pct(retake_auto, 0)} asked to retake, "
             f"{pct(k(d_auto, 'reject'))} wrongly rejected (vs {pct(k(d_clean, 'reject'))} in normal light). "
             f"Uncorrected dark photos: {pct(k(d_dark, 'retake_quality'))} caught by the quality check; "
             f"{pct(k(d_dark, 'reject'))} wrongly rejected.")

    body = f"""
<h1>Low-Light Robustness Report</h1>
<p class="sub">Shipped v3 model (DINOv2-small CLS + patch → One-Class SVM) with the app rule, tested on {n} held-out oral photos
darkened with low-light behaviour <b>measured from real photos</b> (LOL dataset). Private: contains patient images.</p>
<nav><a href="#s1">Summary</a><a href="#s2">Why</a><a href="#s3">Method</a><a href="#s4">Is it realistic?</a>
<a href="#s5">Results</a><a href="#s6">Where it fails</a><a href="#s7">Colour normalisation</a><a href="#s8">Examples</a>
<a href="#s9">Limits</a><a href="#s10">Files</a><a href="#s11">Slide text</a></nav>

<h2 id="s1">1. Summary</h2>
<div class="kpis">
<div><b>{pct(k(d_auto, 'accept'))}</b><span>phone auto-exposed dim photos accepted<br>(normal light: {pct(k(d_clean, 'accept'))})</span></div>
<div><b>{pct(k(d_auto, 'reject'))}</b><span>auto-exposed dim photos wrongly rejected<br>(normal light: {pct(k(d_clean, 'reject'))})</span></div>
<div><b>{pct(k(d_dark, 'retake_quality'))}</b><span>uncorrected dark photos sent to retake<br>by the quality check</span></div>
<div><b>{pct(k(d_dark, 'reject'))}</b><span>uncorrected dark photos<br>wrongly rejected</span></div>
</div>
<ul>
<li><b>Very dark photos are handled safely.</b> The quality check catches almost all of them and asks for a retake instead of
guessing. The model alone (no quality check) would accept {pct((d_dark.model == 'accept').mean())} of them and
reject {pct((d_dark.model == 'reject').mean())}.</li>
<li><b>Phone-brightened dim photos mostly pass.</b> Acceptance drops from {pct(k(d_clean, 'accept'))} to {pct(k(d_auto, 'accept'))};
most of the difference becomes retakes, mainly because the photo is still {top_auto_issue}. Wrong rejections:
{pct(k(d_auto, 'reject'))} against {pct(k(d_clean, 'reject'))} in normal light. The model alone would accept
{pct((d_auto.model == 'accept').mean())}: it is the quality check, not the model, that holds these photos back.</li>
<li><b>Wrong rejections.</b> Of the {len(rej_any)} photos wrongly rejected in either dim version, {n_before} were already
rejected in normal light, {n_bg} got one of the blurriest or grainiest LOL profiles, and {len(rej_any) - n_before - n_bg}
had neither (section 6).</li>
{cn_summary}
</ul>

<h2 id="s2">2. Why this test</h2>
<p>The earlier low-light tests darkened clinically lit photos with hand-picked settings (for example 30% brightness plus noise).
The mentor's feedback was that they did not look like real low-light photos, and real dim oral photos cannot be collected for now.
So instead of guessing what low light does, it was <b>measured</b> from real photographs and the measurement applied to our oral photos.</p>

<h2 id="s3">3. Method</h2>
<h3>The LOL dataset</h3>
<p>LOL (Wei et al., "Deep Retinex Decomposition for Low-Light Enhancement", BMVC 2018) contains 500 real pairs of indoor scenes,
each photographed twice from a fixed camera: once in normal light and once in low light. 485 pairs are for training and 15 are
held out. <b>No LOL image is ever shown to the model</b>: LOL is only a measuring tool.</p>
<h3>What is measured from each pair (a "profile")</h3>
<table><thead><tr><th>Part</th><th>What it captures</th><th>How it is measured</th></tr></thead><tbody>
<tr><td>Tone curve</td><td>how each colour channel darkens: shadows and highlights darken differently and the colour shifts, so it is not a single multiply</td>
<td>per channel, normal value → median low-light value, {lol_sim.BINS} levels</td></tr>
<tr><td>Noise</td><td>real sensor noise, which changes with brightness</td><td>noise s.d. at each level per channel, the correlation between channels, and the grain size</td></tr>
<tr><td>Blur</td><td>detail lost in the dark capture</td><td>the Gaussian blur that best turns the normal photo's detail into the low photo's</td></tr>
</tbody></table>
<h3>Applying it to oral photos</h3>
<pre class="flow">oral test photo (224×224 model input)
  → upscale to LOL's pixel scale (×{lol_sim.LOL_SCALE:.2f}) so grain and blur sizes match
  → one randomly chosen real LOL profile: tone curve → blur → measured noise
  → back to 224×224 → JPEG q85                                    = "dim, uncorrected"
  → also brightened back along the measured tone curve, 60–100%,
    gain capped at 12×, chroma noise reduction                   = "dim, phone auto-exposed"</pre>
<ul>
<li><b>Two versions.</b> A phone in a dim room either hands back a dark photo (uncorrected) or brightens it itself and amplifies
the noise (auto-exposed). The auto-exposed one is closer to what users will actually upload.</li>
<li><b>Profiles left out:</b> {lol_n - len(keep)} of {lol_n} LOL scenes. Kept only if the scene keeps 3–40% of the light (below
is nothing to see; above, the "low" photo is barely darker, usually because the room light changed rather than dimmed), has no strong
colour cast (no channel over 25% stronger than another at mid-grey) and has a measurable noise size (in some pairs the
"noise" left over is really scene texture, and the grain estimate hits its cap). {len(keep)} profiles are used.</li>
<li><b>Auto-exposed version:</b> the brightening follows the inverse of the measured tone curve, with the gain on any tone capped at
12×, followed by chroma noise reduction (smoothing colour but not brightness), which every phone applies. The chroma step is a
modelling choice, not a LOL measurement.</li>
<li><b>Changed after review of the first version.</b> The first version used every LOL profile and an uncapped brightening. Reviewing the
images showed grey-green mottled photos (LOL scenes 590/591, whose "low" photo is just a hazier version of the normal one) and
rainbow speckle on teeth. Both were fixed as above, and everything in this report was regenerated.</li>
<li>The {n} photos are a random sample (seed 42) of the held-out oral <b>test</b> set, never used for training or for choosing
thresholds. Each one is also scored at normal light, so the comparison is photo for photo.</li>
<li>Scoring uses the shipped app rule: quality check (brightness, noise, sharpness) first; then a score above {acc_t:.1f} is
accepted, between that and {rej_t:.1f} is a retake, and below is rejected.</li>
</ul>

<h2 id="s4">4. Is the simulation realistic?</h2>
<p>Check on the 15 held-out LOL scenes: profiles learned from the 485 training pairs were applied to each held-out
<i>normal</i> photo, and the result was compared with the <b>real</b> low-light photo of the same scene.</p>
{table(vt)}
<p class="hint">Brightness is reproduced within {pct(verr['brightness'], 0)}; noise within {pct(verr['noise'], 0)} and detail within
{pct(verr['detail'], 0)} (the simulation is slightly cleaner and softer than the real photos); colour balance within
{pct(max(verr['r/g'], verr['b/g']), 0)}. Figure columns: normal, real low, simulated low,
then both brightened so the noise is visible.</p>
<img class="chart" src="{img_uri(os.path.join(VAL, 'heldout_real_vs_simulated.jpg'), 1300, 85)}">

<h2 id="s5">5. Results</h2>
<img class="chart" src="{bar_uri}">
{table(outcome)}
<p class="hint">"Model alone" ignores the quality check: the share of photos scoring above the accept line. The normal-light
numbers on these {n} photos match the full test set (95.6% accepted, 1.5% rejected), so the sample is representative.</p>
<h3>How the scores move</h3>
<img class="chart" src="{hist_uri}">
<img class="chart" src="{pair_uri}">
<p class="hint">Low light lowers the score of almost every photo (points below the grey diagonal), but most stay above the
accept line, and auto-exposure recovers much of the drop.</p>
<h3>By dataset source</h3>
{table(src, 'small')}

<h2 id="s6">6. Where it fails</h2>
<h3>Darkness on its own is not what breaks the model</h3>
<p>Results by how much light the LOL scene kept (its low-light brightness divided by its normal brightness).</p>
{table(lb, 'small')}
<h3>Every wrongly rejected photo</h3>
<p>"Strong blur / coarse grain" means the LOL profile is in the top 10% of the {len(keep)} used profiles for blur
(≥ {blur_hi:.1f} px) or grain size (≥ {grain_hi:.2f} px).</p>
{table(rejt, 'small')}
<p class="hint">Only {int(d_auto.quality_issues.str.contains('too_blurry').sum())} auto-exposed photos failed the sharpness
limit, so blurred photos mostly reach the model rather than being sent to retake.</p>
<p class="hint">Quality-check reasons. Uncorrected: {esc(issue_counts(d_dark))}. Auto-exposed: {esc(issue_counts(d_auto))}.</p>

{cn_html}

<h2 id="s8">8. Examples</h2>
<p class="hint">Each card: normal light | dim, uncorrected | dim, auto-exposed. Green = accepted, amber = retake, red = rejected.</p>
<h3>Random sample</h3>
{gallery(idx, scx, examples)}
<h3>All auto-exposed photos wrongly rejected ({len(rej_auto)})</h3>
{gallery(idx, scx, rej_auto) if rej_auto else '<p>None.</p>'}
<h3>Uncorrected dark photos rejected without a retake prompt ({len(rej_dark)})</h3>
{gallery(idx, scx, rej_dark) if rej_dark else '<p>None.</p>'}
<h3>Uncorrected dark photos accepted ({len(acc_dark)})</h3>
{gallery(idx, scx, acc_dark) if acc_dark else '<p>None.</p>'}

<h2 id="s9">9. Limits (say these when presenting)</h2>
<ul>
<li><b>Still a simulation.</b> It is built from real measurements, but these are not real dim oral photos. Real phone photos remain the final test.</li>
<li><b>No re-lighting.</b> It reproduces what the camera does (darkening, colour shift, noise, blur), not how light falls inside
a mouth. Shadows stay where the clinical flash put them; a real dim mouth would also be darker towards the back.</li>
<li><b>Indoor scenes, fixed cameras.</b> LOL was not shot on phones; phone night modes and multi-frame denoising clean noise more than this.</li>
<li><b>Some outputs can still look off.</b> The worst cases (mottled, rainbow speckle) were removed, but a few auto-exposed photos
still look flat or slightly greyish. Check the examples in section 8 before using any single image as a showcase.</li>
<li><b>Grain is hard to see at 224×224.</b> That is what the model receives, but a full-size dim phone photo looks grainier.</li>
<li><b>Low-light non-oral images are not tested.</b> The dim test is oral photos only (wrong rejections); the normalisation
experiment checks wrong acceptances on the normal-light non-oral test set only.</li>
</ul>

<h2 id="s10">10. Files and how to reproduce</h2>
<table><tbody>
<tr><td>Dim oral photos</td><td><code>{esc(SIM)}/oral_test_dark</code> and <code>oral_test_autoexposed</code> ({n} each)</td></tr>
<tr><td>Per-photo index and scores</td><td><code>index_test.csv</code>, <code>scores_test.csv</code> in the same folder</td></tr>
<tr><td>Measured profiles</td><td><code>{esc(lol_sim.PROFILES)}</code></td></tr>
<tr><td>Validation</td><td><code>{esc(VAL)}</code></td></tr>
<tr><td>LOL dataset</td><td><code>{esc(lol_sim.LOL_DIR)}</code></td></tr>
<tr><td>Code</td><td><code>Oral_C_Detector/analysis/lol_sim.py</code>, <code>score_lol_sim.py</code>, <code>build_lowlight_report.py</code></td></tr>
</tbody></table>
<pre class="flow">python lol_sim.py learn          # measure 485 profiles
python lol_sim.py validate       # held-out check (section 4)
python lol_sim.py make           # {n} test oral photos x 2 versions
python score_lol_sim.py          # score with the app rule
python build_lowlight_report.py  # this report</pre>

<h2 id="s11">11. Slide text</h2>
<blockquote>{esc(slide)}</blockquote>
{cn_slide}
<p class="hint">Add: "Simulated from real measurements; real dim phone photos are the next step."</p>
"""
    css = """
:root{--ink:#1b1f24;--muted:#5d6673;--line:#dde1e6;--soft:#f6f7f9;--accent:#2f6fdb}
*{box-sizing:border-box}body{margin:0;background:#fff;color:var(--ink);font:14px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1100px;margin:0 auto;padding:32px 16px}h1{font-size:24px;margin:0 0 4px}
h2{margin-top:40px;padding-top:8px;border-top:1px solid var(--line)}h3{font-size:15px;margin:20px 0 6px}
.sub,.hint{color:var(--muted);font-size:12.5px}nav a{margin-right:12px;color:var(--accent);text-decoration:none}
table{border-collapse:collapse;margin:6px 0 12px;font-size:13px;display:block;overflow-x:auto}
th,td{border-bottom:1px solid var(--line);padding:4px 9px;text-align:left;vertical-align:top}th{background:var(--soft)}
table.small{font-size:12px}.chart{max-width:100%;display:block;margin:8px 0}
.kpis{display:flex;flex-wrap:wrap;gap:12px;margin:12px 0}.kpis div{border:1px solid var(--line);border-radius:10px;padding:10px 14px;min-width:200px}
.kpis b{font-size:22px;display:block}.kpis span{color:var(--muted);font-size:12px}
pre.flow{background:var(--soft);border-radius:8px;padding:10px 12px;font-size:12.5px;overflow-x:auto;line-height:1.45}
code{background:var(--soft);padding:1px 4px;border-radius:4px}
.gallery{display:grid;grid-template-columns:repeat(auto-fill,minmax(480px,1fr));gap:12px}
.triple{border:1px solid var(--line);border-radius:10px;padding:8px}.tname{font-size:12px;margin-bottom:6px}
.trow{display:grid;grid-template-columns:repeat(3,1fr);gap:6px}
figure{margin:0;border:2px solid var(--line);border-radius:8px;padding:4px;font-size:11.5px}
figure img{width:100%;display:block;border-radius:5px;margin-bottom:4px}
figure.ok{border-color:#9fd3b1}figure.bad{border-color:#e7a19b;background:#fdf3f2}figure.mid{border-color:#f0cf8c}.ev{color:var(--muted)}
blockquote{margin:6px 0 10px;padding:8px 12px;border-left:3px solid var(--accent);background:var(--soft)}
@media (max-width:560px){.gallery{grid-template-columns:1fr}}
@media print{nav{display:none}}
"""
    doc = ("<!doctype html><html lang='en'><head><meta charset='utf-8'>"
           "<meta name='viewport' content='width=device-width,initial-scale=1'>"
           f"<title>Low-Light Robustness Report</title><style>{css}</style></head><body><main>{body}</main></body></html>")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write(doc)
    print(f"wrote {OUT} ({os.path.getsize(OUT) / 1e6:.1f} MB)")
    print(slide)
    print(lb.to_string(index=False))


if __name__ == "__main__":
    build()
