"""
Comparison and integration report: Sankirthan's ConvNeXt-Tiny + logistic
regression vs our DINOv2 + One-Class SVM (v3), and the "both must agree"
combination.

    python build_comparison_report.py            (reuses cached results)
    python build_comparison_report.py --recompute

Output: v2_work/failure_report/comparison_report.html (+ CSVs in
convnext_vs_ocsvm/). Contains dataset images: keep it private.
"""

import argparse
import base64
import html
import io
import json
import os
import re
import time

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import compare_convnext_lr as C
import model_card
from common import GENERATED_DIR, REPORT_DIR, WORK, no_power_throttling
from extract_v3 import v3

OUT = os.path.join(REPORT_DIR, "convnext_vs_ocsvm")
SCRIPT_MD = os.path.join(WORK, "..", "Oral_Gatekeeper_Presentation_v3.md")
FAR = 0.02


# ---------------------------------------------------------------------------
# computation
# ---------------------------------------------------------------------------

def compute():
    m = pd.read_csv(os.path.join(WORK, "manifest.csv"))
    Xc = np.load(os.path.join(WORK, "experiments", "features_convnext_tiny.npy")).astype(np.float64)
    Xd = np.hstack([np.load(v3("manifest_cls.npy")), np.load(v3("manifest_patch.npy"))]).astype(np.float64)
    XdA = np.hstack([np.load(v3("aug_cls.npy")), np.load(v3("aug_patch.npy"))]).astype(np.float64)
    n_aug = len(pd.read_csv(v3("aug_manifest.csv")))
    pos, neg = np.where(m["role"] == "train")[0], np.where(m["role"] == "cv")[0]
    test = np.where(m["role"] == "test")[0]
    g = m["group_id"].astype(str).values
    fold = np.full(len(m), -1)
    fold[np.r_[pos, neg]] = C.rp.assign_folds(np.r_[g[pos], g[neg]], 5, C.SEED)

    t0 = time.time()
    print("main fits ...", flush=True)
    lr, oof = C.fit_lr(Xc, pos, neg, fold)
    lrd, oofd = C.fit_lr(Xd, pos, neg, fold)
    oc, s_neg = C.fit_ocsvm(Xd, XdA, pos, neg, np.ones(n_aug, bool))
    thr = {"lr": float(np.quantile(oof, 1 - FAR)), "lrd": float(np.quantile(oofd, 1 - FAR)),
           "oc": float(np.quantile(s_neg, 1 - FAR))}
    scores = pd.DataFrame({"path": m.loc[test, "path"].values, "label": m.loc[test, "label"].values,
                           "tier": m.loc[test, "tier"].values, "source": m.loc[test, "source"].values,
                           "encoded": m.loc[test, "encoded"].values,
                           "lr": lr.decision_function(Xc[test]), "lrd": lrd.decision_function(Xd[test]),
                           "oc": oc(Xd[test])})
    # CV false acceptance of the combination (out-of-fold LR scores, OCSVM CV scores)
    cv_and_fa = float(((oof > thr["lr"]) & (s_neg > thr["oc"])).mean())

    print(f"leave-one-type-out ... ({time.time() - t0:.0f}s)", flush=True)
    y, tier = scores["label"].values, scores["tier"].values
    lo = []
    for label, tiers in C.LEAVE_OUT.items():
        keep = neg[~m.loc[neg, "tier"].isin(tiers).values]
        held = (y == 0) & np.isin(tier, tiers)
        l1, o1 = C.fit_lr(Xc, pos, keep, fold)
        l2, o2 = C.fit_lr(Xd, pos, keep, fold)
        sf, sk = C.fit_ocsvm(Xd, XdA, pos, keep, np.ones(n_aug, bool))
        a = {"ConvNeXt-Tiny + LR": l1.decision_function(Xc[test]) > np.quantile(o1, 1 - FAR),
             "DINOv2 + LR": l2.decision_function(Xd[test]) > np.quantile(o2, 1 - FAR),
             "DINOv2 + OCSVM (v3)": sf(Xd[test]) > np.quantile(sk, 1 - FAR)}
        a["Both must agree (ConvNeXt-LR AND OCSVM)"] = a["ConvNeXt-Tiny + LR"] & a["DINOv2 + OCSVM (v3)"]
        for name, acc in a.items():
            lo.append({"left out of training": label, "model": name, "unseen type accepted": acc[held].mean(),
                       "n unseen": int(held.sum()), "seen types accepted": acc[(y == 0) & ~held].mean(),
                       "oral recall": acc[y == 1].mean()})
    pd.DataFrame(lo).to_csv(os.path.join(OUT, "leave_one_type_out.csv"), index=False)

    print(f"generated images ... ({time.time() - t0:.0f}s)", flush=True)
    gen = generated_scores(lr, lrd, oc)
    gen.to_csv(os.path.join(OUT, "generated_scores.csv"), index=False)
    scores.to_csv(os.path.join(OUT, "test_scores.csv"), index=False)
    json.dump({"thresholds": thr, "cv_and_fa": cv_and_fa}, open(os.path.join(OUT, "meta.json"), "w"), indent=1)
    print(f"done in {time.time() - t0:.0f}s", flush=True)


def generated_scores(lr, lrd, oc):
    import torch
    from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny
    from common import backbone
    from predictor import shorter_side_center_crop

    lab = pd.read_csv(os.path.join(GENERATED_DIR, "labels.csv"))
    ims = []
    for f in lab["file"]:
        with Image.open(os.path.join(GENERATED_DIR, f)) as im:
            im = shorter_side_center_crop(ImageOps.exif_transpose(im).convert("RGB"), 256, 224)
            buf = io.BytesIO(); im.save(buf, "JPEG", quality=90); buf.seek(0)
            ims.append(Image.open(buf).convert("RGB"))
    mean = np.array([0.485, 0.456, 0.406], np.float32); std = np.array([0.229, 0.224, 0.225], np.float32)
    x = torch.from_numpy(np.stack([(np.asarray(i, np.float32) / 255 - mean) / std for i in ims]).transpose(0, 3, 1, 2).copy())
    cn = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
    cn.classifier[2] = torch.nn.Identity()
    cn.eval()
    d = backbone()
    with torch.inference_mode():
        gc = cn(x).numpy().astype(np.float64)
        h = d(pixel_values=x).last_hidden_state
    gd = np.hstack([h[:, 0].numpy(), h[:, 1:].mean(1).numpy()]).astype(np.float64)
    return lab.assign(lr=lr.decision_function(gc), lrd=lrd.decision_function(gd), oc=oc(gd))


# ---------------------------------------------------------------------------
# report helpers
# ---------------------------------------------------------------------------

def pct(v, d=1):
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{100 * v:.{d}f}%"


def esc(s):
    return html.escape(str(s))


def fig_uri(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def thumb(path, size=150):
    try:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((size, size))
            buf = io.BytesIO(); im.save(buf, "JPEG", quality=78)
            return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    except Exception:
        return ""


def table(df, fmt=None, cls=""):
    fmt = fmt or {}
    head = "".join(f"<th>{esc(c)}</th>" for c in df.columns)
    body = "".join("<tr>" + "".join(
        f"<td>{esc(fmt[c](r[c]) if c in fmt else r[c])}</td>" for c in df.columns) + "</tr>"
        for _, r in df.iterrows())
    return f"<table class='{cls}'><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def md_to_html(md):
    """Small Markdown renderer for the presentation script (headings, tables,
    lists, code blocks, quotes, bold, inline code)."""
    out, lines, i = [], md.splitlines(), 0

    def inline(t):
        t = esc(t)
        t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
        t = re.sub(r"(?<!\*)\*(?!\s)(.+?)(?<!\s)\*(?!\*)", r"<i>\1</i>", t)
        return re.sub(r"`(.+?)`", r"<code>\1</code>", t)

    while i < len(lines):
        ln = lines[i]
        if ln.startswith("```"):
            j = i + 1
            while j < len(lines) and not lines[j].startswith("```"):
                j += 1
            out.append("<pre class='flow'>" + esc("\n".join(lines[i + 1:j])) + "</pre>")
            i = j + 1
            continue
        if ln.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                    rows.append(cells)
                i += 1
            h, *b = rows
            out.append("<table class='small'><thead><tr>" + "".join(f"<th>{inline(c)}</th>" for c in h) +
                       "</tr></thead><tbody>" + "".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>" for r in b) +
                       "</tbody></table>")
            continue
        if ln.startswith(("- ", "* ")) or re.match(r"\d+\. ", ln):
            tag = "ol" if re.match(r"\d+\. ", ln) else "ul"
            items = []
            while i < len(lines) and (lines[i].startswith(("- ", "* ", "  ")) or re.match(r"\d+\. ", lines[i])):
                items.append(re.sub(r"^(\s*[-*]|\s*\d+\.)\s+", "", lines[i]))
                i += 1
            out.append(f"<{tag}>" + "".join(f"<li>{inline(t)}</li>" for t in items) + f"</{tag}>")
            continue
        if ln.startswith(">"):
            q = []
            while i < len(lines) and lines[i].startswith(">"):
                q.append(lines[i].lstrip("> "))
                i += 1
            out.append("<blockquote>" + inline(" ".join(q)) + "</blockquote>")
            continue
        mh = re.match(r"(#{1,4}) (.*)", ln)
        if mh:
            lvl = min(len(mh.group(1)) + 2, 5)
            out.append(f"<h{lvl}>{inline(mh.group(2))}</h{lvl}>")
        elif ln.strip() == "---":
            out.append("<hr>")
        elif ln.strip():
            out.append(f"<p>{inline(ln)}</p>")
        i += 1
    return "\n".join(out)


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------

def build():
    s = pd.read_csv(os.path.join(OUT, "test_scores.csv"))
    lo = pd.read_csv(os.path.join(OUT, "leave_one_type_out.csv"))
    gen = pd.read_csv(os.path.join(OUT, "generated_scores.csv"))
    meta = json.load(open(os.path.join(OUT, "meta.json")))
    t = meta["thresholds"]
    y = s["label"].values
    acc = {"ConvNeXt-Tiny + LR (Sankirthan's recipe)": s["lr"] > t["lr"],
           "DINOv2 + LR": s["lrd"] > t["lrd"],
           "DINOv2 + OCSVM (v3, ours)": s["oc"] > t["oc"]}
    acc["Both must agree (ConvNeXt-LR AND OCSVM)"] = acc["ConvNeXt-Tiny + LR (Sankirthan's recipe)"] & acc["DINOv2 + OCSVM (v3, ours)"]

    rows = []
    for name, a in acc.items():
        a = a.values
        r = {"model": name, "oral accepted (recall)": a[y == 1].mean(), "non-oral accepted": a[y == 0].mean(),
             "non-oral accepted (n)": int(a[y == 0].sum())}
        for tier in ["skin_face", "skin_body", "mouth_closed", "mouth_unclear"]:
            r[f"{tier.replace('_', ' ')}"] = a[(y == 0) & (s["tier"] == tier).values].mean()
        for src in ["smartom", "zaidpy"]:
            r[f"recall {src}"] = a[(y == 1) & (s["source"] == src).values].mean()
        rows.append(r)
    main = pd.DataFrame(rows)
    fmtp = {c: pct for c in main.columns if c not in ("model", "non-oral accepted (n)")}
    fmtp["non-oral accepted"] = lambda v: pct(v, 2)

    # Equal false acceptance (analysis only: thresholds read off the test set).
    and_fa = main.iloc[3]["non-oral accepted"]
    eq = []
    for name, col in [("ConvNeXt-Tiny + LR", "lr"), ("DINOv2 + OCSVM (v3)", "oc")]:
        tt = np.quantile(s.loc[y == 0, col], 1 - and_fa)
        eq.append({"model": name, "threshold moved so non-oral accepted =": pct(and_fa, 2),
                   "oral accepted": pct((s.loc[y == 1, col] > tt).mean())})
    eq.append({"model": "Both must agree", "threshold moved so non-oral accepted =": pct(and_fa, 2),
               "oral accepted": pct(main.iloc[3]["oral accepted (recall)"])})
    eq = pd.DataFrame(eq)

    # Curves (recall vs false acceptance on the test set) with the combination as a point.
    fig, ax = plt.subplots(figsize=(6.2, 4))
    for name, col, c in [("ConvNeXt-Tiny + LR", "lr", "#d08c2f"), ("DINOv2 + OCSVM (v3)", "oc", "#2f6fdb")]:
        sc = s[col].values
        ts = np.quantile(sc[y == 0], np.linspace(0.9, 1, 400))
        ax.plot([(sc[y == 0] > u).mean() * 100 for u in ts], [(sc[y == 1] > u).mean() * 100 for u in ts], label=name, color=c)
    a = main.iloc[3]
    ax.scatter([a["non-oral accepted"] * 100], [a["oral accepted (recall)"] * 100], color="#1f8a4c", zorder=5, s=60,
               label="Both must agree")
    ax.set_xlim(0, 4); ax.set_ylim(85, 100.5)
    ax.set_xlabel("non-oral accepted (%)"); ax.set_ylabel("oral accepted (%)")
    ax.legend(fontsize=8, loc="lower right"); ax.grid(alpha=.3); ax.spines[["top", "right"]].set_visible(False)
    curve = fig_uri(fig)

    # Do the two models make different mistakes?
    lr_a, oc_a = acc["ConvNeXt-Tiny + LR (Sankirthan's recipe)"].values, acc["DINOv2 + OCSVM (v3, ours)"].values
    n = y == 0
    overlap = pd.DataFrame([
        {"non-oral images accepted by": "ConvNeXt-LR only", "count": int((n & lr_a & ~oc_a).sum())},
        {"non-oral images accepted by": "OCSVM only", "count": int((n & oc_a & ~lr_a).sum())},
        {"non-oral images accepted by": "both (these get through the combination)", "count": int((n & lr_a & oc_a).sum())}])
    p = y == 1
    overlap_r = pd.DataFrame([
        {"oral photos rejected by": "ConvNeXt-LR only", "count": int((p & ~lr_a & oc_a).sum())},
        {"oral photos rejected by": "OCSVM only", "count": int((p & ~oc_a & lr_a).sum())},
        {"oral photos rejected by": "both", "count": int((p & ~lr_a & ~oc_a).sum())}])

    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    for lab, c, nm in [(0, "#c0504d", "non-oral"), (1, "#4f81bd", "oral")]:
        sel = y == lab
        ax.scatter(s.loc[sel, "lr"], s.loc[sel, "oc"], s=4, alpha=.35, color=c, label=nm)
    ax.axvline(t["lr"], color="k", ls="--", lw=.8); ax.axhline(t["oc"], color="k", ls="--", lw=.8)
    ax.set_xlabel("ConvNeXt-LR score (accept → right of dashed line)")
    ax.set_ylabel("OCSVM score (accept → above dashed line)")
    ax.set_ylim(max(s["oc"].min(), -900), s["oc"].max() + 20)
    ax.legend(fontsize=8, markerscale=3); ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Accepted by the combination: top-right only", fontsize=9)
    scatter = fig_uri(fig)

    # Leave-one-type-out chart and table.
    piv = lo.pivot(index="left out of training", columns="model", values="unseen type accepted")
    order = ["ConvNeXt-Tiny + LR", "DINOv2 + LR", "DINOv2 + OCSVM (v3)", "Both must agree (ConvNeXt-LR AND OCSVM)"]
    piv = piv[order]
    fig, ax = plt.subplots(figsize=(8, 3.3))
    w = 0.2
    cols = ["#d08c2f", "#9c7bd1", "#2f6fdb", "#1f8a4c"]
    for k, (mname, c) in enumerate(zip(order, cols)):
        ax.bar(np.arange(len(piv)) + (k - 1.5) * w, piv[mname] * 100, w, label=mname, color=c)
        for xx, v in zip(np.arange(len(piv)) + (k - 1.5) * w, piv[mname]):
            ax.text(xx, v * 100 + 1.5, f"{v * 100:.0f}", ha="center", fontsize=7)
    ax.set_xticks(np.arange(len(piv))); ax.set_xticklabels(piv.index, fontsize=9)
    ax.set_ylabel("% of the unseen type accepted"); ax.set_ylim(0, 108)
    ax.legend(fontsize=7, ncol=2); ax.spines[["top", "right"]].set_visible(False)
    lochart = fig_uri(fig)
    lo_show = lo.copy()

    # Generated images.
    gy = gen["label"].map({"oral": 1, "non_oral": 0}).values
    g_acc = {"ConvNeXt-LR": gen["lr"] > t["lr"], "OCSVM": gen["oc"] > t["oc"]}
    g_acc["Both"] = g_acc["ConvNeXt-LR"] & g_acc["OCSVM"]
    gtab = pd.DataFrame([{"model": k, "oral accepted": f"{int(v[gy == 1].sum())}/{int((gy == 1).sum())}",
                          "non-oral accepted": f"{int(v[gy == 0].sum())}/{int((gy == 0).sum())}"} for k, v in g_acc.items()])
    cards = []
    for i, r in gen.sort_values("label").iterrows():
        dec = " · ".join(f"{k}: {'✓' if g_acc[k][i] else '✗'}" for k in g_acc)
        ok = all(g_acc[k][i] == (r["label"] == "oral") for k in ["Both"])
        cards.append(f"<div class='gcard {'ok' if ok else 'bad'}'><img src='{thumb(os.path.join(GENERATED_DIR, r['file']), 180)}'>"
                     f"<div><b>{'oral' if r['label'] == 'oral' else 'non-oral'}</b> · {esc(r['note'] if isinstance(r['note'], str) else '')}"
                     f"<br><span class='ev'>{dec}</span></div></div>")

    m0 = main.set_index("model")
    lr_row, oc_row, both = m0.iloc[0], m0.iloc[2], m0.iloc[3]
    lom = lo.set_index(["left out of training", "model"])["unseen type accepted"]
    strict_path = os.path.join(OUT, "loto_lr_stricter.csv")
    strict = pd.read_csv(strict_path) if os.path.exists(strict_path) else None
    stricter_mouth = (strict[strict["unseen"].str.startswith("mouths") & strict["CV FA"].ne("2.00%")]["unseen accepted"].iloc[0]
                      if strict is not None else "–")
    script_html = md_to_html(open(SCRIPT_MD, encoding="utf-8").read()) if os.path.exists(SCRIPT_MD) else "<p>Script not found.</p>"

    body = f"""
<h1>ConvNeXt + logistic regression vs DINOv2 + One-Class SVM, and how to combine them</h1>
<p class="sub">Built {time.strftime('%Y-%m-%d %H:%M')}. Same images, same split, same threshold rule for every model.
Contains dataset images: do not publish.</p>
<nav><a href="#sum">Summary</a><a href="#why">Why</a><a href="#same">Same test</a><a href="#eq">Equal FA</a>
<a href="#overlap">Different mistakes</a><a href="#lo">Unseen types</a><a href="#gen">Generated</a>
<a href="#plan">Integration</a><a href="#model">Algorithms</a><a href="#script">Script</a></nav>

<h2 id="sum">Summary</h2>
<div class="kpis">
 <div><b>{pct(lr_row['oral accepted (recall)'])}</b><span>oral accepted<br>ConvNeXt-LR</span></div>
 <div><b>{pct(oc_row['oral accepted (recall)'])}</b><span>oral accepted<br>OCSVM (v3)</span></div>
 <div><b>{pct(both['non-oral accepted'], 2)}</b><span>non-oral accepted<br>both must agree</span></div>
 <div><b>{pct(lom[('mouths (closed / parted)', 'ConvNeXt-Tiny + LR')], 0)} vs {pct(lom[('mouths (closed / parted)', 'DINOv2 + OCSVM (v3)')], 0)}</b><span>unseen mouths accepted<br>ConvNeXt-LR vs OCSVM</span></div>
</div>
<ul>
<li><b>On the standard test, Sankirthan's recipe is better</b>: {pct(lr_row['oral accepted (recall)'])} of oral photos
accepted vs {pct(oc_row['oral accepted (recall)'])}, with similar false acceptance
({pct(lr_row['non-oral accepted'], 2)} vs {pct(oc_row['non-oral accepted'], 2)}). It is clearly better on face-skin lesions
({pct(lr_row['skin face'])} vs {pct(oc_row['skin face'])} let through).</li>
<li><b>On non-oral kinds it was not trained on, it fails.</b> With one kind removed from training it accepts
{pct(lom[('mouths (closed / parted)', 'ConvNeXt-Tiny + LR')], 0)} of unseen mouth crops,
{pct(lom[('skin lesions', 'ConvNeXt-Tiny + LR')], 0)} of unseen skin lesions and
{pct(lom[('other face regions', 'ConvNeXt-Tiny + LR')], 0)} of unseen face regions. The one-class model accepts
{pct(lom[('mouths (closed / parted)', 'DINOv2 + OCSVM (v3)')], 0)}, {pct(lom[('skin lesions', 'DINOv2 + OCSVM (v3)')], 0)}
and {pct(lom[('other face regions', 'DINOv2 + OCSVM (v3)')], 0)}. A gatekeeper will meet images nobody collected, so
this matters most.</li>
<li><b>The two make different mistakes, so combining them helps where it matters.</b> Accepting only when both
agree lets through {pct(both['non-oral accepted'], 2)} of non-oral images and keeps {pct(both['oral accepted (recall)'])}
of oral photos. Note: on <i>this</i> test set, where every non-oral kind was also in training, ConvNeXt-LR alone with a
stricter threshold does as well ({eq.iloc[0]['oral accepted']} at the same false acceptance). The case for combining is
unseen kinds: even made stricter, ConvNeXt-LR still accepts {stricter_mouth} of unseen mouth crops, against
{pct(lom[('mouths (closed / parted)', 'Both must agree (ConvNeXt-LR AND OCSVM)')], 1)} for the combination.</li>
</ul>

<h2 id="why">Why this comparison was needed</h2>
<p>The two notebooks reported their results against different non-oral images. Sankirthan's Stage 2 was validated
against the Kwentar blur dataset (street and room scenes), where it scores 100% specificity. Ours was tested against
face crops (closed and parted mouths, cheeks, nose, forehead, chin) and skin lesions. Those numbers cannot be compared.
Here both recipes are trained and tested on <b>the same images and split</b>, with <b>the same rule</b>: the threshold
lets 2% of the CV non-oral images through. For logistic regression the CV scores are out-of-fold, because it is trained
on those images. Features for both come from the same 224×224 centre-crop inputs.</p>

<h2 id="same">1. Same test set (995 oral, 2,730 non-oral)</h2>
{table(main, fmtp, cls='small')}
<p class="hint">Columns after the first three are the share of each non-oral type accepted, and the share of oral photos
accepted by source.</p>

<h2 id="eq">2. At equal false acceptance</h2>
<p>"Both must agree" is stricter than either model, so it has to be compared at the same false-acceptance rate. Here each
single model's threshold is moved until it accepts as many non-oral test images as the combination does. This is an
analysis on the test set, not a way of choosing settings.</p>
{table(eq)}
<img class="chart" src="{curve}">
<p><b>Reading this honestly:</b> on this test set ConvNeXt-LR alone, made stricter, keeps
{eq.iloc[0]['oral accepted']} of oral photos at the combination's false-acceptance rate, slightly more than the combination
({eq.iloc[2]['oral accepted']}). The One-Class SVM alone at that strictness keeps {eq.iloc[1]['oral accepted']}. So for the
non-oral kinds present in training, a strict ConvNeXt-LR is enough. The combination earns its place on kinds that were
<i>not</i> in training (next sections).</p>
<p class="hint">Curves: oral accepted vs non-oral accepted as each model's threshold moves. The green point is the
combination at its fixed thresholds. Its CV false acceptance (no test data) was {pct(meta['cv_and_fa'], 2)}.</p>

<h2 id="overlap">3. Do they make the same mistakes?</h2>
<div class="two"><div>{table(overlap)}</div><div>{table(overlap_r)}</div></div>
<img class="chart" src="{scatter}">
<p>Most non-oral images that one model accepts, the other rejects. That is why requiring both to agree removes most
false acceptances at a small cost in oral photos.</p>

<h2 id="lo">4. Non-oral kinds never seen in training</h2>
<p>One kind of non-oral image is removed from <i>everything the models learn from</i> (training, feature ranking and
threshold setting), then measured on the test set. This simulates the real situation: a photo of something nobody
thought to collect.</p>
<img class="chart" src="{lochart}">
{table(lo_show, {'unseen type accepted': pct, 'seen types accepted': lambda v: pct(v, 2), 'oral recall': pct}, cls='small')}
{('<h3>Does a stricter ConvNeXt-LR fix this?</h3><p>Only partly. Same leave-one-out runs, with the logistic-regression threshold set to let fewer CV non-oral images through:</p>' + table(strict)) if strict is not None else ''}
<p><b>Why.</b> Logistic regression learns a line between oral photos and <i>the non-oral kinds it was shown</i>.
Anything on the far side of that line from the training negatives counts as oral, including new kinds of non-oral
images. The One-Class SVM learns only the region where oral photos live, so anything outside it is rejected whether or
not it was seen before. Mouth crops show the effect most: they look like oral photos to a supervised model that never
saw them, but they fall outside the region of real intraoral photos.</p>

<h2 id="gen">5. Generated test images ({len(gen)})</h2>
{table(gtab)}
<div class="gallery">{''.join(cards)}</div>

<h2 id="plan">6. Integration plan</h2>
<pre class="flow">photo
 → Stage 1  quality: Sankirthan's ConvNeXt blur classifier (384 px) + our brightness / noise check
            fails → RETAKE (with the reason)
 → Stage 2  is it oral?  accept only if BOTH agree:
            ConvNeXt-Tiny + LR  (Sankirthan)   AND   DINOv2 + One-Class SVM v3  (Annika)
 → ORAL / RETAKE (unsure) / NOT ORAL      → web app + offline Android app</pre>
<table class="small"><tbody>
<tr><td><b>From Sankirthan</b></td><td>ConvNeXt blur classifier (CV AUC 0.995 at 384 px); ConvNeXt + LR relevance
classifier (best on face skin); Zenodo dataset (2,987 photos, 714 patients); file inventory, pHash grouping,
test-access marker, group-bootstrap confidence intervals, review widget</td></tr>
<tr><td><b>From Annika</b></td><td>One-Class SVM v3 (robust to unseen kinds and to lighting); hard non-oral images
(face crops, skin lesions); SMART-OM patient grouping; centre-crop preprocessing; 18-condition degradation tests;
failure analysis; web and Android apps</td></tr>
<tr><td><b>Before merging, in his notebook</b></td><td>(1) group Kwentar scenes by stripping the _F/_M/_S suffix (now
1,019 groups for 1,050 images, about 350 expected); (2) use only SMART-OM "Unannotated" (add regionannotation,
fullannotation, lesionannotation to EXCLUDE_DIRS); (3) SMART-OM patient IDs from filenames; (4) add the hard non-oral
images to his Stage 2; (5) start a new run folder and choose 224 vs 384 on validation before opening the test set</td></tr>
<tr><td><b>App cost</b></td><td>Two backbones on the phone: ConvNeXt-Tiny (28.6 M parameters, ~110 MB) + DINOv2-small (22.1 M,
90 MB). Worth testing first: his blur classifier on DINOv2 features, which would keep one backbone.</td></tr>
<tr><td><b>Then evaluate together</b></td><td>Zenodo held out as an unseen hospital source; both generated sets
(31 + 38); real phone photos; 18 degradations; group-bootstrap 95% CIs</td></tr>
</tbody></table>

{model_card.html('model', '7')}
{model_card.CONVNEXT_HTML}

<h2 id="script">8. Presentation script</h2>
<div class="script">{script_html}</div>
"""
    css = """
:root{--ink:#1b1f24;--muted:#5d6673;--line:#dde1e6;--soft:#f6f7f9;--accent:#2f6fdb}
*{box-sizing:border-box}body{margin:0;background:#fff;color:var(--ink);font:14px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1100px;margin:0 auto;padding:32px 16px}h1{font-size:24px;margin:0 0 4px}h2{margin-top:40px;padding-top:8px;border-top:1px solid var(--line)}
h3{font-size:15px;margin:20px 0 6px}.sub,.hint{color:var(--muted);font-size:12.5px}nav a{margin-right:12px;color:var(--accent);text-decoration:none}
table{border-collapse:collapse;margin:6px 0 12px;font-size:13px}th,td{border-bottom:1px solid var(--line);padding:4px 9px;text-align:left;vertical-align:top}
th{background:var(--soft)}table.small{font-size:12px}.chart{max-width:100%;display:block;margin:8px 0}
.kpis{display:flex;flex-wrap:wrap;gap:12px;margin:12px 0}.kpis div{border:1px solid var(--line);border-radius:10px;padding:10px 14px;min-width:170px}
.kpis b{font-size:22px;display:block}.kpis span{color:var(--muted);font-size:12px}.two{display:flex;gap:24px;flex-wrap:wrap}
pre.flow{background:var(--soft);border-radius:8px;padding:10px 12px;font-size:12.5px;overflow-x:auto;line-height:1.45}
code{background:var(--soft);padding:1px 4px;border-radius:4px}
.gallery{display:grid;grid-template-columns:repeat(auto-fill,minmax(200px,1fr));gap:10px}
.gcard{border:1px solid var(--line);border-radius:10px;padding:8px;font-size:12px}.gcard img{width:100%;border-radius:6px;display:block;margin-bottom:6px}
.gcard.ok{border-color:#9fd3b1}.gcard.bad{border-color:#e7a19b;background:#fdf3f2}.ev{color:var(--muted)}
.script{border:1px solid var(--line);border-radius:10px;padding:4px 18px}.script blockquote{margin:6px 0 10px;padding:6px 12px;border-left:3px solid var(--accent);background:var(--soft)}
@media print{nav{display:none}h2{page-break-before:auto}}
"""
    doc = (f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
           f"<title>ConvNeXt vs OCSVM Report</title><style>{css}</style></head><body><main>{body}</main></body></html>")
    path = os.path.join(REPORT_DIR, "comparison_report.html")
    open(path, "w", encoding="utf-8").write(doc)
    print(f"wrote {path} ({os.path.getsize(path) / 1e6:.1f} MB)")
    return main, eq, overlap, overlap_r, lo, gtab, meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--recompute", action="store_true")
    a = ap.parse_args()
    no_power_throttling()
    os.makedirs(OUT, exist_ok=True)
    if a.recompute or not os.path.exists(os.path.join(OUT, "test_scores.csv")):
        compute()
    main, eq, ov, ovr, lo, g, meta = build()
    pd.set_option("display.width", 250)
    print(main.round(4).to_string(index=False)); print(eq.to_string(index=False))
    print(ov.to_string(index=False)); print(ovr.to_string(index=False)); print(g.to_string(index=False)); print(meta)
