"""
Failure analysis + robustness report for the oral image classifier.

    python run_degradations.py     # once: features for the degraded test sets (~45 min)
    python build_report.py         # any time: rebuilds the report (~2-3 min)

Sections
  1. Headline numbers and threshold options
  2. False acceptances: every one, with image, reason and nearest neighbours
  3. False rejections: the same
  4. What separates failures from successes (image quality, context)
  5. Degradations: capture, exposure, uneven light, light colour
  6. Generated images: re-scored on every run, plus the same degradations

Generated images: every image in GENERATED_DIR (subfolders included) is
scored. Labels come from GENERATED_DIR/labels.csv (file,label,note, label =
oral / non_oral); a file in a folder whose name contains "non" is non_oral,
one in a folder containing "oral" is oral. New files are appended to
labels.csv with an empty label so you can fill it in.

Output: v2_work/failure_report/report.html plus CSVs. The report embeds
patient and face images - keep it out of the public repository.
"""

import base64
import glob
import html
import io
import json
import os
import time
import warnings

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter, ImageOps

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import (GENERATED_DIR, REPORT_DIR, ROBUST, WORK, backbone, embed,
                    load_bundle, no_power_throttling, scorer)
from degrade import DEGRADATIONS, GROUPS
from predictor import shorter_side_center_crop
import model_card

K_NN = 10
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".jfif")

REGION_REASON = {
    "NOSE": "Nose close-up. The nostril and the folds beside it make a dark opening framed "
            "by soft pink tissue, the same layout as a mouth.",
    "EAR": "Ear close-up. The ear canal and the folds of the outer ear look like a mouth "
           "opening surrounded by lips.",
    "FACE": "Pink or red lesion filling the frame. With no eyes, hair or other landmarks "
            "for context, its colour and texture are close to oral mucosa.",
}
BODY_REASON = ("Red, ulcerated lesion filling the frame; colour and moist texture are "
               "close to oral mucosa.")

CATEGORY_LABEL = {
    "face_context": "Mouth framed by the face (beard, chin, cheeks)",
    "extraoral": "Lesion outside the mouth or on closed lips (arguable label)",
    "low_resolution": "Very low resolution / blurry",
    "severe_lesion": "Advanced, necrotic or ulcerated tumour",
    "pigmented": "Dark pigmented tissue",
    "texture_closeup": "Texture-only close-up (no teeth or lips)",
    "label_boundary": "Teeth visible: label on the oral / non-oral boundary",
    "nose": "Nose close-up (nostril looks like a mouth opening)",
    "ear": "Ear close-up (ear canal looks like a mouth opening)",
    "face_skin": "Pink lesion filling the frame (face)",
    "body_skin": "Red ulcerated lesion (body)",
}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def thumb(im, size=150, quality=78):
    im = im.copy().convert("RGB")
    im.thumbnail((size, size))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def thumb_path(path, size=150):
    try:
        with Image.open(path) as im:
            return thumb(ImageOps.exif_transpose(im), size)
    except Exception:
        return ""


def fig_uri(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def pct(x, digits=1):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.{digits}f}%"


def esc(s):
    return html.escape(str(s))


def table(df, fmt=None, cls=""):
    fmt = fmt or {}
    head = "".join(f"<th>{esc(c)}</th>" for c in df.columns)
    rows = []
    for _, r in df.iterrows():
        cells = []
        for c in df.columns:
            v = r[c]
            f = fmt.get(c)
            txt = f(v) if f and not (isinstance(v, float) and np.isnan(v)) else ("–" if isinstance(v, float) and np.isnan(v) else v)
            cells.append(f"<td>{esc(txt) if not str(txt).startswith('<') else txt}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return f"<table class='{cls}'><thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table>"


def image_stats(encoded_path, original_path):
    with Image.open(encoded_path) as im:
        g = np.asarray(im.convert("L"), dtype=np.float32)
        hsv = np.asarray(im.convert("HSV"), dtype=np.float32) / 255
    lap = (-4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:])
    try:
        # Size from the header only; decoding multi-megapixel originals is slow.
        with Image.open(original_path) as o:
            w, h = o.size
            if o.getexif().get(0x0112, 1) in (5, 6, 7, 8):
                w, h = h, w
    except Exception:
        w = h = np.nan
    return {"sharpness": float(lap.var()), "brightness": float(g.mean() / 255),
            "saturation": float(hsv[..., 1].mean()), "orig_w": w, "orig_h": h,
            "short_side": float(min(w, h)),
            "crop_shows": float((224 / 256) ** 2 * min(w, h) / max(w, h))}


def percentile_of(value, ref):
    ref = np.asarray(ref)
    return float((ref < value).mean()) if len(ref) else np.nan


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------

def load():
    from sklearn.neighbors import NearestNeighbors

    b = load_bundle()
    score = scorer(b)
    thr = float(b["threshold"])
    m = pd.read_csv(os.path.join(WORK, "manifest.csv"))
    X = np.load(os.path.join(WORK, "features.npy"))
    m["score"] = score(X)
    m["pred"] = (m["score"] > thr).astype(int)

    skin = pd.read_csv(os.path.join(WORK, "skin.csv"))[["path", "region", "diagnostic"]]
    m = m.merge(skin, on="path", how="left")

    # Nearest neighbours in the space the SVM actually uses: the closest oral
    # training photos (what the SVM's boundary is built around) and, for
    # comparison, the closest non-oral CV images.
    Z = b["scaler"].transform(X)[:, b["feature_indices"]]
    test = np.where(m["role"] == "test")[0]
    pos_ref = np.where(m["role"] == "train")[0]
    neg_ref = np.where(m["role"] == "cv")[0]
    dp, ip = NearestNeighbors(n_neighbors=2).fit(Z[pos_ref]).kneighbors(Z[test])
    dn, jn = NearestNeighbors(n_neighbors=2).fit(Z[neg_ref]).kneighbors(Z[test])
    both = np.concatenate([pos_ref, neg_ref])
    _, ib = NearestNeighbors(n_neighbors=K_NN).fit(Z[both]).kneighbors(Z[test])
    m.loc[test, "d_oral"] = dp[:, 0]
    m.loc[test, "d_nonoral"] = dn[:, 0]
    m.loc[test, "nn_neg_frac"] = (m["label"].values[both[ib]] == 0).mean(1)
    m["nn_idx"] = None
    m.loc[test, "nn_idx"] = pd.Series([list(pos_ref[a]) + list(neg_ref[c]) for a, c in zip(ip, jn)], index=test)
    return b, score, thr, m, X


# ---------------------------------------------------------------------------
# sections
# ---------------------------------------------------------------------------

def section_headline(m, thr):
    t = m[m["role"] == "test"]
    pos, neg = t[t["label"] == 1], t[t["label"] == 0]
    cvn = m[m["role"] == "cv"]
    tv = pd.read_csv(os.path.join(WORK, "train_val_test.csv"))

    head = {
        "threshold": thr,
        "test_pos": len(pos), "test_neg": len(neg),
        "tp": int(pos["pred"].sum()), "fn": int((1 - pos["pred"]).sum()),
        "fp": int(neg["pred"].sum()), "tn": int((1 - neg["pred"]).sum()),
    }
    head["recall"] = head["tp"] / head["test_pos"]
    head["far"] = head["fp"] / head["test_neg"]
    head["precision"] = head["tp"] / max(head["tp"] + head["fp"], 1)
    head["accuracy"] = (head["tp"] + head["tn"]) / len(t)

    splits = tv[["split", "recall", "far", "note"]].rename(columns={"far": "false acceptance"})

    by_src = pos.groupby("source")["pred"].agg(["size", "sum", "mean"]).reset_index()
    by_src.columns = ["source", "oral photos", "accepted", "recall"]

    by_tier = neg.groupby("tier")["pred"].agg(["size", "sum", "mean"]).reset_index()
    by_tier.columns = ["non-oral type", "images", "accepted", "false acceptance"]
    by_tier["rejected"] = 1 - by_tier["false acceptance"]
    by_tier = by_tier.sort_values("false acceptance", ascending=False)

    sk = neg[neg["tier"].isin(["skin_face", "skin_body"])]
    by_region = sk.groupby(["tier", "region"])["pred"].agg(["size", "sum", "mean"]).reset_index()
    by_region.columns = ["tier", "body region", "images", "accepted", "false acceptance"]
    by_region = by_region.sort_values("false acceptance", ascending=False)

    rows = []
    for far in [0.02, 0.01, 0.005, 0.001]:
        t_ = float(np.quantile(cvn["score"], 1 - far))
        sf = neg["tier"] == "skin_face"
        rows.append({"CV false acceptance": far, "threshold": t_,
                     "test recall": (pos["score"] > t_).mean(),
                     "test false acceptance": (neg["score"] > t_).mean(),
                     "non-oral accepted": int((neg["score"] > t_).sum()),
                     "face-skin accepted": (neg.loc[sf, "score"] > t_).mean()})
    sweep = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(8, 3.2))
    bins = np.linspace(-7.2, 8, 90)
    ax.hist(neg["score"], bins=bins, alpha=.65, label=f"non-oral (n={len(neg)})", color="#c0504d")
    ax.hist(pos["score"], bins=bins, alpha=.65, label=f"oral (n={len(pos)})", color="#4f81bd")
    ax.axvline(thr, color="k", ls="--", lw=1)
    ax.text(thr + .1, ax.get_ylim()[1] * .9, f"threshold {thr:.2f}", fontsize=8)
    ax.set_yscale("log"); ax.set_xlabel("SVM score"); ax.set_ylabel("images (log)")
    ax.legend(fontsize=8); ax.spines[["top", "right"]].set_visible(False)
    hist = fig_uri(fig)

    f = lambda v: pct(v)
    out = f"""
<h2 id="s1">1. Headline numbers (held-out test set)</h2>
<div class="kpis">
 <div><b>{pct(head['recall'])}</b><span>oral photos accepted<br>{head['tp']} / {head['test_pos']}</span></div>
 <div><b>{pct(head['far'], 2)}</b><span>non-oral accepted<br>{head['fp']} / {head['test_neg']}</span></div>
 <div><b>{pct(head['precision'])}</b><span>precision</span></div>
 <div><b>{thr:.4f}</b><span>threshold<br>(2% of CV non-oral pass)</span></div>
</div>
<p>Confusion matrix: {head['tp']} true accepts, {head['fn']} false rejections, {head['fp']} false acceptances,
{head['tn']} true rejections. Accuracy {pct(head['accuracy'])}.</p>
<img class="chart" src="{hist}">
<div class="two">
<div><h3>Train / validation / test</h3>{table(splits, {'recall': f, 'false acceptance': lambda v: pct(v, 2)})}</div>
<div><h3>Recall by oral source</h3>{table(by_src, {'recall': f})}</div>
</div>
<h3>Rejection by non-oral type</h3>{table(by_tier, {'false acceptance': lambda v: pct(v, 1), 'rejected': f})}
<h3>Skin lesions by body region</h3>
<p>The face-skin weakness is almost entirely <b>nose and ear</b> photos.</p>
{table(by_region, {'false acceptance': f})}
<h3>Threshold options</h3>
<p>Each threshold is chosen on the CV non-oral images only, then checked on the test set.</p>
{table(sweep, {'CV false acceptance': lambda v: pct(v, 1), 'threshold': lambda v: f'{v:+.3f}',
               'test recall': f, 'test false acceptance': lambda v: pct(v, 2), 'face-skin accepted': f})}
"""
    return out, head, {"by_region": by_region, "by_tier": by_tier, "sweep": sweep, "by_src": by_src}


def failure_frame(m, thr, notes):
    t = m[m["role"] == "test"].copy()
    fa = t[(t["label"] == 0) & (t["pred"] == 1)].sort_values("score", ascending=False)
    fr = t[(t["label"] == 1) & (t["pred"] == 0)].sort_values("score")

    print(f"  image stats for {len(t)} test images ...", flush=True)
    stats = pd.DataFrame([image_stats(e, p) for e, p in zip(t["encoded"], t["path"])], index=t.index)
    t = t.join(stats)
    fa, fr = t.loc[fa.index], t.loc[fr.index]

    tp = t[(t["label"] == 1) & (t["pred"] == 1)]
    tn_skin = t[(t["label"] == 0) & (t["pred"] == 0) & (t["tier"] == "skin_face")]

    def auto_reason(r, kind):
        bits = []
        if kind == "fa":
            p = percentile_of(r["d_oral"], tn_skin["d_oral"])
            bits.append(f"Its nearest oral training photo is closer than for {pct(1 - p, 0)} of the face-skin "
                        f"images the model correctly rejected.")
            patients = fa.loc[fa["group_id"] == r["group_id"]]
            if len(patients) > 1:
                bits.append(f"Same patient as {len(patients) - 1} other false acceptance(s).")
        else:
            p = percentile_of(r["d_oral"], tp["d_oral"])
            bits.append(f"Farther from every oral training photo than {pct(p, 0)} of the accepted oral photos.")
            n_neg = int(round(r["nn_neg_frac"] * K_NN))
            if n_neg >= 3:
                nb = m.loc[r["nn_idx"]]
                bits.append(f"{n_neg} of its {K_NN} nearest images are non-oral.")
        if r["short_side"] < 300:
            bits.append(f"Original is only {int(r['orig_w'])}×{int(r['orig_h'])} px, so it is heavily upscaled.")
        if r["crop_shows"] < 0.55:
            bits.append(f"The centre crop shows only {pct(r['crop_shows'], 0)} of the original.")
        return " ".join(bits)

    def category(r, kind):
        if r["path"] in notes.index:
            return notes.loc[r["path"], "category"], notes.loc[r["path"], "note"]
        if kind == "fa":
            if r["tier"] == "skin_face":
                reg = str(r["region"])
                return {"NOSE": "nose", "EAR": "ear"}.get(reg, "face_skin"), REGION_REASON.get(reg, REGION_REASON["FACE"])
            if r["tier"] == "skin_body":
                return "body_skin", BODY_REASON
        return "other", ""

    for df, kind in [(fa, "fa"), (fr, "fr")]:
        cats = [category(r, kind) for _, r in df.iterrows()]
        df["category"] = [c for c, _ in cats]
        df["reason"] = [n for _, n in cats]
        df["evidence"] = [auto_reason(r, kind) for _, r in df.iterrows()]

    return t, fa, fr, tp, tn_skin


def cards(df, m, kind):
    out = []
    for i, (_, r) in enumerate(df.iterrows(), 1):
        nb = m.loc[r["nn_idx"]]
        near_pos = nb[nb["label"] == 1]
        near_neg = nb[nb["label"] == 0]
        nb_html = "".join(
            f"<figure><img src='{thumb_path(n.encoded, 90)}'><figcaption>{'oral' if n.label else esc(n.tier.replace('_', ' '))}</figcaption></figure>"
            for n in pd.concat([near_pos, near_neg]).itertuples())
        who = esc(r["source"]) if r["label"] == 1 else esc(r["tier"].replace("_", " "))
        meta = f"{who}"
        if isinstance(r.get("region"), str):
            meta += f" · {esc(r['region'].lower())} · {esc(r['diagnostic'])}"
        out.append(f"""
<div class="card">
 <div class="imgs">
  <figure><img src="{thumb_path(r['path'], 170)}"><figcaption>original {int(r['orig_w'])}×{int(r['orig_h'])}</figcaption></figure>
  <figure><img src="{thumb_path(r['encoded'], 170)}"><figcaption>model input</figcaption></figure>
 </div>
 <div class="info">
  <div class="top"><span class="n">{kind}{i}</span> <b>{meta}</b> <span class="score">score {r['score']:+.2f}</span></div>
  <div class="cat">{esc(CATEGORY_LABEL.get(r['category'], r['category']))}</div>
  <p>{esc(r['reason'])}</p>
  <p class="ev">{esc(r['evidence'])}</p>
  <div class="nbrs"><span>nearest in feature space:</span>{nb_html}</div>
 </div>
</div>""")
    return "".join(out)


def section_failures(t, fa, fr, tp, tn_skin, m, thr):
    f = lambda v: pct(v)
    fa_cat = fa.groupby("category").size().rename("count").reset_index()
    fa_cat["what it is"] = fa_cat["category"].map(CATEGORY_LABEL)
    fa_cat = fa_cat[["what it is", "count"]].sort_values("count", ascending=False)
    fr_cat = fr.groupby("category").size().rename("count").reset_index()
    fr_cat["what it is"] = fr_cat["category"].map(CATEGORY_LABEL)
    fr_cat = fr_cat[["what it is", "count"]].sort_values("count", ascending=False)

    n_pat = fa["group_id"].nunique()
    arguable = int((fr["category"] == "extraoral").sum())

    # What separates failures from successes.
    def med(df, c):
        return float(np.nanmedian(df[c])) if len(df) else np.nan
    comp = pd.DataFrame([
        {"measure": "sharpness (Laplacian variance)", "false rejections": med(fr, "sharpness"),
         "accepted oral": med(tp, "sharpness"), "false acceptances": med(fa, "sharpness"),
         "rejected face skin": med(tn_skin, "sharpness")},
        {"measure": "original short side (px)", "false rejections": med(fr, "short_side"),
         "accepted oral": med(tp, "short_side"), "false acceptances": med(fa, "short_side"),
         "rejected face skin": med(tn_skin, "short_side")},
        {"measure": "brightness (0-1)", "false rejections": med(fr, "brightness"),
         "accepted oral": med(tp, "brightness"), "false acceptances": med(fa, "brightness"),
         "rejected face skin": med(tn_skin, "brightness")},
        {"measure": "saturation (0-1)", "false rejections": med(fr, "saturation"),
         "accepted oral": med(tp, "saturation"), "false acceptances": med(fa, "saturation"),
         "rejected face skin": med(tn_skin, "saturation")},
        {"measure": "distance to nearest oral training photo", "false rejections": med(fr, "d_oral"),
         "accepted oral": med(tp, "d_oral"), "false acceptances": med(fa, "d_oral"),
         "rejected face skin": med(tn_skin, "d_oral")},
        {"measure": "distance to nearest non-oral CV image", "false rejections": med(fr, "d_nonoral"),
         "accepted oral": med(tp, "d_nonoral"), "false acceptances": med(fa, "d_nonoral"),
         "rejected face skin": med(tn_skin, "d_nonoral")},
    ])
    num = lambda v: f"{v:.3g}"

    pos_all = t[t["label"] == 1]
    lowres_pos = pos_all[pos_all["short_side"] < 300]
    hires_pos = pos_all[pos_all["short_side"] >= 300]
    fr_far = float((fr["d_oral"] > tp["d_oral"].quantile(0.95)).mean())
    fa_close = float((fa["d_oral"] < tn_skin["d_oral"].median()).mean())
    corr = float(np.corrcoef(t["score"], t["d_oral"])[0, 1])

    fig, axes = plt.subplots(1, 3, figsize=(13, 3))
    bins = np.linspace(min(t["d_oral"].min(), 5), t["d_oral"].quantile(.995), 40)
    ax = axes[0]
    ax.hist(tp["d_oral"], bins=bins, alpha=.7, density=True, label="accepted oral", color="#4f81bd")
    ax.hist(fr["d_oral"], bins=bins, alpha=.7, density=True, label="false rejections", color="#c0504d")
    ax.set_xlabel("distance to nearest oral training photo"); ax.set_title("oral photos", fontsize=9); ax.legend(fontsize=8)
    ax = axes[1]
    ax.hist(tn_skin["d_oral"], bins=bins, alpha=.7, density=True, label="rejected face skin", color="#9bbb59")
    ax.hist(fa["d_oral"], bins=bins, alpha=.7, density=True, label="false acceptances", color="#c0504d")
    ax.set_xlabel("distance to nearest oral training photo"); ax.set_title("non-oral images", fontsize=9); ax.legend(fontsize=8)
    ax = axes[2]
    ax.scatter(t["d_oral"], t["score"], s=3, c=np.where(t["label"] == 1, "#4f81bd", "#c0504d"), alpha=.4)
    ax.axhline(thr, color="k", ls="--", lw=.8)
    ax.set_xlabel("distance to nearest oral training photo"); ax.set_ylabel("SVM score")
    ax.set_title(f"score vs distance (r = {corr:.2f}); blue oral, red non-oral", fontsize=9)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    chart = fig_uri(fig)

    return f"""
<h2 id="s2">2. False acceptances: {len(fa)} non-oral images accepted</h2>
<p><b>Why:</b> {int(fa['category'].isin(['nose', 'ear']).sum())} of {len(fa)} are nose or ear close-ups from the
skin-lesion set. A nostril or ear canal is a dark opening framed by soft pink folds, the same layout as an open mouth,
and the lesions are often moist and red like oral mucosa. Measured in the model's own feature space, these images sit
unusually close to particular oral training photos: {pct(fa_close, 0)} of the false acceptances are closer to an oral
photo than the typical correctly rejected face-skin image. By body region, nose photos are accepted
{pct(float(t[(t['tier'] == 'skin_face') & (t['region'] == 'NOSE')]['pred'].mean()))} of the time and ear photos
{pct(float(t[(t['tier'] == 'skin_face') & (t['region'] == 'EAR')]['pred'].mean()))}, against
{pct(float(t[(t['tier'] == 'skin_face') & (t['region'] == 'FACE')]['pred'].mean()))} for the rest of the face.
They come from {n_pat} patients; PAD-UFES has several photos of some lesions, so the 56 are not all independent.
The remaining few are two labels on the oral / non-oral boundary (parted lips with teeth showing) and two very small,
blurry face crops.</p>
{table(fa_cat)}
<p class="hint">Each card: the original image, the 224×224 crop the model sees, the reason, the automatic evidence,
and the two nearest oral training photos and two nearest non-oral CV images in the model's feature space.</p>
{cards(fa, m, 'FA')}

<h2 id="s3">3. False rejections: {len(fr)} oral photos rejected</h2>
<p><b>Why:</b> they are unlike anything the model trained on. {pct(fr_far, 0)} of the false rejections are farther from
every oral training photo than 95% of the accepted oral photos are. {int((fr['source'] == 'zaidpy').sum())} of {len(fr)}
come from zaidpy (web-style photos), only {int((fr['source'] == 'smartom').sum())} from SMART-OM. The training oral
photos are mostly tight clinical close-ups (1,963 of 2,667 from SMART-OM), so the biggest group of failures is photos
where the <b>face frames the mouth</b>: beard, moustache, chin and cheeks fill much of the crop. Other causes are very
low resolution, advanced or pigmented lesions, and {arguable} images that arguably should not be labelled oral at all
(lesions outside the mouth, or on closed lips). The category for each image is my visual reading; the distance and
resolution figures are measured.</p>
{table(fr_cat)}
{cards(fr, m, 'FR')}

<h2 id="s4">4. What separates failures from successes</h2>
<p>The SVM score is almost a function of one thing: how close an image is to the nearest oral training photo (correlation
{corr:.2f}). False rejections are far from all of them; false acceptances are close to some. Image quality matters less
than expected: false rejections are not blurrier than accepted photos (median sharpness is higher, because they are
small web images that were sharpened or upscaled). Resolution does matter: {len(lowres_pos)} test oral photos have a
short side under 300 px, and {pct(float((lowres_pos['pred'] == 0).mean()))} of them are rejected, against
{pct(float((hires_pos['pred'] == 0).mean()))} of larger ones.</p>
<p class="hint">Medians. Distances are Euclidean in the standardised 256-feature space the SVM uses.</p>
{table(comp, {c: num for c in comp.columns if c != 'measure'})}
<img class="chart" src="{chart}">
""", {"fa_cat": fa_cat, "fr_cat": fr_cat}


def section_degradations(m, score, thr):
    t = m[m["role"] == "test"].reset_index(drop=True)
    y = t["label"].values
    from sklearn.metrics import roc_auc_score

    base = t["score"].values
    rows, scores = [], {"original": base}
    for name, (group, desc, _) in DEGRADATIONS.items():
        p = os.path.join(ROBUST, f"features_dinov2_small_{name}.npy")
        if not os.path.exists(p):
            continue
        s = score(np.load(p))
        scores[name] = s

    def metr(name, s):
        pred = s > thr
        d = {"condition": name,
             "group": "baseline" if name == "original" else DEGRADATIONS[name][0],
             "description": "Clean test images" if name == "original" else DEGRADATIONS[name][1],
             "recall": pred[y == 1].mean(), "false acceptance": pred[y == 0].mean(),
             "AUC": roc_auc_score(y, s)}
        for src in ["smartom", "zaidpy"]:
            d[f"recall {src}"] = pred[(y == 1) & (t["source"] == src).values].mean()
        for tier in ["skin_face", "mouth_closed", "mouth_unclear"]:
            d[f"FA {tier.replace('_', ' ')}"] = pred[(y == 0) & (t["tier"] == tier).values].mean()
        d["oral lost"] = int(((base > thr) & ~pred & (y == 1)).sum())
        d["non-oral gained"] = int((~(base > thr) & pred & (y == 0)).sum())
        return d

    for name, s in scores.items():
        rows.append(metr(name, s))
    df = pd.DataFrame(rows)
    missing = [n for n in DEGRADATIONS if n not in scores]

    # Chart: recall and FA per condition.
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.33 * len(df) + 1.2), sharey=True)
    order = df.index[::-1]
    colors = {"baseline": "#7f7f7f", "capture": "#4f81bd", "exposure": "#9bbb59", "uneven": "#f79646", "colour": "#8064a2"}
    for ax, col, lim, ref in [(axes[0], "recall", (0, 1), df.loc[0, "recall"]),
                              (axes[1], "false acceptance", None, 0.02)]:
        ax.barh(range(len(df)), df.loc[order, col], color=[colors[g] for g in df.loc[order, "group"]])
        ax.axvline(ref, color="k", ls="--", lw=.8)
        for yy, v in enumerate(df.loc[order, col]):
            ax.text(v, yy, f" {100 * v:.1f}%", va="center", fontsize=7)
        ax.set_title(col, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        if lim:
            ax.set_xlim(*lim)
    axes[1].set_xlim(0, max(0.05, df["false acceptance"].max() * 1.25))
    axes[0].set_yticks(range(len(df)))
    axes[0].set_yticklabels(df.loc[order, "condition"], fontsize=8)
    chart = fig_uri(fig)

    # Example strip: one oral, one skin-face image through every condition.
    ex = [t[t["label"] == 1]["encoded"].iloc[5], t[t["tier"] == "skin_face"]["encoded"].iloc[3],
          t[t["tier"] == "mouth_closed"]["encoded"].iloc[2]]
    ex_im = [Image.open(p).convert("RGB") for p in ex]
    strip = []
    for name in ["original"] + list(DEGRADATIONS):
        ims = ex_im if name == "original" else [DEGRADATIONS[name][2](im) for im in ex_im]
        strip.append(f"<div class='deg'><div class='lbl'>{esc(name)}</div>"
                     + "".join(f"<img src='{thumb(im, 96)}'>" for im in ims) + "</div>")

    f = lambda v: pct(v)
    fmt = {c: f for c in df.columns if c.startswith(("recall", "FA ", "false"))}
    fmt["AUC"] = lambda v: f"{v:.4f}"
    fmt["false acceptance"] = lambda v: pct(v, 2)

    worst = df.iloc[1:].sort_values("recall").head(3)
    worst_txt = ", ".join(f"{r.condition} ({pct(r.recall)})" for r in worst.itertuples())
    fa_max = df.iloc[1:]["false acceptance"].max() if len(df) > 1 else np.nan

    return f"""
<h2 id="s5">5. Degradations</h2>
<p>Every test image (995 oral, 2,730 non-oral) is degraded the same way, re-encoded as JPEG q60, and scored with the
<b>same threshold</b> (set on clean CV images). Degradations are applied to the 224×224 model input.
{'<b>Not computed yet: ' + esc(', '.join(missing)) + '</b> (run run_degradations.py).' if missing else ''}</p>
<p><b>Summary:</b> degraded non-oral images are not being let through. False acceptance stays at or below the clean
{pct(df.loc[0, 'false acceptance'], 2)} under every condition except {esc(', '.join(f"{r['condition']} ({pct(r['false acceptance'], 2)})" for _, r in df.iloc[1:][df.iloc[1:]['false acceptance'] > df.loc[0, 'false acceptance']].iterrows())) or 'none'};
most degradations make the model reject <i>more</i>. The cost is recall. The worst conditions are {worst_txt}.
Dim light is the biggest problem: at 30% brightness with sensor noise, recall falls to {pct(float(df.set_index('condition').loc['low_light', 'recall']) if 'low_light' in set(df['condition']) else np.nan)}.
"daylight_5500K" applies no colour change, only the extra JPEG q60 step every condition shares, so it shows the cost of that
re-encode alone.</p>
<img class="chart" src="{chart}">
<div class="scroll">{table(df, fmt, cls='small')}</div>
<p class="hint">"oral lost" = oral photos accepted when clean but rejected after degradation; "non-oral gained" = the
reverse for non-oral images.</p>
<h3>What each degradation looks like</h3>
<p class="hint">Each column: an oral photo, a face-skin lesion and a closed-mouth crop.</p>
<div class="degs">{''.join(strip)}</div>
""", df


def load_generated():
    files = sorted(p for p in glob.glob(os.path.join(GENERATED_DIR, "**", "*"), recursive=True)
                   if p.lower().endswith(IMAGE_EXTS))
    lab_path = os.path.join(GENERATED_DIR, "labels.csv")
    labels = pd.read_csv(lab_path, dtype=str).fillna("") if os.path.exists(lab_path) else pd.DataFrame(columns=["file", "label", "note"])
    known = set(labels["file"])
    new = []
    for p in files:
        rel = os.path.relpath(p, GENERATED_DIR).replace("\\", "/")
        if rel in known:
            continue
        folder = os.path.dirname(rel).lower()
        lab = "non_oral" if "non" in folder else ("oral" if "oral" in folder else "")
        new.append({"file": rel, "label": lab, "note": ""})
    if new:
        labels = pd.concat([labels, pd.DataFrame(new)], ignore_index=True)
        labels.to_csv(lab_path, index=False)
        print(f"  {len(new)} new generated images added to labels.csv", flush=True)
    labels = labels[labels["file"].isin([os.path.relpath(p, GENERATED_DIR).replace("\\", "/") for p in files])]
    return labels.reset_index(drop=True)


def section_generated(b, score, thr):
    labels = load_generated()
    if not len(labels):
        return "<h2 id='s6'>6. Generated images</h2><p>No images found.</p>", None
    cfg = b["config"]
    ims = []
    for f in labels["file"]:
        with Image.open(os.path.join(GENERATED_DIR, f)) as im:
            im = shorter_side_center_crop(ImageOps.exif_transpose(im).convert("RGB"), cfg["RESIZE_SHORT"], cfg["IMG_SIZE"])
            buf = io.BytesIO(); im.save(buf, "JPEG", quality=cfg["REENCODE_QUALITY"]); buf.seek(0)
            ims.append(Image.open(buf).convert("RGB"))
    model = backbone()
    labels["score"] = score(embed(model, ims))
    labels["accepted"] = labels["score"] > thr
    y = labels["label"].map({"oral": 1, "non_oral": 0})

    deg_rows = []
    for name in ["original"] + list(DEGRADATIONS):
        s = labels["score"].values if name == "original" else score(embed(model, [DEGRADATIONS[name][2](im) for im in ims]))
        acc = s > thr
        deg_rows.append({"condition": name,
                         "oral accepted": acc[y == 1].mean() if (y == 1).any() else np.nan,
                         "non-oral accepted": acc[y == 0].mean() if (y == 0).any() else np.nan})
        if name != "original":
            labels[f"acc_{name}"] = acc
    deg = pd.DataFrame(deg_rows)

    n_or, n_no, n_un = int((y == 1).sum()), int((y == 0).sum()), int(y.isna().sum())
    rec = labels.loc[y == 1, "accepted"].mean() if n_or else np.nan
    rej = 1 - labels.loc[y == 0, "accepted"].mean() if n_no else np.nan

    cards_html = []
    for _, r in labels.sort_values("score").iterrows():
        truth = {"oral": "oral", "non_oral": "non-oral"}.get(r["label"], "unlabelled")
        ok = (r["label"] == "oral") == r["accepted"] if r["label"] in ("oral", "non_oral") else None
        cls = "ok" if ok else ("bad" if ok is False else "")
        flips = [n for n in DEGRADATIONS if r[f"acc_{n}"] != r["accepted"]]
        note = r["note"] if isinstance(r["note"], str) else ""
        cards_html.append(f"""
<div class="gcard {cls}"><img src="{thumb_path(os.path.join(GENERATED_DIR, r['file']), 200)}">
<div><b>{'accepted' if r['accepted'] else 'rejected'}</b> · score {r['score']:+.2f}<br>label: {truth}
{('<br><span class="ev">' + esc(note) + '</span>') if note else ''}
<br><span class="ev">decision changes under: {esc(', '.join(flips)) if flips else 'none'}</span>
<br><span class="ev fname">{esc(r['file'])}</span></div></div>""")

    f = lambda v: pct(v)
    labels.drop(columns=[c for c in labels.columns if c.startswith("acc_")]).to_csv(
        os.path.join(REPORT_DIR, "generated_scores.csv"), index=False)
    return f"""
<h2 id="s6">6. Generated images ({len(labels)})</h2>
<p>From <code>{esc(GENERATED_DIR)}</code>, re-scored every time the report is built. Labels: {n_or} oral, {n_no} non-oral,
{n_un} unlabelled (fill in <code>labels.csv</code>).
Oral accepted: <b>{pct(rec)}</b>{f" ({int(labels.loc[y == 1, 'accepted'].sum())}/{n_or})" if n_or else ''}.
Non-oral rejected: <b>{pct(rej)}</b>{f" ({int((~labels.loc[y == 0, 'accepted']).sum())}/{n_no})" if n_no else ''}.</p>
<p class="hint">These are AI-generated and mostly clean, clinical-looking photos, so they are an easier test than real
phone photos. Report them separately from the test set.</p>
<h3>Same degradations applied to the generated images</h3>
{table(deg, {'oral accepted': f, 'non-oral accepted': f}, cls='small')}
<div class="gallery">{''.join(cards_html)}</div>
""", labels


def section_app_rule():
    """Items 1-2: quality check + accept / retake / reject, from calibrate_app.py."""
    path = os.path.join(REPORT_DIR, "app_decisions.csv")
    cfg_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "model", "app_config_v2.json")
    if not (os.path.exists(path) and os.path.exists(cfg_path)):
        return "<h2 id='s7'>7. App decision rule</h2><p>Run calibrate_app.py first.</p>"
    df = pd.read_csv(path)
    cfg = json.load(open(cfg_path))
    q = cfg["quality"]
    show = pd.DataFrame({
        "condition": df["condition"],
        "oral: accepted": df["oral accept"],
        "oral: retake (quality)": df["oral retake_quality"],
        "oral: retake (unsure)": df["oral retake_uncertain"],
        "oral: rejected": df["oral reject"],
        "non-oral accepted": df["non-oral accept"],
        "non-oral accepted, old rule": df["non-oral accepted (old rule)"],
        "oral accepted, old rule": df["oral accepted (old rule)"],
    })
    f = lambda v: pct(v)
    fmt = {c: f for c in show.columns if c != "condition"}
    fmt["non-oral accepted"] = lambda v: pct(v, 2)
    fmt["non-oral accepted, old rule"] = lambda v: pct(v, 2)
    c0 = df.iloc[0]
    return f"""
<h2 id="s7">7. App decision rule: quality check + accept / retake / reject (v2 model)</h2>
<p>The app now runs a photo-quality check first, then uses two thresholds instead of one:</p>
<ul>
<li><b>Retake, quality:</b> brightness (95th-percentile luminance) below {q['min_brightness']:.3f}, relative noise above
{q['max_noise']:.4f}, or sharpness below {q['min_sharpness']:.2f}. Each limit is the {cfg['quality_percentile']:g}th
percentile of the <i>training</i> oral photos, so a photo is sent back only when it is darker, grainier or blurrier
than about 99% of what the model learned from.</li>
<li><b>Oral:</b> score above {cfg['accept_threshold']:+.4f} (lets through {pct(cfg['accept_far_cv'])} of CV non-oral
images, down from 2%).</li>
<li><b>Retake, unsure:</b> score between {cfg['reject_threshold']:+.4f} and {cfg['accept_threshold']:+.4f}.</li>
<li><b>Not oral:</b> score at or below {cfg['reject_threshold']:+.4f} (the old threshold).</li>
</ul>
<p>On the clean test set: non-oral accepted <b>{pct(c0['non-oral accept'], 2)}</b> (was
{pct(c0['non-oral accepted (old rule)'], 2)}); oral photos {pct(c0['oral accept'])} accepted,
{pct(c0['oral retake_quality'] + c0['oral retake_uncertain'])} asked to retake, {pct(c0['oral reject'])} rejected.
Under the dark, low-light and night conditions the quality check turns wrong "not oral" answers into "retake"
requests. It is deliberately strict: half-brightness photos, which the classifier still handles, are also sent back.
The limits can be loosened with <code>calibrate_app.py --quality-pct</code>.</p>
<div class="scroll">{table(show, fmt, cls='small')}</div>
"""


def section_v3():
    """Items 6-7: lighting augmentation and CLS + patch features (experiments_v3.py)."""
    from extract_v3 import v3
    if not (os.path.exists(v3("cv_best.csv")) and os.path.exists(v3("test_results.csv"))):
        return "<h2 id='s8'>8. v3 experiments</h2><p>Run experiments_v3.py cv and test first.</p>"
    best = pd.read_csv(v3("cv_best.csv"))
    test = pd.read_csv(v3("test_results.csv"))
    names = {"A": "A: CLS, retuned", "B": "B: CLS + augmentation", "C": "C: CLS + patch",
             "D": "D: CLS + patch + augmentation"}
    f = lambda v: pct(v)
    cvt = best[["variant", "n_features", "nu", "gamma", "clean_recall", "deg_recall", "deg_fa",
                "recall_low_light", "recall_dark_0.25", "recall_night_2700K_dim", "recall_blur_r2"]].copy()
    cvt["variant"] = cvt["variant"].map(names)
    cvt.columns = ["variant", "features", "nu", "gamma", "CV clean recall", "CV degraded recall",
                   "CV degraded FA", "low light", "very dark", "night", "blur r2"]

    # v2 numbers under the same conditions, from the degradation section's CSV.
    v2 = pd.read_csv(os.path.join(REPORT_DIR, "degradations.csv")).set_index("condition")
    rec = test.pivot(index="condition", columns="variant", values="recall")
    fa = test.pivot(index="condition", columns="variant", values="false acceptance")
    order = [c for c in ["original"] + list(DEGRADATIONS) if c in rec.index]
    comp = pd.DataFrame({"condition": order,
                         "v2 recall": [v2.loc[c, "recall"] for c in order],
                         "D recall": [rec.loc[c, "D"] for c in order],
                         "C recall": [rec.loc[c, "C"] for c in order],
                         "v2 FA": [v2.loc[c, "false acceptance"] for c in order],
                         "D FA": [fa.loc[c, "D"] for c in order],
                         "C FA": [fa.loc[c, "C"] for c in order]})
    fmt = {c: f for c in comp.columns if "recall" in c}
    fmt.update({c: (lambda v: pct(v, 2)) for c in comp.columns if c.endswith("FA")})

    app = ""
    pth = os.path.join(REPORT_DIR, "app_decisions_bundle_D.csv")
    if os.path.exists(pth):
        a = pd.read_csv(pth)
        a2 = pd.read_csv(os.path.join(REPORT_DIR, "app_decisions.csv")) if os.path.exists(os.path.join(REPORT_DIR, "app_decisions.csv")) else None
        show = pd.DataFrame({"condition": a["condition"], "oral accepted": a["oral accept"],
                             "oral retake": a["oral retake_quality"] + a["oral retake_uncertain"],
                             "oral rejected": a["oral reject"], "non-oral accepted": a["non-oral accept"]})
        app = f"<h3>App rule (quality check + accept / retake / reject) with model D</h3>{table(show, {'oral accepted': f, 'oral retake': f, 'oral rejected': f, 'non-oral accepted': lambda v: pct(v, 2)}, cls='small')}"

    # Generated images through the shipped app (model D + decision rule).
    gen_html = ""
    try:
        from predictor import OralGatekeeper
        labels = load_generated()
        g = OralGatekeeper()
        dec = [g.predict(Image.open(os.path.join(GENERATED_DIR, fn)))["decision"] for fn in labels["file"]]
        labels["decision"] = dec
        tab = labels.groupby(["label", "decision"]).size().unstack(fill_value=0).reset_index()
        gen_html = f"<h3>Generated images through the app (model D)</h3>{table(tab)}"
    except Exception as e:
        gen_html = f"<p class='hint'>Generated images not scored with v3: {esc(e)}</p>"

    c0 = comp.iloc[0]
    return f"""
<h2 id="s8">8. v3: lighting augmentation and CLS + patch features</h2>
<p>Four variants compared under one protocol: the pipeline's grouped 5-fold split, threshold at 2% false acceptance on
each fold's clean CV non-oral images, and each configuration scored on clean validation images <i>and</i> on four degraded
copies of them (low light, very dark, night, blur r2). The winner was fixed on this CV data before the test set was
scored. Rule: best mean of clean and degraded recall, with clean recall within 0.5 points of variant A and degraded
false acceptance at or below 2%.</p>
<ul>
<li><b>CLS + patch</b> (item 7): the CLS token plus the mean of the 256 patch tokens, 768 numbers, as in DINOv2's own
linear-probe evaluation. It keeps more local texture.</li>
<li><b>Augmentation</b> (item 6): two copies of every training oral photo with random brightness 15–125%, colour
casts 2400–8000 K, uneven light, sensor noise and slight blur. The copies only enter the SVM fit, never the scaler,
feature ranking or threshold, and a copy always stays in its original's fold.</li>
</ul>
<h3>Cross-validation (training data only)</h3>
{table(cvt, {c: f for c in cvt.columns if c not in ('variant', 'features', 'nu', 'gamma')}, cls='small')}
<p><b>D (CLS + patch + augmentation) won</b> and is now the app's model. B broke both rules: augmenting the CLS token
alone cost clean recall and let degraded non-oral images through.</p>
<h3>Held-out test set: v2 vs D (shipped) vs C</h3>
<p>Clean: recall {pct(c0['v2 recall'])} → <b>{pct(c0['D recall'])}</b>, false acceptance {pct(c0['v2 FA'], 2)} →
<b>{pct(c0['D FA'], 2)}</b>. The large gains are in low light, very dark, night and heavy blur. The one regression is
uneven light: with a torch-style spotlight D alone accepts {pct(float(fa.loc['uneven_spotlight', 'D']), 2)} of non-oral images;
the app's stricter accept threshold brings that back under 2% (next table).</p>
<div class="scroll">{table(comp, fmt, cls='small')}</div>
{app}
{gen_html}
"""


CSS = """
:root{--ink:#1b1f24;--muted:#5d6673;--line:#dde1e6;--bg:#fff;--soft:#f6f7f9;--accent:#2f6fdb;--ok:#1f8a4c;--no:#b93a32}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1180px;margin:0 auto;padding:32px 16px}h1{font-size:26px;margin:0 0 4px}h2{margin-top:44px;padding-top:8px;border-top:1px solid var(--line)}
h3{margin:22px 0 8px;font-size:15px}.sub{color:var(--muted)}nav a{margin-right:14px;color:var(--accent);text-decoration:none}
table{border-collapse:collapse;margin:6px 0 12px;font-size:13px}th,td{border-bottom:1px solid var(--line);padding:4px 10px;text-align:left;vertical-align:top}
th{background:var(--soft);font-weight:600}table.small{font-size:12px}.scroll{overflow-x:auto}
.kpis{display:flex;flex-wrap:wrap;gap:12px;margin:12px 0}.kpis div{border:1px solid var(--line);border-radius:10px;padding:12px 16px;min-width:170px}
.kpis b{font-size:24px;display:block}.kpis span{color:var(--muted);font-size:12px}
.two{display:flex;flex-wrap:wrap;gap:28px}.chart{max-width:100%;display:block;margin:8px 0}
.card{display:flex;gap:14px;border:1px solid var(--line);border-radius:10px;padding:10px;margin:10px 0;flex-wrap:wrap}
.card .imgs{display:flex;gap:8px}figure{margin:0}figure img{display:block;border-radius:6px;background:var(--soft)}
figcaption{font-size:11px;color:var(--muted)}.info{flex:1;min-width:300px}.info p{margin:4px 0}
.top .n{background:var(--soft);border-radius:4px;padding:1px 6px;font-size:12px}.score{color:var(--muted);margin-left:8px}
.cat{color:var(--accent);font-weight:600;font-size:13px}.ev{color:var(--muted);font-size:12px}.hint{color:var(--muted);font-size:12px}
.nbrs{display:flex;gap:6px;align-items:flex-end;flex-wrap:wrap;margin-top:6px}.nbrs span{font-size:11px;color:var(--muted);width:100%}
.degs{display:flex;flex-wrap:wrap;gap:8px}.deg{border:1px solid var(--line);border-radius:8px;padding:4px}.deg img{display:block;margin:2px 0}
.deg .lbl{font-size:10px;color:var(--muted);max-width:96px;word-break:break-all}
.gallery{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:10px}
.gcard{border:1px solid var(--line);border-radius:10px;padding:8px;font-size:12px}.gcard img{width:100%;border-radius:6px;display:block;margin-bottom:6px}
.gcard.ok{border-color:#9fd3b1}.gcard.bad{border-color:#e7a19b;background:#fdf3f2}.fname{word-break:break-all}
code{background:var(--soft);padding:1px 4px;border-radius:4px}
pre.flow{background:var(--soft);border-radius:8px;padding:10px 12px;font-size:12.5px;overflow-x:auto;line-height:1.45}
"""


def main():
    t0 = time.time()
    no_power_throttling()
    os.makedirs(REPORT_DIR, exist_ok=True)
    print("loading model, features and neighbours ...", flush=True)
    b, score, thr, m, X = load()
    notes_path = os.path.join(WORK, "failure_notes.csv")
    notes = pd.read_csv(notes_path).set_index("path") if os.path.exists(notes_path) else pd.DataFrame(columns=["category", "note"])

    s1, head, s1_tables = section_headline(m, thr)
    t, fa, fr, tp, tn_skin = failure_frame(m, thr, notes)
    s23, cat_tables = section_failures(t, fa, fr, tp, tn_skin, m, thr)
    print("degradations ...", flush=True)
    s5, deg = section_degradations(m, score, thr)
    print("generated images ...", flush=True)
    s6, gen = section_generated(b, score, thr)
    s7 = section_app_rule()
    s8 = section_v3()

    cols = ["path", "source", "tier", "region", "diagnostic", "score", "category", "reason", "evidence",
            "sharpness", "orig_w", "orig_h", "crop_shows", "d_oral", "d_nonoral"]
    pd.concat([fa.assign(kind="false_accept"), fr.assign(kind="false_reject")])[["kind"] + cols].to_csv(
        os.path.join(REPORT_DIR, "failures.csv"), index=False)
    deg.to_csv(os.path.join(REPORT_DIR, "degradations.csv"), index=False)
    s1_tables["by_region"].to_csv(os.path.join(REPORT_DIR, "skin_by_region.csv"), index=False)
    s1_tables["sweep"].to_csv(os.path.join(REPORT_DIR, "threshold_options.csv"), index=False)
    summary = {**head, "fa_categories": cat_tables["fa_cat"].set_index("what it is")["count"].to_dict(),
               "fr_categories": cat_tables["fr_cat"].set_index("what it is")["count"].to_dict(),
               "degradations": deg.set_index("condition")[["recall", "false acceptance"]].to_dict("index")}
    if gen is not None:
        summary["generated"] = {"n": len(gen), "labels": gen["label"].value_counts().to_dict(),
                                "accepted_by_label": gen.groupby("label")["accepted"].mean().to_dict()}
    json.dump(summary, open(os.path.join(REPORT_DIR, "summary.json"), "w"), indent=1, default=float)

    built = time.strftime("%Y-%m-%d %H:%M")
    doc = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Oral Classifier Failure Report</title>
<style>{CSS}</style></head><body><main>
<h1>Oral image classifier: failures and robustness</h1>
<p class="sub">DINOv2-small → One-Class SVM, threshold {thr:.4f}. Built {built}. Contains patient and face images: do not publish.</p>
<nav><a href="#s0">Model</a><a href="#s1">Numbers</a><a href="#s2">False acceptances</a><a href="#s3">False rejections</a>
<a href="#s4">Failure vs success</a><a href="#s5">Degradations</a><a href="#s6">Generated images</a>
<a href="#s7">App rule</a><a href="#s8">v3 experiments</a></nav>
{model_card.html('s0', '0')}{s1}{s23}{s5}{s6}{s7}{s8}
</main></body></html>"""
    out = os.path.join(REPORT_DIR, "report.html")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(doc)
    print(f"wrote {out} ({os.path.getsize(out) / 1e6:.1f} MB) in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
