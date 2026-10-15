"""
"The model: algorithm and parameters" - one HTML section shared by the
failure report (build_report.py) and the comparison report
(build_comparison_report.py). Numbers are read from the saved model and
config where possible, so the text cannot drift from the shipped model.
"""

import json
import os

import joblib

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "..", "model")


def facts():
    cfg = json.load(open(os.path.join(MODEL, "app_config.json")))
    b = joblib.load(os.path.join(MODEL, cfg["bundle"]))
    svm, top = b["model"], b["feature_indices"]
    return {
        "n_sv": svm.support_vectors_.shape[0],
        "n_fit": int(round(svm.dual_coef_.sum() / svm.nu)),
        "nu": svm.nu, "gamma": svm._gamma, "rho": -float(svm.intercept_[0]),
        "alpha_sum": float(svm.dual_coef_.sum()),
        "k": len(top), "k_cls": int((top < 384).sum()), "k_patch": int((top >= 384).sum()),
        "accept": cfg["accept_threshold"], "reject": cfg["reject_threshold"],
        "q": cfg["quality"], "qpct": cfg.get("quality_percentile", 1.0),
        "pipe": b["config"],
    }


def _rows(pairs):
    return "".join(f"<tr><td>{a}</td><td>{b}</td></tr>" for a, b in pairs)


def html(section_id="model", number="0"):
    f = facts()
    p = f["pipe"]
    q = f["q"]
    return f"""
<h2 id="{section_id}">{number}. The model: algorithm and parameters</h2>
<p>The gatekeeper is a <b>one-class</b> detector. It learns what oral photos look like, from oral photos only, and
flags anything too far from them. It never needs a complete list of non-oral things, which is impossible to collect.
Non-oral images are used only to rank features and to set the thresholds.</p>

<pre class="flow">photo
 1. preprocess        EXIF-rotate, RGB, shorter side {p['RESIZE_SHORT']} px (bicubic), centre crop {p['IMG_SIZE']}×{p['IMG_SIZE']}, JPEG q{p['REENCODE_QUALITY']}
 2. quality check     too dark / grainy / blurry?  → RETAKE (app only)
 3. DINOv2-small      frozen vision transformer → CLS token (384) + mean of 256 patch tokens (384) = 768 numbers
 4. standardise       z-score with the mean / s.d. of the training oral photos
 5. select features   top {f['k']} of 768 by mutual information ({f['k_cls']} CLS + {f['k_patch']} patch)
 6. One-Class SVM     RBF kernel, ν = {f['nu']}, γ = {f['gamma']}  → score f(x)
 7. decide            f > {f['accept']:.2f} → ORAL · {f['reject']:.2f} < f ≤ {f['accept']:.2f} → RETAKE · otherwise NOT ORAL</pre>

<h3>Step by step</h3>
<p><b>1. Preprocessing.</b> Every image, whatever its source, takes one identical path, so file format, size or shape
cannot become a shortcut. The shorter side is resized to {p['RESIZE_SHORT']} px with bicubic resampling and the central
{p['IMG_SIZE']}×{p['IMG_SIZE']} square is kept, which is torchvision's standard ImageNet evaluation transform. Nothing is
stretched. An earlier version that stretched images to a square let image shape alone separate the classes (AUC 0.986),
because every face crop was square. Images are re-saved as JPEG quality {p['REENCODE_QUALITY']} so all sources share the
last compression step, then scaled to 0–1 and normalised with the ImageNet mean (0.485, 0.456, 0.406) and standard
deviation (0.229, 0.224, 0.225).</p>

<p><b>2. Quality check</b> (in the app, on the 224×224 input). Three cheap measurements:</p>
<ul>
<li><i>Brightness</i>: the 95th-percentile luminance. A percentile is used rather than the mean because good intraoral
photos often have a dark throat. Too dark if below <b>{q['min_brightness']:.3f}</b>.</li>
<li><i>Noise</i>: Immerkaer's estimate (the absolute response to the 3×3 kernel [[1,−2,1],[−2,4,−2],[1,−2,1]]) divided
by the mean luminance, because noise matters more in a dark photo. Too grainy if above <b>{q['max_noise']:.4f}</b>.</li>
<li><i>Sharpness</i>: the variance of the Laplacian of a half-size grey copy, divided by its mean squared and multiplied
by 1,000. Halving keeps noise from counting as detail, and dividing by brightness keeps a dark photo from looking
blurry. Too blurry if below <b>{q['min_sharpness']:.2f}</b>.</li>
</ul>
<p>Each limit is the {f['qpct']:g}st / {100 - f['qpct']:g}th percentile of the <i>training</i> oral photos. Together
they send back 3.0% of clean training photos.</p>

<p><b>3. Feature extractor: DINOv2-small.</b> A Vision Transformer (ViT-S/14) from Meta, pretrained
<i>self-supervised</i> (no labels) on LVD-142M, a curated set of 142 million images. It has 22.06 M parameters,
12 transformer layers with 6 attention heads each, and width 384. The 224×224 input is cut into 14×14-pixel
patches, giving a 16×16 grid of 256 patch tokens plus one CLS (summary) token. The network is <b>frozen</b>: nothing in it
is trained. We read the final layer-normalised tokens and build one vector per image: the CLS token (384 numbers,
global content) followed by the <b>mean of the 256 patch tokens</b> (384 numbers, which keep more local texture). That
gives 768 numbers. Self-supervised features describe general visual structure rather than ImageNet's 1,000 object
names. In our backbone comparison (same folds) DINOv2-small reached 98.0% CV recall at 2% false acceptance, against
86–91% for EfficientNet-B0 and 58–72% for ConvNeXt-Tiny.</p>

<p><b>4. Standardisation.</b> Each of the 768 numbers is turned into a z-score, (x − mean) / s.d., using the 2,667
training oral photos. Augmented copies are not used here, so they cannot shift the scale.</p>

<p><b>5. Feature selection by mutual information.</b> For each standardised feature, scikit-learn's
<code>mutual_info_classif</code> (a k-nearest-neighbour estimate, random_state 42) measures how much knowing that
feature reduces uncertainty about the label, training oral (1) vs CV non-oral (0). Zero means it tells us nothing. The
<b>{f['k']}</b> highest-scoring features are kept: {f['k_cls']} from the CLS token and {f['k_patch']} from the patch mean.
This is the only place non-oral images influence the features.</p>

<p><b>6. One-Class SVM.</b> It finds a boundary around the training oral photos in the 128-dimensional space and scores
how far inside or outside a new image is:</p>
<pre class="flow">f(x) = Σᵢ αᵢ · exp(−γ ‖x − xᵢ‖²) − ρ        (sum over the support vectors xᵢ)</pre>
<ul>
<li><b>Kernel</b>: RBF (Gaussian) with <b>γ = {f['gamma']}</b>. A small γ makes the kernel wide, so the boundary is smooth
and each photo is compared with many training photos, not just the nearest few.</li>
<li><b>ν = {f['nu']}</b>: an upper bound on the share of training photos allowed outside the boundary, and a lower bound on
the share used as support vectors.</li>
<li>Fitted on <b>{f['n_fit']:,}</b> vectors: 2,667 training oral photos + 5,334 lighting-augmented copies.
<b>{f['n_sv']:,}</b> became support vectors. Σαᵢ = {f['alpha_sum']:.1f} (= ν × {f['n_fit']:,}) and ρ = {f['rho']:.2f}.
That is why scores run from about −900 to +80: only the ranking matters, not the scale.</li>
</ul>

<p><b>Lighting augmentation.</b> Each training oral photo gets two copies with random: colour cast from a 2,400–8,000 K
light at 30–100% strength; brightness ×0.15–0.5 (half the copies) or ×0.5–1.25; in half the copies, uneven light (a
gradient in a random direction, strength 0.3–0.7, or an off-centre spotlight); sensor noise with
σ = 0.005 + 0.04 × max(0, 0.6 − brightness), mostly in luminance; in 30% of copies, slight blur (radius 0.3–1.2); and
JPEG quality 50–90. The copies enter <i>only</i> the SVM fit, never the scaler, feature ranking or thresholds, and a copy
always stays in its original's fold.</p>

<p><b>7. Thresholds.</b> Both thresholds are quantiles of the scores of the 2,681 CV non-oral images, so no test image
influences them. <b>Accept</b> if f &gt; {f['accept']:.2f} (1% of CV non-oral images pass). <b>Reject</b> if
f ≤ {f['reject']:.2f} (2% would pass at this point). Between the two the app asks for a retake.</p>

<h3>How the settings were chosen</h3>
<table class="small"><tbody>{_rows([
    ("Data: training oral", "2,667 (SMART-OM 1,963 · Kaggle muhammadatef 635 · Mendeley 45 · zaidpy 24), duplicates removed (256-bit dHash, Hamming ≤ 10)"),
    ("Data: CV non-oral", "2,681 (CelebA-HQ face crops 1,566 · PAD-UFES-20 skin 1,115)"),
    ("Data: test (used once)", "995 oral (zaidpy 516 · SMART-OM 479) · 2,730 non-oral (face crops 1,570 · skin 1,160)"),
    ("Face crops", f"MediaPipe FaceLandmarker (478 points); mouth openness = inner-lip gap ÷ mouth width; closed ≤ {p['CLOSED_MAX']}, unclear ≤ {p['UNCLEAR_MAX']}; crop = mouth width × {p['CROP_MARGIN']}, at least {p['MIN_CROP_PX']} px"),
    ("Grouping", "SMART-OM by patient · public sets by duplicate cluster · CelebA by person · PAD-UFES by patient; a group never straddles folds or splits"),
    ("Cross-validation", f"grouped {p['N_FOLDS']}-fold, seed {p['SEED']}; per fold, threshold at 2% of that fold's CV non-oral; scored on clean validation images and on 4 degraded copies (low light, 25% brightness, night, blur r2)"),
    ("Grid", "features {64, 128, 256, 384, 512, 768} × ν {0.2, 0.3, 0.4, 0.5} × γ {scale, 0.001, 0.005, 0.01, 0.02}; augmented variants re-run the 12 best plain configurations"),
    ("Variants", "A CLS · B CLS + augmentation · C CLS + patch · D CLS + patch + augmentation"),
    ("Selection rule (fixed before test)", "highest mean of clean and degraded CV recall, with clean recall within 0.5 points of A and degraded false acceptance ≤ 2% → D"),
    ("Previous model (v2)", "CLS only (384), top 256 features, ν 0.4, γ 0.01, one threshold −6.1331"),
    ("Deployment", "ONNX (opset 17, fp32, 90 MB) containing normalisation → DINOv2 → pooling → scaler → selection → SVM; Android via ONNX Runtime 1.30; Pillow's bicubic resize ported to Kotlin; same decision as Python on 3,725 / 3,725 test images"),
])}</tbody></table>
"""


CONVNEXT_HTML = """
<h3>The compared recipe: ConvNeXt-Tiny + logistic regression (Sankirthan's Stage 2)</h3>
<p><b>Feature extractor.</b> ConvNeXt-Tiny (torchvision, ImageNet-1K V1 weights): a convolutional network with
28.6 M parameters in four stages, pretrained <i>with labels</i> on ImageNet's 1,000 classes. Frozen. The final
global-average-pooled, layer-normalised vector has 768 numbers.</p>
<p><b>Classifier.</b> Standardisation (z-score, fitted on the training data), then logistic regression, which learns a
weight per feature so that w·x + b separates oral from non-oral: L2 penalty, <b>C = 0.1</b> (strong regularisation),
<code>class_weight='balanced'</code>, lbfgs solver. Unlike the One-Class SVM it is <b>supervised</b>: it is trained on
both classes, so it learns the boundary between oral photos and <i>the non-oral kinds it was shown</i>.</p>
<p><b>As run in this comparison.</b> Same 224×224 centre-crop inputs as our model, trained on the 2,667 training oral
photos + 2,681 CV non-oral images. The threshold is set at 2% false acceptance on <i>out-of-fold</i> CV scores (grouped
5-fold), so it is not chosen on images the model was fitted on. <b>In his notebook</b> the inputs are resized and
padded to 224 or 384 px (bilinear), with 3-fold CV, a threshold that maximises specificity at ≥ 95% validation recall,
horizontal-flip plus brightness/contrast 0.9–1.1 augmentation, and Kwentar blur scenes as the only non-oral class.</p>
<p><b>His Stage 1 (blur).</b> The same ConvNeXt features with logistic regression trained on sharp vs blurred photos
(mainly the Kwentar dataset). It reaches CV AUC 0.995 at 384 px (0.980 at 224).</p>
"""
