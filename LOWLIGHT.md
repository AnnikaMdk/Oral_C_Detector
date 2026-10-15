# Realistic low-light simulation, and two split fixes

Three changes, independent of each other. Nothing already computed is
overwritten: new conditions sit beside the old ones under new names, so every
number already in the report stays reproducible and every cached feature file
stays valid.

---

## 1. Low light that behaves like a camera

**The complaint.** The old `low_light` was `srgb * 0.3` plus Gaussian noise of
a fixed standard deviation. Three things are wrong with that:

| | |
|---|---|
| Scales the gamma-encoded value | Light adds up linearly. `0.3` on an sRGB value removes **3.5 stops**, not the 1.7 stops it reads as. Measured, not argued: see below. |
| Noise has one standard deviation everywhere | Real noise is dominated by photon shot noise, whose variance grows with the signal. Constant-sigma noise *is* grain. |
| No auto-exposure | A phone in a dim room does not return a dark picture. It raises ISO, lengthens the shutter and returns a roughly correctly exposed picture that is **noisy, smeared and off-colour**. Dark and dim are different degradations, and only dim is what a user actually produces. |

**The replacement** (`analysis/lowlight.py`) simulates the capture instead of
the pixels, in capture order: linearise, tint by the light source, illumination
falloff, hand-shake blur, convert to electrons, Poisson shot noise plus read
noise, auto-exposure gain, demosaic-style noise correlation, white balance
(which amplifies the dim channel's noise), sRGB, ISP denoise and sharpen, JPEG.

The only free parameter per condition is `ev`, the stops of light missing — a
photographic quantity, not a multiplier on a pixel value.

### Evidence it is more realistic

`python analysis/validate_lowlight.py` — four measurements on real training
photos. Measured here on 40 of them:

| | v1 `low_light` | new `dim_room` | new `night_dim` | meaning |
|---|---|---|---|---|
| exposure error | **−1.77 stops** | −0.01 | −0.03 | v1 is twice as dark as it claims |
| luma noise, share above half Nyquist | **0.751** | 0.549 | 0.266 | pure white noise is 0.750 — v1's noise is *statistically indistinguishable from grain* |
| chroma noise, same | **0.750** | 0.018 | 0.013 | real high-ISO noise is low-frequency blotches, not speckle |
| detail kept (noise off) | **0.994** | 0.659 | 0.420 | v1 is a perfectly sharp photograph with grain laid on top, which no camera produces |

The photon transfer curve of the new simulation also lands on top of the curve
measured from the real dataset photographs.

### New conditions

Added to `DEGRADATIONS` under group `realistic`:

| name | what it is |
|---|---|
| `dim_room` | evening room light, 4 stops down, auto-exposed (3200 K) |
| `night_dim` | one warm lamp at night, 6 stops down (2700 K) |
| `dim_handheld` | dim light, slow shutter, 6 px shake |
| `torch_closeup` | phone torch held close: bright centre, dark edges |
| `dim_underexposed` | dim light the camera could not fully compensate (gain capped) |

`low_light`, `night_2700K_dim`, `dark_0.25`, `dark_0.5` are **untouched**.

### Training augmentation

`augment_v3` in `extract_v3.py` draws the same simulator with every parameter
from a continuous range wider than any fixed test condition, and jitters the
sensor constant itself 0.5–2x so the model cannot lock onto one noise level.
Cached separately as `aug3`, so `aug` is untouched. Variant **E** in
`experiments_v3.py` is D with this augmentation.

### Calibration — turn the assumption into a measurement

`Q_SAT` in `lowlight.py` is currently the published full-well of a typical
phone pixel scaled by this pipeline's resize chain. It is a physically scaled
assumption, not a measurement. `analysis/calibrate_lowlight.py` fits it from
real photographs:

1. Shoot ~10 scenes **twice each without moving the phone**, in normal light
   (`bright/`) and in the dim conditions the app must survive (`dim/`).
   Two frames of a static scene differ only by noise, so subtracting them
   isolates noise exactly — a single-image estimate is badly biased on
   textured subjects (it read 1931 against a true 7500 in testing).
2. `python analysis/calibrate_lowlight.py --bright shots/bright --dim shots/dim --pairs`
3. It reads the real exposure deficit from EXIF (exact) and solves for the
   `Q_SAT` that makes the simulator as noisy as the real photos, measured
   through the same estimator so measurement bias cancels.
4. `--write` puts the fitted constants into `lowlight.py`.

This also replaces the guessed `ev` values with the deficit your actual dim
scenes have, which is the number that belongs in the degradation table.

---

## 2. Face crops are grouped by person, not by file

`stage_crops` used the image filename as `group_id`. CelebA-HQ is a 30,000
image subset of CelebA, which contains **10,177 people**, so the average
person appears about three times and the same celebrity could land on both
sides of the CV/test boundary. The report nonetheless said "split by face so
no person appears on both sides".

Now the crop filename stays keyed on the image (so existing crops are
byte-identical) while `group_id` is the person. Needs two annotation files:

* `CelebA-HQ-to-CelebA-mapping.txt` — ships inside `CelebAMask-HQ.zip` and is
  read straight out of the zip, no extraction needed.
* `identity_CelebA.txt` — CelebA's own annotation, placed at
  `E:\IISC\celeba_identity\identity_CelebA.txt`.

If either is missing the stage falls back to per-image grouping and says so
loudly, rather than quietly claiming otherwise.

Expected effect on the numbers: small. The face tiers are already rejected at
close to 100%, and the skin lesions, which are the actual weak spot, were
always split by patient. The point is that the claim becomes true.

---

## 3. Duplicates are matched across flips and rotations

A dHash is not orientation-invariant, so a mirrored copy of a test image sat
far beyond the threshold from its original and was free to train. The public
oral sets are assembled from overlapping scrapes and augmented uploads, which
is exactly where mirrored copies come from.

`dihedral_hashes` now hashes all 8 symmetries and clusters on the minimum
distance. Verified against a known-answer set of 30 distinct photos plus 18
mirrored/rotated and 3 re-encoded copies:

| | clusters found | duplicate pairs found | missed | wrongly merged |
|---|---|---|---|---|
| before | 48 | 3 / 39 | 36 | 0 |
| after | **30** (correct) | **39 / 39** | 0 | 0 |

Costs 8x the hashing and 8 passes of the distance matrix. Turn off with
`CONFIG["DUP_DIHEDRAL"] = False`.

The dedup stage now prints how many merges each orientation contributed, so
one run tells you whether this dataset actually contained mirrored duplicates.

---

## Running it

Stage versions were bumped, so `dedup` and `crops` re-run automatically and
everything downstream follows.

```bat
cd E:\IISC\Oral_C_Detector

:: 1. the two split fixes (re-runs dedup -> crops -> ... -> eval)
python pipeline\run_pipeline.py

:: 2. evidence figure and table for the new low-light model
python analysis\validate_lowlight.py

:: 3. features for the realistic conditions (test set + CV copies)
python analysis\extract_v3.py --phase degraded
python analysis\extract_v3.py --phase cvdeg --cvdeg realistic

:: 4. optional: realistic training augmentation, then variant E
python analysis\extract_v3.py --phase aug --aug v3
python analysis\experiments_v3.py cv
python analysis\experiments_v3.py test

:: 5. optional but worth it: calibrate against real phone photos
python analysis\calibrate_lowlight.py --bright shots\bright --dim shots\dim --pairs
```

Step 3 alone gives the corrected lighting table. Step 4 is what would change
the shipped model.

## Before you present this

The slide 9 numbers — low-light recall 38% → 85% — come from the v1
`low_light`. That condition still exists and those numbers are still
reproducible, but it is not a realistic dim-light test, and the measurements
above say so quantitatively. Re-run step 3 and report the `realistic` group
instead, or alongside, before the comparison is presented again.

Also note that the training augmentation and the test degradations come from
the same simulator. Different, wider parameter ranges and a jittered sensor
constant reduce the overlap but do not remove it. The only clean check is real
photographs, which is the other reason to shoot the calibration set.
