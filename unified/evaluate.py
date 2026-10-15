"""
Outcome rates per system, image set, condition and class, with 95%
confidence intervals from a group bootstrap: whole near-duplicate / patient
groups are resampled, because photos from one group are not independent.
"""

import numpy as np
import pandas as pd

from . import config as C
from . import systems as S

OUTCOMES = ["accept", "retake_quality", "retake_unsure", "reject"]
B = 1000


def group_ci(hit, groups, rng):
    """95% interval of mean(hit) when whole groups are resampled."""
    codes, g = np.unique(groups, return_inverse=True)
    n_g = np.bincount(g)
    h_g = np.bincount(g, weights=hit.astype(float))
    idx = rng.integers(len(codes), size=(B, len(codes)))
    r = h_g[idx].sum(1) / n_g[idx].sum(1)
    return float(np.quantile(r, 0.025)), float(np.quantile(r, 0.975))


def run(models, sets):
    rng = np.random.default_rng(C.SEED)
    rows, tiers, per_image = [], [], []
    evals = [("test", c) for c in C.CONDITIONS] + [("generated", "clean")]
    for system in S.SYSTEMS:
        for set_name, cond in evals:
            r = models.decisions(system, set_name, cond)
            if r is None:
                continue
            dec, score = r
            d = sets[set_name]
            for label in [1, 0]:
                m = d.label.values == label
                if not m.any():
                    continue
                row = {"system": system, "set": set_name, "condition": cond, "label": label, "n": int(m.sum())}
                for o in OUTCOMES:
                    row[o] = float((dec[m] == o).mean())
                lo, hi = group_ci(dec[m] == "accept", d.group.values[m], rng)
                row.update(accept_lo=lo, accept_hi=hi)
                lo, hi = group_ci(dec[m] == "reject", d.group.values[m], rng)
                row.update(reject_lo=lo, reject_hi=hi)
                rows.append(row)
            nm = d.label.values == 0
            for t, part in pd.DataFrame({"tier": d.tier.values[nm], "acc": dec[nm] == "accept"}).groupby("tier"):
                tiers.append({"system": system, "set": set_name, "condition": cond, "tier": t,
                              "n": len(part), "accepted": int(part.acc.sum())})
            if set_name == "test":
                per_image.append(pd.DataFrame({"system": system, "condition": cond, "key": d.key.values,
                                               "label": d.label.values, "tier": d.tier.values,
                                               "decision": dec, "score": score}))
    return pd.DataFrame(rows), pd.DataFrame(tiers), pd.concat(per_image, ignore_index=True)
