"""
Repeated-split check for the main model.

How much do the test numbers move when the random split changes? For each
seed this rebuilds the train / test / CV roles with run_pipeline's own split
functions, refits the SELECTED configuration (settings are not reselected per
seed), sets the false-acceptance threshold on that split's CV negatives, and
scores that split's test set. Seed 42 is the reported split, so it must
reproduce the reported numbers - a check that the rebuild is faithful.

Features come from features.npy. Under another seed a duplicate cluster can
be represented by a different, near-identical file; its features are taken
from whichever file of the cluster the manifest holds.

    python repeat_splits.py                 seeds 42 + 1..5
    python repeat_splits.py --seeds 7 8 9

Output: v2_work/repeat_splits.csv
"""

import argparse
import os
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

import run_pipeline as rp
from run_pipeline import CONFIG, work


def main():
    import joblib
    from sklearn.feature_selection import mutual_info_classif
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import OneClassSVM

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    args = ap.parse_args()

    manifest = pd.read_csv(work("manifest.csv"))
    X = np.load(work("features.npy"))
    row_of_path = {p: i for i, p in enumerate(manifest["path"])}

    files = pd.read_csv(work("positive_files.csv"))
    files["row"] = files["path"].map(row_of_path)
    cluster_row = (files.dropna(subset=["row"]).groupby("cluster")["row"]
                   .first().astype(int))

    neg_df = pd.read_csv(work("negatives.csv"))
    skin = pd.read_csv(work("skin.csv")) if os.path.exists(work("skin.csv")) else None

    bundle = joblib.load(work(rp.variant_file("oral_gatekeeper_v2.joblib")))
    sel = bundle["selected"]
    gamma = sel["gamma"]
    far = CONFIG["TARGET_FAR"]
    print(f"backbone {bundle.get('backbone', '?')}; refitting {sel['n_features']} features, "
          f"nu={sel['nu']}, gamma={gamma} at {100 * far:g}% false acceptance")

    rows = []
    for seed in [CONFIG["SEED"]] + [s for s in args.seeds if s != CONFIG["SEED"]]:
        train, test, _, _ = rp.split_positives(files, seed)
        neg = pd.DataFrame(rp.negative_records(neg_df, skin, seed))

        tr = cluster_row.loc[train["cluster"]].to_numpy()
        te = cluster_row.loc[test["cluster"]].to_numpy()
        cv_neg = neg[neg["role"] == "cv"]
        te_neg = neg[neg["role"] == "test"]
        cvn = cv_neg["path"].map(row_of_path).to_numpy()
        ten = te_neg["path"].map(row_of_path).to_numpy()

        sc = StandardScaler().fit(X[tr])
        A, N = sc.transform(X[tr]), sc.transform(X[cvn])
        mi = mutual_info_classif(np.vstack([A, N]),
                                 np.concatenate([np.ones(len(A)), np.zeros(len(N))]),
                                 random_state=CONFIG["SEED"])
        top = np.argsort(mi)[::-1][: int(sel["n_features"])]
        model = OneClassSVM(kernel="rbf", nu=float(sel["nu"]), gamma=gamma).fit(A[:, top])
        thr = np.quantile(model.decision_function(N[:, top]), 1 - far)

        s_pos = model.decision_function(sc.transform(X[te])[:, top])
        s_neg = model.decision_function(sc.transform(X[ten])[:, top])
        src = test["source"].to_numpy()
        tier = te_neg["tier"].to_numpy()

        rows.append({
            "seed": seed, "train_pos": len(tr), "test_pos": len(te), "test_neg": len(ten),
            "recall": float((s_pos > thr).mean()),
            "recall_zaidpy": float((s_pos[src == "zaidpy"] > thr).mean()),
            "recall_smartom": float((s_pos[src == "smartom"] > thr).mean()),
            "false_acceptance": float((s_neg > thr).mean()),
            "fa_skin_face": float((s_neg[tier == "skin_face"] > thr).mean()),
            "fa_mouth_closed": float((s_neg[tier == "mouth_closed"] > thr).mean()),
        })
        print(f"  seed {seed:3d}: recall {rows[-1]['recall']:.3f}, "
              f"false acceptance {rows[-1]['false_acceptance']:.2%}", flush=True)

    df = pd.DataFrame(rows)
    metrics = ["recall", "recall_zaidpy", "recall_smartom",
               "false_acceptance", "fa_skin_face", "fa_mouth_closed"]
    pd.set_option("display.width", 180)
    print("\n" + df.round(4).to_string(index=False))
    print("\nacross seeds:")
    print(df[metrics].agg(["mean", "std", "min", "max"]).T.round(4).to_string())

    df.to_csv(work(rp.variant_file("repeat_splits.csv")), index=False)
    print("\nsaved", work(rp.variant_file("repeat_splits.csv")))


if __name__ == "__main__":
    main()
