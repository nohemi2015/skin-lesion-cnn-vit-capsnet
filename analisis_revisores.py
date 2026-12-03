"""
analisis_revisores.py

Additional analyses requested by the reviewers (BSPC, first round). Reads the
saved predictions only; no training.

  R1. Near-duplicate sensitivity on the internal held-out cohort: exclude the
      cohort lesions with a candidate near-duplicate in the training or
      validation partition of the original split (a) among the 60 visually
      reviewed pairs and (b) among the 1,000 most similar pairs.
  R2. Lesion-level analysis (one score per lesion = mean image score) on the
      held-out cohort and on the five repeated splits; ranking of pipelines.
  R3. Dependence of the revised CapsNet-R3 selection on the original
      validation partition: repeated-split AUCs after excluding the test
      lesions that belonged to the original validation partition.
  R4. Held-out cohort AUC by subgroup: single- vs multi-image lesions and
      reference standard of the benign lesions (histopathology vs follow-up),
      compared with the original test partition.

Usage:  python analisis_revisores.py <data_dir>
Outputs: <data_dir>/analisis_revisores/*.csv and resumen_revisores.txt
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

D = sys.argv[1] if len(sys.argv) > 1 else "."
OUT = os.path.join(D, "analisis_revisores")
os.makedirs(OUT, exist_ok=True)
B = 2000
lines = []


def say(s=""):
    print(s, flush=True)
    lines.append(str(s))


def auc(y, s):
    """Mann-Whitney AUC with average ranks for ties."""
    y = np.asarray(y); r = rankdata(s)
    n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


# ---------------------------------------------------------------- loading
COHORT_MODELS = {"efficientnetb1_v2": "EfficientNet-B1", "vit32_as_run_v2": "ViT frozen",
                 "vit32_ft_ckpt": "ViT fine-tuned", "capsnet_r3_revised": "CapsNet-R3 revised",
                 "capsnet_r3_v2": "CapsNet-R3 original"}
SPLIT_MODELS = {"efficientnetb1_ft": "EfficientNet-B1", "vit32_frozen_imagenet": "ViT frozen",
                "vit32_ft_ckpt": "ViT fine-tuned", "capsnet_r3_revised": "CapsNet-R3 revised",
                "capsnet_r3": "CapsNet-R3 original"}
ORDER = ["EfficientNet-B1", "ViT frozen", "ViT fine-tuned", "CapsNet-R3 revised", "CapsNet-R3 original"]
REF = "EfficientNet-B1"

meta = pd.read_csv(os.path.join(D, "HAM10000_metadata.csv"))
coh = pd.read_csv(os.path.join(D, "confirmacion", "predicciones_confirmacion.csv"))
coh = coh[coh.model.isin(COHORT_MODELS)].assign(pipe=lambda d: d.model.map(COHORT_MODELS))
led26 = pd.read_csv(os.path.join(D, "resultados_v3", "split_2026", "split_ledger.csv"))


def load_splits():
    out = []
    for sp in [3001, 3002, 3003, 3004, 3005]:
        for tag, name in SPLIT_MODELS.items():
            p = os.path.join(D, "resultados_v3", f"split_{sp}", f"predicciones_{tag}.csv")
            d = pd.read_csv(p)
            d = d[d.partition == "test"]
            out.append(pd.DataFrame({"pipe": name, "split": sp, "seed": d.seed_value, "image_id": d.image_id,
                                     "lesion_id": d.lesion_id, "y": d.y_true, "score": d.score}))
    return pd.concat(out, ignore_index=True)


spl = load_splits()


def matrices(d, ids, key="image_id", seed_col="seed_value"):
    """pipe -> seeds x units matrix (units in the order of ids)."""
    mats = {}
    for p, g in d.groupby("pipe"):
        seeds = sorted(g[seed_col].unique())
        mats[p] = np.stack([g[g[seed_col] == s].set_index(key).score.loc[ids].values for s in seeds])
    return mats


def boot(mats, y, groups, seed=2026):
    """Lesion-clustered bootstrap of the seed-averaged AUC and of paired differences vs REF."""
    ug = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in ug}
    rng = np.random.default_rng(seed)
    res = {k: [] for k in mats}
    for _ in range(B):
        ii = np.concatenate([idx[g] for g in rng.choice(ug, len(ug), replace=True)])
        if y[ii].min() == y[ii].max():
            continue
        for k, S in mats.items():
            res[k].append(np.mean([auc(y[ii], S[s, ii]) for s in range(S.shape[0])]))
    rows = []
    for k in ORDER:
        if k not in mats:
            continue
        S = mats[k]
        point = np.mean([auc(y, S[s]) for s in range(S.shape[0])])
        lo, hi = np.percentile(res[k], [2.5, 97.5])
        row = {"pipeline": k, "auc": point, "ci_low": lo, "ci_high": hi}
        if k != REF:
            pref = np.mean([auc(y, mats[REF][s]) for s in range(mats[REF].shape[0])])
            dd = np.array(res[k]) - np.array(res[REF])
            row.update({"diff_vs_effnet": point - pref, "diff_ci_low": np.percentile(dd, 2.5),
                        "diff_ci_high": np.percentile(dd, 97.5)})
        rows.append(row)
    return pd.DataFrame(rows)


def fmt(df):
    return df.round(3).to_string(index=False)


# ---------------------------------------------------------------- R1 near-duplicates
say("=" * 78 + "\nR1. HELD-OUT COHORT: EXCLUDING CANDIDATE NEAR-DUPLICATES\n" + "=" * 78)
pairs = pd.read_csv(os.path.join(D, "pares_top1000.csv"))
trval26 = set(led26[led26.partition.isin(["train", "val"])].image_id)
cohort_ids = set(coh.image_id)


def flagged(top):
    p = pairs[pairs["rank"] <= top]
    les = set()
    for a, la, b, lb in zip(p.image_a, p.lesion_a, p.image_b, p.lesion_b):
        if a in cohort_ids and b in trval26:
            les.add(la)
        if b in cohort_ids and a in trval26:
            les.add(lb)
    return les


ids_all = sorted(cohort_ids)
base = coh.drop_duplicates("image_id").set_index("image_id").loc[ids_all]
y_all, les_all = base.y_true.values, base.lesion_id.values
mats_all = matrices(coh, ids_all)
r_full = boot(mats_all, y_all, les_all).assign(analysis="full cohort")
say(f"Full cohort: {len(ids_all)} images, {len(np.unique(les_all))} lesions")
out = [r_full]
for top in [60, 1000]:
    fl = flagged(top)
    keep = ~np.isin(les_all, list(fl))
    n_img = (~keep).sum()
    say(f"Top-{top} pairs: {len(fl)} cohort lesions flagged ({n_img} images, "
        f"{int(y_all[~keep].sum())} malignant) -> excluded")
    ids_k = list(np.array(ids_all)[keep])
    r = boot({k: v[:, keep] for k, v in mats_all.items()}, y_all[keep], les_all[keep])
    out.append(r.assign(analysis=f"excluding top-{top} candidates ({len(fl)} lesions, {n_img} images)"))
r1 = pd.concat(out)
r1.to_csv(os.path.join(OUT, "R1_cohorte_sin_duplicados.csv"), index=False)
say(fmt(r1))

# ---------------------------------------------------------------- R2 lesion level
say("\n" + "=" * 78 + "\nR2. LESION-LEVEL ANALYSIS (mean image score per lesion)\n" + "=" * 78)
cl = coh.groupby(["pipe", "seed_value", "lesion_id"]).agg(score=("score", "mean"), y=("y_true", "first")).reset_index()
ul = sorted(cl.lesion_id.unique())
yl = cl.drop_duplicates("lesion_id").set_index("lesion_id").y.loc[ul].values
mats_l = matrices(cl, ul, key="lesion_id")
r2c = boot(mats_l, yl, np.array(ul)).assign(analysis="held-out cohort, lesion level")
say(f"Held-out cohort: {len(ul)} lesions ({int(yl.sum())} malignant)")
r2c_img = r_full.assign(analysis="held-out cohort, image level")
r2 = pd.concat([r2c_img, r2c])
say(fmt(r2))

rows = []
for (p, sp, sd), g in spl.groupby(["pipe", "split", "seed"]):
    gi = g
    gl = g.groupby("lesion_id").agg(score=("score", "mean"), y=("y", "first"))
    rows.append({"pipe": p, "split": sp, "seed": sd, "auc_image": auc(gi.y, gi.score), "auc_lesion": auc(gl.y, gl.score)})
per = pd.DataFrame(rows)
bys = per.groupby(["pipe", "split"])[["auc_image", "auc_lesion"]].mean().reset_index()
summ = bys.groupby("pipe")[["auc_image", "auc_lesion"]].agg(["mean", "std", "min", "max"])
summ = summ.loc[[o for o in ORDER if o in summ.index]]
say("\nRepeated splits: mean over seeds within split, then mean/SD/range across 5 splits")
say(summ.round(3).to_string())
rank_img = bys.pivot(index="split", columns="pipe", values="auc_image")[ORDER]
rank_les = bys.pivot(index="split", columns="pipe", values="auc_lesion")[ORDER]
say("\nPer split, image level:\n" + rank_img.round(3).to_string())
say("\nPer split, lesion level:\n" + rank_les.round(3).to_string())
same = (rank_img.rank(axis=1, ascending=False).values == rank_les.rank(axis=1, ascending=False).values).all(axis=1)
say(f"\nSplits with identical ranking of the five pipelines (image vs lesion level): {same.sum()} of 5")
top_img = rank_img.idxmax(axis=1); top_les = rank_les.idxmax(axis=1)
say("Best pipeline per split (image / lesion): " + "; ".join(f"{s}: {a} / {b}" for s, a, b in zip(rank_img.index, top_img, top_les)))
r2.to_csv(os.path.join(OUT, "R2_cohorte_nivel_lesion.csv"), index=False)
bys.to_csv(os.path.join(OUT, "R2_splits_nivel_lesion_por_split.csv"), index=False)
summ.to_csv(os.path.join(OUT, "R2_splits_nivel_lesion_resumen.csv"))

# ---------------------------------------------------------------- R3 CapsNet selection dependence
say("\n" + "=" * 78 + "\nR3. REPEATED SPLITS EXCLUDING ORIGINAL-VALIDATION LESIONS\n" + "=" * 78)
val26 = set(led26[led26.partition == "val"].lesion_id)
rows = []
for (p, sp, sd), g in spl.groupby(["pipe", "split", "seed"]):
    k = g[~g.lesion_id.isin(val26)]
    rows.append({"pipe": p, "split": sp, "seed": sd, "auc_all": auc(g.y, g.score), "auc_excl": auc(k.y, k.score),
                 "n_test_lesions": g.lesion_id.nunique(), "n_excluded_lesions": g.lesion_id.isin(val26).groupby(g.lesion_id).first().sum(),
                 "n_images_kept": len(k), "n_malig_kept": int(k.y.sum())})
r3 = pd.DataFrame(rows)
r3s = r3.groupby(["pipe", "split"]).agg(auc_all=("auc_all", "mean"), auc_excl=("auc_excl", "mean"),
                                       excl_les=("n_excluded_lesions", "first"), test_les=("n_test_lesions", "first"),
                                       img_kept=("n_images_kept", "first")).reset_index()
cnt = r3s.drop_duplicates("split")[["split", "test_les", "excl_les", "img_kept"]]
say("Test lesions of each repeated split that belonged to the original validation partition:")
say(cnt.to_string(index=False))
piv = r3s.pivot(index="split", columns="pipe", values="auc_excl")[ORDER]
say("\nAUC per split after exclusion (mean over seeds):\n" + piv.round(3).to_string())
diff = piv.sub(piv[REF], axis=0)
s3 = pd.DataFrame({"auc_all_mean": r3s.groupby("pipe").auc_all.mean(), "auc_excl_mean": r3s.groupby("pipe").auc_excl.mean(),
                   "auc_excl_sd": piv.std(), "diff_vs_effnet_mean": diff.mean(), "diff_min": diff.min(), "diff_max": diff.max(),
                   "splits_below_effnet": (diff < 0).sum()}).loc[ORDER]
say("\nSummary across splits:\n" + s3.round(3).to_string())
r3s.to_csv(os.path.join(OUT, "R3_splits_sin_val_original_por_split.csv"), index=False)
s3.to_csv(os.path.join(OUT, "R3_splits_sin_val_original_resumen.csv"))

# ---------------------------------------------------------------- R4 subgroups
say("\n" + "=" * 78 + "\nR4. WHY IS THE COHORT AUC HIGHER? SUBGROUPS\n" + "=" * 78)
nimg = meta.groupby("lesion_id").image_id.count().rename("n_images_lesion")
dxt = meta.drop_duplicates("lesion_id").set_index("lesion_id").dx_type
base_c = coh.drop_duplicates("image_id")[["image_id", "lesion_id", "y_true", "dx_official"]].copy()
base_c["multi"] = base_c.lesion_id.map(nimg) > 1
base_c["dx_type"] = base_c.lesion_id.map(dxt)

# original test partition (2026) predictions of the three main pretrained pipelines
orig = []
for f, name in [("predicciones_efficientnetb1_finetuned.csv", "EfficientNet-B1"),
                ("predicciones_vit_base32_finetuned.csv", "ViT frozen")]:
    d = pd.read_csv(os.path.join(D, f)); d = d[d.partition == "test"]
    orig.append(pd.DataFrame({"pipe": name, "seed": d.seed_run, "image_id": d.image_id, "lesion_id": d.lesion_id,
                              "y": d.y_true, "score": d.score}))
d = pd.read_csv(os.path.join(D, "resultados_v3", "split_2026", "predicciones_vit32_ft_ckpt.csv")); d = d[d.partition == "test"]
orig.append(pd.DataFrame({"pipe": "ViT fine-tuned", "seed": d.seed_value, "image_id": d.image_id, "lesion_id": d.lesion_id,
                          "y": d.y_true, "score": d.score}))
orig = pd.concat(orig)
orig["multi"] = orig.lesion_id.map(nimg) > 1
orig["dx_type"] = orig.lesion_id.map(dxt)
cohm = coh.merge(base_c[["image_id", "multi", "dx_type"]], on="image_id").rename(columns={"y_true": "y", "seed_value": "seed"})


def comp(df, label):
    say(f"\n{label}: {df.image_id.nunique()} images; malignant {int(df.drop_duplicates('image_id').y.sum())}")
    b = df.drop_duplicates("image_id")
    say(f"  share of images from single-image lesions: malignant {(~b[b.y==1].multi).mean():.1%}, benign {(~b[b.y==0].multi).mean():.1%}")
    say(f"  benign reference standard: " + ", ".join(f"{k} {v:.1%}" for k, v in b[b.y == 0].dx_type.value_counts(normalize=True).items()))


comp(orig[orig["pipe"] == "EfficientNet-B1"], "Original test partition")
comp(cohm[cohm["pipe"] == "EfficientNet-B1"], "Held-out cohort")
rows = []
PIPES = ["EfficientNet-B1", "ViT frozen", "ViT fine-tuned"]
for src, df in [("test 2026", orig), ("cohort", cohm[cohm["pipe"].isin(PIPES)])]:
    for p in PIPES:
        g0 = df[df["pipe"] == p]
        subsets = {"all": g0,
                   "single-image lesions": g0[~g0.multi], "multi-image lesions": g0[g0.multi],
                   "malignant vs benign-histo": g0[(g0.y == 1) | (g0.dx_type == "histo")],
                   "malignant vs benign-follow_up": g0[(g0.y == 1) | (g0.dx_type == "follow_up")],
                   "malignant vs benign-consensus/confocal": g0[(g0.y == 1) | g0.dx_type.isin(["consensus", "confocal"])]}
        for name, g in subsets.items():
            if g.y.nunique() < 2:
                continue
            a = np.mean([auc(gg.y, gg.score) for _, gg in g.groupby("seed")])
            rows.append({"set": src, "pipeline": p, "subset": name, "auc": a,
                         "n_images": g.image_id.nunique(), "n_malignant": int(g.drop_duplicates("image_id").y.sum())})
r4 = pd.DataFrame(rows)
r4.to_csv(os.path.join(OUT, "R4_subgrupos.csv"), index=False)
say("\n" + r4.pivot_table(index=["subset"], columns=["set", "pipeline"], values="auc").round(3).to_string())
say("\nn per subset:\n" + r4[r4["pipeline"] == "EfficientNet-B1"][["set", "subset", "n_images", "n_malignant"]].to_string(index=False))

with open(os.path.join(OUT, "resumen_revisores.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print(f"\nSaved in {OUT}/")
