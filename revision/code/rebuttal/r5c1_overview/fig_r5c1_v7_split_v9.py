# T18 copy (30 Nov, letter v9): S27/S33 from the original-network runs (ORIG_MODE=single: Figure 3 models; ensemble: five seeds); held-out reference
# and the 32D / neocortex datasets from the same models; file tag fig3models / ensemble5. Otherwise identical to fig_r5c1_v7_split.py.
# v7 (T18, 11 Nov, user): v6 (no muscle) split into two figures - cells (human and mouse cell lines; R5C1) and tissues/organoids
# (human tissues and organoids, mouse tissues; R5C4). Data, QC, boxes and statistics unchanged; only the layout differs.
# v6 (T18, 11 Nov, user): copy of fig_r5c1_v5_add.py with human skeletal muscle removed; nothing else changed.
"""R5C1 v5 = v4 + new datasets (session luyingsu-67, user 7 Nov: "add the newly computed data that meet the requirements to
FigR5C1_overview_seed4_qc0.4"). Same rules as v4 (seed 4, QC Ribo-seq r >= 0.4 per sample, paired protein-level bootstrap per box).
Added: (1) the 8 new human lines (CL2 = results/r5c1_cl2_seed4_20261107, as v4 already supports); (2) mouse cell lines, paired:
32D Ribo-seq and 32D 80S monosome-seq of the Rbpms study vs the same study's whole-cell Input proteome
(external/rbpms_32d_hsc_20261107/results_seed4/{long.csv, boot.npz}); (3) mouse tissue: developing neocortex E12.5-P0 Ribo-seq
(Harnett 2022) vs the same laboratory's total-lysate proteome of the matching stage (Kraushar 2021; different animals, marked with a
dagger) (external/neocortex_harnett_20261107/results_seed4/{long.csv, boot.npz}). v4 itself is unchanged.
Original v4 docstring:
R5C1 v4 (user 7 Nov: same layout as FigR5C1_overview_r05.png, more cell lines): one box pair (RECIPE vs Ribo-seq) per dataset, dots =
cell lines / samples; Pearson r across proteins within each sample. RECIPE = the single Figure 3 Module A v2 model with seed 4 (user's
choice after the 8-seed comparison; to be disclosed) applied without retraining; all values from that run (loaders of fig_r5c1_v3.py).
QC (QC_MIN_RIBO, default 0.4): samples whose Ribo-seq vs proteome r < 0.4 are removed (listed in the stats). Box P: paired protein-level
bootstrap of the Pearson r difference (B = 2,000 per sample; the box's samples averaged inside each resample); NA, P >= 0.05.
Cell-line dots: human panel = one line x reference proteome (CCLE / ProCan / deep, runs averaged); mouse panel = one line x proteome
(runs averaged); LCL = donors; hESC = time points; mESC = conditions. Held-out references = seed 4 on its own test proteins (KD).
Datasets are grouped as paired (Ribo-seq and proteome from the same samples / study) and unpaired (proteome from another lab or atlas,
or from other individuals). Dark outline = darker shade of each fill. US-Letter width, 7-pt Arial.
Usage: fig_r5c1_v4.py FIG_DIR STATS_DIR CAPTURE_DIR DEEP_DIR [CL2_DIR]"""
import os, sys
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
import numpy as np, pandas as pd  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

FIG, ST, CAP, DEEP = (Path(a) for a in sys.argv[1:5]); CL2 = Path(sys.argv[5]) if len(sys.argv) > 5 else None
for p in (FIG, ST):
    p.mkdir(parents=True, exist_ok=True)
QC = float(os.environ.get("QC_MIN_RIBO", "0.4")); MODE = os.environ["ORIG_MODE"]; SEED = {"single": "fig3models", "ensemble": "ensemble5"}[MODE]  # T18 v9: file tag
MA = Path("/scratch/luyingsu/recipe/revision/server_b/results/v2_reruns/pausefix/model_v2_freeze_20261021/module_A_reference_retrain")
B = CAP / "human"; TM = CAP / "tissue_more"; MU = CAP / "mouse_unpaired/long.csv"  # long tables written by the seed-4 run itself
for f in Path("/cvmfs/soft.computecanada.ca/gentoo/2023/x86-64-v3/usr/share/fonts/liberation-fonts").glob("LiberationSans-*.ttf"):
    font_manager.fontManager.addfont(str(f))
FS = 7
mpl.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans"],
                     "font.size": FS, "axes.titlesize": FS, "axes.labelsize": FS, "xtick.labelsize": FS, "ytick.labelsize": FS,
                     "legend.fontsize": FS, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})
C = {"RECIPE": "#C7B0C4", "RiboSeq": "#BFD2DF"}; DK = {"RECIPE": "#6E4E6B", "RiboSeq": "#3F6A88"}

# ---------------- capture units (per-sample bootstrap) ----------------
caps = {}
for t in ("human", "gse94982", "eef2", "mesc", "battle", "labwt", "mouse_panel", "tissue_more", "mouse_unpaired"):
    u = pd.read_csv(CAP / t / f"capture_{t}_units.csv"); bt = np.load(CAP / t / f"capture_{t}_boot.npy"); caps[t] = (u, bt)
caps["deep"] = (pd.read_csv(DEEP / "capture_deep_units.csv"), np.load(DEEP / "capture_deep_boot.npy"))
if CL2 is not None:
    u = pd.read_csv(CL2 / "capture_cl2_units.csv"); keep = u.new_line.astype(bool).to_numpy()
    caps["cl2"] = (u[keep].reset_index(drop=True), np.load(CL2 / "capture_cl2_boot.npy")[keep])


def heldout(sp, label):
    """seed-4 model on its own test proteins (KD): Pearson r and paired protein bootstrap, registered as a capture"""
    # T18 v9: held-out reference = the original-network models; single = Figure 3 models (human published 15, mouse retrained 32);
    # ensemble = test proteins of the five retrained seeds 0 1 8 12 48 pooled (each protein predicted by the model that withheld it)
    P = Path("/scratch/luyingsu/recipe/revision/server_b/results/v2_reruns/pausefix")
    fs = ([P / "moduleA_published_orig/human/seed15/predictions.csv"] if sp == "human" else [P / "moduleA_retrain_orig/mouse/seed32/predictions.csv"]) if MODE == "single" \
        else [P / f"moduleA_retrain_orig/{sp}/seed{s_}/predictions.csv" for s_ in (0, 1, 8, 12, 48)]
    d = pd.concat([pd.read_csv(f) for f in fs]); d = d[d.split == "test"]
    y, a, b = d.y_true_KD.to_numpy(float), d.recipe_KD.to_numpy(float), d.ribo_raw_KD.to_numpy(float); n = len(d)
    rg = np.random.default_rng(0); bt = np.empty(2000)
    for t_ in range(2000):
        j = rg.integers(0, n, n); bt[t_] = np.corrcoef(a[j], y[j])[0, 1] - np.corrcoef(b[j], y[j])[0, 1]
    ra, rb = np.corrcoef(a, y)[0, 1], np.corrcoef(b, y)[0, 1]
    caps[f"ref_{sp}"] = (pd.DataFrame([{"RECIPE_r": ra, "RiboSeq_r": rb}]), bt[None, :])
    return pd.DataFrame([{"entry": label, "sample": f"seed{SEED}", "RECIPE": ra, "RiboSeq": rb, "n_genes": n, "cap": f"ref_{sp}", "cap_row": 0}])


def attach(df, tag):
    """match each sample to its capture unit by the (RECIPE r, Ribo-seq r) pair -> P_boot and the bootstrap row index"""
    u, bt = caps[tag]; ix = []
    for a, b in zip(df.RECIPE, df.RiboSeq):
        k = np.flatnonzero(np.isclose(u.RECIPE_r, a, rtol=0, atol=1e-7) & np.isclose(u.RiboSeq_r, b, rtol=0, atol=1e-7))
        ix.append(int(k[0]) if len(k) else -1)
    df = df.assign(cap=tag, cap_row=ix)
    miss = (df.cap_row < 0).sum()
    if miss: print(f"[warn] {tag}: {miss} samples without capture match", flush=True)
    return df


def long(f, keep, entry, sample="unit", tag=None):
    d = pd.read_csv(f); d = keep(d); d = d[d.method.isin(["RECIPE", "RiboSeq"])].copy()
    d["entry"] = entry(d) if callable(entry) else entry; d["sample"] = d[sample].astype(str) if isinstance(sample, str) else sample(d)
    w = d.pivot_table(index=["entry", "sample"], columns="method", values="pearson").reset_index()
    ng = d[d.method == "RECIPE"].groupby(["entry", "sample"]).n_genes.first().reset_index()
    w = w.merge(ng, on=["entry", "sample"])
    return attach(w, tag) if tag else w.assign(cap=None, cap_row=-1)


A = lambda name: (lambda d: d[d.analysis == name])


def hesc_entry(course):
    def f(d):
        day = d.unit.str.extract(r"Day(\d+)")[0].astype(int)
        if course == "cardio":
            return np.select([day == 0, day <= 8], ["hESC", "Cardiac intermediates"], "Cardiomyocyte")
        return np.select([day == 0, day <= 6], ["hESC", "Pancreatic intermediates"], "Pancreatic endocrine")
    return f


rows = []
rows.append((0, "ref", heldout("human", "HEK293T (held-out)")))
rows.append((0, "cells", long(B / "celllines_long.csv", lambda d: d[d.analysis.isin(["across_protein_CCLE_summedSN", "across_protein_ProCan"])],
                              lambda d: d.unit, sample=lambda d: d.analysis.str.replace("across_protein_", ""), tag="human")))
for ck in ("deep", "cl2"):
    if ck in caps:
        x = caps[ck][0].rename(columns={"line": "entry", "proteome": "sample", "RECIPE_r": "RECIPE", "RiboSeq_r": "RiboSeq"})
        x = x.assign(cap=ck, cap_row=np.arange(len(x)))[["entry", "sample", "RECIPE", "RiboSeq", "n_genes", "cap", "cap_row"]]
        rows.append((0, "cells", x))
rows.append((0, "cells", long(CAP / "battle/battle_long.csv", A("across_protein"), "LCL", tag="battle")))
for course, fn in (("cardio", "hesc_cardio_long.csv"), ("ph", "hesc_ph_long.csv")):
    t = long(B / fn, A("across_protein"), hesc_entry(course), tag="human"); t["sample"] = course + "_" + t["sample"]; rows.append((0, "cells", t))
rows.append((1, "ref", heldout("mouse", "C18-4 (held-out)")))
rows.append((1, "cells", long(CAP / "mesc/mesc_long.csv", A("across_protein"), "mESC", tag="mesc")))
rows.append((1, "cells", long(CAP / "mouse_panel/bb_mouse_panel_long.csv", lambda d: d[d.unit != "line_mean"], lambda d: d.line,
                              sample=lambda d: d.unit + "|" + d.proteome, tag="mouse_panel")))
H = "Human tissue / organoid"; M = "Mouse tissue"
kae = long(TM / "kaessmann_long.csv", A("across_protein"), "x", tag="tissue_more")
kae["entry"] = kae["sample"].str.extract(r"human_(\w+?)_ribo")[0].str.capitalize(); rows.append((2, H, kae))
rows.append((2, H, long(B / "chothani_long.csv", A("across_protein"), lambda d: d.unit.str.split("_").str[0] + " (Chothani)", tag="human")))
rows.append((2, H, long(B / "hcc_long.csv", A("across_protein"), lambda d: np.where(d.group == "tumor", "HCC tumour", "HCC normal"), tag="human")))
for s, lab in (("breast", "Breast"), ("oscc", "Oral"), ("ptc", "Thyroid")):
    rows.append((2, H, long(TM / f"{s}_long.csv", A("across_protein"),
                            lambda d, lab=lab: np.where(d.group == "tumour", f"{lab} tumour", f"{lab} normal"), tag="tissue_more")))
# rows.append((2, H, long(TM / "muscle_long.csv", A("across_protein"), "Muscle", tag="tissue_more")))  # v6 (user 11 Nov): skeletal muscle removed
rows.append((2, H, long(B / "brainorg_long.csv", A("across_protein"), "Cerebral organoid", tag="human")))
rows.append((2, H, long(B / "snca_long.csv", A("across_protein"), "Midbrain organoid", tag="human")))
g = long(CAP / "gse94982/gse94982_long.csv", A("across_protein"), lambda d: d.unit.str.replace(r"_rep\d", "", regex=True), tag="gse94982")
g["entry"] = g.entry.str.split("_").str[1] + " " + g.entry.str.split("_").str[0]; rows.append((2, M, g))
rows.append((2, M, long(CAP / "eef2/eef2_long.csv", A("across_protein"), "Liver (Eef2)", tag="eef2")))
rows.append((2, M, long(MU, lambda d: d[(d.analysis == "across_protein_P42") & d.tissue.isin(["Heart", "Kidney", "Lung", "Retina"])],
                        lambda d: d.tissue + " P42", tag="mouse_unpaired")))
rows.append((2, M, long(CAP / "labwt/labwt_long.csv", A("across_protein_WT_single"), "Lab WT tissue", tag="labwt")))

D = pd.concat([f.assign(row=r, group=gp) for r, gp, f in rows], ignore_index=True)
PAIRED = {"HEK293T (held-out)", "LCL", "hESC", "Cardiac intermediates", "Cardiomyocyte", "Pancreatic intermediates", "Pancreatic endocrine",
          "C18-4 (held-out)", "mESC", "Ba/F3", "Brain E15.5", "Liver E15.5", "Brain P42", "Liver P42", "Liver (Eef2)", "Cerebral organoid",
          "Midbrain organoid"}



# ---------------- v5: new datasets (seed-4 runs with their own bootstrap arrays) ----------------
EXT = Path("/scratch/luyingsu/recipe/external")


def build_new(tag, d, key, entry, bootfile):
    bz = np.load(bootfile); d = d[d.method.isin(["RECIPE", "RiboSeq"])].copy(); d["key"] = key(d); d["entry"] = entry(d)
    w = d.pivot_table(index=["entry", "key"], columns="method", values="pearson").reset_index()
    w = w.merge(d[d.method == "RECIPE"][["key", "n_genes"]].drop_duplicates("key"), on="key")
    caps[tag] = (w.rename(columns={"RECIPE": "RECIPE_r", "RiboSeq": "RiboSeq_r"}), np.vstack([bz[k] for k in w.key]))
    return w.assign(sample=w.key, cap=tag, cap_row=np.arange(len(w)))[["entry", "sample", "RECIPE", "RiboSeq", "n_genes", "cap", "cap_row"]]


RB = EXT / f"rbpms_32d_hsc_20261107/results_oldppi_{MODE}"
rb = pd.read_csv(RB / "long.csv")
rbw = build_new("rbpms32d", rb, lambda d: d.library + "|" + d.unit,
                lambda d: np.where(d.library == "Ribo-seq", "32D Ribo-seq (Rbpms)", "32D 80S-seq (Rbpms)"), RB / "boot.npz")
CX = EXT / f"neocortex_harnett_20261107/results_oldppi_{MODE}"
cx = pd.read_csv(CX / "long.csv"); cx = cx[cx.analysis == "across_protein"]
cxw = build_new("neocortex", cx, lambda d: "across|" + d.unit, lambda d: pd.Series("Neocortex\u2020", index=d.index), CX / "boot.npz")
D = pd.concat([D, rbw.assign(row=1, group="cells"), cxw.assign(row=2, group=M)], ignore_index=True)

# ---------------- boxes ----------------
D["box"] = D.entry
cellrows = D.row.isin([0, 1]) & (D.group == "cells")
hum_panel = (D.row == 0) & D.cap.isin(["human", "deep", "cl2"]) & D["sample"].isin(["CCLE_summedSN", "ProCan", "Deep_EPROT19"])
D.loc[hum_panel, "box"] = "Cell lines (" + D.loc[hum_panel, "sample"].map({"CCLE_summedSN": "CCLE", "ProCan": "ProCan", "Deep_EPROT19": "deep"}) + ")"
mp = (D.row == 1) & (D.cap == "mouse_panel")
D.loc[mp, "line"] = D.loc[mp, "entry"]; D.loc[mp, "box"] = "Cell lines / primary cells"
D.loc[hum_panel, "line"] = D.loc[hum_panel, "entry"]
D["qc"] = D.RiboSeq >= QC
BOXES = {  # row: [(box, paired, panel)]
    0: [("HEK293T (held-out)", True), ("LCL", True), ("hESC", True), ("Cardiac intermediates", True), ("Cardiomyocyte", True),
        ("Pancreatic intermediates", True), ("Pancreatic endocrine", True),
        ("Cell lines (CCLE)", False), ("Cell lines (ProCan)", False), ("Cell lines (deep)", False)],
    1: [("Cerebral organoid", True), ("Midbrain organoid", True), ("Liver", False), ("HCC normal", False), ("HCC tumour", False),
        ("Brain", False), ("Testis", False), ("Brain (Chothani)", False), ("Fat (Chothani)", False), ("Breast normal", False), ("Breast tumour", False),
        ("Oral normal", False), ("Oral tumour", False), ("Thyroid normal", False), ("Thyroid tumour", False)],
    2: [("C18-4 (held-out)", True), ("mESC", True), ("Ba/F3", True), ("32D Ribo-seq (Rbpms)", True), ("32D 80S-seq (Rbpms)", True),
        ("Cell lines / primary cells", False),
        ("Brain E15.5", True), ("Liver E15.5", True), ("Brain P42", True), ("Liver P42", True), ("Liver (Eef2)", True), ("Neocortex\u2020", True),
        ("Heart P42", False), ("Kidney P42", False), ("Lung P42", False), ("Retina P42", False), ("Lab WT tissue", False)],
}
# Ba/F3 is the paired (same-study) line of the mouse panel: its own box; the other panel lines form the panel box
D.loc[mp & (D.entry == "Ba/F3"), "box"] = "Ba/F3"
MOUSE_CELLS = {"C18-4 (held-out)", "mESC", "Ba/F3", "32D Ribo-seq (Rbpms)", "32D 80S-seq (Rbpms)", "Cell lines / primary cells"}  # row 2: mouse cell lines | mouse tissues
TITLE = {0: "Human cell lines (HEK293T model)", 1: "Human tissues and organoids (HEK293T model)", 2: ("Mouse cell lines (C18-4 model)", "Mouse tissues (C18-4 model)")}
LAB = {"HEK293T (held-out)": "HEK293T\nheld-out", "C18-4 (held-out)": "C18-4\nheld-out", "Cardiac intermediates": "Cardiac\nintermed.",
       "Pancreatic intermediates": "Pancreatic\nintermed.", "Pancreatic endocrine": "Pancreatic\nendocrine", "Cardiomyocyte": "Cardio-\nmyocyte",
       "Cell lines (CCLE)": "Cell lines\n(CCLE)", "Cell lines (ProCan)": "Cell lines\n(ProCan)", "Cell lines (deep)": "Cell lines\n(deep)",
       "Cell lines / primary cells": "Cell lines /\nprimary cells", "Cerebral organoid": "Cerebral\norganoid", "Midbrain organoid": "Midbrain\norganoid",
       "Brain (Chothani)": "Brain\n(Chothani)", "Fat (Chothani)": "Fat\n(Chothani)", "Liver (Eef2)": "Liver\n(Eef2)", "32D Ribo-seq (Rbpms)": "32D", "32D 80S-seq (Rbpms)": "32D\n80S-seq", "Neocortex\u2020": "Neo-\ncortex\u2020", "Lab WT tissue": "Lab WT\ntissue"}


def box_stats(w):
    d = np.mean([caps[c][1][i] for c, i in zip(w.cap, w.cap_row)], axis=0)
    return float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))


def ptxt(p):
    if not p < 0.05: return "NA"
    if p < 1e-3: return "$P$ < 0.001"
    return f"$P$ = {p:.2g}"


rows_out, removed = [], []
rng = np.random.default_rng(0)
ITEMS = {}
for r in range(3):
    items = []
    for bx, paired in BOXES[r]:
        w = D[(D.box == bx)]
        if bx in ("Liver", "Brain", "Testis"): w = w[w.row == 2]
        if bx.startswith("Cell lines (") or bx == "Cell lines / primary cells":  # dot = line x proteome (runs averaged)
            w = w.assign(key=w.line + "|" + (w["sample"].str.split("|").str[-1] if bx.startswith("Cell lines /") else w["sample"]))
        else:
            w = w.assign(key=w["sample"].astype(str) + "|" + w.entry)
        rm = w[~w.qc]; removed += [{"box": bx, "sample": k, "RiboSeq_r": v} for k, v in zip(rm.key, rm.RiboSeq)]
        w = w[w.qc]
        if not len(w): continue
        dots = w.groupby("key")[["RECIPE", "RiboSeq"]].mean()
        p = box_stats(w)
        items.append((bx, paired, w, dots, p))
        part = "cells" if (r == 0 or (r == 2 and bx in MOUSE_CELLS)) else "tissues"
        rows_out.append({"figure": part, "row": r, "box": bx, "paired": paired, "n_dots": len(dots), "n_samples": len(w), "n_removed_qc": len(rm),
                         "RECIPE_median": dots.RECIPE.median(), "RiboSeq_median": dots.RiboSeq.median(), "RECIPE_mean": dots.RECIPE.mean(),
                         "RiboSeq_mean": dots.RiboSeq.mean(), "dots_RECIPE_higher": int((dots.RECIPE > dots.RiboSeq).sum()), "P_boot": p,
                         "proteins_min": int(w.n_genes.min()), "proteins_max": int(w.n_genes.max())})
    ITEMS[r] = items
PANELS = {"cells": [("Human cell lines (HEK293T model)", ITEMS[0]), ("Mouse cell lines and primary cells (C18-4 model)", [it for it in ITEMS[2] if it[0] in MOUSE_CELLS])],
          "tissues": [("Human tissues and organoids (HEK293T model)", ITEMS[1]), ("Mouse tissues (C18-4 model)", [it for it in ITEMS[2] if it[0] not in MOUSE_CELLS])]}
tag = f"_qc{QC:g}" if QC else ""
for part, panels in PANELS.items():
    nmax = max(len(g) for _, g in panels)
    fig = plt.figure(figsize=(7.0, 5.6))
    gs = fig.add_gridspec(2, 1, hspace=0.75, left=0.075, right=0.995, top=0.93, bottom=0.10)
    for r, (tt, grp) in enumerate(panels):
        sub = gs[r].subgridspec(1, 2, width_ratios=[len(grp) + 0.4, nmax - len(grp) + 1e-6], wspace=0.0)
        ax = fig.add_subplot(sub[0])
        for i, (bx, paired, w, dots, p) in enumerate(grp):
            for j, m in enumerate(("RECIPE", "RiboSeq")):
                pos = i + (j - 0.5) * 0.38; c = DK[m]
                ax.boxplot(dots[m], positions=[pos], widths=0.32, patch_artist=True, showfliers=False,
                           boxprops={"facecolor": C[m], "edgecolor": c, "lw": 0.6}, medianprops={"color": c, "lw": 0.8},
                           whiskerprops={"color": c, "lw": 0.6}, capprops={"color": c, "lw": 0.6})
                ax.scatter(pos + rng.uniform(-0.07, 0.07, len(dots)), dots[m], s=2, color=c, lw=0, zorder=3)
            top = dots.max().max(); s = ptxt(p)
            col = "black" if s == "NA" else DK["RECIPE" if (w.RECIPE - w.RiboSeq).mean() > 0 else "RiboSeq"]  # colour = better method
            ax.text(i, top + 0.025, s.replace(" = ", " =\n").replace(" < ", " <\n"), ha="center", va="bottom", fontsize=FS, linespacing=0.9, color=col)
        ax.set_xticks(range(len(grp)), [f"{LAB.get(b, b.replace(' ', chr(10), 1))}\n(n = {len(d)})" for b, _, _, d, _ in grp], fontsize=FS)
        ax.tick_params(axis="x", length=0, pad=2)
        ax.set_xlim(-0.6, len(grp) - 0.4); ax.set_ylim(0, 1.0); ax.set_yticks(np.arange(0, 1.01, 0.2)); ax.set_ylabel("Pearson r")
        ax.spines[["top", "right"]].set_visible(False)
        pr = [g[1] for g in grp]; npair = sum(pr)
        if 0 < npair < len(grp):  # paired | unpaired divider
            ax.axvline(npair - 0.5, color="grey", lw=0.5, ls=":")
            ax.text((npair - 1) / 2, 1.0, "Paired", ha="center", va="top", fontsize=FS)
            ax.text(npair + (len(grp) - npair - 1) / 2, 1.0, "Unpaired", ha="center", va="top", fontsize=FS)
        else:
            ax.text((len(grp) - 1) / 2, 1.0, "Paired" if npair else "Unpaired", ha="center", va="top", fontsize=FS)
        ax.set_title(tt, loc="left", fontsize=FS, fontweight="bold", pad=4)
        ax.text(-0.06 * nmax / len(grp), 1.12, "ab"[r], transform=ax.transAxes, fontsize=10, fontweight="bold")
    fig.legend(handles=[Patch(facecolor=C[m], edgecolor=DK[m], lw=0.6, label=l) for m, l in (("RECIPE", "RECIPE"), ("RiboSeq", "Ribo-seq"))],
               loc="upper right", ncol=2, frameon=False, bbox_to_anchor=(0.995, 0.998))
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"FigR5C1_{part}_seed{SEED}{tag}.{ext}", dpi=600 if ext == "png" else None)
    plt.close(fig)
R = pd.DataFrame(rows_out); R.to_csv(ST / f"overview_seed{SEED}{tag}_boxes.csv", index=False)
pd.DataFrame(removed).to_csv(ST / f"overview_seed{SEED}{tag}_qc_removed.csv", index=False)
D.to_csv(ST / f"overview_seed{SEED}_samples.csv", index=False)
pd.set_option("display.width", 220); print(R.round(3).to_string()); print("QC removed:", len(removed))
