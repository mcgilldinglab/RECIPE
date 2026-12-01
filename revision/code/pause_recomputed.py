"""Corrected pausing input (user decision 2026-10-26): with RECIPE_PAUSE=recomputed, the bulk pausing columns are replaced by the
counts recomputed from the Ribo-seq BAMs with one definition for both species and conditions (pause_tau_sweep_20261021, tau = 3.3):
NC pause = mean of NC1/NC2, KD pause = mean of KD1/KD2. This removes the human NC/KD label swap and the mouse KD column of unknown
origin (report 11).
RECIPE_PAUSE=original_mousekd (T18, 8 Nov): published columns, mouse KD replaced by C18-KD (see apply).
RECIPE_PAUSE=recomputed_nckd (T18, 8 Nov): as recomputed, but human NC/KD taken from the relabelled server-A files (see apply). Rows are matched by protein ID (version stripped) and must agree one to one."""
import os
from pathlib import Path

import pandas as pd

SWEEP = Path("/scratch/luyingsu/recipe/from_A_rebuttal_final/recipe_revision_data/pause_tau_sweep_20261021")
TAU = 3.3
NCKD = Path("/scratch/luyingsu/from_A_nckd_fix_20261108/data/pausing")  # md5 checked against its MD5SUMS (8 Nov)
ID_COL = {"human": "protein_x", "mouse": "protein_id_x"}


def enabled() -> bool:
    v = os.environ.get("RECIPE_PAUSE", "original")
    assert v in ("original", "recomputed", "recomputed_nckd", "original_mousekd"), f"RECIPE_PAUSE={v!r}"
    return v in ("recomputed", "recomputed_nckd", "original_mousekd")


def apply(df: pd.DataFrame, species: str, pause_nc: str, pause_kd: str) -> pd.DataFrame:
    if os.environ.get("RECIPE_PAUSE") == "original_mousekd":
        # T18 (8 Nov, user: back to the published table columns): human = the published High_Pause_Countsnc / _kd columns, unchanged (labels
        # correct, from_A_nckd_fix_20261108); mouse NC = published High_Pause_Countsc18nc, unchanged; only the mouse KD column (from the
        # Ribo-KO1/2 experiment, not C18-KD) is replaced by the C18-KD pausing (mean of KD1/KD2, tau 3.3; the published NC column equals
        # the same definition for NC1/NC2 in 98 % of proteins).
        if species == "human":
            return df
        c = pd.read_csv(SWEEP / f"{species}_pause_counts_by_tau.csv")
        a = df[ID_COL[species]].astype(str).str.split(".").str[0].to_numpy(); b = c["protein"].astype(str).str.split(".").str[0].to_numpy()
        assert len(a) == len(b) and (a == b).all(), f"{species}: pausing table rows do not match the data table"
        df = df.copy(); df[pause_kd] = c[[f"KD1_tau{TAU}", f"KD2_tau{TAU}"]].mean(1).to_numpy()
        return df
    c = pd.read_csv(SWEEP / f"{species}_pause_counts_by_tau.csv")
    a = df[ID_COL[species]].astype(str).str.split(".").str[0].to_numpy()
    b = c["protein"].astype(str).str.split(".").str[0].to_numpy()
    assert len(a) == len(b) and (a == b).all(), f"{species}: pausing table rows do not match the data table"
    df = df.copy()
    df[pause_nc] = c[[f"NC1_tau{TAU}", f"NC2_tau{TAU}"]].mean(1).to_numpy()
    df[pause_kd] = c[[f"KD1_tau{TAU}", f"KD2_tau{TAU}"]].mean(1).to_numpy()
    if species == "human" and os.environ.get("RECIPE_PAUSE") == "recomputed_nckd":
        # T18 (8 Nov, user): human from the relabelled server-A files (from_A_nckd_fix_20261108: the Ribo-seq fastq NC/KD names were
        # swapped upstream). Same values as the sweep columns with the keys swapped (checked: 100 % equal), now NC = mean(true NC1, NC2),
        # KD = mean(true KD1, KD2). Joined on version-stripped transcript ID, missing = 0. Mouse unchanged (C18-KD).
        t = df["transcript_id"].astype(str).str.split(".").str[0]
        def f(name):
            q = pd.read_csv(NCKD / f"human_{name}_pause.csv"); q["t"] = q.transcript_id_x.astype(str).str.split(".").str[0]
            return t.map(q.drop_duplicates("t").set_index("t").High_Pause_Counts).fillna(0).to_numpy(float)
        df[pause_nc] = (f("nc1") + f("nc2")) / 2
        df[pause_kd] = (f("kd1") + f("kd2")) / 2
    return df
