"""9 Dec: gene-level leak check for the gene split: no phase-3 test protein may share an Ensembl gene, an identical nanoSPINS truth row or an
identical bulk row with any train/val protein (i.e. a split group must not span splits). Usage: check_leak_gene.py SPLIT_CSV"""
import sys
import pandas as pd
s = pd.read_csv(sys.argv[1]); bad = s.groupby("group").split.nunique().gt(1).sum()
print("gene-level leak check: groups spanning >1 split:", int(bad), flush=True); assert bad == 0
