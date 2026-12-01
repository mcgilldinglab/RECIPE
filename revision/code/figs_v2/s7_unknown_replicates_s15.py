"""T18 (30 Nov, user: S3c-f RNA-seq panels from the unknown-protein RNA-seq model, seed 15): predictions of every RNA-seq replicate
(a293T-NC1..3, KD1..3) with the trained s7_rnaseq_recipe.py model (results/s7_rnaseq_recipe_oldppi/seed15/model.pth; original network
ppi_ebi_string_ppi3ensp_lr_IntAct_corummatrix4p_p.csv + self loops, no pausing). Model class, inputs and graph copied from
code/rebuttal/s7_rnaseq_recipe.py (x = log2(sample / median + 1)); eval mode, CPU. The split (train / val / test) of that run is kept.
Output (new folder): results/s7_rnaseq_recipe_oldppi_seed15_replicates/replicate_predictions.csv (+ split column).
Usage: s7_unknown_replicates_s15.py"""
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from scipy import sparse as sp
from torch_geometric.data import Data
from torch_geometric.nn import SAGEConv
from torch_geometric.utils import add_self_loops, from_scipy_sparse_matrix

D = Path("/scratch/luyingsu/recipe/from_A_rebuttal_final/my_project/data")
RUN = Path("/scratch/luyingsu/recipe/revision/server_b/results/s7_rnaseq_recipe_oldppi/seed15")
OUT = Path("/scratch/luyingsu/recipe/revision/server_b/results/s7_rnaseq_recipe_oldppi_seed15_replicates"); OUT.mkdir(parents=True, exist_ok=False)

merged_df = pd.read_csv(D / '24077132kdncmergedf.csv'); merged_df['transcript_id'] = merged_df['transcript_id'].str.split('.').str[0]
merged_df2 = pd.read_csv(D / 'a293ts2newdedump.csv'); trans_order = merged_df['transcript_id'].tolist()
merged_df2_sorted = merged_df2[merged_df2['Geneid'].isin(trans_order)].set_index('Geneid').reindex(trans_order).reset_index()
merged_all = merged_df.merge(merged_df2_sorted, left_on='transcript_id', right_on='Geneid', how='left')
merged_all.columns = merged_all.columns.str.replace('s2', '', regex=False)
assert len(merged_all) == 7132
lg = lambda c: np.log2((merged_all[[c]].values / np.median(merged_all[[c]].values)) + 1)  # noqa: E731
seq = torch.tensor(np.load(D / 'all_sequence_outputs7132.npy'), dtype=torch.float32)
ppi = sp.coo_matrix(pd.read_csv(D / 'ppi_ebi_string_ppi3ensp_lr_IntAct_corummatrix4p_p.csv'))
ei, ew = from_scipy_sparse_matrix(ppi.astype('float32')); ei, _ = add_self_loops(ei, ew)


class NeuralGraph(nn.Module):
    def __init__(self):
        super(NeuralGraph, self).__init__()
        self.fc_x = nn.Sequential(nn.Linear(1, 32), nn.BatchNorm1d(32), nn.GELU(), nn.Dropout(0.2))
        self.encoder = nn.Sequential(nn.Linear(9216, 32), nn.BatchNorm1d(32), nn.GELU(), nn.Dropout(0.2))
        self.fc = nn.Sequential(nn.Linear(32, 32), nn.BatchNorm1d(32), nn.GELU(), nn.Dropout(0.2))
        self.conv = SAGEConv(32, 32, aggr='sum')
        self.conv_activation = nn.Sequential(nn.BatchNorm1d(32), nn.GELU(), nn.Dropout(0.2))
        self.regressor = nn.Linear(32, 1); self.regressor_activation = nn.ReLU()

    def forward(self, data):
        x = self.fc_x(data.x) + self.encoder(data.seq); x = self.fc(x)
        z = self.conv_activation(self.conv(x, data.edge_index))
        return self.regressor_activation(self.regressor(z)), z


net = NeuralGraph(); net.load_state_dict(torch.load(RUN / "model.pth", map_location="cpu")); net.eval()
reps = {}
with torch.no_grad():
    for c in ["a293T-NC1", "a293T-NC2", "a293T-NC3", "a293T-KD1", "a293T-KD2", "a293T-KD3"]:
        d = Data(x=torch.tensor(lg(c), dtype=torch.float32).view(-1, 1), edge_index=ei); d.seq = seq
        reps[c.replace("a293T-", "pred_")] = net(d)[0].view(-1).numpy()
prev = pd.read_csv(RUN / "predictions.csv")
assert (prev.transcript_id.values == merged_all.transcript_id.values).all()
chk = np.abs(reps["pred_KD2"] - prev.pred_KD.values).max(); print("max |pred_KD2 - saved pred_KD| =", chk)   # GPU vs CPU check
assert chk < 1e-3
pd.DataFrame({"transcript_id": merged_all.transcript_id, "split": prev.split, **reps}).to_csv(OUT / "replicate_predictions.csv", index=False)
print("->", OUT / "replicate_predictions.csv")
