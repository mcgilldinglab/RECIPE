"""T18 (30 Nov, user: S7 (RNA-seq benchmark) must be updated because the known-protein PPI changed; RECIPE only, seeds 0 8 12 24 48):
RECIPE on bulk HEK293T RNA-seq, copied from code/2512rnasesqrecipe_banchmark.ipynb cell 8 (the author's RNA-seq training cell; = 2511RNASEQ预测
s0.ipynb cell 22): NeuralGraph (fc_x + sequence encoder + fc, SAGEConv(32, 32, aggr='sum'), BatchNorm/GELU/Dropout 0.2, ReLU output), no pausing
input, PPI = ppi_ebi_string_ppi3ensp_lr_IntAct_corummatrix4p_p.csv (the original network, now also the Figure 2 network) with add_self_loops,
x = log2(a293T-NC2 / median + 1), y = log2(NC3 / median + 1), split 75 / 16.7 / 8.3 % (train_test_split, random_state = seed), Adam lr 0.07, MSE,
early stopping on validation R^2 (patience 200, <= 3000 epochs), deterministic set_seed of the notebook. Unchanged.
Added (evaluation as the S7 legend: "trained on a subset of genes in DDX20-NC and evaluated on all proteins in DDX20-KD"; b "with evaluation
restricted to unmeasured proteins"): the best checkpoint is applied to KD (x = log2(a293T-KD2 / median + 1), y = log2(KD3 / median + 1));
metrics (R^2, Pearson r, Spearman r, cosine similarity) on all KD proteins (S7a) and on the KD values of the held-out test proteins (S7b), plus the
NC test proteins (the notebook's printout). The previous known-protein model (2512RNAPRO已知, 9606ppi_matrix.csv, simpler network) has no training
code on Nibi; both panels now come from this one model per seed.
Outputs (OUT_DIR): model.pth, predictions.csv (transcript, split, NC/KD truth and prediction, RNA-seq inputs), metrics.json, train_log.csv.
Usage: s7_rnaseq_recipe.py SEED OUT_DIR"""
import json, os, random, sys
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.optim as optim
from scipy import sparse as sp
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import r2_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from torch_geometric.data import Data
from torch_geometric.nn import SAGEConv
from torch_geometric.utils import add_self_loops, from_scipy_sparse_matrix

SEED, OUT = int(sys.argv[1]), Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=False)
D = Path("/scratch/luyingsu/recipe/from_A_rebuttal_final/my_project/data")


def set_seed(seed=0):
    print('seed = {}'.format(seed))
    os.environ['PYTHONHASHSEED'] = str(seed); os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
    os.environ['OMP_NUM_THREADS'] = '1'; os.environ['MKL_NUM_THREADS'] = '1'; torch.set_num_threads(1)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.enabled = False; torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True


set_seed(SEED)
# merged_all as in the notebook (cell 0 / cell 7): MS table + RNA-seq counts in transcript order, 's2' removed from the RNA-seq column names
merged_df = pd.read_csv(D / '24077132kdncmergedf.csv'); merged_df['transcript_id'] = merged_df['transcript_id'].str.split('.').str[0]
merged_df2 = pd.read_csv(D / 'a293ts2newdedump.csv'); trans_order = merged_df['transcript_id'].tolist()
merged_df2_sorted = merged_df2[merged_df2['Geneid'].isin(trans_order)].set_index('Geneid').reindex(trans_order).reset_index()
merged_all = merged_df.merge(merged_df2_sorted, left_on='transcript_id', right_on='Geneid', how='left')
merged_all.columns = merged_all.columns.str.replace('s2', '', regex=False)
assert len(merged_all) == 7132 and merged_all[['a293T-NC2', 'a293T-KD2']].notna().all().all()

all_sequence_outputsnew = np.load(D / 'all_sequence_outputs7132.npy')
ppi_matrix = pd.read_csv(D / 'ppi_ebi_string_ppi3ensp_lr_IntAct_corummatrix4p_p.csv'); ppi_matrix = sp.coo_matrix(ppi_matrix)
lg = lambda c: np.log2((merged_all[[c]].values / np.median(merged_all[[c]].values)) + 1)
X_cpm_log2, y_cpm_log2 = lg('a293T-NC2'), lg('NC3')
y = torch.tensor(y_cpm_log2, dtype=torch.float32).view(-1, 1); X = torch.tensor(X_cpm_log2, dtype=torch.float32).view(-1, 1)
sequence_embedding = torch.tensor(all_sequence_outputsnew, dtype=torch.float32)
edge_index, edge_weight = from_scipy_sparse_matrix(ppi_matrix.astype('float32'))
data = Data(x=X, edge_index=edge_index, edge_attr=edge_weight, y=y); data.seq = sequence_embedding
data.edge_index, data.edge_attr = add_self_loops(data.edge_index, data.edge_attr)
set_seed(SEED)
X_train, X_temp, y_train, y_temp, train_idx_X, temp_idx_X = train_test_split(X, y, np.arange(len(X)), test_size=0.25, random_state=SEED)
X_val, X_test, y_val, y_test, val_idx_X, test_idx_X = train_test_split(X_temp, y_temp, temp_idx_X, test_size=1/3, random_state=SEED)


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


device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
neural_net = NeuralGraph().to(device); optimizer = optim.Adam(neural_net.parameters(), lr=7e-2); criterion = nn.MSELoss(); data = data.to(device)
patience, num_epochs, patience_counter, best_val_r2, log = 200, 3000, 0, float('-inf'), []
for epoch in range(1, num_epochs + 1):
    neural_net.train(); optimizer.zero_grad(); out, z = neural_net(data)
    train_loss = criterion(out[train_idx_X], data.y[train_idx_X]).mean(); train_loss.backward(); optimizer.step()
    train_r2 = r2_score(data.y[train_idx_X].cpu().numpy(), out[train_idx_X].detach().cpu().numpy())
    neural_net.eval()
    with torch.no_grad():
        val_out, _ = neural_net(data)
        val_r2 = r2_score(data.y[val_idx_X].cpu().numpy(), val_out[val_idx_X].cpu().numpy())
        test_r2 = r2_score(data.y[test_idx_X].cpu().numpy(), val_out[test_idx_X].cpu().numpy())
    log.append((epoch, float(train_loss), train_r2, val_r2, test_r2))
    if val_r2 > best_val_r2:
        best_val_r2, best_epoch, patience_counter = val_r2, epoch, 0
        torch.save(neural_net.state_dict(), OUT / 'model.pth')
    else:
        patience_counter += 1
        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch}"); break
pd.DataFrame(log, columns=["epoch", "train_loss", "train_r2", "val_r2", "test_r2"]).to_csv(OUT / "train_log.csv", index=False)

# ---- evaluation of the best checkpoint on NC and KD
neural_net.load_state_dict(torch.load(OUT / 'model.pth', map_location=device)); neural_net.eval()
kd = Data(x=torch.tensor(lg('a293T-KD2'), dtype=torch.float32).view(-1, 1), edge_index=data.edge_index, y=torch.tensor(lg('KD3'), dtype=torch.float32).view(-1, 1)).to(device)
kd.seq = data.seq
with torch.no_grad():
    p_nc = neural_net(data)[0].view(-1).cpu().numpy(); p_kd = neural_net(kd)[0].view(-1).cpu().numpy()
y_nc, y_kd = y_cpm_log2.ravel(), lg('KD3').ravel()


def met(t, p):
    return {"n": int(len(t)), "R2": float(r2_score(t, p)), "pearson_r": float(pearsonr(t, p)[0]), "spearman_r": float(spearmanr(t, p)[0]),
            "cosine_similarity": float(cosine_similarity(p.reshape(1, -1), t.reshape(1, -1))[0, 0])}


split = np.full(len(y_nc), "train", dtype=object); split[val_idx_X] = "val"; split[test_idx_X] = "test"
M = {"seed": SEED, "best_epoch": best_epoch, "best_val_r2": best_val_r2, "ppi": "ppi_ebi_string_ppi3ensp_lr_IntAct_corummatrix4p_p.csv", "pausing": "none",
     "S7a_KD_all": met(y_kd, p_kd), "S7b_KD_test": met(y_kd[test_idx_X], p_kd[test_idx_X]), "NC_test": met(y_nc[test_idx_X], p_nc[test_idx_X]),
     "RNAseq_KD_all": met(y_kd, lg('a293T-KD2').ravel()), "RNAseq_KD_test": met(y_kd[test_idx_X], lg('a293T-KD2').ravel()[test_idx_X])}
json.dump(M, open(OUT / "metrics.json", "w"), indent=1)
pd.DataFrame({"transcript_id": merged_all.transcript_id, "split": split, "y_NC": y_nc, "pred_NC": p_nc, "y_KD": y_kd, "pred_KD": p_kd,
              "rna_NC2": lg('a293T-NC2').ravel(), "rna_KD2": lg('a293T-KD2').ravel()}).to_csv(OUT / "predictions.csv", index=False)
print(json.dumps({k: v for k, v in M.items() if k.startswith(("S7", "NC"))}, indent=1))
