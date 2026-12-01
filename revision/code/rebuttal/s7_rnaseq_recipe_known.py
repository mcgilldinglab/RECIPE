"""T18 (30 Nov, user: known-protein RNA-seq model, notebook deliverables_round2/revised_figures_seed15/2511RNASEQ预测已知.ipynb cell 2): RECIPE on
bulk HEK293T RNA-seq for proteins seen in training (Supplementary Fig. S7a; source of S2c-f). Copied from that cell: x = log2(a293T-NC2 / median
+ 1), y = log2(NC3 / median + 1), all 7,132 proteins for training; evaluation on KD (x = a293T-KD2, y = KD3); NeuralNet (fc(1->32) + sequence
encoder(9216->32, GELU), GELU, SAGEConv(32 -> 1), ReLU; no pausing), all_sequence_outputsnew7132.npy, add_self_loops; Adam lr 1e-4, MSE,
<= 16,000 epochs, the checkpoint saved whenever the training R^2 (eval mode) improves, early stopping after 80 epochs without improvement.
Only change (user 30 Nov: the known-protein PPI changed, as in Figure 2): PPI = ppi_ebi_string_ppi3ensp_lr_IntAct_corummatrix4p_p.csv instead
of 9606ppi_matrix.csv. set_seed = the notebook's deterministic set_seed (2512rnasesqrecipe_banchmark.ipynb cell 8).
Also writes the predictions for every RNA-seq replicate (a293T-NC1..3, KD1..3; as the notebook's cell 10) for the S2 limma analyses.
Outputs (OUT_DIR): model.pth, predictions.csv, replicate_predictions.csv, metrics.json, train_log.csv.
Usage: s7_rnaseq_recipe_known.py SEED OUT_DIR"""
import json, os, random, sys
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F, torch.optim as optim
from scipy import sparse as sp
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import r2_score
from sklearn.metrics.pairwise import cosine_similarity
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
merged_df = pd.read_csv(D / '24077132kdncmergedf.csv'); merged_df['transcript_id'] = merged_df['transcript_id'].str.split('.').str[0]
merged_df2 = pd.read_csv(D / 'a293ts2newdedump.csv'); trans_order = merged_df['transcript_id'].tolist()
merged_df2_sorted = merged_df2[merged_df2['Geneid'].isin(trans_order)].set_index('Geneid').reindex(trans_order).reset_index()
merged_all = merged_df.merge(merged_df2_sorted, left_on='transcript_id', right_on='Geneid', how='left')
merged_all.columns = merged_all.columns.str.replace('s2', '', regex=False)
assert len(merged_all) == 7132
lg = lambda c: np.log2((merged_all[[c]].values / np.median(merged_all[[c]].values)) + 1)
all_sequence_outputsnew = np.load(D / 'all_sequence_outputsnew7132.npy')
ppi_matrix = sp.coo_matrix(pd.read_csv(D / 'ppi_ebi_string_ppi3ensp_lr_IntAct_corummatrix4p_p.csv').values)
edge_index, edge_weight = from_scipy_sparse_matrix(ppi_matrix.astype('float32'))
seq = torch.tensor(all_sequence_outputsnew, dtype=torch.float32)


def mk(xc, yc):
    d = Data(x=torch.tensor(lg(xc), dtype=torch.float32).view(-1, 1), edge_index=edge_index, edge_weight=edge_weight,
             y=torch.tensor(lg(yc), dtype=torch.float32).view(-1, 1), seq=seq)
    d.edge_index, d.edge_attr = add_self_loops(d.edge_index, d.edge_weight); return d


train_data, test_data = mk('a293T-NC2', 'NC3'), mk('a293T-KD2', 'KD3')


class NeuralNet(nn.Module):
    def __init__(self):
        super(NeuralNet, self).__init__()
        self.fc = nn.Linear(1, 32); self.encoder = nn.Sequential(nn.Linear(9216, 32), nn.GELU()); self.conv1 = SAGEConv(32, 1)

    def forward(self, data):
        x = F.gelu(self.fc(data.x.view(-1, 1)) + self.encoder(data.seq))
        return F.relu(self.conv1(x, data.edge_index))


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
neural_net = NeuralNet().to(device); optimizer = optim.Adam(neural_net.parameters(), lr=1e-4); criterion = nn.MSELoss()
num_epochs, early_stop_patience, best_train_r2, patience_counter, log = 16000, 80, -float('inf'), 0, []
train_data, test_data = train_data.to(device), test_data.to(device)
for epoch in range(num_epochs):
    neural_net.train(); optimizer.zero_grad()
    loss = criterion(neural_net(train_data).view(-1), train_data.y.view(-1)); loss.backward(); optimizer.step()
    neural_net.eval()
    with torch.no_grad():
        train_r2 = r2_score(train_data.y.cpu().numpy(), neural_net(train_data).view(-1).cpu().numpy())
        test_r2 = r2_score(test_data.y.cpu().numpy(), neural_net(test_data).view(-1).cpu().numpy())
    log.append((epoch, float(loss), train_r2, test_r2))
    if train_r2 > best_train_r2:
        best_train_r2, best_epoch, patience_counter = train_r2, epoch, 0; torch.save(neural_net.state_dict(), OUT / 'model.pth')
    else:
        patience_counter += 1
        if patience_counter >= early_stop_patience:
            print("Early stopping triggered."); break
pd.DataFrame(log, columns=["epoch", "train_loss", "train_r2", "KD_r2"]).to_csv(OUT / "train_log.csv", index=False)

neural_net.load_state_dict(torch.load(OUT / 'model.pth', map_location=device)); neural_net.eval()
with torch.no_grad():
    p_nc = neural_net(train_data).view(-1).cpu().numpy(); p_kd = neural_net(test_data).view(-1).cpu().numpy()
    reps = {}
    for c in ["a293T-NC1", "a293T-NC2", "a293T-NC3", "a293T-KD1", "a293T-KD2", "a293T-KD3"]:
        d = mk(c, 'NC3').to(device); reps[c.replace("a293T-", "pred_")] = neural_net(d).view(-1).cpu().numpy()
y_nc, y_kd, r_kd = lg('NC3').ravel(), lg('KD3').ravel(), lg('a293T-KD2').ravel()


def met(t, p):
    return {"n": int(len(t)), "R2": float(r2_score(t, p)), "pearson_r": float(pearsonr(t, p)[0]), "spearman_r": float(spearmanr(t, p)[0]),
            "cosine_similarity": float(cosine_similarity(p.reshape(1, -1), t.reshape(1, -1))[0, 0])}


M = {"seed": SEED, "best_epoch": best_epoch, "best_train_r2": best_train_r2, "stopped_epoch": epoch, "ppi": "ppi_ebi_string_ppi3ensp_lr_IntAct_corummatrix4p_p.csv",
     "S7a_KD_all": met(y_kd, p_kd), "NC_all_train": met(y_nc, p_nc), "RNAseq_KD_all": met(y_kd, r_kd)}
json.dump(M, open(OUT / "metrics.json", "w"), indent=1)
pd.DataFrame({"transcript_id": merged_all.transcript_id, "y_NC": y_nc, "pred_NC": p_nc, "y_KD": y_kd, "pred_KD": p_kd, "rna_NC2": lg('a293T-NC2').ravel(),
              "rna_KD2": r_kd}).to_csv(OUT / "predictions.csv", index=False)
pd.DataFrame({"transcript_id": merged_all.transcript_id, **reps}).to_csv(OUT / "replicate_predictions.csv", index=False)
print(json.dumps({k: M[k] for k in ("best_epoch", "S7a_KD_all", "RNAseq_KD_all")}, indent=1))
