# import
import os
import mygene
import numpy as np
import scanpy as sc
import pandas as pd
from pathlib import Path

import torch
import torch.nn as nn

from tqdm import tqdm
from datetime import datetime
from torch.utils.data import DataLoader, Dataset

## need to convert our data into numbers
# our expression data is numerical but the gene names are strings
# so how do encode the names as numbers so the model can be trained on one set 
# of genes, and then validated on a new set of genes
# --> use embeddings: represent each gene as a vector of a fixed length
# the vector reflects relationships between the genes

def get_gene_embeddings(path):
    # check is cached embeddings exist
    cache_path = Path(os.path.join(path, "gene_to_emb.pkl"))
    if os.path.exists(cache_path):
        return pd.read_pickle(cache_path)
    
    emb = pd.read_csv(Path(os.path.join(path, "ESM2/ESM2_emb.csv")), header=None)

    with open(Path(os.path.join(path, "ESM2/ESM2_genelist.txt")), 'r') as f:
        ids = [line.strip() for line in f]
    ids.remove('6248') # this gene was discontinued on ncbi 22-Oct-2026 and replaced w Gene ID: 84301

    # then we want a dictionary that maps gene IDs to gene embedding
    id_to_emb = {gene_id:emb.iloc[i].values for i, gene_id in enumerate(ids)}

    # use the mygene package for this
    mg = mygene.MyGeneInfo()
    res = mg.querymany(ids, scopes="entrezgene", fields="symbol", species='human')

    gene_to_id = {item["symbol"]: item["query"] for item in res}  # so we can use id_to_emb

    # finally map gene to emb through the two dictionaries
    gene_to_emb = {gene: id_to_emb[gene_to_id[gene]] for gene in gene_to_id}

    # cache the embeddings
    pd.to_pickle(gene_to_emb, cache_path)

    return gene_to_emb

RUN = datetime.now().strftime("%Y%m%d_%H%M%S")
RANDOM_SEED = 42
TRAIN_VAL_SPLIT = 0.8
HIDDEN_DIM = 512
MAX_EPOCHS = 10
BATCH_SIZE = 256

np.random.seed(RANDOM_SEED)

# define class for dataset
class PerturbationDataset(Dataset):
    def __init__(self, ctrl_expr, pert_genes, target_expr, gene_to_emb):
        self.ctrl_expr = torch.tensor(ctrl_expr, dtype=torch.float32)
        self.pert_genes = pert_genes
        self.target_expr = target_expr  # too large to convert to tensor in memory
        self.gene_to_emb = gene_to_emb

    def __len__(self):
        return len(self.pert_genes)  # to determine how long the dataset is

    def __getitem__(self, idx):  # this is ran every time a sample is called for training
        pert_gene = self.pert_genes[idx]
        pert_emb = torch.tensor(self.gene_to_emb[pert_gene], dtype=torch.float32)

        # need to convert to tensor here as the item is called
        target_expr = torch.from_numpy(self.target_expr[idx]).float()

        # want to randomly pick ctrl samples
        ctrl_idx = np.random.randint(0, self.ctrl_expr.size(0))
        ctrl_expr = self.ctrl_expr[ctrl_idx]

        return ctrl_expr, pert_emb, target_expr

# define the model class
class VirtualCellModel(nn.Module):
    def __init__(self, expr_dim, emb_dim, hidden_dim):
        super(VirtualCellModel, self).__init__()

        # first layer of the model
        # takes in the expr and emb vectors and outputs the hidden vector
        self.fc1 = nn.Linear(expr_dim + emb_dim, hidden_dim)

        # second layer/final layer
        # takes in the previous output hidden layer and upsamples back to expr
        self.fc2 = nn.Linear(hidden_dim, expr_dim)

    def forward(self, ctrl_expr, pert_emb):
        x = torch.cat([ctrl_expr, pert_emb], dim=1)  # concat the vectors for one large vector
        # relu as activation function
        x = torch.relu(self.fc1(x))  # then feed the vector into the first layer of nn
        pred_expr = self.fc2(x)  # then feed into last layer to get final prediction vector
        return pred_expr

# load data
print("Loading data...")
adata = sc.read_h5ad('data/adata_Training.h5ad')  # read the local file into adata

# will use the validation data as our testing data
adata_test = sc.read_h5ad('data/adata_Validation.h5ad')

# normalize and log transform the data
sc.pp.normalize_total(adata, target_sum=1e4)  # normalize the counts per cell to a total of 10,000 counts per cell
sc.pp.log1p(adata)  # log transform the data which is just ln(data + 1) to avoid taking the log of 0

# load gene embeddings
print("Loading gene embeddings...")
gene_to_emb = get_gene_embeddings("data")

# our validation data will be split from the training data
# 80% goes to training and 20% to val
# --> we want to split across perturbations/genes
# otherwise the model would see the same perturbations over and over again
genes = set(adata.obs.target_gene) - {"non-targeting"} # gives all perturbed genes
print(f"Total genes: {len(genes)}")

# filter for genes that have embeddings
# we only want to train on perturbations that we have embeddings for
genes = {gene for gene in genes if gene in gene_to_emb}
print(f"Genes with embeddings: {len(genes)}")

# sample 80% for training genes first, then take remaining genes for the validation set
train_genes = np.random.choice(list(genes), size=int(len(genes) * TRAIN_VAL_SPLIT), replace=False)
print(f"Train genes: {len(train_genes)}")
val_genes = list(set(genes) - set(train_genes))
print(f"Validation genes: {len(val_genes)}")

# also do a sample split to mark which sample is in which group
ctrl_idx = adata.obs.target_gene == "non-targeting"
train_idx = adata.obs.target_gene.isin(train_genes)
val_idx = adata.obs.target_gene.isin(val_genes)

X_ctrl = adata[ctrl_idx].X.toarray()  # control expression for the sample
pert_train = adata[train_idx].obs.target_gene.values  # list of the training samples (the 80%)
y_train = adata[train_idx].X.toarray()

pert_val = adata[val_idx].obs.target_gene.values
y_val = adata[val_idx].X.toarray()

# defining data loaders (train and val loaders)
train_dataset = PerturbationDataset(X_ctrl, pert_train, y_train, gene_to_emb)  # gene_to_emb because we don't want strings
val_dataset = PerturbationDataset(X_ctrl, pert_val, y_val, gene_to_emb)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)  # validation dataset should be consistent

# create model
model_config = {
    "expr_dim":X_ctrl.shape[1],
    "emb_dim": len(next(iter(gene_to_emb.values()))),
    "hidden_dim":HIDDEN_DIM,
}

# architecture
# expr + emb_dim -> hidden_dim -> expr_dim
#model = VirtualCellModel(expr_dim=expr_dim, emb_dim=emb_dim, hidden_dim=HIDDEN_DIM)
model = VirtualCellModel(**model_config)

# optimizer
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# loss
criterion = nn.L1Loss()

# epoch loop
for epoch in range(MAX_EPOCHS):
    # train loop
    train_loss = 0.0
    model.train()
    for batch_ctrl_expr, batch_pert_emb, batch_target_expr in tqdm(train_loader, desc=f"Epoch {epoch+1}/{MAX_EPOCHS}",leave=False):
        optimizer.zero_grad()

        # providing the model the batch control expression and perturbation, 
        # should give us back predicted expression
        pred_expr = model(batch_ctrl_expr, batch_pert_emb)

        loss = criterion(pred_expr, batch_target_expr)  # evaluate
        train_loss += loss.item() * batch_ctrl_expr.size(0) # running sum

        loss.backward()
        optimizer.step()

    train_loss /= len(train_loader.dataset)

    # val loop
    val_loss = 0.0
    model.eval()
    with torch.no_grad():
        for batch_ctrl_expr, batch_pert_emb, batch_target_expr in val_loader:

            pred_expr = model(batch_ctrl_expr, batch_pert_emb)
            
            loss = criterion(pred_expr, batch_target_expr)
            val_loss += loss.item() * batch_ctrl_expr.size(0)

    val_loss /= len(val_loader.dataset)

    print(f"Epoch {epoch+1}/{MAX_EPOCHS} - Train Loss: {train_loss:.4f} - Val Loss: {val_loss:.4f}")

    # save model checkpoint
    torch.save({
        "model_state_dict":model.state_dict(),
        "model_config":model_config}, 
        f"model_epoch_{RUN}.pth")

### test loop