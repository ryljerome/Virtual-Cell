# import
import numpy as np
import scanpy as sc

from tqdm import tqdm
from datetime import datetime
from torch.utils.data import DataLoader

import torch
import torch.nn as nn
import torch.nn.functional as F

from ml.utils import get_gene_embeddings
from ml.utils import get_pseudobulks
from ml.PerturbationDataset import PerturbationDataset
from ml.VirtualCell import VirtualCell
from ml.eval import compute_baseline_metrics, loss_fn, pearson_diff_corr

## need to convert our data into numbers
# our expression data is numerical but the gene names are strings
# so how do encode the names as numbers so the model can be trained on one set 
# of genes, and then validated on a new set of genes
# --> use embeddings: represent each gene as a vector of a fixed length
# the vector reflects relationships between the genes


RUN = datetime.now().strftime("%Y%m%d_%H%M%S")
RANDOM_SEED = 42
TRAIN_VAL_SPLIT = 0.8
HIDDEN_DIM = 512
MAX_EPOCHS = 100000
PATIENCE = 8
BATCH_SIZE = 256
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # use gpu if available, otherwise use cpu

np.random.seed(RANDOM_SEED)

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
genes = sorted(set(adata.obs.target_gene) - {"non-targeting"}) # gives all perturbed genes
# ^^ making this sorted is important because we want to make sure that the train and val sets are consistent across runs
# ^^ sorted has an internal seed

print(f"Total genes: {len(genes)}")

# filter for genes that have embeddings
# we only want to train on perturbations that we have embeddings for
genes = [gene for gene in genes if gene in gene_to_emb]
print(f"Genes with embeddings: {len(genes)}")

# sample 80% for training genes first, then take remaining genes for the validation set
train_genes = np.random.choice(list(genes), size=int(len(genes) * TRAIN_VAL_SPLIT), replace=False)
print(f"Train genes: {len(train_genes)}")
val_genes = list(sorted(set(genes) - set(train_genes)))
print(f"Validation genes: {len(val_genes)}")

# also do a sample split to mark which sample is in which group
ctrl_idx = adata.obs.target_gene == "non-targeting"
train_idx = adata.obs.target_gene.isin(train_genes)
val_idx = adata.obs.target_gene.isin(val_genes)

# select for HVGs as gene expr won't change for most genes and this saves memory
train_data = adata[train_idx | ctrl_idx].copy()
sc.pp.highly_variable_genes(train_data, n_top_genes=2000)  # select top 2000 highly variable genes
hvgs = list(train_data.var_names[train_data.var.highly_variable])  # get the list of highly variable genes
adata = adata[:, hvgs]  # subset the original adata to only include the highly variable genes

X_ctrl = adata[ctrl_idx].X.toarray()  # control expression for the sample
mean_ctrl = X_ctrl.mean(axis=0, keepdims=True)  # instead of randomly picking a control sample, we can use the mean control expression as a baseline
# taking mean controls for things like life cycle, technical variation
pert_train, y_train = get_pseudobulks(adata, train_genes)  # get the pseudobulks for the training set
pert_val, y_val = get_pseudobulks(adata, val_genes)
del adata

# defining data loaders (train and val loaders)
train_dataset = PerturbationDataset(mean_ctrl, pert_train, y_train, gene_to_emb)  # gene_to_emb because we don't want strings
val_dataset = PerturbationDataset(mean_ctrl, pert_val, y_val, gene_to_emb)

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
#model = VirtualCell(expr_dim=expr_dim, emb_dim=emb_dim, hidden_dim=HIDDEN_DIM)
model = VirtualCell(**model_config).to(device)  # move model to device (gpu or cpu)

# start with same prediction as baseline
mean_expr = torch.tensor(y_train.mean(axis=0), dtype=torch.float32).to(device)  # mean expression across all training samples; used as a baseline for comparison
mean_ctrl = torch.tensor(mean_ctrl, dtype=torch.float32).to(device)  # mean control expression across all training samples; used as a baseline for comparison

# set bias of last layer to mean expression of training set so that the model starts with a reasonable prediction
with torch.no_grad():
    model.delta_net[-1].bias.copy_((mean_expr - mean_ctrl).squeeze(0))  # set bias to mean expression - mean control expression

# optimizer
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)  # AdamW optimizer with learning rate of 0.001 and weight decay of 0.00001

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)  
# whenever we have 3 consecutive epochs without improvement, reduce learning rate by a factor of 0.5 

# baseline
baseline_loss, baseline_corr = compute_baseline_metrics(val_loader, mean_expr, device)  # compute baseline metrics for validation set
print(f"Baseline Loss: {baseline_loss:.4f} - Baseline Pseudobulk Pearson: {baseline_corr:.4f}")


# epoch loop
best_val_loss = float('inf')
patience_counter = 0

for epoch in range(MAX_EPOCHS):
    # train loop
    train_loss = 0.0
    model.train()
    for batch_ctrl_expr, batch_pert_emb, batch_target_expr in tqdm(train_loader, desc=f"Epoch {epoch+1}/{MAX_EPOCHS}",leave=False):
        optimizer.zero_grad()

        batch_ctrl_expr = batch_ctrl_expr.to(device)
        batch_pert_emb = batch_pert_emb.to(device)
        batch_target_expr = batch_target_expr.to(device)

        # providing the model the batch control expression and perturbation, 
        # should give us back predicted expression
        pred_expr = model(batch_ctrl_expr, batch_pert_emb)

        loss = loss_fn(pred_expr, batch_target_expr, batch_ctrl_expr)  # evaluate
        train_loss += loss.item() * batch_ctrl_expr.size(0)  # running sum

        loss.backward()
        optimizer.step()

    train_loss /= len(train_loader.dataset)

    # val loop
    val_loss = 0.0
    val_corr = 0.0
    model.eval()
    with torch.no_grad():
        for batch_ctrl_expr, batch_pert_emb, batch_target_expr in val_loader:

            batch_ctrl_expr = batch_ctrl_expr.to(device)
            batch_pert_emb = batch_pert_emb.to(device)
            batch_target_expr = batch_target_expr.to(device)

            pred_expr = model(batch_ctrl_expr, batch_pert_emb)
            
            loss = loss_fn(pred_expr, batch_target_expr, batch_ctrl_expr)

            val_loss += loss.item() * batch_ctrl_expr.size(0)
            val_corr += pearson_diff_corr(pred_expr, batch_target_expr, batch_ctrl_expr) * batch_ctrl_expr.size(0)

    val_loss /= len(val_loader.dataset)
    val_corr /= len(val_loader.dataset)  # normalizing over all epochs

    print(f"Epoch {epoch+1}/{MAX_EPOCHS} - Train Loss: {train_loss:.4f} - Val Loss: {val_loss:.4f} - LR: {optimizer.param_groups[0]['lr']:.2e}")

    scheduler.step(val_loss)

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        patience_counter = 0
        # save model checkpoint
        torch.save({
        "model_state_dict": model.state_dict(),
        "model_config": model_config,
        "highly_variable_genes": hvgs},
        f"models/model_{RUN}.pth")
    else:
        patience_counter += 1
        if patience_counter >= PATIENCE:
            print(f"Early stopping at epoch {epoch+1} due to no improvement in validation loss for {PATIENCE} consecutive epochs.")
            break

