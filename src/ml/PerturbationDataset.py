import torch
import numpy as np
from torch.utils.data import Dataset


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
        ctrl_idx = torch.randint(0, self.ctrl_expr.shape[0], (1,)).item()  # randomly pick a control sample
        ctrl_expr = self.ctrl_expr[ctrl_idx]

        return ctrl_expr, pert_emb, target_expr
