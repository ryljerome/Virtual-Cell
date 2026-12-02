import torch
import torch.nn as nn


class VirtualCell(nn.Module):
    def __init__(self, expr_dim, emb_dim, hidden_dim):
        super(VirtualCell, self).__init__()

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
