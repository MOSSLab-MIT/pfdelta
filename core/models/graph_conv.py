import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.data import HeteroData
from torch_geometric.nn import GraphConv

from core.utils.registry import registry


@registry.register_model("graph_conv")
class GraphConvModel(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, n_layers: int):
        super().__init__()
        self.start_conv = GraphConv(in_dim, hidden_dim)
        self.layers = nn.ModuleList(
            [GraphConv(hidden_dim, hidden_dim) for _ in range(n_layers - 2)]
        )
        self.end_conv = GraphConv(hidden_dim, out_dim)

    def forward(self, data: HeteroData) -> Tensor:
        x = data["bus"].x[:, 4:10]
        edge_index = data["bus", "branch", "bus"].edge_index

        x = F.relu(self.start_conv(x, edge_index))
        for layer in self.layers:
            x = F.relu(layer(x, edge_index))
        return self.end_conv(x, edge_index)
