import torch.nn as nn


class ESMProjectionHead(nn.Module):
    """Project per-residue sequence embeddings to the shared hidden width."""

    def __init__(self, in_dim=2560, out_dim=512):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(in_features=in_dim, out_features=out_dim),
            nn.LayerNorm(normalized_shape=out_dim),
            nn.GELU(),
        )

    def forward(self, x):
        return self.projection(x)
