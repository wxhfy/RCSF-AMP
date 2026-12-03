import torch
import torch.nn as nn


class ActivityHead(nn.Module):
    def __init__(self, input_dim=1024, hidden_dim=512, output_dim=1, dropout=0.3):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x):
        return self.mlp(x)


class StructuralFeatureProjection(nn.Module):
    def __init__(self, scalar_dim=128, vector_dim=16, output_dim=512, stability_eps=1e-6):
        super().__init__()
        self.stability_eps = stability_eps
        self.vector_processor = nn.Sequential(
            nn.LayerNorm(vector_dim),
            nn.Linear(vector_dim, vector_dim),
            nn.GELU(),
            nn.LayerNorm(vector_dim),
        )
        self.projection = nn.Sequential(
            nn.Linear(scalar_dim + vector_dim, 256),
            nn.GELU(),
            nn.LayerNorm(256),
            nn.Dropout(0.3),
            nn.Linear(256, 512),
            nn.GELU(),
            nn.LayerNorm(512),
            nn.Dropout(0.3),
            nn.Linear(512, output_dim),
            nn.LayerNorm(output_dim),
        )
        self.residual_projection = nn.Linear(scalar_dim + vector_dim, output_dim)
        self.apply(self._init_linear)

    @staticmethod
    def _init_linear(module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight, gain=0.1)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

    def forward(self, scalar_features, vector_features):
        vector_norms = torch.linalg.norm(vector_features, dim=-1, ord=2)
        vector_norms = torch.tanh(vector_norms / 100.0) * 100.0
        vector_norms = torch.where(
            torch.isfinite(vector_norms),
            vector_norms,
            torch.zeros_like(vector_norms),
        )
        vector_norms = torch.where(
            vector_norms < self.stability_eps,
            torch.full_like(vector_norms, self.stability_eps),
            vector_norms,
        )
        vector_features = self.vector_processor(vector_norms)
        combined = torch.cat([scalar_features, vector_features], dim=-1)
        return self.projection(combined) + self.residual_projection(combined)
