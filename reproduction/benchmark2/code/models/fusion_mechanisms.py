import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import to_dense_batch


class CrossAttention(nn.Module):
    def __init__(self, hidden_dim=512, num_heads=8, dropout=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        if self.head_dim * num_heads != hidden_dim:
            raise ValueError("hidden_dim must be divisible by num_heads")
        self.query = nn.Linear(hidden_dim, hidden_dim)
        self.key = nn.Linear(hidden_dim, hidden_dim)
        self.value = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.attn_dropout = nn.Dropout(dropout)
        self.output_dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, query, key_value, mask=None, query_batch=None, key_value_batch=None):
        original_dim = query.dim()
        query, query_mask = self._prepare_dense(query, query_batch)
        residual = query
        key_value, key_mask = self._prepare_dense(
            key_value,
            key_value_batch if key_value_batch is not None else query_batch,
        )
        batch_size, query_length, _ = query.shape
        key_length = key_value.size(1)
        projected_query = self.query(query)
        projected_key = self.key(key_value)
        projected_value = self.value(key_value)
        projected_query = projected_query.view(
            batch_size, query_length, self.num_heads, self.head_dim
        ).transpose(1, 2)
        projected_key = projected_key.view(
            batch_size, key_length, self.num_heads, self.head_dim
        ).transpose(1, 2)
        projected_value = projected_value.view(
            batch_size, key_length, self.num_heads, self.head_dim
        ).transpose(1, 2)
        scores = torch.matmul(projected_query, projected_key.transpose(-2, -1))
        scores = scores / math.sqrt(self.head_dim)
        if key_mask is not None:
            scores = scores.masked_fill(
                ~key_mask.unsqueeze(1).unsqueeze(2), float("-inf")
            )
        if mask is not None:
            scores = scores.masked_fill(~mask.bool(), float("-inf"))
        weights = self.attn_dropout(F.softmax(scores, dim=-1))
        output = torch.matmul(weights, projected_value)
        output = output.transpose(1, 2).contiguous().view(
            batch_size, query_length, self.hidden_dim
        )
        output = self.output_dropout(self.out_proj(output))
        if query_mask is not None:
            output = output.masked_fill(~query_mask.unsqueeze(-1), 0.0)
        output = self.norm(output + residual)
        return self._restore_sparse(output, query_mask, original_dim, query_batch)

    @staticmethod
    def _prepare_dense(tensor, batch_index):
        if tensor.dim() == 3:
            mask = torch.ones(
                tensor.size(0), tensor.size(1), dtype=torch.bool, device=tensor.device
            )
            return tensor, mask
        if batch_index is not None:
            return to_dense_batch(tensor, batch_index)
        mask = torch.ones(1, tensor.size(0), dtype=torch.bool, device=tensor.device)
        return tensor.unsqueeze(0), mask

    @staticmethod
    def _restore_sparse(tensor, mask, original_dim, batch_index):
        if original_dim == 3:
            return tensor
        if batch_index is not None and mask is not None:
            return tensor[mask]
        return tensor.squeeze(0)
