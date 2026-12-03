import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import softmax
from torch_scatter import scatter
import math

def custom_grouped_softmax(logits: torch.Tensor, index: torch.Tensor, dim: int = 0) -> torch.Tensor:
    """
    An efficient, vectorized grouped softmax function for multi-head attention.

    Args:
        logits (torch.Tensor): Input logits tensor of shape [num_edges, num_heads].
        index (torch.Tensor): Grouping index tensor of shape [num_edges], indicating which node each edge belongs to.
        dim (int): The dimension along which to perform softmax.

    Returns:
        torch.Tensor: Group-wise softmaxed weights, same shape as logits.
    """
    if logits.dim() == 1:
        # Fallback to the standard PyG softmax for the 1D case.
        return softmax(logits, index)

    # Vectorized computation for the multi-head case to avoid loops.
    # 1. Stabilize by subtracting the max value within each group.
    max_vals = scatter(logits, index, dim=dim, reduce='max')[index]
    stable_logits = logits - max_vals
    
    # 2. Compute exponentiated values.
    exp_vals = torch.exp(stable_logits)
    
    # 3. Sum exponentiated values within each group.
    sum_exp = scatter(exp_vals, index, dim=dim, reduce='sum')[index]
    
    # 4. Normalize to get probabilities.
    return exp_vals / (sum_exp + 1e-12) # Add epsilon for numerical stability

class RelationalGATv3Conv(MessagePassing):
    """
    Relational Graph Attention Network v3 Convolutional Layer.
    Implements multi-head attention with edge-type specific transformations,
    temperature scaling, and an optional sequence-based bias.
    """

    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 heads: int = 8,
                 dropout: float = 0.1,
                 edge_dim: int = None,
                 concat: bool = True,
                 temperature: float = 1.0,
                 seq_bias_dim: int = None,
                 seq_bias_scale: float = 1.0,
                 plddt_bias_dim: int = None,
                 use_conf_gate: bool = True,
                 conf_gate_threshold: float = 50.0,
                 conf_gate_slope: float = 10.0,
                 edge_type_count: int = 2,
                 edge_conf_dim: int = 0,
                 edge_conf_in_base_attention: bool = True,
                 edge_conf_bias: bool = False,
                 edge_value_mode: str = "none",
                 edge_value_hidden: int = 64,
                 zero_init_edge_value: bool = False):
        super().__init__(aggr='add', node_dim=0)

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.heads = heads
        self.concat = concat
        self.temperature = temperature
        self.seq_bias_scale = float(seq_bias_scale)
        if self.seq_bias_scale < 0.0:
            raise ValueError("seq_bias_scale must be non-negative.")
        # Sender-side confidence gate: low-pLDDT nodes broadcast weakened messages.
        # Confidence is injected *inside* RGAT so noise from low-confidence residues
        # cannot contaminate neighbours during message passing (Codex review fix).
        self.use_conf_gate = bool(use_conf_gate)
        self.conf_gate_threshold = float(conf_gate_threshold)
        self.conf_gate_slope = float(conf_gate_slope)
        self.edge_type_count = max(1, int(edge_type_count))
        self.edge_conf_dim = max(0, int(edge_conf_dim))
        self.edge_conf_in_base_attention = bool(edge_conf_in_base_attention)
        self.edge_conf_bias_enabled = bool(edge_conf_bias)
        self.edge_value_mode = str(edge_value_mode)
        
        # Core attention projections
        self.lin_query = nn.Linear(in_channels, heads * out_channels)
        self.lin_key = nn.Linear(in_channels, heads * out_channels)
        self.lin_value = nn.Linear(in_channels, heads * out_channels)
        
        # Edge-type specific transformations
        if edge_dim is not None:
            # Assumes the final edge_type_count dims are a one-hot edge/relation type.
            edge_feature_dim = edge_dim - self.edge_type_count
            if self.edge_conf_dim > 0 and not self.edge_conf_in_base_attention:
                edge_feature_dim -= self.edge_conf_dim
            edge_feature_dim = max(0, int(edge_feature_dim))
            self.edge_type_encoders = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(edge_feature_dim, 32),
                    nn.ReLU(),
                    nn.Linear(32, heads)
                ) for _ in range(self.edge_type_count)
            ])

        if self.edge_conf_bias_enabled and self.edge_conf_dim > 0:
            self.edge_conf_bias_processor = nn.Sequential(
                nn.Linear(self.edge_conf_dim, heads * 16),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(heads * 16, heads),
                nn.Tanh(),
            )
        else:
            self.edge_conf_bias_processor = None

        value_input_dim = 0
        if edge_dim is not None and self.edge_value_mode == "all":
            value_input_dim = max(1, int(edge_dim - self.edge_type_count))
        elif self.edge_value_mode == "conf_adapter" and self.edge_conf_dim > 0:
            value_input_dim = self.edge_conf_dim
        if value_input_dim > 0:
            hidden = max(1, int(edge_value_hidden))
            self.edge_value_processor = nn.Sequential(
                nn.Linear(value_input_dim, hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, heads * out_channels),
            )
            if zero_init_edge_value:
                last = self.edge_value_processor[-1]
                if isinstance(last, nn.Linear):
                    nn.init.zeros_(last.weight)
                    nn.init.zeros_(last.bias)
        else:
            self.edge_value_processor = None

        # Processor for sequence feature bias
        if seq_bias_dim is not None and seq_bias_dim > 0:
            self.seq_bias_processor = nn.Sequential(
                nn.Linear(seq_bias_dim, heads * 16),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(heads * 16, heads),
                nn.Tanh()  # Constrain bias range to [-1, 1]
            )

        # Processor for pLDDT-based attention bias (Baseline 3)
        if plddt_bias_dim is not None and plddt_bias_dim > 0:
            self.plddt_bias_processor = nn.Sequential(
                nn.Linear(plddt_bias_dim, heads * 16),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(heads * 16, heads),
                nn.Tanh()  # Constrain bias range to [-1, 1]
            )
        else:
            self.plddt_bias_processor = None
        
        self.attn_dropout = nn.Dropout(dropout)
        self.reset_parameters()

    def reset_parameters(self):
        """Initializes model weights."""
        gain = nn.init.calculate_gain('relu')
        nn.init.xavier_normal_(self.lin_query.weight, gain=gain)
        nn.init.xavier_normal_(self.lin_key.weight, gain=gain)
        nn.init.xavier_normal_(self.lin_value.weight, gain=gain)
        
        if hasattr(self, 'edge_type_encoders'):
            for encoder in self.edge_type_encoders:
                for layer in encoder:
                    if isinstance(layer, nn.Linear):
                        nn.init.xavier_normal_(layer.weight, gain=gain)
        
        if hasattr(self, 'seq_bias_processor'):
            for layer in self.seq_bias_processor:
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_normal_(layer.weight, gain=gain * 0.1)

        if hasattr(self, 'plddt_bias_processor') and self.plddt_bias_processor is not None:
            for layer in self.plddt_bias_processor:
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_normal_(layer.weight, gain=gain * 0.1)

        if self.edge_conf_bias_processor is not None:
            for layer in self.edge_conf_bias_processor:
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_normal_(layer.weight, gain=gain * 0.1)

        if self.edge_value_processor is not None:
            zero_init = self.edge_value_mode == "conf_adapter"
            for idx, layer in enumerate(self.edge_value_processor):
                if isinstance(layer, nn.Linear):
                    if zero_init and idx == len(self.edge_value_processor) - 1:
                        continue
                    nn.init.xavier_normal_(layer.weight, gain=gain * 0.25)

    def forward(self, x, edge_index, edge_attr=None, seq_features=None, plddt_features=None,
                plddt_raw=None, sender_gate=None):
        """Forward pass.

        Args:
            x: node features [N, in_channels].
            edge_index: edge index [2, E].
            edge_attr: edge features.
            seq_features: optional sequence guidance per node (for seq_bias).
            plddt_features: optional projected pLDDT used as attention bias (baseline 3).
            plddt_raw: optional raw per-node pLDDT in [0, 100]. When provided and
                `use_conf_gate=True`, the sender-side confidence gate is applied
                to both attention logits (as additive log-bias) and message values.
            sender_gate: optional precomputed source-node gate in [0, 1].
        """
        # Project inputs into query, key, and value spaces for each head
        query = self.lin_query(x).view(-1, self.heads, self.out_channels)
        key = self.lin_key(x).view(-1, self.heads, self.out_channels)
        value = self.lin_value(x).view(-1, self.heads, self.out_channels)

        # Start message passing
        out = self.propagate(edge_index, query=query, key=key, value=value,
                             edge_attr=edge_attr, seq_features=seq_features,
                             plddt_features=plddt_features,
                             plddt_raw=plddt_raw,
                             sender_gate=sender_gate)

        # Concatenate or average the outputs of the attention heads
        if self.concat:
            out = out.view(-1, self.heads * self.out_channels)
        else:
            out = out.mean(dim=1)

        return out

    def message(self, query_i, key_j, value_j, edge_attr, seq_features_i, seq_features_j,
                index, plddt_features_i=None, plddt_features_j=None,
                plddt_raw_j=None, sender_gate_j=None):
        """Computes messages and attention weights for each edge."""
        # 1. Calculate raw attention scores
        scale = self.out_channels ** 0.5
        attention_logits = (query_i * key_j).sum(dim=-1) / scale

        # 2. Add bias from edge-type specific features
        if edge_attr is not None and hasattr(self, 'edge_type_encoders'):
            edge_type = torch.argmax(edge_attr[:, -self.edge_type_count:], dim=-1)
            edge_features = edge_attr[:, :-self.edge_type_count]
            edge_conf = None
            if self.edge_conf_dim > 0 and edge_features.size(-1) >= self.edge_conf_dim:
                edge_conf = edge_features[:, -self.edge_conf_dim:]
            edge_features_for_attention = edge_features
            if edge_conf is not None and not self.edge_conf_in_base_attention:
                edge_features_for_attention = edge_features[:, :-self.edge_conf_dim]

            edge_attention_modifiers = torch.zeros_like(attention_logits)
            for i in range(len(self.edge_type_encoders)):
                mask = (edge_type == i)
                if mask.any():
                    edge_attention_modifiers[mask] = self.edge_type_encoders[i](edge_features_for_attention[mask])

            attention_logits = attention_logits + edge_attention_modifiers
            if edge_conf is not None and self.edge_conf_bias_processor is not None:
                attention_logits = attention_logits + 0.1 * self.edge_conf_bias_processor(edge_conf)
        else:
            edge_features = None
            edge_conf = None

        # 3. Add bias from sequence features
        if seq_features_i is not None and hasattr(self, 'seq_bias_processor'):
            seq_diff = F.normalize(seq_features_i, p=2, dim=-1) - F.normalize(seq_features_j, p=2, dim=-1)
            seq_bias = self.seq_bias_scale * self.seq_bias_processor(seq_diff)
            attention_logits = attention_logits + 0.1 * seq_bias

        # 4. Add bias from pLDDT confidence features (Baseline 3)
        if plddt_features_i is not None and hasattr(self, 'plddt_bias_processor') and self.plddt_bias_processor is not None:
            plddt_bias = self.plddt_bias_processor(plddt_features_i)
            attention_logits = attention_logits + 0.1 * plddt_bias

        # 5. Sender-side confidence gate (NEW): suppress messages from low-pLDDT residues.
        sender_conf = None
        if self.use_conf_gate and plddt_raw_j is not None:
            plddt_j = plddt_raw_j
            if plddt_j.dim() > 1:
                plddt_j = plddt_j.view(-1)
            sender_conf = torch.sigmoid((plddt_j - self.conf_gate_threshold) / self.conf_gate_slope)
            sender_conf = sender_conf.clamp(min=1e-3, max=1.0)
            # Add log-bias to attention logits (sign-correct suppression).
            log_bias = torch.log(sender_conf + 1e-6).unsqueeze(-1)  # [E, 1]
            attention_logits = attention_logits + log_bias
        elif sender_gate_j is not None:
            sender_conf = sender_gate_j
            if sender_conf.dim() > 1:
                sender_conf = sender_conf.view(-1)
            sender_conf = sender_conf.clamp(min=1e-3, max=1.0)
            attention_logits = attention_logits + torch.log(sender_conf + 1e-6).unsqueeze(-1)

        # 6. Apply temperature and compute attention weights
        attention_weights = custom_grouped_softmax(attention_logits / self.temperature, index)
        attention_weights = self.attn_dropout(attention_weights)

        # 7. Weight values by attention; additionally damp message magnitude when
        #    sender confidence is low so that the propagated value cannot dominate
        #    even after softmax renormalisation.
        msg = value_j * attention_weights.unsqueeze(-1)
        if self.edge_value_processor is not None:
            if self.edge_value_mode == "all" and edge_features is not None:
                value_delta = self.edge_value_processor(edge_features).view(-1, self.heads, self.out_channels)
                msg = (value_j + value_delta) * attention_weights.unsqueeze(-1)
            elif self.edge_value_mode == "conf_adapter" and edge_conf is not None:
                value_delta = self.edge_value_processor(edge_conf).view(-1, self.heads, self.out_channels)
                msg = (value_j + value_delta) * attention_weights.unsqueeze(-1)
        if sender_conf is not None:
            msg = msg * sender_conf.view(-1, 1, 1)
        return msg

    def update_temperature(self, new_temperature: float):
        """Updates the temperature parameter."""
        self.temperature = max(0.1, new_temperature)


class ReliabilityContextualizedGATConv(MessagePassing):
    """EdgeGAT with pLDDT-derived edge context inside message passing."""

    def __init__(self, in_channels: int, out_channels: int, heads: int = 8,
                 dropout: float = 0.1, edge_dim: int = 10,
                 mode: str = "full", temperature: float = 1.0):
        super().__init__(aggr='add', node_dim=0)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.heads = heads
        self.edge_dim = edge_dim
        self.mode = mode
        self.temperature = temperature

        self.lin_query = nn.Linear(in_channels, heads * out_channels)
        self.lin_key = nn.Linear(in_channels, heads * out_channels)
        self.lin_value = nn.Linear(in_channels, heads * out_channels)
        self.lin_update = nn.Linear(in_channels, heads * out_channels)
        self.edge_type_encoders = nn.ModuleList([
            nn.Sequential(nn.Linear(edge_dim - 2, 32), nn.ReLU(), nn.Linear(32, heads))
            for _ in range(2)
        ])
        self.bias_mlp = nn.Sequential(
            nn.Linear(11, 32),
            nn.GELU(),
            nn.Linear(32, heads),
        )
        self.modulation_mlp = nn.Sequential(
            nn.Linear(11 + edge_dim + 1, 32),
            nn.GELU(),
            nn.Linear(32, heads),
        )
        self.attn_dropout = nn.Dropout(dropout)
        self._last_diag = {}
        self.reset_parameters()

    def reset_parameters(self):
        gain = nn.init.calculate_gain('relu')
        for layer in [self.lin_query, self.lin_key, self.lin_value, self.lin_update]:
            nn.init.xavier_normal_(layer.weight, gain=gain)
        for module in list(self.edge_type_encoders) + [self.bias_mlp, self.modulation_mlp]:
            for layer in module:
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_normal_(layer.weight, gain=gain * 0.5)

    def forward(self, x, edge_index, edge_attr=None, confidence=None):
        query = self.lin_query(x).view(-1, self.heads, self.out_channels)
        key = self.lin_key(x).view(-1, self.heads, self.out_channels)
        value = self.lin_value(x).view(-1, self.heads, self.out_channels)
        update = self.lin_update(x).view(-1, self.heads, self.out_channels)

        src, dst = edge_index[0], edge_index[1]
        if confidence is None:
            confidence = x.new_ones(x.size(0), 4)
        u_i = confidence[dst]
        u_j = confidence[src]
        p_i = u_i[:, 0:1]
        p_j = u_j[:, 0:1]
        conf_desc = torch.cat([u_i, u_j, (p_i - p_j).abs(), p_i * p_j, torch.minimum(p_i, p_j)], dim=-1)
        edge_sep = (src - dst).abs().to(x.dtype).view(-1, 1).clamp(max=128.0) / 128.0
        return self.propagate(
            edge_index,
            query=query,
            key=key,
            value=value,
            update=update,
            edge_attr=edge_attr,
            conf_desc=conf_desc,
            edge_sep=edge_sep,
        ).view(-1, self.heads * self.out_channels)

    def message(self, query_i, key_j, value_j, update_j, edge_attr, conf_desc, edge_sep, index):
        scale = self.out_channels ** 0.5
        attention_logits = (query_i * key_j).sum(dim=-1) / scale

        if edge_attr is not None:
            edge_type = torch.argmax(edge_attr[:, -2:], dim=-1)
            edge_features = edge_attr[:, :-2]
            edge_bias = torch.zeros_like(attention_logits)
            for type_id, encoder in enumerate(self.edge_type_encoders):
                mask = edge_type == type_id
                if mask.any():
                    edge_bias[mask] = encoder(edge_features[mask])
            attention_logits = attention_logits + edge_bias

        bias = None
        if self.mode in {"attention_bias", "full"}:
            bias = self.bias_mlp(conf_desc)
            attention_logits = attention_logits + bias

        attention = custom_grouped_softmax(attention_logits / self.temperature, index)
        attention = self.attn_dropout(attention)

        z = None
        msg_value = value_j
        if self.mode in {"message_modulation", "full"}:
            z_input = torch.cat([conf_desc, edge_attr, edge_sep], dim=-1) if edge_attr is not None else torch.cat([conf_desc, edge_sep], dim=-1)
            z = torch.sigmoid(self.modulation_mlp(z_input))
            msg_value = value_j + z.unsqueeze(-1) * update_j

        msg = msg_value * attention.unsqueeze(-1)
        self._last_diag = {
            "attention": attention.detach().mean(dim=-1),
            "bias": bias.detach().mean(dim=-1) if bias is not None else None,
            "modulation": z.detach().mean(dim=-1) if z is not None else None,
            "message_norm": msg.detach().norm(dim=-1).mean(dim=-1),
            "source_plddt": conf_desc[:, 4].detach(),
            "target_plddt": conf_desc[:, 0].detach(),
            "min_plddt": torch.minimum(conf_desc[:, 0], conf_desc[:, 4]).detach(),
        }
        return msg

    def diagnostics(self):
        return self._last_diag


class RGATv3Block(nn.Module):
    """
    A complete RGATv3 block, including LayerNorm and residual connections.
    """
    def __init__(self, in_channels, out_channels, heads=8, dropout=0.3, edge_dim=None,
                 temperature=1.0, seq_bias_dim=None, seq_bias_scale=1.0, plddt_bias_dim=None,
                 use_conf_gate=True, conf_gate_threshold=50.0, conf_gate_slope=10.0,
                 edge_type_count=2, edge_conf_dim=0, edge_conf_in_base_attention=True,
                 edge_conf_bias=False, edge_value_mode="none", edge_value_hidden=64,
                 zero_init_edge_value=False):
        super(RGATv3Block, self).__init__()

        self.norm = nn.LayerNorm(in_channels)

        # If input and output dimensions don't match, create a projection for the residual connection
        self.projection = None
        if (heads * out_channels != in_channels):
            self.projection = nn.Linear(in_channels, heads * out_channels)

        self.gatv3 = RelationalGATv3Conv(
            in_channels=in_channels,
            out_channels=out_channels,
            heads=heads,
            dropout=dropout,
            edge_dim=edge_dim,
            concat=True,
            temperature=temperature,
            seq_bias_dim=seq_bias_dim,
            seq_bias_scale=seq_bias_scale,
            plddt_bias_dim=plddt_bias_dim,
            use_conf_gate=use_conf_gate,
            conf_gate_threshold=conf_gate_threshold,
            conf_gate_slope=conf_gate_slope,
            edge_type_count=edge_type_count,
            edge_conf_dim=edge_conf_dim,
            edge_conf_in_base_attention=edge_conf_in_base_attention,
            edge_conf_bias=edge_conf_bias,
            edge_value_mode=edge_value_mode,
            edge_value_hidden=edge_value_hidden,
            zero_init_edge_value=zero_init_edge_value,
        )

        self.gelu = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index, edge_attr=None, seq_features=None, plddt_features=None,
                plddt_raw=None, sender_gate=None):
        """Forward pass for the block."""
        identity = x

        # Pre-normalization
        x = self.norm(x)

        # GATv3 convolution
        x = self.gatv3(x, edge_index, edge_attr=edge_attr,
                       seq_features=seq_features, plddt_features=plddt_features,
                       plddt_raw=plddt_raw, sender_gate=sender_gate)

        x = self.gelu(x)
        x = self.dropout(x)

        # Residual connection
        if self.projection:
            identity = self.projection(identity)

        x = x + identity

        return x

    def update_temperature(self, new_temperature: float):
        """Proxy method to update temperature in the underlying convolution layer."""
        if hasattr(self.gatv3, 'update_temperature'):
            self.gatv3.update_temperature(new_temperature)


class ReliabilityContextualizedGATBlock(nn.Module):
    """LayerNorm/residual wrapper for ReliabilityContextualizedGATConv."""

    def __init__(self, in_channels, out_channels, heads=8, dropout=0.1,
                 edge_dim=10, mode="full", temperature=1.0):
        super().__init__()
        self.norm = nn.LayerNorm(in_channels)
        self.projection = None
        if heads * out_channels != in_channels:
            self.projection = nn.Linear(in_channels, heads * out_channels)
        self.gatv3 = ReliabilityContextualizedGATConv(
            in_channels=in_channels,
            out_channels=out_channels,
            heads=heads,
            dropout=dropout,
            edge_dim=edge_dim,
            mode=mode,
            temperature=temperature,
        )
        self.gelu = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index, edge_attr=None, confidence=None):
        identity = x
        x = self.norm(x)
        x = self.gatv3(x, edge_index, edge_attr=edge_attr, confidence=confidence)
        x = self.dropout(self.gelu(x))
        if self.projection:
            identity = self.projection(identity)
        return x + identity

    def diagnostics(self):
        return self.gatv3.diagnostics()
