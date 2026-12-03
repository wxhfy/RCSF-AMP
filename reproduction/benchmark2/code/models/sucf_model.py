"""
SUCF: Structurally-Gated Cross-modal Fusion with Mamba
"""

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

# Import foundational components
from .esm_projection_head import ESMProjectionHead
from .relational_gvp import RGVPEncoder
from .relational_gatv3 import RGATv3Block
from .fusion_mechanisms import CrossAttention
from .pooling_layers import GlobalPooling
from .amp_multimodal_model import StructuralFeatureProjection, ActivityHead

# Import SUCF-specific components
from .sucf_components import (
    LaplacianPositionalEncoding,
    GRUGate,
    MambaLayer,
    PLDDTGating
)

import logging

logger = logging.getLogger(__name__)


class SUCF(nn.Module):
    """
    SUCF: Structurally-Gated Cross-modal Fusion Network
    
    Three-stage architecture:
    1. pLDDT-Gated Relational Graph Mapping
    2. Graph-Guided Sequence Feature Refinement
    3. Mamba-Driven Final Fusion
    """
    
    def __init__(self, config):
        super(SUCF, self).__init__()

        # Parse configuration
        self.config = config
        
        # Architecture configuration - use defaults consistent with training
        arch_config = config.get('architecture', {})
        self.hidden_dim = arch_config.get('hidden_dim', 512)
        self.node_scalar_dim = arch_config.get('node_scalar_dim', 22)
        self.node_vector_dim = arch_config.get('node_vector_dim', 1)
        self.edge_scalar_dim = arch_config.get('edge_scalar_dim', 10)
        self.dropout = arch_config.get('dropout', 0.1)
        
        # Layer stacking configuration
        self.rgat_layers = arch_config.get('rgat_layers', 3)
        self.gvp_layers = arch_config.get('gvp_layers', 1)
        self.mamba_layers = arch_config.get('mamba_layers', 2)
        self.use_gvp = bool(arch_config.get('use_gvp', True))
        self.gvp_blend_mode = arch_config.get('gvp_blend_mode', 'replace')
        self.gvp_blend_init = float(arch_config.get('gvp_blend_init', 0.5))
        self.geometry_encoder_mode = arch_config.get(
            'geometry_encoder_mode', 'stacked'
        )
        self.geometry_sequence_dim = int(
            arch_config.get('geometry_sequence_dim', 32)
        )
        self.unified_rgat_layers = int(
            arch_config.get('unified_rgat_layers', 0)
        )
        if self.geometry_encoder_mode not in {
            'stacked',
            'unified_gvp',
            'unified_gvp_rgat',
        }:
            raise ValueError(
                "architecture.geometry_encoder_mode must be 'stacked', "
                "'unified_gvp', or 'unified_gvp_rgat'."
            )
        if self.geometry_encoder_mode != 'stacked' and not self.use_gvp:
            raise ValueError(
                'Unified geometry encoders require architecture.use_gvp=true.'
            )
        if self.gvp_blend_mode not in {'replace', 'learned_blend'}:
            raise ValueError(
                "architecture.gvp_blend_mode must be 'replace' or "
                "'learned_blend'."
            )
        if not 0.0 < self.gvp_blend_init < 1.0:
            raise ValueError(
                'architecture.gvp_blend_init must lie strictly between 0 and 1.'
            )
        if self.gvp_blend_mode == 'learned_blend' and not self.use_gvp:
            raise ValueError(
                'architecture.gvp_blend_mode=learned_blend requires use_gvp=true.'
            )
        if self.geometry_sequence_dim <= 0:
            raise ValueError(
                'architecture.geometry_sequence_dim must be positive.'
            )
        
        # SUCF-specific component configuration
        self.laplacian_k = arch_config.get('laplacian_k', 8)
        self.rgat_heads = arch_config.get('rgat_heads', 4)
        self.cross_attention_heads = arch_config.get('cross_attention_heads', 8)
        self.mamba_d_state = arch_config.get('mamba_d_state', 16)
        self.mamba_d_conv = arch_config.get('mamba_d_conv', 4)
        self.mamba_expand = arch_config.get('mamba_expand', 2)
        # The corrected manuscript architecture permits only SCGC-calibrated
        # structural features to enter SGFN and the final representation.
        # ``raw`` exists solely to reproduce the original submitted model in
        # the pre-registered correction comparison.
        self.post_scgc_structure_source = arch_config.get(
            'post_scgc_structure_source', 'calibrated'
        )
        self.raw_residual_confidence_power = float(
            arch_config.get('raw_residual_confidence_power', 1.0)
        )
        self.raw_residual_max_coefficient = float(
            arch_config.get('raw_residual_max_coefficient', 0.05)
        )
        self.raw_residual_gate_init_bias = float(
            arch_config.get('raw_residual_gate_init_bias', -4.595)
        )
        self.structural_calibration_mode = arch_config.get(
            'structural_calibration_mode', 'learned_scgc'
        )
        self.fusion_control = arch_config.get(
            'fusion_control', 'bidirectional'
        )
        self.sgfn_residual_mode = arch_config.get(
            'sgfn_residual_mode', 'direct'
        )
        self.sgfn_residual_init = float(
            arch_config.get('sgfn_residual_init', 0.1)
        )
        self.seq_gate_residual_mode = arch_config.get(
            'seq_gate_residual_mode', 'none'
        )
        self.seq_gate_residual_init = float(
            arch_config.get('seq_gate_residual_init', 0.5)
        )
        self.sequence_anchor_mode = arch_config.get(
            'sequence_anchor_mode', 'none'
        )
        self.sequence_anchor_init = float(
            arch_config.get('sequence_anchor_init', 0.5)
        )
        self.sequence_guidance_scale = float(
            arch_config.get('sequence_guidance_scale', 1.0)
        )
        if self.sequence_guidance_scale < 0.0:
            raise ValueError(
                'architecture.sequence_guidance_scale must be non-negative.'
            )
        self.gradient_checkpoint_mamba = bool(
            arch_config.get('gradient_checkpoint_mamba', False)
        )
        component_ablation = arch_config.get('component_ablation', 'full')
        if isinstance(component_ablation, str):
            component_ablations = {
                item.strip()
                for item in component_ablation.split('+')
                if item.strip() and item.strip() != 'full'
            }
        else:
            component_ablations = {
                str(item).strip()
                for item in component_ablation
                if str(item).strip() and str(item).strip() != 'full'
            }
        self.component_ablations = frozenset(component_ablations)
        self.component_ablation = (
            '+'.join(sorted(self.component_ablations))
            if self.component_ablations
            else 'full'
        )
        self.runtime_ablation = arch_config.get('runtime_ablation')
        self.use_plddt_gate = bool(arch_config.get('use_plddt_gate', True))
        self.plddt_gate_init_threshold = float(
            arch_config.get('plddt_gate_init_threshold', 70.0)
        )
        self.plddt_gate_init_slope = float(
            arch_config.get('plddt_gate_init_slope', 10.0)
        )
        self.plddt_gate_min = float(
            arch_config.get('plddt_gate_min', 0.05)
        )
        self.plddt_gate_center_mode = arch_config.get(
            'plddt_gate_center_mode', 'none'
        )
        self.plddt_gate_center_base = float(
            arch_config.get('plddt_gate_center_base', 0.75)
        )
        self.plddt_gate_profile_strength = float(
            arch_config.get('plddt_gate_profile_strength', 1.0)
        )
        self.plddt_gate_strength = float(
            arch_config.get('plddt_gate_strength', 1.0)
        )
        self.calibrated_structure_strength = float(
            arch_config.get('calibrated_structure_strength', 1.0)
        )
        if self.runtime_ablation not in {
            None,
            'without_scgc',
            'without_sequence_guidance',
            'without_sgfn',
            'without_gru_gate',
            'without_bimamba',
        }:
            raise ValueError(
                'architecture.runtime_ablation must be None or a supported '
                'component intervention.'
            )
        if self.raw_residual_confidence_power < 0:
            raise ValueError(
                "architecture.raw_residual_confidence_power must be non-negative."
            )
        if self.raw_residual_max_coefficient <= 0:
            raise ValueError(
                "architecture.raw_residual_max_coefficient must be positive."
            )
        if not 0.0 <= self.plddt_gate_min < 1.0:
            raise ValueError(
                "architecture.plddt_gate_min must lie in [0, 1)."
            )
        if not 0.0 <= self.plddt_gate_strength <= 1.0:
            raise ValueError(
                "architecture.plddt_gate_strength must lie in [0, 1]."
            )
        if not 0.0 <= self.calibrated_structure_strength <= 1.0:
            raise ValueError(
                "architecture.calibrated_structure_strength must lie in [0, 1]."
            )
        if self.plddt_gate_init_slope <= 5.0:
            raise ValueError(
                "architecture.plddt_gate_init_slope must be greater than 5."
            )
        if self.post_scgc_structure_source not in {
            'calibrated',
            'raw',
            'tri_evidence',
            'tri_evidence_router',
            'calibrated_raw_residual',
            'calibrated_nonnegative_residual',
        }:
            raise ValueError(
                "architecture.post_scgc_structure_source must be "
                "'calibrated', 'raw', 'tri_evidence', or "
                "'tri_evidence_router', 'calibrated_raw_residual', or "
                "'calibrated_nonnegative_residual'."
            )
        if self.structural_calibration_mode not in {
            'learned_scgc',
            'fixed_scalar_weighting',
        }:
            raise ValueError(
                "architecture.structural_calibration_mode must be "
                "'learned_scgc' or 'fixed_scalar_weighting'."
            )
        if self.fusion_control not in {
            'bidirectional',
            'forward_only',
            'late_concat',
        }:
            raise ValueError(
                "architecture.fusion_control must be 'bidirectional', "
                "'forward_only', or 'late_concat'."
            )
        if self.sgfn_residual_mode not in {'direct', 'bounded_residual'}:
            raise ValueError(
                "architecture.sgfn_residual_mode must be 'direct' or "
                "'bounded_residual'."
            )
        if self.sequence_anchor_mode not in {'none', 'learned_blend'}:
            raise ValueError(
                "architecture.sequence_anchor_mode must be 'none' or "
                "'learned_blend'."
            )
        if not 0.0 < self.sequence_anchor_init < 1.0:
            raise ValueError(
                'architecture.sequence_anchor_init must lie strictly between 0 and 1.'
            )
        if not 0.0 < self.sgfn_residual_init < 1.0:
            raise ValueError(
                'architecture.sgfn_residual_init must lie strictly between 0 and 1.'
            )
        if self.seq_gate_residual_mode not in {'none', 'learned_blend'}:
            raise ValueError(
                "architecture.seq_gate_residual_mode must be 'none' or "
                "'learned_blend'."
            )
        if not 0.0 < self.seq_gate_residual_init < 1.0:
            raise ValueError(
                'architecture.seq_gate_residual_init must lie strictly between 0 and 1.'
            )
        supported_component_ablations = {
            'sequence_only',
            'without_scgc',
            'without_sequence_guidance',
            'without_sgfn',
            'without_gru_gate',
            'without_bimamba',
        }
        unsupported_component_ablations = (
            self.component_ablations - supported_component_ablations
        )
        if unsupported_component_ablations:
            raise ValueError(
                'Unsupported component ablation(s): '
                f'{sorted(unsupported_component_ablations)}'
            )
        if 'sequence_only' in self.component_ablations:
            sequence_only_extras = self.component_ablations - {
                'sequence_only',
                'without_bimamba',
            }
        else:
            sequence_only_extras = set()
        if sequence_only_extras:
            raise ValueError(
                'sequence_only may only be combined with without_bimamba; '
                f'unsupported combination: {sorted(sequence_only_extras)}'
            )
        if (
            self.fusion_control != 'bidirectional'
            and self.post_scgc_structure_source in {'tri_evidence', 'tri_evidence_router'}
        ):
            raise ValueError(
                'Fusion controls require a calibrated, raw, or bounded-correction '
                'structural route.'
            )

        # Sequence input specification (supports multi-modal concatenation)
        self.sequence_input_specs = self._prepare_sequence_input_specs()
        self.sequence_feature_names = [spec['attr'] for spec in self.sequence_input_specs]
        self.sequence_combined_dim = sum(spec['in_dim'] for spec in self.sequence_input_specs)

        # --- Build model architecture ---
        self._build_input_encoders()
        self._build_structure_mapper()
        self._build_sequence_refiner()
        self._build_final_fusion()
        self._build_prediction_heads()
        
        # Initialize weights
        self._init_weights()
        
        logger.info(f"SUCF model initialized with hidden_dim={self.hidden_dim}")

    def _is_ablated(self, component):
        return component in self.component_ablations
        
    def _prepare_sequence_input_specs(self):
        """Parses the sequence input configuration into a normalized list."""
        sequence_cfg = self.config.get('sequence_inputs', {}) or {}
        specs = []

        if sequence_cfg:
            for key, cfg in sequence_cfg.items():
                attr_name = cfg.get('attr', key)
                in_dim = cfg.get('in_dim')
                if in_dim is None:
                    raise ValueError(f"Sequence input '{key}' is missing 'in_dim' in the configuration.")
                specs.append({'name': key, 'attr': attr_name, 'in_dim': int(in_dim)})

        if not specs:
            esm_cfg = self.config.get('esm', {})
            specs.append({
                'name': 'esm',
                'attr': 'amp_embedding',
                'in_dim': int(esm_cfg.get('output_dim', 2560))
            })

        return specs

    def _build_input_encoders(self):
        """Builds the input encoders."""
        self.sequence_projection = ESMProjectionHead(
            in_dim=self.sequence_combined_dim,
            out_dim=self.hidden_dim
        )

        self.geometry_sequence_projection = None
        self.rgvp_encoder = None
        self.struct_projection = None
        self.struct_node_projection = None
        self.gvp_blend_logit = None
        self.pos_encoding = None
        self.pos_enc_linear = None
        if self._is_ablated('sequence_only'):
            return

        rgvp_node_scalar_dim = self.node_scalar_dim
        if self.geometry_encoder_mode != 'stacked':
            self.geometry_sequence_projection = nn.Sequential(
                nn.LayerNorm(self.hidden_dim),
                nn.Linear(self.hidden_dim, self.geometry_sequence_dim),
                nn.GELU(),
            )
            rgvp_node_scalar_dim += self.geometry_sequence_dim

        if self.use_gvp:
            self.rgvp_encoder = RGVPEncoder(
                node_input_scalar_dim=rgvp_node_scalar_dim,
                node_input_vector_dim=self.node_vector_dim,
                edge_input_scalar_dim=self.edge_scalar_dim,
                output_scalar_dim=128,
                output_vector_dim=16,
                num_layers=self.gvp_layers
            )
            self.struct_projection = StructuralFeatureProjection(
                scalar_dim=128,
                vector_dim=16,
                output_dim=self.hidden_dim
            )
            if self.gvp_blend_mode == 'learned_blend':
                self.struct_node_projection = nn.Sequential(
                    nn.Linear(self.node_scalar_dim, self.hidden_dim),
                    nn.LayerNorm(self.hidden_dim),
                    nn.GELU(),
                    nn.Dropout(self.dropout),
                )
                blend_probability = torch.tensor(self.gvp_blend_init)
                self.gvp_blend_logit = nn.Parameter(
                    torch.logit(blend_probability)
                )
            else:
                self.struct_node_projection = None
        else:
            self.rgvp_encoder = None
            self.struct_projection = None
            self.struct_node_projection = nn.Sequential(
                nn.Linear(self.node_scalar_dim, self.hidden_dim),
                nn.LayerNorm(self.hidden_dim),
                nn.GELU(),
                nn.Dropout(self.dropout),
            )
        
        if self.geometry_encoder_mode == 'stacked':
            self.pos_encoding = LaplacianPositionalEncoding(k=self.laplacian_k)
            self.pos_enc_linear = nn.Linear(self.laplacian_k, self.hidden_dim)
        else:
            self.pos_encoding = None
            self.pos_enc_linear = None
        
    def _build_structure_mapper(self):
        """Builds the structure graph mapper."""
        # Relational Graph Attention Network
        self.structure_mapper = nn.ModuleList()
        self.plddt_gating = None
        if self._is_ablated('sequence_only'):
            return
        mapper_layers = self.rgat_layers
        if self.geometry_encoder_mode == 'unified_gvp':
            mapper_layers = 0
        elif self.geometry_encoder_mode == 'unified_gvp_rgat':
            mapper_layers = self.unified_rgat_layers
        for _ in range(mapper_layers):
            rgat_layer = RGATv3Block(
                in_channels=self.hidden_dim,
                out_channels=self.hidden_dim // self.rgat_heads,
                heads=self.rgat_heads,
                dropout=self.dropout,
                edge_dim=self.edge_scalar_dim,
                seq_bias_scale=self.sequence_guidance_scale,
                seq_bias_dim=(
                    0
                    if self._is_ablated('without_sequence_guidance')
                    else self.hidden_dim
                )
            )
            self.structure_mapper.append(rgat_layer)

        if not self._is_ablated('without_scgc') and self.use_plddt_gate:
            self.plddt_gating = PLDDTGating(
                self.hidden_dim,
                init_threshold=self.plddt_gate_init_threshold,
                init_slope=self.plddt_gate_init_slope,
                gate_min=self.plddt_gate_min,
                center_mode=self.plddt_gate_center_mode,
                center_base=self.plddt_gate_center_base,
                profile_strength=self.plddt_gate_profile_strength,
            )
        
    def _build_sequence_refiner(self):
        """Builds the sequence refiner."""
        self.seq_refiner = None
        self.seq_gate = None
        self.sgfn_residual_logit = None
        self.seq_gate_residual_logit = None
        if (
            self._is_ablated('sequence_only')
            or self._is_ablated('without_sgfn')
        ):
            return

        self.seq_refiner = CrossAttention(
            hidden_dim=self.hidden_dim,
            num_heads=self.cross_attention_heads,
            dropout=self.dropout
        )
        
        if not self._is_ablated('without_gru_gate'):
            self.seq_gate = GRUGate(
                state_dim=self.hidden_dim,
                input_dim=self.hidden_dim
            )
            if self.seq_gate_residual_mode == 'learned_blend':
                initial_logit = torch.logit(
                    torch.tensor(self.seq_gate_residual_init, dtype=torch.float32)
                )
                self.seq_gate_residual_logit = nn.Parameter(initial_logit)
        if self.sgfn_residual_mode == 'bounded_residual':
            initial_logit = torch.logit(
                torch.tensor(self.sgfn_residual_init, dtype=torch.float32)
            )
            self.sgfn_residual_logit = nn.Parameter(initial_logit)
        
    def _build_final_fusion(self):
        """Builds the final fusion layer."""
        self.struct_checker = None
        if not self._is_ablated('sequence_only'):
            self.struct_checker = CrossAttention(
                hidden_dim=self.hidden_dim,
                num_heads=self.cross_attention_heads,
                dropout=self.dropout
            )

        self.evidence_router = None
        self.raw_residual_gate = None
        self.sequence_anchor_logit = None
        self.sequence_anchor_norm = None
        with torch.random.fork_rng(devices=[]):
            if (
                not self._is_ablated('sequence_only')
                and self.post_scgc_structure_source == 'tri_evidence_router'
            ):
                self.evidence_router = nn.Sequential(
                    nn.Linear(1, 8),
                    nn.GELU(),
                    nn.Linear(8, 3),
                )
            elif (
                not self._is_ablated('sequence_only')
                and self.post_scgc_structure_source in {
                    'calibrated_raw_residual',
                    'calibrated_nonnegative_residual',
                }
            ):
                self.raw_residual_gate = nn.Linear(1, 1)

        if self._is_ablated('sequence_only'):
            self.fusion_width = self.hidden_dim
        else:
            self.fusion_width = self.hidden_dim * (
                2 if self.fusion_control == 'late_concat' else 3
            )

        # Mamba for final integration
        self.final_fusion_layers = nn.ModuleList()
        if not self._is_ablated('without_bimamba'):
            for _ in range(self.mamba_layers):
                self.final_fusion_layers.append(
                    MambaLayer(
                        d_model=self.fusion_width,
                        d_state=self.mamba_d_state,
                        d_conv=self.mamba_d_conv,
                        expand=self.mamba_expand
                    )
                )

        # Project back to the standard hidden dimension
        self.final_projection = nn.Sequential(
            nn.Linear(self.fusion_width, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.Dropout(self.dropout)
        )
        if (
            self.sequence_anchor_mode == 'learned_blend'
            and not self._is_ablated('sequence_only')
        ):
            self.sequence_anchor_norm = nn.LayerNorm(self.hidden_dim)
            self.sequence_anchor_logit = nn.Parameter(
                torch.logit(
                    torch.tensor(
                        self.sequence_anchor_init,
                        dtype=torch.float32,
                    )
                )
            )
        
    def _build_prediction_heads(self):
        """Builds the prediction heads."""
        # Global pooling
        self.global_pooling = GlobalPooling(
            d_model=self.hidden_dim,
            num_heads=8,
            num_inducing=16,
            dropout=self.dropout
        )
        
        # Activity prediction head
        self.activity_predictor = ActivityHead(
            input_dim=self.hidden_dim,
            hidden_dim=256,
            output_dim=1,
            dropout=self.dropout * 1.5
        )
        
    def _init_weights(self):
        """Initializes weights."""
        def init_linear_layers(module):
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight, gain=0.1)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        
        if self.pos_enc_linear is not None:
            self.pos_enc_linear.apply(init_linear_layers)
        if self.geometry_sequence_projection is not None:
            self.geometry_sequence_projection.apply(init_linear_layers)
        self.final_projection.apply(init_linear_layers)
        if self.evidence_router is not None:
            self.evidence_router.apply(init_linear_layers)
        if self.raw_residual_gate is not None:
            nn.init.zeros_(self.raw_residual_gate.weight)
            if self.post_scgc_structure_source == 'calibrated_nonnegative_residual':
                nn.init.constant_(
                    self.raw_residual_gate.bias,
                    self.raw_residual_gate_init_bias,
                )
            else:
                nn.init.zeros_(self.raw_residual_gate.bias)

    def forward(self, data):
        """
        SUCF forward pass.

        Args:
            data: PyG Data object containing sequence and structure information.

        Returns:
            output_dict: A dictionary containing prediction results and intermediate features.
        """
        # --- 0. Input Encoding ---
        batch_index = getattr(data, 'batch', None)
        sequence_feature_chunks = []
        for feature_name in self.sequence_feature_names:
            if not hasattr(data, feature_name):
                raise AttributeError(
                    f"Data sample is missing required sequence feature '{feature_name}'."
                )

            feature_tensor = getattr(data, feature_name)
            if feature_tensor.dim() == 3 and feature_tensor.size(0) == 1:
                feature_tensor = feature_tensor.squeeze(0)

            if feature_tensor.size(0) != data.num_nodes:
                raise ValueError(
                    f"Feature '{feature_name}' length {feature_tensor.size(0)} does not match graph nodes {data.num_nodes}."
                )

            sequence_feature_chunks.append(feature_tensor)

        combined_sequence_features = torch.cat(sequence_feature_chunks, dim=-1)
        seq_emb_0 = self.sequence_projection(combined_sequence_features)

        if self._is_ablated('sequence_only'):
            fused_features = seq_emb_0
            for mamba_layer in self.final_fusion_layers:
                fused_features = mamba_layer(fused_features, batch=data.batch)
            fused_node_embedding = self.final_projection(fused_features)
            global_embedding = self.global_pooling(fused_node_embedding, data.batch)
            return {
                'activity_pred': self.activity_predictor(global_embedding),
                'seq_global': self.global_pooling(seq_emb_0, data.batch),
                'struct_global': None,
                'combined_global': global_embedding,
                'fused_node_features': fused_node_embedding,
                'scgc_struct_features': None,
                'raw_struct_features': None,
                'refined_seq_features': seq_emb_0,
                'checked_struct_features': None,
                'evidence_router_weights': None,
                'raw_residual_gate': None,
                'raw_residual_confidence_shape': None,
                'raw_residual_effective_coefficient': None,
                'post_scgc_structure_source': None,
                'calibration_gate': None,
                'structural_calibration_mode': None,
                'fusion_control': 'sequence_only',
                'gradient_checkpoint_mamba': self.gradient_checkpoint_mamba,
                'geometry_encoder_mode': None,
                'gvp_blend_weight': None,
                'component_ablation': self.component_ablation,
            }

        if self.use_gvp:
            struct_scalar_input = data.x
            if self.geometry_sequence_projection is not None:
                geometry_sequence_features = self.geometry_sequence_projection(
                    seq_emb_0
                )
                struct_scalar_input = torch.cat(
                    [data.x, geometry_sequence_features], dim=-1
                )
            struct_scalar, struct_vector = self.rgvp_encoder(
                x_s_in=struct_scalar_input,
                x_v_in=data.node_vector,
                edge_index=data.edge_index,
                edge_attr=data.edge_attr,
                edge_vector=data.edge_vector
            )
            gvp_struct_emb = self.struct_projection(struct_scalar, struct_vector)
            if self.gvp_blend_logit is None:
                struct_emb_0 = gvp_struct_emb
            else:
                scalar_struct_emb = self.struct_node_projection(data.x)
                gvp_blend_weight = torch.sigmoid(self.gvp_blend_logit)
                struct_emb_0 = scalar_struct_emb + gvp_blend_weight * (
                    gvp_struct_emb - scalar_struct_emb
                )
        else:
            struct_emb_0 = self.struct_node_projection(data.x)

        if self.pos_encoding is not None:
            pos_enc = self.pos_encoding(data)
            pos_emb = self.pos_enc_linear(pos_enc)
            struct_emb_0 = struct_emb_0 + pos_emb
        structure_feature_mask = getattr(data, 'structure_feature_mask', None)
        if structure_feature_mask is not None:
            if structure_feature_mask.dim() == 1:
                structure_feature_mask = structure_feature_mask.unsqueeze(-1)
            if structure_feature_mask.size(0) != struct_emb_0.size(0):
                raise ValueError(
                    "structure_feature_mask length must match the number of graph nodes."
                )
            struct_emb_0 = struct_emb_0 * structure_feature_mask.to(
                device=struct_emb_0.device,
                dtype=struct_emb_0.dtype,
            )

        # --- 1. pLDDT-Gated Relational Graph Mapping ---
        raw_structure_map = struct_emb_0
        for rgat_layer in self.structure_mapper:
            raw_structure_map = rgat_layer(
                x=raw_structure_map,
                edge_index=data.edge_index,
                edge_attr=data.edge_attr,
                seq_features=(
                    None
                    if self.runtime_ablation == 'without_sequence_guidance'
                    else self.sequence_guidance_scale * seq_emb_0
                )
            )

        calibration_gate = None
        if (
            self.plddt_gating is None
            or self.runtime_ablation == 'without_scgc'
        ):
            structure_map = raw_structure_map
        elif self.structural_calibration_mode == 'fixed_scalar_weighting':
            plddt_input = data.plddt
            if plddt_input.dim() == 1:
                plddt_input = plddt_input.unsqueeze(-1)
            calibration_gate = (plddt_input / 100.0).clamp(0.0, 1.0)
            structure_map = (
                calibration_gate * raw_structure_map
                + (1.0 - calibration_gate) * seq_emb_0
            )
        else:
            confidence_calibrated_structure = self.plddt_gating(
                struct_feats=raw_structure_map,
                seq_feats=seq_emb_0,
                plddt=data.plddt,
                batch=data.batch,
            )
            structure_map = raw_structure_map + self.plddt_gate_strength * (
                confidence_calibrated_structure - raw_structure_map
            )

        # This explicit switch is only for the M0 original versus M1
        # correction experiment.  The default and all corrected runs use the
        # SCGC output, so no uncalibrated structural representation bypasses
        # SCGC on its way to SGFN or the final fused tensor.
        raw_residual_gate = None
        raw_residual_confidence_shape = None
        raw_residual_effective_coefficient = None
        if self.post_scgc_structure_source == 'raw':
            structure_for_sgfn = struct_emb_0
        elif self.post_scgc_structure_source == 'calibrated_raw_residual':
            plddt_input = data.plddt
            if plddt_input.dim() == 1:
                plddt_input = plddt_input.unsqueeze(-1)
            normalized_plddt = (plddt_input / 100.0).clamp(0.0, 1.0)
            raw_residual_confidence_shape = normalized_plddt.pow(
                self.raw_residual_confidence_power
            )
            raw_residual_gate = torch.tanh(
                self.raw_residual_gate(normalized_plddt)
            )
            raw_residual_effective_coefficient = (
                raw_residual_confidence_shape * raw_residual_gate
            )
            structure_for_sgfn = structure_map + raw_residual_effective_coefficient * (
                struct_emb_0 - structure_map
            )
        elif self.post_scgc_structure_source == 'calibrated_nonnegative_residual':
            plddt_input = data.plddt
            if plddt_input.dim() == 1:
                plddt_input = plddt_input.unsqueeze(-1)
            normalized_plddt = (plddt_input / 100.0).clamp(0.0, 1.0)
            raw_residual_confidence_shape = normalized_plddt.pow(
                self.raw_residual_confidence_power
            )
            raw_residual_gate = torch.sigmoid(
                self.raw_residual_gate(normalized_plddt)
            )
            raw_residual_effective_coefficient = (
                self.raw_residual_max_coefficient
                * raw_residual_confidence_shape
                * raw_residual_gate
            )
            structure_for_sgfn = structure_map + raw_residual_effective_coefficient * (
                struct_emb_0 - structure_map
            )
        else:
            structure_for_sgfn = structure_map

        if (
            self.post_scgc_structure_source == 'calibrated'
            and self.calibrated_structure_strength < 1.0
        ):
            structure_for_sgfn = (
                self.calibrated_structure_strength * structure_for_sgfn
                + (1.0 - self.calibrated_structure_strength) * struct_emb_0
            )

        # --- 2. Graph-Guided Sequence Feature Refinement ---
        if (
            self.seq_refiner is None
            or self.runtime_ablation == 'without_sgfn'
        ):
            seq_emb_1 = seq_emb_0
        elif self.fusion_control == 'late_concat':
            seq_emb_1 = seq_emb_0
        else:
            refined_seq_features = self.seq_refiner(
                query=structure_map,
                key_value=seq_emb_0,
                query_batch=batch_index,
                key_value_batch=batch_index
            )

            if (
                self.seq_gate is None
                or self.runtime_ablation == 'without_gru_gate'
            ):
                refined_sequence_candidate = refined_seq_features
            else:
                refined_sequence_candidate = self.seq_gate(
                    state=seq_emb_0,
                    input_features=refined_seq_features
                )
            if self.seq_gate_residual_logit is not None:
                seq_gate_scale = torch.sigmoid(self.seq_gate_residual_logit)
                seq_emb_1 = refined_seq_features + seq_gate_scale * (
                    refined_sequence_candidate - refined_seq_features
                )
            elif self.sgfn_residual_logit is None:
                seq_emb_1 = refined_sequence_candidate
            else:
                sgfn_residual_scale = torch.sigmoid(self.sgfn_residual_logit)
                seq_emb_1 = seq_emb_0 + sgfn_residual_scale * (
                    refined_sequence_candidate - seq_emb_0
                )

        # --- 3. Mamba-Driven Final Fusion ---
        evidence_router_weights = None
        if self.fusion_control == 'late_concat':
            checked_struct_features = None
            combined_features = torch.cat([
                structure_for_sgfn,
                seq_emb_0,
            ], dim=-1)
        elif self.fusion_control == 'forward_only':
            checked_struct_features = None
            combined_features = torch.cat([
                structure_for_sgfn,
                seq_emb_0,
                seq_emb_1,
            ], dim=-1)
        elif self.post_scgc_structure_source == 'tri_evidence':
            checked_struct_features = None
            combined_features = torch.cat([
                struct_emb_0,   # Original structure encoder evidence
                structure_map,  # SCGC-calibrated structure evidence
                seq_emb_1,      # Structure-refined sequence evidence
            ], dim=-1)
        elif self.post_scgc_structure_source == 'tri_evidence_router':
            checked_struct_features = None
            plddt_input = data.plddt
            if plddt_input.dim() == 1:
                plddt_input = plddt_input.unsqueeze(-1)
            evidence_router_weights = 3.0 * torch.softmax(
                self.evidence_router(plddt_input / 100.0), dim=-1
            )
            combined_features = torch.cat([
                evidence_router_weights[:, 0:1] * struct_emb_0,
                evidence_router_weights[:, 1:2] * structure_map,
                evidence_router_weights[:, 2:3] * seq_emb_1,
            ], dim=-1)
        else:
            checked_struct_features = self.struct_checker(
                query=seq_emb_1,
                key_value=structure_for_sgfn,
                query_batch=batch_index,
                key_value_batch=batch_index
            )
            combined_features = torch.cat([
                structure_for_sgfn,
                seq_emb_1,
                checked_struct_features,
            ], dim=-1)

        fused_features = combined_features
        mamba_layers = (
            []
            if self.runtime_ablation == 'without_bimamba'
            else self.final_fusion_layers
        )
        for mamba_layer in mamba_layers:
            if self.training and self.gradient_checkpoint_mamba:
                fused_features = checkpoint(
                    mamba_layer,
                    fused_features,
                    data.batch,
                    use_reentrant=False,
                )
            else:
                fused_features = mamba_layer(fused_features, batch=data.batch)

        fused_node_embedding = self.final_projection(fused_features)
        sequence_anchor_scale = None
        if self.sequence_anchor_logit is not None:
            sequence_anchor_scale = torch.sigmoid(self.sequence_anchor_logit)
            sequence_anchor = self.sequence_anchor_norm(seq_emb_0)
            fused_node_embedding = (
                (1.0 - sequence_anchor_scale) * fused_node_embedding
                + sequence_anchor_scale * sequence_anchor
            )

        # --- 4. Prediction ---
        global_embedding = self.global_pooling(fused_node_embedding, data.batch)
        activity_pred = self.activity_predictor(global_embedding)

        # --- Construct Output Dictionary ---
        return {
            'activity_pred': activity_pred,
            'seq_global': self.global_pooling(seq_emb_1, data.batch),
            'struct_global': self.global_pooling(structure_for_sgfn, data.batch),
            'combined_global': global_embedding,
            'fused_node_features': fused_node_embedding,
            'scgc_struct_features': structure_map,
            'raw_struct_features': struct_emb_0,
            'refined_seq_features': seq_emb_1,
            'checked_struct_features': checked_struct_features,
            'evidence_router_weights': evidence_router_weights,
            'raw_residual_gate': raw_residual_gate,
            'raw_residual_confidence_shape': raw_residual_confidence_shape,
            'raw_residual_effective_coefficient': raw_residual_effective_coefficient,
            'post_scgc_structure_source': self.post_scgc_structure_source,
            'calibration_gate': calibration_gate,
            'structural_calibration_mode': self.structural_calibration_mode,
            'calibrated_structure_strength': self.calibrated_structure_strength,
            'fusion_control': self.fusion_control,
            'gradient_checkpoint_mamba': self.gradient_checkpoint_mamba,
            'geometry_encoder_mode': self.geometry_encoder_mode,
            'gvp_blend_weight': (
                None
                if self.gvp_blend_logit is None
                else torch.sigmoid(self.gvp_blend_logit)
            ),
            'component_ablation': self.component_ablation,
            'sgfn_residual_scale': (
                None
                if self.sgfn_residual_logit is None
                else torch.sigmoid(self.sgfn_residual_logit)
            ),
            'sequence_anchor_scale': sequence_anchor_scale,
        }

    def get_model_info(self):
        """Gets model information."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        esm_config = self.config.get('esm', {})
        esm_model_name = esm_config.get('base_model_name_or_path', 'N/A')
        
        return {
            'total_params': total_params,
            'trainable_params': trainable_params,
            'model_type': 'SUCF',
            'hidden_dim': self.hidden_dim,
            'geometry_encoder_mode': self.geometry_encoder_mode,
            'gvp_blend_mode': self.gvp_blend_mode,
            'esm_model': esm_model_name
        }


def create_sucf_model(config):
    """
    Factory function: Creates the SUCF model.
    
    Args:
        config: A dictionary containing the model configuration.
        
    Returns:
        model: An instance of the SUCF model.
    """
    model = SUCF(config)
    
    # Log model information
    model_info = model.get_model_info()
    logger.info("Created SUCF model:")
    logger.info(f"  Total parameters: {model_info['total_params']:,}")
    logger.info(f"  Trainable parameters: {model_info['trainable_params']:,}")
    logger.info(f"  Hidden dimension: {model_info['hidden_dim']}")
    
    return model
