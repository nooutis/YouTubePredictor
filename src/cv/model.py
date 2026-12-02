"""Multimodal dual-branch architecture (thumbnail + metadata) for `y` and `y_top`."""

from typing import Optional

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.cv.config import MODEL_NAME


def _build_mlp_branch(in_features: int, hidden_dim: int, dropout: float) -> nn.Sequential:
    """Build a single-output MLP branch with LayerNorm, GELU, and Dropout."""
    return nn.Sequential(
        nn.Linear(in_features, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.GELU(),
        nn.Dropout(p=dropout),
        nn.Linear(hidden_dim, 1),
    )


class ThumbnailRegressor(nn.Module):
    """Pretrained vision backbone fused with optional metadata and tabular features.

    Returns a tensor of shape `(batch_size, 2)` where index 0 is the continuous
    regression prediction for `y` and index 1 is the raw logit for `y_top`.
    """

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        pretrained: bool = True,
        dropout: float = 0.2,
        drop_path_rate: float = 0.0,
        head_hidden_dim: int = 256,
        use_metadata: bool = True,
        use_channel_emb: bool = False,
        num_channels: int = 1,
        num_categories: int = 1,
        channel_emb_dim: int = 32,
        category_emb_dim: int = 16,
        num_tabular_features: int = 0,
        tabular_hidden_dim: int = 64,
        text_emb_dim: int = 0,
        text_hidden_dim: int = 128,
        use_vl_alignment: bool = True,
        vl_interact_dim: int = 64,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.dropout = dropout
        self.drop_path_rate = drop_path_rate
        self.head_hidden_dim = head_hidden_dim
        self.use_metadata = use_metadata
        self.use_channel_emb = use_channel_emb
        self.channel_emb_dim = channel_emb_dim
        self.category_emb_dim = category_emb_dim
        self.num_tabular_features = num_tabular_features
        self.tabular_hidden_dim = tabular_hidden_dim
        self.text_emb_dim = text_emb_dim
        self.text_hidden_dim = text_hidden_dim
        self.use_vl_alignment = use_vl_alignment
        self.vl_interact_dim = vl_interact_dim

        # Setting num_classes=0 removes the classifier and returns pooled features directly.
        try:
            self.backbone = timm.create_model(
                model_name,
                pretrained=pretrained,
                num_classes=0,
                drop_path_rate=drop_path_rate,
            )
        except TypeError:
            self.backbone = timm.create_model(
                model_name,
                pretrained=pretrained,
                num_classes=0,
            )
        in_features = self.backbone.num_features

        if use_metadata:
            if use_channel_emb:
                self.channel_emb = nn.Embedding(max(num_channels, 1), channel_emb_dim)
                in_features += channel_emb_dim
            else:
                self.channel_emb = None
            self.category_emb = nn.Embedding(max(num_categories, 1), category_emb_dim)
            in_features += category_emb_dim
        else:
            self.channel_emb = None
            self.category_emb = None

        if num_tabular_features > 0:
            self.tabular_branch: Optional[nn.Sequential] = nn.Sequential(
                nn.Linear(num_tabular_features, tabular_hidden_dim),
                nn.LayerNorm(tabular_hidden_dim),
                nn.GELU(),
                nn.Dropout(p=dropout),
            )
            in_features += tabular_hidden_dim
        else:
            self.tabular_branch = None

        if text_emb_dim > 0:
            self.text_branch: Optional[nn.Sequential] = nn.Sequential(
                nn.Linear(text_emb_dim, text_hidden_dim),
                nn.LayerNorm(text_hidden_dim),
                nn.GELU(),
                nn.Dropout(p=dropout),
            )
            in_features += text_hidden_dim
            if use_vl_alignment and text_emb_dim == self.backbone.num_features:
                self.vl_alignment_enabled = True
                self.vl_interact: Optional[nn.Sequential] = nn.Sequential(
                    nn.Linear(text_emb_dim, vl_interact_dim),
                    nn.LayerNorm(vl_interact_dim),
                    nn.GELU(),
                    nn.Dropout(p=dropout),
                )
                in_features += vl_interact_dim + 1
            else:
                self.vl_alignment_enabled = False
                self.vl_interact = None
        else:
            self.text_branch = None
            self.vl_alignment_enabled = False
            self.vl_interact = None

        self.head_reg = _build_mlp_branch(in_features, head_hidden_dim, dropout)
        self.head_cls = _build_mlp_branch(in_features, head_hidden_dim, dropout)

    def forward(
        self,
        x: torch.Tensor,
        channel_idx: Optional[torch.Tensor] = None,
        category_idx: Optional[torch.Tensor] = None,
        tabular: Optional[torch.Tensor] = None,
        title_emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        features = self.backbone(x)
        batch_size = x.size(0)
        parts = [features]

        if self.use_metadata:
            if self.channel_emb is not None:
                if channel_idx is None:
                    channel_idx = torch.zeros(batch_size, dtype=torch.long, device=x.device)
                parts.append(self.channel_emb(channel_idx))
            if self.category_emb is not None:
                if category_idx is None:
                    category_idx = torch.zeros(batch_size, dtype=torch.long, device=x.device)
                parts.append(self.category_emb(category_idx))

        if self.tabular_branch is not None:
            if tabular is None:
                tabular = torch.zeros(
                    (batch_size, self.num_tabular_features),
                    dtype=features.dtype,
                    device=x.device,
                )
            parts.append(self.tabular_branch(tabular))

        if self.text_branch is not None:
            if title_emb is None or title_emb.shape[-1] == 0:
                title_emb = torch.zeros(
                    (batch_size, self.text_emb_dim),
                    dtype=features.dtype,
                    device=x.device,
                )
            else:
                title_emb = title_emb.to(dtype=features.dtype)
            parts.append(self.text_branch(title_emb))
            if self.vl_alignment_enabled and self.vl_interact is not None:
                img_norm = F.normalize(features, p=2, dim=-1, eps=1e-8)
                txt_norm = F.normalize(title_emb, p=2, dim=-1, eps=1e-8)
                vl_prod = img_norm * txt_norm
                vl_cos = vl_prod.sum(dim=-1, keepdim=True)
                parts.append(vl_cos)
                parts.append(self.vl_interact(vl_prod))

        fused = torch.cat(parts, dim=1) if len(parts) > 1 else features
        pred_y = self.head_reg(fused)
        logit_y_top = self.head_cls(fused)
        return torch.cat([pred_y, logit_y_top], dim=1)
