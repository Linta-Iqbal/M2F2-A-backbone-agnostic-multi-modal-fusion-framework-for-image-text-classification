import torch.nn as nn


class FeaturePooling(nn.Module):
    """Reduce each attended token sequence to its modality-level vector."""

    def forward(self, features, *, has_cls, token_mask=None):
        if has_cls:
            return features[:, 0, :]
        if token_mask is None:
            return features.mean(dim=1)

        weights = token_mask.to(features.dtype).unsqueeze(-1)
        return (features * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1)
