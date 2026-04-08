# rl_agent/ppo_agent.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class PolicyNet(nn.Module):
    def __init__(self, feat_dim=512, hidden=256):
        super().__init__()
        # per-slice scorer
        self.slice_mlp = nn.Sequential(
            nn.Linear(feat_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1)  # score per slice
        )

    def forward(self, feats, mask):
        """
        feats: tensor [N, D]
        mask: tensor [N]  (0/1) - mask of already selected (1 means selected)
        returns logits over N slices with -inf for masked indices
        """
        scores = self.slice_mlp(feats).squeeze(-1)  # [N]
        # set very low score for already selected
        scores = scores.masked_fill(mask.bool(), -1e9)
        return scores

class ValueNet(nn.Module):
    def __init__(self, feat_dim=512, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feat_dim + 1, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1)
        )

    def forward(self, feats, mask):
        # global state: mean of feats of unselected slices and fraction selected
        if feats.size(0) == 0:
            pooled = torch.zeros(feats.size(1), device=feats.device)
        else:
            pooled = (feats * (1 - mask.unsqueeze(1))).sum(dim=0)
            denom = max(1.0, float((1 - mask).sum().item()))
            pooled = pooled / denom
        frac_selected = mask.mean().unsqueeze(0)  # scalar tensor
        inp = torch.cat([pooled, frac_selected], dim=0).unsqueeze(0)  # [1, D+1]
        val = self.net(inp)
        return val.squeeze(0)  # scalar
