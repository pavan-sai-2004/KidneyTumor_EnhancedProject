# rl_agent/env.py
import os
import numpy as np
import torch
from mil_model.attention_mil_model import AttentionMIL
import pandas as pd

class SliceSelectEnv:
    """
    Simple episodic env:
    - Loads instance features for a case: feats (N, D)
    - Agent selects indices until K selected
    - Reward computed at episode end using the MIL classifier on selected instances
    """

    def __init__(self, feats_path, label, k=20, device=None, mil_weights_path=None):
        """
        feats_path: path to .npy instance features (N, D)
        label: 0/1 true label for the case
        k: number of slices to select
        mil_weights_path: optional path to trained attention MIL weights (if not None, load)
        """
        self.device = device or torch.device("cpu")
        self.feats = np.load(feats_path)  # (N, D)
        self.N, self.D = self.feats.shape
        self.k = k
        self.label = int(label)
        self.selected = set()
        self.done = False

        # load MIL classifier (AttentionMIL) to compute reward at end
        self.mil = AttentionMIL(input_dim=self.D, hidden_dim=128, num_classes=2)
        if mil_weights_path and os.path.exists(mil_weights_path):
            state = torch.load(mil_weights_path, map_location=self.device)
            self.mil.load_state_dict(state)
        self.mil.to(self.device)
        self.mil.eval()

    def reset(self):
        self.selected = set()
        self.done = False
        obs = self._get_obs()
        return obs

    def _get_obs(self):
        # returns dict containing feats and mask
        mask = np.zeros(self.N, dtype=np.float32)
        if len(self.selected) > 0:
            mask[list(self.selected)] = 1.0
        return {"feats": self.feats.copy(), "mask": mask}

    def step(self, action):
        """
        action: int index [0,N-1]
        returns: obs, reward, done, info
        """
        if self.done:
            raise RuntimeError("step() called on done env")

        info = {}
        reward = 0.0
        # invalid action penalty
        if action < 0 or action >= self.N:
            reward = -0.01
            obs = self._get_obs()
            return obs, reward, False, info

        if action in self.selected:
            # small penalty for re-selecting
            reward = -0.01
            obs = self._get_obs()
            return obs, reward, False, info

        # add selection
        self.selected.add(action)
        if len(self.selected) >= self.k:
            # episode finishes - compute reward using MIL classifier
            selected_idx = sorted(list(self.selected))
            feats_sel = torch.tensor(self.feats[selected_idx], dtype=torch.float32).to(self.device)
            # forward through MIL: expects [N_sel, D] but our MIL was built to accept [N_sel, 3, H, W] originally.
            # Our attention_mil_model uses FeatureExtractor internally in prior implementation.
            # Here we assume attention_mil_model accepts raw features if FeatureExtractor is bypassed.
            # To keep it simple, we will compute reward using a simple logistic on mean features.
            # (This keeps RL independent of heavy MIL forward; you can replace with a saved classifier.)
            probs = self._simple_classifier_prob(feats_sel)  # returns prob for positive class
            reward = float(probs[self.label])  # probability of true class
            self.done = True

        obs = self._get_obs()
        return obs, reward, self.done, info

    def _simple_classifier_prob(self, feats_sel):
        """
        Lightweight classifier: mean pooling + small MLP to get probs.
        This is used to compute reward quickly without re-running full MIL pipeline.
        You can replace it by loading the full MIL model and running classifier on selected slices.
        """
        with torch.no_grad():
            x = feats_sel.mean(dim=0, keepdim=True)  # [1, D]
            # small MLP on CPU/GPU
            x = x.to(self.mil.classifier.weight.device)
            logits = self.mil.classifier(x)  # use classifier head from AttentionMIL
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]  # [2]
        return probs

    def seed(self, s):
        np.random.seed(s)
