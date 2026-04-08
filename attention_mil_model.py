import torch
import torch.nn as nn
from .feature_extractor import FeatureExtractor

class AttentionMIL(nn.Module):
    def __init__(self, input_dim=512, hidden_dim=128, num_classes=2):
        super(AttentionMIL, self).__init__()
        self.feature_extractor = FeatureExtractor(output_dim=input_dim)

        self.attention = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )
        self.classifier = nn.Linear(input_dim, num_classes)

    def forward(self, x):
        H = self.feature_extractor(x)               # [N, 512]
        A = self.attention(H)                       # [N, 1]
        A = torch.softmax(A, dim=0)
        M = torch.sum(A * H, dim=0)                 # [512]
        logits = self.classifier(M.unsqueeze(0))    # [1, num_classes]
        Y_hat = torch.argmax(logits, dim=1)
        return logits, Y_hat, A
