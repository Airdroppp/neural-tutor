"""
Neural Tutor - Handwriting Recognition Model (ResNet-50 + CTC)
Recognizes handwritten math expressions from images.
"""
import torch
import torch.nn as nn
import torchvision.models as models


class HandwritingRecognizer(nn.Module):
    """
    ResNet-50 backbone + BiLSTM + CTC for handwriting recognition.
    
    Input: (batch, 1, 224, 224) — grayscale handwriting images
    Output: (batch, seq_len, num_classes) — character probabilities
    """
    
    NUM_CLASSES = 82  # digits, +, -, *, /, =, (, ), x, y, z, a-f, space, blank
    
    # Character set
    CHARS = "0123456789+-*/=()xyzabcdef ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    BLANK_IDX = NUM_CLASSES - 1  # CTC blank
    
    def __init__(self, num_classes=None):
        super().__init__()
        if num_classes is None:
            num_classes = self.NUM_CLASSES
        
        # ResNet-50 backbone (modified for grayscale)
        backbone = models.resnet50(weights=None)
        backbone.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.backbone = nn.Sequential(*list(backbone.children())[:-2])  # Remove avgpool + fc
        
        # Feature projection
        self.proj = nn.Sequential(
            nn.Conv2d(2048, 256, kernel_size=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
        )
        
        # Sequence modeling
        self.rnn = nn.LSTM(
            input_size=256 * 7,  # 7 = height after resnet
            hidden_size=256,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.1,
        )
        
        # Output
        self.classifier = nn.Linear(512, num_classes)
    
    def forward(self, x):
        # x: (batch, 1, 224, 224)
        features = self.backbone(x)  # (batch, 2048, 7, 7)
        features = self.proj(features)  # (batch, 256, 7, 7)
        
        # Collapse height, keep width as sequence
        batch, channels, height, width = features.shape
        features = features.permute(0, 3, 1, 2)  # (batch, width, channels, height)
        features = features.reshape(batch, width, channels * height)  # (batch, seq_len, features)
        
        rnn_out, _ = self.rnn(features)  # (batch, seq_len, 512)
        logits = self.classifier(rnn_out)  # (batch, seq_len, num_classes)
        
        return logits


class MathExpressionDataset(torch.utils.data.Dataset):
    """Synthetic math expression images for demo."""
    
    def __init__(self, num_samples=5000):
        self.num_samples = num_samples
        # Generate random math expressions as images
        self.data = torch.randn(num_samples, 1, 224, 224)
        # Simplified: random labels of length 10
        self.labels = torch.randint(0, HandwritingRecognizer.NUM_CLASSES - 1, (num_samples, 10))
        self.label_lengths = torch.full((num_samples,), 10)
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx], self.label_lengths[idx]


def ctc_decode(logits, chars):
    """Greedy CTC decoding."""
    pred = logits.argmax(dim=-1)  # (batch, seq_len)
    results = []
    for p in pred:
        decoded = []
        prev = -1
        for idx in p:
            idx = idx.item()
            if idx != prev and idx != HandwritingRecognizer.BLANK_IDX:
                decoded.append(chars[idx])
            prev = idx
        results.append("".join(decoded))
    return results
