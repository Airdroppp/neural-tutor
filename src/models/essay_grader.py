"""
Neural Tutor - Essay Grader (DistilBERT + Regression)
Automated essay scoring with feedback.
"""
import torch
import torch.nn as nn


class EssayGrader(nn.Module):
    """
    DistilBERT-based essay grader with multi-task heads.
    
    Input: tokenized essay (input_ids, attention_mask)
    Outputs: score (0-10), grammar score, content score
    """
    
    def __init__(self):
        super().__init__()
        
        from transformers import DistilBertModel
        self.bert = DistilBertModel.from_pretrained("distilbert-base-uncased")
        
        hidden_size = self.bert.config.hidden_size  # 768
        
        # Freeze early layers for efficiency
        for param in list(self.bert.parameters())[:-20]:
            param.requires_grad = False
        
        # Shared representation
        self.shared = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
        )
        
        # Task-specific heads
        self.score_head = nn.Sequential(
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),  # Output 0-1, scale to 0-10
        )
        
        self.grammar_head = nn.Sequential(
            nn.Linear(256, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )
        
        self.content_head = nn.Sequential(
            nn.Linear(256, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )
    
    def forward(self, input_ids, attention_mask):
        # Get BERT embeddings
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        
        # Use [CLS] token representation
        cls_output = outputs.last_hidden_state[:, 0, :]  # (batch, 768)
        
        shared = self.shared(cls_output)
        
        score = self.score_head(shared) * 10  # Scale to 0-10
        grammar = self.grammar_head(shared) * 10
        content = self.content_head(shared) * 10
        
        return score, grammar, content


class EssayDataset(torch.utils.data.Dataset):
    """Synthetic essay dataset for demo."""
    
    def __init__(self, num_samples=1000, max_length=512):
        self.num_samples = num_samples
        self.max_length = max_length
        # Random token IDs (simulating tokenized essays)
        self.input_ids = torch.randint(100, 30000, (num_samples, max_length))
        self.attention_mask = torch.ones(num_samples, max_length)
        # Random scores
        self.scores = torch.rand(num_samples, 1) * 10
        self.grammar = torch.rand(num_samples, 1) * 10
        self.content = torch.rand(num_samples, 1) * 10
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "score": self.scores[idx],
            "grammar": self.grammar[idx],
            "content": self.content[idx],
        }
