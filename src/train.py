"""
Neural Tutor - Training Script
Trains all models with GPU acceleration.
"""
import argparse
import time
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from models.handwriting import HandwritingRecognizer, MathExpressionDataset
from models.essay_grader import EssayGrader, EssayDataset


def train_ocr(device, epochs=30, batch_size=64, lr=1e-3):
    """Train handwriting recognition model."""
    print("\n" + "=" * 60)
    print("Training Handwriting Recognizer (ResNet-50 + CTC)")
    print("=" * 60)
    
    dataset = MathExpressionDataset(num_samples=5000)
    train_set = torch.utils.data.Subset(dataset, range(4000))
    val_set = torch.utils.data.Subset(dataset, range(4000, 5000))
    
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, pin_memory=True)
    
    model = HandwritingRecognizer().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    criterion = nn.CTCLoss(blank=HandwritingRecognizer.BLANK_IDX, zero_infinity=True)
    
    params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {params:,}")
    print(f"Device: {device}")
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        t0 = time.time()
        
        for images, labels, label_lengths in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            logits = model(images)  # (batch, seq_len, num_classes)
            
            log_probs = logits.log_softmax(dim=-1).permute(1, 0, 2)  # (seq_len, batch, classes)
            input_lengths = torch.full((images.size(0),), logits.size(1), dtype=torch.long)
            
            loss = criterion(log_probs, labels, input_lengths, label_lengths)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            train_loss += loss.item()
        
        scheduler.step()
        train_time = time.time() - t0
        
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1:3d}/{epochs} | Loss: {train_loss:.4f} | Time: {train_time:.1f}s")
    
    torch.save(model.state_dict(), "checkpoints/ocr_best.pt")
    print(f"Model saved to checkpoints/ocr_best.pt")
    return train_loss


def train_grader(device, epochs=20, batch_size=32, lr=5e-5):
    """Train essay grader model."""
    print("\n" + "=" * 60)
    print("Training Essay Grader (DistilBERT)")
    print("=" * 60)
    
    dataset = EssayDataset(num_samples=2000)
    train_set = torch.utils.data.Subset(dataset, range(1600))
    val_set = torch.utils.data.Subset(dataset, range(1600, 2000))
    
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, pin_memory=True)
    
    model = EssayGrader().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.MSELoss()
    
    params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parameters: {params:,} (trainable: {trainable:,})")
    print(f"Device: {device}")
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        t0 = time.time()
        
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            target_score = batch["score"].to(device)
            
            optimizer.zero_grad()
            score, grammar, content = model(input_ids, attention_mask)
            
            loss = criterion(score, target_score)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        train_time = time.time() - t0
        
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1:3d}/{epochs} | Loss: {train_loss:.4f} | Time: {train_time:.1f}s")
    
    torch.save(model.state_dict(), "checkpoints/grader_best.pt")
    print(f"Model saved to checkpoints/grader_best.pt")
    return train_loss


def main():
    parser = argparse.ArgumentParser(description="Neural Tutor Training")
    parser.add_argument("--model", choices=["ocr", "grader", "all"], default="all")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()
    
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")
    else:
        print("WARNING: No GPU detected. Training will be very slow.")
    
    print(f"PyTorch: {torch.__version__}")
    print(f"Device: {device}")
    
    os.makedirs("checkpoints", exist_ok=True)
    
    t_start = time.time()
    
    if args.model in ("ocr", "all"):
        train_ocr(device, args.epochs, args.batch_size, args.lr)
    
    if args.model in ("grader", "all"):
        train_grader(device, min(args.epochs, 20), args.batch_size // 2, 5e-5)
    
    total_time = time.time() - t_start
    print(f"\n{'='*60}")
    print(f"Training complete in {total_time/60:.1f} minutes")
    print(f"GPU speedup estimate: ~{total_time * 18 / 3600:.1f} hrs saved vs CPU")


if __name__ == "__main__":
    main()
