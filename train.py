"""
train.py
Robust training script for fine-tuning DistilBERT on the Fake/Real news dataset.

Features:
- Loads data from data/True.csv and data/Fake.csv
- Preprocessing: title + text combined
- Tokenization with DistilBertTokenizerFast
- Training with torch.optim.AdamW and transformers scheduler
- Checkpoint saving (.pt) and HF-style save_pretrained
- Graceful Ctrl+C handling to save checkpoint
- Resume from checkpoint (--resume_from_checkpoint)
"""
import os
import argparse
import time
import signal
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification,
    get_linear_schedule_with_warmup
)
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

terminate_training = False

def _signal_handler(sig, frame):
    global terminate_training
    print(f"\n⚠️ Received signal {sig}. Will save checkpoint and stop at the next safe point.")
    terminate_training = True

signal.signal(signal.SIGINT, _signal_handler)
signal.signal(signal.SIGTERM, _signal_handler)

class NewsDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=512):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = int(self.labels[idx])
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

def load_data(data_dir):
    true_path = os.path.join(data_dir, 'True.csv')
    fake_path = os.path.join(data_dir, 'Fake.csv')
    if not os.path.exists(true_path) or not os.path.exists(fake_path):
        raise FileNotFoundError("True.csv and/or Fake.csv not found in data directory.")
    true_df = pd.read_csv(true_path)
    fake_df = pd.read_csv(fake_path)
    true_df['label'] = 1
    fake_df['label'] = 0
    df = pd.concat([true_df, fake_df], ignore_index=True)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    print(f"✅ Loaded {len(df)} articles (Real: {len(true_df)}, Fake: {len(fake_df)})")
    return df

def preprocess_data(df):
    df['full_text'] = df['title'].fillna('') + ' ' + df['text'].fillna('')
    df = df[df['full_text'].str.strip().str.len() > 0]
    df = df.drop_duplicates(subset=['full_text'])
    print(f"✅ Preprocessed {len(df)} articles")
    return df['full_text'].values, df['label'].values

def save_checkpoint(model, optimizer, scheduler, epoch, output_dir, tokenizer=None, step=None, prefix="checkpoint"):
    os.makedirs(output_dir, exist_ok=True)
    ts = int(time.time())
    step_suffix = f"_step_{step}" if step is not None else ""
    ckpt_name = f"{prefix}_epoch_{epoch}{step_suffix}_{ts}.pt"
    ckpt_path = os.path.join(output_dir, ckpt_name)
    state = {
        "epoch": epoch,
        "step": step,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "timestamp": ts
    }
    torch.save(state, ckpt_path)
    hf_dir = os.path.join(output_dir, f"hf_epoch_{epoch}{step_suffix}_{ts}")
    os.makedirs(hf_dir, exist_ok=True)
    model.save_pretrained(hf_dir)
    if tokenizer is not None:
        try:
            tokenizer.save_pretrained(hf_dir)
        except Exception:
            pass
    print(f"💾 Saved checkpoint: {ckpt_path}")
    print(f"💾 Saved HF weights to: {hf_dir}")
    return ckpt_path, hf_dir

def load_torch_checkpoint(ckpt_path, model, optimizer=None, scheduler=None, device='cpu'):
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None and checkpoint.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if scheduler is not None and checkpoint.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    start_epoch = checkpoint.get("epoch", 0) + 1
    step = checkpoint.get("step", None)
    print(f"🔁 Loaded checkpoint {ckpt_path} — resume from epoch {start_epoch}, step {step}")
    return start_epoch, step

def train_epoch(model, data_loader, optimizer, scheduler, device, epoch, args, tokenizer):
    global terminate_training
    model.train()
    total_loss = 0.0
    predictions = []
    true_labels = []
    progress_bar = tqdm(enumerate(data_loader), total=len(data_loader), desc=f"Training Epoch {epoch+1}")
    global_step = 0
    for step, batch in progress_bar:
        if terminate_training:
            print("\n⚠️ Termination requested during training loop. Saving checkpoint...")
            save_checkpoint(model, optimizer, scheduler, epoch, args.output_dir, tokenizer=tokenizer, step=global_step)
            raise KeyboardInterrupt("Training interrupted by user.")
        optimizer.zero_grad()
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss
        total_loss += loss.item()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        logits = outputs.logits
        preds = torch.argmax(logits, dim=1).cpu().numpy()
        predictions.extend(preds)
        true_labels.extend(labels.cpu().numpy())
        global_step += 1
        progress_bar.set_postfix({'loss': loss.item(), 'step': global_step})
        if args.save_every_steps and (global_step % args.save_every_steps == 0):
            print(f"\n🔁 Periodic checkpoint at epoch {epoch+1}, step {global_step}")
            save_checkpoint(model, optimizer, scheduler, epoch, args.output_dir, tokenizer=tokenizer, step=global_step)
    avg_loss = total_loss / len(data_loader)
    accuracy = accuracy_score(true_labels, predictions)
    return avg_loss, accuracy

def evaluate(model, data_loader, device):
    model.eval()
    predictions = []
    true_labels = []
    total_loss = 0.0
    with torch.no_grad():
        for batch in tqdm(data_loader, desc="Evaluating"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            total_loss += outputs.loss.item()
            logits = outputs.logits
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            predictions.extend(preds)
            true_labels.extend(labels.cpu().numpy())
    avg_loss = total_loss / len(data_loader)
    accuracy = accuracy_score(true_labels, predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(true_labels, predictions, average='binary')
    return avg_loss, accuracy, precision, recall, f1

def main(args):
    print("🚀 Starting training")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    df = load_data(args.data_dir)
    texts, labels = preprocess_data(df)
    X_train, X_temp, y_train, y_temp = train_test_split(texts, labels, test_size=0.3, random_state=42, stratify=labels)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)
    print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    tokenizer = DistilBertTokenizerFast.from_pretrained('distilbert-base-uncased')
    train_dataset = NewsDataset(X_train, y_train, tokenizer, args.max_length)
    val_dataset = NewsDataset(X_val, y_val, tokenizer, args.max_length)
    test_dataset = NewsDataset(X_test, y_test, tokenizer, args.max_length)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size)
    model = DistilBertForSequenceClassification.from_pretrained('distilbert-base-uncased', num_labels=2)
    model.to(device)
    optimizer = AdamW(model.parameters(), lr=args.learning_rate)
    total_steps = len(train_loader) * max(1, args.epochs)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=total_steps)
    start_epoch = 0
    if args.resume_from_checkpoint:
        ckpt = args.resume_from_checkpoint
        if os.path.isdir(ckpt):
            print(f"Loading HF weights from {ckpt} (no optimizer state).")
            model = DistilBertForSequenceClassification.from_pretrained(ckpt)
            model.to(device)
            try:
                tokenizer = DistilBertTokenizerFast.from_pretrained(ckpt)
            except Exception:
                pass
            start_epoch = 0
        elif os.path.isfile(ckpt):
            print(f"Loading torch checkpoint from {ckpt}")
            start_epoch, _ = load_torch_checkpoint(ckpt, model, optimizer=optimizer, scheduler=scheduler, device=device)
        else:
            print(f"resume_from_checkpoint path not found: {ckpt}. Starting from scratch.")
    best_val_acc = 0.0
    try:
        for epoch in range(start_epoch, args.epochs):
            print(f"\n=== Epoch {epoch+1}/{args.epochs} ===")
            train_loss, train_acc = train_epoch(model, train_loader, optimizer, scheduler, device, epoch, args, tokenizer)
            val_loss, val_acc, val_prec, val_rec, val_f1 = evaluate(model, val_loader, device)
            print(f"Train loss {train_loss:.4f} acc {train_acc:.4f}")
            print(f"Val   loss {val_loss:.4f} acc {val_acc:.4f} prec {val_prec:.4f} rec {val_rec:.4f} f1 {val_f1:.4f}")
            print("Saving epoch checkpoint...")
            save_checkpoint(model, optimizer, scheduler, epoch, args.output_dir, tokenizer=tokenizer, step=None)
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_dir = os.path.join(args.output_dir, "best_model")
                os.makedirs(best_dir, exist_ok=True)
                model.save_pretrained(best_dir)
                tokenizer.save_pretrained(best_dir)
                print(f"Saved best model to {best_dir}")
            if terminate_training:
                print("Termination requested, stopping training.")
                break
    except KeyboardInterrupt:
        print("Training interrupted. Checkpoints saved.")
    print("\nFinal evaluation on test set:")
    best_dir = os.path.join(args.output_dir, "best_model")
    if os.path.isdir(best_dir):
        print(f"Loading best model from {best_dir}")
        model = DistilBertForSequenceClassification.from_pretrained(best_dir)
        model.to(device)
    test_loss, test_acc, test_prec, test_rec, test_f1 = evaluate(model, test_loader, device)
    print(f"Test accuracy {test_acc:.4f}, precision {test_prec:.4f}, recall {test_rec:.4f}, f1 {test_f1:.4f}")
    print(f"Done. Artifacts & checkpoints in {args.output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='./data')
    parser.add_argument('--output_dir', type=str, default='./model')
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--max_length', type=int, default=512)
    parser.add_argument('--learning_rate', type=float, default=2e-5)
    parser.add_argument('--resume_from_checkpoint', type=str, default=None)
    parser.add_argument('--save_every_steps', type=int, default=500)
    args = parser.parse_args()
    main(args)