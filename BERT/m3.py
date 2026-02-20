import pandas as pd
import numpy as np
import random
import torch

#predefined random seeds
seed_list = [42, 7, 100, 99, 13, 1, 2, 3, 4, 5]

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # For reproducibility on GPU
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


df = pd.read_json("inputs.json")

#print out label distribution
df['label'].value_counts()

from torch.utils.data import Dataset
import torch
from transformers import BertTokenizer

tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

class TextDataset(Dataset):
    def __init__(self, dataframe, tokenizer, max_len=512):
        self.rules = dataframe['rules'].apply(lambda x: " ".join(x)).tolist()
        self.descriptions = dataframe['description'].tolist()
        self.labels = dataframe['label'].tolist()
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.rules[idx],
            self.descriptions[idx],
            truncation=True,
            padding='max_length',
            max_length=self.max_len,
            return_tensors='pt'
        )
        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'labels': torch.tensor(self.labels[idx], dtype=torch.long)
        }

import torch
import torch.nn as nn
from transformers import BertModel
from transformers.modeling_outputs import SequenceClassifierOutput

class BERTBinaryClassifierCE(nn.Module):
    def __init__(self, bert_model_name="bert-base-uncased", drop_p=0.3):
        super().__init__()
        self.bert = BertModel.from_pretrained(bert_model_name)

        # Freeze all BERT params
        for param in self.bert.parameters():
            param.requires_grad = False
        hidden_size = self.bert.config.hidden_size  # 768 for base
        self.drop = nn.Dropout(0.3)

        # Simple classifier head
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        token_emb = outputs.last_hidden_state
        mask = attention_mask.unsqueeze(-1).type_as(token_emb)   # [B, L, 1]
        summed = (token_emb * mask).sum(dim=1)                   # [B, H]
        counts = mask.sum(dim=1).clamp(min=1e-9)                 # [B, 1]
        mean_pooled = summed / counts                            # [B, H]
        mean_pooled = self.drop(mean_pooled) #dropout right after bert
        logits = self.classifier(mean_pooled)  # [B, 2]
        return logits

from tqdm import tqdm
import torch

def train_epoch(model, dataloader, optimizer, loss_fn, device, epoch):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    # Progress bar for this epoch
    progress_bar = tqdm(dataloader, desc=f"Epoch {epoch+1} [Training]", leave=False)

    for batch in progress_bar:
        # Move batch to device
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].float().to(device)
        labels = labels.unsqueeze(1)

        # Forward pass
        logits = model(input_ids, attention_mask=attention_mask)

        # Loss
        loss = loss_fn(logits, labels)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Accuracy
        probs = torch.sigmoid(logits)
        preds = (probs > 0.5).long()
        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (preds == labels.long()).sum().item()
        total_samples += batch_size

        # Update progress bar with running avg
        avg_loss = total_loss / total_samples
        avg_acc = total_correct / total_samples
        progress_bar.set_postfix({"Loss": f"{avg_loss:.4f}", "Acc": f"{avg_acc:.4f}"})

    # Return average loss & accuracy for this epoch
    avg_loss = total_loss / total_samples
    avg_acc = total_correct / total_samples
    return avg_loss, avg_acc

from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

def evaluate_test(test_model, test_loader, device):
    test_model.eval()  # set dropout/batchnorm layers to eval mode
    all_preds = []
    all_labels = []

    with torch.no_grad():  # no gradient tracking in eval
        for batch in test_loader:
            # Move batch to device
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            # Forward pass
            logits = test_model(input_ids, attention_mask=attention_mask)
            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).long().squeeze(1)
            # Collect predictions + labels
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())

    # Compute metrics
    acc = accuracy_score(all_labels, all_preds)
    cm = confusion_matrix(all_labels, all_preds)
    report = classification_report(all_labels, all_preds)

    print(f"Test Accuracy: {acc:.4f}")
    print("Confusion Matrix:")
    print(cm)
    print("Classification Report:")
    print(report)

    return acc, cm, report

from torch.optim import AdamW
import torch.nn as nn
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
loss_fn = nn.BCEWithLogitsLoss()
num_epochs = 20

all_train_losses = []   # list of length 10, each is length 20
all_train_accs = []     # list of length 10, each is length 20
all_seed_metrics = []   # list of 10 dicts (test metrics)

for seed in seed_list:
    print(f"\n===== RUN seed={seed} =====")
    set_seed(seed)

    # 1) Split (train + test only), controlled by seed
    train_df, test_df = train_test_split(
        df,
        test_size=0.30,
        stratify=df["label"],
        random_state=seed
    )

    # 2) Datasets + loaders (must be INSIDE loop)
    train_dataset = TextDataset(train_df, tokenizer)
    test_dataset  = TextDataset(test_df, tokenizer)

    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
    test_loader  = DataLoader(test_dataset, batch_size=16, shuffle=False)

    # 3) Model + optimizer
    model = BERTBinaryClassifierCE().to(device)
    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=1e-3,
        weight_decay=0.1
    )

    # 4) Train (collect curves)
    run_train_losses, run_train_accs = [], []
    for epoch in range(num_epochs):
        train_loss, train_acc = train_epoch(
            model, train_loader, optimizer, loss_fn, device, epoch
        )
        run_train_losses.append(train_loss)
        run_train_accs.append(train_acc)

    # Store curves for plotting mean/std across seeds
    all_train_losses.append(run_train_losses)
    all_train_accs.append(run_train_accs)

    # 5) Evaluate on test for this seed (store metrics)
    test_acc, test_cm, test_report = evaluate_test(model, test_loader, device)

    all_seed_metrics.append({
        "seed": seed,
        "test_acc": test_acc,
        "test_cm": test_cm,
        "test_report": test_report
    })

print("\n==============================")
print(" Training Complete (10 seeds)")
print("==============================")
for r in all_seed_metrics:
    print(f"Seed={r['seed']} | Test Acc={r['test_acc']:.4f}")

import matplotlib.pyplot as plt


all_train_losses = np.array(all_train_losses)
all_train_accs   = np.array(all_train_accs)

# ===== Combined Loss Plot (Min-Max Shading) =====
plt.figure(figsize=(8,5))

epochs = np.arange(all_train_losses.shape[1])

# Train Loss
train_mean = all_train_losses.mean(axis=0)
train_min = all_train_losses.min(axis=0)
train_max = all_train_losses.max(axis=0)
plt.plot(epochs, train_mean, label="Train Mean Loss", linewidth=2)
plt.fill_between(epochs, train_min, train_max, alpha=0.2)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training Loss (Across Seeds)")
plt.grid(True)
plt.legend()
plt.show()


# ===== Combined Accuracy Plot (Min-Max Shading) =====
plt.figure(figsize=(8,5))

# Train Accuracy
train_mean = all_train_accs.mean(axis=0)
train_min = all_train_accs.min(axis=0)
train_max = all_train_accs.max(axis=0)
plt.plot(epochs, train_mean, label="Train Mean Acc", linewidth=2)
plt.fill_between(epochs, train_min, train_max, alpha=0.2)

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Training Accuracy (Across Seeds)")
plt.grid(True)
plt.legend()
plt.show()