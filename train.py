import os
import re
import json
import random
import torch
import numpy as np
from datasets import load_dataset
from torch.utils.data import Dataset
from sklearn.metrics import precision_recall_fscore_support, accuracy_score, f1_score
from transformers import (
    BertTokenizerFast,
    BertForTokenClassification,
    TrainingArguments,
    Trainer,
)

# ==== CONFIG ====
MODEL_NAME = "cointegrated/rubert-tiny"
OUTPUT_DIR = "./spacer_model"
MAX_LEN = 256
NUM_EPOCHS = 3
BATCH_SIZE = 128
SEED = 42
PARQUET_FILES = [
    "https://huggingface.co/datasets/PleIAs/Russian-PD/resolve/main/russian_pd_1.parquet"
]

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# ==== HELPERS ====
def make_pairs_from_line(line: str):
    line = line.strip()
    if len(line) < 10 or " " not in line:
        return None
    clean = line.replace(" ", "")
    labels = []
    for ch in line:
        if ch == " ":
            if labels:
                labels[-1] = 1
        else:
            labels.append(0)
    return clean, labels


# ==== LOAD DATA ====
print("Loading Russian-PD parquet (subset)...")
ds = load_dataset("parquet", data_files=PARQUET_FILES, split="train")

pairs = []
for row in ds.select(range(1997)):
    text = row["text"]
    if not isinstance(text, str):
        continue
    for line in re.split(r"[.\n!?…]+", text):
        p = make_pairs_from_line(line)
        if p:
            pairs.append(p)

print("Generated pairs:", len(pairs))

random.shuffle(pairs)
split = int(0.9 * len(pairs))
train_pairs = pairs[:split]
val_pairs = pairs[split:]


# ==== DATASET CLASS ====
class SpaceDataset(Dataset):
    def __init__(self, pairs, tokenizer):
        self.pairs = pairs
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        clean, labels = self.pairs[idx]
        enc = self.tokenizer(
            list(clean),
            is_split_into_words=True,
            truncation=True,
            padding="max_length",
            max_length=MAX_LEN,
            return_tensors="pt",
        )
        lab = labels[:MAX_LEN] + [0] * (MAX_LEN - len(labels))
        enc["labels"] = torch.tensor(lab, dtype=torch.long)
        return {k: v.squeeze(0) for k, v in enc.items()}


tokenizer = BertTokenizerFast.from_pretrained(MODEL_NAME)
train_ds = SpaceDataset(train_pairs, tokenizer)
val_ds = SpaceDataset(val_pairs, tokenizer)


# ==== MODEL ====
model = BertForTokenClassification.from_pretrained(MODEL_NAME, num_labels=2)


# ==== METRICS ====
def compute_metrics(p):
    preds = p.predictions.argmax(-1).flatten()
    labels = p.label_ids.flatten()
    mask = labels != -100
    preds = preds[mask]
    labels = labels[mask]
    acc = accuracy_score(labels, preds)
    prec, rec, f1, _ = precision_recall_fscore_support(labels, preds, average="binary", zero_division=0)
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}


# ==== TRAINER WITH CLASS WEIGHTS ====
class WeightedTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        class_weights = torch.tensor([1.0, 3.0], device=logits.device)
        loss_fct = torch.nn.CrossEntropyLoss(weight=class_weights)
        loss = loss_fct(logits.view(-1, logits.size(-1)), labels.view(-1))
        return (loss, outputs) if return_outputs else loss


args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    eval_strategy="epoch",
    save_strategy="epoch",
    num_train_epochs=NUM_EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=256,
    learning_rate=3e-5,
    weight_decay=0.01,
    logging_steps=50,
    save_total_limit=2,
    seed=SEED,
    dataloader_num_workers=4,
    dataloader_pin_memory=True,
    bf16=True,   # A100 поддерживает bf16 (быстрее и стабильнее)
    fp16=False,
    report_to="none"  # отключаем wandb
)

trainer = WeightedTrainer(
    model=model,
    args=args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    compute_metrics=compute_metrics,
)

trainer.train()


# ==== TUNE THRESHOLD ====
def tune_threshold(model, tokenizer, dataset, sample_limit=2000):
    model.eval()
    all_scores, all_labels = [], []
    taken = 0
    loader = torch.utils.data.DataLoader(dataset, batch_size=64)
    for batch in loader:
        if taken >= sample_limit:
            break
        taken += batch["input_ids"].size(0)
        with torch.no_grad():
            logits = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"]
            ).logits
            scores = (logits[..., 1] - logits[..., 0]).flatten().cpu().numpy()
        labels = batch["labels"].flatten().cpu().numpy()
        mask = labels != -100
        all_scores.extend(scores[mask])
        all_labels.extend(labels[mask])

    best_t, best_f1 = 0.0, -1.0
    for t in np.linspace(-2.5, 2.5, 41):
        preds = (np.array(all_scores) > t).astype(int)
        f1 = f1_score(all_labels, preds, zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return float(best_t), float(best_f1)


best_t, best_f1 = tune_threshold(model, tokenizer, val_ds)
print(f"Best threshold on val: {best_t:.3f} (F1={best_f1:.3f})")

# ==== SAVE ====
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
with open(os.path.join(OUTPUT_DIR, "threshold.json"), "w") as f:
    json.dump({"logit_threshold": best_t}, f)

print("Training finished and model saved.")