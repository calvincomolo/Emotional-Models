# tp2_with_zeroshot.py
import os
import numpy as np
import torch
from datasets import load_dataset
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.linear_model import LogisticRegression
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sentence_transformers import SentenceTransformer
from transformers import pipeline
from tqdm.auto import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------------------------------------------------
# CONFIG
# ---------------------------------------------------------

# embedding models to test (supervised part)
EMBEDDING_MODELS = [
    "sentence-transformers/all-MiniLM-L6-v2",
    "sentence-transformers/all-mpnet-base-v2",
    "sentence-transformers/all-distilroberta-v1",
]

# zero-shot NLI models to test (no training)
ZEROSHOT_MODELS = [
    "facebook/bart-large-mnli",
    "roberta-large-mnli",
]

BATCH_SIZE_EMB = 64
BATCH_SIZE_TRAIN = 64
EPOCHS = 15
LR = 1e-3
SEED = 2025

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ZEROSHOT_DEVICE = 0 if torch.cuda.is_available() else -1  # pipeline device param
OUTPUT_DIR = "confusion_matrices"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print(f"\nUsing device (supervised tensors): {DEVICE}")
print(f"Using device for zero-shot pipeline: {'cuda:0' if ZEROSHOT_DEVICE==0 else 'cpu'}\n")

# ---------------------------------------------------------
# HELPERS
# ---------------------------------------------------------

def set_seed(seed: int = 42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ANNClassifier(nn.Module):
    def __init__(self, input_dim: int, num_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.net(x)


# ---------------------------------------------------------
# LOAD DATASET
# ---------------------------------------------------------

def load_emotion_dataset():
    ds = load_dataset("dair-ai/emotion")
    train_ds = ds["train"]
    val_ds = ds["validation"]
    test_ds = ds["test"]

    label_names = train_ds.features["label"].names
    num_classes = len(label_names)

    return (
        train_ds["text"], np.array(train_ds["label"]),
        val_ds["text"],   np.array(val_ds["label"]),
        test_ds["text"],  np.array(test_ds["label"]),
        label_names, num_classes
    )


# ---------------------------------------------------------
# EMBEDDINGS
# ---------------------------------------------------------

def compute_embeddings(model, texts):
    return model.encode(
        texts,
        batch_size=BATCH_SIZE_EMB,
        convert_to_numpy=True,
        show_progress_bar=False,
    )


# ---------------------------------------------------------
# DATALOADERS
# ---------------------------------------------------------

def prepare_dataloaders(X_train, y_train, X_val, y_val, X_test, y_test):
    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_train, dtype=torch.float32),
                      torch.tensor(y_train, dtype=torch.long)),
        batch_size=BATCH_SIZE_TRAIN, shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.tensor(X_val, dtype=torch.float32),
                      torch.tensor(y_val, dtype=torch.long)),
        batch_size=BATCH_SIZE_TRAIN, shuffle=False,
    )
    test_loader = DataLoader(
        TensorDataset(torch.tensor(X_test, dtype=torch.float32),
                      torch.tensor(y_test, dtype=torch.long)),
        batch_size=BATCH_SIZE_TRAIN, shuffle=False,
    )
    return train_loader, val_loader, test_loader


# ---------------------------------------------------------
# TRAIN ANN
# ---------------------------------------------------------

def train_ann_classifier(input_dim, num_classes, train_loader, val_loader, device):
    ann = ANNClassifier(input_dim, num_classes).to(device)
    optimizer = torch.optim.Adam(ann.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()

    best_acc = 0.0
    best_state = None

    for epoch in range(1, EPOCHS + 1):
        ann.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(ann(xb), yb)
            loss.backward()
            optimizer.step()

        # VALIDATION
        ann.eval()
        preds, true = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                out = ann(xb.to(device))
                preds.extend(out.argmax(1).cpu().numpy().tolist())
                true.extend(yb.numpy().tolist())

        val_acc = accuracy_score(true, preds)
        print(f"Epoch {epoch} – ANN Val Acc: {val_acc:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            best_state = ann.state_dict()

    ann.load_state_dict(best_state)
    return ann


def evaluate_ann(model, test_loader):
    model.eval()
    preds, true = [], []
    with torch.no_grad():
        for xb, yb in test_loader:
            logits = model(xb.to(DEVICE))
            preds.extend(logits.argmax(1).cpu().numpy().tolist())
            true.extend(yb.numpy().tolist())

    acc = accuracy_score(true, preds)
    f1 = f1_score(true, preds, average="macro")
    cm = confusion_matrix(true, preds)
    return acc, f1, cm


# ---------------------------------------------------------
# LOGISTIC REGRESSION
# ---------------------------------------------------------

def train_logistic_regression(X_train, y_train, X_val, y_val):
    print("\nTraining Logistic Regression...")
    model = LogisticRegression(max_iter=2000, n_jobs=-1, solver="lbfgs", multi_class="auto")
    model.fit(X_train, y_train)
    val_preds = model.predict(X_val)
    val_acc = accuracy_score(y_val, val_preds)
    print(f"LR Validation Accuracy: {val_acc:.4f}")
    return model


def evaluate_logistic_regression(model, X_test, y_test):
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average="macro")
    cm = confusion_matrix(y_test, preds)
    return acc, f1, cm


# ---------------------------------------------------------
# ZERO-SHOT NLI
# ---------------------------------------------------------

def run_zero_shot_pipeline(nli_model_name, candidate_labels, texts, hypothesis_template="This text expresses {}."):
    print(f"\nLoading zero-shot pipeline: {nli_model_name} (device={ZEROSHOT_DEVICE})")
    nli = pipeline("zero-shot-classification", model=nli_model_name, device=ZEROSHOT_DEVICE)

    batch_size = 128
    preds = []
    scores = []

    for i in tqdm(range(0, len(texts), batch_size), desc=f"Zero-shot ({nli_model_name})"):
        batch = texts[i : i + batch_size]
        out = nli(batch, candidate_labels, hypothesis_template=hypothesis_template, multi_label=False)
        if isinstance(out, dict):
            out = [out]
        for res in out:
            preds.append(res["labels"][0])
            scores.append(res["scores"][0])

    return preds, scores


def evaluate_zero_shot(nli_model_name, candidate_labels, X_texts, y_true, label_names, hypothesis_template="This text expresses {}."):
    preds_labels, _ = run_zero_shot_pipeline(nli_model_name, candidate_labels, X_texts, hypothesis_template)
    label_to_idx = {ln: i for i, ln in enumerate(label_names)}
    pred_inds = []
    for pl in preds_labels:
        if pl in label_to_idx:
            pred_inds.append(label_to_idx[pl])
        else:
            key = pl.lower().strip()
            found = None
            for ln in label_names:
                if ln.lower() == key:
                    found = label_to_idx[ln]
                    break
            if found is not None:
                pred_inds.append(found)
            else:
                pred_inds.append(-1)

    pred_for_metrics = [p if p >= 0 else 0 for p in pred_inds]
    acc = accuracy_score(y_true, pred_for_metrics)
    f1 = f1_score(y_true, pred_for_metrics, average="macro")
    cm = confusion_matrix(y_true, pred_for_metrics)

    return acc, f1, cm, preds_labels, pred_inds


def plot_confusion_matrix(cm, labels, title="Confusion Matrix", filename=None):
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", xticklabels=labels, yticklabels=labels, cmap="Blues")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(title)
    if filename:
        plt.savefig(filename, bbox_inches="tight")
        print(f"Saved confusion matrix to: {filename}")
    plt.close()


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():
    set_seed(SEED)

    X_train_txt, y_train, X_val_txt, y_val, X_test_txt, y_test, label_names, num_classes = load_emotion_dataset()

    summary_results = []
    zero_shot_template_results = []  # guarda resultados por template

    # Supervised embeddings
    for emb_name in EMBEDDING_MODELS:
        print("\n" + "="*60)
        print(f"Supervised pipeline – Embedding model: {emb_name}")
        print("="*60 + "\n")

        emb_model = SentenceTransformer(emb_name)
        X_train = compute_embeddings(emb_model, X_train_txt)
        X_val = compute_embeddings(emb_model, X_val_txt)
        X_test = compute_embeddings(emb_model, X_test_txt)

        input_dim = X_train.shape[1]
        train_loader, val_loader, test_loader = prepare_dataloaders(X_train, y_train, X_val, y_val, X_test, y_test)

        # ANN
        ann = train_ann_classifier(input_dim, num_classes, train_loader, val_loader, DEVICE)
        ann_acc, ann_f1, ann_cm = evaluate_ann(ann, test_loader)
        print("\nANN TEST -> Accuracy: {:.4f}  Macro-F1: {:.4f}".format(ann_acc, ann_f1))
        summary_results.append((f"{emb_name} (ANN)", ann_acc, ann_f1))

        # Logistic Regression
        lr_model = train_logistic_regression(X_train, y_train, X_val, y_val)
        lr_acc, lr_f1, lr_cm = evaluate_logistic_regression(lr_model, X_test, y_test)
        print("\nLR TEST  -> Accuracy: {:.4f}  Macro-F1: {:.4f}".format(lr_acc, lr_f1))
        summary_results.append((f"{emb_name} (LR)", lr_acc, lr_f1))

    # Zero-shot NLI
    candidate_labels = label_names
    hypothesis_templates = [
        "This text expresses {}.",
        "The emotion of this sentence is {}.",
        "This message conveys {}."
    ]

    for nli_name in ZEROSHOT_MODELS:
        for template in hypothesis_templates:
            print("\n" + "="*60)
            print(f"Zero-shot pipeline – NLI model: {nli_name} – Template: '{template}'")
            print("="*60 + "\n")

            zs_acc, zs_f1, zs_cm, zs_label_preds, zs_pred_inds = evaluate_zero_shot(
                nli_name, candidate_labels, X_test_txt, y_test, label_names, hypothesis_template=template
            )
            print(f"\nZero-shot TEST -> Accuracy: {zs_acc:.4f}  Macro-F1: {zs_f1:.4f}")
            summary_results.append((f"{nli_name} (Zero-shot) – '{template}'", zs_acc, zs_f1))
            zero_shot_template_results.append((nli_name, template, zs_acc, zs_f1))

            # Save confusion matrix
            safe_template = template.replace(" ", "_").replace(".", "").replace("'", "")
            filename = os.path.join(OUTPUT_DIR, f"{nli_name.replace('/', '_')}_{safe_template}.png")
            plot_confusion_matrix(zs_cm, label_names, title=f"{nli_name} – Zero-shot Confusion Matrix\nTemplate: '{template}'", filename=filename)

    
    print("\n\n" + "#"*10 + " SUMMARY COMPARISON " + "#"*10 + "\n")
    print("{:60s} {:>10s} {:>12s}".format("Model", "Accuracy", "Macro-F1"))
    print("-"*85)
    for name, acc, f1 in summary_results:
        print("{:60s} {:10.4f} {:12.4f}".format(name, acc, f1))

    
    print("\n\n" + "#"*10 + " ZERO-SHOT TEMPLATE COMPARISON " + "#"*10 + "\n")
    print("{:35s} {:45s} {:>10s} {:>12s}".format("NLI Model", "Template", "Accuracy", "Macro-F1"))
    print("-"*110)
    for nli_model, template, acc, f1 in zero_shot_template_results:
        print("{:35s} {:45s} {:10.4f} {:12.4f}".format(nli_model, template, acc, f1))

    print("\nDone.")


if __name__ == "__main__":
    main()
