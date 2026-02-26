import os
import numpy as np
import torch
import matplotlib.pyplot as plt
import pandas as pd

from datasets import load_dataset
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.linear_model import LogisticRegression
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sentence_transformers import SentenceTransformer
from tqdm.auto import tqdm

# ---------------------------------------------------------
# CONFIG
# ---------------------------------------------------------

MODELS_TO_TEST = [
    "sentence-transformers/all-MiniLM-L6-v2",
    "sentence-transformers/all-mpnet-base-v2",
    "sentence-transformers/all-distilroberta-v1",
]

BATCH_SIZE_EMB = 64
BATCH_SIZE_TRAIN = 64
EPOCHS = 15
LR = 1e-3
SEED = 2025

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\nUsing device: {DEVICE}\n")

OUTPUT_DIR = "results_figures"
os.makedirs(OUTPUT_DIR, exist_ok=True)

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

def train_ann_classifier(input_dim, num_classes, train_loader, val_loader):
    ann = ANNClassifier(input_dim, num_classes).to(DEVICE)
    optimizer = torch.optim.Adam(ann.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()

    best_acc = 0.0
    best_state = None

    for epoch in range(1, EPOCHS + 1):
        ann.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(ann(xb), yb)
            loss.backward()
            optimizer.step()

        ann.eval()
        preds, true = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                out = ann(xb.to(DEVICE))
                preds.extend(out.argmax(1).cpu().numpy())
                true.extend(yb.numpy())

        val_acc = accuracy_score(true, preds)
        print(f"Epoch {epoch} – ANN Val Acc: {val_acc:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            best_state = ann.state_dict()

    ann.load_state_dict(best_state)
    return ann


# ---------------------------------------------------------
# EVALUATION
# ---------------------------------------------------------

def evaluate_model(model, test_loader):
    model.eval()
    preds, true = [], []
    with torch.no_grad():
        for xb, yb in test_loader:
            logits = model(xb.to(DEVICE))
            preds.extend(logits.argmax(1).cpu().numpy())
            true.extend(yb.numpy())

    acc = accuracy_score(true, preds)
    f1 = f1_score(true, preds, average="macro")
    cm = confusion_matrix(true, preds)
    return acc, f1, cm


def train_logistic_regression(X_train, y_train, X_val, y_val):
    print("\nTraining Logistic Regression...")
    model = LogisticRegression(
        max_iter=2000,
        n_jobs=-1,
        solver="lbfgs",
        multi_class="auto"
    )
    model.fit(X_train, y_train)

    val_acc = accuracy_score(y_val, model.predict(X_val))
    print(f"LR Validation Accuracy: {val_acc:.4f}")
    return model


# ---------------------------------------------------------
# PLOTTING
# ---------------------------------------------------------

def plot_confusion_matrix(cm, labels, title, filename):
    plt.figure()
    plt.imshow(cm)
    plt.xticks(range(len(labels)), labels, rotation=45)
    plt.yticks(range(len(labels)), labels)
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.title(title)
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, filename))
    plt.close()


def save_summary_table(results):
    df = pd.DataFrame(results, columns=["Model", "Accuracy", "Macro-F1"])
    df.to_csv(os.path.join(OUTPUT_DIR, "summary_results.csv"), index=False)

    plt.figure()
    plt.axis("off")
    table = plt.table(
        cellText=df.round(4).values,
        colLabels=df.columns,
        loc="center"
    )
    table.scale(1, 1.5)
    plt.savefig(os.path.join(OUTPUT_DIR, "summary_table.png"), bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():
    set_seed(SEED)

    X_train_txt, y_train, X_val_txt, y_val, X_test_txt, y_test, label_names, num_classes = load_emotion_dataset()

    results = []

    for model_name in MODELS_TO_TEST:
        print("\n=======================================")
        print(f"Running model: {model_name}")
        print("=======================================\n")

        emb_model = SentenceTransformer(model_name)

        X_train = compute_embeddings(emb_model, X_train_txt)
        X_val   = compute_embeddings(emb_model, X_val_txt)
        X_test  = compute_embeddings(emb_model, X_test_txt)

        train_loader, val_loader, test_loader = prepare_dataloaders(
            X_train, y_train, X_val, y_val, X_test, y_test
        )

        # ANN
        ann = train_ann_classifier(X_train.shape[1], num_classes, train_loader, val_loader)
        ann_acc, ann_f1, ann_cm = evaluate_model(ann, test_loader)

        print("\n===== ANN RESULTS =====")
        print(f"Accuracy: {ann_acc:.4f}")
        print(f"Macro-F1: {ann_f1:.4f}")

        plot_confusion_matrix(
            ann_cm, label_names,
            f"{model_name} – ANN",
            f"{model_name.replace('/', '_')}_ANN_cm.png"
        )

        results.append((model_name + " (ANN)", ann_acc, ann_f1))

        # Logistic Regression
        lr_model = train_logistic_regression(X_train, y_train, X_val, y_val)
        lr_acc, lr_f1, lr_cm = (
            accuracy_score(y_test, lr_model.predict(X_test)),
            f1_score(y_test, lr_model.predict(X_test), average="macro"),
            confusion_matrix(y_test, lr_model.predict(X_test))
        )

        print("\n===== LOGISTIC REGRESSION RESULTS =====")
        print(f"Accuracy: {lr_acc:.4f}")
        print(f"Macro-F1: {lr_f1:.4f}")

        plot_confusion_matrix(
            lr_cm, label_names,
            f"{model_name} – Logistic Regression",
            f"{model_name.replace('/', '_')}_LR_cm.png"
        )

        results.append((model_name + " (LR)", lr_acc, lr_f1))

    print("\n========= SUMMARY =========")
    for name, acc, f1 in results:
        print(f"{name}: Accuracy={acc:.4f} | Macro-F1={f1:.4f}")

    save_summary_table(results)
    print(f"\nAll figures saved in folder: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
