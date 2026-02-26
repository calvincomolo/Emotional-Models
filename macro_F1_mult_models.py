import numpy as np
import torch
from datasets import load_dataset
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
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
print(f"Using device: {DEVICE}")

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
        train_ds["text"],
        np.array(train_ds["label"]),
        val_ds["text"],
        np.array(val_ds["label"]),
        test_ds["text"],
        np.array(test_ds["label"]),
        label_names,
        num_classes,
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
        batch_size=BATCH_SIZE_TRAIN,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.tensor(X_val, dtype=torch.float32),
                      torch.tensor(y_val, dtype=torch.long)),
        batch_size=BATCH_SIZE_TRAIN,
        shuffle=False,
    )
    test_loader = DataLoader(
        TensorDataset(torch.tensor(X_test, dtype=torch.float32),
                      torch.tensor(y_test, dtype=torch.long)),
        batch_size=BATCH_SIZE_TRAIN,
        shuffle=False,
    )
    return train_loader, val_loader, test_loader

# ---------------------------------------------------------
# TRAIN CLASSIFIER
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

        # VALIDATE
        ann.eval()
        preds, true = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                out = ann(xb.to(device))
                preds.extend(out.argmax(1).cpu().numpy().tolist())
                true.extend(yb.numpy().tolist())

        val_acc = accuracy_score(true, preds)
        print(f"Epoch {epoch} – Val Acc: {val_acc:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            best_state = ann.state_dict()

    ann.load_state_dict(best_state)
    return ann


# ---------------------------------------------------------
# TEST + F1
# ---------------------------------------------------------

def evaluate_model(model, test_loader):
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
# MAIN – MULTI-MODEL PIPELINE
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

        # Compute embeddings
        X_train = compute_embeddings(emb_model, X_train_txt)
        X_val = compute_embeddings(emb_model, X_val_txt)
        X_test = compute_embeddings(emb_model, X_test_txt)

        input_dim = X_train.shape[1]

        # Dataloaders
        train_loader, val_loader, test_loader = prepare_dataloaders(
            X_train, y_train, X_val, y_val, X_test, y_test
        )

        # Train
        classifier = train_ann_classifier(input_dim, num_classes, train_loader, val_loader, DEVICE)

        # Test
        acc, f1, cm = evaluate_model(classifier, test_loader)

        print("\n===== TEST RESULTS =====")
        print(f"Accuracy:   {acc:.4f}")
        print(f"Macro-F1:   {f1:.4f}")
        print("Confusion Matrix:")
        print(cm)

        results.append((model_name, acc, f1))

    print("\n\n========= SUMMARY TABLE =========")
    for name, acc, f1 in results:
        print(f"{name}:  Accuracy={acc:.4f}   Macro-F1={f1:.4f}")


if __name__ == "__main__":
    main()
