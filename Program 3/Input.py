

import os, re, math, random, zipfile, subprocess, sys, glob
from collections import Counter
import numpy as np
import matplotlib.pyplot as plt
from tqdm.auto import tqdm

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE)


# ============================================================================
# Code section 5
# ============================================================================
# Load AG News from public CSV files (does not use Hugging Face, avoiding HfUriError)
import pandas as pd

AG_NEWS_BASE = "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv"

def load_ag_news_csv(split):
    url = f"{AG_NEWS_BASE}/{split}.csv"
    frame = pd.read_csv(url, header=None, names=["label", "title", "description"])
    frame["text"] = frame["title"].fillna("").astype(str) + " " + frame["description"].fillna("").astype(str)
    frame["label"] = frame["label"].astype(int) - 1  # convert labels 1-4 to 0-3
    return frame[["text", "label"]].to_dict("records")

ag = {"train": load_ag_news_csv("train"), "test": load_ag_news_csv("test")}
label_names = ["World", "Sports", "Business", "Sci/Tech"]
print("Train rows:", len(ag["train"]))
print("Test rows:", len(ag["test"]))
print("Labels:", label_names)
print(pd.DataFrame(ag["train"]).head())


# ============================================================================
# Code section 6
# ============================================================================
MAX_VOCAB = 30000
MAX_LEN = 80
PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"

def tokenize(text):
    return re.findall(r"[a-z0-9]+|[^\w\s]", text.lower())

counter = Counter()
for row in tqdm(ag["train"], desc="Building vocabulary"):
    counter.update(tokenize(row["text"]))

itos = [PAD_TOKEN, UNK_TOKEN] + [w for w, _ in counter.most_common(MAX_VOCAB - 2)]
stoi = {w:i for i,w in enumerate(itos)}
PAD_ID, UNK_ID = 0, 1

def encode_text(text):
    ids = [stoi.get(tok, UNK_ID) for tok in tokenize(text)[:MAX_LEN]]
    return ids + [PAD_ID] * (MAX_LEN - len(ids))

class AGTextDataset(Dataset):
    def __init__(self, split):
        self.rows = ag[split]
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, idx):
        row = self.rows[idx]
        return torch.tensor(encode_text(row["text"]), dtype=torch.long), int(row["label"])

BATCH_SIZE = 128
train_ds = AGTextDataset("train")
test_ds = AGTextDataset("test")
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=(DEVICE.type == "cuda"))
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=(DEVICE.type == "cuda"))
print("Vocabulary size:", len(itos), "| Train:", len(train_ds), "| Test:", len(test_ds))


# ============================================================================
# Code section 8
# ============================================================================
class MeanPoolClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, num_classes=4, pad_id=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        emb = self.embedding(x)
        mask = (x != PAD_ID).unsqueeze(-1)
        summed = (emb * mask).sum(dim=1)
        lengths = mask.sum(dim=1).clamp(min=1)
        pooled = summed / lengths
        return self.fc(self.dropout(pooled))


class MultiKernelCNN(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, channels=128,
                 kernels=(3,4,5), num_classes=4, pad_id=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.convs = nn.ModuleList([
            nn.Conv1d(embed_dim, channels, kernel_size=k, padding=k//2)
            for k in kernels
        ])
        self.dropout = nn.Dropout(0.4)
        self.fc = nn.Linear(channels * len(kernels), num_classes)

    def forward(self, x):
        emb = self.embedding(x).transpose(1, 2)  # [batch, embed_dim, sequence]
        pooled_features = []
        for conv in self.convs:
            feature_map = torch.relu(conv(emb))
            pooled = torch.amax(feature_map, dim=2)
            pooled_features.append(pooled)
        features = torch.cat(pooled_features, dim=1)
        return self.fc(self.dropout(features))


# ============================================================================
# Code section 10
# ============================================================================
def run_epoch(model, loader, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, total = 0.0, 0, 0
    criterion = nn.CrossEntropyLoss()

    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(x)
            loss = criterion(logits, y)
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        total_loss += loss.item() * y.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        total += y.size(0)
    return total_loss / total, correct / total


def train_model(model, train_loader, test_loader, epochs=3, lr=2e-3, title="model"):
    model = model.to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    history = {"train_loss": [], "train_acc": [], "test_loss": [], "test_acc": []}
    for epoch in range(1, epochs+1):
        tr_loss, tr_acc = run_epoch(model, train_loader, optimizer)
        te_loss, te_acc = run_epoch(model, test_loader)
        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["test_loss"].append(te_loss)
        history["test_acc"].append(te_acc)
        print(f"{title} | Epoch {epoch}/{epochs} | "
              f"train loss {tr_loss:.4f}, train acc {tr_acc:.4f} | "
              f"test loss {te_loss:.4f}, test acc {te_acc:.4f}")
    return model, history


# ============================================================================
# Code section 12
# ============================================================================
EPOCHS_AG = 3  # Increase to 5 if you have enough runtime
mean_model, mean_history = train_model(
    MeanPoolClassifier(len(itos)), train_loader, test_loader,
    epochs=EPOCHS_AG, title="Mean-pool baseline"
)


# ============================================================================
# Code section 14
# ============================================================================
cnn_model, cnn_history = train_model(
    MultiKernelCNN(len(itos)), train_loader, test_loader,
    epochs=EPOCHS_AG, title="Multi-kernel CNN"
)


# ============================================================================
# Code section 16
# ============================================================================
def swap_adjacent_chars(word):
    if len(word) < 4:
        return word
    i = random.randint(1, len(word)-2)
    chars = list(word)
    chars[i], chars[i+1] = chars[i+1], chars[i]
    return "".join(chars)

def corrupt_text(text, probability=0.12):
    words = text.split()
    for i, word in enumerate(words):
        if random.random() < probability:
            # Keep punctuation around the word; alter its alphabetic core only.
            match = re.match(r"^([^A-Za-z0-9]*)([A-Za-z0-9]+)([^A-Za-z0-9]*)$", word)
            if match:
                left, core, right = match.groups()
                words[i] = left + swap_adjacent_chars(core) + right
    return " ".join(words)

class NoisyAGTextDataset(Dataset):
    def __init__(self, split, noise_probability=0.12, noisy=False):
        self.rows = ag[split]
        self.noisy = noisy
        self.noise_probability = noise_probability
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, idx):
        row = self.rows[idx]
        text = row["text"]
        if self.noisy:
            text = corrupt_text(text, self.noise_probability)
        return torch.tensor(encode_text(text), dtype=torch.long), int(row["label"])

noisy_train_ds = NoisyAGTextDataset("train", noisy=True)
noisy_train_loader = DataLoader(noisy_train_ds, batch_size=BATCH_SIZE, shuffle=True,
                                num_workers=0, pin_memory=(DEVICE.type == "cuda"))
clean_test_loader = test_loader
noisy_test_ds = NoisyAGTextDataset("test", noisy=True)
noisy_test_loader = DataLoader(noisy_test_ds, batch_size=BATCH_SIZE, shuffle=False,
                               num_workers=0, pin_memory=(DEVICE.type == "cuda"))


# ============================================================================
# Code section 17
# ============================================================================
cnn_aug_model, cnn_aug_history = train_model(
    MultiKernelCNN(len(itos)), noisy_train_loader, clean_test_loader,
    epochs=EPOCHS_AG, title="CNN + spelling-noise augmentation"
)


# ============================================================================
# Code section 19
# ============================================================================
def accuracy_only(model, loader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            pred = model(x).argmax(1)
            correct += (pred == y).sum().item()
            total += y.size(0)
    return correct / total

results_ag = {
    "Mean-pooled baseline": {
        "Clean test": accuracy_only(mean_model, clean_test_loader),
        "Noisy test": accuracy_only(mean_model, noisy_test_loader)
    },
    "Multi-kernel CNN": {
        "Clean test": accuracy_only(cnn_model, clean_test_loader),
        "Noisy test": accuracy_only(cnn_model, noisy_test_loader)
    },
    "CNN + spelling-noise": {
        "Clean test": accuracy_only(cnn_aug_model, clean_test_loader),
        "Noisy test": accuracy_only(cnn_aug_model, noisy_test_loader)
    }
}
for model_name, scores in results_ag.items():
    print(f"{model_name:26s} | clean={scores['Clean test']:.4f} | noisy={scores['Noisy test']:.4f}")

names = list(results_ag.keys())
clean_scores = [results_ag[n]["Clean test"] for n in names]
noisy_scores = [results_ag[n]["Noisy test"] for n in names]
x = np.arange(len(names))
plt.figure(figsize=(10,5))
plt.bar(x-0.18, clean_scores, width=0.36, label="Clean test")
plt.bar(x+0.18, noisy_scores, width=0.36, label="Noisy test")
plt.xticks(x, names, rotation=12)
plt.ylabel("Accuracy")
plt.ylim(0,1)
plt.title("AG News: model comparison and extension ablation")
plt.legend()
plt.grid(axis="y", alpha=0.25)
plt.show()


# ============================================================================
# Code section 20
# ============================================================================
# Optional: inspect a few predictions from the extended model
def predict_news(text, model=cnn_aug_model):
    model.eval()
    ids = torch.tensor([encode_text(text)], dtype=torch.long, device=DEVICE)
    with torch.no_grad():
        probs = torch.softmax(model(ids), dim=1)[0].cpu().numpy()
    idx = int(probs.argmax())
    return label_names[idx], float(probs[idx]), probs

examples = [
    "The government announced a new international trade agreement today.",
    "The team won the championship after a close final match.",
    "A technology company introduced a new artificial intelligence processor."
]
for sentence in examples:
    label, confidence, _ = predict_news(sentence)
    print(f"{label:10s} ({confidence:.3f}) - {sentence}")


# ============================================================================
# Code section 23
# ============================================================================
FSDD_DIR = os.path.join(os.getcwd(), "free-spoken-digit-dataset")
if not os.path.exists(FSDD_DIR):
    subprocess.run(["git", "clone", "--depth", "1",
                    "https://github.com/Jakobovski/free-spoken-digit-dataset.git",
                    FSDD_DIR], check=True)

AUDIO_DIR = os.path.join(FSDD_DIR, "recordings")
wav_files = glob.glob(os.path.join(AUDIO_DIR, "*.wav"))
print("Audio files:", len(wav_files))
print("Example:", os.path.basename(wav_files[0]) if wav_files else "No files found")


# ============================================================================
# Code section 25
# ============================================================================
import librosa
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

N_MFCC = 13
TARGET_FRAMES = 100
SAMPLE_RATE = 8000

def parse_fsdd_filename(path):
    # FSDD filename format: digit_speaker_recording.wav
    name = os.path.basename(path).replace(".wav", "")
    digit, speaker, recording = name.split("_")
    return int(digit), speaker

def audio_to_mfcc(path):
    audio, sr = librosa.load(path, sr=SAMPLE_RATE)
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=N_MFCC,
                                n_fft=256, hop_length=80)
    # Standardize each utterance's MFCC coefficients for stable training.
    mean = mfcc.mean(axis=1, keepdims=True)
    std = mfcc.std(axis=1, keepdims=True) + 1e-6
    mfcc = (mfcc - mean) / std
    # Pad or truncate time dimension to a common sequence length.
    if mfcc.shape[1] < TARGET_FRAMES:
        mfcc = np.pad(mfcc, ((0,0),(0,TARGET_FRAMES-mfcc.shape[1])))
    else:
        mfcc = mfcc[:, :TARGET_FRAMES]
    return mfcc.T.astype(np.float32)  # [time, features]

X_list, y_list, speaker_list = [], [], []
for path in tqdm(wav_files, desc="Extracting MFCC"):
    digit, speaker = parse_fsdd_filename(path)
    X_list.append(audio_to_mfcc(path))
    y_list.append(digit)
    speaker_list.append(speaker)

X = np.stack(X_list)
y = np.asarray(y_list, dtype=np.int64)
speakers = np.asarray(speaker_list)
print("MFCC array:", X.shape, "| labels:", y.shape, "| classes:", np.unique(y))


# ============================================================================
# Code section 27
# ============================================================================
unique_speakers = np.unique(speakers)
if len(unique_speakers) >= 3:
    rng = np.random.default_rng(SEED)
    shuffled_speakers = rng.permutation(unique_speakers)
    test_speakers = set(shuffled_speakers[:max(1, round(0.2*len(unique_speakers)))])
    test_mask = np.array([s in test_speakers for s in speakers])
    train_idx = np.where(~test_mask)[0]
    test_idx = np.where(test_mask)[0]
    # Ensure both partitions contain all classes; otherwise use stratified split.
    if len(np.unique(y[train_idx])) < 10 or len(np.unique(y[test_idx])) < 10:
        train_idx, test_idx = train_test_split(
            np.arange(len(y)), test_size=0.2, random_state=SEED, stratify=y
        )
        print("Used stratified random split (speaker split did not contain every digit).")
    else:
        print("Using speaker-independent split. Test speakers:", sorted(test_speakers))
else:
    train_idx, test_idx = train_test_split(
        np.arange(len(y)), test_size=0.2, random_state=SEED, stratify=y
    )
    print("Used stratified random split.")

X_train, X_test = X[train_idx], X[test_idx]
y_train, y_test = y[train_idx], y[test_idx]

# Normalize each MFCC coefficient using training-set statistics only.
feature_mean = X_train.mean(axis=(0,1), keepdims=True)
feature_std = X_train.std(axis=(0,1), keepdims=True) + 1e-6
X_train = (X_train - feature_mean) / feature_std
X_test = (X_test - feature_mean) / feature_std
print("Train:", X_train.shape, "Test:", X_test.shape)


# ============================================================================
# Code section 29
# ============================================================================
class VanillaRNN:
    def __init__(self, input_size, hidden_size, output_size, seed=42):
        rng = np.random.default_rng(seed)
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.Wxh = rng.normal(0, 1/np.sqrt(input_size),
                              (hidden_size, input_size))
        self.Whh = rng.normal(0, 1/np.sqrt(hidden_size),
                              (hidden_size, hidden_size))
        self.bh = np.zeros((hidden_size, 1))
        self.Why = rng.normal(0, 1/np.sqrt(hidden_size),
                              (output_size, hidden_size))
        self.by = np.zeros((output_size, 1))

    @staticmethod
    def softmax(z):
        z = z - np.max(z)
        e = np.exp(z)
        return e / np.sum(e)

    def forward(self, sequence):
        # sequence shape: [time, input_size]
        h = np.zeros((self.hidden_size, 1))
        states = [h]
        for t in range(sequence.shape[0]):
            xt = sequence[t].reshape(-1, 1)
            h = np.tanh(self.Wxh @ xt + self.Whh @ h + self.bh)
            states.append(h)
        logits = self.Why @ h + self.by
        probs = self.softmax(logits)
        cache = {"states": states, "sequence": sequence, "probs": probs}
        return probs, cache

    def loss_and_gradients(self, sequence, target):
        probs, cache = self.forward(sequence)
        states = cache["states"]
        T = sequence.shape[0]
        grads = {
            "Wxh": np.zeros_like(self.Wxh),
            "Whh": np.zeros_like(self.Whh),
            "bh": np.zeros_like(self.bh),
            "Why": np.zeros_like(self.Why),
            "by": np.zeros_like(self.by)
        }
        loss = -np.log(probs[target, 0] + 1e-12)

        # Softmax + cross-entropy gradient.
        dy = probs.copy()
        dy[target, 0] -= 1.0
        grads["Why"] = dy @ states[-1].T
        grads["by"] = dy

        dh = self.Why.T @ dy
        for t in reversed(range(T)):
            ht = states[t+1]
            h_prev = states[t]
            dtanh = dh * (1.0 - ht**2)
            xt = sequence[t].reshape(-1, 1)
            grads["Wxh"] += dtanh @ xt.T
            grads["Whh"] += dtanh @ h_prev.T
            grads["bh"] += dtanh
            dh = self.Whh.T @ dtanh

        # Global norm clipping
        norm = np.sqrt(sum(np.sum(g*g) for g in grads.values()))
        if norm > 5.0:
            scale = 5.0 / (norm + 1e-12)
            for key in grads:
                grads[key] *= scale
        return loss, grads

    def predict(self, sequence):
        probs, _ = self.forward(sequence)
        return int(np.argmax(probs)), probs

    def train_step(self, sequence, target, learning_rate=0.01):
        loss, grads = self.loss_and_gradients(sequence, target)
        self.Wxh -= learning_rate * grads["Wxh"]
        self.Whh -= learning_rate * grads["Whh"]
        self.bh  -= learning_rate * grads["bh"]
        self.Why -= learning_rate * grads["Why"]
        self.by  -= learning_rate * grads["by"]
        return loss


# ============================================================================
# Code section 31
# ============================================================================
def numerical_gradient(model, sequence, target, parameter_name, index, eps=1e-5):
    param = getattr(model, parameter_name)
    original = param[index]
    param[index] = original + eps
    p1, _ = model.forward(sequence)
    loss1 = -np.log(p1[target, 0] + 1e-12)
    param[index] = original - eps
    p2, _ = model.forward(sequence)
    loss2 = -np.log(p2[target, 0] + 1e-12)
    param[index] = original
    return (loss1 - loss2) / (2*eps)

grad_model = VanillaRNN(input_size=3, hidden_size=4, output_size=2, seed=7)
toy_sequence = np.random.default_rng(2).normal(size=(5,3))
toy_target = 1
_, analytic = grad_model.loss_and_gradients(toy_sequence, toy_target)

checks = [
    ("Wxh", (1,2)),
    ("Whh", (2,1)),
    ("bh", (0,0)),
    ("Why", (1,2)),
    ("by", (0,0))
]
for name, index in checks:
    num = numerical_gradient(grad_model, toy_sequence, toy_target, name, index)
    ana = analytic[name][index]
    relative_error = abs(num-ana) / max(1e-8, abs(num)+abs(ana))
    print(f"{name}{index}: analytical={ana:.8f}, numerical={num:.8f}, relative error={relative_error:.3e}")


# ============================================================================
# Code section 34
# ============================================================================
INPUT_SIZE = X_train.shape[2]
HIDDEN_SIZE = 64
OUTPUT_SIZE = 10
rnn = VanillaRNN(INPUT_SIZE, HIDDEN_SIZE, OUTPUT_SIZE, seed=SEED)

EPOCHS_RNN = 20
LEARNING_RATE = 0.003
train_losses = []

for epoch in range(1, EPOCHS_RNN+1):
    order = np.random.permutation(len(X_train))
    epoch_loss = 0.0
    for idx in order:
        epoch_loss += rnn.train_step(X_train[idx], int(y_train[idx]), LEARNING_RATE)
    avg_loss = epoch_loss / len(X_train)
    train_losses.append(avg_loss)

    if epoch == 1 or epoch % 2 == 0:
        preds = [rnn.predict(seq)[0] for seq in X_test]
        test_acc = accuracy_score(y_test, preds)
        print(f"Epoch {epoch:02d}/{EPOCHS_RNN} | loss={avg_loss:.4f} | test accuracy={test_acc:.4f}")

plt.figure(figsize=(7,4))
plt.plot(train_losses, marker="o")
plt.xlabel("Epoch")
plt.ylabel("Average training loss")
plt.title("NumPy RNN training loss")
plt.grid(alpha=0.3)
plt.show()


# ============================================================================
# Code section 36
# ============================================================================
rnn_test_predictions = np.array([rnn.predict(seq)[0] for seq in X_test])
print("Test accuracy:", accuracy_score(y_test, rnn_test_predictions))
print(classification_report(y_test, rnn_test_predictions, labels=list(range(10)), zero_division=0))
cm = confusion_matrix(y_test, rnn_test_predictions, labels=list(range(10)))
plt.figure(figsize=(7,6))
plt.imshow(cm, interpolation="nearest")
plt.title("Spoken digit classification — confusion matrix")
plt.xlabel("Predicted digit")
plt.ylabel("Actual digit")
plt.xticks(range(10))
plt.yticks(range(10))
plt.colorbar()
for i in range(10):
    for j in range(10):
        plt.text(j, i, str(cm[i,j]), ha="center", va="center")
plt.show()


# ============================================================================
# Code section 38
# ============================================================================
# Pick one test utterance and plot selected hidden units across time.
sample_sequence = X_test[0]
sample_label = int(y_test[0])
_, cache = rnn.forward(sample_sequence)
hidden_states = np.concatenate(cache["states"], axis=1)  # [hidden, time+1]

plt.figure(figsize=(12,5))
for unit in range(min(8, HIDDEN_SIZE)):
    plt.plot(hidden_states[unit], label=f"hidden unit {unit}")
plt.xlabel("Time step")
plt.ylabel("Hidden activation")
plt.title(f"RNN hidden-state evolution (true spoken digit: {sample_label})")
plt.legend(ncol=4)
plt.grid(alpha=0.25)
plt.show()

predicted_digit, probabilities = rnn.predict(sample_sequence)
print("True digit:", sample_label)
print("Predicted digit:", predicted_digit)
print("Class probabilities:", np.round(probabilities.ravel(), 3))


# ============================================================================
# Code section 40
# ============================================================================
def predict_digit_wav(path):
    seq = audio_to_mfcc(path)
    seq = (seq - feature_mean.reshape(1,-1)) / feature_std.reshape(1,-1)
    digit, probs = rnn.predict(seq)
    return digit, probs.ravel()

# Example: predict the first test audio file
example_path = wav_files[test_idx[0]]
digit, probs = predict_digit_wav(example_path)
print("File:", os.path.basename(example_path))
print("Predicted digit:", digit)
print("Probabilities:", np.round(probs, 3))

print("\nAll experiments completed.")
