# evaluate_clip_lstm.py
import torch
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from collections import Counter

# Import model definition from your training script
from train_clip_lstm import CLIP_LSTM_Model

# ===== Load data =====
print("🔹 Loading data...")
X_img = np.load("image_embeddings.npy")
X_txt = np.load("text_embeddings.npy")
Y_title = np.load("title_embeddings.npy")
df = pd.read_csv("data.csv")

# Combine image + text embeddings
X = np.concatenate([X_img, X_txt], axis=1)

# ===== Load trained model =====
device = "cuda" if torch.cuda.is_available() else "cpu"
model = CLIP_LSTM_Model(input_size=X.shape[1], hidden_size=512, output_size=Y_title.shape[1])
model.load_state_dict(torch.load("clip_lstm_model.pth", map_location=device))
model.to(device)
model.eval()

# ===== Predict title embeddings =====
print("🔹 Generating predictions...")
with torch.no_grad():
    preds = model(torch.from_numpy(X).float().to(device)).cpu().numpy()

# ===== Evaluate Cosine Similarity =====
sims = []
for i in range(len(preds)):
    sim = cosine_similarity(preds[i].reshape(1, -1), Y_title[i].reshape(1, -1))[0][0]
    sims.append(sim)
avg_sim = np.mean(sims)
print(f"✅ Average Cosine Similarity: {avg_sim:.4f}")

# ===== Optional Accuracy@1 =====
# Check how often the predicted embedding is closest to its own title vs others
correct = 0
for i in range(len(preds)):
    cos_all = cosine_similarity(preds[i].reshape(1, -1), Y_title)[0]
    best_idx = np.argmax(cos_all)
    if best_idx == i:
        correct += 1
acc1 = correct / len(preds)
print(f"✅ Accuracy@1 (Top-1 matching): {acc1:.2%}")

# ===== Distinct-3 diversity score =====
def distinct_n(titles, n=3):
    ngrams = Counter()
    total = 0
    for t in titles:
        words = t.split()
        for i in range(len(words) - n + 1):
            ngrams[tuple(words[i:i+n])] += 1
            total += 1
    return len(ngrams) / total if total > 0 else 0.0

titles = df["title"].tolist()
d3 = distinct_n(titles, 3)
print(f"✅ Distinct-3 diversity score: {d3:.3f}")

print("\n🎯 Evaluation completed successfully!")
