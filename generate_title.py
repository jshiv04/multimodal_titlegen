import torch
import numpy as np
import clip
from PIL import Image
from sentence_transformers import SentenceTransformer
from train_clip_lstm import CLIP_LSTM_Model

device = "cpu"

# --- Load models ---
clip_model, clip_preprocess = clip.load("ViT-B/32", device=device)
sentence_model = SentenceTransformer('all-MiniLM-L6-v2', device=device)

# --- Load trained model ---
image_emb = np.load("image_embeddings.npy")
text_emb = np.load("text_embeddings.npy")
title_emb = np.load("title_embeddings.npy")

input_size = image_emb.shape[1] + text_emb.shape[1]
hidden_size = 512
output_size = title_emb.shape[1]

model = CLIP_LSTM_Model(input_size, hidden_size, output_size)
model.load_state_dict(torch.load("clip_lstm_model.pth", map_location=device))
model.eval()

# --- Input: new image + story text ---
image_path = "images/1.jpg"
story_text = "A young girl enters a forest full of glowing trees and discovers a magical door."

# Encode inputs
img = Image.open(image_path).convert('RGB')
img_input = clip_preprocess(img).unsqueeze(0)
with torch.no_grad():
    img_feat = clip_model.encode_image(img_input).cpu().numpy()

story_feat = sentence_model.encode(story_text, convert_to_numpy=True)
combined = np.concatenate([img_feat.squeeze(), story_feat])

# Predict title embedding
with torch.no_grad():
    inp = torch.tensor(combined, dtype=torch.float32).unsqueeze(0)  # adds batch dimension
    pred_title_emb = model(inp).numpy()


from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd

# Load your original CSV to get real titles
df = pd.read_csv("data.csv")

# Compare predicted title embedding with all known title embeddings
sims = cosine_similarity(pred_title_emb.reshape(1, -1), title_emb)
best_idx = int(np.argmax(sims))

print("\n🔮 Predicted title (closest match):", df.loc[best_idx, "title"])
print("🖼️  Matched image:", df.loc[best_idx, "image_path"])
print("✨ Similarity score:", sims[0][best_idx])

