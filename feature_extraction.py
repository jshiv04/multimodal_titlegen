import pandas as pd
import torch
from PIL import Image
import clip
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
import numpy as np
import os

# Auto device detection
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

# Load models
clip_model, clip_preprocess = clip.load("ViT-B/32", device=device)
sentence_model = SentenceTransformer('all-MiniLM-L6-v2', device=device)

# Load dataset
df = pd.read_csv("data.csv")
print("Loaded dataset with", len(df), "rows")

image_embeddings = []
text_embeddings = []
title_embeddings = []

for idx, row in tqdm(df.iterrows(), total=len(df)):
    img_path = row['image_path']
    if not os.path.exists(img_path):
        raise FileNotFoundError(f"❌ Image not found: {img_path}")

    # --- Image ---
    img = Image.open(img_path).convert('RGB')
    img_input = clip_preprocess(img).unsqueeze(0).to(device)
    with torch.no_grad():
        img_feat = clip_model.encode_image(img_input)
    image_embeddings.append(img_feat.cpu().numpy().squeeze())

    # --- Story text ---
    story_emb = sentence_model.encode(row['story_text'], convert_to_numpy=True)
    text_embeddings.append(story_emb)

    # --- Title ---
    title_emb = sentence_model.encode(row['title'], convert_to_numpy=True)
    title_embeddings.append(title_emb)

# Save results
np.save("image_embeddings.npy", np.vstack(image_embeddings))
np.save("text_embeddings.npy", np.vstack(text_embeddings))
np.save("title_embeddings.npy", np.vstack(title_embeddings))

print("✅ Saved image_embeddings.npy, text_embeddings.npy, and title_embeddings.npy successfully!")
