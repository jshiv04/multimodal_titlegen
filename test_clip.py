# test_clip.py
import torch
import clip
from PIL import Image

print("PyTorch version:", torch.__version__)

# Load CLIP on CPU (safe). If you have GPU, it will still work but here we force CPU to be predictable
device = "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)

# Make sure the image exists
img_path = "images/1.jpg"
img = Image.open(img_path).convert("RGB")
image_input = preprocess(img).unsqueeze(0).to(device)

# Compare with a few sample captions
texts = ["a magical forest", "a spaceship", "a detective"]
text_tokens = clip.tokenize(texts).to(device)

with torch.no_grad():
    image_features = model.encode_image(image_input)
    text_features = model.encode_text(text_tokens)
    sims = (image_features @ text_features.T).softmax(dim=-1)

print("Similarity scores:", sims.numpy())
