import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split

# Step 1: Load embeddings
image_emb = np.load("image_embeddings.npy")
text_emb = np.load("text_embeddings.npy")
title_emb = np.load("title_embeddings.npy")

# Combine image + text features
X = np.concatenate([image_emb, text_emb], axis=1)
y = title_emb

# Split into train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Convert to tensors
X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.float32)

# Step 2: Define a simple model (LSTM + Linear)
class CLIP_LSTM_Model(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(CLIP_LSTM_Model, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # Reshape: (batch, seq_len=1, input_size)
        x = x.unsqueeze(1)
        _, (h, _) = self.lstm(x)
        out = self.fc(h.squeeze(0))
        return out

input_size = X_train.shape[1]
hidden_size = 512
output_size = y_train.shape[1]
model = CLIP_LSTM_Model(input_size, hidden_size, output_size)

# Step 3: Train
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

epochs = 100
for epoch in range(epochs):
    model.train()
    optimizer.zero_grad()
    outputs = model(X_train)
    loss = criterion(outputs, y_train)
    loss.backward()
    optimizer.step()
    if (epoch+1) % 10 == 0:
        print(f"Epoch {epoch+1}/{epochs}, Loss: {loss.item():.4f}")

# Step 4: Evaluate
model.eval()
with torch.no_grad():
    preds = model(X_test)
    mse = criterion(preds, y_test).item()
print(f"✅ Test MSE: {mse:.4f}")

torch.save(model.state_dict(), "clip_lstm_model.pth")
print("✅ Model saved as clip_lstm_model.pth")
