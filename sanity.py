import torch
import torch.nn as nn
from models.cnn_encoder import CNNEncoder

# -------------------------
# Load your CNN encoder
# -------------------------
encoder = CNNEncoder(d_model=256)

# Extract the nn.Sequential containing all conv blocks
layers = encoder.conv

# -------------------------
# Create 1 dummy image
# Shape = (batch=1, channels=1, H=64, W=1600)
# -------------------------
x = torch.randn(1, 1, 1600, 64)
print("Input:", x.shape)
print("-" * 50)

# -------------------------
# Pass through each layer
# -------------------------
for i, layer in enumerate(layers):
    x = layer(x)
    print(f"After layer {i:02d} ({layer.__class__.__name__}): {tuple(x.shape)}")
# import torch
# from models.hybrid_model import HybridModel

# # Fake inputs
# batch_size = 2
# image = torch.randn(batch_size, 1, 64, 1600)  # (B, C, H, W)
# tgt = torch.randint(0, 100, (batch_size, 20)) # Random token targets

# model = HybridModel(vocab_size=100)
# ctc_log_probs, dec_logits = model(image, tgt)

# print("Encoder Output Shape (for CTC):", ctc_log_probs.shape)  # Expect (B, T_enc, vocab_size)
# print("Decoder Output Shape:", dec_logits.shape)               # Expect (B, T_out, vocab_size)
