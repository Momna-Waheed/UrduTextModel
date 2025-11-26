# models/cnn_encoder.py
import torch.nn as nn

class CNNEncoder(nn.Module):
    def __init__(self, d_model=256):
        super().__init__()

        self.conv = nn.Sequential(
            # ---------------- Block 1 (→ 800 x 32 x 16) ----------------
            # Conv + BatchNorm + MaxPool  (3x3 conv, 2x2 pool)
            nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(16),
            nn.GELU(),
            nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 2)),   # 64x1600 → 32x800

            # ---------------- Block 2 (→ 400 x 16 x 48) ----------------
            # Conv + BatchNorm + Conv + BatchNorm + MaxPool + Dropout
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),

            nn.Conv2d(32, 48, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(48),
            nn.GELU(),

            nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 2)),   # 32x800 → 16x400
            nn.Dropout(0.1),

            # ---------------- Block 3 (→ 400 x 8 x 96) -----------------
            # Conv + BatchNorm + Conv + BatchNorm + MaxPool(**) + Dropout
            # ** maxpools only along height: (2,1)
            nn.Conv2d(48, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),

            nn.Conv2d(64, 96, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(96),
            nn.GELU(),

            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),   # 16x400 → 8x400
            nn.Dropout(0.1),

            # ---------------- Block 4 (→ 400 x 4 x 128) ----------------
            # Conv + BatchNorm + MaxPool(**) + Dropout
            nn.Conv2d(96, 128, kernel_size=3, stride=1, padding=1),
            nn.GELU(),

            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),   # 8x400 → 4x400
            nn.Dropout(0.1),

            # ---------------- Final Conv (Fig.3 "Conv (kernel 4x4)") ---
            # 4 x 400 x 128  →  1 x ~397 x 256 (they annotate as 400 x 1 x 256)
            # Using 4x4 to follow the figure literally; width shrinks by 3 pixels.
            nn.Conv2d(128, d_model, kernel_size=(4, 4)),
            nn.BatchNorm2d(d_model),
        )

    def forward(self, x):
        # x: (B, 1, 64, 1600)
        x = self.conv(x)          # (B, 256, 1, W_out)
        x = x.squeeze(2)          # (B, 256, W_out)
        x = x.permute(0, 2, 1)    # (B, W_out, 256)  ← matches 400 x 256 in Fig.3
        return x
    