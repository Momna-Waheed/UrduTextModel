# models/hybrid_model.py
import torch
import torch.nn as nn
from models.cnn_encoder import CNNEncoder
from decoder_lm import DecoderLM

class HybridModel(nn.Module):
    def __init__(self, vocab_size, decoder_checkpoint=None, device="cpu"):
        super().__init__()

        # -------- CNN Encoder (Fig. 3 left) --------
        self.encoder_cnn = CNNEncoder(d_model=256)

        # -------- Positional Embedding on encoder output (400 x 256 + PE) ----
        self.max_seq_len = 512
        self.enc_pos_embed = nn.Parameter(torch.zeros(1, self.max_seq_len, 256))
        nn.init.trunc_normal_(self.enc_pos_embed, std=0.02)

        # -------- Transformer Encoder (standard block) --------
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=256,
            nhead=8,
            dim_feedforward=2048,    # standard 4*d_model feed-forward
            dropout=0.1,
            activation="gelu",
            batch_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=3,            # N× in Fig. 3, we use 3 as in your previous setup
        )

        # -------- CTC Head (Linear + LogSoftmax in loss) --------
        self.ctc_layer = nn.Linear(256, vocab_size)

        # -------- Transformer Decoder (pretrained Urdu LM) --------
        self.decoder = DecoderLM(vocab_size=vocab_size)

        if decoder_checkpoint is not None:
            try:
                state = torch.load(decoder_checkpoint, map_location=device)
                state_dict = state.get("model_state_dict", state)
                missing, unexpected = self.decoder.load_state_dict(
                    state_dict, strict=False
                )
                print(f"✅ Decoder weights loaded ({len(state_dict)} params)")
                if missing:
                    print(f"⚠️ Missing decoder keys: {missing}")
                if unexpected:
                    print(f"⚠️ Unexpected decoder keys: {unexpected}")
            except Exception as e:
                print(f"⚠️ Decoder checkpoint could not be loaded: {e}")

    def forward(self, images, tgt):
        # images: (B, 1, 64, 1600)
        # tgt:    (B, T_out)

        # 1) CNN encoder → visual sequence  (B, T_enc, 256)
        feats = self.encoder_cnn(images)

        # 2) Add learned positional embeddings  (Fig. 3 “Positional Embedding”)
        pos = self.enc_pos_embed[:, :feats.size(1), :]
        feats = feats + pos

        # 3) Transformer encoder
        feats = self.transformer_encoder(feats)          # (B, T_enc, 256)

        # 4) CTC branch: Linear → LogSoftmax (in loss via log_softmax)
        ctc_logits = self.ctc_layer(feats)               # (B, T_enc, V)
        ctc_log_probs = ctc_logits.log_softmax(2)

        # 5) Decoder branch: pretrained Transformer decoder with cross-attention
        dec_logits = self.decoder(tgt, memory=feats)     # (B, T_out, V)

        return ctc_log_probs, dec_logits
