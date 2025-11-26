# ======================================================
# Hybrid Urdu Handwriting Recognition (UHWR + UPTI-2)
# CUDA / MPS / CPU Support
# Weighted Loss (0.5 * CTC + 1.0 * CE)
# Validation + CSV Logging + Resume
# ======================================================

import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import sys, csv, torch
from tqdm import tqdm
import torch.nn.functional as F
from torch.utils.data import DataLoader, ConcatDataset, random_split
from torch import amp
import torch.nn as nn
import torch.optim as optim
from Levenshtein import distance as levenshtein_distance
from torch.nn.utils import clip_grad_norm_


# ============================
# Device selection
# ============================
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
    AMP_DEVICE = "cuda"
    print("🚀 Using NVIDIA GPU")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
    AMP_DEVICE = "cpu"
    print("🍎 Using Apple MPS GPU (M1/M2)")
else:
    DEVICE = torch.device("cpu")
    AMP_DEVICE = "cpu"
    print("⚠️ CPU only (slow)")

sys.path.append('./')

# ============================
# Imports
# ============================
from models.hybrid_model import HybridModel
from uhwr_dataset import UHWRDataset
from upti2_loader import UPTI2DatasetZip
from taco_augmentor import TACoAugmentor
from char_tokenizer import CharTokenizer

# ============================
# Config
# ============================
IMG_HEIGHT, IMG_WIDTH = 64, 1600
BATCH_SIZE = 8
EPOCHS = 40

SAVE_DIR = "./models/hybrid_checkpoints"
LOG_CSV = "./hybrid_loss_log.csv"
VOCAB_FILE = "./vocab.json"
PRETRAINED_DECODER_PATH = "./decoder_epoch20.pt"

UHWR_IMG_DIR = "./Dataset/UHWR"
UHWR_TRAIN = os.path.join(UHWR_IMG_DIR, "train.txt")
UHWR_VAL = os.path.join(UHWR_IMG_DIR, "val.txt")

UPTI_IMG_ZIP = "/Users/mac/Downloads/images_upti2_2.zip"
UPTI_GT_ZIP = "/Users/mac/Downloads/groundtruth_upti2.zip"

os.makedirs(SAVE_DIR, exist_ok=True)

# ============================
# Tokenizer
# ============================
tokenizer = CharTokenizer()
tokenizer.load_vocab(VOCAB_FILE)
pad_token_id = tokenizer.pad_token_id
sos_token_id = tokenizer.sos_token_id
eos_token_id = tokenizer.eos_token_id
blank_token_id = tokenizer.blank_token_id
print(f"[Tokenizer] Vocab size: {len(tokenizer.char2idx)}")

# ============================
# Datasets + TACo
# ============================
taco = TACoAugmentor(
    tile_width=16,
    corruption_prob=0.6,
    num_tiles_range=(2, 4),
    return_tensor=True,
)

print("🔄 Loading datasets...")

uhwr_train = UHWRDataset(
    UHWR_TRAIN, UHWR_IMG_DIR, tokenizer,
    (IMG_HEIGHT, IMG_WIDTH), transform=taco
)
uhwr_val = UHWRDataset(
    UHWR_VAL, UHWR_IMG_DIR, tokenizer,
    (IMG_HEIGHT, IMG_WIDTH)
)

upti_full = UPTI2DatasetZip(
    UPTI_IMG_ZIP, UPTI_GT_ZIP, split='train',
    resolution='high', tokenizer=tokenizer,
    img_size=(IMG_HEIGHT, IMG_WIDTH),
    transform=taco
)

train_size = int(0.9 * len(upti_full))
val_size = len(upti_full) - train_size
upti_train, upti_val_split = random_split(upti_full, [train_size, val_size])

upti_test = UPTI2DatasetZip(
    UPTI_IMG_ZIP, UPTI_GT_ZIP, split='test',
    resolution='high', tokenizer=tokenizer,
    img_size=(IMG_HEIGHT, IMG_WIDTH)
)

train_set = ConcatDataset([uhwr_train, upti_train])
val_set = ConcatDataset([uhwr_val, upti_val_split, upti_test])

print(f"[Info] Combined → Train: {len(train_set)} | Val: {len(val_set)}")

def collate_batch(batch):
    imgs, label_ids, label_strs = zip(*batch)
    return torch.stack(imgs), list(label_ids), list(label_strs)

train_loader = DataLoader(
    train_set, batch_size=BATCH_SIZE,
    shuffle=True, collate_fn=collate_batch
)
val_loader = DataLoader(
    val_set, batch_size=BATCH_SIZE,
    shuffle=False, collate_fn=collate_batch
)

# ============================
# Model + Loss + Optimizer
# ============================
model = HybridModel(
    vocab_size=len(tokenizer.char2idx),
    decoder_checkpoint=PRETRAINED_DECODER_PATH,
    device=DEVICE
).to(DEVICE)

ctc_loss_fn = nn.CTCLoss(blank=blank_token_id, zero_infinity=True)
ce_loss_fn = nn.CrossEntropyLoss(ignore_index=pad_token_id)
optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,    # halve LR when plateau
    patience=2,    # wait 2 epochs with no val improvement
    min_lr=1e-5,
)


scaler = amp.GradScaler(enabled=True)

# ============================
# Resume Logic
# ============================
resume_ckpt_path = os.path.join(SAVE_DIR, "hybrid_epoch5.pth")
resume_epoch =5
if not os.path.exists(LOG_CSV):
    with open(LOG_CSV, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "val_loss", "val_cer", "val_wer"])

if os.path.exists(resume_ckpt_path):
    checkpoint = torch.load(resume_ckpt_path, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scaler.load_state_dict(checkpoint["scaler_state_dict"])
    START_EPOCH = resume_epoch + 1
    print(f"📌 Loaded epoch {resume_epoch} checkpoint → starting from epoch {START_EPOCH}")
else:
    START_EPOCH = 1
    print("🆕 Starting fresh training run.")

# ============================
# Helpers
# ============================
def cer(pred, target):
    return levenshtein_distance(pred, target) / max(len(target), 1)

def wer(pred, target):
    return levenshtein_distance(pred.split(), target.split()) / max(len(target.split()), 1)

def pad_sequence(seqs, pad_value):
    max_len = max(len(s) for s in seqs)
    return torch.stack([
        F.pad(torch.tensor(s), (0, max_len - len(s)), value=pad_value)
        for s in seqs
    ])

# ============================
# Training Loop
# ============================
print("\n[Start] Training...")

for epoch in range(START_EPOCH, EPOCHS + 1):
    model.train()
    total_loss = 0.0
    total_ctc_loss = 0.0
    total_ce_loss = 0.0

    train_bar = tqdm(
        enumerate(train_loader), total=len(train_loader),
        desc=f"Epoch {epoch} [Train]", dynamic_ncols=True
    )

    for batch_idx, (imgs, label_ids, _) in train_bar:
        imgs = imgs.to(DEVICE)
        label_lens = torch.tensor([len(l) for l in label_ids], device=DEVICE)
        #flat_labels = torch.cat([torch.tensor(l, device=DEVICE) for l in label_ids])
        flat_labels = torch.cat([l if isinstance(l, torch.Tensor) else torch.tensor(l) for l in label_ids]).to(DEVICE)


        tgt_in  = [[sos_token_id] + l[:-1].tolist() for l in label_ids]
        tgt_out = [l.tolist() for l in label_ids]

        tgt_in  = pad_sequence(tgt_in,  pad_token_id).to(DEVICE)
        tgt_out = pad_sequence(tgt_out, pad_token_id).to(DEVICE)

        optimizer.zero_grad()

        with amp.autocast(device_type=AMP_DEVICE, enabled=True):
            ctc_log_probs, dec_logits = model(imgs, tgt_in)

            input_lens = torch.full(
                (imgs.size(0),),
                ctc_log_probs.size(1),
                device=DEVICE
            )

            ctc_loss = ctc_loss_fn(
                ctc_log_probs.permute(1, 0, 2),
                flat_labels, input_lens, label_lens
            )

            ce_loss = ce_loss_fn(
                dec_logits.view(-1, dec_logits.size(-1)),
                tgt_out.view(-1)
            )

            batch_ctc = ctc_loss
            batch_ce = ce_loss

            loss = batch_ctc + batch_ce


        scaler.scale(loss).backward()

        # --- gradient clipping (works with AMP & MPS/CPU) ---
        if scaler.is_enabled():
            scaler.unscale_(optimizer)
        clip_grad_norm_(model.parameters(), max_norm=1.0)

        scaler.step(optimizer)
        scaler.update()


        total_loss += loss.item()
        total_ctc_loss += batch_ctc.item()
        total_ce_loss += batch_ce.item()

        train_bar.set_postfix(
                CTC=f"{batch_ctc.item():.4f}",
                CE=f"{batch_ce.item():.4f}",
                Total=f"{loss.item():.4f}"
            )


    # ============================
    # Validation
    # ============================
    model.eval()
    val_loss = 0.0
    val_ctc_total = 0.0
    val_ce_total = 0.0

    total_cer = 0.0
    total_wer = 0.0

    with torch.no_grad():
        val_bar = tqdm(
        val_loader, total=len(val_loader),
        desc=f"Epoch {epoch} [Val]", dynamic_ncols=True
    )
        for imgs, label_ids, label_strs in val_bar:

            imgs = imgs.to(DEVICE)

            tgt_in  = [[sos_token_id] + l[:-1].tolist() for l in label_ids]
            tgt_out = [l.tolist() for l in label_ids]

            tgt_in  = pad_sequence(tgt_in,  pad_token_id).to(DEVICE)
            tgt_out = pad_sequence(tgt_out, pad_token_id).to(DEVICE)

            with amp.autocast(device_type=AMP_DEVICE, enabled=True):
                ctc_log_probs, dec_logits = model(imgs, tgt_in)

                label_lens = torch.tensor([len(l) for l in label_ids], device=DEVICE)
                flat_labels = torch.cat([l if isinstance(l, torch.Tensor) else torch.tensor(l) for l in label_ids]).to(DEVICE)



                input_lens = torch.full(
                    (imgs.size(0),),
                    ctc_log_probs.size(1),
                    device=DEVICE
                )

                ctc = ctc_loss_fn(
                    ctc_log_probs.permute(1, 0, 2),
                    flat_labels, input_lens, label_lens
                )
                ce = ce_loss_fn(
                    dec_logits.view(-1, dec_logits.size(-1)),
                    tgt_out.view(-1)
                )
                val_ctc_total += ctc.item()
                val_ce_total  += ce.item()
                val_loss += ctc.item() + ce.item()


            pred_ids = torch.argmax(dec_logits, dim=-1)
            for pred_seq, tgt_str in zip(pred_ids, label_strs):
                pred_str = tokenizer.decode(pred_seq.tolist())
                total_cer += cer(pred_str, tgt_str)
                total_wer += wer(pred_str, tgt_str)

    avg_val_ctc = val_ctc_total / len(val_loader)
    avg_val_ce = val_ce_total / len(val_loader)
    avg_train = total_loss / len(train_loader)
    avg_ctc = total_ctc_loss / len(train_loader)
    avg_ce  = total_ce_loss / len(train_loader)

    avg_val   = val_loss / len(val_loader)
    avg_cer   = total_cer / len(val_set)
    avg_wer   = total_wer / len(val_set)
    scheduler.step(avg_val)

    print(
    f"\n✅ Epoch {epoch} | "
    f"Train Loss: {avg_train:.4f} | CTC: {avg_ctc:.4f} | CE: {avg_ce:.4f} | "
    f"Val Loss: {avg_val:.4f} | Val CTC: {avg_val_ctc:.4f} | Val CE: {avg_val_ce:.4f} | "
    f"CER: {avg_cer:.4f} | WER: {avg_wer:.4f}"
    )



    # CSV Logging
    with open(LOG_CSV, 'a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([epoch, avg_train, avg_val, avg_cer, avg_wer,avg_ctc,avg_ce])

    # Save Checkpoint
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "epoch": epoch,
            "batch_idx": 0,
        },
        os.path.join(SAVE_DIR, f"hybrid_epoch{epoch}.pth"),
    )
