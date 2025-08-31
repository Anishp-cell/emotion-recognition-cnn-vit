#!/usr/bin/env python3
"""
train_affectnet_hybrid.py  (kdef2)
----------------------------------
Lightweight CNN + tiny ViT hybrid for emotion recognition.
- Backbone: MobileNetV3-Small (ImageNet pretrained)
- Head: Tiny Transformer Encoder over CNN feature patches
- Deps: torch, torchvision, pillow, matplotlib

Adds: RandAugment, MixUp (with late disable), RandomErasing, noise-robust losses (Focal/GCE),
natural/weighted sampling, freeze→unfreeze, per-batch cosine LR, TTA (flip or five-crop+flip),
CSV logging + plots, SWA (optional), Logit Adjustment, and **EMA**.
"""

import os
import csv
import math
import time
import random
import argparse
from collections import defaultdict, Counter
from typing import List, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from PIL import Image

import torchvision
from torchvision import transforms

# Try RandAugment; define no-op if unavailable
try:
    from torchvision.transforms import RandAugment
    _HAS_RANDAUG = True
except Exception:
    _HAS_RANDAUG = False
    class RandAugment(torch.nn.Module):
        def __init__(self, *args, **kwargs): super().__init__()
        def forward(self, img): return img

# -------------------------
# Reproducibility
# -------------------------
def set_seed(seed: int = 42):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False  # allow speed
    torch.backends.cudnn.benchmark = True

# -------------------------
# Utilities
# -------------------------
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

def list_images_with_labels(root_dir: str) -> List[Tuple[str, int]]:
    items = []
    if not os.path.isdir(root_dir):
        return items
    subdirs = [d for d in sorted(os.listdir(root_dir)) if os.path.isdir(os.path.join(root_dir, d))]
    if len(subdirs) == 0:
        return items
    try:
        class_names = sorted(subdirs, key=lambda x: int(x))
    except ValueError:
        class_names = sorted(subdirs)
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    for cname in class_names:
        cpath = os.path.join(root_dir, cname)
        for r, _, files in os.walk(cpath):
            for f in files:
                if f.lower().endswith(IMG_EXTS):
                    items.append((os.path.join(r, f), class_to_idx[cname]))
    return items

def read_csv_pairs(csv_path: str) -> List[Tuple[str, int]]:
    candidates_img = {"image_path", "image", "filepath", "path", "file"}
    candidates_lbl = {"label", "expression", "class", "target"}
    items = []
    with open(csv_path, "r", newline='', encoding="utf-8") as f:
        reader = csv.DictReader(f)
        lower_fields = {k.lower(): k for k in reader.fieldnames}
        img_col = next((lower_fields[c] for c in candidates_img if c in lower_fields), None)
        lbl_col = next((lower_fields[c] for c in candidates_lbl if c in lower_fields), None)
        if img_col is None or lbl_col is None:
            raise ValueError(f"CSV {csv_path} must contain image path and label columns. Got: {reader.fieldnames}")
        for row in reader:
            ipath = row[img_col]
            lbl = int(float(row[lbl_col]))
            items.append((ipath, lbl))
    return items

def stratified_split(items: List[Tuple[str, int]], val_ratio: float = 0.1, seed: int = 42):
    by_class = defaultdict(list)
    for p, y in items:
        by_class[y].append((p, y))
    train, val = [], []
    rng = random.Random(seed)
    for y, lst in by_class.items():
        rng.shuffle(lst)
        n_val = max(1, int(round(len(lst) * val_ratio)))
        val.extend(lst[:n_val])
        train.extend(lst[n_val:])
    rng.shuffle(train)
    rng.shuffle(val)
    return train, val

# -------------------------
# Dataset
# -------------------------
class AffectNetDataset(Dataset):
    def __init__(self, pairs: List[Tuple[str,int]], transform=None, root_dir: Optional[str]=None):
        self.items = pairs
        self.transform = transform
        self.root_dir = root_dir

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, label = self.items[idx]
        if self.root_dir is not None and not os.path.isabs(path):
            path = os.path.join(self.root_dir, path)
        with Image.open(path) as img:
            img = img.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, label

# -------------------------
# Model (CNN + tiny ViT head)
# -------------------------
class CNNViT(nn.Module):
    def __init__(self, num_classes=8, image_size=224, d_model=192, nhead=4,
                 num_layers=2, dim_feedforward=384, dropout=0.1):
        super().__init__()
        try:
            from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
            self.backbone = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        except Exception:
            self.backbone = torchvision.models.mobilenet_v3_small(pretrained=True)
        self.feature_extractor = self.backbone.features  # [B, C, H, W]

        with torch.no_grad():
            dummy = torch.zeros(1, 3, image_size, image_size)
            feat = self.feature_extractor(dummy)
            C, H, W = feat.shape[1], feat.shape[2], feat.shape[3]

        self.proj = nn.Conv2d(C, d_model, kernel_size=1)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + H * W, d_model))

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True, norm_first=True, activation="gelu"
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

        self._grid_hw = (H, W)
        self._init_params()

    def _init_params(self):
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.xavier_uniform_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        x = self.feature_extractor(x)       # [B, C, H, W]
        x = self.proj(x)                    # [B, d_model, H, W]
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)    # [B, H*W, d_model]
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)      # [B, 1+HW, d_model]
        if x.shape[1] != self.pos_embed.shape[1]:
            x = x + self.interpolate_pos_embed(x.shape[1])
        else:
            x = x + self.pos_embed
        x = self.transformer(x)
        cls_out = self.norm(x[:, 0])
        logits = self.head(cls_out)
        return logits

    def interpolate_pos_embed(self, new_tokens: int):
        old = self.pos_embed
        cls_pos = old[:, :1, :]
        grid_pos = old[:, 1:, :]
        d_model = grid_pos.shape[-1]
        H_old, W_old = self._grid_hw
        grid_pos = grid_pos.reshape(1, H_old, W_old, d_model).permute(0, 3, 1, 2)
        new_hw = new_tokens - 1
        H_new = int(math.sqrt(new_hw)) if new_hw > 0 else 1
        W_new = max(1, new_hw // H_new) if H_new > 0 else 1
        grid_pos_interp = F.interpolate(grid_pos, size=(H_new, W_new), mode="bicubic", align_corners=False)
        grid_pos_interp = grid_pos_interp.permute(0, 2, 3, 1).reshape(1, H_new * W_new, d_model)
        return torch.cat([cls_pos, grid_pos_interp], dim=1)

# -------------------------
# Losses (noise-robust options)
# -------------------------
class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 1.5, weight: Optional[torch.Tensor] = None, reduction: str = "mean"):
        super().__init__()
        self.gamma = gamma
        self.weight = weight
        self.reduction = reduction
    def forward(self, logits: torch.Tensor, target: torch.Tensor):
        log_probs = F.log_softmax(logits, dim=1)
        probs = torch.exp(log_probs)
        pt = probs.gather(1, target.unsqueeze(1)).squeeze(1)
        focal = (1 - pt).clamp(min=1e-6).pow(self.gamma)
        ce = -log_probs.gather(1, target.unsqueeze(1)).squeeze(1)
        loss = focal * ce
        if self.weight is not None:
            loss = loss * self.weight[target]
        return loss.mean()

class GCELoss(nn.Module):
    """Generalized Cross-Entropy (q in (0,1]) — robust to label noise."""
    def __init__(self, q: float = 0.7, weight: Optional[torch.Tensor] = None, reduction: str = "mean"):
        super().__init__()
        self.q = q
        self.weight = weight
        self.reduction = reduction
    def forward(self, logits: torch.Tensor, target: torch.Tensor):
        probs = F.softmax(logits, dim=1)
        pt = probs.gather(1, target.unsqueeze(1)).squeeze(1).clamp(min=1e-6)
        loss = -pt.log() if self.q == 1.0 else (1 - pt.pow(self.q)) / self.q
        if self.weight is not None:
            loss = loss * self.weight[target]
        return loss.mean()

# -------------------------
# EMA
# -------------------------
class EMA:
    def __init__(self, model: nn.Module, decay: float = 0.9995, device=None, use_fp32: bool = True):
        self.decay = decay
        self.use_fp32 = use_fp32
        self.shadow = {}
        self.backup = None
        # Initialize shadow with FP tensors only
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                val = v.detach().clone()
                if use_fp32:
                    val = val.float()
                if device is not None:
                    val = val.to(device)
                self.shadow[k] = val

    @torch.no_grad()
    def update(self, model: nn.Module):
        for k, v in model.state_dict().items():
            if not v.dtype.is_floating_point:
                continue  # skip ints/bools (e.g., num_batches_tracked)
            if k not in self.shadow:
                val = v.detach().clone()
                if self.use_fp32:
                    val = val.float()
                self.shadow[k] = val
            s = self.shadow[k]
            s.mul_(self.decay).add_(v.detach(), alpha=1 - self.decay)

    @torch.no_grad()
    def apply_to(self, model: nn.Module):
        # swap model params with EMA weights (FP tensors only)
        self.backup = {}
        state = model.state_dict()
        for k, v in state.items():
            if not v.dtype.is_floating_point:
                continue
            if k in self.shadow:
                self.backup[k] = v.detach().clone()
                v.copy_(self.shadow[k].to(v.dtype))
        model.load_state_dict(state, strict=False)

    @torch.no_grad()
    def restore(self, model: nn.Module):
        if self.backup is None:
            return
        state = model.state_dict()
        for k, v in self.backup.items():
            if k in state and state[k].dtype.is_floating_point:
                state[k].copy_(v)
        model.load_state_dict(state, strict=False)
        self.backup = None


# -------------------------
# Training & Evaluation helpers
# -------------------------
def accuracy_top1(logits, targets):
    with torch.no_grad():
        preds = logits.argmax(dim=1)
        correct = (preds == targets).sum().item()
        total = targets.numel()
    return correct / max(1, total)

def compute_class_weights(pairs: List[Tuple[str,int]], num_classes: int):
    counts = Counter([y for _, y in pairs])
    weights = torch.ones(num_classes, dtype=torch.float32)
    for cls in range(num_classes):
        weights[cls] = 1.0 / max(1, counts.get(cls, 0))
    weights = weights / weights.sum() * num_classes
    return weights

def adjust_logits(logits: torch.Tensor, bias: Optional[torch.Tensor]):
    return logits if bias is None else (logits - bias.view(1, -1))

def train_one_epoch(model, loader, optimizer, scaler, device, criterion,
                    max_grad_norm=1.0, scheduler=None, mixup_alpha: float = 0.2,
                    logit_bias: Optional[torch.Tensor] = None, ema: Optional[EMA] = None):
    model.train()
    total_loss = 0.0
    total_acc = 0.0
    n_batches = 0
    for imgs, labels in loader:
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        # --- MixUp ---
        lam = 1.0
        indices = None
        if mixup_alpha and mixup_alpha > 0.0:
            lam = torch.distributions.Beta(mixup_alpha, mixup_alpha).sample().item()
            indices = torch.randperm(imgs.size(0), device=imgs.device)
            imgs = lam * imgs + (1 - lam) * imgs[indices]

        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=scaler is not None):  # compat
            logits = model(imgs)
            logits = adjust_logits(logits, logit_bias)
            if indices is None:
                loss = criterion(logits, labels)
            else:
                loss = lam * criterion(logits, labels) + (1 - lam) * criterion(logits, labels[indices])

        if scaler is not None:
            scaler.scale(loss).backward()
            if max_grad_norm is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()

        # EMA update
        if ema is not None:
            ema.update(model)

        if scheduler is not None:
            try:
                scheduler.step()
            except Exception:
                pass

        # MixUp-aware training accuracy
        with torch.no_grad():
            preds = logits.argmax(dim=1)
            if indices is None:
                acc = (preds == labels).float().mean().item()
            else:
                acc1 = (preds == labels).float()
                acc2 = (preds == labels[indices]).float()
                acc = (lam * acc1 + (1 - lam) * acc2).mean().item()

        total_loss += loss.item()
        total_acc += acc
        n_batches += 1

    return total_loss / max(1, n_batches), total_acc / max(1, n_batches)

@torch.no_grad()
def evaluate(model, loader, device, criterion=None, logit_bias: Optional[torch.Tensor] = None):
    model.eval()
    total_loss = 0.0
    total_acc = 0.0
    n_batches = 0
    for imgs, labels in loader:
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(imgs)
        logits = adjust_logits(logits, logit_bias)
        if criterion is not None:
            loss = criterion(logits, labels)
            total_loss += loss.item()
        acc = accuracy_top1(logits, labels)
        total_acc += acc
        n_batches += 1
    avg_loss = (total_loss / n_batches) if criterion is not None and n_batches > 0 else 0.0
    avg_acc = total_acc / max(1, n_batches)
    return avg_loss, avg_acc

@torch.no_grad()
def evaluate_tta(model, loader, device, criterion=None, logit_bias: Optional[torch.Tensor] = None, mode: str = "flip"):
    """TTA: 'flip' (default) or 'fivecrop' (five-crop + flip)."""
    model.eval()
    total_loss = 0.0
    total_acc = 0.0
    n_batches = 0

    if mode == "flip":
        for imgs, labels in loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits1 = model(imgs)
            logits2 = model(torch.flip(imgs, dims=[3]))
            logits = (logits1 + logits2) / 2.0
            logits = adjust_logits(logits, logit_bias)
            if criterion is not None:
                total_loss += criterion(logits, labels).item()
            total_acc += (logits.argmax(dim=1) == labels).float().mean().item()
            n_batches += 1
        avg_loss = (total_loss / n_batches) if criterion is not None and n_batches > 0 else 0.0
        avg_acc = total_acc / max(1, n_batches)
        return avg_loss, avg_acc

    # five-crop + flip
    for imgs, labels in loader:
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        B, C, H, W = imgs.shape
        side = int(min(H, W) * 0.9)

        def five_crops(x):
            tl = x[:, :, 0:side, 0:side]
            tr = x[:, :, 0:side, W - side:W]
            bl = x[:, :, H - side:H, 0:side]
            br = x[:, :, H - side:H, W - side:W]
            ch0 = (H - side) // 2
            cw0 = (W - side) // 2
            cc = x[:, :, ch0:ch0 + side, cw0:cw0 + side]
            return [tl, tr, bl, br, cc]

        all_views = []
        for flip in [False, True]:
            x = torch.flip(imgs, dims=[3]) if flip else imgs
            crops = five_crops(x)
            # resize crops back to HxW
            crops = [F.interpolate(c, size=(H, W), mode="bilinear", align_corners=False) for c in crops]
            all_views += crops  # 10 views total

        stack = torch.stack(all_views, dim=1)      # [B,10,C,H,W]
        stack = stack.view(B * 10, C, H, W)
        logits = model(stack).view(B, 10, -1).mean(1)
        logits = adjust_logits(logits, logit_bias)

        if criterion is not None:
            total_loss += criterion(logits, labels).item()
        total_acc += (logits.argmax(1) == labels).float().mean().item()
        n_batches += 1

    avg_loss = (total_loss / n_batches) if criterion is not None and n_batches > 0 else 0.0
    avg_acc = total_acc / max(1, n_batches)
    return avg_loss, avg_acc

class WarmupCosineLR(torch.optim.lr_scheduler._LRScheduler):
    def __init__(self, optimizer, warmup_steps, max_steps, min_lr=1e-6, last_epoch=-1):
        self.warmup_steps = warmup_steps
        self.max_steps = max_steps
        self.min_lr = min_lr
        super().__init__(optimizer, last_epoch)
    def get_lr(self):
        step = self.last_epoch + 1
        lrs = []
        for base_lr in self.base_lrs:
            if step < self.warmup_steps:
                lr = base_lr * (step / max(1, self.warmup_steps))
            else:
                t = (step - self.warmup_steps) / max(1, self.max_steps - self.warmup_steps)
                lr = self.min_lr + 0.5 * (base_lr - self.min_lr) * (1 + math.cos(math.pi * t))
            lrs.append(lr)
        return lrs

# -------------------------
# Main
# -------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--train_csv", type=str, default=None)
    parser.add_argument("--val_csv", type=str, default=None)
    parser.add_argument("--num_classes", type=int, default=8)
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--labels_smoothing", type=float, default=0.05)
    parser.add_argument("--save_path", type=str, default="kdef2_best.pt")  # <—— save as kdef2
    parser.add_argument("--export_onnx", action="store_true")
    # Logging & plotting
    parser.add_argument("--log_csv", type=str, default="training_log.csv")
    parser.add_argument("--plot_path", type=str, default="training_curves.png")
    # Regularization & schedule controls
    parser.add_argument("--mixup_alpha", type=float, default=0.2)
    parser.add_argument("--ra_ops", type=int, default=2)
    parser.add_argument("--ra_mag", type=int, default=9)
    parser.add_argument("--freeze_backbone_epochs", type=int, default=2)
    parser.add_argument("--tta", action="store_true")
    parser.add_argument("--tta_mode", choices=["flip", "fivecrop"], default="flip")
    # RandomErasing & Sampling
    parser.add_argument("--random_erasing_p", type=float, default=0.25, help="0 to disable.")
    parser.add_argument("--random_erasing_min", type=float, default=0.02)
    parser.add_argument("--random_erasing_max", type=float, default=0.10)
    parser.add_argument("--sampling", choices=["weighted", "natural"], default="natural",
                        help="Training sampler. 'natural' often generalizes better.")
    # Noise-robust loss
    parser.add_argument("--loss_fn", choices=["ce", "focal", "gce"], default="ce")
    parser.add_argument("--focal_gamma", type=float, default=1.5)
    parser.add_argument("--gce_q", type=float, default=0.7)
    # MixUp-off-last, Logit Adjustment, SWA
    parser.add_argument("--mixup_off_last", type=int, default=5, help="Set MixUp to 0 for the last K epochs.")
    parser.add_argument("--logit_adjust_tau", type=float, default=0.0,
                        help=">0 enables logit adjustment by tau*log(class_prior). Typical 1.0–1.5.")
    parser.add_argument("--use_swa", action="store_true", help="Enable Stochastic Weight Averaging.")
    parser.add_argument("--swa_start_epoch", type=int, default=28, help="Epoch to start SWA averaging.")
    # EMA
    parser.add_argument("--use_ema", action="store_true", help="Enable EMA of model weights.")
    parser.add_argument("--ema_decay", type=float, default=0.9995, help="EMA decay (e.g., 0.999–0.9999).")

    args = parser.parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # -------- Data prep --------
    if args.train_csv and args.val_csv:
        train_pairs = read_csv_pairs(args.train_csv)
        val_pairs = read_csv_pairs(args.val_csv)
        root_for_csvs = args.data_dir
    else:
        train_root = os.path.join(args.data_dir, "train")
        val_root   = os.path.join(args.data_dir, "val")
        if os.path.isdir(train_root) and os.path.isdir(val_root):
            train_pairs = list_images_with_labels(train_root)
            val_pairs   = list_images_with_labels(val_root)
            root_for_csvs = None
        else:
            all_pairs = list_images_with_labels(args.data_dir)
            if len(all_pairs) == 0:
                raise ValueError("No images found. Provide --train_csv/--val_csv, or use a directory with class subfolders.")
            train_pairs, val_pairs = stratified_split(all_pairs, val_ratio=args.val_ratio, seed=args.seed)
            root_for_csvs = None

    def filter_pairs(pairs):
        return [(p, y) for (p, y) in pairs if 0 <= y < args.num_classes]
    train_pairs = filter_pairs(train_pairs)
    val_pairs   = filter_pairs(val_pairs)
    print(f"Train samples: {len(train_pairs)} | Val samples: {len(val_pairs)} | Classes: {args.num_classes}")

    # -------- Transforms --------
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])

    train_tfms_list = [
        transforms.RandomResizedCrop(args.image_size, scale=(0.6, 1.0)),
    ]
    if _HAS_RANDAUG and args.ra_ops > 0 and args.ra_mag > 0:
        train_tfms_list.append(RandAugment(num_ops=args.ra_ops, magnitude=args.ra_mag))
    train_tfms_list += [
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        transforms.RandomRotation(degrees=10),
        transforms.ToTensor(),
    ]
    if args.random_erasing_p and args.random_erasing_p > 0.0:
        train_tfms_list.append(
            transforms.RandomErasing(
                p=args.random_erasing_p,
                scale=(args.random_erasing_min, args.random_erasing_max),
                ratio=(0.3, 3.3),
                value='random'
            )
        )
    train_tfms_list.append(normalize)
    train_tfms = transforms.Compose(train_tfms_list)

    val_tfms = transforms.Compose([
        transforms.Resize(int(args.image_size * 1.15)),
        transforms.CenterCrop(args.image_size),
        transforms.ToTensor(),
        normalize,
    ])

    train_ds = AffectNetDataset(train_pairs, transform=train_tfms, root_dir=root_for_csvs)
    val_ds   = AffectNetDataset(val_pairs,   transform=val_tfms,   root_dir=root_for_csvs)

    # Class weights (used in all loss variants)
    class_weights = compute_class_weights(train_pairs, args.num_classes).to(device)

    # Class priors for logit adjustment
    counts = Counter([y for _, y in train_pairs])
    total = sum(counts.values()) if len(counts) > 0 else 1
    priors = torch.tensor([counts.get(c, 1) / total for c in range(args.num_classes)],
                          dtype=torch.float32, device=device)
    logit_bias = (args.logit_adjust_tau * priors.clamp(min=1e-12).log()) if args.logit_adjust_tau > 0 else None

    # Sampler / loader
    pin_memory = (device.type == "cuda")
    if args.sampling == "weighted":
        sample_weights = [class_weights.cpu()[y].item() for _, y in train_pairs]
        sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler,
                                  num_workers=args.num_workers, pin_memory=pin_memory, drop_last=True)
    else:
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                                  num_workers=args.num_workers, pin_memory=pin_memory, drop_last=True)

    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers, pin_memory=pin_memory)

    # -------- Model & Optim --------
    model = CNNViT(num_classes=args.num_classes, image_size=args.image_size).to(device)

    # Optional freeze of backbone at start
    if args.freeze_backbone_epochs > 0:
        for p in model.feature_extractor.parameters():
            p.requires_grad = False

    # Loss choices
    if args.loss_fn == "ce":
        criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.labels_smoothing)
    elif args.loss_fn == "focal":
        criterion = FocalLoss(gamma=args.focal_gamma, weight=class_weights, reduction="mean")
    else:  # gce
        criterion = GCELoss(q=args.gce_q, weight=class_weights, reduction="mean")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    total_steps = args.epochs * max(1, len(train_loader))
    warmup_steps = max(10, int(0.1 * total_steps))
    scheduler = WarmupCosineLR(optimizer, warmup_steps=warmup_steps, max_steps=total_steps, min_lr=1e-6)

    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    # SWA setup
    swa_model = None
    swa_scheduler = None
    if args.use_swa:
        try:
            from torch.optim.swa_utils import AveragedModel, SWALR, update_bn
            swa_model = AveragedModel(model)
            swa_scheduler = SWALR(optimizer, swa_lr=args.lr * 0.5)
            _SWA_UTILS = (AveragedModel, SWALR, update_bn)
        except Exception as e:
            print(f"SWA unavailable ({e}); proceeding without SWA.")
            args.use_swa = False

    # EMA setup
    ema = EMA(model, decay=args.ema_decay) if args.use_ema else None

    # -------- Training loop --------
    best_acc = 0.0
    best_epoch = -1
    patience_left = args.patience

    # History + CSV header
    history = []
    log_fields = ["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "lr", "seconds"]
    log_dir = os.path.dirname(args.log_csv)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
    with open(args.log_csv, "w", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=log_fields).writeheader()

    for epoch in range(1, args.epochs + 1):
        # Unfreeze backbone after warmup
        if epoch == args.freeze_backbone_epochs + 1:
            for p in model.feature_extractor.parameters():
                p.requires_grad = True
            for g in optimizer.param_groups:
                g["lr"] = g["lr"] * 0.5
            print(f"Unfroze backbone at epoch {epoch}; reduced LR by 0.5x for fine-tuning.")

        # Select scheduler (base vs. SWA) and MixUp strength
        cur_scheduler = scheduler
        if args.use_swa and epoch >= args.swa_start_epoch:
            cur_scheduler = swa_scheduler

        cur_mixup = args.mixup_alpha if epoch <= (args.epochs - args.mixup_off_last) else 0.0

        t0 = time.time()
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, scaler, device, criterion,
            scheduler=cur_scheduler, mixup_alpha=cur_mixup, logit_bias=logit_bias, ema=ema
        )

        # SWA parameter tracking
        if args.use_swa and epoch >= args.swa_start_epoch:
            swa_model.update_parameters(model)

        # ---- Validation (optionally with EMA weights and TTA) ----
        used_ema = False
        if ema is not None:
            ema.apply_to(model)
            used_ema = True

        if args.tta:
            val_loss, val_acc = evaluate_tta(model, val_loader, device, criterion, logit_bias=logit_bias, mode=args.tta_mode)
        else:
            val_loss, val_acc = evaluate(model, val_loader, device, criterion, logit_bias=logit_bias)

        # Save best (if EMA applied, these are EMA weights)
        dt = time.time() - t0
        lr_current = optimizer.param_groups[0]["lr"]
        print(f"Epoch {epoch:02d} | {dt:.1f}s | train_loss={train_loss:.4f} acc={train_acc*100:.2f}% "
              f"| val_loss={val_loss:.4f} acc={val_acc*100:.2f}% | lr={lr_current:.2e} | mixup={cur_mixup:.2f} | tta={args.tta_mode if args.tta else 'off'} | ema={'on' if ema else 'off'}")

        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch
            torch.save({
                "model_state": model.state_dict(),
                "num_classes": args.num_classes,
                "image_size": args.image_size,
                "config": vars(args)
            }, args.save_path)
            print(f"  ✓ New best model saved to {args.save_path} (val_acc={best_acc*100:.2f}%)")
            patience_left = args.patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                print(f"  Early stopping at epoch {epoch}. Best val_acc={best_acc*100:.2f}% (epoch {best_epoch}).")
                # restore original params if we had EMA weights applied
                if used_ema:
                    ema.restore(model)
                break

        # restore original (non-EMA) params for the next training epoch
        if used_ema:
            ema.restore(model)

        # Log row
        row = {
            "epoch": epoch,
            "train_loss": float(train_loss),
            "train_acc": float(train_acc * 100.0),
            "val_loss": float(val_loss),
            "val_acc": float(val_acc * 100.0),
            "lr": float(lr_current),
            "seconds": float(dt),
        }
        history.append(row)
        with open(args.log_csv, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=log_fields).writerow(row)

    print(f"Training complete. Best val_acc={best_acc*100:.2f}% (epoch {best_epoch}).")

    # -------- SWA finalization & eval --------
    if args.use_swa and best_epoch >= args.swa_start_epoch:
        print("Updating BN stats for SWA model...")
        _, _, update_bn = _SWA_UTILS
        update_bn(train_loader, swa_model, device=device)
        if args.tta:
            swa_val_loss, swa_val_acc = evaluate_tta(swa_model, val_loader, device, criterion, logit_bias=logit_bias, mode=args.tta_mode)
        else:
            swa_val_loss, swa_val_acc = evaluate(swa_model, val_loader, device, criterion, logit_bias=logit_bias)
        print(f"SWA eval: val_loss={swa_val_loss:.4f} val_acc={swa_val_acc*100:.2f}%")
        torch.save({
            "model_state": swa_model.module.state_dict() if hasattr(swa_model, "module") else swa_model.state_dict(),
            "num_classes": args.num_classes,
            "image_size": args.image_size,
            "config": vars(args)
        }, os.path.splitext(args.save_path)[0] + "_swa.pt")
        print(f"  ✓ Saved SWA checkpoint to {os.path.splitext(args.save_path)[0]}_swa.pt")

    # -------- Plots --------
    if history:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            epochs = [h["epoch"] for h in history]
            tr_acc = [h["train_acc"] for h in history]
            va_acc = [h["val_acc"] for h in history]
            tr_loss = [h["train_loss"] for h in history]
            va_loss = [h["val_loss"] for h in history]

            base = os.path.splitext(args.plot_path)[0]
            acc_path = base + "_acc.png"
            loss_path = base + "_loss.png"

            plt.figure()
            plt.plot(epochs, tr_acc, label="train_acc")
            plt.plot(epochs, va_acc, label="val_acc")
            plt.xlabel("Epoch"); plt.ylabel("Accuracy (%)")
            plt.title("Accuracy vs. Epochs"); plt.grid(True, alpha=0.3); plt.legend()
            plt.tight_layout(); plt.savefig(acc_path, dpi=150); plt.close()

            plt.figure()
            plt.plot(epochs, tr_loss, label="train_loss")
            plt.plot(epochs, va_loss, label="val_loss")
            plt.xlabel("Epoch"); plt.ylabel("Loss")
            plt.title("Loss vs. Epochs"); plt.grid(True, alpha=0.3); plt.legend()
            plt.tight_layout(); plt.savefig(loss_path, dpi=150); plt.close()

            print(f"Saved training curves: {acc_path} and {loss_path}")
            print(f"Saved per-epoch CSV log: {args.log_csv}")
        except Exception as e:
            print(f"Plotting skipped: {e}")
    else:
        print("No history recorded; skipping plots.")

    # -------- Optional ONNX --------
    if args.export_onnx:
        model.eval()
        dummy = torch.randn(1, 3, args.image_size, args.image_size, device=device)
        onnx_path = os.path.splitext(args.save_path)[0] + ".onnx"
        torch.onnx.export(
            model, dummy, onnx_path,
            input_names=["input"], output_names=["logits"],
            opset_version=13, do_constant_folding=True,
            dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}
        )
        print(f"Exported ONNX model: {onnx_path}")

if __name__ == "__main__":
    main()
