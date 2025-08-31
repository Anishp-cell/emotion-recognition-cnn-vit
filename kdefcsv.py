#!/usr/bin/env python3
import os, re, csv, argparse, random
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# Label order we’ll use (7 classes):
# 0=anger, 1=disgust, 2=fear, 3=happy, 4=neutral, 5=sad, 6=surprise
EMO_MAP = {"AN":0, "DI":1, "AF":2, "HA":3, "NE":4, "SA":5, "SU":6}

def collect_items(kdef_dir: str, poses: str):
    """
    Walk KDEF and parse filenames like 'AF01HAS.JPG':
      - subject = 'AF01'
      - emotion = 'HA' (2 letters)
      - pose    = 'S' (S=straight, L=left, R=right, etc.)
    Keep only files whose pose is in `poses` (e.g. 'S' or 'SLR').
    """
    items = []  # (rel_path, label, subject)
    for root, _, files in os.walk(kdef_dir):
        for f in files:
            if not f.lower().endswith(IMG_EXTS): 
                continue
            name = os.path.splitext(f)[0].upper()
            m = re.match(r"^[A-Z]{2}\d{2}([A-Z]{2})([A-Z])$", name)
            if not m:
                continue
            emo, pose = m.group(1), m.group(2)
            if emo not in EMO_MAP:
                continue
            if poses and pose not in poses:
                continue
            rel = os.path.relpath(os.path.join(root, f), start=kdef_dir)
            subject = name[:4]  # e.g. 'AF01'
            items.append((rel, EMO_MAP[emo], subject))
    return items

def split_by_subject(items, val_ratio=0.2, seed=42):
    by_subj = {}
    for p, y, s in items:
        by_subj.setdefault(s, []).append((p, y))
    subs = list(by_subj.keys())
    rng = random.Random(seed)
    rng.shuffle(subs)
    n_val = max(1, int(round(len(subs) * val_ratio)))
    val_subs = set(subs[:n_val])
    train, val = [], []
    for s, pairs in by_subj.items():
        (val if s in val_subs else train).extend(pairs)
    rng.shuffle(train); rng.shuffle(val)
    return train, val

def write_csv(path, pairs):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image_path","label"])
        for p, y in pairs:
            w.writerow([p, y])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kdef_dir", required=True, help="Path to KDEF root")
    ap.add_argument("--train_csv", default="train_kdef.csv")
    ap.add_argument("--val_csv",   default="val_kdef.csv")
    ap.add_argument("--val_ratio", type=float, default=0.2)
    ap.add_argument("--poses", default="S", help="Allowed poses, e.g. 'S' or 'SLR'")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    items = collect_items(args.kdef_dir, args.poses.upper())
    if not items:
        raise SystemExit("No images found. Check --kdef_dir and file naming.")

    train, val = split_by_subject(items, val_ratio=args.val_ratio, seed=args.seed)
    write_csv(args.train_csv, train)
    write_csv(args.val_csv,   val)

    print(f"Found {len(items)} usable images")
    print(f"Train: {len(train)} | Val: {len(val)} (subject-disjoint)")
    print("Label map: 0=anger,1=disgust,2=fear,3=happy,4=neutral,5=sad,6=surprise")

if __name__ == "__main__":
    main()
