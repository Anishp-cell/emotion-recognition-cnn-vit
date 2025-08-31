# webcam_kdef_demo.py
import os
import time
import argparse
from typing import List, Tuple, Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

# Import the exact model class used for training
# (Make sure train_model.py is importable or in the same folder)
from train_model import CNNViT

def list_class_names(class_dir: str) -> List[str]:
    subdirs = [d for d in os.listdir(class_dir)
               if os.path.isdir(os.path.join(class_dir, d))]
    # Training used alphabetical (for non-numeric) class ordering
    try:
        # If numeric, keep numeric sort
        _ = [int(x) for x in subdirs]
        subdirs = sorted(subdirs, key=lambda x: int(x))
    except Exception:
        subdirs = sorted(subdirs)
    return subdirs

def build_val_transform(image_size: int):
    # Same as validation transform used during training
    return transforms.Compose([
        transforms.Resize(int(image_size * 1.15)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])

def crop_biggest_face_bgr(frame_bgr: np.ndarray,
                          expand: float = 0.1) -> Tuple[np.ndarray, Optional[Tuple[int,int,int,int]]]:
    """Detect the largest face; return cropped BGR region and bbox (x,y,w,h).
       If none, return original frame and None."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5,
                                          minSize=(60, 60))
    if len(faces) == 0:
        return frame_bgr, None
    # Largest face
    areas = [w*h for (x, y, w, h) in faces]
    i = int(np.argmax(areas))
    x, y, w, h = faces[i]
    # expand a bit
    h_expand = int(h * expand)
    w_expand = int(w * expand)
    x0 = max(0, x - w_expand)
    y0 = max(0, y - h_expand)
    x1 = min(frame_bgr.shape[1], x + w + w_expand)
    y1 = min(frame_bgr.shape[0], y + h + h_expand)
    crop = frame_bgr[y0:y1, x0:x1]
    return crop, (x0, y0, x1 - x0, y1 - y0)

def overlay_panel(frame: np.ndarray,
                  lines: List[str],
                  tl: Tuple[int, int] = (10, 10),
                  font_scale: float = 0.6,
                  line_height: int = 22) -> None:
    """Draw a semi-transparent panel with text lines."""
    x, y = tl
    pad = 10
    # Compute panel size
    widths = [cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)[0][0] for s in lines]
    panel_w = max(widths) + pad * 2
    panel_h = line_height * len(lines) + pad * 2
    # Panel
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + panel_w, y + panel_h), (0, 0, 0), -1)
    alpha = 0.45
    frame[y:y+panel_h, x:x+panel_w] = cv2.addWeighted(
        overlay[y:y+panel_h, x:x+panel_w], alpha,
        frame[y:y+panel_h, x:x+panel_w], 1 - alpha, 0
    )
    # Text
    yy = y + pad + 5
    for s in lines:
        cv2.putText(frame, s, (x + pad, yy),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 1, cv2.LINE_AA)
        yy += line_height

def softmax_percentages(logits: torch.Tensor) -> np.ndarray:
    probs = F.softmax(logits, dim=1).squeeze(0).detach().cpu().numpy()
    return probs * 100.0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True, help="Path to kdef_best.pt")
    ap.add_argument("--class_dir", type=str, required=True,
                    help="Folder containing class subfolders (e.g., 'kdef dataset')")
    ap.add_argument("--camera_id", type=int, default=0)
    ap.add_argument("--use_face", action="store_true", help="Crop largest face before inference")
    ap.add_argument("--tta", action="store_true", help="Horizontal-flip TTA at inference")
    ap.add_argument("--fps", type=int, default=0, help="Limit FPS (0=unlimited)")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load checkpoint and model
    ckpt = torch.load(args.ckpt, map_location=device)
    num_classes = int(ckpt.get("num_classes", 7))
    image_size  = int(ckpt.get("image_size", 224))

    model = CNNViT(num_classes=num_classes, image_size=image_size).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    # Class names (same alphabetical mapping as training)
    class_names = list_class_names(args.class_dir)
    if len(class_names) != num_classes:
        print(f"[WARN] Found {len(class_names)} class folders but ckpt expects {num_classes}. "
              f"Using alphabetical folder names for display: {class_names}")

    tfm = build_val_transform(image_size)

    cap = cv2.VideoCapture(args.camera_id)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open camera {args.camera_id}")

    frame_interval = 0 if args.fps <= 0 else 1.0 / float(args.fps)
    last_time = 0.0

    try:
        while True:
            now = time.time()
            if frame_interval > 0 and (now - last_time) < frame_interval:
                # simple rate limit
                time.sleep(max(0.0, frame_interval - (now - last_time)))
            last_time = time.time()

            ret, frame = cap.read()
            if not ret:
                break

            src = frame
            bbox = None
            if args.use_face:
                src, bbox = crop_biggest_face_bgr(frame, expand=0.15)

            # BGR -> RGB -> PIL
            rgb = cv2.cvtColor(src, cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(rgb)
            x = tfm(pil).unsqueeze(0).to(device)

            with torch.no_grad():
                logits = model(x)
                if args.tta:
                    # simple horizontal flip TTA on the crop
                    x_flip = torch.flip(x, dims=[3])
                    logits = (logits + model(x_flip)) / 2.0
                percents = softmax_percentages(logits)

            # Build lines (sorted by probability, descending)
            order = np.argsort(-percents)
            lines = []
            for idx in order:
                name = class_names[idx] if idx < len(class_names) else f"class_{idx}"
                lines.append(f"{name:>8}: {percents[idx]:5.1f}%")

            # Top-1 banner
            top_idx = int(order[0])
            top_name = class_names[top_idx] if top_idx < len(class_names) else f"class_{top_idx}"
            top_p = percents[top_idx]
            cv2.putText(frame, f"{top_name}  {top_p:.1f}%",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (40, 220, 40), 2, cv2.LINE_AA)

            # Draw face box if used
            if bbox is not None:
                x0, y0, w, h = bbox
                cv2.rectangle(frame, (x0, y0), (x0 + w, y0 + h), (50, 200, 255), 2)

            # Draw probability panel
            overlay_panel(frame, lines, tl=(10, 50), font_scale=0.6, line_height=22)

            cv2.imshow("KDEF Webcam Demo - press 'q' to quit", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
