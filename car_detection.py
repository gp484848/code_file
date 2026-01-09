# YOLO-style Object Detection FROM SCRATCH (Car=0, Truck=1)
# Dataset: images/train,val and labels/train,val in YOLO txt format
# Output: bounding boxes + class, confusion matrix, loss curves, overfitting epoch


# 0) Imports
import os
import math
import zipfile
from dataclasses import dataclass
from typing import List, Tuple, Dict

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

import torchvision.transforms as T
import matplotlib.pyplot as plt

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# 1) Config (EDIT THESE)

@dataclass
class CFG:
    # Paths
    ZIP_PATH: str = "/content/car.zip"         
    EXTRACT_DIR: str = "/content"             # unzip destination
    DATASET_DIRNAME: str = "car"              # folder name inside zip after extraction

    # Dataset
    IMG_SIZE: int = 416                       # YOLO commonly uses 416
    NUM_CLASSES: int = 2                      # car, truck
    CLASS_NAMES: Tuple[str, str] = ("car", "truck")

    # YOLO grid
    S: int = 19                               # grid size
    B: int = 1                                # number of boxes per cell (keep 1 for simpler from-scratch)

    # Training hyperparameters
    EPOCHS: int = 100
    BATCH_SIZE: int = 16
    LR: float = 0.0003
    OPTIMIZER: str = "adam"                
    WEIGHT_DECAY: float = 0.0

    # Architecture knobs (edit these to compare)
    CONV_CHANNELS: Tuple[int, ...] = (16, 32, 64, 128, 256)  # number of conv layers + filters
    FC_HIDDEN: int = 512                      # neurons in hidden fully-connected
    USE_BIAS: bool = True

    # Activations
    # NOTE: Use Sigmoid mainly for OUTPUTS. For hidden layers, ReLU/LeakyReLU/SiLU usually train better.
    HIDDEN_ACTIVATION: str = "leaky_relu"     

    # Loss weights (YOLOv1 style)
    LAMBDA_COORD: float = 5.0
    LAMBDA_NOOBJ: float = 0.5

    # Evaluation thresholds
    CONF_THRESH: float = 0.4                  # objectness threshold for keeping predictions
    IOU_MATCH_THRESH: float = 0.5             # IoU threshold to match pred to GT

    # Overfitting detection
    OVERFIT_PATIENCE: int = 3                 # how many consecutive epochs of val up / train down

cfg = CFG()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)


# 2) Unzip dataset (if needed)

def ensure_dataset_unzipped(cfg: CFG) -> str:
    """
    Unzips cfg.ZIP_PATH into cfg.EXTRACT_DIR if cfg.DATASET_DIRNAME not found.
    Returns the dataset root folder path (e.g., /content/car).
    """
    dataset_root = os.path.join(cfg.EXTRACT_DIR, cfg.DATASET_DIRNAME)
    if os.path.isdir(dataset_root):
        print("Dataset folder already exists:", dataset_root)
        return dataset_root

    if not os.path.isfile(cfg.ZIP_PATH):
        raise FileNotFoundError(
            f"ZIP file not found at: {cfg.ZIP_PATH}\n"
            "Put your zip in /content or change CFG.ZIP_PATH."
        )

    print("Unzipping:", cfg.ZIP_PATH)
    with zipfile.ZipFile(cfg.ZIP_PATH, "r") as z:
        z.extractall(cfg.EXTRACT_DIR)

    if not os.path.isdir(dataset_root):
        raise RuntimeError(
            f"Unzip finished but dataset folder not found: {dataset_root}\n"
            f"Check what folder name is inside the zip. Set CFG.DATASET_DIRNAME accordingly."
        )
    print("Unzipped to:", dataset_root)
    return dataset_root

# zip extracts folders directly into /content:
# /content/train/images , /content/train/labels , /content/valid/images , /content/valid/labels
dataset_root = "/content"

train_images_dir = os.path.join(dataset_root, "train", "images")
train_labels_dir = os.path.join(dataset_root, "train", "labels")
val_images_dir   = os.path.join(dataset_root, "valid", "images")
val_labels_dir   = os.path.join(dataset_root, "valid", "labels")


print("Train images:", train_images_dir)
print("Train labels:", train_labels_dir)
print("Val images:", val_images_dir)
print("Val labels:", val_labels_dir)


# 3) Utility: IoU
def box_iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    """
    a, b: [x1,y1,x2,y2] in same coordinate system
    """
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter = inter_w * inter_h

    area_a = max(0.0, a[2]-a[0]) * max(0.0, a[3]-a[1])
    area_b = max(0.0, b[2]-b[0]) * max(0.0, b[3]-b[1])
    union = area_a + area_b - inter + 1e-9
    return inter / union


# 4) Dataset 

class YoloFolderDataset(Dataset):
    """
    Expects:
      images_dir: folder of images
      labels_dir: folder of label txt files, same base name as image

    Label txt lines:
      class_id cx cy w h   (normalized 0..1, YOLO format)
    """

    def __init__(self, images_dir: str, labels_dir: str, cfg: CFG):
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        self.cfg = cfg

        exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
        self.image_files = [f for f in os.listdir(images_dir) if f.lower().endswith(exts)]
        self.image_files.sort()

        # resize + to tensor (we keep it simple)
        self.transform = T.Compose([
            T.Resize((cfg.IMG_SIZE, cfg.IMG_SIZE)),
            T.ToTensor(),
        ])

    def __len__(self):
        return len(self.image_files)

    def _read_labels(self, label_path: str) -> List[List[float]]:
        if not os.path.isfile(label_path):
            # If no label file, treat as empty (no objects)
            return []
        objs = []
        with open(label_path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                # expected: class cx cy w h
                cls = int(float(parts[0]))
                cx, cy, w, h = map(float, parts[1:5])
                objs.append([cls, cx, cy, w, h])
        return objs

    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        img_path = os.path.join(self.images_dir, img_name)

        base = os.path.splitext(img_name)[0]
        label_path = os.path.join(self.labels_dir, base + ".txt")

        img = Image.open(img_path).convert("RGB")
        img = self.transform(img)  # [3,H,W], scaled to [0,1]

        # build YOLO target tensor: [S,S, 5 + C]
        # [tx,ty,tw,th,obj] + one-hot class
        S = self.cfg.S
        C = self.cfg.NUM_CLASSES
        target = torch.zeros((S, S, 5 + C), dtype=torch.float32)

        objects = self._read_labels(label_path)

        # Put each object into its cell (if multiple in same cell, keep first for simplicity)
        for (cls, cx, cy, w, h) in objects:
            # cell index
            i = int(cy * S)  # row
            j = int(cx * S)  # col
            i = min(max(i, 0), S-1)
            j = min(max(j, 0), S-1)

            # if cell already taken, skip (simple version)
            if target[i, j, 4] == 1.0:
                continue

            # offsets inside cell (0..1)
            tx = cx * S - j
            ty = cy * S - i

            # YOLOv1 uses sqrt(w), sqrt(h) for stability
            tw = math.sqrt(max(w, 1e-9))
            th = math.sqrt(max(h, 1e-9))

            target[i, j, 0] = tx
            target[i, j, 1] = ty
            target[i, j, 2] = tw
            target[i, j, 3] = th
            target[i, j, 4] = 1.0
            target[i, j, 5 + cls] = 1.0

        return img, target

train_ds = YoloFolderDataset(train_images_dir, train_labels_dir, cfg)
val_ds   = YoloFolderDataset(val_images_dir, val_labels_dir, cfg)

train_loader = DataLoader(train_ds, batch_size=cfg.BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
val_loader   = DataLoader(val_ds, batch_size=cfg.BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

print("Train samples:", len(train_ds))
print("Val samples:", len(val_ds))


# 5) Model 

def make_hidden_activation(name: str):
    name = name.lower()
    if name == "relu":
        return nn.ReLU(inplace=True)
    if name == "leaky_relu":
        return nn.LeakyReLU(0.1, inplace=True) 
    if name == "silu":
        return nn.SiLU(inplace=True)
    raise ValueError("Unknown activation: " + name)

class TinyYOLO(nn.Module):
    """
    YOLO-like from-scratch model:
      - configurable conv backbone
      - flatten -> FC hidden -> output (S*S*(5+C))

    Output per cell:
      [x, y, w, h, obj, class1..classC]
    We apply sigmoid to x,y,obj and (optionally class). For classes, softmax is usually better for exclusive classes.
    """
    def __init__(self, cfg: CFG):
        super().__init__()
        self.cfg = cfg
        act = make_hidden_activation(cfg.HIDDEN_ACTIVATION)

        layers = []
        in_ch = 3
        # Build conv layers with MaxPool for downsampling
        for out_ch in cfg.CONV_CHANNELS:
            layers += [
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=cfg.USE_BIAS),
                nn.BatchNorm2d(out_ch),
                act,
                nn.MaxPool2d(2) 
            ]
            in_ch = out_ch

        self.backbone = nn.Sequential(*layers)

        # Compute feature size after backbone to build FC
        with torch.no_grad():
            dummy = torch.zeros(1, 3, cfg.IMG_SIZE, cfg.IMG_SIZE)
            feat = self.backbone(dummy)
            feat_dim = feat.view(1, -1).shape[1]

        out_dim = cfg.S * cfg.S * (5 + cfg.NUM_CLASSES)

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(feat_dim, cfg.FC_HIDDEN, bias=cfg.USE_BIAS),
            act,
            nn.Dropout(0.2),
            nn.Linear(cfg.FC_HIDDEN, out_dim, bias=cfg.USE_BIAS),
        )

     
        # - For x,y,obj: sigmoid is good
        # We'll keep it simple: sigmoid on x,y,obj and also on w,h outputs after training target uses sqrt(w/h).
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        B = x.shape[0]
        x = self.backbone(x)
        x = self.head(x)
        x = x.view(B, self.cfg.S, self.cfg.S, 5 + self.cfg.NUM_CLASSES)

        # Apply sigmoid to bbox and objectness outputs to keep them in [0,1]
        # bbox: x,y,w,h and obj
        x[..., 0:5] = self.sigmoid(x[..., 0:5])

        # Class scores:
        # For mutually exclusive classes (car OR truck), softmax is usually better than sigmoid.
        # We'll NOT apply activation here; we will use CrossEntropy loss on logits for stability.
        return x

model = TinyYOLO(cfg).to(device)
print(model)
print("Total parameters:", sum(p.numel() for p in model.parameters()))


# 6) YOLO Loss 
class YoloLoss(nn.Module):
    """
    YOLOv1-style loss for B=1 per cell:
      - coord loss (x,y,w,h) only where object exists
      - objectness loss where object exists
      - no-object loss where object doesn't exist
      - class loss where object exists
    """
    def __init__(self, cfg: CFG):
        super().__init__()
        self.cfg = cfg
        self.mse = nn.MSELoss(reduction="sum")  # sum then normalize by batch

    def forward(self, pred, target):
        # pred/target: [B,S,S,5+C]
        obj_mask = target[..., 4] == 1.0
        noobj_mask = target[..., 4] == 0.0

        # Coordinates
        # pred coords are sigmoid outputs in [0,1]
        # target x,y are in [0,1] cell offsets; target w,h are sqrt(w/h) in [0,1]
        coord_loss = self.mse(pred[..., 0:4][obj_mask], target[..., 0:4][obj_mask])

        # Objectness
        obj_loss = self.mse(pred[..., 4][obj_mask], target[..., 4][obj_mask])

        # No objectness
        noobj_loss = self.mse(pred[..., 4][noobj_mask], target[..., 4][noobj_mask])

        # Class loss (only where object exists)
        # Use CrossEntropy on logits for stable training.
        # pred class logits are pred[..., 5:], but we did not apply sigmoid/softmax to them.
        # However, pred includes bbox sigmoid already, class part is raw linear output.
        # We need logits for class:
        class_logits = pred[..., 5:]  # [B,S,S,C]
        # Target class index from one-hot:
        # If multiple classes, argmax gives class id
        target_cls = torch.argmax(target[..., 5:], dim=-1)  # [B,S,S]
        # Only compute for obj cells:
        if obj_mask.any():
            ce = nn.CrossEntropyLoss(reduction="sum")
            class_loss = ce(class_logits[obj_mask], target_cls[obj_mask])
        else:
            class_loss = torch.tensor(0.0, device=pred.device)

        total = (
            self.cfg.LAMBDA_COORD * coord_loss
            + obj_loss
            + self.cfg.LAMBDA_NOOBJ * noobj_loss
            + class_loss
        )

        # normalize by batch size
        return total / pred.shape[0]

criterion = YoloLoss(cfg)


# 7) Optimizer (editable)

def build_optimizer(cfg: CFG, model: nn.Module):
    if cfg.OPTIMIZER.lower() == "adam":
        return optim.Adam(model.parameters(), lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY)
    if cfg.OPTIMIZER.lower() == "sgd":
        return optim.SGD(model.parameters(), lr=cfg.LR, momentum=0.9, weight_decay=cfg.WEIGHT_DECAY)
    raise ValueError("Unknown optimizer: " + cfg.OPTIMIZER)

optimizer = build_optimizer(cfg, model)

# for stable validation
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=3,
)



# 8) Decode predictions to boxes (for evaluation/visualization)

def decode_predictions(pred: torch.Tensor, cfg: CFG, conf_thresh: float) -> List[List[Dict]]:
    """
    pred: [B,S,S,5+C]
    Returns list length B; each item is list of detections:
      {"cls": int, "conf": float, "box_xyxy": [x1,y1,x2,y2]} in normalized [0,1]
    """
    B, S, _, D = pred.shape
    out = []
    for b in range(B):
        dets = []
        for i in range(S):
            for j in range(S):
                obj = float(pred[b, i, j, 4].item())
                if obj < conf_thresh:
                    continue

                # x,y offsets (0..1) inside cell
                tx = float(pred[b, i, j, 0].item())
                ty = float(pred[b, i, j, 1].item())

                # w,h predicted are in [0,1] but we trained against sqrt(w/h).
                # So we square them to get back w,h (normalized to image)
                tw = float(pred[b, i, j, 2].item())
                th = float(pred[b, i, j, 3].item())

                cx = (j + tx) / S
                cy = (i + ty) / S
                w = (tw ** 2)
                h = (th ** 2)

                x1 = max(0.0, cx - w / 2)
                y1 = max(0.0, cy - h / 2)
                x2 = min(1.0, cx + w / 2)
                y2 = min(1.0, cy + h / 2)

                # class (use argmax on logits)
                cls = int(torch.argmax(pred[b, i, j, 5:]).item())
                dets.append({"cls": cls, "conf": obj, "box_xyxy": [x1, y1, x2, y2]})

        out.append(dets)
    return out

def extract_gt_boxes(target: torch.Tensor, cfg: CFG) -> List[List[Dict]]:
    """
    target: [B,S,S,5+C]
    Extract GT boxes from targets into list of dicts:
      {"cls": int, "box_xyxy": [x1,y1,x2,y2]} in normalized [0,1]
    """
    B, S, _, D = target.shape
    out = []
    for b in range(B):
        gts = []
        for i in range(S):
            for j in range(S):
                if float(target[b, i, j, 4].item()) < 0.5:
                    continue
                tx = float(target[b, i, j, 0].item())
                ty = float(target[b, i, j, 1].item())
                tw = float(target[b, i, j, 2].item())
                th = float(target[b, i, j, 3].item())
                cx = (j + tx) / S
                cy = (i + ty) / S
                w = tw ** 2
                h = th ** 2
                x1 = max(0.0, cx - w / 2)
                y1 = max(0.0, cy - h / 2)
                x2 = min(1.0, cx + w / 2)
                y2 = min(1.0, cy + h / 2)

                cls = int(torch.argmax(target[b, i, j, 5:]).item())
                gts.append({"cls": cls, "box_xyxy": [x1, y1, x2, y2]})
        out.append(gts)
    return out


# 9) Training / Validation loops

def run_one_epoch(model, loader, optimizer=None):
    """
    If optimizer is provided -> train mode; else -> eval mode.
    Returns average loss over epoch.
    """
    train_mode = optimizer is not None
    model.train() if train_mode else model.eval()

    total_loss = 0.0
    n_batches = 0

    for imgs, targets in loader:
        imgs = imgs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        with torch.set_grad_enabled(train_mode):
            preds = model(imgs)
            loss = criterion(preds, targets)

            if train_mode:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        total_loss += float(loss.item())
        n_batches += 1

    return total_loss / max(n_batches, 1)


# 10) Overfitting detector

def detect_overfitting_epoch(train_losses, val_losses, patience=3):
    """
    Simple rule:
      if val loss increases for 'patience' consecutive epochs
      while train loss decreases in the same window -> report overfitting start epoch (1-based)
    """
    if len(train_losses) < patience + 1:
        return None

    for k in range(patience, len(train_losses)):
        # window: k-patience ... k
        val_up = all(val_losses[t] > val_losses[t-1] for t in range(k-patience+1, k+1))
        train_down = all(train_losses[t] < train_losses[t-1] for t in range(k-patience+1, k+1))
        if val_up and train_down:
            # overfitting likely started at (k-patience+1)
            return (k - patience + 1) + 1  # 1-based epoch number
    return None


# 11) Detection-style evaluation + confusion matrix

def evaluate_detector(model, loader, cfg: CFG):
    """
    Build detection confusion matrix using IoU matching.
    We include "background" as last label index = cfg.NUM_CLASSES.
    Confusion matrix size: (C+1)x(C+1)
      rows = true class (including bg for false positives)
      cols = predicted class (including bg for missed gt)
    """
    model.eval()

    C = cfg.NUM_CLASSES
    BG = C  # background index
    y_true = []
    y_pred = []

    with torch.no_grad():
        for imgs, targets in loader:
            imgs = imgs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            preds = model(imgs)
            dets_batch = decode_predictions(preds.cpu(), cfg, cfg.CONF_THRESH)
            gts_batch  = extract_gt_boxes(targets.cpu(), cfg)

            for dets, gts in zip(dets_batch, gts_batch):
                matched_pred = set()
                matched_gt = set()

                # match each GT with best pred by IoU
                for gi, gt in enumerate(gts):
                    best_iou = 0.0
                    best_pi = None
                    gt_box = np.array(gt["box_xyxy"], dtype=np.float32)
                    for pi, pr in enumerate(dets):
                        if pi in matched_pred:
                            continue
                        pr_box = np.array(pr["box_xyxy"], dtype=np.float32)
                        iou = box_iou_xyxy(gt_box, pr_box)
                        if iou > best_iou:
                            best_iou = iou
                            best_pi = pi

                    if best_pi is not None and best_iou >= cfg.IOU_MATCH_THRESH:
                        # matched -> true gt class vs predicted class
                        matched_pred.add(best_pi)
                        matched_gt.add(gi)
                        y_true.append(gt["cls"])
                        y_pred.append(dets[best_pi]["cls"])
                    else:
                        # missed gt -> predicted background
                        y_true.append(gt["cls"])
                        y_pred.append(BG)

                # remaining predictions are false positives -> true background, predicted class
                for pi, pr in enumerate(dets):
                    if pi not in matched_pred:
                        y_true.append(BG)
                        y_pred.append(pr["cls"])

    labels = list(range(C)) + [BG]
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    # Compute per-class precision/recall/f1 (ignore background row for reporting)
    metrics = {}
    for cls in range(C):
        tp = cm[cls, cls]
        fp = cm[BG, cls] + sum(cm[t, cls] for t in range(C) if t != cls)
        fn = cm[cls, BG] + sum(cm[cls, t] for t in range(C) if t != cls)

        prec = tp / (tp + fp + 1e-9)
        rec  = tp / (tp + fn + 1e-9)
        f1   = 2 * prec * rec / (prec + rec + 1e-9)
        metrics[cfg.CLASS_NAMES[cls]] = {"precision": prec, "recall": rec, "f1": f1}

    return cm, metrics


# 12) Train

train_losses = []
val_losses = []
best_val = float("inf")
best_state = None

for epoch in range(1, cfg.EPOCHS + 1):
    tr_loss = run_one_epoch(model, train_loader, optimizer=optimizer)
    va_loss = run_one_epoch(model, val_loader, optimizer=None)

    train_losses.append(tr_loss)
    val_losses.append(va_loss)

    print(f"Epoch {epoch:03d}/{cfg.EPOCHS} | Train Loss: {tr_loss:.4f} | Val Loss: {va_loss:.4f}")

    # Save best model by validation loss
    if va_loss < best_val:
        best_val = va_loss
        best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

# Restore best
if best_state is not None:
    model.load_state_dict(best_state)
    print("Loaded best model (lowest val loss).")


# 13) Plot loss curves

plt.figure()
plt.plot(range(1, cfg.EPOCHS + 1), train_losses, label="Train Loss")
plt.plot(range(1, cfg.EPOCHS + 1), val_losses, label="Val Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training vs Validation Loss")
plt.legend()
plt.show()

# Overfitting detection
overfit_epoch = detect_overfitting_epoch(train_losses, val_losses, patience=cfg.OVERFIT_PATIENCE)
if overfit_epoch is not None:
    print(f"[Overfitting Warning] Likely overfitting started around epoch: {overfit_epoch}")
else:
    print("No strong overfitting pattern detected by the simple rule (this does not guarantee no overfitting).")


# 14) Confusion matrix + detection metrics

cm, metrics = evaluate_detector(model, val_loader, cfg)

# Display confusion matrix with background
display_labels = list(cfg.CLASS_NAMES) + ["background"]
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=display_labels)
disp.plot(cmap=plt.cm.Blues)
plt.title("Detection Confusion Matrix (incl. background)")
plt.show()

print("Per-class detection metrics (IoU match threshold =", cfg.IOU_MATCH_THRESH, ")")
for k, v in metrics.items():
    print(f"{k:>8s} | Precision: {v['precision']:.3f} | Recall: {v['recall']:.3f} | F1: {v['f1']:.3f}")


# 15) Visualize predictions on a few validation images

def draw_boxes_on_image(img_tensor, dets, cfg: CFG, title=""):
    """
    img_tensor: [3,H,W] in [0,1]
    dets: list of {"cls","conf","box_xyxy"} in normalized coords
    """
    img = img_tensor.permute(1,2,0).numpy()
    H, W = img.shape[0], img.shape[1]

    plt.figure(figsize=(8,8))
    plt.imshow(img)
    plt.axis("off")
    plt.title(title)

    for d in dets:
        x1, y1, x2, y2 = d["box_xyxy"]
        x1 *= W; x2 *= W; y1 *= H; y2 *= H

        cls_name = cfg.CLASS_NAMES[d["cls"]]
        conf = d["conf"]

        # rectangle
        plt.gca().add_patch(
            plt.Rectangle((x1,y1), x2-x1, y2-y1, fill=False, linewidth=2)
        )
        plt.text(x1, max(0, y1-5), f"{cls_name} {conf:.2f}", fontsize=10, bbox=dict(facecolor="yellow", alpha=0.5))

    plt.show()

# Show a few samples
model.eval()
with torch.no_grad():
    # take 3 batches (or fewer if small val set)
    shown = 0
    for imgs, targets in val_loader:
        preds = model(imgs.to(device)).cpu()
        dets_batch = decode_predictions(preds, cfg, cfg.CONF_THRESH)

        for i in range(min(len(imgs), 3)):
            draw_boxes_on_image(
                imgs[i], dets_batch[i], cfg,
                title=f"Val sample | kept dets: {len(dets_batch[i])}"
            )
            shown += 1
            if shown >= 6:
                break
        if shown >= 6:
            break

print("Done.")
