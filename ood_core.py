import os
import re
import ast
import copy
import json
import math
import random
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter, ImageEnhance

import torch
import torch.nn as nn
import torch.optim as optim
import torch.multiprocessing as mp
from torch.utils.data import Dataset, DataLoader, Subset
import torchvision
import torchvision.transforms as T
from torchvision.models import resnet18, resnet50, densenet121
from packaging import version

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.linear_model import HuberRegressor, LinearRegression
from scipy.stats import pearsonr, spearmanr

try:
    import ot  # POT, needed for COT
except Exception:
    ot = None

try:
    import mandoline as mdl
except Exception:
    mdl = None

try:
    import nibabel as nib
except Exception:
    nib = None

mp.set_sharing_strategy("file_system")


# ============================================================
# Reproducibility / utilities
# ============================================================
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def pick_device(choice: str):
    if choice == "cuda":
        return torch.device("cuda")
    if choice == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def extract_case_id(path: str) -> str:
    base = os.path.basename(str(path))
    stem = os.path.splitext(base)[0]
    patterns = [
        r"(case[_-]?\d+)",
        r"(patient[_-]?\d+)",
        r"(subject[_-]?\d+)",
        r"(scan[_-]?\d+)",
        r"^([A-Za-z]+[_-]?\d+)",
    ]
    for pat in patterns:
        m = re.search(pat, stem, flags=re.IGNORECASE)
        if m:
            return m.group(1).lower()
    stem = re.sub(r"[_-](slice|bscan|img|image)[_-]?\d+$", "", stem, flags=re.IGNORECASE)
    return stem.lower()


def group_split(df: pd.DataFrame, group_col: str, test_size: float, seed: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    groups = sorted(df[group_col].astype(str).unique().tolist())
    if len(groups) < 2:
        raise ValueError(f"Need at least 2 unique groups in {group_col}. Got {len(groups)}")
    tr_g, te_g = train_test_split(groups, test_size=test_size, random_state=seed, shuffle=True)
    tr_df = df[df[group_col].astype(str).isin(tr_g)].reset_index(drop=True)
    te_df = df[df[group_col].astype(str).isin(te_g)].reset_index(drop=True)
    return tr_df, te_df


def split_source_target(source_pool: pd.DataFrame, target_pool: pd.DataFrame, seed: int, group_col: str):
    src_train_df, src_val_df = group_split(source_pool, group_col=group_col, test_size=0.20, seed=seed)
    # target unlabeled and target test split by patient/case if possible
    if target_pool[group_col].nunique() >= 2:
        tgt_unl_df, tgt_test_df = group_split(target_pool, group_col=group_col, test_size=0.50, seed=seed)
    else:
        tgt_unl_df, tgt_test_df = train_test_split(target_pool, test_size=0.50, random_state=seed, shuffle=True)
        tgt_unl_df = tgt_unl_df.reset_index(drop=True)
        tgt_test_df = tgt_test_df.reset_index(drop=True)
    return src_train_df, src_val_df, tgt_unl_df, tgt_test_df


# ============================================================
# Model factory
# ============================================================
def build_model(backbone: str = "resnet18", num_classes: int = 2, pretrained: bool = True):
    tv_ver = torchvision.__version__.split("+")[0]

    if backbone == "resnet18":
        if version.parse(tv_ver) >= version.parse("0.13.0"):
            weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            model = resnet18(weights=weights)
        else:
            model = resnet18(pretrained=pretrained)
        model.fc = nn.Linear(model.fc.in_features, num_classes)

    elif backbone == "resnet50":
        if version.parse(tv_ver) >= version.parse("0.13.0"):
            weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
            model = resnet50(weights=weights)
        else:
            model = resnet50(pretrained=pretrained)
        model.fc = nn.Linear(model.fc.in_features, num_classes)

    elif backbone == "densenet121":
        if version.parse(tv_ver) >= version.parse("0.13.0"):
            weights = torchvision.models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
            model = densenet121(weights=weights)
        else:
            model = densenet121(pretrained=pretrained)
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)

    else:
        raise ValueError(f"Unknown backbone: {backbone}")

    return model


def clone_model_from(base_model: nn.Module, backbone: str, num_classes: int, pretrained: bool, device):
    ref = build_model(backbone=backbone, num_classes=num_classes, pretrained=pretrained).to(device)
    ref.load_state_dict(copy.deepcopy(base_model.state_dict()))
    return ref


# ============================================================
# Dataset readers
# ============================================================
def read_volume(path: str) -> np.ndarray:
    if nib is None:
        raise ImportError("nibabel is required for manifest_mnm2 mode: pip install nibabel")
    img = nib.load(path)
    arr = img.get_fdata()
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D volume, got shape {arr.shape} for {path}")
    return np.transpose(arr, (2, 1, 0))  # [z,y,x]


def normalize_slice_to_uint8(arr: np.ndarray) -> np.ndarray:
    arr = arr.astype(np.float32)
    lo, hi = np.percentile(arr, 1), np.percentile(arr, 99)
    if hi <= lo:
        lo, hi = arr.min(), arr.max()
    if hi <= lo:
        return np.zeros_like(arr, dtype=np.uint8)
    arr = np.clip(arr, lo, hi)
    arr = (arr - lo) / (hi - lo + 1e-8)
    return (arr * 255.0).astype(np.uint8)


class UnifiedBinaryDataset(Dataset):
    def __init__(self, df: pd.DataFrame, dataset_mode: str, img_size: int = 224, train: bool = False):
        self.df = df.reset_index(drop=True)
        self.dataset_mode = dataset_mode
        self.cache: Dict[str, np.ndarray] = {}
        tf = [T.Resize((img_size, img_size))]
        if train:
            tf += [T.RandomHorizontalFlip(p=0.5)]
        tf += [
            T.Grayscale(num_output_channels=3),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
        self.transform = T.Compose(tf)

    def __len__(self):
        return len(self.df)

    def _get_volume(self, path: str) -> np.ndarray:
        if path not in self.cache:
            self.cache[path] = read_volume(path)
        return self.cache[path]

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        if self.dataset_mode == "manifest_mnm2":
            vol = self._get_volume(row["image_path"])
            slice_arr = vol[int(row["slice_idx"])]
            img = Image.fromarray(normalize_slice_to_uint8(slice_arr), mode="L")
        else:
            img = Image.open(row["path"]).convert("RGB")
        x = self.transform(img)
        y = int(row["label"])
        meta = row.to_dict()
        return x, y, meta


class CamelyonLocalDataset(Dataset):
    def __init__(self, data_dir: str, metadata_df: pd.DataFrame, img_size: int = 224, train: bool = False):
        self.data_dir = data_dir
        self.df = metadata_df.reset_index(drop=True).copy()
        tf = [T.Resize((img_size, img_size))]
        if train:
            tf += [T.RandomHorizontalFlip(p=0.5)]
        tf += [
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
        self.transform = T.Compose(tf)

    def __len__(self):
        return len(self.df)

    def _build_path(self, row):
        patient = str(row["patient"]).zfill(3)
        node = int(row["node"])
        x = int(row["x_coord"])
        y = int(row["y_coord"])
        return os.path.join(
            self.data_dir,
            f"patches/patient_{patient}_node_{node}",
            f"patch_patient_{patient}_node_{node}_x_{x}_y_{y}.png",
        )

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img = Image.open(self._build_path(row)).convert("RGB")
        x = self.transform(img)
        y = int(row["tumor"])
        meta = row.to_dict()
        return x, y, meta


def collate_meta(batch):
    xs, ys, metas = zip(*batch)
    return torch.stack(xs, 0), torch.tensor(ys, dtype=torch.long), list(metas)


def collect_image_folder_dataframe(root_dir: str, domains: List[str]) -> pd.DataFrame:
    rows = []
    for domain in domains:
        for label in [0, 1]:
            class_dir = os.path.join(root_dir, domain, str(label))
            if not os.path.isdir(class_dir):
                continue
            for fname in sorted(os.listdir(class_dir)):
                if not fname.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")):
                    continue
                path = os.path.join(class_dir, fname)
                rows.append({"path": path, "label": label, "domain": domain, "case_id": extract_case_id(path)})
    df = pd.DataFrame(rows)
    if len(df) == 0:
        raise ValueError(f"No images found in image_folder mode under {root_dir}")
    return df



def _resolve_chexpert_path(root_dir: str, rel_path: str) -> str:
    """Resolve CheXpert paths whether metadata stores 'CheXpert-v1.0-small/train/...' or 'train/...'."""
    rel_path = str(rel_path)
    if os.path.isabs(rel_path):
        return rel_path
    cand1 = os.path.join(root_dir, rel_path)
    if os.path.exists(cand1):
        return cand1
    parts = rel_path.split("/")
    # Official CSV often starts with CheXpert-v1.0-small/; remove that prefix if root_dir is already dataset root.
    if len(parts) > 1 and parts[0].lower().startswith("chexpert"):
        cand2 = os.path.join(root_dir, *parts[1:])
        if os.path.exists(cand2):
            return cand2
        return cand2
    return cand1


def _extract_chexpert_patient_id(path: str) -> str:
    m = re.search(r"patient(\d+)", str(path), flags=re.IGNORECASE)
    if m:
        return "patient" + m.group(1)
    return extract_case_id(path)


def load_chexpert_dataframe(args) -> Tuple[pd.DataFrame, List[str], str, str]:
    csv_paths = []
    if args.chexpert_train_csv:
        csv_paths.append(args.chexpert_train_csv)
    if args.chexpert_valid_csv:
        csv_paths.append(args.chexpert_valid_csv)

    if not csv_paths:
        # Default official location under root_dir.
        default_train = os.path.join(args.root_dir, "train.csv")
        if not os.path.exists(default_train):
            raise FileNotFoundError(
                "CheXpert mode needs --root_dir containing train.csv or --chexpert_train_csv."
            )
        csv_paths = [default_train]

    frames = []
    for csv_path in csv_paths:
        if not os.path.isabs(csv_path):
            csv_path = os.path.join(args.root_dir, csv_path)
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"CheXpert CSV not found: {csv_path}")
        frames.append(pd.read_csv(csv_path))
    meta = pd.concat(frames, axis=0, ignore_index=True)

    required = [args.chexpert_path_col, args.chexpert_view_col, args.chexpert_label_col]
    missing = [c for c in required if c not in meta.columns]
    if missing:
        raise ValueError(f"CheXpert metadata missing required columns: {missing}")

    # Frontal only when the column exists.
    if args.chexpert_frontal_col in meta.columns:
        meta = meta[meta[args.chexpert_frontal_col].astype(str).str.lower() == "frontal"].copy()

    meta[args.chexpert_view_col] = meta[args.chexpert_view_col].astype(str).str.strip()
    domains = args.domains if args.domains else args.chexpert_domains
    domains = [str(d) for d in domains]
    meta = meta[meta[args.chexpert_view_col].isin(domains)].copy()

    # Label handling: positive = 1, negative/uncertain = 0 by default; missing labels dropped.
    y = pd.to_numeric(meta[args.chexpert_label_col], errors="coerce")
    keep = ~y.isna()
    meta = meta[keep].copy()
    y = y[keep].copy()
    y = y.replace(-1, args.chexpert_uncertain_as)
    meta["label"] = (y.astype(float) > 0).astype(int)

    meta["path"] = meta[args.chexpert_path_col].apply(lambda p: _resolve_chexpert_path(args.root_dir, p))
    meta["domain"] = meta[args.chexpert_view_col].astype(str)
    meta["case_id"] = meta[args.chexpert_path_col].apply(_extract_chexpert_patient_id)

    # Optional downsample to make backbone sweeps manageable.
    if args.chexpert_max_samples_per_domain and args.chexpert_max_samples_per_domain > 0:
        parts = []
        rng = np.random.RandomState(args.chexpert_sample_seed)
        for d in domains:
            sub = meta[meta["domain"] == d]
            if len(sub) > args.chexpert_max_samples_per_domain:
                sub = sub.sample(n=args.chexpert_max_samples_per_domain, random_state=int(rng.randint(0, 10**6)))
            parts.append(sub)
        meta = pd.concat(parts, axis=0, ignore_index=True)

    df = meta[["path", "label", "domain", "case_id"]].reset_index(drop=True)
    if len(df) == 0:
        raise ValueError("CheXpert filtering produced zero rows. Check label/view/root settings.")

    # Warn rather than fail for missing images, because some clusters mount root differently.
    n_missing = int((~df["path"].apply(os.path.exists)).sum())
    if n_missing > 0:
        print(f"[WARN] {n_missing}/{len(df)} CheXpert image paths do not exist after resolution. First missing:")
        print(df.loc[~df["path"].apply(os.path.exists), "path"].head().to_string(index=False))

    return df, domains, "domain", "case_id"


def load_domain_dataframe(args) -> Tuple[pd.DataFrame, List[str], str, str]:
    """Returns df, domains, domain_col, group_col."""
    if args.dataset_mode == "image_folder":
        if not args.domains:
            raise ValueError("--domains required for image_folder mode")
        df = collect_image_folder_dataframe(args.root_dir, args.domains)
        return df, args.domains, "domain", "case_id"

    if args.dataset_mode == "chexpert":
        return load_chexpert_dataframe(args)

    if args.dataset_mode == "manifest_images":
        df = pd.read_csv(args.manifest_csv)
        rename = {}
        if args.path_col != "path": rename[args.path_col] = "path"
        if args.label_col != "label": rename[args.label_col] = "label"
        if args.domain_col != "domain": rename[args.domain_col] = "domain"
        if args.case_col != "case_id": rename[args.case_col] = "case_id"
        df = df.rename(columns=rename)
        req = ["path", "label", "domain", "case_id"]
        missing = [c for c in req if c not in df.columns]
        if missing:
            raise ValueError(f"manifest_images missing columns after rename: {missing}")
        domains = args.domains if args.domains else sorted(df["domain"].astype(str).unique().tolist())
        df = df[df["domain"].astype(str).isin(domains)].reset_index(drop=True)
        return df, domains, "domain", "case_id"

    if args.dataset_mode == "manifest_mnm2":
        df = pd.read_csv(args.manifest_csv)
        req = ["case_id", "vendor", "image_path", "mask_path", "slice_idx", "label"]
        missing = [c for c in req if c not in df.columns]
        if missing:
            raise ValueError(f"manifest_mnm2 missing columns: {missing}")
        domains = args.domains if args.domains else sorted(df["vendor"].astype(str).unique().tolist())
        df = df[df["vendor"].astype(str).isin(domains)].reset_index(drop=True)
        return df, domains, "vendor", "case_id"

    if args.dataset_mode == "camelyon17":
        meta_path = os.path.join(args.root_dir, args.metadata_csv)
        df = pd.read_csv(meta_path)
        if df.columns[0].startswith("Unnamed") or df.columns[0] == "":
            df = df.drop(columns=[df.columns[0]])
        req = {"patient", "node", "x_coord", "y_coord", "tumor", "center"}
        missing = req - set(df.columns)
        if missing:
            raise ValueError(f"Camelyon metadata missing columns: {missing}")
        df = df.rename(columns={"tumor": "label", "center": "domain", "patient": "case_id"})
        domains = args.domains if args.domains else sorted(df["domain"].astype(str).unique().tolist())
        df = df[df["domain"].astype(str).isin([str(d) for d in domains])].reset_index(drop=True)
        return df, [str(d) for d in domains], "domain", "case_id"

    raise ValueError(args.dataset_mode)


def make_dataset(df: pd.DataFrame, args, train: bool):
    if args.dataset_mode == "camelyon17":
        # Need original column names for CamelyonLocalDataset.
        cdf = df.rename(columns={"label": "tumor", "domain": "center", "case_id": "patient"})
        return CamelyonLocalDataset(args.root_dir, cdf, img_size=args.img_size, train=train)
    return UnifiedBinaryDataset(df, dataset_mode=args.dataset_mode, img_size=args.img_size, train=train)


# ============================================================
# Train / inference
# ============================================================
def train_model(train_df, val_df, args, device):
    set_seed(args.current_seed)
    train_ds = make_dataset(train_df, args, train=True)
    val_ds = make_dataset(val_df, args, train=False)
    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=pin, collate_fn=collate_meta)
    val_loader = DataLoader(val_ds, batch_size=args.eval_batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=pin, collate_fn=collate_meta)

    model = build_model(args.backbone, num_classes=2, pretrained=not args.no_pretrained).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_val_acc, best_state = -1.0, None
    patience_count = 0
    for ep in range(1, args.epochs + 1):
        model.train()
        total, correct, total_loss = 0, 0, 0.0
        for x, y, _ in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            logits = model(x)
            loss = criterion(logits, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            pred = logits.argmax(1)
            correct += (pred == y).sum().item()
            total += y.numel()
            total_loss += float(loss.item()) * y.numel()
        val_acc = evaluate_accuracy(model, val_loader, device)
        print(f"Epoch {ep:02d}/{args.epochs} | loss={total_loss/max(total,1):.4f} | train_acc={correct/max(total,1):.4f} | val_acc={val_acc:.4f}")
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_count = 0
        else:
            patience_count += 1
        if args.early_stopping_patience > 0 and patience_count >= args.early_stopping_patience:
            print(f"Early stopping at epoch {ep}")
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


@torch.no_grad()
def collect_logits_probs(model, loader, device):
    model.eval()
    logits_all, probs_all, y_all = [], [], []
    for x, y, _ in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x)
        probs = torch.softmax(logits, dim=1)
        logits_all.append(logits.cpu())
        probs_all.append(probs.cpu())
        y_all.append(y.cpu())
    logits_all = torch.cat(logits_all, 0) if logits_all else torch.empty(0, 2)
    probs_all = torch.cat(probs_all, 0) if probs_all else torch.empty(0, 2)
    y_all = torch.cat(y_all, 0) if y_all else torch.empty(0, dtype=torch.long)
    return logits_all.numpy(), probs_all.numpy(), y_all.numpy()


@torch.no_grad()
def evaluate_accuracy(model, loader, device):
    _, probs, y = collect_logits_probs(model, loader, device)
    if len(y) == 0:
        return 0.0
    return float((np.argmax(probs, axis=1) == y).mean())


def make_loader(df, args, train=False, shuffle=False):
    ds = make_dataset(df, args, train=train)
    return DataLoader(ds, batch_size=args.eval_batch_size, shuffle=shuffle,
                      num_workers=args.num_workers, pin_memory=(args.device_obj.type == "cuda"),
                      collate_fn=collate_meta)


# ============================================================
# Predictors
# ============================================================
def max_confidence(probs):
    return np.max(probs, axis=1)


def fit_atc_threshold(src_probs, src_y):
    conf = max_confidence(src_probs)
    src_pred = np.argmax(src_probs, axis=1)
    src_acc = float((src_pred == src_y).mean())
    candidates = np.unique(conf)
    best_t, best_gap = float(np.median(conf)), 1e9
    for t in candidates:
        est_acc = float((conf >= t).mean())
        gap = abs(est_acc - src_acc)
        if gap < best_gap:
            best_gap, best_t = gap, float(t)
    return best_t, src_acc


def atc_predict(tgt_probs, threshold):
    return float(np.clip((max_confidence(tgt_probs) >= threshold).mean(), 0.0, 1.0))


def average_confidence_correctness(probs, y):
    pred = np.argmax(probs, axis=1)
    conf = np.max(probs, axis=1)
    return float((pred == y).mean()), float(conf.mean())


def average_confidence_unlabeled(probs):
    return float(np.max(probs, axis=1).mean())


def doc_predict(src_acc, ac_src, ac_tgt):
    return float(np.clip(src_acc - (ac_src - ac_tgt), 0.0, 1.0))


def patch_mandoline_runtime():
    if mdl is None:
        return
    def safe_weighted_estimator(weights, empirical_mat):
        weights = np.asarray(weights, dtype=np.float64).reshape(-1)
        empirical_mat = np.asarray(empirical_mat, dtype=np.float64)
        weights = np.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0)
        weights = np.clip(weights, 0.0, None)
        s = weights.sum()
        weights = np.ones_like(weights) / len(weights) if s <= 0 or not np.isfinite(s) else weights / s
        if empirical_mat.ndim == 1:
            empirical_mat = empirical_mat[:, None]
        return np.sum(weights[:, None] * empirical_mat, axis=0)
    mdl.weighted_estimator = safe_weighted_estimator


def inverse_imagenet_norm(chw):
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
    return np.clip(chw * std + mean, 0.0, 1.0)


def binary_entropy_from_probs(probs):
    p = np.clip(probs[:, 1], 1e-8, 1 - 1e-8)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


@torch.no_grad()
def extract_mandoline_features(model, loader, device):
    model.eval()
    probs_all, y_all = [], []
    intensity, contrast, edge = [], [], []
    for x, y, _ in loader:
        x_dev = x.to(device, non_blocking=True)
        probs = torch.softmax(model(x_dev), dim=1).cpu().numpy()
        probs_all.append(probs)
        y_all.append(y.numpy())
        for i in range(x.size(0)):
            chw = inverse_imagenet_norm(x[i].numpy())
            gray = (0.299 * chw[0] + 0.587 * chw[1] + 0.114 * chw[2])
            intensity.append(float(gray.mean()))
            contrast.append(float(gray.std()))
            gx = np.abs(np.diff(gray, axis=1)).mean() if gray.shape[1] > 1 else 0.0
            gy = np.abs(np.diff(gray, axis=0)).mean() if gray.shape[0] > 1 else 0.0
            edge.append(float(gx + gy))
    return np.concatenate(probs_all), np.concatenate(y_all), pd.DataFrame({"intensity": intensity, "contrast": contrast, "edge": edge})


def fit_slice_thresholds(src_probs, src_feats):
    ent = binary_entropy_from_probs(src_probs)
    return {
        "intensity": float(np.median(src_feats["intensity"])),
        "contrast": float(np.median(src_feats["contrast"])),
        "edge": float(np.median(src_feats["edge"])),
        "ent_lo": float(np.quantile(ent, 0.33)),
        "ent_hi": float(np.quantile(ent, 0.66)),
    }


def construct_slice_matrix(probs, feats, thr):
    ent = binary_entropy_from_probs(probs)
    rows = []
    for i in range(len(probs)):
        h = ent[i]
        rows.append([
            int(feats.iloc[i]["intensity"] < thr["intensity"]),
            int(feats.iloc[i]["intensity"] >= thr["intensity"]),
            int(feats.iloc[i]["contrast"] < thr["contrast"]),
            int(feats.iloc[i]["contrast"] >= thr["contrast"]),
            int(feats.iloc[i]["edge"] < thr["edge"]),
            int(feats.iloc[i]["edge"] >= thr["edge"]),
            int(h < thr["ent_lo"]),
            int((h >= thr["ent_lo"]) and (h < thr["ent_hi"])),
            int(h >= thr["ent_hi"]),
        ])
    names = ["intensity_low", "intensity_high", "contrast_low", "contrast_high", "edge_low", "edge_high", "entropy_low", "entropy_mid", "entropy_high"]
    return np.asarray(rows, dtype=np.int64), names


def drop_bad_slice_columns(D_src, D_tgt, names, min_pos=5):
    keep, new_names = [], []
    for j in range(D_src.shape[1]):
        if D_src[:, j].sum() < min_pos or D_tgt[:, j].sum() < min_pos:
            continue
        if D_src[:, j].min() == D_src[:, j].max() and D_tgt[:, j].min() == D_tgt[:, j].max():
            continue
        keep.append(j); new_names.append(names[j])
    if not keep:
        return D_src, D_tgt, names
    return D_src[:, keep], D_tgt[:, keep], new_names


def mandoline_predict(model, src_val_df, tgt_unl_df, args, device):
    if mdl is None:
        print("[WARN] mandoline not installed/importable; returning NaN for Mandoline.")
        return float("nan")
    src_loader = make_loader(src_val_df, args, train=False, shuffle=False)
    tgt_loader = make_loader(tgt_unl_df, args, train=False, shuffle=False)
    src_probs, src_y, src_feats = extract_mandoline_features(model, src_loader, device)
    tgt_probs, _, tgt_feats = extract_mandoline_features(model, tgt_loader, device)
    src_pred = np.argmax(src_probs, axis=1)
    correct_src = (src_pred == src_y).astype(np.float64)[:, None]
    thr = fit_slice_thresholds(src_probs, src_feats)
    D_src, names = construct_slice_matrix(src_probs, src_feats, thr)
    D_tgt, _ = construct_slice_matrix(tgt_probs, tgt_feats, thr)
    D_src, D_tgt, names = drop_bad_slice_columns(D_src, D_tgt, names, min_pos=args.mandoline_min_pos)
    try:
        est = mdl.estimate_performance(D_src=D_src, D_tgt=D_tgt, edge_list=np.zeros((0, 2), dtype=int), empirical_mat_list_src=[correct_src])
        return float(np.clip(np.asarray(est.all_estimates[0].weighted).reshape(-1)[0], 0.0, 1.0))
    except Exception as e:
        print(f"[WARN] Mandoline failed: {e}; returning source val accuracy fallback.")
        return float(correct_src.mean())


def empirical_label_distribution(labels, n_classes=2):
    counts = np.bincount(labels.astype(int), minlength=n_classes).astype(np.float64)
    return counts / max(counts.sum(), 1e-12)


def binary_cot_error(target_probs, source_label_dist):
    if ot is None:
        print("[WARN] POT/ot not installed; returning NaN for COT.")
        return float("nan")
    p = np.asarray(target_probs, dtype=np.float64)
    q0, q1 = source_label_dist
    n = len(p)
    if n == 0: return 0.0
    deltas = p[:, 1] - p[:, 0]
    order = np.argsort(deltas)
    n1 = int(round(q1 * n)); n1 = max(0, min(n1, n)); n0 = n - n1
    assign0, assign1 = order[:n0], order[n0:]
    cost = 0.0
    if len(assign0): cost += np.sum(1.0 - p[assign0, 0])
    if len(assign1): cost += np.sum(1.0 - p[assign1, 1])
    return float(np.clip(cost / n, 0.0, 1.0))


def cot_predict(src_y, tgt_probs):
    dist = empirical_label_distribution(src_y, 2)
    err = binary_cot_error(tgt_probs, dist)
    return float(np.clip(1.0 - err, 0.0, 1.0)), err


def get_pseudo_labels(model, x):
    return model(x).argmax(dim=1)


def pseudo_train_reference_model(ref_model, base_model, unl_loader, device, pseudo_iters, lr):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(ref_model.parameters(), lr=lr, momentum=0.9, weight_decay=0.0)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, pseudo_iters))
    ref_model.train(); base_model.eval()
    loader_iter = iter(unl_loader)
    for _ in range(max(1, int(pseudo_iters))):
        try:
            x, _, _ = next(loader_iter)
        except StopIteration:
            loader_iter = iter(unl_loader); x, _, _ = next(loader_iter)
        x = x.to(device, non_blocking=True)
        with torch.no_grad(): pseudo = get_pseudo_labels(base_model, x)
        logits = ref_model(x)
        loss = criterion(logits, pseudo)
        optimizer.zero_grad(set_to_none=True)
        loss.backward(); optimizer.step(); scheduler.step()
    return ref_model


def flatten_params(model):
    return torch.cat([p.detach().reshape(-1).cpu() for p in model.parameters()])


def projnorm_score(model, tgt_unl_df, args, device, seed):
    set_seed(seed)
    tgt_loader = make_loader(tgt_unl_df, args, train=False, shuffle=True)
    ref = clone_model_from(model, args.backbone, 2, not args.no_pretrained, device)
    ref = pseudo_train_reference_model(ref, model, tgt_loader, device, args.projnorm_pseudo_iters, args.projnorm_pseudo_lr)
    score = float(torch.norm(flatten_params(ref) - flatten_params(model), p=2).item())
    del ref
    if device.type == "cuda": torch.cuda.empty_cache()
    return score


def uniform_cross_entropy_from_loader(model, loader, device, num_classes=2, max_batches=5):
    losses = []
    model.eval()
    with torch.no_grad():
        for bi, (x, _, _) in enumerate(loader):
            if bi >= max_batches: break
            x = x.to(device, non_blocking=True)
            logits = model(x)
            targets = torch.ones((logits.shape[0], num_classes), device=device) / num_classes
            loss = -(targets * torch.log_softmax(logits, dim=1)).sum(dim=1).mean()
            losses.append(float(loss.item()))
    return float(np.mean(losses)) if losses else 0.0


def mano_sigma_normalize(logits, delta):
    if delta > 5:
        return torch.softmax(logits, dim=1)
    outputs = logits + 1.0 + (logits ** 2) / 2.0
    min_value = torch.min(outputs, dim=1, keepdim=True)[0].expand_as(outputs)
    return torch.nn.functional.normalize(outputs - min_value, dim=1, p=1)


@torch.no_grad()
def mano_score(model, tgt_unl_df, args, device):
    loader = make_loader(tgt_unl_df, args, train=False, shuffle=False)
    delta = uniform_cross_entropy_from_loader(model, loader, device, 2)
    scores = []
    model.eval()
    for x, _, _ in loader:
        x = x.to(device, non_blocking=True)
        outputs = mano_sigma_normalize(model(x), delta)
        score = torch.norm(outputs, p=args.mano_norm_type) / ((outputs.shape[0] * outputs.shape[1]) ** (1.0 / args.mano_norm_type))
        scores.append(float(score.item()))
    return float(np.mean(scores)) if scores else 0.0


# ============================================================
# Main LODO runner
# ============================================================
def run_lodo(args):
    device = pick_device(args.device)
    args.device_obj = device
    patch_mandoline_runtime()
    ensure_dir(args.output_dir)

    df, domains, domain_col, group_col = load_domain_dataframe(args)
    df[domain_col] = df[domain_col].astype(str)
    domains = [str(d) for d in domains]
    print("Dataset:", args.dataset_name)
    print("Mode:", args.dataset_mode)
    print("Backbone:", args.backbone)
    print("Domains:", domains)
    print("Device:", device)
    print("Rows:", len(df))
    print(df.groupby([domain_col, "label"]).size())

    detailed_rows = []
    long_rows = []

    for heldout in domains:
        source_domains = [d for d in domains if d != heldout]
        source_pool = df[df[domain_col].isin(source_domains)].reset_index(drop=True)
        target_pool = df[df[domain_col] == heldout].reset_index(drop=True)

        for seed in args.seeds:
            args.current_seed = int(seed)
            set_seed(seed)
            print(f"\n================ {args.dataset_name} | {args.backbone} | heldout={heldout} | seed={seed} ================")
            src_train_df, src_val_df, tgt_unl_df, tgt_test_df = split_source_target(source_pool, target_pool, seed, group_col)
            print(f"Source train={len(src_train_df)} | Source val={len(src_val_df)} | Target unl={len(tgt_unl_df)} | Target test={len(tgt_test_df)}")

            model = train_model(src_train_df, src_val_df, args, device).to(device)
            src_val_loader = make_loader(src_val_df, args, train=False, shuffle=False)
            tgt_unl_loader = make_loader(tgt_unl_df, args, train=False, shuffle=False)
            tgt_test_loader = make_loader(tgt_test_df, args, train=False, shuffle=False)

            _, src_probs, src_y = collect_logits_probs(model, src_val_loader, device)
            _, tgt_unl_probs, _ = collect_logits_probs(model, tgt_unl_loader, device)
            _, tgt_test_probs, tgt_test_y = collect_logits_probs(model, tgt_test_loader, device)

            # ------------------------------------------------------------------
            # Fixed fold-level quantities. These MUST be identical across methods.
            # ------------------------------------------------------------------
            src_acc = float((np.argmax(src_probs, axis=1) == src_y).mean())
            tgt_acc = float((np.argmax(tgt_test_probs, axis=1) == tgt_test_y).mean())
            source_error = float(1.0 - src_acc)
            true_target_error = float(1.0 - tgt_acc)
            naive_error = float(abs(src_acc - tgt_acc))
            # Avoid division by zero when source and target happen to match exactly.
            naive_error_safe = naive_error if naive_error > 1e-12 else np.nan

            domain_pair = f"source={'+'.join(source_domains)}->target={heldout}"
            fold_id = f"{args.dataset_name}|{args.backbone}|seed={int(seed)}|heldout={heldout}"

            # ATC
            atc_thr, _ = fit_atc_threshold(src_probs, src_y)
            atc_pred = atc_predict(tgt_unl_probs, atc_thr)

            # DoC
            src_acc_doc, ac_src = average_confidence_correctness(src_probs, src_y)
            ac_tgt = average_confidence_unlabeled(tgt_unl_probs)
            doc_pred = doc_predict(src_acc_doc, ac_src, ac_tgt)

            # Mandoline
            mand_pred = mandoline_predict(model, src_val_df, tgt_unl_df, args, device)

            # COT
            cot_pred, cot_err = cot_predict(src_y, tgt_unl_probs)

            # ProjNorm / MaNo
            pn_score = projnorm_score(model, tgt_unl_df, args, device, seed=int(seed) + 5000)
            mn_score = mano_score(model, tgt_unl_df, args, device)

            detailed = {
                "dataset": args.dataset_name,
                "dataset_mode": args.dataset_mode,
                "backbone": args.backbone,
                "seed": int(seed),
                "heldout_domain": heldout,
                "fold_id": fold_id,
                "domain_pair": domain_pair,
                "source_domains": "+".join(source_domains),
                "source_val_acc": src_acc,
                "source_error": source_error,
                "target_test_acc": tgt_acc,
                "true_target_error": true_target_error,
                "mae_naive": naive_error,
                "atc_pred_target_acc": atc_pred,
                "atc_pred_target_error": float(1.0 - atc_pred),
                "atc_abs_error": abs(atc_pred - tgt_acc),
                "atc_normalized_error": abs(atc_pred - tgt_acc) / naive_error_safe,
                "doc_pred_target_acc": doc_pred,
                "doc_pred_target_error": float(1.0 - doc_pred),
                "doc_abs_error": abs(doc_pred - tgt_acc),
                "doc_normalized_error": abs(doc_pred - tgt_acc) / naive_error_safe,
                "mandoline_pred_target_acc": mand_pred,
                "mandoline_pred_target_error": float(1.0 - mand_pred) if np.isfinite(mand_pred) else np.nan,
                "mandoline_abs_error": abs(mand_pred - tgt_acc) if np.isfinite(mand_pred) else np.nan,
                "mandoline_normalized_error": (abs(mand_pred - tgt_acc) / naive_error_safe) if np.isfinite(mand_pred) else np.nan,
                "cot_pred_target_acc": cot_pred,
                "cot_pred_target_error": float(1.0 - cot_pred) if np.isfinite(cot_pred) else np.nan,
                "cot_abs_error": abs(cot_pred - tgt_acc) if np.isfinite(cot_pred) else np.nan,
                "cot_normalized_error": (abs(cot_pred - tgt_acc) / naive_error_safe) if np.isfinite(cot_pred) else np.nan,
                "projnorm_score": pn_score,
                "mano_score": mn_score,
                "n_source_train": len(src_train_df),
                "n_source_val": len(src_val_df),
                "n_target_unlabeled": len(tgt_unl_df),
                "n_target_test": len(tgt_test_df),
            }
            detailed_rows.append(detailed)

            for method, pred in [("ATC", atc_pred), ("DoC", doc_pred), ("Mandoline", mand_pred), ("COT", cot_pred)]:
                pred_error = float(1.0 - pred) if np.isfinite(pred) else np.nan
                mae_prediction = float(abs(pred - tgt_acc)) if np.isfinite(pred) else np.nan
                long_rows.append({
                    "dataset": args.dataset_name,
                    "fold_id": fold_id,
                    "heldout_domain": heldout,
                    "source_domains": "+".join(source_domains),
                    "domain_pair": domain_pair,
                    "method": method,
                    "backbone": args.backbone,
                    "seed": int(seed),
                    "source_val_acc": src_acc,
                    "source_error": source_error,
                    "true_acc": tgt_acc,
                    "true_error": true_target_error,
                    "pred_acc": pred,
                    "pred_error": pred_error,
                    "score": np.nan,
                    "mae_naive": naive_error,
                    "mae_prediction": mae_prediction,
                    "normalized_error": mae_prediction / naive_error_safe if np.isfinite(mae_prediction) else np.nan,
                })
            # Score-based methods do not output calibrated target accuracy.
            # They are stored with the same fixed fold-level true_error so that rank/correlation
            # against true target error is computed on the same folds.
            long_rows.append({
                "dataset": args.dataset_name,
                "fold_id": fold_id,
                "heldout_domain": heldout,
                "source_domains": "+".join(source_domains),
                "domain_pair": domain_pair,
                "method": "ProjNorm",
                "backbone": args.backbone,
                "seed": int(seed),
                "source_val_acc": src_acc,
                "source_error": source_error,
                "true_acc": tgt_acc,
                "true_error": true_target_error,
                "pred_acc": np.nan,
                "pred_error": np.nan,
                "score": pn_score,
                "mae_naive": naive_error,
                "mae_prediction": np.nan,
                "normalized_error": np.nan,
            })
            long_rows.append({
                "dataset": args.dataset_name,
                "fold_id": fold_id,
                "heldout_domain": heldout,
                "source_domains": "+".join(source_domains),
                "domain_pair": domain_pair,
                "method": "MaNo",
                "backbone": args.backbone,
                "seed": int(seed),
                "source_val_acc": src_acc,
                "source_error": source_error,
                "true_acc": tgt_acc,
                "true_error": true_target_error,
                "pred_acc": np.nan,
                "pred_error": np.nan,
                "score": mn_score,
                "mae_naive": naive_error,
                "mae_prediction": np.nan,
                "normalized_error": np.nan,
            })

            print(f"True target acc={tgt_acc:.4f} | ATC={atc_pred:.4f} | DoC={doc_pred:.4f} | Mandoline={mand_pred:.4f} | COT={cot_pred:.4f} | ProjNorm={pn_score:.4f} | MaNo={mn_score:.6f}")

    detailed_df = pd.DataFrame(detailed_rows)
    long_df = pd.DataFrame(long_rows)

    # ------------------------------------------------------------------
    # Sanity check required by the supervisor:
    # for each fold_id, true target values must be identical across methods.
    # ------------------------------------------------------------------
    invariant = long_df.groupby("fold_id")[["true_acc", "true_error", "source_val_acc", "mae_naive"]].nunique(dropna=False)
    bad = invariant[(invariant > 1).any(axis=1)]
    if len(bad) > 0:
        print("\n[ERROR] Fold-level true/source values changed across methods. This should never happen.")
        print(bad)
        raise RuntimeError("True target/source values are not invariant across methods. Check result construction.")
    print("\n[OK] Fold-level source_val_acc, true_acc, true_error, and mae_naive are identical across methods.")

    # Compact summary for accuracy estimators. For score-based methods, use correlation against true_error.
    summary_rows = []
    for method in ["ATC", "DoC", "Mandoline", "COT"]:
        sub = long_df[long_df["method"] == method].copy()
        summary_rows.append({
            "method": method,
            "n": int(len(sub)),
            "mean_mae_prediction": float(sub["mae_prediction"].mean()),
            "std_mae_prediction": float(sub["mae_prediction"].std()),
            "mean_mae_naive": float(sub["mae_naive"].mean()),
            "mean_normalized_error": float(sub["normalized_error"].mean()),
            "std_normalized_error": float(sub["normalized_error"].std()),
        })
    for method in ["ProjNorm", "MaNo"]:
        sub = long_df[long_df["method"] == method].copy()
        tv = sub["true_error"].to_numpy(dtype=float)
        sc = sub["score"].to_numpy(dtype=float)
        if len(sub) > 1 and np.nanstd(tv) > 1e-12 and np.nanstd(sc) > 1e-12:
            pear = float(pearsonr(tv, sc)[0])
            spear = float(spearmanr(tv, sc)[0])
        else:
            pear = 0.0
            spear = 0.0
        summary_rows.append({
            "method": method,
            "n": int(len(sub)),
            "mean_mae_prediction": np.nan,
            "std_mae_prediction": np.nan,
            "mean_mae_naive": float(sub["mae_naive"].mean()),
            "mean_normalized_error": np.nan,
            "std_normalized_error": np.nan,
            "pearson_score_vs_true_error": pear,
            "spearman_score_vs_true_error": spear,
        })
    summary_df = pd.DataFrame(summary_rows)

    prefix = f"{args.dataset_name}_{args.backbone}"
    detailed_csv = os.path.join(args.output_dir, f"{prefix}_detailed_results.csv")
    long_csv = os.path.join(args.output_dir, f"{prefix}_lodo_results_long.csv")
    summary_csv = os.path.join(args.output_dir, f"{prefix}_summary.csv")
    invariant_csv = os.path.join(args.output_dir, f"{prefix}_fold_invariance_check.csv")
    json_path = os.path.join(args.output_dir, f"{prefix}_results.json")

    detailed_df.to_csv(detailed_csv, index=False)
    long_df.to_csv(long_csv, index=False)
    summary_df.to_csv(summary_csv, index=False)
    invariant.to_csv(invariant_csv)
    with open(json_path, "w") as f:
        json.dump({"config": vars(args), "results": detailed_rows, "summary": summary_rows}, f, indent=2, default=str)

    print("\n=== Summary ===")
    print(summary_df)

    print("\nSaved:")
    print("  ", detailed_csv)
    print("  ", long_csv)
    print("  ", summary_csv)
    print("  ", invariant_csv)
    print("  ", json_path)


# ============================================================
# CLI
# ============================================================
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_name", type=str, required=True, help="Name used in output, e.g. RETOUCH, MNM2, CheXpert, Camelyon17")
    ap.add_argument("--dataset_mode", type=str, required=True,
                    choices=["image_folder", "chexpert", "manifest_images", "manifest_mnm2", "camelyon17"])
    ap.add_argument("--root_dir", type=str, default="", help="Dataset root for image_folder or camelyon17")
    ap.add_argument("--manifest_csv", type=str, default="", help="CSV for manifest_images or manifest_mnm2")
    ap.add_argument("--metadata_csv", type=str, default="metadata.csv", help="metadata CSV for camelyon17")
    ap.add_argument("--domains", nargs="+", default=None, help="Domain names. If omitted for manifest modes, inferred from CSV.")

    # CheXpert direct metadata mode. No separate manifest required.
    ap.add_argument("--chexpert_train_csv", type=str, default="train.csv",
                    help="CheXpert train CSV path. Relative paths are resolved under --root_dir.")
    ap.add_argument("--chexpert_valid_csv", type=str, default="",
                    help="Optional CheXpert valid CSV path to append. Usually leave empty for LODO.")
    ap.add_argument("--chexpert_path_col", type=str, default="Path")
    ap.add_argument("--chexpert_frontal_col", type=str, default="Frontal/Lateral")
    ap.add_argument("--chexpert_view_col", type=str, default="AP/PA")
    ap.add_argument("--chexpert_label_col", type=str, default="Pleural Effusion")
    ap.add_argument("--chexpert_uncertain_as", type=float, default=0.0,
                    help="How to map uncertain labels (-1). Default 0 follows the previous binary setup.")
    ap.add_argument("--chexpert_domains", nargs="+", default=["AP", "PA"],
                    help="Default CheXpert domains for AP/PA LODO.")
    ap.add_argument("--chexpert_max_samples_per_domain", type=int, default=0,
                    help="Optional cap per AP/PA domain for quick backbone sweeps. 0 uses all rows.")
    ap.add_argument("--chexpert_sample_seed", type=int, default=123)

    # manifest_images column mapping, useful for CheXpert manifests
    ap.add_argument("--path_col", type=str, default="path")
    ap.add_argument("--label_col", type=str, default="label")
    ap.add_argument("--domain_col", type=str, default="domain")
    ap.add_argument("--case_col", type=str, default="case_id")

    ap.add_argument("--backbone", type=str, default="resnet18", choices=["resnet18", "resnet50", "densenet121"])
    ap.add_argument("--no_pretrained", action="store_true", help="Use random initialization instead of ImageNet weights")
    ap.add_argument("--seeds", nargs="+", type=int, default=[7, 11, 21, 42, 84])
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--early_stopping_patience", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--eval_batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])

    ap.add_argument("--mandoline_min_pos", type=int, default=5)
    ap.add_argument("--projnorm_pseudo_iters", type=int, default=200)
    ap.add_argument("--projnorm_pseudo_lr", type=float, default=1e-3)
    ap.add_argument("--mano_norm_type", type=int, default=4)
    ap.add_argument("--output_dir", type=str, default="./unified_lodo_outputs")
    return ap.parse_args()


if __name__ == "__main__":
    run_lodo(parse_args())
