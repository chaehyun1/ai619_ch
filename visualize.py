"""Visualization utilities for segmentation results."""

import os
from typing import List, Optional, Union

import matplotlib.pyplot as plt
import numpy as np


def _error_map(pred: np.ndarray, gt: np.ndarray, bg: np.ndarray) -> np.ndarray:
    """Create an RGB error overlay on a grayscale background.

    Green = TP, Red = FP, Blue = FN.
    """
    bg_norm = (bg - bg.min()) / (bg.max() - bg.min() + 1e-8)
    rgb = np.stack([bg_norm] * 3, axis=-1).astype(np.float32)

    tp = pred & gt
    fp = pred & ~gt
    fn = ~pred & gt

    alpha = 0.6
    rgb[tp] = rgb[tp] * (1 - alpha) + np.array([0, 1, 0]) * alpha
    rgb[fp] = rgb[fp] * (1 - alpha) + np.array([1, 0, 0]) * alpha
    rgb[fn] = rgb[fn] * (1 - alpha) + np.array([0, 0, 1]) * alpha

    return np.clip(rgb, 0, 1)


def visualize_3d(
    mask_path: str,
    output_path: str,
    class_names: Optional[List[str]] = None,
    slice_idx: Optional[int] = None,
    image_path: Optional[Union[str, List[str]]] = None,
    gt_path: Optional[str] = None,
) -> None:
    """Visualize a central axial slice of a 3D segmentation mask."""
    import nibabel as nib

    nii = nib.load(mask_path)
    pred_data = np.asarray(nii.dataobj)

    orig_data = None
    if image_path:
        if isinstance(image_path, (list, tuple)):
            display_idx = min(3, len(image_path) - 1)
            orig_nii = nib.load(image_path[display_idx])
            orig_data = np.asarray(orig_nii.dataobj, dtype=np.float32)
        else:
            orig_nii = nib.load(image_path)
            orig_data = np.asarray(orig_nii.dataobj, dtype=np.float32)
            if orig_data.ndim == 4:
                ch = min(3, orig_data.shape[3] - 1)
                orig_data = orig_data[..., ch]

    gt_data_raw = None
    if gt_path and os.path.isfile(gt_path):
        gt_nii = nib.load(gt_path)
        gt_data_raw = np.asarray(gt_nii.dataobj, dtype=np.float32)

    depth = pred_data.shape[2]
    if slice_idx is None:
        slice_idx = depth // 2

    pred_slice = pred_data[:, :, slice_idx]
    num_labels = int(pred_slice.max())

    has_orig = orig_data is not None
    has_gt = gt_data_raw is not None

    label_colors = [[0, 0, 0], [0, 1, 0], [1, 0, 0], [0, 0, 1], [1, 1, 0]]

    def _label_to_rgb(label_slice: np.ndarray) -> np.ndarray:
        rgb = np.zeros((*label_slice.shape, 3))
        max_lbl = int(label_slice.max())
        for lbl in range(min(max_lbl + 1, len(label_colors))):
            mask = label_slice == lbl
            for c in range(3):
                rgb[:, :, c] += mask * label_colors[lbl][c]
        return np.clip(rgb, 0, 1)

    if has_gt:
        gt_slice_idx = min(slice_idx, gt_data_raw.shape[2] - 1)
        gt_slice = gt_data_raw[:, :, gt_slice_idx]
        ncols = 3 + (1 if has_orig else 0) + 1
    else:
        ncols = 1 + (1 if has_orig else 0) + 1

    fig, axes = plt.subplots(1, ncols, figsize=(6 * ncols, 6))
    if ncols == 1:
        axes = [axes]

    col = 0

    if has_orig:
        orig_slice = orig_data[:, :, min(slice_idx, orig_data.shape[2] - 1)]
        axes[col].imshow(orig_slice, cmap="gray")
        axes[col].set_title("Original")
        axes[col].axis("off")
        col += 1

    pred_rgb = _label_to_rgb(pred_slice)
    if has_orig:
        bg_norm = (orig_slice - orig_slice.min()) / (orig_slice.max() - orig_slice.min() + 1e-8)
        bg_rgb = np.stack([bg_norm] * 3, axis=-1).astype(np.float32)
        fg_mask = pred_slice > 0
        overlay = bg_rgb.copy()
        overlay[fg_mask] = bg_rgb[fg_mask] * 0.5 + pred_rgb[fg_mask] * 0.5
        axes[col].imshow(np.clip(overlay, 0, 1))
    else:
        axes[col].imshow(pred_rgb)
    axes[col].set_title("Pred Overlay")
    axes[col].axis("off")
    col += 1

    if has_gt:
        gt_rgb = _label_to_rgb(gt_slice)
        if has_orig:
            fg_mask_gt = gt_slice > 0
            overlay_gt = bg_rgb.copy()
            overlay_gt[fg_mask_gt] = bg_rgb[fg_mask_gt] * 0.5 + gt_rgb[fg_mask_gt] * 0.5
            axes[col].imshow(np.clip(overlay_gt, 0, 1))
        else:
            axes[col].imshow(gt_rgb)
        axes[col].set_title("GT Overlay")
        axes[col].axis("off")
        col += 1

    axes[col].imshow(pred_slice, cmap="nipy_spectral", interpolation="nearest")
    axes[col].set_title(f"Pred Label Map (slice {slice_idx})")
    axes[col].axis("off")
    col += 1

    if has_gt:
        pred_fg = pred_slice > 0
        gt_fg = gt_slice > 0
        if has_orig:
            err = _error_map(pred_fg, gt_fg, orig_slice)
        else:
            err = _error_map(pred_fg, gt_fg, np.zeros_like(pred_slice, dtype=np.float32))
        axes[col].imshow(err)
        axes[col].set_title("Pred vs GT\n(G=TP  R=FP  B=FN)")
        axes[col].axis("off")

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
