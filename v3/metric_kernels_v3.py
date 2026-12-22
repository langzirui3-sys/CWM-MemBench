"""Metric kernels for MemBench v3 with v1/v2 mathematical parity and clean NumPy/PIL fallback."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

try:
    import cv2  # type: ignore
except ImportError:
    cv2 = None

EXPOSURE_WEIGHTS = np.asarray((0.2126, 0.7152, 0.0722), dtype=np.float64)


def resize_rgb(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """Resize uint8 RGB [H, W, 3] to (height, width) cleanly."""
    if image.shape[0] == height and image.shape[1] == width:
        return image
    if cv2 is not None:
        interp = cv2.INTER_AREA if (width <= image.shape[1] and height <= image.shape[0]) else cv2.INTER_LINEAR
        return cv2.resize(image, (width, height), interpolation=interp)
    pil = Image.fromarray(image)
    resample = Image.Resampling.BOX if (width <= image.shape[1] and height <= image.shape[0]) else Image.Resampling.BILINEAR
    return np.asarray(pil.resize((width, height), resample=resample), dtype=np.uint8)


def resize_mask(mask: np.ndarray, width: int, height: int) -> np.ndarray:
    """Resize boolean mask [H, W] to (height, width) with nearest-neighbor."""
    mask_bool = mask.astype(bool)
    if mask_bool.shape == (height, width):
        return mask_bool
    if cv2 is not None:
        return cv2.resize(mask_bool.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST).astype(bool)
    pil = Image.fromarray(mask_bool.astype(np.uint8) * 255)
    return np.asarray(pil.resize((width, height), resample=Image.Resampling.NEAREST)) > 127


def check_aspect_ratio(sub_size: tuple[int, int], canonical_size: tuple[int, int], max_rel_diff: float = 0.05) -> None:
    """Ensure submission resolution matches canonical aspect ratio within tolerance."""
    sw, sh = sub_size
    cw, ch = canonical_size
    if sw <= 0 or sh <= 0 or cw <= 0 or ch <= 0:
        raise ValueError(f"Invalid resolution: sub={sub_size}, canonical={canonical_size}")
    r_sub = sw / sh
    r_can = cw / ch
    if abs(r_sub - r_can) / r_can > max_rel_diff:
        raise ValueError(
            f"Submission aspect ratio {sw}x{sh} ({r_sub:.3f}) deviates >{max_rel_diff:.0%} "
            f"from canonical {cw}x{ch} ({r_can:.3f})"
        )


def bounds(mask: np.ndarray, margin: float = 0.0) -> tuple[slice, slice]:
    ys, xs = np.nonzero(mask)
    if not xs.size:
        raise ValueError("Empty geometry ROI")
    mx = math.ceil((xs.max() + 1 - xs.min()) * margin)
    my = math.ceil((ys.max() + 1 - ys.min()) * margin)
    return (
        slice(max(0, int(ys.min()) - my), min(mask.shape[0], int(ys.max()) + 1 + my)),
        slice(max(0, int(xs.min()) - mx), min(mask.shape[1], int(xs.max()) + 1 + mx)),
    )


def roi(image: np.ndarray, mask: np.ndarray, margin: float = 0.15) -> tuple[np.ndarray, np.ndarray]:
    box = bounds(mask, margin)
    return image[box], mask[box]


def _gaussian_blur_2d(arr: np.ndarray, ksize: int = 11, sigma: float = 1.5) -> np.ndarray:
    if cv2 is not None:
        return cv2.GaussianBlur(arr, (ksize, ksize), sigma, borderType=cv2.BORDER_CONSTANT)
    radius = ksize // 2
    ax = np.arange(-radius, radius + 1, dtype=np.float32)
    kern = np.exp(-0.5 * (ax / sigma) ** 2)
    kern /= kern.sum()

    def conv1d_axis(x: np.ndarray, axis: int) -> np.ndarray:
        pad = [(0, 0)] * x.ndim
        pad[axis] = (radius, radius)
        xp = np.pad(x, pad, mode="constant", constant_values=0.0)
        out = np.zeros_like(x, dtype=np.float32)
        for i, w in enumerate(kern):
            sl = [slice(None)] * x.ndim
            sl[axis] = slice(i, i + x.shape[axis])
            out += w * xp[tuple(sl)]
        return out

    return conv1d_axis(conv1d_axis(arr.astype(np.float32), 0), 1)


def masked_metrics(first: np.ndarray, returned: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    """Exact v1/v2 masked MAE, MSE, PSNR, and Gaussian-weighted local SSIM."""
    m = mask.astype(bool)
    x = first.astype(np.float32) / 255.0
    y = returned.astype(np.float32) / 255.0
    diff = (x - y)[m]
    mse = float((diff**2).mean())
    mae = float(np.abs(diff).mean())
    box = bounds(m, 0.1)
    xb, yb, weight = x[box], y[box], m[box].astype(np.float32)
    divisor = np.maximum(_gaussian_blur_2d(weight), 1e-8)[..., None]

    def local(v: np.ndarray) -> np.ndarray:
        return _gaussian_blur_2d(v * weight[..., None]) / divisor

    mx, my = local(xb), local(yb)
    vx = np.maximum(0.0, local(xb * xb) - mx**2)
    vy = np.maximum(0.0, local(yb * yb) - my**2)
    cov = local(xb * yb) - mx * my
    ssim = (2 * mx * my + 0.01**2) * (2 * cov + 0.03**2) / (
        (mx**2 + my**2 + 0.01**2) * (vx + vy + 0.03**2)
    )
    return {
        "masked_mae": mae,
        "masked_mse": mse,
        "psnr_db": float(-10.0 * np.log10(max(mse, 1e-12))),
        "local_ssim": float(ssim[weight > 0].mean()),
    }


def histogram_intersection(first_pixels: np.ndarray, second_pixels: np.ndarray) -> float:
    """Exact 16-bin per-channel RGB histogram intersection."""
    scores = []
    for channel in range(3):
        x = np.bincount(first_pixels[:, channel] // 16, minlength=16)
        y = np.bincount(second_pixels[:, channel] // 16, minlength=16)
        scores.append(np.minimum(x / max(x.sum(), 1), y / max(y.sum(), 1)).sum())
    return float(np.mean(scores))


def exact_ap(change: np.ndarray, amplitude: np.ndarray, eligible: np.ndarray) -> float:
    """Exact Average Precision over eligible pixels (identical to v1/v2)."""
    truth = change[eligible].astype(bool)
    scores = amplitude[eligible]
    if not truth.any():
        raise ValueError("exact_ap requires at least one positive pixel")
    order = np.argsort(-scores, kind="stable")
    truth, scores = truth[order], scores[order]
    groups = np.r_[np.flatnonzero(scores[:-1] != scores[1:]), len(truth) - 1]
    positives = truth.cumsum()[groups]
    return float(np.sum(np.diff(np.r_[0, positives]) * positives / (groups + 1)) / truth.sum())


def crop_norm(image: np.ndarray, norm_bounds: list[float] | tuple[float, ...]) -> np.ndarray:
    h, w = image.shape[:2]
    left, top, right, bottom = norm_bounds
    return image[round(top * h) : round(bottom * h), round(left * w) : round(right * w)]


def stats(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "mean": None, "p95": None, "max": None}
    return {
        "count": len(values),
        "mean": float(np.mean(values)),
        "p95": float(np.percentile(values, 95)),
        "max": float(np.max(values)),
    }


def luma_stats(frame: np.ndarray) -> dict[str, float]:
    """Rec.709 weighted luma distribution & overexposure fraction (Y >= 250)."""
    y = frame.astype(np.float64) @ EXPOSURE_WEIGHTS
    return {
        "mean": float(y.mean()),
        "p99": float(np.quantile(y, 0.99)),
        "clipped_fraction": float((y >= 250.0).mean()),
        "dark_fraction": float((y < 40.0).mean()),
    }


def structural_edge_map(image: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    """Vertical/structural edge map and L2 distance transform (cv2 primary, pure-NumPy fallback)."""
    if cv2 is not None:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        smooth = cv2.GaussianBlur(gray, (3, 3), 0.85)
        edges = cv2.Canny(smooth, 45, 105, L2gradient=True) > 0
        gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
        vertical = edges & (np.abs(gx) >= 1.5 * np.abs(gy))
        dist = cv2.distanceTransform(1 - vertical.astype("u1"), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) if vertical.any() else None
        return vertical, dist

    # Pure-NumPy fallback for local CPU unit tests without OpenCV
    gray = (image.astype(np.float32) @ EXPOSURE_WEIGHTS.astype(np.float32))
    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, 1:-1] = (gray[:, 2:] - gray[:, :-2]) * 0.5
    gy[1:-1, :] = (gray[2:, :] - gray[:-2, :]) * 0.5
    mag = np.hypot(gx, gy)
    vertical = (mag >= 25.0) & (np.abs(gx) >= 1.5 * np.abs(gy))
    if not vertical.any():
        return vertical, None
    ys, xs = np.nonzero(vertical)
    h, w = vertical.shape
    yy, xx = np.indices((h, w), dtype=np.float32)
    # Chunked exact Euclidean distance for moderate ROI sizes
    dist = np.full((h, w), np.inf, dtype=np.float32)
    pts = np.stack([ys, xs], axis=1).astype(np.float32)
    for start in range(0, len(pts), 512):
        p = pts[start : start + 512]
        d2 = (yy[..., None] - p[None, None, :, 0]) ** 2 + (xx[..., None] - p[None, None, :, 1]) ** 2
        dist = np.minimum(dist, np.sqrt(d2.min(axis=-1)))
    return vertical, dist


def edge_difference(a: np.ndarray, b: np.ndarray) -> tuple[float, float | None]:
    va, da = structural_edge_map(a)
    vb, db = structural_edge_map(b)
    dist = float((da[vb].mean() + db[va].mean()) / 2.0) if (da is not None and db is not None) else None
    rgb_l1 = float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean() / 255.0)
    return rgb_l1, dist


def nearby_background(
    old: np.ndarray,
    new: np.ndarray,
    scales: tuple[float, ...] = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.35, 0.3, 0.25, 0.2),
) -> tuple[np.ndarray, list[int], float]:
    """Find nearest uncontaminated background control patch with the same silhouette."""
    old_b = old.astype(bool)
    new_b = new.astype(bool)
    y, x = bounds(old_b)
    silhouette = old_b[y, x]
    union = (old_b | new_b).astype(np.uint8)
    if cv2 is not None:
        blocked = cv2.dilate(union, np.ones((9, 9), np.uint8)) > 0
    else:
        # 9x9 box dilation in pure NumPy
        pad = np.pad(union, 4, mode="constant")
        h, w = union.shape
        acc = np.zeros((h, w), dtype=np.int32)
        for dy in range(9):
            for dx in range(9):
                acc += pad[dy : dy + h, dx : dx + w]
        blocked = acc > 0

    h0, w0 = silhouette.shape
    h, w = old_b.shape
    for scale in scales:
        width, height = max(1, round(w0 * scale)), max(1, round(h0 * scale))
        if width > w or height > h:
            continue
        shape = resize_mask(silhouette, width, height)
        if cv2 is not None:
            overlap = cv2.matchTemplate(blocked.astype(np.float32), shape.astype(np.float32), cv2.TM_CCORR)
            rows, cols = np.nonzero(overlap < 0.5)
        else:
            # Integral-image fast candidate check on bounding rectangle of silhouette
            sat = np.pad(blocked.astype(np.int32), ((1, 0), (1, 0)), mode="constant").cumsum(0).cumsum(1)
            box_sum = sat[height:, width:] - sat[:-height, width:] - sat[height:, :-width] + sat[:-height, :-width]
            rows, cols = np.nonzero(box_sum == 0)
        if not len(rows):
            continue
        best = int(
            np.argmin((rows - y.start + (height - h0) / 2.0) ** 2 + (cols - x.start + (width - w0) / 2.0) ** 2)
        )
        v, u = int(rows[best]), int(cols[best])
        control = np.zeros_like(old_b)
        control[v : v + height, u : u + width] = shape
        if (control & blocked).any():
            continue
        return control, [int(u - x.start), int(v - y.start)], float(scale)
    raise ValueError("No uncontaminated background control at the available scales")


class PerceptualScorer:
    """Optional LPIPS (AlexNet v0.1) + DINOv2-small scorer; gracefully no-ops if weights absent."""

    def __init__(self, weights_dir: Path | None = None, device: str = "cpu") -> None:
        self.device = device
        self.alex = None
        self.linear: list[Any] = []
        self.dino = None
        if weights_dir is None or not Path(weights_dir).is_dir():
            return
        try:
            import torch
            import torch.nn.functional as F  # noqa: F401
        except ImportError:
            return

        weights = Path(weights_dir)
        backbone = weights / "alexnet-owt-7be5be79.pth"
        if not backbone.is_file():
            backbone = weights / "alexnet-official-conv-only.pth"
        calibration = weights / "lpips-v0.1-alex.pth"
        if backbone.is_file() and calibration.is_file():
            from torchvision.models import alexnet

            self.alex = alexnet(weights=None).features.eval()
            state = torch.load(backbone, map_location="cpu", weights_only=True, mmap=True)
            self.alex.load_state_dict({k.removeprefix("features."): v for k, v in state.items() if k.startswith("features.")})
            self.alex = self.alex.to(device)
            linear = torch.load(calibration, map_location="cpu", weights_only=True)
            self.linear = [linear[f"lin{n}.model.1.weight"].to(device) for n in range(5)]

        dino_path = weights / "dinov2-small"
        if (dino_path / "model.safetensors").is_file():
            from transformers import Dinov2Model

            self.dino = Dinov2Model.from_pretrained(dino_path, local_files_only=True).to(device).eval()

    def _tensor_rois(self, regions: list[tuple[np.ndarray, np.ndarray]], size: int, mask_background: bool):
        import torch

        images, masks = [], []
        for image, mask in regions:
            im = resize_rgb(image, size, size).copy()
            m = resize_mask(mask, size, size)
            if mask_background:
                im[~m] = 128
            images.append(im)
            masks.append(m)
        x = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).to(self.device, torch.float32) / 255.0
        return x, torch.from_numpy(np.stack(masks)).to(self.device, torch.float32).unsqueeze(1)

    def lpips(self, first: list[tuple[np.ndarray, np.ndarray]], second: list[tuple[np.ndarray, np.ndarray]], mask_background: bool = False) -> list[float] | None:
        if self.alex is None:
            return None
        import torch
        import torch.nn.functional as F

        rows: list[float] = []
        shift = torch.tensor([-0.030, -0.088, -0.188], device=self.device)[None, :, None, None]
        scale = torch.tensor([0.458, 0.448, 0.450], device=self.device)[None, :, None, None]
        with torch.inference_mode():
            for i in range(0, len(first), 8):
                a, _ = self._tensor_rois(first[i : i + 8], 160, mask_background)
                b, _ = self._tensor_rois(second[i : i + 8], 160, mask_background)
                n = len(a)
                batch = (torch.cat((a, b)) * 2.0 - 1.0 - shift) / scale
                distance = 0
                layer = 0
                for idx, transform in enumerate(self.alex):
                    batch = transform(batch)
                    if idx in (1, 4, 7, 9, 11):
                        normed = batch / (batch.square().sum(dim=1, keepdim=True).sqrt() + 1e-10)
                        distance = distance + F.conv2d((normed[:n] - normed[n:]).square(), self.linear[layer]).mean((1, 2, 3))
                        layer += 1
                rows.extend(distance.cpu().tolist())
        return rows

    def patch_cosine(self, first: list[tuple[np.ndarray, np.ndarray]], second: list[tuple[np.ndarray, np.ndarray]], mask_background: bool = False) -> list[float] | None:
        if self.dino is None:
            return None
        import torch
        import torch.nn.functional as F

        rows: list[float] = []
        mean_t = torch.tensor([0.485, 0.456, 0.406], device=self.device)[None, :, None, None]
        std_t = torch.tensor([0.229, 0.224, 0.225], device=self.device)[None, :, None, None]
        with torch.inference_mode():
            for i in range(0, len(first), 8):
                a, ma = self._tensor_rois(first[i : i + 8], 224, mask_background)
                b, mb = self._tensor_rois(second[i : i + 8], 224, mask_background)
                feats = self.dino(pixel_values=(torch.cat((a, b)) - mean_t) / std_t).last_hidden_state[:, 1:]
                n = len(a)
                cos = F.cosine_similarity(feats[:n], feats[n:], dim=-1)
                weight = F.avg_pool2d(torch.minimum(ma, mb), kernel_size=14).flatten(1)
                rows.extend(((cos * weight).sum(1) / weight.sum(1).clamp_min(1e-8)).cpu().tolist())
        return rows
