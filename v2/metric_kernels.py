"""Metric kernels from the accepted CWM evaluation protocols.

Origins: eval_canary.py (ROI, perceptual, background controls), 
experiments/solar_joint_fix/fusion_metrics.py (jitter and AP),
experiments/stage_m12_fancy_showcase/score.py (depth reprojection and MOR).
"""
import json
import math
from statistics import mean

import cv2
import numpy as np
import torch
import torch.nn.functional as F


def read(path):
    return json.loads(path.read_text())


def bounds(mask, margin=0.0):
    ys, xs = np.nonzero(mask)
    if not xs.size:
        raise ValueError("Empty geometry ROI")
    mx = math.ceil((xs.max() + 1 - xs.min()) * margin)
    my = math.ceil((ys.max() + 1 - ys.min()) * margin)
    return slice(max(0, ys.min() - my), min(mask.shape[0], ys.max() + 1 + my)), slice(
        max(0, xs.min() - mx), min(mask.shape[1], xs.max() + 1 + mx))

def roi(image, mask, margin=0.15):
    box = bounds(mask, margin)
    return image[box], mask[box]

def masked_metrics(first, returned, mask):
    x, y = first.astype(np.float32) / 255., returned.astype(np.float32) / 255.
    diff = (x - y)[mask]
    mse = float((diff**2).mean())
    box = bounds(mask, .1)
    x, y, weight = x[box], y[box], mask[box].astype(np.float32)
    gaussian = lambda v: cv2.GaussianBlur(v, (11, 11), 1.5, borderType=cv2.BORDER_CONSTANT)
    divisor = np.maximum(gaussian(weight), 1e-8)[..., None]

    def local(v):
        return gaussian(v * weight[..., None]) / divisor

    mx, my = local(x), local(y)
    vx, vy = np.maximum(0, local(x * x) - mx**2), np.maximum(0, local(y * y) - my**2)
    covariance = local(x * y) - mx * my
    ssim = ((2 * mx * my + .01**2) * (2 * covariance + .03**2) /
            ((mx**2 + my**2 + .01**2) * (vx + vy + .03**2)))
    return dict(masked_mae=float(np.abs(diff).mean()), masked_mse=mse,
                local_ssim=float(ssim[weight > 0].mean()))

def histogram_intersection(first, second):
    scores = []
    for channel in range(3):
        x = np.bincount(first[:, channel] // 16, minlength=16)
        y = np.bincount(second[:, channel] // 16, minlength=16)
        scores.append(np.minimum(x / x.sum(), y / y.sum()).sum())
    return float(np.mean(scores))

def tensor_rois(regions, size, device, mask_background=False):
    images, masks = [], []
    for image, mask in regions:
        im = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
        m = cv2.resize(mask.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST).astype(bool)
        if mask_background:
            im[~m] = 128
        images.append(im)
        masks.append(m)
    x = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).to(device, torch.float32) / 255.
    return x, torch.from_numpy(np.stack(masks)).to(device, torch.float32).unsqueeze(1)

class Perceptual:
    def __init__(self, weights, device):
        self.device = device
        self.alex = self.dino = None
        backbone, calibration = weights / "alexnet-owt-7be5be79.pth", weights / "lpips-v0.1-alex.pth"
        if not backbone.is_file():
            backbone = weights / "alexnet-official-conv-only.pth"
        if backbone.is_file() and calibration.is_file():
            from torchvision.models import alexnet
            self.alex = alexnet(weights=None).features.eval()
            state = torch.load(backbone, map_location="cpu", weights_only=True, mmap=True)
            self.alex.load_state_dict({k.removeprefix("features."): v for k, v in state.items()
                                       if k.startswith("features.")})
            self.alex = self.alex.to(device)
            linear = torch.load(calibration, map_location="cpu", weights_only=True)
            self.linear = [linear[f"lin{n}.model.1.weight"].to(device) for n in range(5)]
        dino_path = weights / "dinov2-small"
        if (dino_path / "model.safetensors").is_file():
            from transformers import Dinov2Model
            self.dino = Dinov2Model.from_pretrained(dino_path, local_files_only=True).to(device).eval()

    @torch.inference_mode()
    def lpips(self, first, second, mask_background=False):
        if self.alex is None:
            return None
        rows = []
        shift = torch.tensor([-.030, -.088, -.188], device=self.device)[None, :, None, None]
        scale = torch.tensor([.458, .448, .450], device=self.device)[None, :, None, None]
        for i in range(0, len(first), 8):
            a, _ = tensor_rois(first[i:i+8], 160, self.device, mask_background)
            b, _ = tensor_rois(second[i:i+8], 160, self.device, mask_background)
            n = len(a)
            batch = (torch.cat((a, b)) * 2 - 1 - shift) / scale
            distance = 0
            layer = 0
            for index, transform in enumerate(self.alex):
                batch = transform(batch)
                if index in (1, 4, 7, 9, 11):
                    normalized = batch / (batch.square().sum(dim=1, keepdim=True).sqrt() + 1e-10)
                    distance = distance + F.conv2d((normalized[:n] - normalized[n:]).square(),
                                                    self.linear[layer]).mean((1, 2, 3))
                    layer += 1
            rows.extend(distance.cpu().tolist())
        return rows

    @torch.inference_mode()
    def patch_cosine(self, first, second, mask_background=False):
        if self.dino is None:
            return None
        rows = []
        mean = torch.tensor([.485, .456, .406], device=self.device)[None, :, None, None]
        std = torch.tensor([.229, .224, .225], device=self.device)[None, :, None, None]
        for i in range(0, len(first), 8):
            a, ma = tensor_rois(first[i:i+8], 224, self.device, mask_background)
            b, mb = tensor_rois(second[i:i+8], 224, self.device, mask_background)
            features = self.dino(pixel_values=(torch.cat((a, b)) - mean) / std).last_hidden_state[:, 1:]
            n = len(a)
            cosine = F.cosine_similarity(features[:n], features[n:], dim=-1)
            weight = F.avg_pool2d(torch.minimum(ma, mb), kernel_size=14).flatten(1)
            assert cosine.shape == weight.shape and (weight.sum(1) > 0).all(), cosine.shape
            rows.extend(((cosine * weight).sum(1) / weight.sum(1)).cpu().tolist())
        return rows

def nearby_background(old, new, scales=(1.0, 0.9, 0.8, 0.7, 0.6, 0.5)):
    y, x = bounds(old)
    silhouette = old[y, x]
    blocked = cv2.dilate((old | new).astype(np.uint8), np.ones((9, 9), np.uint8))
    occupancy = blocked.astype(np.float32)
    h0, w0 = silhouette.shape
    for scale in scales:
        width, height = round(w0 * scale), round(h0 * scale)
        shape = cv2.resize(silhouette.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST)
        overlap = cv2.matchTemplate(occupancy, shape.astype(np.float32), cv2.TM_CCORR)
        rows, columns = np.nonzero(overlap < 0.5)
        if not len(rows):
            continue
        best = np.argmin((rows - y.start + (height - h0) / 2) ** 2 +
                         (columns - x.start + (width - w0) / 2) ** 2)
        v, u = int(rows[best]), int(columns[best])
        control = np.zeros_like(old)
        control[v:v + height, u:u + width] = shape
        assert not (control & blocked.astype(bool)).any()
        return control, [int(u - x.start), int(v - y.start)], scale
    raise ValueError("No uncontaminated background control at the available scales")

def crop(image, bounds):
    h, w = image.shape[:2]
    left, top, right, bottom = bounds
    return image[round(top*h):round(bottom*h), round(left*w):round(right*w)]

def stats(values):
    return dict(count=len(values), mean=float(np.mean(values)), p95=float(np.percentile(values, 95)),
                max=float(np.max(values))) if values else dict(count=0, mean=None, p95=None, max=None)

def edge_map(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    smooth = cv2.GaussianBlur(gray, (3, 3), .85)
    edges = cv2.Canny(smooth, 45, 105, L2gradient=True) > 0
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
    vertical = edges & (np.abs(gx) >= 1.5 * np.abs(gy))
    distance = (cv2.distanceTransform(1-vertical.astype("u1"), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
                if vertical.any() else None)
    return vertical, distance

def exact_ap(change, amplitude, eligible):
    truth = change[eligible]
    scores = amplitude[eligible]
    assert truth.any()
    order = np.argsort(-scores, kind="stable")
    truth, scores = truth[order], scores[order]
    groups = np.r_[np.flatnonzero(scores[:-1] != scores[1:]), len(truth)-1]
    positives = truth.cumsum()[groups]
    return float(np.sum(np.diff(np.r_[0, positives])*positives/(groups+1))/truth.sum())

def perceptual_pairs(scorer, pairs, mask_background):
    left, right = zip(*pairs, strict=True)
    lpips = scorer.lpips(left, right, mask_background=mask_background)
    dino = scorer.patch_cosine(left, right, mask_background=mask_background)
    return [dict(lpips=float(l), dino=float(d)) for l, d in zip(lpips, dino, strict=True)]

def native_depth(path,i,cameras):
    w,h=cameras["proxy_size"]
    z=np.fromfile(path/"conditions"/f"{i:06d}.depth.f32","<f4").reshape(h,w)
    f=cameras["frames"][i]
    as_target=np.asarray(f["K"]["target"],np.float32)@np.linalg.inv(np.asarray(f["K"]["proxy"],np.float32))
    return cv2.warpPerspective(z,as_target,tuple(cameras["target_size"]),flags=cv2.INTER_NEAREST)

def matched_pixels(path,sample,source_frames,first,ret,scorer):
    g=read(path/"cameras.json")
    ax=g["frames"][first]
    bx=g["frames"][ret]
    w,h=g["target_size"]
    aa=source_frames[first]
    bb=source_frames[ret]
    y,x=np.indices((h,w),dtype=np.float32)
    depth=native_depth(path,ret,g)
    ref_depth=native_depth(path,first,g)
    ar,br=(np.asarray(q["R"],np.float32) for q in (ax,bx))
    ac,bc=(np.asarray(q["C"],np.float32) for q in (ax,bx))
    ak,bk=(np.asarray(q["K"]["target"],np.float32) for q in (ax,bx))
    xyz=(np.stack((x,y,np.ones_like(x)),axis=-1)@np.linalg.inv(bk).T * depth[...,None])@br+bc
    cam=(xyz-ac)@ar.T
    scr=cam@ak.T
    with np.errstate(divide="ignore",invalid="ignore"):
        pix=scr[...,:2]/scr[...,2:3]
    u,v=np.nan_to_num(pix,nan=-1000.,posinf=-1000.,neginf=-1000.).astype(np.float32).transpose(2,0,1).copy()
    expected=cv2.remap(ref_depth,u,v,cv2.INTER_NEAREST)
    eligible=((u>=0)&(u<w-1)&(v>=0)&(v<h-1)&(depth>.3)&(depth<255.9)&(expected>.3)&
              (cam[...,2]>.1)&(np.abs(expected-cam[...,2]) < .18*np.maximum(expected,1.)))
    # Keep the center revisit ROI and shared physically visible surfaces.
    eligible &= (x>=w*.14)&(x<w*.86)&(y>=h*.14)&(y<h*.93)
    if eligible.sum()<400:
        return None
    ref=cv2.remap(aa,u,v,cv2.INTER_LINEAR)
    pair=(roi(ref,eligible),roi(bb,eligible))
    pixel=masked_metrics(ref,bb,eligible)
    return pair,pixel["masked_mse"],int(eligible.sum())

def rigid_norm(mask_path,sample,images,scorer):
    with np.load(mask_path,allow_pickle=False) as f:
        ma,mb,old=(f[k] for k in ("first","return","old_location"))
    assert not (mb&old).any() and np.array_equal(ma,old)
    first=[images[i] for i in sample["first_visit_frames"]]
    ret=[images[i] for i in sample["return_frames"]]
    fa=[roi(im,m) for im,m in zip(first,ma,strict=True)]
    rb=[roi(im,m) for im,m in zip(ret,mb,strict=True)]
    at_old=[roi(im,m) for im,m in zip(ret,old,strict=True)]
    bg=[nearby_background(a,b)[0] for a,b in zip(old,mb,strict=True)]
    bgc=[roi(im,m) for im,m in zip(ret,bg,strict=True)]
    def norms(pair):
        im,mask=pair
        return cv2.resize(im,(160,160)).astype(np.float32)/255,cv2.resize(mask.astype(np.uint8),(160,160),interpolation=cv2.INTER_NEAREST).astype(bool)
    mse=mean(float(np.mean((a[c&d]-b[c&d])**2))
             for (a,c),(b,d) in zip(map(norms,fa),map(norms,rb),strict=True) if (c&d).any())
    lp=mean(scorer.lpips(fa,rb,mask_background=True))
    dn=mean(scorer.patch_cosine(fa,rb,mask_background=True))
    sgd=mean(scorer.patch_cosine(fa,at_old,mask_background=True))-mean(scorer.patch_cosine(at_old,bgc,mask_background=True))
    sgh=mean(histogram_intersection(a[c],b[d])-histogram_intersection(b[d],b[e])
             for a,b,c,d,e in zip(first,ret,ma,old,bg,strict=True))
    return dict(roi_lpips=lp,psnr_db=-10*np.log10(max(mse,1e-12)),dinov2=dn, pairs=len(fa),
                mor_lpips=lp,mor_dinov2=dn,
                mor_histogram=mean(histogram_intersection(a[c],b[d]) for a,b,c,d in zip(first,ret,ma,mb,strict=True)),
                sgr_excess_dinov2=sgd,sgr_excess_histogram=sgh)
