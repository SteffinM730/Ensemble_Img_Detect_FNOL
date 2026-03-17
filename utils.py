"""
utils.py — Shared utilities: image loading, NMS, mask encoding,
           visualization, JSON serialization, and CLIP re-ranking.
"""

import os
import json
import base64
import logging
from typing import List, Dict, Tuple, Optional, Any

import cv2
import numpy as np
import torch
import torchvision.ops as ops
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from io import BytesIO

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Image I/O
# ─────────────────────────────────────────────

def load_image(image_path: str) -> Tuple[np.ndarray, Image.Image]:
    """Load image as both numpy array (BGR) and PIL (RGB)."""
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")
    pil_img = Image.open(image_path).convert("RGB")
    np_img  = np.array(pil_img)          # RGB numpy
    return np_img, pil_img


def pil_to_numpy(pil_img: Image.Image) -> np.ndarray:
    return np.array(pil_img.convert("RGB"))


def numpy_to_pil(np_img: np.ndarray) -> Image.Image:
    return Image.fromarray(np_img.astype(np.uint8))


# ─────────────────────────────────────────────
# Bounding Box Utilities
# ─────────────────────────────────────────────

def xyxy_to_xywh(box: List[float]) -> List[float]:
    """Convert [x1,y1,x2,y2] → [x,y,w,h]."""
    x1, y1, x2, y2 = box
    return [x1, y1, x2 - x1, y2 - y1]


def xywh_to_xyxy(box: List[float]) -> List[float]:
    """Convert [x,y,w,h] → [x1,y1,x2,y2]."""
    x, y, w, h = box
    return [x, y, x + w, y + h]


def normalize_boxes(boxes: np.ndarray, img_w: int, img_h: int) -> np.ndarray:
    """Normalize pixel boxes to [0,1] range."""
    boxes = boxes.astype(np.float32)
    boxes[:, [0, 2]] /= img_w
    boxes[:, [1, 3]] /= img_h
    return boxes


def denormalize_boxes(boxes: np.ndarray, img_w: int, img_h: int) -> np.ndarray:
    """Convert normalized [0,1] boxes back to pixel coords."""
    boxes = boxes.astype(np.float32)
    boxes[:, [0, 2]] *= img_w
    boxes[:, [1, 3]] *= img_h
    return boxes


def clip_boxes(boxes: np.ndarray, img_w: int, img_h: int) -> np.ndarray:
    """Clip boxes to image boundaries."""
    boxes[:, 0] = np.clip(boxes[:, 0], 0, img_w)
    boxes[:, 1] = np.clip(boxes[:, 1], 0, img_h)
    boxes[:, 2] = np.clip(boxes[:, 2], 0, img_w)
    boxes[:, 3] = np.clip(boxes[:, 3], 0, img_h)
    return boxes


# ─────────────────────────────────────────────
# Ensemble NMS
# ─────────────────────────────────────────────

def ensemble_nms(
    boxes_list: List[np.ndarray],
    scores_list: List[np.ndarray],
    labels_list: List[List[str]],
    iou_threshold: float = 0.50,
    min_votes: int = 1,
) -> Tuple[np.ndarray, np.ndarray, List[str], np.ndarray]:
    """
    Merge boxes from multiple detectors using weighted NMS.

    Args:
        boxes_list:  List of [N,4] arrays (xyxy) from each detector
        scores_list: List of [N] score arrays
        labels_list: List of label lists
        iou_threshold: NMS IoU cutoff
        min_votes: Minimum number of detectors that must overlap for a box to survive

    Returns:
        final_boxes, final_scores, final_labels, vote_counts
    """
    if not any(len(b) > 0 for b in boxes_list):
        return np.array([]), np.array([]), [], np.array([])

    all_boxes  = []
    all_scores = []
    all_labels = []
    all_source = []   # which detector did this come from

    for src_idx, (boxes, scores, labels) in enumerate(zip(boxes_list, scores_list, labels_list)):
        if len(boxes) == 0:
            continue
        all_boxes.append(boxes)
        all_scores.append(scores)
        all_labels.extend(labels)
        all_source.extend([src_idx] * len(boxes))

    if not all_boxes:
        return np.array([]), np.array([]), [], np.array([])

    all_boxes  = np.concatenate(all_boxes,  axis=0)
    all_scores = np.concatenate(all_scores, axis=0)
    all_source = np.array(all_source)

    # Standard NMS
    boxes_t  = torch.tensor(all_boxes,  dtype=torch.float32)
    scores_t = torch.tensor(all_scores, dtype=torch.float32)
    keep     = ops.nms(boxes_t, scores_t, iou_threshold)
    keep     = keep.numpy()

    kept_boxes  = all_boxes[keep]
    kept_scores = all_scores[keep]
    kept_labels = [all_labels[i] for i in keep]

    # Count how many detectors contributed to each kept box (vote counting)
    vote_counts = np.ones(len(keep), dtype=int)
    for i, kid in enumerate(keep):
        for j, oid in enumerate(range(len(all_boxes))):
            if j in keep:
                continue
            iou = _compute_iou(all_boxes[kid], all_boxes[oid])
            if iou > iou_threshold:
                vote_counts[i] += 1

    # Filter by minimum votes
    if min_votes > 1:
        mask        = vote_counts >= min_votes
        kept_boxes  = kept_boxes[mask]
        kept_scores = kept_scores[mask]
        kept_labels = [l for l, m in zip(kept_labels, mask) if m]
        vote_counts = vote_counts[mask]

    return kept_boxes, kept_scores, kept_labels, vote_counts


def _compute_iou(box1: np.ndarray, box2: np.ndarray) -> float:
    """Compute IoU between two [x1,y1,x2,y2] boxes."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    a1 = (box1[2]-box1[0]) * (box1[3]-box1[1])
    a2 = (box2[2]-box2[0]) * (box2[3]-box2[1])
    union = a1 + a2 - inter
    return inter / union if union > 0 else 0.0


# ─────────────────────────────────────────────
# Mask Utilities
# ─────────────────────────────────────────────

def mask_to_rle(mask: np.ndarray) -> Dict:
    """Encode binary mask to RLE for compact JSON storage."""
    mask_flat = mask.flatten(order="F").astype(np.uint8)
    counts = []
    current = 0
    run = 0
    for val in mask_flat:
        if val == current:
            run += 1
        else:
            counts.append(run)
            run = 1
            current = val
    counts.append(run)
    return {
        "counts": counts,
        "size":   list(mask.shape),
        "order":  "F"
    }


def mask_to_base64_png(mask: np.ndarray) -> str:
    """Encode binary mask as base64 PNG string."""
    img = Image.fromarray((mask * 255).astype(np.uint8), mode="L")
    buffer = BytesIO()
    img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def compute_mask_stats(mask: np.ndarray, img_h: int, img_w: int) -> Dict:
    """Compute area, bbox, and centroid of a binary mask."""
    area = int(mask.sum())
    if area == 0:
        return {"area": 0, "area_ratio": 0.0, "bbox_xyxy": None, "centroid": None}
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]
    cy = int(np.mean(np.where(mask)[0]))
    cx = int(np.mean(np.where(mask)[1]))
    return {
        "area":       area,
        "area_ratio": round(area / (img_h * img_w), 4),
        "bbox_xyxy":  [int(cmin), int(rmin), int(cmax), int(rmax)],
        "centroid":   [cx, cy],
    }


# ─────────────────────────────────────────────
# CLIP Re-Ranking (Hallucination Filter)
# ─────────────────────────────────────────────

class CLIPReranker:
    """
    Lightweight CLIP-based hallucination filter.
    Scores each detected crop against the text phrase and drops low-similarity boxes.
    """

    def __init__(self, device: str = "cuda"):
        try:
            import clip
            self.model, self.preprocess = clip.load("ViT-B/32", device=device)
            self.device  = device
            self.enabled = True
            logger.info("CLIP reranker loaded (ViT-B/32)")
        except Exception as e:
            logger.warning(f"CLIP not available — skipping reranking. ({e})")
            self.enabled = False

    @torch.no_grad()
    def score(self, pil_image: Image.Image, boxes: np.ndarray, phrase: str) -> np.ndarray:
        """Return CLIP cosine similarity score for each box crop vs phrase."""
        if not self.enabled or len(boxes) == 0:
            return np.ones(len(boxes), dtype=np.float32)

        text_tok  = __import__("clip").tokenize([phrase]).to(self.device)
        text_feat = self.model.encode_text(text_tok)
        text_feat = text_feat / text_feat.norm(dim=-1, keepdim=True)

        scores = []
        img_w, img_h = pil_image.size
        for box in boxes:
            x1, y1, x2, y2 = [int(v) for v in box]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(img_w, x2), min(img_h, y2)
            if x2 <= x1 or y2 <= y1:
                scores.append(0.0)
                continue
            crop      = pil_image.crop((x1, y1, x2, y2))
            img_t     = self.preprocess(crop).unsqueeze(0).to(self.device)
            img_feat  = self.model.encode_image(img_t)
            img_feat  = img_feat / img_feat.norm(dim=-1, keepdim=True)
            sim       = (img_feat @ text_feat.T).item()
            scores.append(float(sim))

        return np.array(scores, dtype=np.float32)

    def filter(
        self,
        pil_image: Image.Image,
        boxes: np.ndarray,
        scores: np.ndarray,
        labels: List[str],
        phrase: str,
        threshold: float = 0.20,
    ) -> Tuple[np.ndarray, np.ndarray, List[str], np.ndarray]:
        """Filter boxes by CLIP similarity. Returns filtered (boxes, scores, labels, clip_scores)."""
        clip_scores = self.score(pil_image, boxes, phrase)
        mask = clip_scores >= threshold
        return boxes[mask], scores[mask], [l for l, m in zip(labels, mask) if m], clip_scores


# ─────────────────────────────────────────────
# Visualization
# ─────────────────────────────────────────────

COLORS = [
    (255, 0,   0),    # red
    (0,   200, 0),    # green
    (0,   0,   255),  # blue
    (255, 165, 0),    # orange
    (128, 0,   128),  # purple
    (0,   255, 255),  # cyan
    (255, 20,  147),  # pink
    (0,   128, 128),  # teal
]


def visualize_results(
    image: np.ndarray,
    boxes: np.ndarray,
    masks_per_box: List[List[np.ndarray]],   # [box_idx][mask_idx] → binary mask
    scores: List[float],
    labels: List[str],
    phrase: str,
    save_path: Optional[str] = None,
    show_all_masks: bool = True,
) -> np.ndarray:
    """
    Draw bounding boxes and all 3 SAM2 masks on the image.
    Each box gets a unique color; masks shown with alpha overlay.
    """
    vis = image.copy().astype(np.float32)
    overlay = vis.copy()

    for i, (box, masks, score, label) in enumerate(zip(boxes, masks_per_box, scores, labels)):
        color = COLORS[i % len(COLORS)]

        # Draw all 3 masks with decreasing opacity
        alphas = [0.50, 0.30, 0.15]
        for m_idx, mask in enumerate(masks[:3]):
            if mask is None or mask.sum() == 0:
                continue
            alpha = alphas[m_idx]
            for c in range(3):
                overlay[:, :, c] = np.where(
                    mask.astype(bool),
                    overlay[:, :, c] * (1 - alpha) + color[c] * alpha,
                    overlay[:, :, c]
                )

        # Draw bounding box
        x1, y1, x2, y2 = [int(v) for v in box]
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)

        # Label
        tag = f"{label} {score:.2f}"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(overlay, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
        cv2.putText(overlay, tag, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

    # Add title
    title = f"Phrase: \"{phrase}\"  |  {len(boxes)} detection(s)"
    cv2.putText(overlay, title, (10, 28), cv2.FONT_HERSHEY_SIMPLEX,
                0.70, (255, 255, 255), 2)

    result = overlay.astype(np.uint8)

    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
        cv2.imwrite(save_path, cv2.cvtColor(result, cv2.COLOR_RGB2BGR))
        logger.info(f"Visualization saved: {save_path}")

    return result


def save_mask_image(mask: np.ndarray, save_path: str):
    """Save a binary mask as a grayscale PNG."""
    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
    Image.fromarray((mask * 255).astype(np.uint8), mode="L").save(save_path)


# ─────────────────────────────────────────────
# JSON Output Builder
# ─────────────────────────────────────────────

def build_detection_json(
    image_path: str,
    phrase: str,
    image_hw: Tuple[int, int],
    boxes: np.ndarray,
    scores: np.ndarray,
    labels: List[str],
    vote_counts: np.ndarray,
    clip_scores: np.ndarray,
    masks_per_box: List[List[np.ndarray]],   # [box_idx][0..2]
    iou_scores_per_box: List[List[float]],   # SAM2 predicted IoU per mask
    stability_per_box: List[List[float]],    # SAM2 stability score per mask
    visualization_path: Optional[str] = None,
    encode_masks: bool = True,
) -> Dict:
    """
    Build the full structured JSON result for one image+phrase query.

    JSON schema:
    {
      "image_path": ...,
      "phrase": ...,
      "image_size": {"height": H, "width": W},
      "num_detections": N,
      "detections": [
        {
          "detection_id": 0,
          "label": "...",
          "detection_score": 0.87,
          "clip_similarity": 0.45,
          "vote_count": 2,
          "bbox_xyxy": [x1, y1, x2, y2],
          "bbox_xywh": [x, y, w, h],
          "masks": [
            {
              "mask_rank": 1,        // 1 = best, 2 = second, 3 = third
              "predicted_iou": 0.92,
              "stability_score": 0.95,
              "area": 12400,
              "area_ratio": 0.043,
              "centroid": [cx, cy],
              "rle": { ... },        // compact RLE encoding
              "base64_png": "..."    // full base64 PNG (optional)
            }, ...3 masks total
          ]
        }
      ],
      "visualization_path": "..."
    }
    """
    img_h, img_w = image_hw
    detections = []

    for i, (box, score, label) in enumerate(zip(boxes, scores, labels)):
        box_list = [round(float(v), 2) for v in box]
        masks_data = []

        for m_idx, mask in enumerate(masks_per_box[i][:3]):
            iou_score  = iou_scores_per_box[i][m_idx]  if i < len(iou_scores_per_box)  and m_idx < len(iou_scores_per_box[i])  else None
            stab_score = stability_per_box[i][m_idx]    if i < len(stability_per_box)    and m_idx < len(stability_per_box[i])    else None
            stats      = compute_mask_stats(mask, img_h, img_w) if mask is not None else {}

            mask_entry = {
                "mask_rank":       m_idx + 1,
                "predicted_iou":   round(float(iou_score),  4) if iou_score  is not None else None,
                "stability_score": round(float(stab_score), 4) if stab_score is not None else None,
                **stats,
            }

            if encode_masks and mask is not None:
                mask_entry["rle"]        = mask_to_rle(mask)
                mask_entry["base64_png"] = mask_to_base64_png(mask)

            masks_data.append(mask_entry)

        # Pad to exactly 3 mask slots if SAM2 returned fewer
        while len(masks_data) < 3:
            masks_data.append({"mask_rank": len(masks_data)+1, "note": "not generated"})

        clip_sim = float(clip_scores[i]) if i < len(clip_scores) else None
        votes    = int(vote_counts[i])   if i < len(vote_counts) else 1

        detections.append({
            "detection_id":    i,
            "label":           label,
            "detection_score": round(float(score), 4),
            "clip_similarity": round(clip_sim, 4) if clip_sim is not None else None,
            "vote_count":      votes,
            "bbox_xyxy":       box_list,
            "bbox_xywh":       [round(v, 2) for v in xyxy_to_xywh(box_list)],
            "masks":           masks_data,
        })

    return {
        "image_path":        image_path,
        "phrase":            phrase,
        "image_size":        {"height": img_h, "width": img_w},
        "num_detections":    len(detections),
        "detections":        detections,
        "visualization_path": visualization_path,
    }


def save_json(data: Any, path: str, indent: int = 2):
    """Save dict/list as pretty-printed JSON."""
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, ensure_ascii=False)
    logger.info(f"JSON saved: {path}")


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
