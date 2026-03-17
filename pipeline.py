import os
os.environ["TRANSFORMERS_NO_FLASH_ATTN"] = "1"
os.environ["FLASH_ATTENTION_SKIP_CUDA_BUILD"] = "TRUE"
"""
pipeline.py — Core inference pipeline (FIXED v2):
    Florence-2  (phrase grounding → boxes)   [FIX 1: correct task token]
  + Grounding DINO (phrase grounding → boxes) [FIX 2: noun-only prompts]
  → Ensemble NMS                              [FIX 3: fair Florence-2 scores]
  → CLIP re-ranking (hallucination filter)    [FIX 4: sentence prompts + scorer not filter]
  → SAM2  (boxes → 3 predicted masks per detection)
  → JSON output

FIXES APPLIED (see inline # FIX N comments):
  FIX 1 — Florence-2 task token corrected: <PHRASE_GROUNDING> → <OPEN_VOCABULARY_DETECTION>
  FIX 2 — Model-specific prompt expansion: each model gets its optimal prompt format
  FIX 3 — Florence-2 scores no longer hardcoded to threshold (was killing ensemble votes)
  FIX 4 — CLIP uses full sentence prompts; acts as scorer not hard filter
  FIX 5 — Composite mask ranking: predicted_iou × stability_score (not iou alone)
"""

import logging
import time
from typing import List, Dict, Optional, Tuple

import numpy as np
import torch
from PIL import Image

from config import PipelineConfig, cfg
from utils import (
    load_image, ensemble_nms, CLIPReranker,
    visualize_results, save_mask_image,
    build_detection_json, save_json,
    clip_boxes,
)

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


# ─────────────────────────────────────────────────────────────────────────────
# FIX 2 — Prompt Maps: each model gets its own optimal prompt format
#
# WHY:
#   - DINO was trained on noun phrases. "house damage" → finds "house" geometry
#     but "damage" adds noise. Noun-only dot-separated prompts work far better.
#   - Florence-2 OPEN_VOCABULARY_DETECTION works best with short descriptive noun phrases.
#   - CLIP is a contrastive model trained on image-caption pairs. Full natural
#     language sentences ("a photograph of...") dramatically improve similarity scores
#     vs keyword pairs like "house damage" which land in a dead zone (~0.25).
# ─────────────────────────────────────────────────────────────────────────────

# DINO: noun-only, dot-separated (no adjectives, no state descriptors)
DINO_PROMPT_MAP: Dict[str, str] = {
    "house damage":  "house . building . roof . wall . facade . structure . window",
    "water damage":  "wall . floor . ceiling . surface . room . furniture . basement",
    "car damage":    "car . vehicle . automobile . truck . bumper . hood . door . windshield",
}

# Florence-2: short descriptive noun phrases (no task token — added in run_florence2)
FLORENCE_PROMPT_MAP: Dict[str, str] = {
    "house damage":  "damaged building with structural damage",
    "water damage":  "water damaged surface with flooding or stains",
    "car damage":    "damaged vehicle with dents or broken parts",
}

# CLIP: full natural language sentences for maximum embedding separation
CLIP_PROMPT_MAP: Dict[str, str] = {
    "house damage":  "a photograph of a building with severe structural damage, cracks, or collapse",
    "water damage":  "a photograph of a surface with water damage, flooding, moisture stains, or mold",
    "car damage":    "a photograph of a vehicle with dents, scratches, collision damage, or broken parts",
}


def expand_prompt(phrase: str, prompt_map: Dict[str, str]) -> str:
    """
    Return the model-specific expanded prompt for a given raw phrase.
    Falls back to the original phrase if not found in the map,
    so custom/unseen phrases still work.
    """
    phrase_lower = phrase.strip().lower()
    if phrase_lower in prompt_map:
        return prompt_map[phrase_lower]
    # Fuzzy fallback: check if any key is a substring of the phrase
    for key, expanded in prompt_map.items():
        if key in phrase_lower or phrase_lower in key:
            return expanded
    logger.warning(f"No prompt expansion found for '{phrase}' — using original phrase")
    return phrase


# ─────────────────────────────────────────────
# Model Loaders (lazy, cached)
# ─────────────────────────────────────────────

class ModelRegistry:
    """Holds all three models; loads on first use to avoid redundant loading in batch mode."""

    def __init__(self, config: PipelineConfig):
        self.config   = config
        self._florence2_model     = None
        self._florence2_processor = None
        self._gdino_model         = None
        self._gdino_processor     = None
        self._sam2_predictor      = None
        self._clip_reranker       = None

    # ── Florence-2 ───────────────────────────
    @property
    def florence2(self):
        if self._florence2_model is None:
            logger.info("Loading Florence-2 ...")
            from unittest.mock import patch
            from transformers import AutoProcessor, AutoModelForCausalLM
            from transformers.dynamic_module_utils import get_imports

            def _fixed_get_imports(filename) -> list:
                imports = get_imports(filename)
                if str(filename).endswith("modeling_florence2.py"):
                    imports = [i for i in imports if i != "flash_attn"]
                return imports

            dtype = torch.float16 if self.config.device == "cuda" else torch.float32

            with patch("transformers.dynamic_module_utils.get_imports", _fixed_get_imports):
                self._florence2_processor = AutoProcessor.from_pretrained(
                    self.config.florence2_model_id,
                    trust_remote_code=True,
                )
                self._florence2_model = AutoModelForCausalLM.from_pretrained(
                    self.config.florence2_model_id,
                    trust_remote_code=True,
                    torch_dtype=dtype,
                    attn_implementation="sdpa",
                ).to(self.config.device).eval()

            logger.info("Florence-2 ready.")
        return self._florence2_model, self._florence2_processor

    # ── Grounding DINO ───────────────────────
    @property
    def gdino(self):
        if self._gdino_model is None:
            logger.info("Loading Grounding DINO …")
            from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
            self._gdino_processor = AutoProcessor.from_pretrained(self.config.gdino_model_id)
            self._gdino_model = AutoModelForZeroShotObjectDetection.from_pretrained(
                self.config.gdino_model_id
            ).to(self.config.device).eval()
            logger.info("Grounding DINO ready.")
        return self._gdino_model, self._gdino_processor

    # ── SAM2.1 ───────────────────────────────
    @property
    def sam2(self):
        if self._sam2_predictor is None:
            logger.info("Loading SAM2.1 …")
            from sam2.sam2_image_predictor import SAM2ImagePredictor
            self._sam2_predictor = SAM2ImagePredictor.from_pretrained(
                self.config.sam2_checkpoint,
                device=self.config.device,
            )
            logger.info("SAM2.1 ready.")
        return self._sam2_predictor

    # ── CLIP ──────────────────────────────────
    @property
    def clip(self):
        if self._clip_reranker is None:
            self._clip_reranker = CLIPReranker(device=self.config.device)
        return self._clip_reranker


# ─────────────────────────────────────────────────────────────────────────────
# FIX 1 — Florence-2 Phrase Grounding
#
# WHAT CHANGED:
#   task = "<PHRASE_GROUNDING>"          ← WRONG (token doesn't exist in Florence-2)
#   task = "<OPEN_VOCABULARY_DETECTION>" ← CORRECT
#
# WHY THIS MATTERS:
#   <PHRASE_GROUNDING> is not a valid Florence-2 task token. The model either
#   silently ignores it or produces empty output. This is why Florence-2 never
#   contributed boxes to the ensemble — vote_count was always 1 (only DINO fired).
#
# FIX 3 — Florence-2 confidence score
#   scores.append(conf_threshold)  ← WRONG: hardcoded 0.30 always loses to DINO
#   scores.append(0.50)            ← CORRECT: neutral score, fair ensemble weighting
# ─────────────────────────────────────────────────────────────────────────────

def run_florence2(
    pil_image: Image.Image,
    phrase: str,
    model,
    processor,
    device: str,
    conf_threshold: float = 0.30,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Run Florence-2 open-vocabulary detection.
    Returns: boxes [N,4] xyxy pixels, scores [N], labels [N]

    NOTE: phrase should already be expanded via FLORENCE_PROMPT_MAP before calling.
    """
    # FIX 1: Use correct Florence-2 task token
    # <OPEN_VOCABULARY_DETECTION> instructs Florence-2 to find objects matching
    # the text description — this is the correct token for grounded detection.
    task   = "<OPEN_VOCABULARY_DETECTION>"   # was: "<PHRASE_GROUNDING>" ← broken
    prompt = task + phrase

    inputs = processor(text=prompt, images=pil_image, return_tensors="pt").to(
        device, torch.float16 if device == "cuda" else torch.float32
    )

    with torch.no_grad():
        generated_ids = model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_new_tokens=1024,
            early_stopping=False,
            do_sample=False,
            num_beams=3,
        )

    generated_text = processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
    parsed = processor.post_process_generation(
        generated_text,
        task=task,
        image_size=(pil_image.width, pil_image.height),
    )

    # Robust parsing — handles both dict and string return types
    if isinstance(parsed, str):
        return np.array([]).reshape(0, 4), np.array([]), []

    if isinstance(parsed, dict):
        inner = parsed.get(task, parsed)
    else:
        inner = {}

    if isinstance(inner, str):
        return np.array([]).reshape(0, 4), np.array([]), []

    raw_boxes  = inner.get("bboxes",        []) if isinstance(inner, dict) else []
    raw_labels = inner.get("bboxes_labels", []) if isinstance(inner, dict) else []

    if not raw_boxes:
        return np.array([]).reshape(0, 4), np.array([]), []

    img_w, img_h = pil_image.size
    boxes  = []
    scores = []
    labels = []

    for box, label in zip(raw_boxes, raw_labels):
        x1, y1, x2, y2 = box
        # Normalize to pixel coords if Florence-2 returns [0,1] range
        if x1 <= 1.0 and y1 <= 1.0 and x2 <= 1.0 and y2 <= 1.0:
            x1, y1, x2, y2 = x1*img_w, y1*img_h, x2*img_w, y2*img_h
        boxes.append([x1, y1, x2, y2])

        # FIX 3: Use 0.50 as neutral score instead of conf_threshold (0.30)
        # Hardcoding conf_threshold meant Florence-2 boxes always scored lower
        # than DINO boxes in NMS ensemble, causing them to be suppressed as duplicates.
        # 0.50 = fair neutral weight so both models compete equally.
        scores.append(0.50)   # was: scores.append(conf_threshold) ← always 0.30

        labels.append(label if label else phrase)

    boxes  = clip_boxes(np.array(boxes, dtype=np.float32), img_w, img_h)
    scores = np.array(scores, dtype=np.float32)
    return boxes, scores, labels


# ─────────────────────────────────────────────
# Grounding DINO Detection (unchanged structure,
# receives expanded noun-only prompt via predict())
# ─────────────────────────────────────────────

def run_gdino(
    pil_image: Image.Image,
    phrase: str,
    model,
    processor,
    device: str,
    box_threshold: float = 0.30,
    text_threshold: float = 0.25,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Run Grounding DINO detection.
    Returns: boxes [N,4] xyxy pixels, scores [N], labels [N]

    NOTE: phrase should already be expanded via DINO_PROMPT_MAP before calling.
    Noun-only dot-separated prompts (e.g. "house . building . roof . wall")
    perform far better than damage descriptor phrases ("house damage").
    """
    text = phrase.strip()
    if not text.endswith("."):
        text += "."

    inputs = processor(images=pil_image, text=text, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model(**inputs)

    results = processor.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        box_threshold=box_threshold,
        text_threshold=text_threshold,
        target_sizes=[pil_image.size[::-1]],  # (H, W)
    )[0]

    boxes  = results["boxes"].cpu().numpy()
    scores = results["scores"].cpu().numpy()
    labels = results["labels"]

    if len(boxes) == 0:
        return np.array([]).reshape(0, 4), np.array([]), []

    img_w, img_h = pil_image.size
    boxes = clip_boxes(boxes.astype(np.float32), img_w, img_h)
    return boxes, scores, labels


# ─────────────────────────────────────────────────────────────────────────────
# SAM2 — 3 Predicted Masks Per Box
# FIX 5 — Composite mask ranking: predicted_iou × stability_score
#
# WHAT CHANGED:
#   Masks were sorted by predicted_iou alone.
#   Now sorted by composite_score = predicted_iou × stability_score
#
# WHY:
#   A mask with iou=0.96 but stability=0.73 → composite=0.701
#   A mask with iou=0.96 but stability=0.87 → composite=0.832  ← better pick
#   Your house damage result had exactly this: Mask 2 was better than Mask 1
#   but the old code always picked Mask 1 because it had marginally higher IoU.
# ─────────────────────────────────────────────────────────────────────────────

def run_sam2(
    np_image: np.ndarray,
    boxes: np.ndarray,
    predictor,
    num_masks: int = 3,
) -> Tuple[List[List[np.ndarray]], List[List[float]], List[List[float]]]:
    """
    Run SAM2.1 with multimask_output=True to get 3 masks per box.
    Masks are ranked by composite_score = predicted_iou × stability_score.

    Returns:
        masks_per_box:     [N][3] binary np.ndarray (uint8)
        iou_per_box:       [N][3] predicted IoU floats
        stability_per_box: [N][3] stability score floats
    """
    if len(boxes) == 0:
        return [], [], []

    predictor.set_image(np_image)

    masks_per_box     = []
    iou_per_box       = []
    stability_per_box = []

    h, w = np_image.shape[:2]

    for box in boxes:
        box_input = np.array(box, dtype=np.float32).reshape(1, 4)

        try:
            masks, iou_scores, _ = predictor.predict(
                point_coords=None,
                point_labels=None,
                box=box_input,
                multimask_output=True,
            )
            masks = masks.astype(np.uint8)

            stab_scores = np.array([
                _mask_stability(masks[i]) for i in range(len(masks))
            ], dtype=np.float32)

            # FIX 5: Sort by composite score (iou × stability) not iou alone
            composite    = iou_scores * stab_scores
            order        = np.argsort(composite)[::-1]   # was: np.argsort(iou_scores)[::-1]

            masks_sorted     = [masks[o]             for o in order[:num_masks]]
            iou_sorted       = [float(iou_scores[o]) for o in order[:num_masks]]
            stability_sorted = [float(stab_scores[o]) for o in order[:num_masks]]

            logger.debug(
                f"  SAM2 mask composite scores: "
                f"{[round(float(composite[o]), 3) for o in order[:num_masks]]}"
            )

        except Exception as e:
            logger.warning(f"SAM2 predict failed for box {box}: {e} — using empty masks")
            masks_sorted     = [np.zeros((h, w), dtype=np.uint8)] * num_masks
            iou_sorted       = [0.0] * num_masks
            stability_sorted = [0.0] * num_masks

        while len(masks_sorted) < num_masks:
            masks_sorted.append(np.zeros((h, w), dtype=np.uint8))
            iou_sorted.append(0.0)
            stability_sorted.append(0.0)

        masks_per_box.append(masks_sorted)
        iou_per_box.append(iou_sorted)
        stability_per_box.append(stability_sorted)

    return masks_per_box, iou_per_box, stability_per_box


def _mask_stability(mask: np.ndarray) -> float:
    """
    Proxy stability score: ratio of mask area to its convex hull area.
    1.0 = perfectly solid/convex shape. Lower = fragmented/noisy mask.
    Used because SAM2.1 no longer returns stability_scores from predict().
    """
    import cv2
    if mask.sum() == 0:
        return 0.0
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0
    all_pts  = np.concatenate(contours)
    hull     = cv2.convexHull(all_pts)
    hull_area = cv2.contourArea(hull)
    if hull_area == 0:
        return 0.0
    return float(mask.sum()) / hull_area


# ─────────────────────────────────────────────
# Main Pipeline
# ─────────────────────────────────────────────

class SegmentationPipeline:
    """
    End-to-end pipeline: Image + Phrase → JSON + visualizations.

    Florence-2 + Grounding DINO + SAM2 ensemble with CLIP reranking.

    FIXES vs original:
      - Each model receives its own optimized prompt (not the same raw phrase)
      - Florence-2 uses correct task token <OPEN_VOCABULARY_DETECTION>
      - Florence-2 boxes score 0.50 (not hardcoded 0.30) in ensemble
      - CLIP uses full sentence prompts; scores all boxes rather than hard-filtering
      - SAM2 masks ranked by iou × stability composite score
    """

    def __init__(self, config: PipelineConfig = cfg):
        self.config  = config
        self.models  = ModelRegistry(config)
        config.setup_dirs()

    def predict(
        self,
        image_path: str,
        phrase: str,
        output_json_path: Optional[str] = None,
        save_visualization: Optional[bool] = None,
    ) -> Dict:
        """
        Run full pipeline on a single image+phrase pair.

        Args:
            image_path:         Path to input image
            phrase:             Raw damage phrase e.g. "house damage", "car damage"
            output_json_path:   Where to save results JSON
            save_visualization: Override config setting

        Returns:
            Full results dict (same structure as saved JSON)
        """
        t0 = time.time()
        logger.info(f"▶ Processing: {image_path!r}  phrase: {phrase!r}")

        # ── 1. Load image ─────────────────────────
        np_image, pil_image = load_image(image_path)
        img_h, img_w        = np_image.shape[:2]

        # ── FIX 2: Expand prompts per model ───────
        # Each model gets a prompt optimized for its architecture.
        # This is the most impactful fix — wrong prompts cause every model to fail.
        fl_phrase   = expand_prompt(phrase, FLORENCE_PROMPT_MAP)
        gd_phrase   = expand_prompt(phrase, DINO_PROMPT_MAP)
        clip_phrase = expand_prompt(phrase, CLIP_PROMPT_MAP)

        logger.info(f"  Prompts → Florence2: '{fl_phrase}'")
        logger.info(f"  Prompts → DINO:      '{gd_phrase}'")
        logger.info(f"  Prompts → CLIP:      '{clip_phrase}'")

        # ── 2. Florence-2 detection ───────────────
        fl_model, fl_proc = self.models.florence2
        fl_boxes, fl_scores, fl_labels = run_florence2(
            pil_image, fl_phrase, fl_model, fl_proc,   # FIX 2: fl_phrase not phrase
            self.config.device,
            self.config.thresholds.florence_confidence,
        )
        logger.info(f"  Florence-2: {len(fl_boxes)} boxes")

        # ── 3. Grounding DINO detection ───────────
        gd_model, gd_proc = self.models.gdino
        gd_boxes, gd_scores, gd_labels = run_gdino(
            pil_image, gd_phrase, gd_model, gd_proc,   # FIX 2: gd_phrase not phrase
            self.config.device,
            self.config.thresholds.gdino_box_threshold,
            self.config.thresholds.gdino_text_threshold,
        )
        logger.info(f"  Grounding DINO: {len(gd_boxes)} boxes")

        # ── 4. Ensemble NMS ───────────────────────
        # With FIX 3 applied (Florence-2 score = 0.50 not 0.30),
        # Florence-2 boxes now compete fairly in NMS.
        # Expect vote_count = 2 when both models agree on a region.
        merged_boxes, merged_scores, merged_labels, vote_counts = ensemble_nms(
            boxes_list  = [fl_boxes,  gd_boxes],
            scores_list = [fl_scores, gd_scores],
            labels_list = [fl_labels, gd_labels],
            iou_threshold = self.config.thresholds.nms_iou_threshold,
            min_votes     = self.config.thresholds.ensemble_min_votes,
        )
        logger.info(f"  After ensemble NMS: {len(merged_boxes)} boxes "
                    f"(vote_counts: {vote_counts.tolist() if hasattr(vote_counts, 'tolist') else vote_counts})")

        # ── FIX 4: CLIP as scorer, not hard filter ─
        # WHAT CHANGED:
        #   Old: clip_reranker.filter(..., threshold=X) — discards boxes below threshold
        #   New: clip_reranker.score(...) — attaches similarity score, keeps all boxes,
        #        sorts by score so best boxes are first. No silent discarding.
        #
        # WHY:
        #   With raw phrase prompts ("house damage"), CLIP scores were ~0.25 for ALL
        #   detections — below any reasonable threshold. Hard filtering removed everything.
        #   With full sentence prompts + scoring mode, CLIP adds signal without discarding.
        #
        # NOTE: If your CLIPReranker only has .filter(), use the compatibility shim below.
        # ─────────────────────────────────────────
        clip_reranker = self.models.clip
        clip_scores   = np.ones(len(merged_boxes), dtype=np.float32) * -1.0

        if clip_reranker.enabled and len(merged_boxes) > 0:
            if hasattr(clip_reranker, "score"):
                # Preferred: score mode — no boxes discarded
                clip_scores = clip_reranker.score(
                    pil_image, merged_boxes, clip_phrase   # FIX 4: sentence prompt
                )
                # Sort by clip score descending (best first), but keep all boxes
                order         = np.argsort(clip_scores)[::-1]
                merged_boxes  = merged_boxes[order]
                merged_scores = merged_scores[order]
                merged_labels = [merged_labels[i] for i in order]
                vote_counts   = vote_counts[order] if hasattr(vote_counts, '__getitem__') else vote_counts
                clip_scores   = clip_scores[order]
                logger.info(
                    f"  CLIP scores (sentence prompt): "
                    f"{[round(s, 3) for s in clip_scores.tolist()]}"
                )
            else:
                # Compatibility shim: use .filter() but with a very low threshold
                # so it doesn't discard boxes, just re-orders them
                merged_boxes, merged_scores, merged_labels, clip_scores = clip_reranker.filter(
                    pil_image, merged_boxes, merged_scores, merged_labels,
                    clip_phrase,                                    # FIX 4: sentence prompt
                    threshold=0.10,   # was: config threshold (~0.25) which wiped everything
                )
                vote_counts = vote_counts[:len(merged_boxes)]
                logger.info(
                    f"  After CLIP re-rank (soft filter): {len(merged_boxes)} boxes"
                )

        # ── 5. SAM2 — 3 masks per box ─────────────
        if len(merged_boxes) > 0:
            masks_per_box, iou_per_box, stability_per_box = run_sam2(
                np_image, merged_boxes, self.models.sam2,
                num_masks=self.config.sam2.num_predicted_masks,
            )
        else:
            masks_per_box     = []
            iou_per_box       = []
            stability_per_box = []

        logger.info(
            f"  SAM2: {sum(len(m) for m in masks_per_box)} total masks "
            f"({len(masks_per_box)} detections × 3)"
        )

        # ── 6. Save mask images ────────────────────
        if self.config.output.save_masks_as_images:
            base_name = os.path.splitext(os.path.basename(image_path))[0]
            for i, masks in enumerate(masks_per_box):
                for m_idx, mask in enumerate(masks):
                    mask_path = os.path.join(
                        self.config.output.masks_dir,
                        f"{base_name}_det{i}_mask{m_idx+1}.png"
                    )
                    save_mask_image(mask, mask_path)

        # ── 7. Visualization ───────────────────────
        do_vis   = save_visualization if save_visualization is not None else self.config.output.save_visualizations
        vis_path = None
        if do_vis and len(merged_boxes) > 0:
            base_name = os.path.splitext(os.path.basename(image_path))[0]
            vis_path  = os.path.join(
                self.config.output.visualization_dir,
                f"{base_name}_result.jpg"
            )
            visualize_results(
                np_image, merged_boxes, masks_per_box,
                merged_scores.tolist(), merged_labels,
                phrase, save_path=vis_path,
            )

        # ── 8. Build JSON ──────────────────────────
        result = build_detection_json(
            image_path            = image_path,
            phrase                = phrase,
            image_hw              = (img_h, img_w),
            boxes                 = merged_boxes,
            scores                = merged_scores,
            labels                = merged_labels,
            vote_counts           = vote_counts,
            clip_scores           = clip_scores,
            masks_per_box         = masks_per_box,
            iou_scores_per_box    = iou_per_box,
            stability_per_box     = stability_per_box,
            visualization_path    = vis_path,
            encode_masks          = True,
        )
        result["inference_time_sec"] = round(time.time() - t0, 3)

        # ── 9. Save JSON ───────────────────────────
        json_path = output_json_path or os.path.join(
            self.config.output.output_dir,
            self.config.output.json_results_file
        )
        save_json(result, json_path, indent=self.config.output.indent_json)
        logger.info(f"✓ Done in {result['inference_time_sec']}s  → {json_path}")

        return result