"""
config.py — Central configuration for Florence-2 + Grounding DINO + SAM2 ensemble pipeline.
All model settings, thresholds, and output paths are controlled here.
"""

import os
from dataclasses import dataclass, field
from typing import Optional


# ─────────────────────────────────────────────
# Model Identifiers (HuggingFace)
# ─────────────────────────────────────────────
FLORENCE2_MODEL_ID   = "microsoft/Florence-2-large"       # MIT license
GDINO_MODEL_ID       = "IDEA-Research/grounding-dino-base" # Apache 2.0
SAM2_CHECKPOINT      = "facebook/sam2.1-hiera-large"         # Apache 2.0
SAM2_CONFIG          = "configs/sam2.1/sam2.1_hiera_l.yaml"
SAM2_USE_PRETRAINED  = True   # Use SAM2ImagePredictor.from_pretrained() — recommended for SAM2.1


# ─────────────────────────────────────────────
# Device
# ─────────────────────────────────────────────
DEVICE = "cuda"   # Change to "cpu" if no GPU (slow but functional)

# ─────────────────────────────────────────────
# CLIP Configuration
# ─────────────────────────────────────────────
@dataclass
class ClipConfig:
    enabled: bool  = True    # False = skip CLIP entirely (set via --no_clip)
    threshold: float = 0.10  # Soft floor in scorer mode (was 0.20 hard filter)
# ─────────────────────────────────────────────
# Detection Thresholds
# ─────────────────────────────────────────────
@dataclass
class ThresholdConfig:
    # Grounding DINO
    gdino_box_threshold: float  = 0.30   # Min box confidence from GDINO
    gdino_text_threshold: float = 0.25   # Min text-alignment score from GDINO

    # Florence-2
    florence_confidence: float  = 0.30   # Pseudo-confidence for Florence boxes

    # Ensemble NMS / merging
    nms_iou_threshold: float    = 0.50   # IoU above this → boxes are duplicates
    ensemble_min_votes: int     = 1      # How many models must agree (1 = union, 2 = intersection)

    # CLIP re-ranking (hallucination filter)
    clip_similarity_threshold: float = 0.20  # Drop boxes below this CLIP score


# ─────────────────────────────────────────────
# SAM2 Output Configuration
# ─────────────────────────────────────────────
@dataclass
class SAM2Config:
    num_predicted_masks: int        = 3      # SAM2 returns top-3 masks per box
    points_per_side: Optional[int]  = None   # None = box-prompted mode
    pred_iou_thresh: float          = 0.80   # SAM2 internal IoU filter
    stability_score_thresh: float   = 0.90   # SAM2 stability filter
    multimask_output: bool          = True   # MUST be True to get 3 masks


# ─────────────────────────────────────────────
# Output Paths
# ─────────────────────────────────────────────
@dataclass
class OutputConfig:
    output_dir: str               = "outputs"
    json_results_file: str        = "results.json"       # Full structured JSON
    batch_summary_file: str       = "batch_summary.json" # Batch-level summary
    save_visualizations: bool     = True
    visualization_dir: str        = "outputs/visualizations"
    save_masks_as_images: bool    = True
    masks_dir: str                = "outputs/masks"
    indent_json: int              = 2                    # JSON pretty-print indent


# ─────────────────────────────────────────────
# Batch Processing
# ─────────────────────────────────────────────
@dataclass
class BatchConfig:
    batch_size: int         = 4       # Images processed in parallel
    max_workers: int        = 2       # ThreadPoolExecutor workers
    skip_on_error: bool     = True    # Skip failed images instead of crashing
    verbose: bool           = True    # Print progress


# ─────────────────────────────────────────────
# Master Config
# ─────────────────────────────────────────────
@dataclass
class PipelineConfig:
    thresholds: ThresholdConfig = field(default_factory=ThresholdConfig)
    sam2: SAM2Config            = field(default_factory=SAM2Config)
    output: OutputConfig        = field(default_factory=OutputConfig)
    batch: BatchConfig          = field(default_factory=BatchConfig)
    device: str                 = DEVICE
    clip: ClipConfig            = field(default_factory=ClipConfig)
    
    # Model IDs
    florence2_model_id: str     = FLORENCE2_MODEL_ID
    gdino_model_id: str         = GDINO_MODEL_ID
    sam2_checkpoint: str        = SAM2_CHECKPOINT
    sam2_config: str            = SAM2_CONFIG
    sam2_use_pretrained: bool   = SAM2_USE_PRETRAINED

    def setup_dirs(self):
        """Create all output directories if they don't exist."""
        os.makedirs(self.output.output_dir, exist_ok=True)
        if self.output.save_visualizations:
            os.makedirs(self.output.visualization_dir, exist_ok=True)
        if self.output.save_masks_as_images:
            os.makedirs(self.output.masks_dir, exist_ok=True)


# Default singleton config — import this everywhere
cfg = PipelineConfig()
