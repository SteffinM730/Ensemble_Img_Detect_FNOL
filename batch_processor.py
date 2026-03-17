# ── MUST be first lines — before any import ───────────────────
import os
os.environ["TRANSFORMERS_NO_FLASH_ATTN"]      = "1"
os.environ["FLASH_ATTENTION_SKIP_CUDA_BUILD"] = "TRUE"
# ───────────────────────────────────────────────────────────────

"""
batch_processor.py — Process multiple image+phrase pairs in parallel.
Reads from a folder, a CSV, or a single image+phrase pair.

USAGE:
    # Entire folder with one or more phrases (comma-separated):
    python batch_processor.py --input_dir "batch_dataset" --output_dir "outputs/batch_results" --phrase "car damage, house damage, water damage"

    # Single image:
    python batch_processor.py --image "batch_dataset/img.jpg" --phrase "car damage" --output_dir "outputs"

    # CSV (different phrase per image):
    python batch_processor.py --csv "jobs.csv" --output_dir "outputs/batch_results"

CSV format:
    image_path,phrase
    batch_dataset/img1.jpg,car damage
    batch_dataset/img2.jpg,person holding umbrella

FIXES vs original:
    FIX B1 — --no_clip now correctly disables CLIP via clip_reranker.enabled flag
              instead of setting threshold to 0.0 (which no longer controls CLIP
              in the updated pipeline where CLIP acts as scorer not hard filter)
    FIX B2 -- --min_votes help text updated: both models now actually vote
              (Florence-2 was broken before, now fires correctly after pipeline Fix 1+3)
    FIX B3 — VALID_PHRASES list added: warns user if phrase has no expansion map entry
              so they know to add it to DINO_PROMPT_MAP / FLORENCE_PROMPT_MAP / CLIP_PROMPT_MAP
"""

import json
import logging
import time
from typing import List, Dict, Optional, Union
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

import pandas as pd
from tqdm import tqdm

from config import PipelineConfig, cfg
from pipeline import SegmentationPipeline, DINO_PROMPT_MAP   # FIX B3: import map for validation
from utils import save_json

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


# ─────────────────────────────────────────────────────────────────────────────
# FIX B3 — Known phrases that have expansion maps in pipeline.py
# If a user passes a phrase not in this set, log a warning so they know
# to add it to the prompt maps (DINO_PROMPT_MAP, FLORENCE_PROMPT_MAP, CLIP_PROMPT_MAP)
# ─────────────────────────────────────────────────────────────────────────────
KNOWN_PHRASES = set(DINO_PROMPT_MAP.keys())


def _warn_unknown_phrases(phrases: List[str]) -> None:
    for ph in phrases:
        if ph.strip().lower() not in KNOWN_PHRASES:
            logger.warning(
                f"⚠ Phrase '{ph}' has no entry in DINO_PROMPT_MAP / FLORENCE_PROMPT_MAP / "
                f"CLIP_PROMPT_MAP in pipeline.py — falling back to raw phrase. "
                f"Add it to the prompt maps for best results. "
                f"Known phrases: {sorted(KNOWN_PHRASES)}"
            )


# ─────────────────────────────────────────────
# Input Schema
# ─────────────────────────────────────────────

@dataclass
class InferenceJob:
    image_path: str
    phrase: str
    job_id: Optional[str] = None   # Custom ID for tracking

    def to_dict(self) -> Dict:
        return {
            "job_id":     self.job_id or f"job_{hash(self.image_path+self.phrase) & 0xFFFF:04x}",
            "image_path": self.image_path,
            "phrase":     self.phrase,
        }


# ─────────────────────────────────────────────
# CSV / List Loader
# ─────────────────────────────────────────────

def load_jobs_from_csv(csv_path: str) -> List[InferenceJob]:
    """Load inference jobs from CSV file with columns: image_path, phrase [, job_id]"""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV not found: {csv_path}")
    df = pd.read_csv(csv_path)
    required = {"image_path", "phrase"}
    if not required.issubset(set(df.columns)):
        raise ValueError(f"CSV must have columns: {required}. Found: {set(df.columns)}")
    jobs = []
    for _, row in df.iterrows():
        jobs.append(InferenceJob(
            image_path = str(row["image_path"]).strip(),
            phrase     = str(row["phrase"]).strip(),
            job_id     = str(row["job_id"]) if "job_id" in df.columns else None,
        ))
    # FIX B3: warn about unknown phrases in CSV
    _warn_unknown_phrases([j.phrase for j in jobs])
    logger.info(f"Loaded {len(jobs)} jobs from {csv_path}")
    return jobs


def load_jobs_from_list(items: List[Dict]) -> List[InferenceJob]:
    """
    Load jobs from a list of dicts.
    Each dict must have keys: 'image_path', 'phrase'. Optional: 'job_id'.
    """
    jobs = []
    for item in items:
        jobs.append(InferenceJob(
            image_path = item["image_path"],
            phrase     = item["phrase"],
            job_id     = item.get("job_id"),
        ))
    return jobs


# ─────────────────────────────────────────────
# Directory Loader
# ─────────────────────────────────────────────

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}

def load_jobs_from_dir(
    input_dir: str,
    phrase: str,
) -> List[InferenceJob]:
    """
    Scan a folder for images and create one InferenceJob per image.

    If phrase contains commas (e.g. "car damage, house damage, water damage"),
    each sub-phrase is run against every image — so 3 phrases × 10 images = 30 jobs.

    Args:
        input_dir: Folder containing images
        phrase:    One phrase or comma-separated multiple phrases

    Returns:
        List of InferenceJob objects
    """
    if not os.path.isdir(input_dir):
        raise NotADirectoryError(f"Input directory not found: {input_dir}")

    image_paths = []
    for fname in sorted(os.listdir(input_dir)):
        ext = os.path.splitext(fname)[1].lower()
        if ext in SUPPORTED_EXTENSIONS:
            image_paths.append(os.path.join(input_dir, fname))

    if not image_paths:
        raise FileNotFoundError(
            f"No images found in '{input_dir}'. "
            f"Supported formats: {SUPPORTED_EXTENSIONS}"
        )

    phrases = [p.strip() for p in phrase.split(",") if p.strip()]

    # FIX B3: warn before creating jobs so user sees it early
    _warn_unknown_phrases(phrases)

    jobs = []
    for img_path in image_paths:
        base = os.path.splitext(os.path.basename(img_path))[0]
        for ph in phrases:
            ph_slug = ph.replace(" ", "_")[:20]
            jobs.append(InferenceJob(
                image_path = img_path,
                phrase     = ph,
                job_id     = f"{base}__{ph_slug}",
            ))

    logger.info(
        f"Loaded {len(image_paths)} image(s) × {len(phrases)} phrase(s) "
        f"= {len(jobs)} job(s) from '{input_dir}'"
    )
    return jobs


# ─────────────────────────────────────────────
# Batch Processor
# ─────────────────────────────────────────────

class BatchProcessor:
    """
    Processes a list of InferenceJobs using a shared SegmentationPipeline.
    Saves:
      - Per-image JSON:  outputs/{image_basename}_{job_id}.json
      - Batch summary:   outputs/batch_summary.json
    """

    def __init__(self, config: PipelineConfig = cfg):
        self.config   = config
        self.pipeline = SegmentationPipeline(config)  # loads all models once

    def _process_one(self, job: InferenceJob) -> Dict:
        """Process a single job. Returns result dict or error dict."""
        jid       = job.job_id or f"job_{hash(job.image_path+job.phrase) & 0xFFFF:04x}"
        base_name = os.path.splitext(os.path.basename(job.image_path))[0]
        out_json  = os.path.join(
            self.config.output.output_dir,
            f"{base_name}_{jid}.json"
        )

        try:
            result = self.pipeline.predict(
                image_path       = job.image_path,
                phrase           = job.phrase,   # pipeline.predict() handles expansion internally
                output_json_path = out_json,
            )
            return {
                "job_id":          jid,
                "status":          "success",
                "image_path":      job.image_path,
                "phrase":          job.phrase,
                "num_detections":  result.get("num_detections", 0),
                "output_json":     out_json,
                "inference_time":  result.get("inference_time_sec"),
            }
        except Exception as e:
            logger.error(f"[{jid}] Failed: {e}")
            if not self.config.batch.skip_on_error:
                raise
            return {
                "job_id":     jid,
                "status":     "error",
                "image_path": job.image_path,
                "phrase":     job.phrase,
                "error":      str(e),
            }

    def run(
        self,
        jobs: List[InferenceJob],
        summary_path: Optional[str] = None,
    ) -> Dict:
        """
        Run all jobs. Returns batch summary dict.

        Args:
            jobs:         List of InferenceJob objects
            summary_path: Where to save batch summary JSON

        Returns:
            Batch summary dict
        """
        logger.info(f"Starting batch: {len(jobs)} jobs")
        t_start  = time.time()
        results  = []
        success  = 0
        errors   = 0

        with tqdm(total=len(jobs), desc="Batch", unit="img") as pbar:
            for job in jobs:
                result = self._process_one(job)
                results.append(result)
                if result["status"] == "success":
                    success += 1
                else:
                    errors += 1
                pbar.update(1)
                if self.config.batch.verbose:
                    status_icon = "✓" if result["status"] == "success" else "✗"
                    logger.info(
                        f"  {status_icon} [{result['job_id']}] "
                        f"{os.path.basename(job.image_path)} | "
                        f"phrase: {job.phrase!r} | "
                        f"detections: {result.get('num_detections', '-')}"
                    )

        total_time = round(time.time() - t_start, 2)
        summary = {
            "total_jobs":     len(jobs),
            "success":        success,
            "errors":         errors,
            "total_time_sec": total_time,
            "avg_time_sec":   round(total_time / max(len(jobs), 1), 3),
            "results":        results,
        }

        out_path = summary_path or os.path.join(
            self.config.output.output_dir,
            self.config.output.batch_summary_file
        )
        save_json(summary, out_path, indent=self.config.output.indent_json)
        logger.info(
            f"\n{'─'*50}\n"
            f"Batch complete: {success}/{len(jobs)} succeeded, "
            f"{errors} errors | total: {total_time}s\n"
            f"Summary saved: {out_path}\n{'─'*50}"
        )
        return summary


# ─────────────────────────────────────────────
# CLI Entry Point
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Batch segmentation: Florence-2 + Grounding DINO + SAM2",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog="""
Examples:
  # Entire folder, multiple phrases (comma-separated):
  python batch_processor.py --input_dir "batch_dataset" --output_dir "outputs/batch_results" --phrase "car damage, house damage, water damage"

  # Single image:
  python batch_processor.py --image "batch_dataset\\03_0025.png" --phrase "car damage" --output_dir "outputs"

  # CSV with different phrase per image:
  python batch_processor.py --csv "jobs.csv" --output_dir "outputs/batch_results"
        """
    )

    # ── Input mode (mutually exclusive) ──────────────────────
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--input_dir", type=str,
        help='Folder of images — scans all .jpg/.jpeg/.png/.bmp/.webp files\n'
             'Use with --phrase (comma-separate multiple phrases)\n'
             'e.g. --input_dir "batch_dataset"'
    )
    input_group.add_argument(
        "--image", type=str,
        help='Single image path\n'
             'Use with --phrase\n'
             'e.g. --image "batch_dataset\\03_0025.png"'
    )
    input_group.add_argument(
        "--csv", type=str,
        help='CSV file with columns: image_path, phrase [, job_id]\n'
             'e.g. --csv "jobs.csv"'
    )

    # ── Phrase ────────────────────────────────────────────────
    parser.add_argument(
        "--phrase", type=str, default=None,
        help='Text phrase(s) to detect and segment.\n'
             'Comma-separate for multiple: "car damage, water damage, person"\n'
             'Required for --input_dir and --image'
    )

    # ── Output ────────────────────────────────────────────────
    parser.add_argument(
        "--output_dir", "--output", dest="output_dir",
        type=str, default="outputs",
        help='Output directory for JSON, masks, and visualizations\n'
             'e.g. --output_dir "outputs/batch_results"  (default: outputs)'
    )

    # ── Tuning ────────────────────────────────────────────────
    parser.add_argument(
        "--threshold", type=float, default=0.30,
        help="Detection confidence threshold (default: 0.30)\n"
             "Lower = more detections, higher = fewer but more precise"
    )
    parser.add_argument(
        "--min_votes", "--min-votes", dest="min_votes",
        type=int, default=2,
        # FIX B2: updated help text — both models now vote after pipeline fixes
        help="Min detector votes to keep a detection (default: 1)\n"
             "1 = keep if EITHER Florence-2 OR DINO detected it (union, more recall)\n"
             "2 = keep only if BOTH Florence-2 AND DINO agree (intersection, more precise)\n"
             "NOTE: Florence-2 now actively contributes detections after pipeline fix.\n"
             "      With --min_votes 2 you may see fewer but higher-confidence detections."
    )
    parser.add_argument(
        "--no_clip", "--no-clip", dest="no_clip",
        action="store_true",
        # FIX B1: updated help text to reflect scorer-mode CLIP
        help="Disable CLIP scoring entirely (faster, skips re-ranking)\n"
             "Without CLIP, detections are ordered by ensemble score only"
    )

    args = parser.parse_args()

    # ── Validate phrase requirement ───────────────────────────
    if (args.input_dir or args.image) and not args.phrase:
        parser.error("--phrase is required when using --input_dir or --image")

    # ── Apply config overrides ────────────────────────────────
    output_dir = args.output_dir
    cfg.output.output_dir             = output_dir
    cfg.output.visualization_dir      = os.path.join(output_dir, "visualizations")
    cfg.output.masks_dir              = os.path.join(output_dir, "masks")
    cfg.thresholds.gdino_box_threshold = args.threshold
    cfg.thresholds.ensemble_min_votes  = args.min_votes

    # FIX B1: --no_clip disables CLIP via the enabled flag, NOT via threshold=0.0
    # In the updated pipeline, CLIP is a scorer not a filter — threshold=0.0 no longer
    # disables it. We must set clip_reranker.enabled = False after pipeline loads.
    # We signal this intent via a config flag that pipeline.py respects.
    if args.no_clip:
        cfg.clip.enabled = False   # pipeline reads this in ModelRegistry.clip property

    # ── Build jobs ────────────────────────────────────────────
    processor = BatchProcessor(cfg)

    if args.input_dir:
        jobs = load_jobs_from_dir(args.input_dir, args.phrase)

    elif args.image:
        phrases = [p.strip() for p in args.phrase.split(",") if p.strip()]
        _warn_unknown_phrases(phrases)
        base = os.path.splitext(os.path.basename(args.image))[0]
        jobs = [
            InferenceJob(
                image_path = args.image,
                phrase     = ph,
                job_id     = f"{base}__{ph.replace(' ', '_')[:20]}",
            )
            for ph in phrases
        ]

    elif args.csv:
        jobs = load_jobs_from_csv(args.csv)

    # ── Run ───────────────────────────────────────────────────
    logger.info(f"Output directory: {output_dir}")
    processor.run(jobs)