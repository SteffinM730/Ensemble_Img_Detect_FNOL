# Project Structure

This document outlines the file and directory structure of the Ensemble Image Detection project.

```text
Ensemble_Img_detect/
│
├── batch_processor.py      # Script for batch processing images
├── config.py               # Configuration settings and parameters
├── pipeline.py             # Main pipeline logic for the ensemble image detection
├── requirements.txt        # Python dependencies
├── utils.py                # Utility functions and helper methods
├── README.md               # Main project documentation
│
├── .gitignore              # Files and directories to be ignored by Git
└── STRUCTURE.md            # This file, documenting the project structure
```

## Ignored Directories
The following directories are intentionally excluded from version control (via `.gitignore`) due to their size or environments configuration:
- `outputs/`: Generated output files and results from the models.
- `batch_dataset/`: Image datasets for batch processing experiments.
- `single_dataset/`: Image datasets for single image processing experiments.
- `__pycache__/`, `.vscode/`, `.imgproc/`, `sam2_repo/`: IDE, cache, and external repository clones.
