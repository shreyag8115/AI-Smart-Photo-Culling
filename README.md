# AI-Powered Smart Photo Culling System

Batch photo culling dashboard built with **Python**, **OpenCV**, **PyTorch (`MobileNet_V3_Small`)**, **imagehash**, and **Streamlit**.

## Features
- **Patch-Aware Blur Detection:** Combines global Laplacian variance, median patch sharpness, blur ratio, face portrait guard, and bright motion-blur detection (`modules/image_scoring.py`).
- **Duplicate Grouping:** Perceptual hashing (`imagehash`) with configurable Hamming-distance threshold (`modules/duplicates.py`).
- **Hybrid Scoring:** Blends OpenCV quality metrics (sharpness, exposure, faces) with PyTorch CNN clarity scores (`modules/classification.py`).
- **Smart Keepers & Exports:** Auto-excludes blur photos and duplicate extras from Keepers, with ZIP downloads (`smart_culled_keepers.zip`, `blur_review_photos.zip`) and CSV/JSON reports.

## Setup & Run
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py