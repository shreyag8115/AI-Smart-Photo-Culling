"""Image quality scoring, patch-aware blur, low-light, and face/expression checks."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

cv2 = importlib.import_module("cv2")
import numpy as np  # pyright: ignore[reportMissingImports]  # pylint: disable=import-error


def _load_cascade(filename: str) -> Any:
    """Safely load an OpenCV Haar cascade from cv2.data or local repo fallbacks."""
    cascade_cls = getattr(cv2, "CascadeClassifier", None)
    if cascade_cls is None:
        return None

    candidates: list[Path] = []
    cv2_data = getattr(cv2, "data", None)
    haarcascades_dir = getattr(cv2_data, "haarcascades", None) if cv2_data else None
    if haarcascades_dir:
        candidates.append(Path(haarcascades_dir) / filename)

    repo_root = Path(__file__).resolve().parent.parent
    candidates.extend(
        [
            repo_root / "assets" / filename,
            Path(__file__).resolve().parent / filename,
        ]
    )

    for xml_path in candidates:
        if xml_path.exists():
            cascade = cascade_cls(str(xml_path))
            if cascade is not None and not cascade.empty():
                return cascade

    return None


_FACE_CASCADE = _load_cascade("haarcascade_frontalface_default.xml")
_EYE_CASCADE = _load_cascade("haarcascade_eye.xml")
_SMILE_CASCADE = _load_cascade("haarcascade_smile.xml")


def get_sharpness_metrics(
    gray_img: np.ndarray,
    grid_size: int = 4,
    patch_threshold: float = 100.0,
) -> tuple[float, float, float]:
    """Return (global_sharpness, median_patch_sharpness, blur_ratio)."""
    global_var = float(cv2.Laplacian(gray_img, cv2.CV_64F).var())  # pylint: disable=no-member

    h, w = gray_img.shape[:2]
    if h < grid_size * 8 or w < grid_size * 8:
        ratio = 1.0 if global_var < patch_threshold else 0.0
        return global_var, global_var, ratio

    patch_h = h // grid_size
    patch_w = w // grid_size
    patch_vars: list[float] = []

    for r in range(grid_size):
        for c in range(grid_size):
            y1 = r * patch_h
            y2 = (r + 1) * patch_h if r < grid_size - 1 else h
            x1 = c * patch_w
            x2 = (c + 1) * patch_w if c < grid_size - 1 else w
            patch = gray_img[y1:y2, x1:x2]
            patch_vars.append(float(cv2.Laplacian(patch, cv2.CV_64F).var()))  # pylint: disable=no-member

    arr = np.array(patch_vars, dtype=float)
    median_patch = float(np.median(arr))
    blur_ratio = float(np.mean(arr < patch_threshold))
    return global_var, median_patch, blur_ratio


def get_sharpness(gray_img: np.ndarray, grid_size: int = 4) -> float:
    """Backward-compatible sharpness helper."""
    global_var, median_patch, _ = get_sharpness_metrics(gray_img, grid_size=grid_size)
    return 0.5 * global_var + 0.5 * median_patch


def get_brightness(gray_img: np.ndarray) -> float:
    return float(gray_img.mean())


def get_overexposure_ratio(gray_img: np.ndarray, clip_value: int = 245) -> float:
    """Return fraction of pixels clipped near pure white."""
    return float(np.mean(gray_img >= clip_value))


def enhance_low_light_image(
    bgr_img: np.ndarray,
    clip_limit: float = 2.0,
    gamma: float = 1.25,
) -> np.ndarray:
    """Brighten underexposed photos safely using LAB CLAHE + gentle gamma."""
    lab = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2LAB)  # pylint: disable=no-member
    l_chan, a_chan, b_chan = cv2.split(lab)  # pylint: disable=no-member

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))  # pylint: disable=no-member
    l_eq = clahe.apply(l_chan)

    inv_gamma = 1.0 / max(gamma, 0.1)
    table = np.array(
        [((i / 255.0) ** inv_gamma) * 255 for i in range(256)],
        dtype=np.uint8,
    )
    l_final = cv2.LUT(l_eq, table)  # pylint: disable=no-member

    merged = cv2.merge((l_final, a_chan, b_chan))  # pylint: disable=no-member
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)  # pylint: disable=no-member


def get_face_and_expression_metrics(
    gray_img: np.ndarray,
    blur_threshold: float = 100.0,
) -> dict[str, Any]:
    """Detect faces, approximate eye visibility, and flag unusual expression/blink."""
    if _FACE_CASCADE is None or _FACE_CASCADE.empty():
        return {
            "faces": 0,
            "face_box": None,
            "face_sharpness": 0.0,
            "eyes_detected": 0,
            "smile_detected": False,
            "face_issue": False,
            "face_issue_reason": "",
        }

    faces = _FACE_CASCADE.detectMultiScale(
        gray_img,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30),
    )

    face_count = len(faces)
    if face_count == 0:
        return {
            "faces": 0,
            "face_box": None,
            "face_sharpness": 0.0,
            "eyes_detected": 0,
            "smile_detected": False,
            "face_issue": False,
            "face_issue_reason": "",
        }

    x, y, w, h = max(faces, key=lambda box: box[2] * box[3])
    face_box = (int(x), int(y), int(w), int(h))
    face_gray = gray_img[y : y + h, x : x + w]
    face_sharpness = float(cv2.Laplacian(face_gray, cv2.CV_64F).var())  # pylint: disable=no-member

    eyes_count = 0
    if _EYE_CASCADE is not None and not _EYE_CASCADE.empty():
        upper_face = face_gray[0 : max(1, int(h * 0.65)), :]
        eyes = _EYE_CASCADE.detectMultiScale(
            upper_face,
            scaleFactor=1.1,
            minNeighbors=4,
            minSize=(14, 14),
        )
        eyes_count = len(eyes)

    smile_detected = False
    if _SMILE_CASCADE is not None and not _SMILE_CASCADE.empty():
        lower_face = face_gray[int(h * 0.45) : h, :]
        smiles = _SMILE_CASCADE.detectMultiScale(
            lower_face,
            scaleFactor=1.4,
            minNeighbors=12,
            minSize=(20, 12),
        )
        smile_detected = len(smiles) > 0

    # Heuristic expression/eye check (side-profile/glasses par false flag ho sakta hai)
    reasons: list[str] = []
    if eyes_count == 0:
        reasons.append("eyes_not_clear")
    if face_sharpness < blur_threshold * 0.45:
        reasons.append("soft_face")

    half_w = w // 2
    if half_w > 10:
        left_half = face_gray[:, :half_w]
        right_half = cv2.flip(face_gray[:, w - half_w : w], 1)  # pylint: disable=no-member
        diff_ratio = float(
            np.mean(np.abs(left_half.astype(float) - right_half.astype(float))) / 255.0
        )
        if diff_ratio > 0.24 and not smile_detected:
            reasons.append("unusual_expression")

    return {
        "faces": face_count,
        "face_box": face_box,
        "face_sharpness": round(face_sharpness, 2),
        "eyes_detected": eyes_count,
        "smile_detected": smile_detected,
        "face_issue": len(reasons) > 0,
        "face_issue_reason": ", ".join(reasons),
    }


def get_face_metrics(gray_img: np.ndarray) -> tuple[int, float]:
    """Backward-compatible face helper."""
    info = get_face_and_expression_metrics(gray_img)
    return int(info["faces"]), float(info["face_sharpness"])


def score_image(
    image_path: str,
    blur_threshold: float = 100.0,
    low_light_threshold: float = 75.0,
) -> dict[str, Any] | None:
    image = cv2.imread(image_path)  # pylint: disable=no-member
    if image is None:
        return None

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)  # pylint: disable=no-member

    global_sharpness, median_patch, blur_ratio = get_sharpness_metrics(
        gray,
        grid_size=4,
        patch_threshold=blur_threshold,
    )
    sharpness = 0.5 * global_sharpness + 0.5 * median_patch
    brightness = get_brightness(gray)
    p10_brightness = float(np.percentile(gray, 10))
    highlight_ratio = get_overexposure_ratio(gray)
    is_overexposed = highlight_ratio >= 0.12

    expr_info = get_face_and_expression_metrics(gray, blur_threshold=blur_threshold)
    face_count = int(expr_info["faces"])
    face_sharpness = float(expr_info["face_sharpness"])

    # 1. Sharpness score (0 to 100)
    sharpness_score = min(100.0, (sharpness / 200.0) * 100.0)

    # 2. Brightness score (0 to 100)
    exposure_penalty = min(100.0, abs(brightness - 120.0) * 0.85)
    brightness_score = max(0.0, 100.0 - exposure_penalty)

    # 3. Face score (0 to 100)
    if face_count == 0:
        face_score = 50.0
    else:
        face_sharp_norm = min(100.0, (face_sharpness / 150.0) * 100.0)
        face_score = 0.7 * face_sharp_norm + 0.3 * 100.0

    # 4. Weighted Final Score (0 to 100)
    final_score = round(
        min(
            100.0,
            max(0.0, 0.40 * sharpness_score + 0.25 * brightness_score + 0.35 * face_score),
        ),
        2,
    )

    if final_score >= 80:
        category = "Excellent"
    elif final_score >= 60:
        category = "Good"
    elif final_score >= 40:
        category = "Average"
    else:
        category = "Poor"

    # Face ho ya na ho — blur kisi bhi photo mein detect ho
    standard_blur = (global_sharpness < blur_threshold * 1.35) and (blur_ratio >= 0.65)
    severe_blur = (median_patch < blur_threshold * 0.65) and (blur_ratio >= 0.75)
    bright_motion_blur = (
        brightness > 170.0
        and median_patch < blur_threshold * 2.5
        and blur_ratio >= 0.45
    )
    is_blur = standard_blur or severe_blur or bright_motion_blur

    # Low-light flag (mean cutoff + shadow/P10 check)
    is_low_light = (brightness < low_light_threshold) or (
        brightness < 140.0 and p10_brightness < 45.0
    )

    return {
        "sharpness": round(sharpness, 2),
        "global_sharpness": round(global_sharpness, 2),
        "median_patch": round(median_patch, 2),
        "blur_ratio": round(blur_ratio, 2),
        "brightness": round(brightness, 2),
        "p10_brightness": round(p10_brightness, 2),
        "highlight_ratio": round(highlight_ratio, 3),
        "is_overexposed": is_overexposed,
        "faces": face_count,
        "face_box": expr_info.get("face_box"),
        "face_sharpness": round(face_sharpness, 2),
        "eyes_detected": expr_info["eyes_detected"],
        "smile_detected": expr_info["smile_detected"],
        "face_issue": expr_info["face_issue"],
        "face_issue_reason": expr_info["face_issue_reason"],
        "final_score": final_score,
        "category": category,
        "is_blur": is_blur,
        "is_low_light": is_low_light,
    }


if __name__ == "__main__":
    sample_path = "images/photo_2.jpg"
    result = score_image(sample_path, blur_threshold=100.0)
    if result is None:
        print(f"Image not found: {sample_path}")
    else:
        print("Analysis Result:", result)