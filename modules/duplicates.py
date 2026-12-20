"""Utilities for detecting and grouping perceptually duplicate photos."""

from __future__ import annotations

from importlib import import_module
from typing import Any


def get_image_phash(image_path: str) -> Any | None:
    """Image ka perceptual hash nikalta hai taaki visually similar photos match ho sakein."""
    try:
        image_module = import_module("PIL.Image")
        imagehash_module = import_module("imagehash")
    except ImportError:
        return None

    try:
        with image_module.open(image_path) as img:
            return imagehash_module.phash(img.convert("RGB"))
    except (OSError, ValueError, image_module.DecompressionBombError):
        return None


def find_duplicate_groups(
    photo_records: list[dict], max_difference: int = 10
) -> list[list[dict]]:
    """
    photo_records: list of dicts with {'filename': str, 'phash': ImageHash, 'final_score': float}
    max_difference: jitna kam number, utni strict matching (0 = exact/very close).
    Har group ko 'final_score' ke hisaab se best photo pehle karke sort karta hai.
    """
    visited = set()
    groups = []

    for i, base in enumerate(photo_records):
        if i in visited or base.get("phash") is None:
            continue

        group = [base]
        visited.add(i)

        for j in range(i + 1, len(photo_records)):
            if j in visited or photo_records[j].get("phash") is None:
                continue

            hamming_diff = base["phash"] - photo_records[j]["phash"]
            if hamming_diff <= max_difference:
                group.append(photo_records[j])
                visited.add(j)

        if len(group) > 1:
            group.sort(key=lambda item: item.get("final_score", 0.0), reverse=True)
            groups.append(group)

    return groups


if __name__ == "__main__":
    sample_paths = [
        "images/face.jpg",
        "images/photo_2.jpg",
        "images/photo_dup.jpg",
        "images/photo.jpg",
    ]
    records = []

    for path in sample_paths:
        ph = get_image_phash(path)
        if ph is not None:
            records.append({
                "filename": path,
                "phash": ph,
                "final_score": 0.0,
            })

    duplicate_groups = find_duplicate_groups(records, max_difference=10)
    print("Total Duplicate Groups Found:", len(duplicate_groups))
    for idx, grp in enumerate(duplicate_groups, start=1):
        names = [item["filename"] for item in grp]
        print(f"Group {idx}: {names}")