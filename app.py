"""Streamlit dashboard for AI-Powered Smart Photo Culling System."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import tempfile
import zipfile

try:
    import streamlit as st  # type: ignore[import-not-found]  # pylint: disable=import-error
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "Streamlit is required to run this app. Install it with: pip install streamlit"
    ) from exc

from modules.classification import CNNQualityClassifier
from modules.duplicates import find_duplicate_groups, get_image_phash
from modules.image_scoring import enhance_low_light_image, score_image


st.set_page_config(page_title="Smart Photo Culling", layout="wide")
st.title(" AI-Smart Photo Culling System")
st.caption(
    "Batch photos analyze karo: Sharpness, Low-Light, Eyes/Expression, PyTorch CNN & Duplicates"
)


@st.cache_resource
def load_classifier() -> CNNQualityClassifier:
    return CNNQualityClassifier()


classifier = load_classifier()

with st.sidebar:
    st.header("Culling Settings")
    min_score = st.slider("Min Combined Score (Keepers)", 0.0, 100.0, 60.0, step=5.0)
    exclude_blur_from_keepers = st.checkbox("Exclude blur photos from Keepers", value=True)
    exclude_low_light = st.checkbox("Exclude low-light photos from Keepers", value=True)
    exclude_face_issue = st.checkbox("Exclude eyes/expression flagged photos", value=False)
    dedupe_keepers = st.checkbox("Keep only best photo per duplicate group", value=True)

    blur_threshold = st.slider(
        "Blur Sharpness Threshold (Lower = More Blur)", 20.0, 300.0, 100.0, step=10.0
    )
    low_light_threshold = st.slider(
        "Low-Light Brightness Cutoff", 30.0, 130.0, 75.0, step=5.0
    )
    dup_diff = st.slider("Duplicate Hash Threshold (Lower = Stricter)", 1, 20, 10)
    cnn_weight = st.slider("CNN AI Score Weight", 0.0, 0.5, 0.20, step=0.05)

uploaded_files = st.file_uploader(
    "Upload multiple photographs",
    type=["jpg", "jpeg", "png", "webp"],
    accept_multiple_files=True,
)


@st.cache_data(show_spinner=False)
def analyze_single_photo(
    filename: str,
    raw_bytes: bytes,
    blur_thresh: float,
    low_light_thresh: float,
) -> dict | None:
    ext = os.path.splitext(filename)[1] or ".jpg"
    digest = hashlib.sha256(raw_bytes).hexdigest()[:16]

    with tempfile.TemporaryDirectory() as tmp_dir:
        temp_path = os.path.join(tmp_dir, f"{digest}{ext}")
        with open(temp_path, "wb") as f:
            f.write(raw_bytes)

        cv_res = score_image(
            temp_path,
            blur_threshold=blur_thresh,
            low_light_threshold=low_light_thresh,
        )
        cnn_res = classifier.predict_quality(temp_path)
        phash = get_image_phash(temp_path)

        enhanced_bytes: bytes | None = None
        if cv_res is not None and cv_res.get("is_low_light"):
            import cv2  # pylint: disable=import-error

            bgr = cv2.imread(temp_path)  # pylint: disable=no-member
            if bgr is not None:
                fixed_bgr = enhance_low_light_image(bgr)
                ok, enc = cv2.imencode(  # pylint: disable=no-member
                    ".jpg", fixed_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92]  # pylint: disable=no-member
                )
                if ok:
                    enhanced_bytes = enc.tobytes()

    if cv_res is None:
        return None

    return {
        "filename": filename,
        "phash": phash,
        "phash_str": str(phash),
        "sharpness": cv_res["sharpness"],
        "blur_ratio": cv_res.get("blur_ratio", 0.0),
        "brightness": cv_res["brightness"],
        "faces": cv_res["faces"],
        "face_box": cv_res.get("face_box"),
        "eyes_detected": cv_res.get("eyes_detected", 0),
        "face_issue": bool(cv_res.get("face_issue", False)),
        "face_issue_reason": cv_res.get("face_issue_reason", ""),
        "cv_score": cv_res["final_score"],
        "ai_score": cnn_res["ai_score"] if cnn_res else 50.0,
        "ai_label": cnn_res["ai_label"] if cnn_res else "N/A",
        "is_blur": bool(cv_res.get("is_blur", False)),
        "is_low_light": bool(cv_res.get("is_low_light", False)),
        "enhanced_bytes": enhanced_bytes,
    }


def build_report_csv(rows: list[dict]) -> bytes:
    buffer = io.StringIO()
    fieldnames = [
        "filename",
        "final_score",
        "category",
        "is_blur",
        "is_low_light",
        "face_issue",
        "face_issue_reason",
        "is_duplicate_extra",
        "sharpness",
        "blur_ratio",
        "brightness",
        "faces",
        "eyes_detected",
        "ai_score",
        "ai_label",
        "phash",
    ]
    writer = csv.DictWriter(buffer, fieldnames=fieldnames)
    writer.writeheader()
    for r in rows:
        writer.writerow({
            "filename": r.get("filename", ""),
            "final_score": r.get("final_score", ""),
            "category": r.get("category", ""),
            "is_blur": r.get("is_blur", False),
            "is_low_light": r.get("is_low_light", False),
            "face_issue": r.get("face_issue", False),
            "face_issue_reason": r.get("face_issue_reason", ""),
            "is_duplicate_extra": r.get("is_duplicate_extra", False),
            "sharpness": r.get("sharpness", ""),
            "blur_ratio": r.get("blur_ratio", ""),
            "brightness": r.get("brightness", ""),
            "faces": r.get("faces", ""),
            "eyes_detected": r.get("eyes_detected", ""),
            "ai_score": r.get("ai_score", ""),
            "ai_label": r.get("ai_label", ""),
            "phash": r.get("phash_str", str(r.get("phash", ""))),
        })
    return buffer.getvalue().encode("utf-8")


def build_report_json(rows: list[dict]) -> bytes:
    payload = [
        {k: v for k, v in r.items() if k not in {"bytes", "phash", "enhanced_bytes"}}
        for r in rows
    ]
    return json.dumps(payload, indent=2).encode("utf-8")


def build_zip(items: list[dict]) -> bytes:
    zip_buffer = io.BytesIO()
    used_names: dict[str, int] = {}
    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for item in items:
            name = item["filename"]
            count = used_names.get(name, 0)
            if count > 0:
                stem, ext = os.path.splitext(name)
                name = f"{stem}_{count}{ext}"
            used_names[item["filename"]] = count + 1
            zf.writestr(name, item["bytes"])
    return zip_buffer.getvalue()


def build_face_crop_bytes(
    raw_bytes: bytes,
    box: tuple[int, int, int, int] | None,
) -> bytes | None:
    if not box:
        return None
    import cv2  # pylint: disable=import-error
    import numpy as np  # pylint: disable=import-error

    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)  # pylint: disable=no-member
    if img is None:
        return None

    h_img, w_img = img.shape[:2]
    x, y, w, h = box
    pad_x = int(w * 0.25)
    pad_y = int(h * 0.25)
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(w_img, x + w + pad_x)
    y2 = min(h_img, y + h + pad_y)

    crop = img[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    ok, enc = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 90])  # pylint: disable=no-member
    return enc.tobytes() if ok else None


def anchor_rank_key(r: dict) -> tuple:
    penalty = (
        (25.0 if r.get("is_blur") else 0.0)
        + (15.0 if r.get("is_low_light") else 0.0)
        + (15.0 if r.get("face_issue") else 0.0)
    )
    return (r["final_score"] - penalty, r["sharpness"], r.get("eyes_detected", 0))


def render_gallery_paginated(
    items: list[dict],
    page_size: int = 60,
    key_prefix: str = "gal",
) -> None:
    if not items:
        st.info("Is section mein abhi koi photo nahi hai.")
        return

    total_pages = max(1, (len(items) + page_size - 1) // page_size)
    page = st.number_input(
        "Page",
        min_value=1,
        max_value=total_pages,
        value=1,
        step=1,
        key=f"{key_prefix}_page",
    )
    start = (page - 1) * page_size
    end = start + page_size
    chunk = items[start:end]

    cols = st.columns(3)
    for i, item in enumerate(chunk):
        with cols[i % 3]:
            st.image(item["bytes"], width="stretch")
            tags = []
            if item["is_blur"]:
                tags.append("`BLUR`")
            if item["is_low_light"]:
                tags.append("`LOW_LIGHT`")
            if item["face_issue"]:
                tags.append("`FACE_ISSUE`")
            if item["is_duplicate_extra"]:
                tags.append("`DUP`")
            tag_str = f" | {' '.join(tags)}" if tags else ""
            st.markdown(
                f"**{item['filename']}** — `{item['final_score']}/100` (**{item['category']}**){tag_str}"
            )
            reason_txt = (
                f" | Reason: {item['face_issue_reason']}"
                if item["face_issue_reason"]
                else ""
            )
            st.caption(
                f"Sharpness: {item['sharpness']} | Blur Ratio: {item['blur_ratio']} | "
                f"Brightness: {item['brightness']} | Faces: {item['faces']} | "
                f"Eyes: {item['eyes_detected']} | CNN: {item['ai_score']} ({item['ai_label']}){reason_txt}"
            )


if uploaded_files:
    records: list[dict] = []
    progress = st.progress(0)

    for idx, file in enumerate(uploaded_files):
        raw_bytes = file.getvalue()
        analyzed = analyze_single_photo(
            file.name,
            raw_bytes,
            blur_threshold,
            low_light_threshold,
        )
        if analyzed is None:
            progress.progress((idx + 1) / len(uploaded_files))
            continue

        combined_score = round(
            min(
                100.0,
                max(
                    0.0,
                    (1.0 - cnn_weight) * analyzed["cv_score"] + cnn_weight * analyzed["ai_score"],
                ),
            ),
            2,
        )

        if combined_score >= 80:
            category = "Excellent"
        elif combined_score >= 60:
            category = "Good"
        elif combined_score >= 40:
            category = "Average"
        else:
            category = "Poor"

        records.append({
            **analyzed,
            "bytes": raw_bytes,
            "final_score": combined_score,
            "category": category,
            "is_duplicate_extra": False,
        })
        progress.progress((idx + 1) / len(uploaded_files))

    records.sort(key=lambda r: r["final_score"], reverse=True)
    dup_groups = find_duplicate_groups(records, max_difference=dup_diff)

    dup_extra_ids: set[int] = set()
    sorted_dup_groups: list[list[dict]] = []
    for grp in dup_groups:
        grp_sorted = sorted(grp, key=anchor_rank_key, reverse=True)
        sorted_dup_groups.append(grp_sorted)
        for extra in grp_sorted[1:]:
            extra["is_duplicate_extra"] = True
            dup_extra_ids.add(id(extra))

    blur_photos = [r for r in records if r["is_blur"]]
    low_light_photos = [r for r in records if r["is_low_light"]]
    face_issue_photos = [r for r in records if r["face_issue"]]

    keepers = [
        r
        for r in records
        if r["final_score"] >= min_score
        and (not exclude_blur_from_keepers or not r["is_blur"])
        and (not exclude_low_light or not r["is_low_light"])
        and (not exclude_face_issue or not r["face_issue"])
        and (not dedupe_keepers or id(r) not in dup_extra_ids)
    ]

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Total Photos", len(records))
    m2.metric("Keepers", len(keepers))
    m3.metric("Blur", len(blur_photos))
    m4.metric("Low Light", len(low_light_photos))
    m5.metric("Eyes/Expr Issue", len(face_issue_photos))
    m6.metric("Duplicates", len(dup_extra_ids))

    tab_all, tab_keepers, tab_blur, tab_low, tab_face, tab_dups = st.tabs([
        f"All Ranked ({len(records)})",
        f"Keepers ({len(keepers)})",
        f"Blurry ({len(blur_photos)})",
        f"Low Light ({len(low_light_photos)})",
        f"Eyes/Expr ({len(face_issue_photos)})",
        f"Duplicates ({len(sorted_dup_groups)})",
    ])

    with tab_all:
        render_gallery_paginated(records, page_size=60, key_prefix="all")
        c1, c2 = st.columns(2)
        with c1:
            st.download_button(
                "Download Report (CSV)",
                data=build_report_csv(records),
                file_name="photo_culling_report.csv",
                mime="text/csv",
                key="dl_report_csv",
            )
        with c2:
            st.download_button(
                "Download Report (JSON)",
                data=build_report_json(records),
                file_name="photo_culling_report.json",
                mime="application/json",
                key="dl_report_json",
            )

    with tab_keepers:
        render_gallery_paginated(keepers, page_size=60, key_prefix="keepers")
        if keepers:
            st.download_button(
                "Download Keepers ZIP",
                data=build_zip(keepers),
                file_name="smart_culled_keepers.zip",
                mime="application/zip",
                key="dl_keepers_zip",
            )

    with tab_blur:
        st.subheader(f"Total Blur Photos Detected: {len(blur_photos)}")
        render_gallery_paginated(blur_photos, page_size=60, key_prefix="blur")
        if blur_photos:
            st.download_button(
                "Download Blur Review ZIP",
                data=build_zip(blur_photos),
                file_name="blur_review_photos.zip",
                mime="application/zip",
                key="dl_blur_zip",
            )

    with tab_low:
        st.subheader(f"Total Low-Light Photos Detected: {len(low_light_photos)}")
        show_fixed = st.checkbox("Show auto-fixed brightness preview", value=True, key="show_fixed_low")
        if low_light_photos:
            for item in low_light_photos[:60]:
                c_orig, c_fix = st.columns(2)
                with c_orig:
                    st.image(item["bytes"], width="stretch")
                    st.caption(f"Original: {item['filename']} (Brightness: {item['brightness']})")
                with c_fix:
                    fixed_img = item.get("enhanced_bytes") or item["bytes"]
                    if show_fixed:
                        st.image(fixed_img, width="stretch")
                        st.caption("Auto-Fixed (LAB CLAHE + Gamma)")

            d1, d2 = st.columns(2)
            with d1:
                st.download_button(
                    "Download Original Low-Light ZIP",
                    data=build_zip(low_light_photos),
                    file_name="low_light_photos.zip",
                    mime="application/zip",
                    key="dl_low_orig_zip",
                )
            fixed_items = [
                {**it, "bytes": it["enhanced_bytes"], "filename": f"fixed_{it['filename']}"}
                for it in low_light_photos
                if it.get("enhanced_bytes")
            ]
            if fixed_items:
                with d2:
                    st.download_button(
                        "Download Auto-Fixed Low-Light ZIP",
                        data=build_zip(fixed_items),
                        file_name="low_light_fixed.zip",
                        mime="application/zip",
                        key="dl_low_fixed_zip",
                    )
        else:
            st.info("Is section mein abhi koi photo nahi hai.")

    with tab_face:
        st.subheader(f"Total Eyes / Expression Flagged Photos: {len(face_issue_photos)}")
        if face_issue_photos:
            crop_cols = st.columns(4)
            shown = 0
            for item in face_issue_photos[:24]:
                crop_bytes = build_face_crop_bytes(item["bytes"], item.get("face_box"))
                if crop_bytes:
                    with crop_cols[shown % 4]:
                        st.image(crop_bytes, width="stretch")
                        st.caption(
                            f"{item['filename']} | Eyes: {item['eyes_detected']} | "
                            f"{item.get('face_issue_reason') or 'flagged'}"
                        )
                    shown += 1

        render_gallery_paginated(face_issue_photos, page_size=60, key_prefix="face")
        if face_issue_photos:
            st.download_button(
                "Download Eyes/Expr Review ZIP",
                data=build_zip(face_issue_photos),
                file_name="eyes_expression_review.zip",
                mime="application/zip",
                key="dl_eyes_expr_zip",
            )

    with tab_dups:
        if not sorted_dup_groups:
            st.info("Koi duplicate group nahi mila.")
        for g_idx, grp in enumerate(sorted_dup_groups, start=1):
            st.subheader(f"Duplicate Group {g_idx} (Best photo pehle ranked hai)")
            render_gallery_paginated(grp, page_size=12, key_prefix=f"dup_{g_idx}")