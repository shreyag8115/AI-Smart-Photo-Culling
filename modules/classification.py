"""Deep learning image quality scorer using a PyTorch CNN backbone."""

from __future__ import annotations

from importlib import import_module
from typing import Any


class CNNQualityClassifier:
    """Uses a pretrained PyTorch CNN to produce an AI visual-quality score (0-100)."""

    def __init__(self, weights_path: str | None = None) -> None:
        self._torch = import_module("torch")
        self._models = import_module("torchvision.models")
        self._image_mod = import_module("PIL.Image")

        self.device = "cuda" if self._torch.cuda.is_available() else "cpu"
        weights = self._models.MobileNet_V3_Small_Weights.DEFAULT
        self.model = self._models.mobilenet_v3_small(weights=weights).to(self.device)

        if weights_path:
            state_dict = self._torch.load(weights_path, map_location=self.device)
            self.model.load_state_dict(state_dict, strict=False)

        self.model.eval()
        self.transform = weights.transforms()

    def predict_quality(self, image_path: str) -> dict[str, Any] | None:
        try:
            with self._image_mod.open(image_path) as img:
                rgb_img = img.convert("RGB")
        except (OSError, ValueError, self._image_mod.DecompressionBombError):
            return None

        tensor = self.transform(rgb_img).unsqueeze(0).to(self.device)

        with self._torch.inference_mode():
            logits = self.model(tensor)
            probs = self._torch.softmax(logits, dim=-1)
            confidence = float(self._torch.max(probs).item())

        # Normalized 0-100 AI score from top-class confidence proxy
        ai_score = round(min(100.0, max(0.0, confidence * 450.0)), 2)

        if ai_score >= 75:
            ai_label = "High AI Clarity"
        elif ai_score >= 45:
            ai_label = "Moderate AI Clarity"
        else:
            ai_label = "Low AI Clarity"

        return {
            "ai_score": ai_score,
            "ai_label": ai_label,
            "confidence": round(confidence, 4),
            "device": self.device,
        }


if __name__ == "__main__":
    classifier = CNNQualityClassifier()
    test_path = "images/photo.jpg"
    res = classifier.predict_quality(test_path)
    if res is None:
        print(f"Could not analyze image: {test_path}")
    else:
        print("CNN Prediction:", res)