"""Stage 3 Analyze workflow engine reusing existing src/ ML, knowledge, and report modules."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw

from frontend.config import (
    CONFIDENCE_THRESHOLD_CALIBRATED,
    MAX_UPLOAD_MB,
    PROVISIONAL_CONFIDENCE_THRESHOLD,
    SUPPORTED_IMAGE_FORMATS,
    TISSUE_CLASSES,
)
from src.knowledge.loader import CLASS_NAMES, TissueKnowledgeEntry, get_tissue_knowledge
from src.anomaly.detector import ClassConditionalKNN
from src.registry.model_registry import DEFAULT_REGISTRY_ROOT, list_models, load_model
from src.report.generator import render_markdown_report
from src.report.templates import (
    AnalysisReportData,
    ImageSummary,
    ModelSummary,
    UnusualPatternSummary,
    VisualExplanationsSummary,
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

MIN_IMAGE_DIM = 64
MAX_IMAGE_DIM = 8192
PATCH_SIZE = 224
MAX_GRID_PATCHES = 64
LOW_VARIANCE_STD_CUTOFF = 5.0
SATURATED_PIXEL_RATIO_CUTOFF = 0.98

_CLASS_NAME_BY_CODE = {item.code: item.name for item in TISSUE_CLASSES}


@dataclass(frozen=True)
class ValidatedSpecimen:
    filename: str
    image_rgb: Image.Image
    width: int
    height: int
    original_mode: str
    converted_to_rgb: bool
    file_size_bytes: int
    sha256: str
    quality_warnings: tuple[str, ...]
    blocking_quality_issues: tuple[str, ...]


@dataclass(frozen=True)
class PatchTile:
    index: int
    row: int
    col: int
    box: tuple[int, int, int, int]
    image: Image.Image


@dataclass(frozen=True)
class PatchGridResult:
    analysis_mode: str
    rows: int
    cols: int
    tiles: tuple[PatchTile, ...]
    overlay_image: Image.Image | None
    note: str


@dataclass(frozen=True)
class ModelCapability:
    model_name: str
    version: str
    model_type: str
    registry_path: Path
    available: bool
    unavailable_reason: str | None
    preprocess: dict[str, Any]
    supports_gradcam: bool
    anomaly_detector_path: Path | None
    anomaly_thresholds_path: Path | None
    similar_embeddings_path: Path | None


@dataclass(frozen=True)
class PatchPrediction:
    index: int
    row: int
    col: int
    box: tuple[int, int, int, int]
    predicted_code: str
    confidence: float


@dataclass(frozen=True)
class AnalyzeOutcome:
    specimen: ValidatedSpecimen
    patch_grid: PatchGridResult
    report: AnalysisReportData
    markdown_report: str
    gradcam_image: Image.Image | None = None
    anomaly_heatmap_image: Image.Image | None = None
    patch_predictions: tuple[PatchPrediction, ...] = ()
    patch_anomalies: tuple[tuple[int, float, bool], ...] = ()
    similar_patch_images: tuple[tuple[str, Image.Image], ...] = ()
    viewer_modes_available: dict[str, bool] = field(default_factory=dict)
    viewer_mode_notes: dict[str, str] = field(default_factory=dict)


def _normalize_to_rgb(image: Image.Image) -> tuple[Image.Image, bool]:
    """Convert any PIL image mode (including 16-bit TIFF or grayscale) safely to 8-bit RGB."""
    original_mode = image.mode
    if original_mode == "RGB":
        return image.copy(), False
    if original_mode in ("I;16", "I;16L", "I;16B", "I", "F"):
        arr = np.asarray(image, dtype=np.float32)
        if arr.size == 0:
            raise ValueError("Image array is empty.")
        lo, hi = float(arr.min()), float(arr.max())
        scaled = ((arr - lo) / (hi - lo) * 255.0) if hi > lo else np.zeros_like(arr)
        uint8_img = Image.fromarray(np.clip(scaled, 0, 255).astype(np.uint8), mode="L")
        return uint8_img.convert("RGB"), True
    return image.convert("RGB"), True


def _assess_image_quality(rgb_image: Image.Image) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Run lightweight, deterministic image quality and tissue-likeness checks."""
    warnings: list[str] = []
    blocking: list[str] = []
    width, height = rgb_image.size

    if width < MIN_IMAGE_DIM or height < MIN_IMAGE_DIM:
        msg = f"Image dimensions ({width}x{height} px) are below the {MIN_IMAGE_DIM}x{MIN_IMAGE_DIM} px minimum."
        warnings.append(msg)
        blocking.append(msg)

    gray = np.asarray(rgb_image.convert("L"), dtype=np.float32)
    pixel_std = float(gray.std())
    if pixel_std < LOW_VARIANCE_STD_CUTOFF:
        msg = f"Very low pixel variance (std={pixel_std:.2f}); image does not resemble H&E tissue."
        warnings.append(msg)
        blocking.append(msg)

    saturated_ratio = float(np.mean((gray >= 250.0) | (gray <= 5.0)))
    if saturated_ratio > SATURATED_PIXEL_RATIO_CUTOFF:
        msg = f"{saturated_ratio * 100:.1f}% of pixels are near-white or near-black (no evaluable tissue)."
        warnings.append(msg)
        blocking.append(msg)

    aspect = max(width, height) / max(1, min(width, height))
    if aspect > 4.0:
        warnings.append(f"Unusual aspect ratio ({aspect:.1f}:1); patch-grid coverage may include overlap.")

    return tuple(warnings), tuple(blocking)


def validate_uploaded_image(
    filename: str,
    raw_bytes: bytes,
    max_upload_mb: int = MAX_UPLOAD_MB,
) -> tuple[ValidatedSpecimen | None, str | None]:
    """Validate file format, size, readability, dimensions, and basic tissue quality."""
    clean_name = Path(filename or "specimen").name
    ext = Path(clean_name).suffix.lower().lstrip(".")
    if not raw_bytes:
        return None, "Uploaded file is empty."
    if ext not in SUPPORTED_IMAGE_FORMATS:
        return None, f"Unsupported file format '.{ext or 'unknown'}'. Upload PNG, JPG, or TIF."
    max_bytes = max_upload_mb * 1024 * 1024
    if len(raw_bytes) > max_bytes:
        return None, f"File size ({len(raw_bytes) / (1024 * 1024):.1f} MB) exceeds the {max_upload_mb} MB limit."

    try:
        with Image.open(BytesIO(raw_bytes)) as check_img:
            check_img.verify()
        with Image.open(BytesIO(raw_bytes)) as opened:
            opened.load()
            width, height = opened.size
            if width <= 0 or height <= 0:
                return None, "Image has invalid dimensions."
            if width > MAX_IMAGE_DIM or height > MAX_IMAGE_DIM:
                return None, f"Image dimensions ({width}x{height} px) exceed the {MAX_IMAGE_DIM} px maximum."
            original_mode = opened.mode
            rgb_image, converted = _normalize_to_rgb(opened)
    except Exception:
        return None, "Image could not be decoded. Upload a valid, non-corrupt PNG, JPG, or TIF file."

    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    warnings, blocking = _assess_image_quality(rgb_image)
    if converted:
        warnings = (f"Converted color mode {original_mode} to RGB.",) + warnings

    return (
        ValidatedSpecimen(
            filename=clean_name,
            image_rgb=rgb_image,
            width=width,
            height=height,
            original_mode=original_mode,
            converted_to_rgb=converted,
            file_size_bytes=len(raw_bytes),
            sha256=sha256,
            quality_warnings=warnings,
            blocking_quality_issues=blocking,
        ),
        None,
    )


def _axis_positions(length: int, tile: int, count: int) -> list[int]:
    if count <= 1 or length <= tile:
        return [0]
    span = length - tile
    return [int(round(i * span / (count - 1))) for i in range(count)]


def _render_patch_grid_overlay(rgb_image: Image.Image, tiles: tuple[PatchTile, ...]) -> Image.Image:
    """Draw subtle teal patch boundaries and tile indices on a specimen copy."""
    canvas = rgb_image.copy().convert("RGBA")
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    line_width = max(2, min(rgb_image.size) // 240)

    for tile in tiles:
        x0, y0, x1, y1 = tile.box
        draw.rectangle([x0, y0, x1 - 1, y1 - 1], outline=(20, 184, 166, 215), width=line_width)
        tag = f"P{tile.index:02d}"
        draw.rectangle([x0 + 3, y0 + 3, x0 + 34, y0 + 18], fill=(7, 11, 14, 185))
        draw.text((x0 + 6, y0 + 5), tag, fill=(45, 212, 191, 255))

    return Image.alpha_composite(canvas, overlay).convert("RGB")


def build_patch_grid(
    rgb_image: Image.Image,
    patch_size: int = PATCH_SIZE,
    max_patches: int = MAX_GRID_PATCHES,
) -> PatchGridResult:
    """Follow PROJECT.md Section 9.2: native 224x224 patch vs whole-image + 224x224 patch grid."""
    width, height = rgb_image.size
    if width == patch_size and height == patch_size:
        tile = PatchTile(1, 0, 0, (0, 0, width, height), rgb_image.copy())
        return PatchGridResult(
            analysis_mode="single_patch_224",
            rows=1,
            cols=1,
            tiles=(tile,),
            overlay_image=None,
            note="Native 224x224 patch; patch-grid tiling is not required.",
        )

    if width < patch_size or height < patch_size:
        return PatchGridResult(
            analysis_mode="resized_small_image",
            rows=0,
            cols=0,
            tiles=(),
            overlay_image=None,
            note=f"Image ({width}x{height} px) is smaller than 224x224 px; whole-image resize applies.",
        )

    cols = max(1, math.ceil(width / patch_size))
    rows = max(1, math.ceil(height / patch_size))
    while rows * cols > max_patches:
        if cols >= rows and cols > 1:
            cols -= 1
        elif rows > 1:
            rows -= 1
        else:
            break

    xs = _axis_positions(width, patch_size, cols)
    ys = _axis_positions(height, patch_size, rows)
    tiles: list[PatchTile] = []
    idx = 1
    for r_idx, y0 in enumerate(ys):
        for c_idx, x0 in enumerate(xs):
            box = (x0, y0, x0 + patch_size, y0 + patch_size)
            tiles.append(PatchTile(idx, r_idx, c_idx, box, rgb_image.crop(box)))
            idx += 1

    tile_tuple = tuple(tiles)
    overlay = _render_patch_grid_overlay(rgb_image, tile_tuple)
    return PatchGridResult(
        analysis_mode="whole_image_and_patch_grid",
        rows=rows,
        cols=cols,
        tiles=tile_tuple,
        overlay_image=overlay,
        note=f"Generated {len(tile_tuple)} covering 224x224 patches ({rows}x{cols} grid) alongside whole-image resize.",
    )


def _read_json(path: Path) -> dict[str, Any]:
    try:
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}
    return {}


def inspect_registered_models(
    registry_root: str | Path = DEFAULT_REGISTRY_ROOT,
    embeddings_dir: str | Path | None = None,
) -> list[ModelCapability]:
    """Inspect all registered models and verify weights, runtime, anomaly, and embedding readiness."""
    try:
        entries = list_models(registry_root)
    except Exception:
        return []

    project_root = Path(__file__).resolve().parents[2]
    emb_dir = Path(embeddings_dir) if embeddings_dir else project_root / "embeddings"
    train_emb_path = emb_dir / "train.npz"
    similar_path = train_emb_path if train_emb_path.is_file() else None

    # Check TensorFlow availability without importing it: importing TF hangs
    # on this machine because Windows Application Control blocks the DLL.
    # find_spec only checks if the package is importable on disk, not whether
    # the DLL actually loads.
    import platform
    has_tf = importlib.util.find_spec("tensorflow") is not None
    has_hf = importlib.util.find_spec("huggingface_hub") is not None
    has_hf_token = bool(os.environ.get("HF_TOKEN"))

    capabilities: list[ModelCapability] = []
    for entry in entries:
        reg_path = Path(entry["registry_path"])
        name = str(entry.get("model", ""))
        version = str(entry.get("version", ""))
        model_type = str(entry.get("model_type", ""))
        weights_file = str(entry.get("weights_file", ""))
        weights_path = reg_path / weights_file if weights_file else reg_path / "missing"
        preprocess = _read_json(reg_path / "preprocess.json")

        detector_file = reg_path / "anomaly" / "detector.npz"
        thresholds_file = reg_path / "anomaly" / "thresholds.json"
        detector_path = detector_file if detector_file.is_file() else None
        thresholds_path = thresholds_file if thresholds_file.is_file() else None

        available = True
        reason: str | None = None
        if not weights_path.is_file():
            available = False
            reason = f"Weights file missing: {weights_file or 'unknown'}."
        elif model_type == "embedding_classifier":
            if not (has_tf and has_hf):
                available = False
                reason = "Path Foundation requires the isolated TensorFlow environment (tensorflow + huggingface-hub)."
            elif not has_hf_token:
                available = False
                reason = "HF_TOKEN environment variable is required to load gated google/path-foundation."
        elif model_type == "cnn":
            if not entry.get("model_module") or not entry.get("model_class"):
                available = False
                reason = "CNN metadata is missing model_module or model_class."
        else:
            available = False
            reason = f"Unsupported model_type '{model_type}'."

        supports_gradcam = model_type == "cnn" and name in {"custom-cnn", "convnext-tiny"}
        capabilities.append(
            ModelCapability(
                model_name=name,
                version=version,
                model_type=model_type,
                registry_path=reg_path,
                available=available,
                unavailable_reason=reason,
                preprocess=preprocess,
                supports_gradcam=supports_gradcam,
                anomaly_detector_path=detector_path,
                anomaly_thresholds_path=thresholds_path,
                similar_embeddings_path=similar_path,
            )
        )
    return capabilities


def _build_cnn_transform(preprocess: dict[str, Any]):
    from src.data.dataset import build_eval_transform

    size = int(preprocess.get("resize", PATCH_SIZE))
    raw_mean = preprocess.get("mean", IMAGENET_MEAN)
    raw_std = preprocess.get("std", IMAGENET_STD)
    mean = tuple(float(v) for v in raw_mean) if len(raw_mean) == 3 else IMAGENET_MEAN
    std = tuple(float(v) for v in raw_std) if len(raw_std) == 3 else IMAGENET_STD
    return build_eval_transform(size=size, mean=mean, std=std)


def _extract_cnn_features(
    model: Any, input_tensor: Any, device: str
) -> np.ndarray:
    """Extract penultimate-layer features from a CNN model for anomaly scoring.

    For CustomCNN: output of AdaptiveAvgPool2d after final_conv (256-d).
    For ConvNeXt-Tiny: output of model.avgpool before classifier (768-d).
    """
    model.eval()
    model.to(device)

    with torch.inference_mode():
        # CustomCNN path
        if hasattr(model, "features") and hasattr(model, "pool"):
            x = input_tensor
            for block in model.features:
                x = block(x)
            x = torch.relu(model.final_conv(x))
            x = model.pool(x)
            feat = torch.flatten(x, 1)
        # ConvNeXt-Tiny path
        elif hasattr(model, "features") and hasattr(model, "classifier"):
            x = model.features(input_tensor)
            if hasattr(model, "avgpool"):
                x = model.avgpool(x)
            feat = torch.flatten(x, 1)
        else:
            raise ValueError(f"Unknown CNN architecture: {type(model).__name__}")

    return feat.cpu().numpy().astype(np.float32)


def _load_cnn_anomaly_detector(
    model_name: str, version: str, registry_root: str | Path
) -> tuple[ClassConditionalKNN | None, dict[str, float] | None]:
    """Load a CNN anomaly detector and thresholds if artefacts exist."""
    from src.registry.model_registry import model_version_dir

    version_dir = Path(registry_root) / model_name / version
    detector_path = version_dir / "anomaly" / "detector.npz"
    thresholds_path = version_dir / "anomaly" / "thresholds.json"

    if not detector_path.is_file() or not thresholds_path.is_file():
        return None, None

    try:
        import json

        detector = ClassConditionalKNN.load(detector_path)
        thresholds = json.loads(thresholds_path.read_text(encoding="utf-8"))
        # thresholds keys are class names; convert to class indices
        index_thresholds: dict[int, float] = {}
        for code, value in thresholds.items():
            if code in CLASS_NAMES:
                index_thresholds[CLASS_NAMES.index(code)] = float(value)
        return detector, index_thresholds
    except Exception:
        return None, None


def _blend_heatmap(image: Image.Image, heatmap: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Overlay a normalized [0, 1] heatmap onto an RGB PIL image using matplotlib colormap."""
    import matplotlib

    cmap = matplotlib.colormaps["jet"]
    resized = (
        np.asarray(
            Image.fromarray(np.clip(heatmap * 255.0, 0, 255).astype(np.uint8)).resize(
                image.size, Image.Resampling.BILINEAR
            ),
            dtype=np.float32,
        )
        / 255.0
    )
    colored = (cmap(resized)[..., :3] * 255.0).astype(np.float32)
    base = np.asarray(image.convert("RGB"), dtype=np.float32)
    blended = np.clip((1.0 - alpha) * base + alpha * colored, 0, 255).astype(np.uint8)
    return Image.fromarray(blended, mode="RGB")


def _compute_gradcam_safely(
    model: Any,
    input_tensor: Any,
    class_index: int,
    base_image: Image.Image,
) -> tuple[Image.Image | None, str]:
    """Run existing src.explain.gradcam.GradCAM while safely removing hooks afterward without modifying src/."""
    from src.explain.gradcam import GradCAM

    target = getattr(model, "final_conv", None)
    if target is None and hasattr(model, "features"):
        target = model.features[-1]
    if target is None:
        return None, "Target convolutional layer not found for Grad-CAM."

    before_fwd = set(target._forward_hooks.keys())
    before_bwd = set(target._backward_hooks.keys())
    try:
        gradcam = GradCAM(model, target)
        heatmap = gradcam.generate(input_tensor, class_index=class_index)
        overlay = _blend_heatmap(base_image, heatmap)
        return overlay, "Computed on target CNN convolutional feature map."
    except Exception as exc:
        return None, f"Grad-CAM failed safely: {type(exc).__name__}."
    finally:
        for key in list(target._forward_hooks.keys()):
            if key not in before_fwd:
                target._forward_hooks.pop(key, None)
        for key in list(target._backward_hooks.keys()):
            if key not in before_bwd:
                target._backward_hooks.pop(key, None)


def evaluate_confidence_gate(
    predicted_code: str,
    confidence: float,
    confidence_threshold: float,
    blocking_quality_issues: tuple[str, ...],
) -> tuple[str, tuple[str, ...]]:
    """Apply PROJECT.md Section 9.2 Rule 7 'Unable to assess' gating."""
    reasons: list[str] = list(blocking_quality_issues)
    if predicted_code == "BACK":
        reasons.append("Predicted class is BACK (background / no tissue).")
    if confidence < confidence_threshold:
        reasons.append(
            f"Top class probability ({confidence * 100:.1f}%) is below the {confidence_threshold:.2f} confidence cutoff."
        )
    if reasons:
        return "unable_to_assess", tuple(reasons)
    return "assessed", ()


def run_analyze_pipeline(
    specimen: ValidatedSpecimen,
    selected_model: ModelCapability | None,
    *,
    confidence_threshold: float = PROVISIONAL_CONFIDENCE_THRESHOLD,
    registry_root: str | Path = DEFAULT_REGISTRY_ROOT,
    is_demo_preview: bool = False,
    knowledge_path: str | Path | None = None,
) -> AnalyzeOutcome:
    """Run the complete Stage 3 Analyze workflow using only genuinely available artefacts."""
    analysis_id = f"CV-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6].upper()}"
    timestamp_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")

    patch_grid = build_patch_grid(specimen.image_rgb)
    image_summary = ImageSummary(
        filename=specimen.filename,
        width=specimen.width,
        height=specimen.height,
        original_mode=specimen.original_mode,
        converted_to_rgb=specimen.converted_to_rgb,
        file_size_bytes=specimen.file_size_bytes,
        sha256=specimen.sha256,
        analysis_mode=patch_grid.analysis_mode,
        patch_count=len(patch_grid.tiles),
        grid_rows=patch_grid.rows,
        grid_cols=patch_grid.cols,
        quality_warnings=specimen.quality_warnings,
    )

    gradcam_image: Image.Image | None = None
    anomaly_heatmap_image: Image.Image | None = None
    patch_predictions: list[PatchPrediction] = []
    patch_anomalies: list[tuple[int, float, bool]] = []
    predicted_code: str | None = None
    predicted_name: str | None = None
    confidence: float | None = None
    probabilities: dict[str, float] | None = None
    inference_ms: float | None = None
    knowledge_entry: TissueKnowledgeEntry | None = None

    gradcam_note = "Unavailable (requires a registered CNN model)."
    anomaly_note = "Unavailable — no calibrated anomaly detector available for this model."
    similar_note = "Unavailable (requires Path Foundation embeddings and training reference archive)."
    unusual_summary = UnusualPatternSummary()

    # Case 1: No registered or loadable model available
    if selected_model is None or not selected_model.available:
        reason = (
            selected_model.unavailable_reason
            if selected_model is not None and selected_model.unavailable_reason
            else "No trained models are registered in experiments/models/."
        )
        model_summary = ModelSummary(
            model_name=selected_model.model_name if selected_model else None,
            model_version=selected_model.version if selected_model else None,
            model_type=selected_model.model_type if selected_model else None,
            available=False,
            unavailable_reason=reason,
        )
        assessment_status = "unable_to_assess" if specimen.blocking_quality_issues else "model_unavailable"
        unable_reasons = specimen.blocking_quality_issues
    else:
        # Case 2: Genuine model execution (CNN supported in PyTorch environment)
        model_summary = ModelSummary(
            model_name=selected_model.model_name,
            model_version=selected_model.version,
            model_type=selected_model.model_type,
            available=True,
        )
        try:
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
            loaded = load_model(
                selected_model.model_name,
                selected_model.version,
                device=device,
                registry_root=registry_root,
            )

            if selected_model.model_type == "cnn":
                transform = _build_cnn_transform(selected_model.preprocess)
                whole_tensor = transform(specimen.image_rgb).unsqueeze(0).to(device)

                started = time.perf_counter()
                with torch.inference_mode():
                    logits = loaded(whole_tensor)
                    probs_arr = torch.softmax(logits, dim=1).cpu().numpy()[0]
                inference_ms = (time.perf_counter() - started) * 1000.0

                top_index = int(np.argmax(probs_arr))
                predicted_code = CLASS_NAMES[top_index]
                predicted_name = _CLASS_NAME_BY_CODE.get(predicted_code, predicted_code)
                confidence = float(probs_arr[top_index])
                probabilities = {code: float(probs_arr[i]) for i, code in enumerate(CLASS_NAMES)}

                # Patch-grid inference for non-224x224 tiled images
                if patch_grid.analysis_mode == "whole_image_and_patch_grid" and patch_grid.tiles:
                    batch = torch.stack([transform(tile.image) for tile in patch_grid.tiles]).to(device)
                    with torch.inference_mode():
                        tile_probs = torch.softmax(loaded(batch), dim=1).cpu().numpy()
                    for tile, row_probs in zip(patch_grid.tiles, tile_probs):
                        tile_idx = int(np.argmax(row_probs))
                        patch_predictions.append(
                            PatchPrediction(
                                index=tile.index,
                                row=tile.row,
                                col=tile.col,
                                box=tile.box,
                                predicted_code=CLASS_NAMES[tile_idx],
                                confidence=float(row_probs[tile_idx]),
                            )
                        )

                assessment_status, unable_reasons = evaluate_confidence_gate(
                    predicted_code,
                    confidence,
                    confidence_threshold,
                    specimen.blocking_quality_issues,
                )

                if selected_model.supports_gradcam:
                    gradcam_image, gradcam_note = _compute_gradcam_safely(
                        loaded,
                        whole_tensor.detach().clone(),
                        top_index,
                        specimen.image_rgb,
                    )
                else:
                    gradcam_note = "Grad-CAM applies only to supported CNN architectures."

                similar_note = "Similar training patches apply to Path Foundation embedding models."
                # CNN anomaly detection: load detector + thresholds if artefacts exist
                detector, index_thresholds = _load_cnn_anomaly_detector(
                    selected_model.model_name,
                    selected_model.version,
                    registry_root,
                )
                if detector is not None and index_thresholds is not None:
                    # Score whole image
                    whole_feat = _extract_cnn_features(loaded, whole_tensor, device)
                    whole_pred = np.asarray([top_index], dtype=np.int64)
                    whole_scores = detector.score(whole_feat, whole_pred)
                    whole_threshold = index_thresholds.get(top_index, 0.0)
                    whole_flagged = bool(whole_scores[0] > whole_threshold)

                    # Score patch grid tiles if present
                    patch_anomalies: list[tuple[int, float, bool]] = []
                    if (
                        patch_grid.analysis_mode == "whole_image_and_patch_grid"
                        and patch_grid.tiles
                    ):
                        patch_tensors = torch.stack(
                            [transform(tile.image) for tile in patch_grid.tiles]
                        ).to(device)
                        patch_feats = _extract_cnn_features(loaded, patch_tensors, device)
                        patch_preds = model_preds_tile = None
                        # Predict patch classes
                        with torch.inference_mode():
                            patch_logits = loaded(patch_tensors)
                            patch_preds = torch.argmax(patch_logits, dim=1).cpu().numpy()
                        patch_scores = detector.score(patch_feats, patch_preds)
                        for tile, score, pred_idx in zip(
                            patch_grid.tiles, patch_scores, patch_preds
                        ):
                            thr = index_thresholds.get(int(pred_idx), 0.0)
                            patch_anomalies.append(
                                (tile.index, float(score), bool(score > thr))
                            )
                        flagged_patch_count = sum(1 for _, _, f in patch_anomalies if f)
                    else:
                        flagged_patch_count = int(whole_flagged)

                    anomaly_score = float(whole_scores[0])
                    anomaly_flagged = whole_flagged
                    anomaly_status = "available"
                    anomaly_note = (
                        f"CNN k-NN anomaly score: {anomaly_score:.4f} "
                        f"(threshold: {whole_threshold:.4f}). "
                        f"{'Unusual pattern flagged.' if anomaly_flagged else 'Within threshold.'}"
                        + (
                            f" {flagged_patch_count} patch(es) flagged in grid."
                            if flagged_patch_count
                            else ""
                        )
                    )
                    unusual_summary = UnusualPatternSummary(
                        status=anomaly_status,
                        score=anomaly_score,
                        threshold=whole_threshold,
                        is_flagged=anomaly_flagged,
                        flagged_patch_count=flagged_patch_count,
                        total_patches=(
                            len(patch_grid.tiles)
                            if patch_grid.analysis_mode == "whole_image_and_patch_grid"
                            else 1
                        ),
                    )
                    # Generate anomaly heatmap from per-patch scores
                    if patch_grid.tiles:
                        img_arr = np.asarray(specimen.image_rgb, dtype=np.float32)
                        heatmap = np.zeros((img_arr.shape[0], img_arr.shape[1]), dtype=np.float32)
                        score_by_index = {idx: score for idx, score, _ in patch_anomalies}
                        if patch_grid.analysis_mode == "whole_image_and_patch_grid":
                            for tile in patch_grid.tiles:
                                score = score_by_index.get(tile.index, 0.0)
                                left, top, right, bottom = tile.box
                                heatmap[top:bottom, left:right] = score
                        else:
                            # single_patch_224 or resized_small_image: whole-image score
                            heatmap[:] = float(anomaly_score)
                        if heatmap.max() > 0:
                            heatmap = heatmap / heatmap.max()
                        anomaly_heatmap_image = _blend_heatmap(specimen.image_rgb, heatmap)
                else:
                    anomaly_note = (
                        "Unavailable — unusual-pattern scoring requires a calibrated "
                        "k-NN detector (detector.npz + thresholds.json) in the model's "
                        "anomaly/ folder."
                    )
                    unusual_summary = UnusualPatternSummary(
                        status="unavailable",
                        unavailable_reason=anomaly_note,
                    )
                if assessment_status == "assessed":
                    knowledge_entry = get_tissue_knowledge(predicted_code, path=knowledge_path)
            else:
                model_summary = ModelSummary(
                    model_name=selected_model.model_name,
                    model_version=selected_model.version,
                    model_type=selected_model.model_type,
                    available=False,
                    unavailable_reason="Live Path Foundation embedding inference requires the isolated TensorFlow worker.",
                )
                assessment_status = "model_unavailable"
                unable_reasons = specimen.blocking_quality_issues
        except Exception as exc:
            model_summary = ModelSummary(
                model_name=selected_model.model_name,
                model_version=selected_model.version,
                model_type=selected_model.model_type,
                available=False,
                unavailable_reason=f"Model loading or inference failed: {type(exc).__name__}: {exc}",
            )
            assessment_status = "model_unavailable"
            unable_reasons = specimen.blocking_quality_issues

    explanations = VisualExplanationsSummary(
        patch_grid_available=patch_grid.overlay_image is not None,
        patch_grid_note=patch_grid.note,
        gradcam_available=gradcam_image is not None,
        gradcam_note=gradcam_note,
        anomaly_heatmap_available=anomaly_heatmap_image is not None,
        anomaly_heatmap_note=anomaly_note,
        similar_patches_available=False,
        similar_patches_note=similar_note,
    )

    report = AnalysisReportData(
        analysis_id=analysis_id,
        timestamp_utc=timestamp_utc,
        image=image_summary,
        model=model_summary,
        assessment_status=assessment_status,
        unable_to_assess_reasons=unable_reasons,
        predicted_class_code=predicted_code,
        predicted_class_name=predicted_name,
        confidence=confidence,
        confidence_threshold=confidence_threshold,
        threshold_calibrated=CONFIDENCE_THRESHOLD_CALIBRATED,
        probabilities=probabilities,
        inference_time_ms=inference_ms,
        unusual_patterns=unusual_summary,
        explanations=explanations,
        knowledge=knowledge_entry,
        is_demo_preview=is_demo_preview,
    )
    markdown_report = render_markdown_report(report)

    viewer_modes_available = {
        "Original": True,
        "Patch Grid": patch_grid.overlay_image is not None,
        "Anomaly Heatmap": anomaly_heatmap_image is not None,
        "Grad-CAM": gradcam_image is not None,
        "Similar Patches": False,
    }
    viewer_mode_notes = {
        "Original": f"{specimen.width}x{specimen.height} px RGB preview.",
        "Patch Grid": patch_grid.note,
        "Anomaly Heatmap": anomaly_note,
        "Grad-CAM": gradcam_note,
        "Similar Patches": similar_note,
    }

    return AnalyzeOutcome(
        specimen=specimen,
        patch_grid=patch_grid,
        report=report,
        markdown_report=markdown_report,
        gradcam_image=gradcam_image,
        anomaly_heatmap_image=anomaly_heatmap_image,
        patch_predictions=tuple(patch_predictions),
        patch_anomalies=tuple(patch_anomalies),
        viewer_modes_available=viewer_modes_available,
        viewer_mode_notes=viewer_mode_notes,
    )
