"""Shared ColoVision frontend configuration and scientific constants."""

from __future__ import annotations

from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()

APP_NAME = "ColoVision"
APP_TAGLINE = "Colorectal Histopathology Analysis"

# Provisional confidence threshold per PROJECT.md Section 14 (Open Decision #5).
# Must remain marked as uncalibrated until Phase 4 validation calibration completes.
PROVISIONAL_CONFIDENCE_THRESHOLD = 0.60
CONFIDENCE_THRESHOLD_CALIBRATED = False

DISCLAIMER_TEXT = (
    "This is a research and education prototype. It is not a diagnosis. "
    "A pathologist must review any finding."
)

SHORT_DISCLAIMER = "Research & education prototype · Not for diagnosis"

SUPPORTED_IMAGE_FORMATS = ("png", "jpg", "jpeg", "tif", "tiff")
MAX_UPLOAD_MB = 20


@dataclass(frozen=True)
class NavItem:
    key: str
    label: str
    icon: str
    subtitle: str


NAV_ITEMS: tuple[NavItem, ...] = (
    NavItem("analyze", "Analyze", ":material/biotech:", "Upload an H&E tissue image for classification and unusual-pattern inspection"),
    NavItem("compare", "Compare", ":material/compare:", "Evaluate one specimen across available models and inspect test benchmarks"),
    NavItem("history", "History", ":material/history:", "Browse, export, and manage saved analysis runs"),
    NavItem("models", "Models", ":material/hub:", "Inspect registered architectures, versions, and saved evaluation metrics"),
    NavItem("about", "About", ":material/info:", "Datasets, tissue classes, methodology, and research limitations"),
)

NAV_KEYS: tuple[str, ...] = tuple(item.key for item in NAV_ITEMS)
NAV_BY_KEY: dict[str, NavItem] = {item.key: item for item in NAV_ITEMS}


@dataclass(frozen=True)
class TissueClassInfo:
    index: int
    code: str
    name: str
    short_note: str


# Fixed 9-class order matching PROJECT.md Section 3.1 and src/data/dataset.py.
TISSUE_CLASSES: tuple[TissueClassInfo, ...] = (
    TissueClassInfo(0, "ADI", "Adipose", "Adipose tissue"),
    TissueClassInfo(1, "BACK", "Background", "Background (no tissue)"),
    TissueClassInfo(2, "DEB", "Debris", "Debris"),
    TissueClassInfo(3, "LYM", "Lymphocytes", "Lymphocytes"),
    TissueClassInfo(4, "MUC", "Mucus", "Mucus"),
    TissueClassInfo(5, "MUS", "Smooth muscle", "Smooth muscle"),
    TissueClassInfo(6, "NORM", "Normal colon mucosa", "Normal colon mucosa"),
    TissueClassInfo(7, "STR", "Cancer-associated stroma", "Cancer-associated stroma"),
    TissueClassInfo(8, "TUM", "Colorectal adenocarcinoma epithelium", "Colorectal adenocarcinoma epithelium"),
)


@dataclass(frozen=True)
class CanonicalModelSpec:
    registry_name: str
    display_name: str
    short_name: str
    model_type: str
    architecture: str
    explainability: str


CANONICAL_MODELS: tuple[CanonicalModelSpec, ...] = (
    CanonicalModelSpec(
        registry_name="path-foundation-logistic-regression",
        display_name="Path Foundation + Logistic Regression",
        short_name="Path Foundation",
        model_type="Linear Probe",
        architecture="google/path-foundation (384-d) + L2 logistic probe",
        explainability="Top-3 similar training patches · k-NN anomaly map",
    ),
    CanonicalModelSpec(
        registry_name="custom-cnn",
        display_name="Custom CNN",
        short_name="Custom CNN",
        model_type="From-Scratch CNN",
        architecture="5-block Conv2d + BatchNorm + Dropout2d (9 classes)",
        explainability="Grad-CAM on final convolutional layer",
    ),
    CanonicalModelSpec(
        registry_name="convnext-tiny",
        display_name="ConvNeXt-Tiny",
        short_name="ConvNeXt-Tiny",
        model_type="Transfer Learning",
        architecture="ImageNet-pretrained ConvNeXt-Tiny (two-stage fine-tune)",
        explainability="Grad-CAM on features[-1] stage",
    ),
)
