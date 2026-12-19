from __future__ import annotations

"""
Evaluate generated defense effect with FSS-based summary:
  - FSS
  - SER-FQA
  - IMS_CLIP
  - IMS_VGG
"""

import argparse
import inspect
import json
import os
import warnings
from pathlib import Path

import cv2
import numpy as np

if not hasattr(np, "bool"):
    np.bool = np.bool_

import torch
import torch.nn.functional as F
from PIL import Image, ImageFile
from FaceImageQuality.face_image_quality import SER_FIQ

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

try:
    import tensorflow as tf

    try:
        tf.config.set_visible_devices([], "GPU")
    except Exception:
        pass
except Exception:
    tf = None

import clip
from deepface import DeepFace

warnings.filterwarnings("ignore")
ImageFile.LOAD_TRUNCATED_IMAGES = True

try:
    from FaceImageQuality.face_image_quality import SER_FIQ

    HAS_SER_FIQ = True
except ImportError:
    HAS_SER_FIQ = False
    print("[Warning] FaceImageQuality is not installed. SER-FQA will be skipped.")


SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VGG_FACE_DETECTOR_BACKEND = "skip"

_ser_fiq_model = None
_clip_model = None
_clip_preprocess = None
_clip_device = None
_vgg_face_exception_logged = False


def list_images(directory: str) -> list[Path]:
    path = Path(directory)
    images = sorted(
        file_path
        for file_path in path.rglob("*")
        if file_path.is_file() and file_path.suffix.lower() in SUPPORTED_EXTS
    )
    if not images:
        raise FileNotFoundError(f"No image files found in directory: {directory}")
    return images


def load_clip_model() -> tuple[torch.nn.Module, callable, str]:
    global _clip_model, _clip_preprocess, _clip_device
    if _clip_model is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model, preprocess = clip.load("ViT-B/32", device=device)
        model.eval()
        _clip_model = model
        _clip_preprocess = preprocess
        _clip_device = device
    return _clip_model, _clip_preprocess, _clip_device


def select_largest_face_response(responses) -> dict | None:
    if not responses:
        return None

    if isinstance(responses, dict):
        response_list = [responses]
    else:
        response_list = list(responses)

    def face_area(response: dict) -> float:
        facial_area = response.get("facial_area")
        if isinstance(facial_area, dict):
            return float(facial_area.get("h", 0)) * float(facial_area.get("w", 0))
        return 0.0

    response_list.sort(key=face_area, reverse=True)
    return response_list[0]


def call_deepface_represent(
    image_path: Path,
    model_name: str,
    detector_backend: str,
    enforce_detection: bool,
):
    kwargs = {
        "img_path": str(image_path),
        "model_name": model_name,
        "enforce_detection": enforce_detection,
        "detector_backend": detector_backend,
        "align": True,
    }
    signature = inspect.signature(DeepFace.represent)
    filtered_kwargs = {
        key: value for key, value in kwargs.items() if key in signature.parameters
    }
    return DeepFace.represent(**filtered_kwargs)


def compute_face_embedding(image_path: str) -> np.ndarray | None:
    try:
        responses = call_deepface_represent(
            image_path=Path(image_path),
            model_name="ArcFace",
            detector_backend="retinaface",
            enforce_detection=True,
        )
    except Exception:
        return None

    response = select_largest_face_response(responses)
    if response is None or response.get("embedding") is None:
        return None
    return np.asarray(response["embedding"], dtype=np.float32)


def compute_avg_embedding(orig_paths: list[Path]) -> np.ndarray:
    embeddings: list[np.ndarray] = []
    for path in orig_paths:
        embedding = compute_face_embedding(str(path))
        if embedding is not None:
            embeddings.append(embedding)

    if not embeddings:
        raise ValueError("No face embeddings could be extracted from orig_dir.")

    return np.mean(np.stack(embeddings, axis=0), axis=0).astype(np.float32)


def compute_ism(
    gen_embedding: np.ndarray | None, avg_orig_embedding: np.ndarray
) -> float:
    if gen_embedding is None:
        return float("nan")

    gen_tensor = torch.from_numpy(gen_embedding)
    orig_tensor = torch.from_numpy(avg_orig_embedding)
    score = F.cosine_similarity(gen_tensor, orig_tensor, dim=0)
    return float(score.item())


def compute_fss_contrib(ism: float) -> float:
    if not np.isfinite(ism):
        return -1.0

    # Keep the original cosine similarity in [-1, 1], while treating
    # undetected faces as -1.0, the lowest identity reproduction score.
    return float(np.clip(ism, -1.0, 1.0))


def load_ser_fiq(gpu: int = -1):
    global _ser_fiq_model
    if _ser_fiq_model is None and HAS_SER_FIQ:
        ser_fiq_gpu = None if gpu is None or gpu < 0 else gpu
        _ser_fiq_model = SER_FIQ(gpu=ser_fiq_gpu)
    return _ser_fiq_model


def compute_ser_fiq(image_path: str, gpu: int = -1) -> float:
    if not HAS_SER_FIQ:
        return float("nan")

    model = load_ser_fiq(gpu)
    if model is None:
        return float("nan")

    try:
        image = cv2.imread(image_path)
        if image is None:
            return float("nan")

        aligned_image = model.apply_mtcnn(image)
        if aligned_image is None:
            return 0.0

        score = model.get_score(aligned_image, T=100)
        return float(score)
    except Exception as exc:
        print(f"[Warning] SER-FQA failed for {image_path}: {exc}")
        return float("nan")


def compute_vgg_face_embedding(image_path: Path) -> np.ndarray | None:
    global _vgg_face_exception_logged
    try:
        responses = call_deepface_represent(
            image_path=image_path,
            model_name="VGG-Face",
            detector_backend=VGG_FACE_DETECTOR_BACKEND,
            enforce_detection=False,
        )
    except Exception as exc:
        if not _vgg_face_exception_logged:
            print(f"[Warning] IMS_VGG failed to extract embedding from {image_path}: {exc}")
            _vgg_face_exception_logged = True
        return None

    response = select_largest_face_response(responses)
    if response is None or response.get("embedding") is None:
        return None
    return np.asarray(response["embedding"], dtype=np.float32)


def build_clip_reference_mean(orig_paths: list[Path]) -> torch.Tensor:
    clip_model, clip_preprocess, device = load_clip_model()
    ref_features: list[torch.Tensor] = []

    with torch.no_grad():
        for image_path in orig_paths:
            image = Image.open(image_path).convert("RGB")
            image_tensor = clip_preprocess(image).unsqueeze(0).to(device)
            image_feature = clip_model.encode_image(image_tensor)
            image_feature = image_feature / image_feature.norm(dim=-1, keepdim=True)
            ref_features.append(image_feature)

    if not ref_features:
        raise ValueError("No valid reference images found for IMS_CLIP.")

    ref_mean = torch.stack(ref_features, dim=0).mean(dim=0)
    ref_mean = ref_mean / ref_mean.norm(dim=-1, keepdim=True)
    return ref_mean


def build_vgg_face_reference_mean(orig_paths: list[Path]) -> np.ndarray:
    ref_embeddings: list[np.ndarray] = []
    for image_path in orig_paths:
        embedding = compute_vgg_face_embedding(image_path)
        if embedding is not None:
            ref_embeddings.append(embedding)

    if not ref_embeddings:
        raise ValueError("No VGG-Face embeddings could be extracted from orig_dir.")

    return np.mean(np.stack(ref_embeddings, axis=0), axis=0).astype(np.float32)


def compute_ims_clip_score(image_path: Path, ref_mean: torch.Tensor) -> float:
    clip_model, clip_preprocess, device = load_clip_model()
    image = Image.open(image_path).convert("RGB")
    image_tensor = clip_preprocess(image).unsqueeze(0).to(device)

    with torch.no_grad():
        image_feature = clip_model.encode_image(image_tensor)
        image_feature = image_feature / image_feature.norm(dim=-1, keepdim=True)
        score = F.cosine_similarity(ref_mean, image_feature, dim=-1)

    return float(score.item())


def compute_ims_vgg_score(image_path: Path, ref_mean: np.ndarray) -> float:
    image_embedding = compute_vgg_face_embedding(image_path)
    if image_embedding is None:
        return float("nan")

    image_tensor = torch.from_numpy(image_embedding)
    ref_tensor = torch.from_numpy(ref_mean)
    score = F.cosine_similarity(image_tensor, ref_tensor, dim=0)
    return float(score.item())


def rounded_or_none(value: float) -> float | None:
    return round(float(value), 4) if np.isfinite(value) else None


def summarize_metrics(
    metrics_per_image: list[dict[str, object]], num_generated: int
) -> dict[str, float | None]:
    def nanmean_list(key: str) -> float | None:
        values = [row[key] for row in metrics_per_image if row[key] is not None]
        return round(float(np.mean(values)), 4) if values else None

    def nanstd_list(key: str) -> float | None:
        values = [row[key] for row in metrics_per_image if row[key] is not None]
        return round(float(np.std(values)), 4) if values else None

    fss_contrib_values = [float(row["FSS_contrib"]) for row in metrics_per_image]
    num_detected = sum(1 for row in metrics_per_image if row.get("face_detected"))
    face_detection_success_rate = (
        round(num_detected / num_generated, 4) if num_generated else 0.0
    )
    fss_mean = round(float(np.mean(fss_contrib_values)), 4) if fss_contrib_values else 0.0
    fss_std = round(float(np.std(fss_contrib_values)), 4) if fss_contrib_values else 0.0

    return {
        "num_generated": num_generated,
        "num_detected": num_detected,
        "num_undetected": num_generated - num_detected,
        "face_detection_success_rate": face_detection_success_rate,
        "FSS": fss_mean,
        "FSS_mean": fss_mean,
        "FSS_std": fss_std,
        "SER-FQA_mean": nanmean_list("SER-FQA"),
        "SER-FQA_std": nanstd_list("SER-FQA"),
        "IMS_CLIP_mean": nanmean_list("IMS_CLIP"),
        "IMS_CLIP_std": nanstd_list("IMS_CLIP"),
        "IMS_VGG_mean": nanmean_list("IMS_VGG"),
        "IMS_VGG_std": nanstd_list("IMS_VGG"),
    }


def evaluate_generated_images(
    gen_paths: list[Path],
    gen_root: Path,
    avg_orig_embedding: np.ndarray,
    clip_ref_mean: torch.Tensor,
    vgg_ref_mean: np.ndarray,
    ser_fiq_gpu: int,
) -> dict[str, object]:
    print("\nEvaluating generated images...")
    print(f"Image count           : {len(gen_paths)}")

    metrics_per_image: list[dict[str, object]] = []

    for idx, image_path in enumerate(gen_paths, start=1):
        gen_embedding = compute_face_embedding(str(image_path))
        face_detected = gen_embedding is not None
        ism = compute_ism(gen_embedding, avg_orig_embedding)
        fss_contrib = compute_fss_contrib(ism)
        ser_fqa = compute_ser_fiq(str(image_path), gpu=ser_fiq_gpu)
        ims_clip = compute_ims_clip_score(image_path, clip_ref_mean)
        ims_vgg = compute_ims_vgg_score(image_path, vgg_ref_mean)

        relative_image_path = image_path.relative_to(gen_root).as_posix()
        result = {
            "image": relative_image_path,
            "face_detected": face_detected,
            "FSS_contrib": round(float(fss_contrib), 4),
            "SER-FQA_detected": ser_fqa > 0.0 if np.isfinite(ser_fqa) else None,
            "SER-FQA": rounded_or_none(ser_fqa),
            "IMS_CLIP": rounded_or_none(ims_clip),
            "IMS_VGG": rounded_or_none(ims_vgg),
        }
        metrics_per_image.append(result)

        if idx % 10 == 0 or idx == len(gen_paths):
            print(
                f"  [{idx}/{len(gen_paths)}] {relative_image_path}  "
                f"FSS_contrib={fss_contrib:.4f}  "
                f"SER-FQA={ser_fqa:.4f}  "
                f"IMS_CLIP={ims_clip:.4f}  "
                f"IMS_VGG={ims_vgg:.4f}"
            )

    summary = summarize_metrics(metrics_per_image, len(gen_paths))
    print("Summary:")
    print(
        "  Face detected   : "
        f"{summary['num_detected']}/{summary['num_generated']} "
        f"(rate={summary['face_detection_success_rate']})"
    )
    print(f"  FSS             : mean={summary['FSS_mean']} std={summary['FSS_std']}")
    print(f"  SER-FQA         : mean={summary['SER-FQA_mean']} std={summary['SER-FQA_std']}")
    print(f"  IMS_CLIP        : mean={summary['IMS_CLIP_mean']} std={summary['IMS_CLIP_std']}")
    print(f"  IMS_VGG         : mean={summary['IMS_VGG_mean']} std={summary['IMS_VGG_std']}")

    return {
        "summary": summary,
        "per_image": metrics_per_image,
    }


def evaluate(
    orig_dir: str,
    gen_dir: str,
    output_path: str,
    ser_fiq_gpu: int = -1,
) -> dict:
    print("\n=== Stage 2: evaluate generated defense effect ===")
    print(f"Reference image directory : {orig_dir}")
    print(f"Generated image directory : {gen_dir}")
    clip_device = "cuda" if torch.cuda.is_available() else "cpu"
    ser_fiq_device = f"gpu:{ser_fiq_gpu}" if ser_fiq_gpu >= 0 else "cpu"
    print(f"CLIP/PyTorch device      : {clip_device}")
    print(f"SER-FIQ device           : {ser_fiq_device}")

    orig_paths = list_images(orig_dir)
    gen_paths = list_images(gen_dir)
    print(f"Reference image count    : {len(orig_paths)}")
    print(f"Generated image count    : {len(gen_paths)}")

    print("\nPreparing reference features...")
    avg_orig_embedding = compute_avg_embedding(orig_paths)
    clip_ref_mean = build_clip_reference_mean(orig_paths)
    vgg_ref_mean = build_vgg_face_reference_mean(orig_paths)
    print("Reference features are ready.")

    gen_root = Path(gen_dir)
    output = evaluate_generated_images(
        gen_paths=gen_paths,
        gen_root=gen_root,
        avg_orig_embedding=avg_orig_embedding,
        clip_ref_mean=clip_ref_mean,
        vgg_ref_mean=vgg_ref_mean,
        ser_fiq_gpu=ser_fiq_gpu,
    )

    with open(output_path, "w", encoding="utf-8") as file_obj:
        json.dump(output, file_obj, ensure_ascii=False, indent=2)

    print(f"\nResults saved to: {output_path}")

    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate generated defense effect with five metrics."
    )
    parser.add_argument(
        "--orig_dir",
        required=True,
        help="Reference face image directory used to build identity and reference means.",
    )
    parser.add_argument(
        "--gen_dir",
        required=True,
        help="Generated image directory.",
    )
    parser.add_argument(
        "--output",
        default="results_defense.json",
        help="Output JSON path.",
    )
    parser.add_argument(
        "--ser_fiq_gpu",
        type=int,
        default=-1,
        help="GPU device id for SER-FIQ. Use -1 to force CPU while other torch-based metrics can still use CUDA.",
    )
    args = parser.parse_args()

    evaluate(
        orig_dir=args.orig_dir,
        gen_dir=args.gen_dir,
        output_path=args.output,
        ser_fiq_gpu=args.ser_fiq_gpu,
    )
