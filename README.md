# 【ICLR'27】 DiTCloak: Protecting Facial Privacy Against Personalized Text-to-Image Diffusion Transformers via Unlearnable Examples

 
 

 




## Repository Layout

```text
DiTCloak-release/
├── README.md
├── requirements.txt                           # Training & inference dependencies
├── requirements-eval.txt                      # 4-metric evaluation dependencies
├── perturb/
│   └── perturb.py                             # DiTCloak alternating surrogate + PGD protection
├── lora/
│   ├── train_dreambooth_lora.py               # PixArt-α DreamBooth LoRA training
│   └── infer_lora.py                          # Deterministic 15-image inference ("a photo of sks person")
├── eval/
│   └── eval_generated_defense_effect.py       # 4-metric evaluator (FSS, SER-FQA, IMS-CLIP, IMS-VGG)
├── scripts/
│   ├── celeba-hq/
│   │   └── DiTCloak_lora.sh                   # End-to-end 4-step pipeline (Protect -> Train -> Infer -> Eval)
│   └── setup_serfiq.sh                        # Clones FaceImageQuality and downloads SER-FIQ weights
└── data/
    ├── target.png                             # Radial target anchor (512×512)
    └── celeba-hq/44/{set_A,set_B,set_C}/      # Demo identity 44 (set_B: train/protect, set_C: eval reference)
```

---

## 1. Environment Setup

Create a Python 3.10 environment and install PyTorch matching your CUDA driver, followed by the pinned packages:

```bash
conda create -n ditcloak python=3.10 -y
conda activate ditcloak

# Install PyTorch matching your CUDA version (verified with torch==2.11.0+cu130)
pip install torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0

# Training & inference dependencies
pip install -r requirements.txt

# 4-metric evaluation dependencies
pip install -r requirements-eval.txt
```

> **Note**: If TensorFlow is installed in the same environment as PyTorch, keep `USE_TF=0` exported (handled automatically in `scripts/celeba-hq/DiTCloak_lora.sh`) to prevent `transformers` from importing TensorFlow during T5 initialization.

---

## 2. Download External Models & Dataset

### 2.1 Base Diffusion Model — PixArt-XL-2-512x512 (~30 GB)

- **Link**: https://huggingface.co/PixArt-alpha/PixArt-XL-2-512x512

```bash
huggingface-cli download PixArt-alpha/PixArt-XL-2-512x512 \
  --local-dir models/diffusion/PixArt-XL-2-512x512
```

### 2.2 SER-FIQ Evaluation Dependency (~243 MB)

- **Repository**: https://github.com/pterhoer/FaceImageQuality
- **Official ArcFace MXNet Weights (Google Drive)**: https://drive.google.com/file/d/17fEWczMzTUDzRTv9qN3hFwVbkqRD7HE7/view

Run the helper script from the repository root to clone `FaceImageQuality`, apply the repo-root path patch, and extract the weights into `FaceImageQuality/insightface/model/`:

```bash
bash scripts/setup_serfiq.sh
```

### 2.3 Other Evaluation Models (Auto-Downloaded on First Run)

- **CLIP ViT-B/32** (for `IMS-CLIP`): https://github.com/openai/CLIP (automatically cached in `~/.cache/clip/ViT-B-32.pt`)
- **DeepFace** (`RetinaFace`, `ArcFace`, `VGG-Face` for `FSS` and `IMS-VGG`): https://github.com/serengil/deepface (automatically cached in `~/.deepface/weights/`)

### 2.4 Dataset (CelebA-HQ)

- **Demo identity included**: CelebA-HQ subject `44` (`data/celeba-hq/44/{set_A,set_B,set_C}`) and the radial anchor `data/target.png` are included for direct reproduction (~500 KB total). 
- **Prior-preservation class images (`data/class/person`)**: Automatically generated (`100` images for `"a photo of a person"`, seed `42`) by `lora/train_dreambooth_lora.py` if `data/class/person` is empty. If you already have pre-generated class images, place them under `data/class/person/`.

---

## 3. Running DiTCloak

Run the complete 4-step pipeline (**Protection → DreamBooth LoRA → Image Inference → Metric Evaluation**):

```bash
GPU=0 bash scripts/celeba-hq/DiTCloak_lora.sh
```

Optional environment overrides:
- `GPU=1` — select GPU index (default: `0`)
- `MODEL_NAME=/path/to/PixArt-XL-2-512x512` — point to an existing local PixArt model directory
- `EVAL_PYTHON=/path/to/eval/bin/python` — use a separate conda environment for Step 4 evaluation
- `SER_FIQ_GPU=-1` — run SER-FIQ on CPU (default `-1`, recommended for stability)

---


## 4. Reproducibility Notes

- Deterministic CUDA settings (`CUBLAS_WORKSPACE_CONFIG=:4096:8`, `torch.use_deterministic_algorithms(True)`, TF32 disabled, math SDP enabled) are enforced across perturbation, training, and inference.
- Minor floating-point variance across different GPU architectures or PyTorch/CUDA versions may slightly shift individual pixel values, and freshly generated `data/class/person` images can differ from pre-cached class images. Additionally, SER-FIQ evaluates `T=100` Monte Carlo dropout passes (`±0.001` stochastic variance, e.g. `0.0303–0.0310`). Our verified environment is `NVIDIA RTX A6000`, `torch 2.11.0`, `diffusers 0.35.1`, `peft 0.17.1`, `transformers 4.57.1`.
