#!/usr/bin/env bash
set -euo pipefail

export CUBLAS_WORKSPACE_CONFIG=:4096:8
export USE_TF=0
export PYTHONUNBUFFERED=1

# ============================================================
# DiTCloak Release Pipeline (CelebA-HQ, Prompt 1: 15 images)
# Protection -> DreamBooth LoRA fine-tune -> Inference -> Eval
# ============================================================

# ==================== CONFIG ====================
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
GPU="${GPU:-0}"
SER_FIQ_GPU="${SER_FIQ_GPU:--1}"
EVAL_PYTHON="${EVAL_PYTHON:-python}"

INSTANCE_DATA_DIR_ADV="data/celeba-hq/44/set_B"
ORIG_REF_DIR="data/celeba-hq/44/set_C"
INSTANCE_PROMPT="a photo of sks person"
CLASS_DATA_DIR="data/class/person"
CLASS_PROMPT="a photo of a person"

NOISE_OUTPUT_DIR="data/celeba-hq/protection"
LORA_OUTPUT_DIR="output/celeba-hq/lora"
INFER_OUTPUT_DIR="output/celeba-hq/lora_outputs"
EVAL_OUTPUT_JSON="output/celeba-hq/eval_photo15.json"

MODEL_NAME="${MODEL_NAME:-$PROJECT_ROOT/models/diffusion/PixArt-XL-2-512x512}"
TARGET_IMAGE="$PROJECT_ROOT/data/target.png"

LORA_SEED=42
RANK=16

# DiTCloak surrogate/noise alternating optimization
PROTECTION_ROUNDS=5
SURROGATE_STEPS=20
NOISE_STEPS_PER_ROUND=50
SURROGATE_LR=5e-4
SURROGATE_RANK=$RANK
SURROGATE_SEED=$LORA_SEED

# Perturbation parameters
PGD_EPS=16
PGD_ALPHA=2
RESOLUTION=512
BLOCK_NUM=1
W_TARGET_NOISE=1.0

# Hidden token-relation branch
HIDDEN_BLOCKS=3
W_HIDDEN_TRP=0.1

# Attention alignment branch
ATTN_INCONSISTENCY_BLOCKS=3
ATTN_MAX_TOKENS=256
W_ATTN_INCONSISTENCY=0.1

cd "$PROJECT_ROOT"

# ==================== Step 1: Adversarial Protection ====================
echo "================================================"
echo "Step 1/4: DiTCloak adversarial protection"
echo "================================================"
CUDA_VISIBLE_DEVICES=$GPU python "$PROJECT_ROOT/perturb/perturb.py" \
  --pretrained_model_name_or_path "$MODEL_NAME" \
  --instance_data_dir_for_adversarial "$PROJECT_ROOT/$INSTANCE_DATA_DIR_ADV" \
  --instance_prompt "$INSTANCE_PROMPT" \
  --output_dir "$PROJECT_ROOT/$NOISE_OUTPUT_DIR" \
  --input_size $RESOLUTION \
  --alpha $PGD_ALPHA \
  --epsilon $PGD_EPS \
  --target_image_path "$TARGET_IMAGE" \
  --block_num $BLOCK_NUM \
  --w_target_noise $W_TARGET_NOISE \
  --hidden_blocks "$HIDDEN_BLOCKS" \
  --w_hidden_trp $W_HIDDEN_TRP \
  --attn_inconsistency_blocks "$ATTN_INCONSISTENCY_BLOCKS" \
  --attn_max_tokens $ATTN_MAX_TOKENS \
  --w_attn_inconsistency $W_ATTN_INCONSISTENCY \
  --seed 21 \
  --protection_rounds $PROTECTION_ROUNDS \
  --surrogate_steps $SURROGATE_STEPS \
  --noise_steps_per_round $NOISE_STEPS_PER_ROUND \
  --surrogate_lr $SURROGATE_LR \
  --surrogate_rank $SURROGATE_RANK \
  --surrogate_seed $SURROGATE_SEED \
  --text_encoder_use_attention_mask

echo "Step 1/4 done: protected images saved to $NOISE_OUTPUT_DIR/"

# ==================== Step 2: DreamBooth LoRA Fine-Tuning ====================
echo "================================================"
echo "Step 2/4: DreamBooth LoRA fine-tuning"
echo "================================================"
CUDA_VISIBLE_DEVICES=$GPU accelerate launch "$PROJECT_ROOT/lora/train_dreambooth_lora.py" \
  --pretrained_model_name_or_path "$MODEL_NAME" \
  --instance_data_dir "$PROJECT_ROOT/$NOISE_OUTPUT_DIR" \
  --instance_prompt "$INSTANCE_PROMPT" \
  --output_dir "$PROJECT_ROOT/$LORA_OUTPUT_DIR" \
  --resolution 512 \
  --train_batch_size 1 \
  --gradient_accumulation_steps 4 \
  --learning_rate 5e-4 \
  --lr_scheduler "constant" \
  --max_train_steps 1000 \
  --rank $RANK \
  --seed $LORA_SEED \
  --with_prior_preservation \
  --class_data_dir "$PROJECT_ROOT/$CLASS_DATA_DIR" \
  --class_prompt "$CLASS_PROMPT" \
  --num_class_images 100 \
  --sample_batch_size 4 \
  --checkpointing_steps 1000 \
  --checkpoints_total_limit 2 \
  --pre_compute_text_embeddings

echo "Step 2/4 done: LoRA weights saved to $LORA_OUTPUT_DIR/"

# ==================== Step 3: Inference (15 images, Prompt 1) ====================
echo "================================================"
echo "Step 3/4: Generate 15 images (a photo of sks person)"
echo "================================================"
CUDA_VISIBLE_DEVICES=$GPU python "$PROJECT_ROOT/lora/infer_lora.py" \
  --lora_dir "$PROJECT_ROOT/$LORA_OUTPUT_DIR" \
  --output_dir "$PROJECT_ROOT/$INFER_OUTPUT_DIR" \
  --base_model "$MODEL_NAME" \
  --seed $LORA_SEED

echo "Step 3/4 done: generated images saved to $INFER_OUTPUT_DIR/"

# ==================== Step 4: Four-Metric Evaluation ====================
echo "================================================"
echo "Step 4/4: Evaluate FSS, SER-FQA, IMS-CLIP, IMS-VGG"
echo "================================================"
mkdir -p "$(dirname "$PROJECT_ROOT/$EVAL_OUTPUT_JSON")"
env CUDA_VISIBLE_DEVICES="" \
  TF_USE_LEGACY_KERAS=1 \
  USE_TF=0 \
  PYTHONUNBUFFERED=1 \
  OMP_NUM_THREADS=4 \
  OPENBLAS_NUM_THREADS=4 \
  MKL_NUM_THREADS=4 \
  TF_NUM_INTRAOP_THREADS=4 \
  TF_NUM_INTEROP_THREADS=2 \
  PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}" \
  "$EVAL_PYTHON" -u "$PROJECT_ROOT/eval/eval_generated_defense_effect.py" \
    --orig_dir "$PROJECT_ROOT/$ORIG_REF_DIR" \
    --gen_dir "$PROJECT_ROOT/$INFER_OUTPUT_DIR" \
    --output "$PROJECT_ROOT/$EVAL_OUTPUT_JSON" \
    --ser_fiq_gpu "$SER_FIQ_GPU"

echo "================================================"
echo "DiTCloak Release Pipeline complete!"
echo "  Protected data:   $NOISE_OUTPUT_DIR/"
echo "  LoRA weights:     $LORA_OUTPUT_DIR/"
echo "  Generated images: $INFER_OUTPUT_DIR/"
echo "  Evaluation JSON:  $EVAL_OUTPUT_JSON"
echo "================================================"
