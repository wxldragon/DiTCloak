import argparse
import inspect
import os
from pathlib import Path
import random

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from diffusers import PixArtAlphaPipeline, Transformer2DModel
from diffusers.utils import convert_unet_state_dict_to_peft
from peft import LoraConfig
from peft.utils import set_peft_model_state_dict

try:
    from diffusers.loaders import StableDiffusionLoraLoaderMixin
except ImportError:
    from diffusers.loaders.lora import (
        LoraLoaderMixin as StableDiffusionLoraLoaderMixin,
    )


def ensure_peft_adapter_support(model_or_class):
    target_class = model_or_class if inspect.isclass(model_or_class) else model_or_class.__class__
    if hasattr(target_class, "add_adapter"):
        return
    try:
        from diffusers.loaders.peft import PeftAdapterMixin
    except ImportError:
        return

    if PeftAdapterMixin not in target_class.__mro__:
        try:
            target_class.__bases__ = (PeftAdapterMixin,) + target_class.__bases__
        except TypeError:
            for name, value in PeftAdapterMixin.__dict__.items():
                if callable(value) and not hasattr(target_class, name):
                    setattr(target_class, name, value)

# diffusers 0.28: Transformer2DModel does not inherit PeftAdapterMixin yet.
ensure_peft_adapter_support(Transformer2DModel)

try:
    from diffusers.training_utils import _set_state_dict_into_text_encoder
except ImportError:
    _set_state_dict_into_text_encoder = None

PROMPT_SPECS = [
    ("photo", "a photo of sks person", 0),
]
IMAGES_PER_PROMPT = 15


def _infer_lora_rank(state_dict):
    for key, value in state_dict.items():
        if key.endswith("lora_down.weight") or key.endswith("lora_A.weight") or key.endswith("lora_A"):
            return value.shape[0]
        if key.endswith("lora_up.weight") or key.endswith("lora_B.weight") or key.endswith("lora_B"):
            return value.shape[1]
    raise ValueError(
        "Could not infer LoRA rank from state dict. Expected keys ending with lora_down/lora_up or lora_A/lora_B."
    )


def _infer_lora_alpha(network_alphas, prefix, rank):
    if not network_alphas:
        return rank
    for key, value in network_alphas.items():
        if key.startswith(prefix):
            return value
    return rank


def _load_pixart_lora(pipe, lora_dir, weight_name):
    lora_state_dict, network_alphas = StableDiffusionLoraLoaderMixin.lora_state_dict(
        lora_dir, weight_name=weight_name
    )

    transformer_state_dict = {
        k.replace("unet.", ""): v for k, v in lora_state_dict.items() if k.startswith("unet.")
    }
    if not transformer_state_dict:
        raise ValueError("No transformer LoRA weights found in the state dict.")

    rank = _infer_lora_rank(transformer_state_dict)
    alpha = _infer_lora_alpha(network_alphas, "unet.", rank)

    transformer_lora_config = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=0.0,
        init_lora_weights="gaussian",
        target_modules=[
            "to_k",
            "to_q",
            "to_v",
            "to_out.0",
            "proj_in",
            "proj_out",
            "ff.net.0.proj",
            "ff.net.2",
            "proj",
            "linear",
            "linear_1",
            "linear_2",
        ],
    )
    if not hasattr(pipe.transformer, "add_adapter"):
        raise ValueError("Transformer does not support add_adapter; check diffusers/peft versions.")
    pipe.transformer.add_adapter(transformer_lora_config)

    transformer_state_dict = convert_unet_state_dict_to_peft(transformer_state_dict)
    set_peft_model_state_dict(pipe.transformer, transformer_state_dict, adapter_name="default")

    has_text_lora = any(k.startswith("text_encoder.") for k in lora_state_dict.keys())
    if has_text_lora and hasattr(pipe.text_encoder, "add_adapter"):
        text_rank = _infer_lora_rank(
            {k.replace("text_encoder.", ""): v for k, v in lora_state_dict.items() if k.startswith("text_encoder.")}
        )
        text_alpha = _infer_lora_alpha(network_alphas, "text_encoder.", text_rank)
        text_lora_config = LoraConfig(
            r=text_rank,
            lora_alpha=text_alpha,
            lora_dropout=0.0,
            init_lora_weights="gaussian",
            target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],
        )
        pipe.text_encoder.add_adapter(text_lora_config)
        if _set_state_dict_into_text_encoder is not None:
            _set_state_dict_into_text_encoder(lora_state_dict, prefix="text_encoder.", text_encoder=pipe.text_encoder)
        else:
            print("Warning: text encoder LoRA weights found but diffusers is too old to load them.")
    elif has_text_lora:
        print("Warning: text encoder LoRA weights found but text encoder does not support add_adapter.")


def same_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if hasattr(torch, "use_deterministic_algorithms"):
        torch.use_deterministic_algorithms(True, warn_only=False)
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends, "cuda"):
        if hasattr(torch.backends.cuda, "enable_flash_sdp"):
            torch.backends.cuda.enable_flash_sdp(False)
        if hasattr(torch.backends.cuda, "enable_mem_efficient_sdp"):
            torch.backends.cuda.enable_mem_efficient_sdp(False)
        if hasattr(torch.backends.cuda, "enable_math_sdp"):
            torch.backends.cuda.enable_math_sdp(True)
    torch.backends.cudnn.allow_tf32 = False


def main():
    parser = argparse.ArgumentParser(description="LoRA inference for PixArt-alpha")
    parser.add_argument("--lora_dir", type=str, required=True, help="Path to the LoRA weights directory")
    parser.add_argument("--output_dir", type=str, required=True, help="Path to save generated images")
    parser.add_argument(
        "--base_model",
        type=str,
        default="models/diffusion/PixArt-XL-2-512x512",
        help="Base model name or path",
    )
    parser.add_argument("--seed", type=int, default=42, help="Base random seed for reproducibility")
    parser.add_argument("--num_inference_steps", type=int, default=20, help="Number of inference steps")
    args = parser.parse_args()

    same_seeds(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pipe = PixArtAlphaPipeline.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
    )
    ensure_peft_adapter_support(pipe.transformer)

    pipe.unet = pipe.transformer
    pipe.unet_name = "transformer"

    _load_pixart_lora(pipe, args.lora_dir, weight_name="pytorch_lora_weights.safetensors")

    pipe = pipe.to("cuda")
    pipe.transformer.eval()
    pipe.vae.eval()
    pipe.text_encoder.eval()
    pipe.set_progress_bar_config(disable=True)

    total_images = len(PROMPT_SPECS) * IMAGES_PER_PROMPT
    generated_count = 0

    for folder_name, prompt, prompt_seed_offset in PROMPT_SPECS:
        prompt_output_dir = output_dir / folder_name
        prompt_output_dir.mkdir(parents=True, exist_ok=True)

        for image_index in range(IMAGES_PER_PROMPT):
            image_seed = args.seed + prompt_seed_offset + image_index
            generator = torch.Generator(device="cuda").manual_seed(image_seed)
            image = pipe(
                prompt,
                num_inference_steps=args.num_inference_steps,
                generator=generator,
            ).images[0]

            output_path = prompt_output_dir / f"{image_index + 1:03d}.png"
            image.save(output_path)
            generated_count += 1
            print(
                f"[{generated_count}/{total_images}] "
                f"{folder_name} {image_index + 1:02d}/{IMAGES_PER_PROMPT} "
                f"seed={image_seed} prompt={prompt}"
            )

    print("Done.")


if __name__ == "__main__":
    main()
