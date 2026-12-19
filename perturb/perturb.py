import argparse
import os
from collections.abc import Iterable
from contextlib import ExitStack
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import PIL
import torch
import torch.nn.functional as F
import transformers
from accelerate.utils import set_seed
from torch import nn

try:
    from transformers import PreTrainedModel as _PreTrainedModel
except Exception:
    try:
        from transformers.modeling_utils import PreTrainedModel as _PreTrainedModel

        transformers.PreTrainedModel = _PreTrainedModel
    except Exception:

        class _MissingPreTrainedModel(nn.Module):
            pass

        transformers.PreTrainedModel = _MissingPreTrainedModel

try:
    from transformers import BloomPreTrainedModel as _BloomPreTrainedModel
except Exception:
    try:
        from transformers.models.bloom.modeling_bloom import (
            BloomPreTrainedModel as _BloomPreTrainedModel,
        )

        transformers.BloomPreTrainedModel = _BloomPreTrainedModel
    except Exception:
        transformers.BloomPreTrainedModel = transformers.PreTrainedModel

try:
    pass
except Exception:

    class _MissingAutoImageProcessor:
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            raise RuntimeError(
                "AutoImageProcessor is unavailable in this environment. "
                "This workflow does not use diffusers single-file loading, but "
                "a downstream optional import requested it."
            )

    transformers.AutoImageProcessor = _MissingAutoImageProcessor

from diffusers import AutoencoderKL, DDPMScheduler, Transformer2DModel
from peft import LoraConfig
from PIL import Image
from torchvision import transforms
from transformers import PretrainedConfig, T5Tokenizer

ROOT = Path(__file__).resolve().parent


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def sample_global_timestep(num_train_timesteps: int) -> int:
    return int(np.random.randint(0, num_train_timesteps))


def ensure_add_adapter_support(transformer):
    if hasattr(transformer, "add_adapter"):
        return
    try:
        from diffusers.loaders.peft import PeftAdapterMixin
    except ImportError as exc:
        raise RuntimeError(
            "This diffusers/peft setup does not expose PeftAdapterMixin, so the "
            "LoRA surrogate cannot be attached. Please install compatible "
            "diffusers, peft, and transformers versions."
        ) from exc

    transformer_cls = type(transformer)
    if PeftAdapterMixin in transformer_cls.__bases__:
        return
    transformer_cls.__bases__ = (PeftAdapterMixin,) + transformer_cls.__bases__
    if not hasattr(transformer, "add_adapter"):
        raise RuntimeError(
            f"Failed to enable add_adapter() on transformer class "
            f"{transformer_cls.__name__}."
        )


def resolve_tail_block_indices(count: int, num_layers: int, arg_name: str) -> list[int]:
    count = int(count)
    if num_layers < 1:
        raise ValueError(f"Transformer must have at least one block, got {num_layers}")
    if count < 1:
        raise ValueError(f"{arg_name} must be >= 1, got {count}")
    if count == 1:
        block = max(1, min(int(0.5 * num_layers), num_layers))
        print(f"[Blocks] {arg_name} count=1 -> ratios={[0.5]} -> blocks={[block]}")
        return [block]

    ratios = [0.5 + 0.5 * idx / (count - 1) for idx in range(count)]
    blocks = [max(1, min(int(ratio * num_layers), num_layers)) for ratio in ratios]
    if len(set(blocks)) != count:
        raise ValueError(
            f"{arg_name}={count} produced duplicate block ids after flooring with "
            f"{num_layers} total blocks: ratios={ratios}, blocks={blocks}"
        )
    print(
        f"[Blocks] {arg_name} count={count} "
        f"-> ratios={[round(r, 4) for r in ratios]} -> blocks={blocks}"
    )
    return blocks


def get_base_model(transformer: Transformer2DModel):
    return transformer.base_model if hasattr(transformer, "base_model") else transformer


def get_block(base_model, block_id: int):
    if block_id < 1:
        raise ValueError("Block ids are 1-based; use 1 for transformer_blocks[0].")
    if not hasattr(base_model, "transformer_blocks"):
        raise RuntimeError("Cannot find transformer.transformer_blocks")
    blocks = base_model.transformer_blocks
    if block_id > len(blocks):
        raise ValueError(
            f"Block id {block_id} exceeds number of blocks ({len(blocks)})"
        )
    return blocks[block_id - 1]


def make_added_cond_kwargs(
    batch_size: int,
    resolution: int,
    device: torch.device,
    dtype: torch.dtype,
    use_none: bool,
) -> dict[str, torch.Tensor | None]:
    if use_none:
        return {"resolution": None, "aspect_ratio": None}
    return {
        "resolution": torch.tensor(
            [resolution] * batch_size, device=device, dtype=torch.long
        ),
        "aspect_ratio": torch.tensor([1.0] * batch_size, device=device, dtype=dtype),
    }


def add_noise_at_timestep(
    scheduler: DDPMScheduler,
    latents: torch.Tensor,
    noise: torch.Tensor,
    timestep: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    timesteps = torch.full(
        (latents.shape[0],), timestep, device=latents.device, dtype=torch.long
    )
    noisy_latents = scheduler.add_noise(latents, noise, timesteps)
    return noisy_latents, timesteps


class AttentionRecorder:
    """Forward hooks that record reduced attention probabilities for selected blocks."""

    def __init__(
        self,
        transformer: Transformer2DModel,
        block_ids: Iterable[int],
        capture_self: bool = True,
        capture_cross: bool = True,
        max_tokens: int = 256,
    ) -> None:
        self.base_model = get_base_model(transformer)
        self.block_ids = list(block_ids)
        self.capture_self = capture_self
        self.capture_cross = capture_cross
        self.max_tokens = max_tokens
        self.handles = []
        self.buffers = []
        self.records: dict[str, torch.Tensor] = {}

    def __enter__(self):
        for block_id in self.block_ids:
            block = get_block(self.base_model, block_id)
            if self.capture_self and hasattr(block, "attn1"):
                self._register_attention(
                    block.attn1, f"b{block_id}.attn1", is_self=True
                )
            if (
                self.capture_cross
                and hasattr(block, "attn2")
                and block.attn2 is not None
            ):
                self._register_attention(
                    block.attn2,
                    f"b{block_id}.attn2",
                    is_self=False,
                )
        return self

    def __exit__(self, exc_type, exc, tb):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.buffers.clear()

    def _register_attention(self, attn_module, key: str, is_self: bool) -> None:
        state: dict[str, torch.Tensor] = {}
        self.buffers.append(state)

        def q_hook(_module, _inputs, output):
            state["q"] = output

        def k_hook(_module, _inputs, output):
            state["k"] = output

        def attn_hook(module, _inputs, _output):
            if "q" not in state or "k" not in state:
                return
            q, k = state["q"], state["k"]
            probs = self._attention_probs(module, q, k, is_self=is_self)
            self.records[key] = probs
            state.clear()

        if not hasattr(attn_module, "to_q") or not hasattr(attn_module, "to_k"):
            return
        self.handles.append(attn_module.to_q.register_forward_hook(q_hook))
        self.handles.append(attn_module.to_k.register_forward_hook(k_hook))
        self.handles.append(attn_module.register_forward_hook(attn_hook))

    def _select_token_subset(
        self, length: int, device: torch.device
    ) -> torch.Tensor | None:
        if self.max_tokens <= 0 or length <= self.max_tokens:
            return None
        return (
            torch.linspace(0, length - 1, self.max_tokens, device=device)
            .round()
            .long()
            .unique()
        )

    def _attention_probs(
        self, module, q: torch.Tensor, k: torch.Tensor, is_self: bool
    ) -> torch.Tensor:
        heads = int(getattr(module, "heads", 1))
        inner_dim = q.shape[-1]
        dim_head = inner_dim // heads

        q_idx = self._select_token_subset(q.shape[1], q.device)
        if q_idx is not None:
            q = q.index_select(1, q_idx)
            if is_self and k.shape[1] >= q_idx.max().item() + 1:
                k = k.index_select(1, q_idx)

        bsz = q.shape[0]
        q = q.view(bsz, q.shape[1], heads, dim_head).transpose(1, 2)
        k = k.view(bsz, k.shape[1], heads, dim_head).transpose(1, 2)

        scale = getattr(module, "scale", None)
        if scale is None:
            scale = dim_head**-0.5
        scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * float(scale)
        probs = torch.softmax(scores, dim=-1)
        return probs.mean(dim=1)


def forward_features(
    transformer: Transformer2DModel,
    noisy_latents: torch.Tensor,
    timesteps: torch.Tensor,
    prompt_embeds: torch.Tensor,
    hidden_blocks: Iterable[int],
    attention_blocks: Iterable[int],
    resolution: int,
    use_none_added_cond: bool,
    capture_attention: bool,
    capture_self_attention: bool,
    capture_cross_attention: bool,
    max_attention_tokens: int,
) -> tuple[dict[int, torch.Tensor], dict[str, torch.Tensor]]:
    base_model = get_base_model(transformer)
    hidden_records: dict[int, torch.Tensor] = {}
    handles = []

    def make_hidden_hook(block_id: int):
        def hook(_module, _inputs, output):
            tensor = output[0] if isinstance(output, (tuple, list)) else output
            if isinstance(tensor, torch.Tensor):
                hidden_records[block_id] = tensor

        return hook

    for block_id in hidden_blocks:
        block = get_block(base_model, block_id)
        handles.append(block.register_forward_hook(make_hidden_hook(block_id)))

    attention_context = (
        AttentionRecorder(
            transformer,
            attention_blocks,
            capture_self=capture_self_attention,
            capture_cross=capture_cross_attention,
            max_tokens=max_attention_tokens,
        )
        if capture_attention and attention_blocks
        else None
    )

    try:
        with ExitStack() as stack:
            recorder = (
                stack.enter_context(attention_context)
                if attention_context is not None
                else None
            )
            added_cond_kwargs = make_added_cond_kwargs(
                noisy_latents.shape[0],
                resolution,
                noisy_latents.device,
                noisy_latents.dtype,
                use_none=use_none_added_cond,
            )
            transformer(
                noisy_latents,
                encoder_hidden_states=prompt_embeds,
                encoder_attention_mask=None,
                timestep=timesteps,
                added_cond_kwargs=added_cond_kwargs,
                return_dict=False,
            )
            attention_records = recorder.records if recorder is not None else {}
    finally:
        for handle in handles:
            handle.remove()

    missing = [block_id for block_id in hidden_blocks if block_id not in hidden_records]
    if missing:
        raise RuntimeError(f"Failed to capture hidden states for blocks: {missing}")
    return hidden_records, attention_records


def closing_resize(
    image_path: str, input_size: int, block_num: int = 1
) -> PIL.Image.Image:
    im = Image.open(image_path)
    target_size = list(im.size)

    resize_parameter = min(target_size[0], target_size[1]) / input_size
    block_size = 8 * block_num
    target_size[0] = int(target_size[0] / resize_parameter) // block_size * block_size
    target_size[1] = int(target_size[1] / resize_parameter) // block_size * block_size
    img = im.resize(target_size)
    return img, target_size


def load_image_from_path(
    image_path: str, input_width: int, input_height: int = 0
) -> PIL.Image.Image:
    if input_height == 0:
        input_height = input_width
    img = Image.open(image_path).resize(
        (input_width, input_height), resample=PIL.Image.BICUBIC
    )
    return img


def load_target_images(args, input_width, input_height=0):
    """Load a single target image from --target_image_path."""
    if not args.target_image_path:
        raise ValueError("--target_image_path is required but was not provided.")
    return [load_image_from_path(args.target_image_path, input_width, input_height)]


def parse_args():
    parser = argparse.ArgumentParser(
        description="DiTCloak: Adversarial protection for PixArt-alpha diffusion models."
    )
    parser.add_argument(
        "--pretrained_model_name_or_path",
        type=str,
        required=True,
        help="Path to pretrained PixArt model or model identifier from huggingface.co/models.",
    )
    parser.add_argument("--revision", type=str, default=None)
    parser.add_argument("--variant", type=str, default=None)
    parser.add_argument("--tokenizer_name", type=str, default=None)
    parser.add_argument(
        "--instance_prompt",
        type=str,
        required=True,
        help="Prompt used as the PixArt-alpha training condition.",
    )
    parser.add_argument(
        "--instance_data_dir_for_adversarial",
        type=str,
        default=None,
        help="Folder containing images to add adversarial noise to.",
    )
    parser.add_argument(
        "-img",
        "--input_image_path",
        type=str,
        default=None,
        help="Path of a single input image.",
    )
    parser.add_argument(
        "-inp",
        "--input_dir_path",
        type=str,
        default=None,
        help="Path of the dir of images to be processed.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Directory where protected images are saved.",
    )
    parser.add_argument(
        "--output_name",
        type=str,
        default="protected_sample",
        help="Name stem when saving a single processed image.",
    )

    parser.add_argument(
        "-e",
        "--epsilon",
        type=int,
        default=16,
        help="Perturbation strength in pixel space (L-infinity bound).",
    )

    parser.add_argument(
        "--alpha",
        type=int,
        default=1,
        help="Per-step Linf PGD step size in pixel space.",
    )

    parser.add_argument(
        "-in_size",
        "--input_size",
        type=int,
        default=512,
        help="Square processing size for image protection.",
    )

    parser.add_argument(
        "-b",
        "--block_num",
        type=int,
        default=1,
        help="The number of partitioned blocks.",
    )

    parser.add_argument(
        "--w_target_noise",
        type=float,
        default=1.0,
        help="Weight for minimizing the target-relative noise prediction MSE.",
    )
    parser.add_argument(
        "--w_target_latent",
        type=float,
        default=1.0,
        help="Weight for the target latent reconstruction loss.",
    )
    parser.add_argument(
        "--non_resize",
        default=False,
        action="store_true",
        help="Whether to keep the original shape of the image or not.",
    )
    parser.add_argument(
        "--target_image_path",
        type=str,
        required=True,
        help="Path to the target image for adversarial protection.",
    )
    parser.add_argument(
        "--target_batch_size",
        type=int,
        default=1,
        help="Batch size used when encoding/extracting features from target images.",
    )
    parser.add_argument(
        "--protection_rounds",
        type=int,
        default=5,
        help="Number of surrogate/noise alternating rounds.",
    )
    parser.add_argument(
        "--surrogate_steps",
        type=int,
        default=20,
        help="LoRA surrogate optimizer steps per protection round.",
    )
    parser.add_argument(
        "--noise_steps_per_round",
        type=int,
        default=20,
        help="PGD noise update steps per protection round.",
    )
    parser.add_argument(
        "--surrogate_lr",
        type=float,
        default=3e-4,
        help="Learning rate for surrogate LoRA updates.",
    )
    parser.add_argument(
        "--surrogate_weight_decay",
        type=float,
        default=1e-2,
        help="AdamW weight decay for surrogate LoRA updates, aligned with DreamBooth LoRA.",
    )
    parser.add_argument(
        "--surrogate_adam_epsilon",
        type=float,
        default=1e-8,
        help="AdamW epsilon for surrogate LoRA updates, aligned with DreamBooth LoRA.",
    )
    parser.add_argument(
        "--surrogate_max_grad_norm",
        type=float,
        default=1.0,
        help="Gradient clipping norm for surrogate LoRA updates, aligned with DreamBooth LoRA.",
    )
    parser.add_argument(
        "--surrogate_rank",
        type=int,
        default=16,
        help="LoRA rank for the DiTCloak surrogate.",
    )
    parser.add_argument(
        "--surrogate_seed",
        type=int,
        default=42,
        help="Seed used when resetting the surrogate LoRA.",
    )
    parser.add_argument(
        "--surrogate_reset_each_round",
        action="store_true",
        help="Reset surrogate LoRA at the start of each protection round.",
    )
    parser.add_argument(
        "--hidden_blocks",
        type=int,
        default=3,
        help="Number of DiT blocks for hidden token-relation loss; count=1 uses the 50% depth block, otherwise blocks are sampled uniformly from 50% to 100% depth.",
    )
    parser.add_argument(
        "--w_hidden_trp",
        type=float,
        default=1.0,
        help="Weight for hidden token-relation loss in fused mode.",
    )
    parser.add_argument(
        "--attn_inconsistency_blocks",
        type=int,
        default=3,
        help="Number of DiT blocks for attention inconsistency loss; count=1 uses the 50% depth block, otherwise blocks are sampled uniformly from 50% to 100% depth.",
    )
    parser.add_argument(
        "--attn_max_tokens",
        type=int,
        default=256,
        help="Max visual tokens used to compute self-attention inconsistency loss; <=0 uses all tokens.",
    )
    parser.add_argument("--w_attn_inconsistency", type=float, default=1.0)

    parser.add_argument(
        "--use_none_added_cond",
        action="store_true",
        help="Use None resolution/aspect_ratio conditioning for the hidden token-relation branch.",
    )
    parser.add_argument("--seed", type=int, default=23, help="Random seed.")
    parser.add_argument(
        "--mixed_precision",
        type=str,
        default="fp16",
        choices=["no", "fp16", "bf16"],
        help="Model precision for PixArt components.",
    )
    parser.add_argument(
        "--tokenizer_max_length",
        type=int,
        default=120,
        help="Max tokenizer length for T5 (PixArt default: 120).",
    )
    parser.add_argument(
        "--text_encoder_use_attention_mask",
        action="store_true",
        help="Pass attention mask to T5 encoder.",
    )
    args = parser.parse_args()

    if (
        args.input_dir_path is None
        and args.instance_data_dir_for_adversarial is not None
    ):
        args.input_dir_path = args.instance_data_dir_for_adversarial
    if args.input_dir_path is None and args.input_image_path is None:
        raise ValueError(
            "Provide either --input_dir_path/--instance_data_dir_for_adversarial or --input_image_path."
        )
    if args.input_dir_path is not None and args.input_image_path is not None:
        raise ValueError("Use either directory mode or single-image mode, not both.")
    return args


def get_weight_dtype(mixed_precision):
    if mixed_precision == "bf16":
        return torch.bfloat16
    if mixed_precision == "fp16":
        return torch.float16
    return torch.float32


def same_seeds(seed):
    set_seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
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


def import_model_class_from_model_name_or_path(pretrained_model_name_or_path, revision):
    text_encoder_config = PretrainedConfig.from_pretrained(
        pretrained_model_name_or_path,
        subfolder="text_encoder",
        revision=revision,
    )
    model_class = text_encoder_config.architectures[0]
    if model_class == "T5EncoderModel":
        from transformers import T5EncoderModel

        return T5EncoderModel
    raise ValueError(f"{model_class} is not supported for PixArt-alpha.")


def tokenize_prompt(tokenizer, prompt, tokenizer_max_length=120):
    return tokenizer(
        prompt,
        truncation=True,
        padding="max_length",
        max_length=tokenizer_max_length,
        return_tensors="pt",
    )


def encode_prompt(
    text_encoder, input_ids, attention_mask, text_encoder_use_attention_mask=False
):
    text_input_ids = input_ids.to(text_encoder.device)
    attn_mask = (
        attention_mask.to(text_encoder.device)
        if text_encoder_use_attention_mask
        else None
    )
    with torch.no_grad():
        prompt_embeds = text_encoder(
            text_input_ids,
            attention_mask=attn_mask,
            return_dict=False,
        )[0]
    return prompt_embeds


def transformer_forward(
    transformer, noisy_latents, timesteps, encoder_hidden_states, attention_mask=None
):
    model_pred = transformer(
        noisy_latents,
        encoder_hidden_states=encoder_hidden_states,
        encoder_attention_mask=attention_mask,
        timestep=timesteps,
        added_cond_kwargs={"resolution": None, "aspect_ratio": None},
        return_dict=False,
    )[0]
    if model_pred.shape[1] != noisy_latents.shape[1]:
        model_pred, _ = torch.chunk(model_pred, 2, dim=1)
    return model_pred


def token_relation_matrix(hidden):
    hidden = F.normalize(hidden.float(), p=2, dim=-1, eps=1e-6)
    return torch.matmul(hidden, hidden.transpose(-1, -2))


def token_relation_distance(relation_a, relation_b):
    return F.mse_loss(relation_a, relation_b, reduction="sum")


class PixArtTargetModel(nn.Module):
    def __init__(
        self,
        transformer,
        vae,
        noise_scheduler,
        prompt_embeds,
        attention_mask=None,
        input_size=512,
        weight_dtype=torch.float16,
        hidden_blocks=None,
        w_hidden_trp=1.0,
        w_target_noise=1.0,
        w_target_latent=1.0,
        attn_inconsistency_blocks=None,
        attn_max_tokens=256,
        w_attn_inconsistency=1.0,
        use_none_added_cond=False,
        target_batch_size=1,
    ):
        super().__init__()
        self.transformer = transformer
        self.vae = vae
        self.noise_scheduler = noise_scheduler
        self.prompt_embeds = prompt_embeds
        self.attention_mask = attention_mask
        self.target_size = input_size
        self.weight_dtype = weight_dtype
        self.fn = nn.MSELoss(reduction="sum")
        self.target_info = None
        self.target_latents = None
        self.target_semantic_latents = None
        self.hidden_blocks = hidden_blocks or [1, 2, 3]
        self.w_hidden_trp = w_hidden_trp
        self.w_target_noise = w_target_noise
        self.w_target_latent = w_target_latent
        self.attn_inconsistency_blocks = attn_inconsistency_blocks or [1, 2, 3]
        self.attn_max_tokens = int(attn_max_tokens)
        self.w_attn_inconsistency = w_attn_inconsistency
        self.last_attn_inconsistency_objective = 0.0
        self.use_none_added_cond = use_none_added_cond
        self.last_hidden_trp_objective = 0.0
        self.last_target_noise_objective = 0.0
        self.target_batch_size = max(1, int(target_batch_size))
        self.last_sampled_hidden_timestep = None
        self.last_sampled_attn_timestep = None

    def set_target_info(self, target_info):
        self.target_info = target_info
        self.target_latents = None
        self.target_semantic_latents = None

    def encode_latents(self, x, sample=True):
        latent_dist = self.vae.encode(
            x.to(device=device, dtype=self.weight_dtype)
        ).latent_dist
        latents = latent_dist.sample() if sample else latent_dist.mean
        latents = latents * self.vae.config.scaling_factor
        return latents

    def get_target_latents(self):
        if self.target_info is None:
            raise ValueError(
                "target_info must be set before computing target-related losses"
            )
        if self.target_latents is not None:
            return self.target_latents

        latents = []
        with torch.no_grad():
            for start in range(0, self.target_info.shape[0], self.target_batch_size):
                end = min(start + self.target_batch_size, self.target_info.shape[0])
                latents.append(
                    self.encode_latents(self.target_info[start:end]).detach()
                )
        self.target_latents = torch.cat(latents, dim=0)
        return self.target_latents

    def get_target_semantic_latents(self):
        if self.target_info is None:
            raise ValueError(
                "target_info must be set before computing target-related losses"
            )
        if self.target_semantic_latents is not None:
            return self.target_semantic_latents

        latents = []
        with torch.no_grad():
            for start in range(0, self.target_info.shape[0], self.target_batch_size):
                end = min(start + self.target_batch_size, self.target_info.shape[0])
                target_semantic_info = self.pre_process(
                    self.target_info[start:end], self.target_size
                )
                latents.append(self.encode_latents(target_semantic_info).detach())
        self.target_semantic_latents = torch.cat(latents, dim=0)
        return self.target_semantic_latents

    def attention_matrix_distance(self, attn_a, attn_b):
        objectives = []
        for key, a in attn_a.items():
            if key not in attn_b:
                continue
            diff = a.float() - attn_b[key].float()
            objectives.append(diff.pow(2).sum(dim=(-1, -2)).mean())
        if not objectives:
            raise RuntimeError(
                "No matching self-attention matrices captured for attention inconsistency loss"
            )
        return torch.stack(objectives).mean()

    def predict_noise(self, latents, timesteps, noise):
        batch_size = latents.shape[0]
        noisy_latents = self.noise_scheduler.add_noise(latents, noise, timesteps)
        prompt_embeds = self.prompt_embeds.expand(batch_size, -1, -1)
        attention_mask = None
        if self.attention_mask is not None:
            attention_mask = self.attention_mask.expand(batch_size, -1)
        return transformer_forward(
            self.transformer,
            noisy_latents,
            timesteps,
            prompt_embeds.to(device=device, dtype=self.weight_dtype),
            attention_mask.to(device) if attention_mask is not None else None,
        )

    def diffusion_target_noise_loss(self, adv_latents, target_latents):
        batch_size = adv_latents.shape[0]
        if target_latents.shape[0] != batch_size:
            target_latents = target_latents.mean(dim=0, keepdim=True).expand(
                batch_size, -1, -1, -1
            )
        noise = torch.randn_like(adv_latents)
        timesteps = torch.randint(
            0,
            self.noise_scheduler.config.num_train_timesteps,
            (batch_size,),
            device=adv_latents.device,
        ).long()
        adv_noise = self.predict_noise(adv_latents, timesteps, noise)
        with torch.no_grad():
            target_noise = self.predict_noise(target_latents.detach(), timesteps, noise)
        return F.mse_loss(adv_noise.float(), target_noise.float(), reduction="sum")

    def compute_target_noise_objective(self, x):
        z_semantic = self.encode_latents(self.pre_process(x, self.target_size))
        target_semantic_latents = self.get_target_semantic_latents()
        objective = self.diffusion_target_noise_loss(
            z_semantic, target_semantic_latents
        )
        self.last_target_noise_objective = objective.detach().float().item()
        return objective

    def pre_process(self, x, target_size):
        processed_x = torch.zeros(
            [x.shape[0], x.shape[1], target_size, target_size], device=device
        )
        trans = transforms.RandomCrop(target_size)
        for idx in range(x.shape[0]):
            processed_x[idx] = trans(x[idx])
        return processed_x

    def extract_hidden_at_timestep(self, latents, noise, timestep, prompt_embeds):
        noisy_latents, timesteps = add_noise_at_timestep(
            self.noise_scheduler, latents, noise, timestep
        )
        hidden, _ = forward_features(
            self.transformer,
            noisy_latents,
            timesteps,
            prompt_embeds,
            hidden_blocks=self.hidden_blocks,
            attention_blocks=[],
            resolution=self.target_size,
            use_none_added_cond=self.use_none_added_cond,
            capture_attention=False,
            capture_self_attention=False,
            capture_cross_attention=False,
            max_attention_tokens=0,
        )
        return hidden

    def sample_shared_stage_timesteps(self):
        hidden_timestep = sample_global_timestep(
            int(self.noise_scheduler.config.num_train_timesteps)
        )
        attn_timestep = sample_global_timestep(
            int(self.noise_scheduler.config.num_train_timesteps)
        )
        self.last_sampled_hidden_timestep = hidden_timestep
        self.last_sampled_attn_timestep = attn_timestep
        return hidden_timestep, attn_timestep

    def compute_hidden_trp_objective(self, adv_latents, hidden_timestep):
        batch_size = adv_latents.shape[0]
        prompt_embeds = self.prompt_embeds.expand(batch_size, -1, -1).to(
            device=device, dtype=self.weight_dtype
        )
        target_latents = self.get_target_latents().to(
            device=adv_latents.device, dtype=adv_latents.dtype
        )
        target_latents = target_latents.mean(dim=0, keepdim=True).expand(
            batch_size, -1, -1, -1
        )

        trp_objectives = []
        noise = torch.randn_like(adv_latents)
        hidden_adv = self.extract_hidden_at_timestep(
            adv_latents, noise, hidden_timestep, prompt_embeds
        )
        with torch.no_grad():
            hidden_target = self.extract_hidden_at_timestep(
                target_latents.detach(),
                noise.detach(),
                hidden_timestep,
                prompt_embeds,
            )

        for block_id in self.hidden_blocks:
            rel_adv = token_relation_matrix(hidden_adv[block_id])
            rel_target = token_relation_matrix(hidden_target[block_id])
            target_dist = token_relation_distance(rel_adv, rel_target)
            trp_objectives.append(target_dist)

        trp_obj = torch.stack(trp_objectives).mean()
        self.last_hidden_trp_objective = trp_obj.detach().float().item()
        return trp_obj

    def compute_attn_inconsistency_objective(self, adv_latents, attn_timestep):
        if self.w_attn_inconsistency == 0 or not self.attn_inconsistency_blocks:
            self.last_attn_inconsistency_objective = 0.0
            return torch.tensor(0.0, device=adv_latents.device)

        batch_size = adv_latents.shape[0]
        prompt_embeds = self.prompt_embeds.expand(batch_size, -1, -1).to(
            device=device, dtype=self.weight_dtype
        )
        target_latents = self.get_target_latents().to(
            device=adv_latents.device, dtype=adv_latents.dtype
        )
        target_latents = target_latents.mean(dim=0, keepdim=True).expand(
            batch_size, -1, -1, -1
        )

        noise = torch.randn_like(adv_latents)
        noisy_adv, ts_adv = add_noise_at_timestep(
            self.noise_scheduler, adv_latents, noise, attn_timestep
        )
        noisy_target, ts_target = add_noise_at_timestep(
            self.noise_scheduler, target_latents.detach(), noise.detach(), attn_timestep
        )

        _, attn_adv = forward_features(
            self.transformer,
            noisy_adv,
            ts_adv,
            prompt_embeds,
            hidden_blocks=[],
            attention_blocks=self.attn_inconsistency_blocks,
            resolution=self.target_size,
            use_none_added_cond=self.use_none_added_cond,
            capture_attention=True,
            capture_self_attention=True,
            capture_cross_attention=False,
            max_attention_tokens=self.attn_max_tokens,
        )
        with torch.no_grad():
            _, attn_target = forward_features(
                self.transformer,
                noisy_target,
                ts_target,
                prompt_embeds,
                hidden_blocks=[],
                attention_blocks=self.attn_inconsistency_blocks,
                resolution=self.target_size,
                use_none_added_cond=self.use_none_added_cond,
                capture_attention=True,
                capture_self_attention=True,
                capture_cross_attention=False,
                max_attention_tokens=self.attn_max_tokens,
            )

        attn_obj = self.attention_matrix_distance(attn_adv, attn_target)
        self.last_attn_inconsistency_objective = attn_obj.detach().float().item()
        return attn_obj

    def compute_losses(self, x):
        zx = self.encode_latents(x)
        target_latents = self.get_target_latents()
        zy = target_latents.mean(dim=0, keepdim=True)
        loss_target_latent = self.fn(zx.float(), zy.float())
        loss_target_noise = self.compute_target_noise_objective(x)

        hidden_timestep, attn_timestep = self.sample_shared_stage_timesteps()
        hidden_trp_obj = self.compute_hidden_trp_objective(zx, hidden_timestep)
        attn_inconsistency_obj = self.compute_attn_inconsistency_objective(
            zx, attn_timestep
        )
        loss_total = (
            loss_target_latent * self.w_target_latent
            + loss_target_noise * self.w_target_noise
            + self.w_hidden_trp * hidden_trp_obj
            + self.w_attn_inconsistency * attn_inconsistency_obj
        )
        return loss_total, loss_target_latent

    def forward(self, x, components=False):
        loss_total, loss_target_latent = self.compute_losses(x)
        if components:
            return loss_target_latent
        return loss_total


LORA_TARGET_MODULES = [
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
]


def set_lora_trainable(transformer, trainable):
    for name, param in transformer.named_parameters():
        if "lora" in name.lower():
            param.requires_grad_(trainable)
        else:
            param.requires_grad_(False)


def get_lora_params(transformer):
    return [
        param
        for name, param in transformer.named_parameters()
        if "lora" in name.lower()
    ]


def cast_lora_params_to_float32(transformer):
    for name, param in transformer.named_parameters():
        if "lora" in name.lower() and param.dtype != torch.float32:
            param.data = param.data.float()
            if param.grad is not None:
                param.grad.data = param.grad.data.float()


def assert_lora_finite(transformer, context):
    for name, param in transformer.named_parameters():
        if "lora" in name.lower() and not torch.isfinite(param.detach()).all():
            raise FloatingPointError(
                f"Surrogate LoRA became non-finite after {context}: {name}"
            )


def make_surrogate_optimizer(transformer, lr, weight_decay, eps):
    params = get_lora_params(transformer)
    if not params:
        raise RuntimeError(
            "No LoRA parameters are available for the surrogate optimizer"
        )
    return torch.optim.AdamW(
        params, lr=lr, betas=(0.9, 0.999), weight_decay=weight_decay, eps=eps
    )


def snapshot_lora_state(transformer):
    return {
        name: param.detach().clone()
        for name, param in transformer.named_parameters()
        if "lora" in name.lower()
    }


def restore_lora_state(transformer, state):
    params = dict(transformer.named_parameters())
    for name, value in state.items():
        if name not in params:
            raise RuntimeError(
                f"LoRA parameter missing while restoring surrogate: {name}"
            )
        params[name].data.copy_(
            value.to(device=params[name].device, dtype=params[name].dtype)
        )


def build_lora_surrogate(transformer, rank):
    ensure_add_adapter_support(transformer)
    transformer.requires_grad_(False)
    lora_config = LoraConfig(
        r=rank,
        lora_alpha=rank,
        lora_dropout=0.0,
        init_lora_weights="gaussian",
        target_modules=LORA_TARGET_MODULES,
    )
    transformer.add_adapter(lora_config)
    set_lora_trainable(transformer, True)
    # Keep the fp16 base model frozen, but train LoRA in fp32.
    cast_lora_params_to_float32(transformer)
    initial_state = snapshot_lora_state(transformer)
    if not initial_state:
        raise RuntimeError("No LoRA parameters were created for the surrogate")
    assert_lora_finite(transformer, "initialization")
    set_lora_trainable(transformer, False)
    return initial_state


def surrogate_diffusion_loss(net, x_adv):
    with torch.no_grad():
        latents = net.encode_latents(x_adv.detach()).detach()
    batch_size = latents.shape[0]
    noise = torch.randn_like(latents)
    timesteps = torch.randint(
        0,
        net.noise_scheduler.config.num_train_timesteps,
        (batch_size,),
        device=latents.device,
    ).long()
    noisy_latents = net.noise_scheduler.add_noise(latents, noise, timesteps)
    prompt_embeds = net.prompt_embeds.expand(batch_size, -1, -1).to(
        device=device, dtype=net.weight_dtype
    )
    attention_mask = None
    if net.attention_mask is not None:
        attention_mask = net.attention_mask.expand(batch_size, -1).to(device)
    model_pred = transformer_forward(
        net.transformer, noisy_latents, timesteps, prompt_embeds, attention_mask
    )
    if net.noise_scheduler.config.prediction_type == "epsilon":
        target = noise
    elif net.noise_scheduler.config.prediction_type == "v_prediction":
        target = net.noise_scheduler.get_velocity(latents, noise, timesteps)
    else:
        raise ValueError(
            f"Unknown prediction type {net.noise_scheduler.config.prediction_type}"
        )
    return F.mse_loss(model_pred.float(), target.float(), reduction="mean")


def train_surrogate_lora(net, x_adv, optimizer, steps, max_grad_norm):
    set_lora_trainable(net.transformer, True)
    net.transformer.eval()
    net.vae.eval()
    lora_params = get_lora_params(net.transformer)
    losses = []
    for step_idx in range(max(0, int(steps))):
        loss = surrogate_diffusion_loss(net, x_adv)
        if not torch.isfinite(loss.detach()):
            raise FloatingPointError(
                f"Surrogate diffusion loss is non-finite at step {step_idx + 1}: {loss.item()}"
            )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if max_grad_norm is not None and max_grad_norm > 0:
            grad_norm = torch.nn.utils.clip_grad_norm_(
                lora_params, max_grad_norm, error_if_nonfinite=True
            )
            if not torch.isfinite(grad_norm.detach()):
                raise FloatingPointError(
                    f"Surrogate gradient norm is non-finite at step {step_idx + 1}"
                )
        optimizer.step()
        assert_lora_finite(net.transformer, f"surrogate optimizer step {step_idx + 1}")
        losses.append(loss.detach().float().item())
    set_lora_trainable(net.transformer, False)
    net.transformer.eval()
    return float(np.mean(losses)) if losses else 0.0


def make_model_input(x, delta):
    return torch.clamp(x + delta, min=-1.0, max=1.0)


def project_delta(x, delta, epsilon):
    delta = torch.clamp(delta, min=-epsilon, max=epsilon)
    x_adv = torch.clamp(x + delta, min=-1.0, max=1.0)
    return (x_adv - x).detach()


def ditcloak_perturb(config, x):
    net = config["net"]
    parameters = config["parameters"]
    epsilon = parameters["epsilon"]
    alpha = parameters["alpha"]
    protection_rounds = parameters["protection_rounds"]
    surrogate_steps = parameters["surrogate_steps"]
    noise_steps_per_round = parameters["noise_steps_per_round"]
    surrogate_lr = parameters["surrogate_lr"]
    surrogate_weight_decay = parameters["surrogate_weight_decay"]
    surrogate_adam_epsilon = parameters["surrogate_adam_epsilon"]
    surrogate_max_grad_norm = parameters["surrogate_max_grad_norm"]
    reset_each_round = parameters["surrogate_reset_each_round"]
    initial_lora_state = config["initial_lora_state"]

    restore_lora_state(net.transformer, initial_lora_state)
    set_lora_trainable(net.transformer, False)
    optimizer = make_surrogate_optimizer(
        net.transformer, surrogate_lr, surrogate_weight_decay, surrogate_adam_epsilon
    )

    delta = torch.empty_like(x).uniform_(-epsilon, epsilon)
    delta = project_delta(x, delta, epsilon)

    global_step = 0
    total_noise_steps = protection_rounds * noise_steps_per_round
    for round_idx in range(protection_rounds):
        if reset_each_round and round_idx > 0:
            restore_lora_state(net.transformer, initial_lora_state)
            optimizer = make_surrogate_optimizer(
                net.transformer,
                surrogate_lr,
                surrogate_weight_decay,
                surrogate_adam_epsilon,
            )

        x_adv_for_surrogate = make_model_input(x, delta).detach()
        db_loss = train_surrogate_lora(
            net,
            x_adv_for_surrogate,
            optimizer,
            surrogate_steps,
            surrogate_max_grad_norm,
        )
        print(
            f"[DiTCloak] round {round_idx + 1}/{protection_rounds}, surrogate_steps: {surrogate_steps}, db_loss: {db_loss:.6f}"
        )

        for _ in range(noise_steps_per_round):
            global_step += 1
            delta = delta.detach().requires_grad_(True)
            model_input = make_model_input(x, delta)
            loss_total, loss_target_latent = net.compute_losses(model_input)
            objective = -loss_total

            if global_step % 10 == 0 or global_step == total_noise_steps:
                hidden_log = ""
                if hasattr(net, "last_hidden_trp_objective"):
                    hidden_log = f", hidden_trp: {net.last_hidden_trp_objective:.6f}"
                    if getattr(net, "last_sampled_hidden_timestep", None) is not None:
                        hidden_log += f", hidden_t: {net.last_sampled_hidden_timestep}"
                attn_log = ""
                if hasattr(net, "last_attn_inconsistency_objective"):
                    attn_log = (
                        f", attn_inconsistency: "
                        f"{net.last_attn_inconsistency_objective:.6f}"
                    )
                    if getattr(net, "last_sampled_attn_timestep", None) is not None:
                        attn_log += f", attn_t: {net.last_sampled_attn_timestep}"
                target_noise_log = ""
                if hasattr(net, "last_target_noise_objective"):
                    target_noise_log = (
                        f", target_noise: {net.last_target_noise_objective:.6f}"
                    )
                print(
                    f"[DiTCloak-PGD] step {global_step}/{total_noise_steps}, "
                    f"loss: {objective.item():.6f}, "
                    f"target_latent: {loss_target_latent.item():.6f}, "
                    f"{hidden_log}"
                    f"{attn_log}"
                    f"{target_noise_log}"
                )

            grad = torch.autograd.grad(objective, delta)[0]
            delta = delta.detach() + alpha * grad.sign()
            delta = project_delta(x, delta, epsilon)

    return make_model_input(x, delta).detach()


def init_pixart_ditcloak(args):
    same_seeds(args.seed)
    text_encoder_cls = import_model_class_from_model_name_or_path(
        args.pretrained_model_name_or_path, args.revision
    )
    tokenizer_path = args.tokenizer_name or args.pretrained_model_name_or_path
    if args.tokenizer_name:
        tokenizer = T5Tokenizer.from_pretrained(tokenizer_path, revision=args.revision)
    else:
        tokenizer = T5Tokenizer.from_pretrained(
            tokenizer_path, subfolder="tokenizer", revision=args.revision
        )
    noise_scheduler = DDPMScheduler.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="scheduler"
    )
    text_encoder = text_encoder_cls.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="text_encoder",
        revision=args.revision,
        variant=args.variant,
    )
    vae = AutoencoderKL.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="vae",
        revision=args.revision,
        variant=args.variant,
    )
    transformer = Transformer2DModel.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="transformer",
        revision=args.revision,
        variant=args.variant,
    )
    ensure_add_adapter_support(transformer)
    weight_dtype = get_weight_dtype(args.mixed_precision)
    transformer.requires_grad_(False)
    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    transformer.to(device=device, dtype=weight_dtype)
    vae.to(device=device, dtype=weight_dtype)
    text_encoder.to(device=device, dtype=weight_dtype)
    transformer.eval()
    vae.eval()
    text_encoder.eval()

    same_seeds(args.surrogate_seed)
    initial_lora_state = build_lora_surrogate(transformer, args.surrogate_rank)
    same_seeds(args.seed)

    tokenized_prompt = tokenize_prompt(
        tokenizer, args.instance_prompt, args.tokenizer_max_length
    )
    attention_mask = (
        tokenized_prompt.attention_mask
        if args.text_encoder_use_attention_mask
        else None
    )
    prompt_embeds = encode_prompt(
        text_encoder,
        tokenized_prompt.input_ids,
        tokenized_prompt.attention_mask,
        text_encoder_use_attention_mask=args.text_encoder_use_attention_mask,
    ).detach()

    num_layers = len(get_base_model(transformer).transformer_blocks)
    hidden_blocks = resolve_tail_block_indices(
        args.hidden_blocks, num_layers, "--hidden_blocks"
    )
    attn_inconsistency_blocks = resolve_tail_block_indices(
        args.attn_inconsistency_blocks,
        num_layers,
        "--attn_inconsistency_blocks",
    )
    if args.w_attn_inconsistency != 0 and not attn_inconsistency_blocks:
        raise ValueError(
            "--attn_inconsistency_blocks must contain at least one block id when --w_attn_inconsistency is non-zero"
        )

    net = PixArtTargetModel(
        transformer=transformer,
        vae=vae,
        noise_scheduler=noise_scheduler,
        prompt_embeds=prompt_embeds,
        attention_mask=attention_mask,
        input_size=args.input_size,
        weight_dtype=weight_dtype,
        hidden_blocks=hidden_blocks,
        w_hidden_trp=args.w_hidden_trp,
        w_target_noise=args.w_target_noise,
        w_target_latent=args.w_target_latent,
        attn_inconsistency_blocks=attn_inconsistency_blocks,
        attn_max_tokens=args.attn_max_tokens,
        w_attn_inconsistency=args.w_attn_inconsistency,
        use_none_added_cond=args.use_none_added_cond,
        target_batch_size=args.target_batch_size,
    )
    net.eval()

    parameters = {
        "epsilon": args.epsilon / 255.0 * (1 - (-1)),
        "alpha": args.alpha / 255.0 * (1 - (-1)),
        "input_size": args.input_size,
        "protection_rounds": args.protection_rounds,
        "surrogate_steps": args.surrogate_steps,
        "noise_steps_per_round": args.noise_steps_per_round,
        "surrogate_lr": args.surrogate_lr,
        "surrogate_weight_decay": args.surrogate_weight_decay,
        "surrogate_adam_epsilon": args.surrogate_adam_epsilon,
        "surrogate_max_grad_norm": args.surrogate_max_grad_norm,
        "surrogate_reset_each_round": args.surrogate_reset_each_round,
        "w_hidden_trp": args.w_hidden_trp,
        "w_target_latent": args.w_target_latent,
        "attn_inconsistency_blocks": attn_inconsistency_blocks,
        "attn_max_tokens": args.attn_max_tokens,
        "w_attn_inconsistency": args.w_attn_inconsistency,
    }
    return {
        "net": net,
        "parameters": parameters,
        "initial_lora_state": initial_lora_state,
    }


def infer(img, config, tar_imgs=None):
    net = config["net"]
    parameters = config["parameters"]
    epsilon = parameters["epsilon"]
    alpha = parameters["alpha"]
    input_size = parameters["input_size"]
    trans = transforms.Compose([transforms.ToTensor()])

    img = np.array(img).astype(np.float32) / 127.5 - 1.0
    img = img[:, :, :3]
    if tar_imgs is None:
        raise ValueError("At least one target image is required.")
    if not isinstance(tar_imgs, (list, tuple)):
        tar_imgs = [tar_imgs]
    target_arrays = []
    for tar_img in tar_imgs:
        tar_img = np.array(tar_img).astype(np.float32) / 127.5 - 1.0
        target_arrays.append(tar_img[:, :, :3])

    data_source = torch.zeros([1, 3, img.shape[0], img.shape[1]], device=device)
    data_source[0] = trans(img).to(device)

    target_info = torch.zeros(
        [len(target_arrays), 3, img.shape[0], img.shape[1]], device=device
    )
    for idx, target_array in enumerate(target_arrays):
        target_info[idx] = trans(target_array).to(device)
    if hasattr(net, "set_target_info"):
        net.set_target_info(target_info)
    else:
        net.target_info = target_info
    net.target_size = input_size
    attack_output = ditcloak_perturb(config, data_source)

    output = attack_output[0]
    save_adv = torch.clamp((output + 1.0) / 2.0, min=0.0, max=1.0).detach()
    grid_adv = 255.0 * save_adv.permute(1, 2, 0).cpu().numpy()
    return grid_adv


def build_save_dir(output_dir):
    save_dir = Path(output_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    return save_dir


def process_directory(args, config):
    image_dir_path = args.input_dir_path
    input_size = args.input_size
    block_num = args.block_num
    resize = args.non_resize
    bls = input_size // block_num
    save_dir = build_save_dir(args.output_dir)

    image_paths = sorted(
        p
        for p in Path(image_dir_path).iterdir()
        if p.suffix.lower() in IMAGE_EXTENSIONS
    )
    for image_path in image_paths:
        if resize:
            img, target_size = closing_resize(str(image_path), input_size, block_num)
            bls_h = target_size[0] // block_num
            bls_w = target_size[1] // block_num
            tar_imgs = load_target_images(args, target_size[0], target_size[1])
        else:
            img = load_image_from_path(str(image_path), input_size)
            tar_imgs = load_target_images(args, input_size)
            bls_h = bls_w = bls
            target_size = [input_size, input_size]
        output_image = np.zeros([target_size[1], target_size[0], 3])
        for i in range(block_num):
            for j in range(block_num):
                img_block = Image.fromarray(
                    np.array(img)[
                        bls_w * i : bls_w * i + bls_w, bls_h * j : bls_h * j + bls_h
                    ]
                )
                tar_blocks = [
                    Image.fromarray(
                        np.array(tar_img)[
                            bls_w * i : bls_w * i + bls_w, bls_h * j : bls_h * j + bls_h
                        ]
                    )
                    for tar_img in tar_imgs
                ]
                output_image[
                    bls_w * i : bls_w * i + bls_w, bls_h * j : bls_h * j + bls_h
                ] = infer(
                    img_block,
                    config,
                    tar_blocks,
                )
        output = Image.fromarray(output_image.astype(np.uint8))
        output_name = f"{image_path.stem}.png"
        output_path = save_dir / output_name
        output.save(output_path)
        print(f"Saved noised image to {output_path}")


def process_single_image(args, config):
    input_size = args.input_size
    block_num = args.block_num
    resize = args.non_resize
    bls = input_size // block_num

    if resize:
        img, target_size = closing_resize(args.input_image_path, input_size, block_num)
        bls_h = target_size[0] // block_num
        bls_w = target_size[1] // block_num
        tar_imgs = load_target_images(args, target_size[0], target_size[1])
    else:
        img = load_image_from_path(args.input_image_path, input_size)
        tar_imgs = load_target_images(args, input_size)
        bls_h = bls_w = bls
        target_size = [input_size, input_size]

    output_image = np.zeros([target_size[1], target_size[0], 3])
    for i in range(block_num):
        for j in range(block_num):
            img_block = Image.fromarray(
                np.array(img)[
                    bls_w * i : bls_w * i + bls_w, bls_h * j : bls_h * j + bls_h
                ]
            )
            tar_blocks = [
                Image.fromarray(
                    np.array(tar_img)[
                        bls_w * i : bls_w * i + bls_w, bls_h * j : bls_h * j + bls_h
                    ]
                )
                for tar_img in tar_imgs
            ]
            output_image[
                bls_w * i : bls_w * i + bls_w, bls_h * j : bls_h * j + bls_h
            ] = infer(
                img_block,
                config,
                tar_blocks,
            )

    output = Image.fromarray(output_image.astype(np.uint8))
    save_dir = build_save_dir(args.output_dir)
    save_parameter = (
        f"_{args.epsilon}_{args.input_size}_{args.block_num}_"
        f"{args.w_target_noise}_{args.w_target_latent}_{int(args.non_resize)}.png"
    )
    output_name = args.output_name + save_parameter
    output_path = save_dir / output_name
    output.save(output_path)
    print(f"Saved noised image to {output_path}")


def main():
    args = parse_args()
    config = init_pixart_ditcloak(args)
    config["parameters"]["input_size"] = args.input_size // args.block_num
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"Using target image: {args.target_image_path}")

    if args.input_dir_path:
        process_directory(args, config)
    else:
        process_single_image(args, config)


if __name__ == "__main__":
    main()
