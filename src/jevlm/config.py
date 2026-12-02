"""Backbone, sampling, and Pilot settings."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

Variant = Literal["native", "jevlm_star", "jevlm"]
InputProfile = Literal["image", "video"]


@dataclass(frozen=True)
class Backbone:
    name: str
    repository: str
    family: Literal["qwen", "gemma"]
    quantization: str | None = None
    reasoning_effort: str | None = None


BACKBONES = {
    "qwen3.5-9b": Backbone("qwen3.5-9b", "Qwen/Qwen3.5-9B", "qwen"),
    "qwen3.8-27b-fp8": Backbone(
        "qwen3.8-27b-fp8",
        "Qwen/Qwen3.8-27B-FP8",
        "qwen",
        quantization="fp8",
        reasoning_effort="xhigh",
    ),
    "gemma-4-12b-it": Backbone("gemma-4-12b-it", "google/gemma-4-12B-it", "gemma"),
}


def resolve_backbone(model: str, backbone: str | None = None) -> tuple[Backbone, str]:
    """Resolve a registered name, Hub ID, or local checkpoint directory."""
    key = (backbone or Path(model).name).lower()
    if key not in BACKBONES:
        raise ValueError(f"Unknown backbone {key!r}. Choose one of {tuple(BACKBONES)}.")
    spec = BACKBONES[key]
    if model.lower() in (spec.name, spec.repository.lower()) and not Path(model).is_dir():
        return spec, spec.repository
    if not Path(model).is_dir():
        raise ValueError(f"Checkpoint directory does not exist: {model}")
    return spec, str(Path(model).resolve())


@dataclass(frozen=True)
class SamplingConfig:
    max_new_tokens: int = 131_072
    temperature: float = 1.0
    top_p: float = 0.95
    top_k: int = 20
    presence_penalty: float = 0.0
    repetition_penalty: float = 1.0

    def __post_init__(self) -> None:
        if self.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive.")
        if self.temperature < 0 or not 0 < self.top_p <= 1:
            raise ValueError("Invalid temperature or top_p.")
        if self.top_k != -1 and self.top_k < 1:
            raise ValueError("top_k must be -1 or positive.")
        if self.repetition_penalty <= 0:
            raise ValueError("repetition_penalty must be positive.")


@dataclass(frozen=True)
class PilotConfig:
    """Reasoning Gate thresholds θ₁, θ₂:K and Evidence Selector threshold τ."""

    start_threshold: float = 0.3
    continue_threshold: float = 0.9
    evidence_threshold: float = 0.1
    decision_interval: int = 1024

    def __post_init__(self) -> None:
        for value in (self.start_threshold, self.continue_threshold, self.evidence_threshold):
            if not 0 <= value <= 1:
                raise ValueError("Pilot thresholds must be in [0, 1].")
        if self.decision_interval < 1:
            raise ValueError("decision_interval must be positive.")

    @classmethod
    def for_variant(cls, variant: Variant) -> "PilotConfig":
        if variant not in ("jevlm", "jevlm_star"):
            raise ValueError(f"No Pilot configuration for {variant!r}.")
        return cls(continue_threshold=0.3 if variant == "jevlm_star" else 0.9)


@dataclass(frozen=True)
class EngineConfig:
    input_profile: InputProfile = "image"
    max_model_len: int = 262_144
    kv_cache_memory_bytes: int = 32 * 1024**3
    gpu_memory_utilization: float = 0.88

    def __post_init__(self) -> None:
        if self.input_profile not in ("image", "video"):
            raise ValueError("input_profile must be 'image' or 'video'.")
        if self.max_model_len < 1 or self.kv_cache_memory_bytes < 1:
            raise ValueError("Context and cache sizes must be positive.")
        if not 0 < self.gpu_memory_utilization <= 1:
            raise ValueError("gpu_memory_utilization must be in (0, 1].")

    @property
    def max_images(self) -> int:
        return 64 if self.input_profile == "video" else 32

    def processor_kwargs(self, backbone: Backbone) -> dict:
        if backbone.family == "gemma":
            return {"max_soft_tokens": 280}
        return {
            "size": {
                "longest_edge": 262_144 if self.input_profile == "video" else 1_048_576,
                "shortest_edge": 4096,
            }
        }

    def engine_kwargs(self, backbone: Backbone, model: str) -> dict:
        options = dict(
            model=model,
            dtype="bfloat16",
            quantization=backbone.quantization,
            max_model_len=self.max_model_len,
            max_num_seqs=81,
            max_num_batched_tokens=32768,
            kv_cache_memory_bytes=self.kv_cache_memory_bytes,
            gpu_memory_utilization=self.gpu_memory_utilization,
            enable_prefix_caching=True,
            enable_chunked_prefill=True,
            mm_processor_cache_gb=1,
            limit_mm_per_prompt={"image": self.max_images, "video": 0},
            mm_processor_kwargs=self.processor_kwargs(backbone),
            disable_log_stats=True,
            logprobs_mode="raw_logits",
            async_scheduling=False,
        )
        if backbone.family == "qwen":
            options.update(
                mamba_cache_mode="align",
                prefix_match_unit=16,
                scheduler_cls="jevlm.backends.scheduler.PilotScheduler",
            )
        else:
            options.update(block_size=16, disable_chunked_mm_input=True)
            options["limit_mm_per_prompt"]["audio"] = 0
        return options
