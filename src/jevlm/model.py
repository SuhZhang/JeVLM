"""Public from_pretrained/generate API for the three supported backbones."""

from __future__ import annotations

from typing import Self

from .config import EngineConfig, PilotConfig, SamplingConfig, Variant, resolve_backbone
from .inference import GenerationResult
from .inputs import Question


class NativeVLM:
    """Native CoT with all candidate images in one vLLM request."""

    variant: Variant = "native"

    def __init__(self, runtime, sampling: SamplingConfig):
        self._runtime = runtime
        self.sampling = sampling

    @classmethod
    def from_pretrained(
        cls,
        model: str,
        *,
        backbone: str | None = None,
        engine_config: EngineConfig | None = None,
        sampling: SamplingConfig | None = None,
    ) -> Self:
        """Load one frozen backbone into a resident vLLM engine.

        Select the GPU with CUDA_VISIBLE_DEVICES before starting Python.
        Construct the model under a ``if __name__ == '__main__'`` guard.
        """
        from .runtime import Runtime

        spec, location = resolve_backbone(model, backbone)
        engine_config = engine_config or EngineConfig()
        sampling = sampling or SamplingConfig()
        if sampling.max_new_tokens >= engine_config.max_model_len:
            raise ValueError("max_model_len must leave room for the prompt and generated tokens.")
        return cls(Runtime(spec, location, engine_config), sampling)

    def generate(
        self, question: Question, *, pilot_config: PilotConfig | None = None
    ) -> GenerationResult:
        """Answer a question in a fresh session using the loaded model."""
        if self.variant == "native" and pilot_config is not None:
            raise ValueError("Native CoT does not use a Pilot configuration.")
        if self.variant != "native" and pilot_config is None:
            pilot_config = PilotConfig.for_variant(self.variant)
        return self._runtime.generate(question, self.variant, self.sampling, pilot_config)

    def close(self) -> None:
        self._runtime.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()


class JeVLMStar(NativeVLM):
    """JeVLM*: Reasoning Gate thresholds (0.3, 0.3), evidence threshold 0.1."""

    variant: Variant = "jevlm_star"


class JeVLM(NativeVLM):
    """JeVLM: Reasoning Gate thresholds (0.3, 0.9), evidence threshold 0.1."""

    variant: Variant = "jevlm"
