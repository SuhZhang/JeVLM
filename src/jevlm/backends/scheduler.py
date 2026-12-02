"""Fine prefix matching for Pilot and native hybrid cache alignment for Jet."""

import threading
from contextlib import contextmanager

from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import MambaSpec


def _is_pilot(request) -> bool:
    salted = (request.cache_salt or "").startswith("jevlm-pilot:")
    named = request.request_id.startswith("jevlm-pilot-")
    if salted != named:
        raise RuntimeError("Pilot request namespace and cache salt disagree.")
    return salted


class PilotScheduler(Scheduler):
    """Scope vLLM's complete hybrid prefix reuse to Pilot requests.

    Jet keeps the model's physical block alignment. Pilot matches 16-token prefix
    boundaries using vLLM's attention and recurrent-state copy operations.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        coordinator = self.kv_cache_manager.coordinator
        valid = (
            not self.scheduler_config.async_scheduling
            and self.block_size >= 16
            and self.block_size % 16 == 0
            and self.hash_block_size == 16
            and self.need_mamba_block_aligned_split
            and self.mamba_partial_cache_hit
            and not self.mamba_shared_prefix_checkpoint
            and not self.mamba_has_prefill_checkpoint_blocks
            and self.cache_config.mamba_cache_mode == "align"
            and coordinator.enable_partial_hash_hits
        )
        if not valid:
            raise RuntimeError(
                "Unsupported Qwen hybrid-cache layout. Use the documented vLLM build."
            )
        for group in self.kv_cache_manager.kv_cache_config.kv_cache_groups:
            spec = group.kv_cache_spec
            if spec.block_size != self.block_size or (
                isinstance(spec, MambaSpec)
                and (spec.num_speculative_blocks != 0 or spec.num_prefill_checkpoint_blocks != 0)
            ):
                raise RuntimeError("Unsupported hybrid-cache block configuration.")
        self._owner_thread = threading.get_ident()
        lookup = self.kv_cache_manager.get_computed_blocks

        def scoped_lookup(request):
            with self._request_policy(request):
                return lookup(request)

        self.kv_cache_manager.get_computed_blocks = scoped_lookup
        cache = coordinator.cache_blocks

        def scoped_cache(request, num_computed_tokens):
            with self._request_policy(request):
                return cache(request, num_computed_tokens)

        coordinator.cache_blocks = scoped_cache

    @contextmanager
    def _request_policy(self, request):
        if threading.get_ident() != self._owner_thread:
            raise RuntimeError("The cache policy requires a serialized scheduler.")
        if _is_pilot(request):
            yield
            return
        coordinator = self.kv_cache_manager.coordinator
        managers = coordinator.single_type_managers
        previous = (
            self.hash_block_size,
            self.mamba_partial_cache_hit,
            self.mamba_shared_prefix_checkpoint,
            coordinator.enable_partial_hash_hits,
            [manager.cache_hit_alignment_tokens for manager in managers],
        )
        try:
            self.hash_block_size = self.block_size
            self.mamba_partial_cache_hit = False
            self.mamba_shared_prefix_checkpoint = False
            coordinator.enable_partial_hash_hits = False
            for manager in managers:
                manager.cache_hit_alignment_tokens = self.block_size
            yield
        finally:
            (
                self.hash_block_size,
                self.mamba_partial_cache_hit,
                self.mamba_shared_prefix_checkpoint,
                coordinator.enable_partial_hash_hits,
                alignments,
            ) = previous
            for manager, alignment in zip(managers, alignments, strict=True):
                manager.cache_hit_alignment_tokens = alignment

    def _mamba_block_aligned_split(self, request, *args, **kwargs):
        with self._request_policy(request):
            return super()._mamba_block_aligned_split(request, *args, **kwargs)
