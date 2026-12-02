"""One vLLM engine shared by Pilot branches and a persistent Jet stream."""

from __future__ import annotations

import asyncio
import math
import uuid
from contextlib import suppress
from dataclasses import dataclass

from ..config import Backbone, EngineConfig, SamplingConfig
from ..inputs import Question
from ..prompts import PromptBuilder


@dataclass(frozen=True)
class GenerationChunk:
    tokens: list[int]
    stopped: bool


class VLLMBackend:
    def __init__(self, backbone: Backbone, model: str, config: EngineConfig):
        from transformers import AutoConfig, AutoTokenizer
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.v1.engine.async_llm import AsyncLLM

        model_config = AutoConfig.from_pretrained(model)
        expected_type = "gemma4_unified" if backbone.family == "gemma" else "qwen3_5"
        quantization = getattr(model_config, "quantization_config", None) or {}
        if (
            model_config.model_type != expected_type
            or quantization.get("quant_method") != backbone.quantization
        ):
            raise ValueError("Checkpoint architecture or quantization does not match the backbone.")
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.prompts = PromptBuilder(self.tokenizer, backbone)
        self.config = config
        self.engine = AsyncLLM.from_engine_args(
            AsyncEngineArgs(**config.engine_kwargs(backbone, model))
        )

    def prepare(self, question: Question) -> CandidatePool:
        if len(question.images) > self.config.max_images:
            raise ValueError(f"This engine accepts at most {self.config.max_images} images.")
        return CandidatePool(question)

    def shutdown(self) -> None:
        self.engine.shutdown()


class CandidatePool:
    def __init__(self, question: Question):
        self.question = question
        self.cache: dict = {}
        self.key = uuid.uuid4().hex

    def load(self, ids: list[int]) -> list:
        for image_id in ids:
            if image_id not in self.cache:
                self.cache[image_id] = self.question.images[image_id - 1].load()
        return [self.cache[image_id] for image_id in ids]

    def prompt(self, text: str, ids: list[int], *, role: str) -> dict:
        salt = f"jevlm-{role}:{self.key}"
        prompt = {"prompt": text, "cache_salt": salt}
        if ids:
            prompt.update(self.media(ids, role=role))
        return prompt

    def media(self, ids: list[int], *, role: str) -> dict:
        return {
            "multi_modal_data": {"image": self.load(ids)},
            "multi_modal_uuids": {"image": [f"jevlm-{role}:{self.key}:image:{i}" for i in ids]},
        }

    def close(self) -> None:
        for image in self.cache.values():
            image.close()
        self.cache.clear()


class JetSession:
    """Keep the native request, KV state, and sampling position alive across turns."""

    def __init__(
        self,
        backend: VLLMBackend,
        pool: CandidatePool,
        ids: list[int],
        sampling: SamplingConfig,
        *,
        thinking: bool,
        native: bool = False,
    ):
        self.backend, self.pool, self.sampling = backend, pool, sampling
        self.request_id = f"jevlm-jet-{pool.key}"
        text = backend.prompts.initial_jet(pool.question, ids, thinking=thinking, native=native)
        self.initial_prompt = pool.prompt(text, ids, role="jet")
        self.input_queue: asyncio.Queue = asyncio.Queue()
        self.output_queue: asyncio.Queue = asyncio.Queue()
        self.reader: asyncio.Task | None = None
        self.generated: list[int] = []
        self.segment: list[int] = []
        self.delivered = list(ids)

    def _params(self, count: int):
        from vllm.sampling_params import RequestOutputKind, SamplingParams

        return SamplingParams(
            temperature=self.sampling.temperature,
            top_p=self.sampling.top_p,
            top_k=self.sampling.top_k,
            presence_penalty=self.sampling.presence_penalty,
            repetition_penalty=self.sampling.repetition_penalty,
            seed=self.pool.question.seed,
            max_tokens=count,
            output_kind=RequestOutputKind.DELTA,
        )

    async def _inputs(self):
        while True:
            yield await self.input_queue.get()

    async def _read(self, params) -> None:
        tokens = []
        try:
            async for output in self.backend.engine.generate(
                self._inputs(), params, self.request_id
            ):
                completion = output.outputs[0]
                tokens.extend(completion.token_ids)
                if completion.finish_reason:
                    await self.output_queue.put(
                        GenerationChunk(tokens, stopped=completion.finish_reason == "stop")
                    )
                    tokens = []
        except Exception as exc:
            await self.output_queue.put(exc)

    async def generate(
        self, count: int, new_images: list[int] | None = None, *, answer: bool = False
    ) -> GenerationChunk:
        from vllm.engine.protocol import StreamingInput

        new_images = new_images or []
        if not 0 < count <= self.sampling.max_new_tokens - len(self.generated):
            raise ValueError("Jet request exceeds the remaining output budget.")
        if set(new_images) & set(self.delivered):
            raise ValueError("An image cannot be delivered twice.")
        params = self._params(count)
        if self.reader is None:
            if new_images or answer:
                raise ValueError("Start Jet before adding a continuation.")
            prompt = self.initial_prompt
            self.reader = asyncio.create_task(self._read(params))
        else:
            extra = ""
            if new_images or answer:
                segment = self.backend.tokenizer.decode(self.segment, skip_special_tokens=False)
                extra = self.backend.prompts.jet_continuation(
                    self.pool.question, new_images, segment, answer=answer
                )
            # The last sampled token has not yet been consumed by the paused stream.
            prompt = {
                "prompt_token_ids": [self.generated[-1]]
                + self.backend.tokenizer.encode(extra, add_special_tokens=False)
            }
            if new_images:
                prompt.update(self.pool.media(new_images, role="jet"))
        await self.input_queue.put(StreamingInput(prompt=prompt, sampling_params=params))
        chunk = await self.output_queue.get()
        if isinstance(chunk, Exception):
            raise chunk
        if not chunk.tokens or len(chunk.tokens) > count:
            raise RuntimeError("vLLM returned an invalid Jet completion.")
        if new_images or answer:
            self.segment = []
        self.generated.extend(chunk.tokens)
        self.segment.extend(chunk.tokens)
        self.delivered.extend(new_images)
        return chunk

    async def close(self) -> None:
        try:
            if self.reader is not None:
                await self.backend.engine.abort(self.request_id)
        finally:
            if self.reader is not None:
                self.reader.cancel()
                with suppress(asyncio.CancelledError):
                    await self.reader
                self.reader = None


class PilotSession:
    """Score independent A/B branches against a shared evidence prefix."""

    def __init__(self, backend: VLLMBackend, pool: CandidatePool):
        self.backend, self.pool = backend, pool
        self.state = backend.prompts.pilot_state(pool.question)
        self.serial = 0
        self.label_ids = [
            backend.tokenizer.encode(label, add_special_tokens=False) for label in ("A", "B")
        ]
        if any(len(ids) != 1 for ids in self.label_ids):
            raise ValueError("Pilot labels A and B must each encode to one token.")
        self.label_ids = [ids[0] for ids in self.label_ids]

    def delivered(self, ids: list[int], at_token: int) -> None:
        if ids:
            self.state.append(f"Delivered original image IDs at completion token {at_token}: {ids}")

    def reasoning(self, tokens: list[int], at_token: int) -> None:
        """Append this loop's reasoning with its cumulative completion position."""
        text = self.backend.tokenizer.decode(tokens, skip_special_tokens=False)
        if text:
            self.state.append(f"Partial reasoning through completion token {at_token}:\n{text}")

    def _request_id(self) -> str:
        self.serial += 1
        return f"jevlm-pilot-{self.pool.key}-{self.serial}"

    async def query(self, image_ids: list[int]) -> tuple[float, dict[int, float]]:
        from vllm.sampling_params import RequestOutputKind, SamplingParams

        engine, prompts = self.backend.engine, self.backend.prompts
        prefix = prompts.pilot_prefix(self.state)
        all_ids = list(range(1, len(self.pool.question.images) + 1))
        prime_id = self._request_id()
        prime = None
        try:
            async for output in engine.generate(
                self.pool.prompt(prefix, all_ids, role="pilot"),
                SamplingParams(
                    temperature=0,
                    max_tokens=1,
                    ignore_eos=True,
                    output_kind=RequestOutputKind.FINAL_ONLY,
                ),
                prime_id,
            ):
                prime = output
        finally:
            await engine.abort(prime_id)
        if prime is None:
            raise RuntimeError("vLLM returned no Pilot prefix.")
        branch_ids = [None, *image_ids]
        params = SamplingParams(
            temperature=1.0,
            top_p=1.0,
            top_k=-1,
            repetition_penalty=1.0,
            presence_penalty=0.0,
            max_tokens=1,
            ignore_eos=True,
            logprob_token_ids=self.label_ids,
            output_kind=RequestOutputKind.FINAL_ONLY,
        )
        requests = []
        for image_id in branch_ids:
            suffix = prompts.pilot_branch(image_id, self.pool.question.evidence_domain)
            suffix_ids = self.backend.tokenizer.encode(suffix, add_special_tokens=False)
            if len(prime.prompt_token_ids) + len(suffix_ids) > self.backend.config.max_model_len:
                raise ValueError("Pilot prompt exceeds max_model_len.")
            requests.append((self._request_id(), prefix + suffix))

        collectors = []
        await engine.pause_generation(mode="keep", clear_cache=False)
        try:
            try:
                for request_id, text in requests:
                    collector = await engine.add_request(
                        request_id, self.pool.prompt(text, all_ids, role="pilot"), params
                    )
                    collectors.append(collector)
            finally:
                await engine.resume_generation()

            async def collect(collector):
                while True:
                    output = collector.get_nowait() or await collector.get()
                    if output.finished:
                        break
                completion = output.outputs[0]
                if len(completion.token_ids) != 1 or not completion.logprobs:
                    raise RuntimeError("Pilot requires first-token label logits.")
                logits = [float(completion.logprobs[-1][i].logprob) for i in self.label_ids]
                if not all(math.isfinite(value) for value in logits):
                    raise RuntimeError("Pilot returned non-finite label logits.")
                weights = [math.exp(value - max(logits)) for value in logits]
                return weights[0] / sum(weights)

            probabilities = await asyncio.gather(*(collect(collector) for collector in collectors))
        finally:
            for collector in collectors:
                collector.close()
            await engine.abort([request_id for request_id, _ in requests])
        return probabilities[0], dict(zip(image_ids, probabilities[1:], strict=True))
