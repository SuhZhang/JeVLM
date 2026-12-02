"""Pilot and Jet inference with a single cumulative output budget."""

import time
from dataclasses import dataclass

from .backends.vllm import JetSession, PilotSession, VLLMBackend
from .config import PilotConfig, SamplingConfig, Variant
from .inputs import Question
from .selection import select_evidence
from .state import AnswerState


@dataclass(frozen=True)
class GenerationResult:
    text: str
    generated_tokens: int
    elapsed_seconds: float


async def generate(
    backend: VLLMBackend,
    question: Question,
    variant: Variant,
    sampling: SamplingConfig,
    pilot_config: PilotConfig | None,
) -> GenerationResult:
    started = time.perf_counter()
    pool = backend.prepare(question)
    jet = None
    try:
        all_ids = list(range(1, len(question.images) + 1))
        pilot = None
        selected, think = all_ids, True
        if variant != "native":
            if pilot_config is None:
                raise ValueError("JeVLM requires a Pilot configuration.")
            pilot = PilotSession(backend, pool)
            probability, evidence = await pilot.query(all_ids if len(all_ids) > 1 else [])
            selected = select_evidence(
                question, evidence, [], pilot_config.evidence_threshold, initial=True
            )
            think = probability >= pilot_config.start_threshold
        jet = JetSession(
            backend, pool, selected, sampling, thinking=think, native=variant == "native"
        )
        if not think:
            await jet.generate(sampling.max_new_tokens)
            final_is_thinking = False
        else:
            if pilot:
                pilot.delivered(selected, at_token=0)
            answer_state = AnswerState(backend.prompts.close_token_ids)
            pending: list[int] = []
            final_is_thinking = True
            while True:
                remaining = sampling.max_new_tokens - len(jet.generated)
                count = (
                    min(pilot_config.decision_interval, remaining)
                    if pilot and not answer_state.started
                    else remaining
                )
                chunk = await jet.generate(count, pending)
                pending = []
                answer_state.update(chunk.tokens)
                at_token = len(jet.generated)
                if chunk.stopped or at_token >= sampling.max_new_tokens:
                    break
                if answer_state.started:
                    continue
                if pilot:
                    pilot.reasoning(chunk.tokens, at_token)
                    remaining_images = [i for i in all_ids if i not in jet.delivered]
                    probability, evidence = await pilot.query(remaining_images)
                    new_ids = (
                        select_evidence(
                            question,
                            evidence,
                            jet.delivered,
                            pilot_config.evidence_threshold,
                            initial=False,
                        )
                        if remaining_images
                        else []
                    )
                    if probability < pilot_config.continue_threshold:
                        await jet.generate(sampling.max_new_tokens - at_token, new_ids, answer=True)
                        final_is_thinking = False
                        break
                    pending = new_ids
                    pilot.delivered(new_ids, at_token)
        text = backend.tokenizer.decode(jet.segment, skip_special_tokens=False)
        answer = backend.prompts.final_answer(text, thinking=final_is_thinking)
        generated_tokens = len(jet.generated)
    finally:
        try:
            if jet is not None:
                await jet.close()
        finally:
            pool.close()
    return GenerationResult(answer, generated_tokens, time.perf_counter() - started)
