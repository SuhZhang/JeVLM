"""Pilot decision prompts and backbone-native Jet conversation turns."""

import json

from .config import Backbone
from .inputs import ContentPart, Image, Question, Text

PILOT_SYSTEM = (
    "You are a System One decision model. You read the State and answer each Question "
    "by choosing exactly one of the listed options. You never explain. You answer with "
    "the single option label only."
)
REASONING_CRITERION = (
    "Additional step-by-step reasoning is needed before a sufficiently supported final "
    "answer to the original question can be produced."
)
INITIAL_ANSWER = (
    "Answer the original question now. Output only the final answer in the format required "
    "by the question. Do not include explanations, step-by-step reasoning, self-checks, or "
    "repeated answers."
)
FINAL_ANSWER = (
    "Produce the final answer to the original question now. Follow its original answer "
    "format. Do not add further step-by-step reasoning."
)
IMAGE_ID_INSTRUCTION = (
    "Image IDs refer to the original candidate pool and remain unchanged throughout this "
    "conversation. When referring to an image, use its original ID rather than its position "
    "in the delivered images."
)
CONTINUE_REASONING = (
    "These are additional images for the same original question.\n"
    "Continue from your existing reasoning and incorporate the new visual evidence.\n"
    "Avoid repeating the question, listing all options again, or redoing analysis already established.\n"
    "Revisit earlier conclusions when the new evidence requires it.\n"
    "When ready, give the final answer in the format required by the original question."
)
GEMMA_THOUGHT_OPEN = "<|channel>thought\n"
GEMMA_THOUGHT_CLOSE = "<channel|>"


class PromptBuilder:
    def __init__(self, tokenizer, backbone: Backbone):
        self.tokenizer = tokenizer
        self.backbone = backbone
        self.thought_close = GEMMA_THOUGHT_CLOSE if backbone.family == "gemma" else "</think>"
        self.close_token_ids = tuple(tokenizer.encode(self.thought_close, add_special_tokens=False))
        if not self.close_token_ids:
            raise ValueError("The tokenizer cannot encode its thought-closing marker.")
        if backbone.family == "gemma":
            sentinel = "JEVLM_PILOT_CONTENT_BOUNDARY"
            rendered = tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": PILOT_SYSTEM},
                    {"role": "user", "content": sentinel},
                ],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            if rendered.count(sentinel) != 1:
                raise ValueError("Unexpected Gemma chat template.")
            self.pilot_before, self.pilot_after = rendered.split(sentinel)
        else:
            self.pilot_before = f"<|im_start|>system\n{PILOT_SYSTEM}<|im_end|>\n<|im_start|>user\n"
            self.pilot_after = "<|im_end|>\n<|im_start|>assistant\n"
            if "enable_thinking" in (tokenizer.chat_template or ""):
                self.pilot_after += "<think>\n\n</think>\n\n"

    def pilot_state(self, question: Question) -> list[str]:
        state = []
        image_id = 0
        for part in question.original_content:
            if isinstance(part, Text):
                state.append(part.text)
            else:
                image_id += 1
                if len(question.images) > 1:
                    state.append(f"Original image ID {image_id}:")
                state.append(
                    "<|image|>"
                    if self.backbone.family == "gemma"
                    else "<|vision_start|><|image_pad|><|vision_end|>"
                )
        state.append("Delivered original image IDs: []")
        return state

    def pilot_prefix(self, state: list[str]) -> str:
        return (
            self.pilot_before
            + "# Evidence\n"
            + json.dumps(state, ensure_ascii=False, indent=2)
            + "\n\n"
        )

    def pilot_branch(self, image_id: int | None, domain: str) -> str:
        if image_id is None:
            criterion = REASONING_CRITERION
            yes = "Start or continue reasoning before producing the final answer."
            no = "Produce the final answer now using the available evidence and reasoning."
        else:
            criterion = (
                f"Original image {image_id} satisfies the image-delivery criterion.\n"
                "Image-delivery criterion:\n"
                "Given the question, current partial reasoning, and delivered images,\n"
                "this image should be provided now to help resolve the remaining\n"
                f"{domain} reasoning."
            )
            yes, no = "The statement is true.", "The statement is false."
        body = "\n".join(
            [
                f"# Criterion\n{criterion}\n",
                "# Options",
                f"A. yes: {yes}",
                f"B. no: {no}",
                "\nRespond with only the letter of the best option.\n",
            ]
        )
        return body + self.pilot_after

    def initial_jet(
        self, question: Question, ids: list[int], *, thinking: bool, native: bool
    ) -> str:
        if thinking or native:
            parts = _select_parts(
                question.content, ids, labels=not native and _visible_ids(question)
            )
            if not native and _visible_ids(question):
                parts.append({"type": "text", "text": "\n" + IMAGE_ID_INSTRUCTION})
        elif question.initial_answer_uses_standard_prompt:
            parts = _select_parts(question.content, ids, labels=False)
        else:
            parts = _select_parts(question.original_content, ids, labels=_visible_ids(question))
            parts.append({"type": "text", "text": question.direct_answer_suffix})
        if not thinking and not native:
            parts.append({"type": "text", "text": "\n" + INITIAL_ANSWER})
        kwargs = {"enable_thinking": thinking}
        if self.backbone.reasoning_effort:
            kwargs["reasoning_effort"] = self.backbone.reasoning_effort
        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": parts}],
            tokenize=False,
            add_generation_prompt=True,
            **kwargs,
        )

    def jet_continuation(
        self, question: Question, new_ids: list[int], segment: str, *, answer: bool
    ) -> str:
        instruction = FINAL_ANSWER if answer else CONTINUE_REASONING
        if not answer and _visible_ids(question):
            instruction = instruction.replace(
                "When ready,",
                "Image IDs refer to the original candidate pool, not the order of delivery.\nWhen ready,",
            )
        parts = [{"type": "text", "text": instruction}]
        for image_id in new_ids:
            if _visible_ids(question):
                parts.append({"type": "text", "text": f"Original image ID {image_id}:\n"})
            parts.append({"type": "image", "image": ""})
        if self.backbone.family == "gemma":
            text = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": parts}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            empty_thought = GEMMA_THOUGHT_OPEN + GEMMA_THOUGHT_CLOSE
            bos = self.tokenizer.bos_token
            if not bos or not text.startswith(bos) or not text.endswith(empty_thought):
                raise ValueError("Unexpected Gemma continuation template.")
            text = text[len(bos) :]
            if not answer:
                text = text[: -len(empty_thought)]
            close = ""
            if (
                GEMMA_THOUGHT_OPEN in segment
                and GEMMA_THOUGHT_CLOSE not in segment.rsplit(GEMMA_THOUGHT_OPEN, 1)[1]
            ):
                close = GEMMA_THOUGHT_CLOSE
            return close + "<turn|>\n" + text
        kwargs = {"enable_thinking": not answer}
        if self.backbone.reasoning_effort:
            kwargs["reasoning_effort"] = "medium"
        text = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": parts}],
            tokenize=False,
            add_generation_prompt=True,
            **kwargs,
        )
        if text.startswith("<|im_start|>system"):
            raise ValueError("A continuation must not introduce a second system turn.")
        close = "\n</think>" if answer and "</think>" not in segment else ""
        return close + "<|im_end|>\n" + text

    def final_answer(self, text: str, *, thinking: bool) -> str:
        if self.thought_close in text:
            text = text.rsplit(self.thought_close, 1)[1]
        elif thinking or (self.backbone.family == "gemma" and GEMMA_THOUGHT_OPEN in text):
            return ""
        markers = (
            ("<turn|>", "<|turn>", "<|end|>", "<eos>")
            if self.backbone.family == "gemma"
            else ("<|im_end|>", "<|endoftext|>")
        )
        for marker in markers:
            text = text.replace(marker, "")
        return text.strip()


def _visible_ids(question: Question) -> bool:
    return question.add_image_ids and len(question.images) > 1


def _select_parts(content: tuple[ContentPart, ...], ids: list[int], *, labels: bool) -> list[dict]:
    parts = []
    image_id = 0
    for part in content:
        if isinstance(part, Text):
            parts.append({"type": "text", "text": part.text})
        elif isinstance(part, Image):
            image_id += 1
            if image_id in ids:
                if labels:
                    parts.append({"type": "text", "text": f"Original image ID {image_id}:\n"})
                parts.append({"type": "image", "image": ""})
    return parts
