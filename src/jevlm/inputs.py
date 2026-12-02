"""Ordered image/text inputs with optional task-native prompt formatting."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from PIL import Image as PILImage


@dataclass(frozen=True)
class Text:
    text: str


@dataclass(frozen=True)
class Image:
    source: str | Path | PILImage.Image = field(repr=False)

    def load(self) -> PILImage.Image:
        if isinstance(self.source, PILImage.Image):
            return self.source.convert("RGB")
        with PILImage.open(self.source) as image:
            return image.convert("RGB")


ContentPart = Text | Image


@dataclass(frozen=True)
class Frame:
    """A candidate frame's position within its source video."""

    frame_slot: int
    video_index: int = 1
    kind: str = "content"


@dataclass(frozen=True)
class Question:
    """A question q and candidate pool I, ordered as presented to the model.

    ``content`` holds Jet's native task prompt. ``pilot_content`` can supply
    the unwrapped question used by Pilot and by initial direct answering.
    Image IDs are one-based positions in either prompt's image sequence.
    """

    content: tuple[ContentPart, ...]
    pilot_content: tuple[ContentPart, ...] | None = None
    evidence_domain: Literal["spatial", "visual"] = "spatial"
    add_image_ids: bool = True
    initial_answer_uses_standard_prompt: bool = False
    direct_answer_suffix: str = ""
    frames: tuple[Frame, ...] = ()
    seed: int = 20261008

    def __post_init__(self) -> None:
        if not self.content or not all(isinstance(p, Text | Image) for p in self.content):
            raise ValueError("content must contain Text and Image parts.")
        images = self.images
        if not images:
            raise ValueError("At least one image or video frame is required.")
        if self.pilot_content is not None:
            if not all(isinstance(p, Text | Image) for p in self.pilot_content):
                raise ValueError("pilot_content must contain Text and Image parts.")
            pilot_images = [p.source for p in self.pilot_content if isinstance(p, Image)]
            if len(pilot_images) != len(images) or any(
                not _same_image(a, b.source) for a, b in zip(pilot_images, images, strict=True)
            ):
                raise ValueError("Both prompts must use the same images in the same order.")
        if not self.question.strip():
            raise ValueError("A question is required.")
        if self.evidence_domain not in ("spatial", "visual"):
            raise ValueError("evidence_domain must be 'spatial' or 'visual'.")
        if self.frames and len(self.frames) != len(images):
            raise ValueError("frames must describe every image in the candidate pool.")
        if not isinstance(self.seed, int) or not 0 <= self.seed < 2**63:
            raise ValueError("seed must be an integer in [0, 2**63).")

    @property
    def question(self) -> str:
        return next(
            (part.text for part in reversed(self.original_content) if isinstance(part, Text)), ""
        )

    @property
    def images(self) -> tuple[Image, ...]:
        return tuple(p for p in self.content if isinstance(p, Image))

    @property
    def original_content(self) -> tuple[ContentPart, ...]:
        return self.content if self.pilot_content is None else self.pilot_content

    @classmethod
    def from_images(
        cls, question: str, images: list[str | Path | PILImage.Image], **kwargs
    ) -> Question:
        """Create an images-first prompt with the requested answer format."""
        return cls(tuple(Image(source) for source in images) + (Text(question),), **kwargs)

    @classmethod
    def from_json(cls, path: str | Path) -> Question:
        """Read an input with image paths relative to the JSON file."""
        path = Path(path).resolve()
        value = json.loads(path.read_text(encoding="utf-8"))

        def parts(items: list[dict]) -> tuple[ContentPart, ...]:
            result = []
            for item in items:
                if item["type"] == "text":
                    result.append(Text(item["text"]))
                elif item["type"] == "image":
                    result.append(Image((path.parent / item["path"]).resolve()))
                else:
                    raise ValueError(f"Unknown content type: {item['type']!r}")
            return tuple(result)

        keys = (
            "evidence_domain",
            "add_image_ids",
            "initial_answer_uses_standard_prompt",
            "direct_answer_suffix",
            "seed",
        )
        options = {key: value[key] for key in keys if key in value}
        options["content"] = parts(value["content"])
        if "pilot_content" in value:
            options["pilot_content"] = parts(value["pilot_content"])
        options["frames"] = tuple(Frame(**frame) for frame in value.get("frames", ()))
        return cls(**options)


def _same_image(left, right) -> bool:
    if isinstance(left, PILImage.Image) or isinstance(right, PILImage.Image):
        return left is right
    return Path(left).resolve() == Path(right).resolve()
