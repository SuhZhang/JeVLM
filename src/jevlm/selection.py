"""Evidence selection and lexical reference-image anchors."""

import re

from .inputs import Question


def reference_images(question: Question) -> list[int]:
    """Retain explicit reference views without promoting enumerated candidates."""
    text, count = question.question.lower(), len(question.images)
    selected: set[int] = set()
    for image_id, frame in enumerate(question.frames, 1):
        if frame.kind in ("start_cue", "end_cue"):
            selected.add(image_id)
    frames = [(i, frame) for i, frame in enumerate(question.frames, 1) if frame.kind == "content"]
    if frames and len({frame.video_index for _, frame in frames}) == 1:
        for match in re.finditer(r"\bframe\s+(\d+)\s+of\s+(\d+)\b", text):
            number, total = map(int, match.groups())
            if 1 <= number <= total and total > 1:
                slot = 1 + round((number - 1) * (len(frames) - 1) / (total - 1))
                selected.add(next(i for i, frame in frames if frame.frame_slot == slot))
    words = dict(
        first=1,
        second=2,
        third=3,
        fourth=4,
        fifth=5,
        sixth=6,
        seventh=7,
        eighth=8,
        ninth=9,
        tenth=10,
        last=count,
    )
    pattern = (
        r"\b(?:image|figure|picture|photo|view|frame)\s*#?\s*(\d+)\b|\b("
        + "|".join(words)
        + r")\s+(?:image|figure|picture|photo|view|frame)\b"
    )
    for match in re.finditer(pattern, text):
        image_id = int(match[1]) if match[1] else words[match[2]]
        before = re.split(r"[.!?;\n]", text[: match.start()])[-1][-110:]
        after = text[match.end() : match.end() + 70]
        anchor_before = re.search(
            r"(?:reference|anchor|viewpoint|perspective|standing|facing|same spot|same direction|when you enter)[^.!?;]*$",
            before,
        )
        source_view = re.search(r"\bfrom\s+(?:the\s+)?$", before)
        camera_view = re.search(
            r"\b(?:i|you|we)\b[^.!?;]{0,100}\b(?:take|taking|took|photographing|sitting|seated|positioned|standing|located)\b[^.!?;]{0,60}$",
            before.rsplit(",", 1)[-1],
        )
        correspondence = re.search(
            r"\b(?:as|matches?|corresponds? to)\b[^.!?;]{0,80}\b(?:circle|point|corner|dot|box|line|marked)\b[^.!?;]*$",
            before,
        )
        marked_subject = re.search(
            r"\b(?:circle|point|corner|dot|box|line)\b", before
        ) and re.match(r"\s*(?:corresponds? to|matches?|is the same as)\s+(?:which|what)", after)
        canonical_view = re.match(
            r"\s*(?:shows?|is|presents?)\s+(?:the |a )?(?:front view|reference view|original view)",
            after,
        )
        anchor_after = re.match(
            r"\s*(?:(?:as|is|will be|serves as|is used as|,)\s*)?(?:the |a )?(?:reference|anchor)",
            after,
        )
        if 1 <= image_id <= count and any(
            (
                anchor_before,
                anchor_after,
                source_view,
                camera_view,
                correspondence,
                marked_subject,
                canonical_view,
            )
        ):
            selected.add(image_id)
    return sorted(selected)


def select_evidence(
    question: Question,
    probabilities: dict[int, float],
    delivered: list[int],
    threshold: float,
    *,
    initial: bool,
) -> list[int]:
    available = [i for i in range(1, len(question.images) + 1) if i not in delivered]
    selected = (
        available
        if len(question.images) == 1
        else [i for i in available if probabilities[i] >= threshold]
    )
    if initial:
        selected = sorted(set(selected) | set(reference_images(question)))
        if not selected:
            selected = available
    return selected
