"""Run one bundled example with a registered backbone and inference variant."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

from jevlm import (
    BACKBONES,
    EngineConfig,
    JeVLM,
    JeVLMStar,
    NativeVLM,
    PilotConfig,
    Question,
    SamplingConfig,
)


def main() -> None:
    directory = Path(__file__).resolve().parent
    catalog = {
        case["name"]: case
        for case in json.loads((directory / "catalog.json").read_text(encoding="utf-8"))
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=tuple(catalog), default="multi_view_rotation")
    parser.add_argument("--backbone", choices=tuple(BACKBONES), default="qwen3.8-27b-fp8")
    parser.add_argument(
        "--weights", help="Local checkpoint directory. Defaults to a Hugging Face download."
    )
    parser.add_argument("--variant", choices=("native", "jevlm_star", "jevlm"), default="jevlm")
    parser.add_argument(
        "--config",
        type=Path,
        default=directory.parent / "config.json",
        help="Inference settings JSON.",
    )
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    settings = config["methods"][args.variant]
    case = catalog[args.case]
    question = Question.from_json(directory / case["inputs"][args.backbone])
    if config.get("seed") is not None:
        question = replace(question, seed=config["seed"])
    sampling = SamplingConfig(**settings["sampling"])
    pilot = PilotConfig(**settings["pilot"]) if args.variant != "native" else None
    model_class = {"native": NativeVLM, "jevlm_star": JeVLMStar, "jevlm": JeVLM}[args.variant]
    with model_class.from_pretrained(
        args.weights or args.backbone,
        backbone=args.backbone,
        engine_config=EngineConfig(input_profile=case["input_profile"], **config["engine"]),
        sampling=sampling,
    ) as model:
        result = model.generate(question, pilot_config=pilot)
        print(json.dumps(asdict(result), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
