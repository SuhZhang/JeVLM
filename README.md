# JeVLM: System 1.5 Made Easy for VLMs

<div align="center">
  <a href="https://suhzhang.github.io/JeVLM/"><img alt="Project Page" src="assets/project-page.svg" height="20" /></a>
  <a href="https://arxiv.org/abs/2612.04177"><img alt="Paper on arXiv" src="https://img.shields.io/badge/Paper-arXiv-B31B1B" height="20" /></a>
  <a href="https://github.com/SuhZhang/JeVLM"><img alt="Code" src="https://img.shields.io/badge/Code-JeVLM-181717?logo=github" height="20" /></a>
  <a href="#quick-start"><img alt="Quick Start" src="https://img.shields.io/badge/Quick_Start-2563EB" height="20" /></a>
  <a href="#citation"><img alt="Citation" src="https://img.shields.io/badge/Citation-475569" height="20" /></a>
</div>

<div align="center">
  <a href="mailto:suhzhang001@gmail.com">Shihua Zhang</a>,
  <a href="mailto:haiquanlu@u.nus.edu">Haiquan Lu</a>,
  <a href="mailto:xinchao@nus.edu.sg">Xinchao Wang</a>
</div>

<div align="center">
  <a href="https://sites.google.com/site/sitexinchaowang/" target="_blank">xML Lab</a>, Department of Electrical and Computer Engineering, National University of Singapore
</div>

<br>

JeVLM turns a single frozen vision-language model into a **System 1.5 reasoner** by using its own fast judgments to guide deliberate chain-of-thought reasoning. It interleaves two modes:

- **Pilot** decides when to start or stop reasoning and which visual evidence to supply.
- **Jet** reasons or answers using the available evidence. Its evolving reasoning trace informs Pilot's next decisions.

This training-free design runs both modes in one vLLM engine with shared weights. **JeVLM*** favors answer quality, while **JeVLM** uses a higher continuation threshold to shorten reasoning.

<p align="center">
  <img src="assets/figure1d.svg" width="72%" alt="Accuracy and latency with Qwen3.8-27B-FP8 across ten benchmarks." />
  <br>
  <em>Accuracy and latency with Qwen3.8-27B-FP8 across ten benchmarks.</em>
</p>

## Models and methods

| Backbone argument | Checkpoint | Weights / activations |
| --- | --- | --- |
| `qwen3.5-9b` | [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) | BF16 / BF16 |
| `qwen3.8-27b-fp8` | [Qwen/Qwen3.8-27B-FP8](https://huggingface.co/Qwen/Qwen3.8-27B-FP8) | FP8 / BF16 |
| `gemma-4-12b-it` | [google/gemma-4-12B-it](https://huggingface.co/google/gemma-4-12B-it) | BF16 / BF16 |

| Method | Python class | `--variant` |
| --- | --- | --- |
| CoT | `NativeVLM` | `native` |
| JeVLM* | `JeVLMStar` | `jevlm_star` |
| JeVLM | `JeVLM` | `jevlm` |

## Installation

The reference environment is Python 3.11, CUDA 12.9, and one NVIDIA H100 80GB per loaded model. The backend uses **vLLM 0.31.0**, **PyTorch 2.13.0+cu129**, and **Transformers 5.17.0**.

```bash
git clone https://github.com/SuhZhang/JeVLM.git
cd JeVLM
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

Run the following commands from the repository root.

## Download weights

JeVLM uses the original model weights. Download the checkpoints from Hugging Face:

```bash
hf download Qwen/Qwen3.5-9B \
  --local-dir weights/Qwen3.5-9B

hf download Qwen/Qwen3.8-27B-FP8 \
  --local-dir weights/Qwen3.8-27B-FP8

hf download google/gemma-4-12B-it \
  --local-dir weights/gemma-4-12B-it
```

## Quick start

Save this example as `quickstart.py` in the repository root. The `__main__` guard is required for vLLM's child process.

```python
import json
from dataclasses import asdict

from jevlm import JeVLM, Question


def main():
    question = Question.from_json("examples/questions/visual_correspondence.json")
    with JeVLM.from_pretrained("Qwen/Qwen3.8-27B-FP8") as model:
        result = model.generate(question)
        print(json.dumps(asdict(result), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
```

```bash
CUDA_VISIBLE_DEVICES=0 python quickstart.py
```

Use `JeVLMStar.from_pretrained(...)` or `NativeVLM.from_pretrained(...)` for the other methods. Each `generate` call starts a fresh session. The context manager releases the model when the block ends.

`generate` returns a `GenerationResult` with three fields:

| Field | Meaning |
| --- | --- |
| `text` | Final answer. Empty if the output budget is exhausted before answering begins. |
| `generated_tokens` | Jet output tokens, including reasoning and final answering. |
| `elapsed_seconds` | Time for input preparation, Pilot and Jet inference, and request cleanup. Model loading is excluded. |

For your own images, create the question with:

```python
question = Question.from_images(
    "Which object is closer to the camera? A. chair B. table. Answer with one letter.",
    ["scene.jpg"],
)
```

## Demos

Six questions cover images, multiple views, and videos. All input media are included. Each video example contains 16 RGB frames in chronological order.

| Example | Task | Reference answer | Images / frames |
| --- | --- | --- | ---: |
| [single_image_distance](examples/questions/single_image_distance.json) | SPBench: relative distance | B | 1 |
| [multi_view_rotation](examples/questions/multi_view_rotation.json) | MindCube: multi-view rotation | B | 3 |
| [visual_correspondence](examples/questions/visual_correspondence.json) | BLINK: visual correspondence | A | 2 |
| [functional_correspondence](examples/questions/functional_correspondence.json) | BLINK: functional correspondence | D | 2 |
| [video_motion](examples/questions/video_motion.json) | MVBench: movement direction | A | 16 |
| [video_temporal](examples/questions/video_temporal.json) | NExT-QA: temporal understanding | B | 16 |

```bash
CUDA_VISIBLE_DEVICES=0 python examples/demo.py \
  --backbone qwen3.8-27b-fp8 --case multi_view_rotation --variant jevlm

CUDA_VISIBLE_DEVICES=0 python examples/demo.py \
  --backbone qwen3.5-9b --case visual_correspondence --variant jevlm_star

CUDA_VISIBLE_DEVICES=0 python examples/demo.py \
  --backbone gemma-4-12b-it --case video_motion --variant native
```

Every case supports all three backbones and methods. The demo prints the answer, token count, and elapsed time as JSON. Add `--weights PATH` to use a downloaded checkpoint.

## Configuration

The demo reads [config.json](config.json) by default. Use `--config PATH` to load another configuration.

| Section | Settings |
| --- | --- |
| `engine` | Context length, KV cache allocation, and GPU memory utilization. |
| `methods.native.sampling` | CoT output budget and sampling parameters. |
| `methods.jevlm_star` | JeVLM* sampling parameters and Pilot settings. |
| `methods.jevlm` | JeVLM sampling parameters and Pilot settings. |
| `seed` | Sampling seed. `null` uses the seed stored with each example. |

Each method has its own `max_new_tokens`, `temperature`, `top_p`, `top_k`, `presence_penalty`, and `repetition_penalty`. The output budget covers reasoning and final answering together. Set `engine.max_model_len` large enough for both the input and the output budget.

| Pilot setting | JeVLM* | JeVLM | Meaning |
| --- | ---: | ---: | --- |
| `start_threshold` | 0.3 | 0.3 | Reasoning Gate threshold θ₁ before reasoning starts. |
| `continue_threshold` | 0.3 | 0.9 | Reasoning Gate threshold θ₂:K during reasoning. |
| `evidence_threshold` | 0.1 | 0.1 | Evidence Selector threshold τ. |
| `decision_interval` | 1024 | 1024 | Generated reasoning tokens between Pilot decisions. |

JeVLM uses a higher continuation threshold than JeVLM* to stop reasoning earlier. Once final answering begins, Jet continues to completion or its output limit.

The Python API accepts `EngineConfig`, `SamplingConfig`, and `PilotConfig`. For example, add these imports and replace the model-loading block inside `main()` above:

```python
from jevlm import EngineConfig, PilotConfig, SamplingConfig

with JeVLM.from_pretrained(
    "Qwen/Qwen3.8-27B-FP8",
    engine_config=EngineConfig(
        max_model_len=65_536,
        kv_cache_memory_bytes=16 * 1024**3,
    ),
    sampling=SamplingConfig(max_new_tokens=16_384, temperature=0.8),
) as model:
    result = model.generate(
        question,
        pilot_config=PilotConfig(continue_threshold=0.7),
    )
    print(json.dumps(asdict(result), ensure_ascii=False, indent=2))
```

For video frames in the Python API, set `EngineConfig(input_profile="video")`. The demo selects the input profile automatically.

## Performance

We compare answer quality and inference latency across three VLM backbones on ten image and video reasoning benchmarks. **JeVLM*** achieves the highest mean score among the methods shown, while **JeVLM** achieves the lowest mean latency on every backbone.

<p align="center">
  <img src="assets/performance.svg" width="100%" alt="Performance across three VLM backbones. The Qwen3.5-9B latency axis is broken to isolate VTS-V. JeVLM provides 1.42, 1.27, and 8.78 times speedups over native CoT." />
</p>

*Both metrics are averaged equally across benchmarks. The first panel uses a broken latency axis to separate VTS-V from the other methods.*

| Backbone | CoT score | JeVLM\* score | JeVLM score | CoT → JeVLM latency (s) | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-9B | 60.43 | **61.97** | 61.37 | 70.90 → 49.87 | **1.42×** |
| Qwen3.8-27B-FP8 | 69.17 | **70.74** | 69.14 | 74.27 → 58.69 | **1.27×** |
| Gemma4-12B | 49.41 | **53.11** | 52.72 | 371.12 → 42.29 | **8.78×** |

## Citation

If you find JeVLM useful for your research, please cite:

```bibtex
@article{liu2026jeveration,
  title   = {JeVLM: System 1.5 Made Easy for VLMs},
  author  = {Zhang, Shihua and Lu, Haiquan and Wang, Xinchao},
  journal = {arXiv preprint arXiv:2612.04177},
  year    = {2026}
}
```

## Acknowledgements

Our implementation draws on [ReFLEX](https://github.com/kshetrajna12/reflex).

Example data come from SPBench, MindCube, BLINK, MVBench, and NExT-QA. See [asset sources](examples/asset_sources.json) for the source links.

**License:** [MIT](LICENSE).
