"""An isolated, resident vLLM process with explicit lifetime management."""

from __future__ import annotations

import asyncio
import atexit
import multiprocessing
import os
import signal
import threading
import traceback
from importlib.metadata import version

from .config import Backbone, EngineConfig, PilotConfig, SamplingConfig, Variant
from .inference import GenerationResult
from .inputs import Question


def _check_versions() -> None:
    expected = {"vllm": "0.31.0", "transformers": "5.17.0"}
    for name, required in expected.items():
        installed = version(name).split("+", 1)[0]
        if installed != required:
            raise RuntimeError(f"{name} {required} is required. Found {installed}. See README.md.")


async def _serve(connection, backbone: Backbone, model: str, config: EngineConfig) -> None:
    from .backends.vllm import VLLMBackend
    from .inference import generate

    backend = VLLMBackend(backbone, model, config)
    try:
        connection.send({"ready": True})
        while True:
            request = await asyncio.to_thread(connection.recv)
            if request is None:
                break
            try:
                connection.send(await generate(backend, **request))
            except Exception:
                connection.send({"error": traceback.format_exc()})
    finally:
        backend.shutdown()


def _worker(connection, backbone: Backbone, model: str, config: EngineConfig) -> None:
    os.setsid()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("VLLM_DEEP_GEMM_WARMUP", "skip")
    try:
        asyncio.run(_serve(connection, backbone, model, config))
    except BaseException:
        try:
            connection.send({"error": traceback.format_exc()})
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        connection.close()


class Runtime:
    def __init__(self, backbone: Backbone, model: str, config: EngineConfig):
        _check_versions()
        self._lock = threading.Lock()
        self._closed = False
        context = multiprocessing.get_context("spawn")
        self._connection, child = context.Pipe()
        self._process = context.Process(target=_worker, args=(child, backbone, model, config))
        self._process.start()
        child.close()
        try:
            self._receive(timeout=1800)
        except BaseException:
            self.close()
            raise
        atexit.register(self.close)

    def _receive(self, timeout: float):
        if not self._connection.poll(timeout):
            raise TimeoutError("The vLLM process did not respond within the allowed time.")
        try:
            response = self._connection.recv()
        except EOFError as error:
            raise RuntimeError("The vLLM process exited unexpectedly.") from error
        if isinstance(response, dict) and "error" in response:
            raise RuntimeError(response["error"])
        return response

    def generate(
        self,
        question: Question,
        variant: Variant,
        sampling: SamplingConfig,
        pilot_config: PilotConfig | None,
    ) -> GenerationResult:
        with self._lock:
            if self._closed or not self._process.is_alive():
                raise RuntimeError("The model is closed.")
            self._connection.send(
                dict(
                    question=question, variant=variant, sampling=sampling, pilot_config=pilot_config
                )
            )
            try:
                return self._receive(timeout=86400)
            except (TimeoutError, KeyboardInterrupt):
                self._terminate()
                raise

    def _terminate(self) -> None:
        if self._process.is_alive():
            self._signal_group(signal.SIGTERM)
            self._process.join(15)
            if self._process.is_alive():
                self._signal_group(signal.SIGKILL)
                self._process.join(15)
        self._connection.close()
        self._closed = True
        atexit.unregister(self.close)

    def _signal_group(self, sig: int) -> None:
        try:
            if os.getpgid(self._process.pid) == self._process.pid:
                os.killpg(self._process.pid, sig)
            else:
                os.kill(self._process.pid, sig)
        except ProcessLookupError:
            pass

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            if self._process.is_alive():
                try:
                    self._connection.send(None)
                except (BrokenPipeError, EOFError, OSError):
                    pass
                self._process.join(30)
            self._terminate()
