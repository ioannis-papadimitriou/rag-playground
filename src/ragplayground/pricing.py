"""Turn token usage and wall time into euros.

Two cost views are reported for every answer:

* ``eur``: tokens priced as the endpoint reported them (cached tokens at the cached rate).
* ``eur_prefix_cached``: as if the provider cached the static prefix shared by all questions
  (e.g. the full corpus in no-retrieval mode). This is how long-context deployments are
  billed in practice, and it moves the long-context/RAG crossover a lot, so both are kept.

Local models are priced by energy: measured GPU kWh (if an EnergyMeter ran) or
``watts * seconds`` from the price table, times the electricity price.
"""

from __future__ import annotations

import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import yaml

from .llm import Usage


@dataclass
class Price:
    input: float = 0.0          # EUR per 1M input tokens
    cached_input: float = 0.0   # EUR per 1M cached input tokens
    output: float = 0.0         # EUR per 1M output tokens
    watts: float = 0.0          # average draw while serving (local models)


class PriceTable:
    def __init__(self, models: dict[str, Price], eur_per_kwh: float = 0.0, as_of: str = "", source: str = ""):
        self.models = models
        self.eur_per_kwh = eur_per_kwh
        self.as_of = as_of
        self.source = source

    @classmethod
    def load(cls, path: str | Path) -> PriceTable:
        raw = yaml.safe_load(Path(path).read_text()) or {}
        models = {name: Price(**(spec or {})) for name, spec in (raw.get("models") or {}).items()}
        return cls(models, raw.get("eur_per_kwh", 0.0), str(raw.get("as_of", "")), raw.get("source", ""))

    def get(self, model: str) -> Price:
        return self.models.get(model, Price())

    def cost(self, model: str, usage: Usage, energy_kwh: float | None = None) -> dict[str, float]:
        p = self.get(model)
        m = 1e6
        uncached = max(usage.prompt_tokens - usage.cached_tokens, 0)
        tokens_eur = (uncached * p.input + usage.cached_tokens * p.cached_input + usage.completion_tokens * p.output) / m

        # Steady-state view: the shared prefix is a cache hit (the one-off cache write of the
        # first call is amortised away over the run).
        prefix_cached = max(usage.static_prefix_tokens, usage.cached_tokens)
        prefix_cached = min(prefix_cached, usage.prompt_tokens)
        uncached_p = usage.prompt_tokens - prefix_cached
        prefix_eur = (uncached_p * p.input + prefix_cached * p.cached_input + usage.completion_tokens * p.output) / m

        if energy_kwh is None:
            energy_kwh = p.watts * usage.seconds / 3.6e6
        energy_eur = energy_kwh * self.eur_per_kwh
        return {
            "eur": tokens_eur + energy_eur,
            "eur_prefix_cached": prefix_eur + energy_eur,
            "energy_kwh": energy_kwh,
        }


class EnergyMeter:
    """Samples total GPU power via nvidia-smi in a background thread and integrates to kWh.

    Use around a whole run; per-answer energy is then apportioned by wall time.
    """

    def __init__(self, interval: float = 1.0):
        self.interval = interval
        self.joules = 0.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.available = shutil.which("nvidia-smi") is not None

    def _sample(self) -> float:
        out = subprocess.run(["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5, check=False).stdout
        return sum(float(x) for x in out.split() if x.replace(".", "", 1).isdigit())

    def _loop(self):
        last = time.perf_counter()
        while not self._stop.is_set():
            try:
                w = self._sample()
            except Exception:  # noqa: BLE001 - a failed sample counts as 0 W
                w = 0.0
            now = time.perf_counter()
            self.joules += w * (now - last)
            last = now
            self._stop.wait(self.interval)

    def __enter__(self):
        if self.available:
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._thread:
            self._thread.join()

    @property
    def kwh(self) -> float:
        return self.joules / 3.6e6
