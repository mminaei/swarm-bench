from __future__ import annotations

import hashlib
import tomllib
from decimal import Decimal
from pathlib import Path

from swarmbench.ledger.models import ModelPricing, TokenUsage

_ONE_MILLION = Decimal("1000000")


class PricingTable:
    """Versioned immutable pricing table loaded from pricing.toml."""

    def __init__(
        self,
        schema_version: str,
        effective_date: str,
        sha256: str,
        models: dict[str, ModelPricing],
    ) -> None:
        self.schema_version = schema_version
        self.effective_date = effective_date
        self._sha256 = sha256
        self._models = dict(models)

    @classmethod
    def from_toml(cls, path: Path) -> PricingTable:
        raw_bytes = path.read_bytes()
        digest = hashlib.sha256(raw_bytes).hexdigest()
        data = tomllib.loads(raw_bytes.decode("utf-8"))

        schema_version = str(data["schema_version"])
        effective_date = str(data["effective_date"])
        models_raw = data["models"]
        if not isinstance(models_raw, dict) or not models_raw:
            raise ValueError("pricing.toml must define at least one model")

        models: dict[str, ModelPricing] = {}
        for model_id, entry in models_raw.items():
            uncached = float(entry["input_uncached_per_1m_usd"])
            cached = float(entry["input_cached_per_1m_usd"])
            output = float(entry["output_per_1m_usd"])
            thinking = float(entry["thinking_per_1m_usd"])
            min_prefix = int(entry["min_cacheable_prefix_tokens"])

            if uncached <= 0.0:
                raise ValueError(f"{model_id}: input_uncached_per_1m_usd must be > 0")
            if cached < 0.0 or cached > uncached:
                raise ValueError(f"{model_id}: input_cached_per_1m_usd must be in [0, uncached]")
            if output <= 0.0:
                raise ValueError(f"{model_id}: output_per_1m_usd must be > 0")
            if thinking <= 0.0:
                raise ValueError(f"{model_id}: thinking_per_1m_usd must be > 0")
            if min_prefix < 0:
                raise ValueError(f"{model_id}: min_cacheable_prefix_tokens must be >= 0")

            models[model_id] = ModelPricing(
                model_id=model_id,
                provider=str(entry["provider"]),
                input_uncached_per_1m_usd=uncached,
                input_cached_per_1m_usd=cached,
                output_per_1m_usd=output,
                thinking_per_1m_usd=thinking,
                min_cacheable_prefix_tokens=min_prefix,
            )

        return cls(
            schema_version=schema_version,
            effective_date=effective_date,
            sha256=digest,
            models=models,
        )

    @property
    def sha256(self) -> str:
        return self._sha256

    def get(self, model_id: str) -> ModelPricing:
        """Return ModelPricing or raise KeyError if model_id is not registered."""
        if model_id not in self._models:
            raise KeyError(f"Unknown model_id in pricing table: {model_id!r}")
        return self._models[model_id]

    def compute_cost_decimal(self, model_id: str, usage: TokenUsage) -> Decimal:
        """Exact Decimal arithmetic:
        (uncached * rate_uncached + cached * rate_cached
         + output * rate_output + thinking * rate_thinking) / 1_000_000
        """
        pricing = self.get(model_id)
        numerator = (
            Decimal(usage.input_tokens_uncached) * Decimal(str(pricing.input_uncached_per_1m_usd))
            + Decimal(usage.input_tokens_cached) * Decimal(str(pricing.input_cached_per_1m_usd))
            + Decimal(usage.output_tokens) * Decimal(str(pricing.output_per_1m_usd))
            + Decimal(usage.thinking_tokens) * Decimal(str(pricing.thinking_per_1m_usd))
        )
        return numerator / _ONE_MILLION

    def compute_cost_usd(self, model_id: str, usage: TokenUsage) -> float:
        return float(self.compute_cost_decimal(model_id, usage))
