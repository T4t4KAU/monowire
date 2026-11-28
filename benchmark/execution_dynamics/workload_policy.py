"""A predicted time ceiling, not a batch-count sweep or measured FLOP count."""

import json
from pathlib import Path


class WorkloadPolicy:
    def __init__(self, target_ms=0, model_path=None, max_tokens=32768):
        self.target_ms = target_ms
        self.max_tokens = max_tokens
        self.coefficients = json.loads(
            Path(model_path or Path(__file__).with_name("cost-model.json")).read_text()
        )["coefficients_ms"]

    def predicted_ms(self, lengths):
        if not lengths:
            return 0.0
        c = self.coefficients
        return max(
            0.0,
            c["intercept"]
            + c["per_1k_tokens"] * sum(lengths) / 1024
            + c["per_1k_squared"] * sum(v * v for v in lengths) / 1024**2,
        )

    def accepts(self, items, item):
        if not items or self.target_ms <= 0:
            return True  # An indivisible over-target request must make progress alone.

        def length(value):
            if hasattr(value, "payload"):
                return int(value.payload["arguments"]["packed_total"])
            return int(value["hidden"].shape[0])

        lengths = [length(x) for x in items] + [length(item)]
        return sum(lengths) <= self.max_tokens and self.predicted_ms(lengths) <= self.target_ms
