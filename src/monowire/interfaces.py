"""Contracts between continuous scheduling, tensor transport and model adapters.

A submission returns one completion future per request. Physical batch membership
never determines a request's lifetime. Encoding/decoding are asynchronous and
bounded by active residency; model-specific stream ownership stays in the adapter.
Request and stage adapters may optionally implement accepts_batch(items, candidate)
to cap a batch by model workload. The scheduler passes PreparedSteps; the stage
actor passes exported items. The first item is always accepted for forward progress.
The predicate must be pure and must not allocate device tensors.

Adapters with asynchronous storage may implement poll() and
release_memory_lease(request_id, lease). The latter takes ownership of the lease
even when admission failed and releases it after all storage uses retire; poll()
runs before admission so retirement can return capacity without a new request.
cancellable_admission=True opts into task cancellation during admit(); the
adapter must drain issued work and clean up before propagating CancelledError.
"""

import asyncio
from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import Any, Protocol


class PipelineFailure(RuntimeError):
    """The service cannot accept more work; all owners must drain and stop."""


class RequestAdapter(Protocol):
    async def admit(self, key: str, value: Any) -> Any: ...
    def prepare(self, state: Any) -> Any:
        """Describe a ready step without allocating its expanded model activations."""
        ...

    def prepare_batch(self, prepared: list) -> list:
        """Materialize inputs and compute the prefix after reserving batch capacity."""
        ...

    def commit(self, state: Any, prepared: Any, output: Any) -> None: ...
    def finished(self, state: Any) -> bool: ...
    async def finish(self, state: Any) -> Any: ...
    def release(self, state: Any) -> None: ...
    async def close(self) -> None: ...


class BatchExecutor(Protocol):
    def start(
        self, *, on_capacity: Callable[[], None] | None = None
    ) -> asyncio.Future[PipelineFailure]:
        """Listen for service failures, even before the first submission.

        The future resolves to the fatal error; it does not raise or depend on
        request tickets. The executor owns it through close().
        """
        ...

    @property
    def can_submit(self) -> bool:
        """Whether one miss batch can be published without exceeding send capacity."""
        ...

    def submit(self, prepared: list) -> list[asyncio.Future]: ...
    async def close(self) -> None: ...


class StageAdapter(Protocol):
    group: Any

    def validate(self, prepared: list) -> None: ...
    def reuse(self, prepared: list) -> list: ...
    def compute(self, packet: dict) -> dict: ...

    def export_requests(self, prepared: list) -> list[dict]: ...
    def combine_requests(self, items: list[dict]) -> dict: ...


class ModelRuntime(Protocol):
    rank: int
    ingress_replicas: int

    def context(self) -> AbstractContextManager: ...
    def create_adapter(self) -> RequestAdapter: ...
    def create_executor(self) -> BatchExecutor: ...
    def serve(self) -> None: ...
    def close(self) -> None: ...
