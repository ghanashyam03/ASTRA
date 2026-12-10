from __future__ import annotations

from astra.data.jobs import JobStore
from astra.data.storage import TrajectoryStore
from astra.physics.kernel import PhysicsKernel

# Global state (module-level singletons, initialised in the app lifespan; single worker)
_kernel: PhysicsKernel | None = None
_store: TrajectoryStore | None = None
_job_store: JobStore | None = None


def get_kernel() -> PhysicsKernel:
    if _kernel is None:
        raise RuntimeError("Physics kernel not initialized")
    return _kernel


def get_store() -> TrajectoryStore:
    if _store is None:
        raise RuntimeError("Storage not initialized")
    return _store


def get_job_store() -> JobStore:
    if _job_store is None:
        raise RuntimeError("Job store not initialized")
    return _job_store
