"""Shared test helpers.

Tests exercise the scheduler with a fake KV capacity injected directly into
each backend's metrics client, so no HTTP backend is needed. Data-plane tests
use httpx.MockTransport instead of a real vLLM server.
"""
import sys
from pathlib import Path

# Allow running the tests from a checkout without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ThunderAgent.backend.vllm_metrics import VLLMCacheConfig
from ThunderAgent.scheduler import MultiBackendRouter


def make_router(num_backends: int = 1, capacity: int = 10_000, **kwargs) -> MultiBackendRouter:
    """Build a router with a fixed fake KV capacity per backend (in tokens)."""
    urls = [f"http://backend{i}" for i in range(num_backends)]
    kwargs.setdefault("scheduling_enabled", True)
    kwargs.setdefault("use_acting_token_decay", True)
    router = MultiBackendRouter(urls, **kwargs)
    for backend in router.backends.values():
        backend.metrics_client.cache_config = VLLMCacheConfig(
            block_size=1, num_gpu_blocks=capacity
        )

        # router.start() fetches cache config over HTTP; the fake backend
        # URLs would hang on DNS in sandboxed runs. Capacity is injected
        # above, so the fetch is a no-op here.
        async def _no_network_fetch():
            return True
        backend.metrics_client.fetch_cache_config = _no_network_fetch
    return router
