"""KV pool for the flashinfer_host_batch decode path.

Every KV row of every layer lives in pinned host DRAM, exposed as a CUDA tensor
through UVA. Token ids therefore need no translation: the kernel sees one cache
spanning only the host tier (``host_page_start = 0``) and keeps its own device
copy of the pages it is asked for; the LRU slots are the whole device tier.

This trades HBM capacity for PCIe traffic, which is exactly the configuration
the fused kernel is built for. It is opt-in: ``SGLANG_HOST_BATCH_HOST_KV=0``
keeps the normal HBM pool with our kernel reading it in place.
"""

from __future__ import annotations

import logging
import os

import torch

from sglang.srt.mem_cache.host_batch_arena import host_kv_tensor
from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool

logger = logging.getLogger(__name__)


def host_kv_enabled() -> bool:
    return os.environ.get("SGLANG_HOST_BATCH_HOST_KV", "1") not in ("0", "false", "False")


class HostBatchDSATokenToKVPool(DSATokenToKVPool):
    """DSA KV pool whose rows are all in host DRAM (one UVA tensor per layer)."""

    # The kernel treats every page as remote; its cache slots are the device tier.
    host_page_start = 0

    def _create_buffers(self):
        if self.store_dtype != self.dtype:
            raise RuntimeError(
                "HostBatchDSATokenToKVPool supports only the unquantized KV dtype "
                f"({self.dtype}), got store dtype {self.store_dtype}"
            )
        rows = self.size + self.page_size
        # ``device`` may be a torch.device or a "cuda:N" string, depending on the caller.
        device = self.device if isinstance(self.device, torch.device) else torch.device(self.device)
        index = 0 if device.index is None else int(device.index)
        self.kv_buffer = [
            host_kv_tensor(rows, self.kv_cache_dim, self.store_dtype, index)
            for _ in range(self.layer_num)
        ]
        logger.info(
            "host-batch KV pool: %d tokens x %d layers x %d dims in pinned host DRAM "
            "(%.1f MiB)",
            rows,
            self.layer_num,
            self.kv_cache_dim,
            rows * self.layer_num * self.kv_cache_dim * 2 / (1 << 20),
        )

class TieredDSATokenToKVPool(HostBatchDSATokenToKVPool):
    """KV pool whose first ``near_rows`` pages live in HBM and the rest in host DRAM."""

    def _create_buffers(self):
        from sglang.srt.mem_cache.vmm_tier import TieredArena, round_rows

        tier_mb = int(os.environ.get("SGLANG_HOST_BATCH_TIER_MB", "0") or 0)
        rows = round_rows(self.size + self.page_size)
        row_bytes = self.kv_cache_dim * self.dtype.itemsize
        near_rows = round_rows(max(tier_mb << 20, 0) // row_bytes)
        near_rows = min(near_rows, rows)
        if tier_mb <= 0 or near_rows == 0:
            # Fall back to a pure-host pool: the boundary must go back to 0, or the
            # kernel would treat the leading host pages as local HBM.
            self.host_page_start = 0
            self._arenas = []
            return super()._create_buffers()
        far_rows = rows - near_rows
        device = self.device if isinstance(self.device, torch.device) else torch.device(self.device)
        index = 0 if device.index is None else int(device.index)
        peer_gpu = os.environ.get("SGLANG_HOST_BATCH_PEER_GPU")
        peer_gpu = int(peer_gpu) if peer_gpu is not None else None
        self.host_page_start = near_rows
        self._arenas = []
        self.kv_buffer = []
        for _ in range(self.layer_num):
            arena = TieredArena(
                near_rows, far_rows, self.kv_cache_dim, self.store_dtype, index,
                peer_gpu=peer_gpu,
            )
            self._arenas.append(arena)
            self.kv_buffer.append(arena.tensor())
        logger.info(
            "tiered KV pool: %d rows total, %d rows (%.1f GiB) in HBM, %d rows (%.1f GiB) in %s",
            rows, near_rows, near_rows * row_bytes / (1 << 30), far_rows,
            far_rows * row_bytes / (1 << 30),
            "host" if peer_gpu is None else f"cuda:{peer_gpu}",
        )

    def demote_pages(self, locs: torch.Tensor, allocator) -> torch.Tensor:
        """Copy pages in the HBM near range to host rows and return the new locs.

        The caller writes the result back to its page table. Rows are only moved
        when ``allocator`` can hand out host pages; otherwise nothing changes.
        """
        near = int(getattr(self, "host_page_start", 0) or 0)
        if near <= 0 or locs.numel() == 0:
            return locs
        mask = locs < near
        n = int(mask.sum())
        if n == 0 or n % self.page_size:
            return locs
        new = allocator.alloc(n)
        if new is None:
            return locs
        src = locs[mask]
        for buf in self.kv_buffer:
            buf[new] = buf[src]
        if os.environ.get("SGLANG_HOST_BATCH_POOLED") == "1":
            # Index keys are stored by physical page, just like the KV rows.
            stride = self.page_size
            self.index_key_cache.move(
                (new[::stride] // stride).long(), (src[::stride] // stride).long()
            )
        out = locs.clone()
        out[mask] = new.to(out.dtype)
        allocator.release_near(src)
        return out

    def _clear_buffers(self):
        # A stale boundary outliving its buffers would mislabel host pages as HBM.
        self.host_page_start = 0
        self._arenas = []
        self.kv_buffer = []
