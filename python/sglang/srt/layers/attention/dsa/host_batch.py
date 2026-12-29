"""Decode through the fused host-batch MLA kernel.

One launch per layer performs top-k dedup, LRU slot selection, remote page fetch
and attention. Pages at or above ``host_page_start`` live outside HBM (pinned
host DRAM or a peer GPU mapped into the same address range); the kernel reads
them where they are and keeps a device copy in a per-request cache slot.

The kernel is only defined for one query token per row, page size one, FA2
non-causal decode and a multiple of 64 heads, so this module refuses anything
else instead of silently changing the math.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Dict, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

_KV_LORA_RANK = 512
_QK_ROPE_DIM = 64


def _ensure_source_jit_paths() -> None:
    """Point the JIT at the source tree when flashinfer runs from a checkout.

    A wheel ships ``flashinfer/data/{include,csrc}``; a git checkout keeps them at
    the repository root instead, and the kernel header only exists in the latter.
    """
    from pathlib import Path

    from flashinfer.jit import env as jit_env

    wanted = Path(jit_env.FLASHINFER_INCLUDE_DIR) / "flashinfer/attention/mla_host_batch.cuh"
    if wanted.exists():
        return

    import flashinfer

    root = Path(flashinfer.__file__).resolve().parents[1]
    include = root / "include"
    if not (include / "flashinfer/attention/mla_host_batch.cuh").exists():
        raise RuntimeError(
            "flashinfer JIT cannot locate mla_host_batch.cuh; set FLASHINFER_INCLUDE_DIR "
            f"to the checkout's include dir (looked under {include})"
        )
    jit_env.FLASHINFER_INCLUDE_DIR = include
    jit_env.FLASHINFER_CSRC_DIR = root / "csrc"


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    return default if raw in (None, "") else int(raw)


class HostBatchMLADecode:
    """One wrapper per (layer, rows, topk); the kernel keeps LRU state across calls."""

    def __init__(self, workspace_bytes: int = 256 << 20, *, pooled=False) -> None:
        self.pooled = pooled
        self._pending = {}
        self._pooled_entries = {}
        self._fallback_shape = None
        self.fetch_ctas = _env_int("SGLANG_HOST_BATCH_FETCH_CTAS", 24)
        self.cache_slots = _env_int("SGLANG_HOST_BATCH_CACHE_SLOTS", 64)
        # Fixed pool count so the slot store is one allocation for the whole process:
        # rows (= bs * draft tokens) changes every step, the pool budget must not.
        try:
            from sglang.srt.runtime_context import get_schedule

            self.max_pools = int(get_schedule().max_running_requests or 64)
        except Exception:
            self.max_pools = _env_int("SGLANG_HOST_BATCH_MAX_POOLS", 64)
        if pooled:
            from .pooled_topk import configure

            self.cache_slots = _env_int("SGLANG_HOST_BATCH_CACHE_SLOTS", 16384)
            self.fetch_ctas = 16
            configure(self.max_pools, self.cache_slots)
        self.item_entries = _env_int("SGLANG_HOST_BATCH_ITEM_ENTRIES", 64)
        # Prefill stages a chunk's unique pages; one whole context is the ceiling.
        self.staging_rows = _env_int("SGLANG_HOST_BATCH_STAGING_ROWS", 1 << 16)
        self._workspace_bytes = workspace_bytes
        self._workspace: Optional[torch.Tensor] = None
        # (layer_id, rows, topk, sm_scale, mode) -> (wrapper, index buffer)
        self._entries: Dict[Tuple[int, int, int, float, str], Tuple[object, torch.Tensor]] = {}

    def _ws(self, device: torch.device) -> torch.Tensor:
        if self._workspace is None or self._workspace.device != device:
            self._workspace = torch.empty(
                self._workspace_bytes, dtype=torch.uint8, device=device
            )
        return self._workspace

    def _build(
        self,
        layer_id: int,
        rows: int,
        topk: int,
        sm_scale: float,
        device: torch.device,
        mode: str,
        rows_per_pool: int = 1,
    ) -> Tuple[object, torch.Tensor]:
        _ensure_source_jit_paths()
        from flashinfer.mla import BatchMLAPagedAttentionWrapper

        index_buf = torch.empty(rows * topk, dtype=torch.int32, device=device)
        wrapper = BatchMLAPagedAttentionWrapper(self._ws(device), backend="fa2")
        wrapper.plan(
            torch.arange(rows + 1, dtype=torch.int32),
            torch.arange(rows + 1, dtype=torch.int32) * topk,
            index_buf,
            torch.full((rows,), topk, dtype=torch.int32),
            64,
            _KV_LORA_RANK,
            _QK_ROPE_DIM,
            1,
            False,
            sm_scale,
            q_data_type=torch.bfloat16,
            kv_data_type=torch.bfloat16,
        )
        wrapper.host_fetch_ctas = self.fetch_ctas
        wrapper.host_item_entries = self.item_entries
        wrapper.host_split = False
        wrapper.host_stage = True
        if mode == "prefill":
            # One pass over a chunk: staging holds the chunk's unique pages and
            # overflow is read in place, so no cross-step LRU state is needed.
            wrapper.host_staging_rows = self.staging_rows
        else:
            # MTP verify gives rows = bs * draft_tokens, so rows*topk explodes
            # (512x2048 = 1M staging entries vs a 256 MB workspace). Overflow is
            # read in place, so capping is safe and keeps staging resident.
            _stage_cap = _env_int("SGLANG_HOST_BATCH_STAGING_CAP", 0)
            wrapper.host_staging_rows = (
                min(rows * topk, _stage_cap) if _stage_cap > 0 else rows * topk
            )
            # One pool per request group (MTP rows of a request share their cache).
            group = max(1, int(rows_per_pool))
            starts = torch.arange(0, rows + 1, group, dtype=torch.int32)
            if int(starts[-1]) != rows:
                starts = torch.cat([starts, torch.tensor([rows], dtype=torch.int32)])
            if self.pooled:
                wrapper.host_cache_only = True
                wrapper.host_staging_rows = 0
            wrapper.set_host_cache(
                starts, self.cache_slots, max_pools=self.max_pools, layer_id=layer_id
            )
        logger.info(
            "host-batch MLA: layer %d rows %d topk %d mode %s, fetch_ctas %d, "
            "slots %d, rows_per_pool %d, staging %d",
            layer_id,
            rows,
            topk,
            mode,
            self.fetch_ctas,
            self.cache_slots if mode != "prefill" else 0,
            group if mode != "prefill" else 0,
            wrapper.host_staging_rows,
        )
        return wrapper, index_buf

    def _eligible(self, rows, width):
        return (
            self.pooled
            and rows == self.max_pools * width
            and (rows in (64, 128) or 132 <= rows <= 1024)
        )

    def begin_forward(self, locations, *, prefill):
        if self._pending:
            raise RuntimeError("unconsumed pooled DSA Top-K result")
        # A new prompt may reuse physical pages after demotion. Drop stale
        # copies before selecting any of them, including on shared-index layers.
        if prefill:
            self._pooled_entries.clear()
        elif locations is not None:
            for wrapper, _ in self._pooled_entries.values():
                wrapper.invalidate_host_pages(locations)

    def _pooled_entry(self, layer, rows, width, device):
        entry = self._pooled_entries.get(layer)
        if entry is None:
            entry = self._build(layer, rows, 2048, 1.0, device, "decode", width)
            self._pooled_entries[layer] = entry
            logger.info(
                "Pooled DSA layer=%d rows=%d cache_slots=%d preprepared=2",
                layer, rows, self.max_pools * self.cache_slots,
            )
        if entry[1].numel() != rows * 2048:
            raise RuntimeError("pooled MLA requires a fixed verify width per layer")
        return entry

    def select(self, layer, width, pool, boundary, logits, lengths, metadata):
        from .pooled_topk import prepare

        rows = logits.shape[0]
        if not self._eligible(rows, width):
            return None
        kv = pool.get_key_buffer(layer)
        wrapper, buf = self._pooled_entry(layer, rows, width, logits.device)
        indices = buf.view(rows, 2048)
        prepare(wrapper, kv, boundary, indices, logits, lengths, metadata)
        self._pending[layer] = indices
        return indices

    def _run_pooled(self, q, rope, kv, indices, layer, width, scale, boundary, out):
        from .pooled_topk import prepare

        rows = q.shape[0]
        wrapper, _ = self._pooled_entry(layer, rows, width, q.device)
        selected = self._pending.pop(layer, None)
        if selected is None:
            # GLM can inherit the anchor's physical IDs. The cache and epoch
            # remain layer-local, so only the selection may be reused.
            prepare(wrapper, kv, boundary, indices.contiguous())
        elif indices.data_ptr() != selected.data_ptr():
            raise RuntimeError("DSA replaced physical indices after pooled Top-K")
        wrapper._sm_scale = scale
        return wrapper.run(
            q, rope, kv[..., :512], kv[..., 512:], out=out, host_page_start=boundary
        )

    def forward(
        self,
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        kv_cache: torch.Tensor,
        indices: torch.Tensor,
        layer_id: int,
        sm_scale: float,
        host_page_start: int,
        out: Optional[torch.Tensor] = None,
        mode: str = "decode",
        rows_per_pool: int = 1,
    ) -> torch.Tensor:
        """q_nope [rows, heads, 512], q_pe [rows, heads, 64], kv_cache [pages, 1, 576]."""
        rows, heads = q_nope.shape[0], q_nope.shape[1]
        topk = indices.shape[1]
        if heads % 64:
            raise ValueError(f"host-batch MLA needs a multiple of 64 heads, got {heads}")
        if q_nope.shape[2] != _KV_LORA_RANK or q_pe.shape[2] != _QK_ROPE_DIM:
            raise ValueError(
                "host-batch MLA needs the absorbed query "
                f"({_KV_LORA_RANK} nope + {_QK_ROPE_DIM} rope), got "
                f"{tuple(q_nope.shape)} / {tuple(q_pe.shape)}"
            )
        # MTP verify: let one cache pool serve a request's draft rows so their
        # shared pages are fetched once. Default 0 keeps one pool per row.
        _env_rpp = _env_int("SGLANG_HOST_BATCH_ROWS_PER_POOL", 0)
        if _env_rpp > 0:
            rows_per_pool = max(1, min(_env_rpp, rows))
        if self.pooled:
            if mode == "decode" and self._eligible(rows, rows_per_pool):
                if heads != 64 or topk != 2048 or indices.dtype != torch.int32:
                    raise ValueError("pooled DSA requires 64 heads and int32 Top-2048")
                return self._run_pooled(
                    q_nope, q_pe, kv_cache, indices, layer_id, rows_per_pool,
                    sm_scale, host_page_start, out,
                )
            # Warm-up and draining batches share one bounded scratch wrapper.
            # They must never resize or advance the full batch's cache epoch.
            if self._pending:
                raise RuntimeError("pooled Top-K and attention batch shapes disagree")
            mode = "prefill"
            layer_id = -1
            rows_per_pool = 1
            if self._fallback_shape != rows:
                self._entries.clear()
                self._fallback_shape = rows
                logger.info("Pooled DSA partial batch rows=%d uses uncached host MLA", rows)
        key = (layer_id, rows, topk, round(float(sm_scale), 8), mode, rows_per_pool)
        entry = self._entries.get(key)
        if entry is None:
            entry = self._build(
                layer_id, rows, topk, sm_scale, q_nope.device, mode, rows_per_pool
            )
            self._entries[key] = entry
        wrapper, index_buf = entry

        _stats = os.environ.get("SGLANG_HOST_BATCH_STATS", "") == "1"
        if _stats:
            torch.cuda.synchronize()
            _t0 = time.perf_counter()
        index_buf.copy_(indices.reshape(-1))
        if out is None:
            _obufs = getattr(self, "_out_bufs", None)
            if _obufs is None:
                _obufs = {}
                self._out_bufs = _obufs
            _okey = (layer_id, rows, heads, q_nope.dtype, q_nope.device)
            out = _obufs.get(_okey)
            if out is None:
                out = torch.empty((rows, heads, _KV_LORA_RANK), dtype=q_nope.dtype, device=q_nope.device)
                _obufs[_okey] = out
        wrapper.run(
            q_nope,
            q_pe,
            kv_cache[..., :_KV_LORA_RANK],
            kv_cache[..., _KV_LORA_RANK:],
            out=out,
            host_page_start=host_page_start,
        )
        if _stats:
            torch.cuda.synchronize()
            _ms = (time.perf_counter() - _t0) * 1e3
            _uniq = int(torch.unique(indices).numel())
            views = wrapper._host_cache_views()
            if views is None:
                print(
                    "HBSTAT layer=%d rows=%d refs=%d uniq=%d cache=NONE run=%.2fms"
                    % (layer_id, rows, indices.numel(), _uniq, _ms),
                    flush=True,
                )
            else:
                resident, _sp, _st, store = views
                hp = int(store["host_pages"])
                rel = indices.to(torch.int64).view(-1) - int(store["host_page_start"])
                inside = (rel >= 0) & (rel < hp)
                res = torch.full(rel.shape, -1, dtype=torch.int32, device=rel.device)
                if inside.any():
                    res[inside] = resident[rel[inside].clamp_(0, max(hp - 1, 0))]
                hits = int((res >= 0).sum())
                print(
                    "HBSTAT layer=%d rows=%d refs=%d uniq=%d slots=%d hp=%d hps=%d "
                    "hit=%d hitrate=%.1f%% run=%.2fms"
                    % (layer_id, rows, indices.numel(), _uniq,
                       int(store["slots"]), hp, int(store["host_page_start"]),
                       hits, 100.0 * hits / max(1, indices.numel()), _ms),
                    flush=True,
                )
        return out
