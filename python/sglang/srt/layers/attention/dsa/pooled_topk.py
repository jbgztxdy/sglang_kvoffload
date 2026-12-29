"""Paged DSA Top-K producer for FlashInfer's cache-only host MLA consumer."""

from __future__ import annotations

import functools
import hashlib

import torch


@functools.lru_cache(maxsize=1)
def _module():
    from flashinfer.jit import env as jit_env
    from sglang.kernels.jit.utils import is_arch_support_pdl, load_jit, make_cpp_args
    from sglang.kernels.jit.utils.occupancy import get_max_active_clusters

    root = jit_env.FLASHINFER_INCLUDE_DIR / "flashinfer/attention/pooled_topk"
    header = root / "topk_v2.cuh"
    if not header.exists():
        raise RuntimeError("Install the matching pooled MLA FlashInfer checkout")
    # load_jit sees an include, not the contents of the external headers.
    digest = hashlib.sha256(header.read_bytes() + (root / "topk_impl.cuh").read_bytes())
    args = make_cpp_args(is_arch_support_pdl())
    flags = []
    if is_arch_support_pdl():
        for size, occupancy in ((8, 2), (16, 1)):
            try:
                count = get_max_active_clusters(size, occupancy=occupancy)
            except Exception:
                continue
            if count > 0:
                flags.append(f"-DSGL_TOPK_V2_MAX_C{size}_OCC{occupancy}={count}")
    kernel = f"TopKKernel<{args}>"
    return load_jit(
        "dsa_host_pool_" + digest.hexdigest()[:16],
        *args,
        extra_cuda_cflags=flags,
        cuda_files=[str(header)],
        cuda_wrappers=[
            ("select", f"{kernel}::transform_paged_pooled"),
            ("plan", f"{kernel}::plan"),
        ],
    )


def prepare(wrapper, kv, boundary, indices, logits=None, lengths=None, metadata=None):
    """Publish physical indices for shared-index layers, and remap for this layer."""
    rows = indices.shape[0]
    inherited = logits is None
    module = _module()
    if inherited:
        # The inherited entry only uses the row count and the physical page list.
        # Supply shape-compatible views without retaining or copying wide scores.
        logits = indices.view(torch.float32)
        lengths = indices.view(-1)[:rows]
        table = indices
        page_size = 1
        plan = indices.view(-1)[: 2 * (rows + 1)].view(rows + 1, 2)
    else:
        table = metadata.real_page_table
        page_size = metadata.page_size
        plan = metadata.topk_v2_plan
        if plan is None:
            plan = lengths.new_empty((rows + 1, 2))
            module.plan(lengths, plan, -1)

    def transform(remap, resident, stamps, claims, state, slots):
        module.select(
            logits, lengths, table, remap, page_size, plan, resident, stamps,
            claims, state, boundary, slots, 3, indices.view(-1), None, int(inherited),
        )

    wrapper.prepare_pooled_topk(kv, boundary, transform)


def configure(pools, capacity):
    """Configure only the opt-in Hopper serving process. No virtual link."""
    import os

    if capacity not in (4096, 8192, 16384) or not 1 <= pools <= 128:
        raise ValueError("pooled DSA supports 1..128 pools of 4096, 8192 or 16384 slots")
    if torch.cuda.get_device_capability() != (9, 0):
        raise RuntimeError("pooled DSA requires a Hopper GPU (SM90)")
    if os.environ.get("FLASHINFER_FAR_EMU"):
        raise RuntimeError("unset FLASHINFER_FAR_EMU for pooled DSA serving")
    meta = 64 if pools >= 64 else 24
    defaults = dict(
        H800_TUNE_COMPUTE="hopper", H800_OPT_MASK=191, H800_CAP_ROW_PREP=1,
        H800_CAP_PREFIX_ROWS=0, H800_CAP_LRU_CTAS=meta, H800_META_CTAS=meta,
        H800_META_TAIL_ROWS=0, H800_WARP_HOST_MODE=4, H800_WARP_MOVERS=64,
        H800_WARP_PEND=4, H800_WARP_PCIE_DEFER_ATTN=0, H800_OPT_POOLED_CACHE=1,
        H800_OPT_PREP_PIPE=1, H800_OPT_DIRECT_CACHE=1, H800_OPT_FAST_LRU=1,
        H800_OPT_EARLY_AVAIL=1, H800_OPT_PERSIST_PREP=1, H800_OPT_REV_HOST=1,
        H800_WARP_EARLY_PACKETS=1, H800_OPT_ALLOW_8192=1, H800_BOPT_BSTAGE=0,
        H800_SKIP_VIRTUAL_LINK=1, H800_OPT_L2_PERSIST_MB=6, H800_OPT_L2_TARGET=1,
    )
    for name, value in defaults.items():
        os.environ.setdefault(name, str(value))
