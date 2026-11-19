"""Page allocator that reserves a near (HBM) page range for prefill.

Mirrors HiSparse's split: a prefill request's KV is written into device memory
so the prefill attention reads it locally, then the request's pages are demoted
to the host range once its prompt is complete. Decode always allocates from the
host range, so HBM holds only the decode slot cache plus one prompt in flight.
"""

from __future__ import annotations

import torch

from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator


class TieredPageAllocator(PagedTokenToKVPoolAllocator):
    def __init__(
        self,
        size: int,
        page_size: int,
        dtype: torch.dtype,
        device: str,
        kvcache,
        need_sort: bool,
        near_rows: int,
    ):
        self.near_rows = int(near_rows)
        self.near_free = torch.empty(0, dtype=torch.int64, device=device)
        super().__init__(size, page_size, dtype, device, kvcache, need_sort)

    # -- page-range plumbing -------------------------------------------------
    def _near_pages(self) -> int:
        return self.near_rows // self.page_size

    def clear(self):
        super().clear()
        n = self._near_pages()
        fp = self.free_pages
        self.near_free = fp[fp < n]
        self.free_pages = fp[fp >= n]

    def available_size(self):
        # The near range is only handed out to extends, but it is still free.
        return super().available_size() + int(self.near_free.numel()) * self.page_size

    @property
    def near_available(self) -> int:
        return int(self.near_free.numel()) * self.page_size

    def release_near(self, indices: torch.Tensor) -> None:
        """Return near token locations to the prefill pool without going through
        the free group (the demote step owns them)."""
        if indices.numel() == 0:
            return
        pages = torch.unique(indices // self.page_size)
        self.near_free = torch.cat((self.near_free, pages))

    # -- allocation ----------------------------------------------------------
    def alloc_extend(self, *args, **kwargs):
        if self.near_free.numel():
            saved = self.free_pages
            self.free_pages = self.near_free
            out = super().alloc_extend(*args, **kwargs)
            self.near_free = self.free_pages
            self.free_pages = saved
            if out is not None:
                return out
        # Near range exhausted: fall back to host pages (correct, just slower).
        return super().alloc_extend(*args, **kwargs)

    def free(self, free_index: torch.Tensor):
        if free_index.numel() == 0:
            return
        pages = torch.unique(free_index // self.page_size)
        n = self._near_pages()
        near = pages[pages < n]
        far = pages[pages >= n]
        if far.numel():
            super().free(far * self.page_size)
        if near.numel():
            self.near_free = torch.cat((self.near_free, near))
