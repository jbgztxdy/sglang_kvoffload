"""One CUDA VA range: near rows in HBM, far rows in host NUMA DRAM.

Mirrors flashinfer/temp/h800/tiers.py (proven on H800). The kernel only needs a single
base pointer plus ``host_page_start``: pages below it are local HBM, the rest are far.
"""
import ctypes

import torch

from sglang.srt.mem_cache.host_batch_arena import (
    _DLDataType,
    _DLDevice,
    _DLManagedTensor,
    _DLTensor,
    _DTYPE_CODES,
    _capsule_new,
    _owners,
    _release,
)

GRANULE_ROWS_DEFAULT = 16384  # 16384 x 1152 B = 18 MiB, a multiple of the 2 MiB granule


class _Loc(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


class _Flags(ctypes.Structure):
    _fields_ = [
        ("compression", ctypes.c_ubyte),
        ("rdma", ctypes.c_ubyte),
        ("usage", ctypes.c_ushort),
        ("reserved", ctypes.c_ubyte * 4),
    ]


class _Props(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("handle_types", ctypes.c_int),
        ("location", _Loc),
        ("metadata", ctypes.c_void_p),
        ("flags", _Flags),
    ]


class _Access(ctypes.Structure):
    _fields_ = [("location", _Loc), ("flags", ctypes.c_int)]


def round_rows(rows: int, granule_rows: int = GRANULE_ROWS_DEFAULT) -> int:
    return max(granule_rows, (rows + granule_rows - 1) // granule_rows * granule_rows)


class TieredArena:
    """near|far pages in one VA range; ``tensor()`` gives a CUDA view of the whole range."""

    def __init__(self, near_rows: int, far_rows: int, dim: int, dtype: torch.dtype,
                 device_index: int = 0, *, peer_gpu=None) -> None:
        self.dim = dim
        self.dtype = dtype
        self.row_bytes = dim * dtype.itemsize
        self.near_rows = near_rows
        self.far_rows = far_rows
        self.device_index = device_index
        self._mappings = []
        self._handles = []
        self._address = 0
        self._driver = ctypes.CDLL("libcuda.so.1")
        self._call("cuInit", ctypes.c_uint(0))
        torch.empty(1, device=f"cuda:{device_index}")
        near = self._create(_Loc(1, device_index), near_rows) if near_rows else 0
        numa = ctypes.c_int()
        self._call("cuDeviceGetAttribute", ctypes.byref(numa), ctypes.c_int(134),
                   ctypes.c_int(device_index))
        host_id = max(0, numa.value)
        # A tier size that covers the whole pool leaves no far segment; cuMemCreate
        # and cuMemMap reject a zero-byte request, so skip them entirely.
        remote = _Loc(3, host_id)
        if peer_gpu is not None:
            if peer_gpu == device_index or not torch.cuda.can_device_access_peer(device_index, peer_gpu):
                raise RuntimeError(f"no peer access from cuda:{device_index} to cuda:{peer_gpu}")
            torch.empty(1, device=f"cuda:{peer_gpu}")
            remote = _Loc(1, peer_gpu)
        far = self._create(remote, far_rows) if far_rows else 0
        self._address = self._reserve(near_rows + far_rows)
        local = _Loc(1, device_index)
        if near_rows:
            self._map(self._address, 0, near_rows, near, [(_Access(local, 3))])
        if far_rows:
            self._map(self._address, near_rows, far_rows, far,
                      [(_Access(local, 3)), (_Access(remote, 3))])

    def _call(self, name, *args):
        status = getattr(self._driver, name)(*args)
        if status:
            err = ctypes.c_char_p()
            self._driver.cuGetErrorString(ctypes.c_int(status), ctypes.byref(err))
            raise RuntimeError(f"{name}: {err.value.decode()} ({status})")

    def _create(self, loc, rows):
        prop = _Props()
        prop.type = 1  # CU_MEM_ALLOCATION_TYPE_PINNED
        prop.location = loc
        gran = ctypes.c_size_t()
        self._call("cuMemGetAllocationGranularity", ctypes.byref(gran), ctypes.byref(prop),
                   ctypes.c_int(0))
        if rows * self.row_bytes % gran.value:
            raise RuntimeError(f"rows {rows} not granule aligned ({gran.value})")
        handle = ctypes.c_uint64()
        self._call("cuMemCreate", ctypes.byref(handle), ctypes.c_size_t(rows * self.row_bytes),
                   ctypes.byref(prop), ctypes.c_uint64(0))
        self._handles.append(handle)
        return handle

    def _reserve(self, rows):
        addr = ctypes.c_uint64()
        self._call("cuMemAddressReserve", ctypes.byref(addr),
                   ctypes.c_size_t(rows * self.row_bytes), ctypes.c_size_t(2 << 20),
                   ctypes.c_uint64(0), ctypes.c_uint64(0))
        return addr.value

    def _map(self, base, start, rows, handle, access):
        address, size = base + start * self.row_bytes, rows * self.row_bytes
        self._call("cuMemMap", ctypes.c_uint64(address), ctypes.c_size_t(size),
                   ctypes.c_size_t(0), handle, ctypes.c_uint64(0))
        descs = (_Access * len(access))(*access)
        self._call("cuMemSetAccess", ctypes.c_uint64(address), ctypes.c_size_t(size), descs,
                   ctypes.c_size_t(len(access)))
        self._mappings.append((address, size))

    def tensor(self) -> torch.Tensor:
        rows = self.near_rows + self.far_rows
        shape = (ctypes.c_int64 * 3)(rows, 1, self.dim)
        code, bits = _DTYPE_CODES[self.dtype]
        managed = _DLManagedTensor()
        managed.tensor = _DLTensor(self._address, _DLDevice(2, self.device_index), 3,
                                   _DLDataType(code, bits, 1), shape, None, 0)
        managed.deleter = _release
        pointer = ctypes.addressof(managed)
        _owners[pointer] = (managed, shape, self)
        return torch.utils.dlpack.from_dlpack(_capsule_new(pointer, b"dltensor", None))
