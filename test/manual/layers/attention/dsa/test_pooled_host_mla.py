"""Hopper smoke test. Run on one GPU with the pooled FlashInfer checkout."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0),
                     "requires Hopper")
class TestPooledHostMLA(unittest.TestCase):
    @torch.inference_mode()
    def test_paged_topk_and_inherited(self):
        from sglang.srt.layers.attention.dsa.host_batch import HostBatchMLADecode

        torch.manual_seed(42)
        device = torch.device("cuda", 0)
        with patch.dict(os.environ, SGLANG_HOST_BATCH_CACHE_SLOTS="4096",
                        SGLANG_HOST_BATCH_MAX_POOLS="64"):
            host = HostBatchMLADecode(pooled=True)
            batch, length, k = 64, 4096, 2048
            boundary = 512
            kv = torch.randn((length, 1, 576), device=device, dtype=torch.bfloat16)
            inherited_kv = -kv
            keys = SimpleNamespace(get_key_buffer=lambda _: kv)
            q = torch.zeros(batch, 64, 512, dtype=kv.dtype, device=device)
            rope = torch.zeros(batch, 64, 64, dtype=kv.dtype, device=device)
            table = torch.randperm(length // 64, device=device, dtype=torch.int32)
            meta = SimpleNamespace(
                real_page_table=table.repeat(batch, 1), page_size=64, topk_v2_plan=None
            )
            scores = torch.arange(length, device=device, dtype=torch.float32).repeat(batch, 1)
            lens = torch.full((batch,), length, device=device, dtype=torch.int32)
            lens[0] = 100
            for step in range(3):
                if step == 2:
                    # Reuse every remote page with different KV data.
                    locations = torch.arange(boundary, length, device=device)
                    host.begin_forward(locations, prefill=False)
                    kv[boundary:] += 1
                    inherited_kv[boundary:] -= 1
                ids = host.select(0, 1, keys, boundary, scores, lens, meta)
                positions = torch.arange(length, device=device, dtype=torch.int32)
                pages = table[positions // 64] * 64 + positions % 64
                for row, expected in ((0, pages[:100]), (1, pages[-k:])):
                    actual = ids[row]
                    torch.testing.assert_close(
                        actual[actual >= 0].sort().values, expected.sort().values
                    )
                for layer, cache in enumerate((kv, inherited_kv)):
                    result = host.forward(q, rope, cache, ids, layer, 0.1, boundary)
                    # With zero queries, attention is a uniform average over each
                    # row's valid pages, independently of their physical order.
                    for row in (0, 1, batch - 1):
                        valid = ids[row][ids[row] >= 0].long()
                        reference = cache[valid, 0, :512].float().mean(0)
                        torch.testing.assert_close(
                            result[row].float(), reference.expand(64, -1), rtol=0.01, atol=0.002
                        )
            self.assertFalse(host._pending)
            self.assertFalse(host._eligible(batch - 1, 1))
            self.assertTrue(host._eligible(batch * 4, 4))


if __name__ == "__main__":
    unittest.main()
