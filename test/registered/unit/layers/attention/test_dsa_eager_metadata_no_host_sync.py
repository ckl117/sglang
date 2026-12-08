import sys
import unittest
from types import MethodType, SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.kernels.ops.attention.dsa.fp4_index_hip import (
    Fp4IndexKeys,
    Fp4IndexQuery,
    fp4_ragged_mqa_logits,
)
from sglang.srt.layers.attention import dsa_backend as module
from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestDsaEagerMetadataNoHostSync(unittest.TestCase):
    def check_metadata(self, mode, host_mirror):
        table = torch.arange(2 * 32, dtype=torch.int32).reshape(2, 32)
        seq_lens = torch.tensor([5, 7])
        prefix = torch.tensor([2, 4])
        batch = SimpleNamespace(
            batch_size=2,
            seq_lens=seq_lens,
            seq_lens_cpu=seq_lens.clone() if host_mirror else None,
            req_pool_indices=torch.tensor([0, 1]),
            forward_mode=mode,
            extend_seq_lens_cpu=[3, 3],
            extend_seq_lens=torch.tensor([3, 3]),
            extend_prefix_lens_cpu=[2, 4] if host_mirror else None,
            extend_prefix_lens=prefix,
            extend_num_tokens=6,
            seq_lens_sum=12 if host_mirror else 0,
        )
        backend = SimpleNamespace(
            draft_decode_len=0,
            speculative_num_draft_tokens=3,
            req_to_token=table,
            req_to_token_pool=SimpleNamespace(req_to_token=table),
            max_kv_len=table.shape[1],
            _kv_shard_pool=None,
            set_dsa_prefill_impl=lambda _: None,
            dsa_decode_impl="triton",
            use_mha=False,
            get_topk_transform_method=lambda _: TopkTransformMethod.PAGED,
            dsa_index_kpool=1,
            dsa_shards_index_k=False,
            dsa_index_topk=4,
            physical_page_size=1,
            get_device_int32_arange=lambda n: torch.arange(n, dtype=torch.int32),
            _cal_indexer_k_start_end=lambda *args: (None, None, None),
            _transform_table_1_to_real=lambda table: table,
            _build_topk_v2_plan=lambda _: None,
            _dcp_topk_length_buffer=lambda *args: None,
            _prefill_shard_q_bounds=lambda *args: {},
            init_kernel_metadata=lambda _: None,
            _init_kpool_metadata=lambda metadata, *args, **kwargs: metadata,
            # A static pool: no id translation, so the gather reads the table.
            runner_ids=None,
        )
        for name in ("_read_v2p", "_gather_token_table"):
            method = getattr(module.DeepseekSparseAttnBackend, name)
            setattr(backend, name, MethodType(method, backend))

        def cumulative(lengths):
            return torch.cat(
                (torch.zeros(1, dtype=torch.int32), lengths.cumsum(0).to(torch.int32))
            )

        with (
            patch.object(
                seq_lens, "max", side_effect=AssertionError("device max/item sync")
            ),
            patch.object(
                seq_lens, "cpu", side_effect=AssertionError("device seq_lens copy")
            ),
            patch.object(
                prefix, "cpu", side_effect=AssertionError("device prefix copy")
            ),
            patch.object(module, "compute_cu_seqlens", side_effect=cumulative),
            patch.object(
                module,
                "seqlens_expand_triton",
                side_effect=lambda extend, lens, *args: lens.repeat_interleave(extend),
            ),
            patch.object(
                module,
                "compute_dsa_seqlens",
                side_effect=lambda original_seq_lens, **kwargs: original_seq_lens.clamp(
                    max=4
                ),
            ),
            patch.object(
                module, "pad_dsa_cache_seqlens", side_effect=lambda batch, lens: lens
            ),
            patch.object(module, "is_cuda", return_value=False),
        ):
            module.DeepseekSparseAttnBackend.init_forward_metadata(backend, batch)
        width = 7 if host_mirror else 32
        repeats = 3 if mode.is_draft_extend_v2() else 1
        self.assertEqual(backend.forward_metadata.max_seq_len_k, width)
        torch.testing.assert_close(
            backend.forward_metadata.page_table_1,
            table[:, :width].repeat_interleave(repeats, dim=0),
        )
        if not host_mirror:
            self.assertIsNone(batch.seq_lens_cpu)
            self.assertIsNone(batch.extend_prefix_lens_cpu)
            self.assertEqual(batch.seq_lens_sum, 0)

    def test_decode_without_host_mirror(self):
        self.check_metadata(ForwardMode.DECODE, False)

    def test_draft_extend_without_host_mirror(self):
        self.check_metadata(ForwardMode.DRAFT_EXTEND_V2, False)

    def test_existing_host_mirror_keeps_narrow_table(self):
        for mode in (ForwardMode.DECODE, ForwardMode.DRAFT_EXTEND_V2):
            with self.subTest(mode=mode):
                self.check_metadata(mode, True)

    def test_fp4_prefill_logits_split_requests_from_host_ks(self):
        # Three requests at k_start 0, 100 and 300: rows [0, 4), [4, 7), [7, 10)
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            batch_size=3,
            seq_lens_cpu=torch.tensor([100, 200, 70]),
            extend_seq_lens_cpu=[4, 3, 3],
        )
        cal = module.DeepseekSparseAttnBackend._cal_indexer_k_start_end
        fp8_backend = SimpleNamespace(
            device="cpu", speculative_num_draft_tokens=0, dsa_fp4_index_k=False
        )
        self.assertIsNone(cal(fp8_backend, batch)[2])
        backend = SimpleNamespace(
            device="cpu", speculative_num_draft_tokens=0, dsa_fp4_index_k=True
        )
        (ks, ke), _, ks_cpu = cal(backend, batch)
        self.assertTrue(torch.equal(ks_cpu, ks))

        keys = Fp4IndexKeys(torch.zeros(6, 4096), torch.zeros(6, 256), 370)
        query = Fp4IndexQuery(torch.zeros(10, 16, 64), torch.zeros(10, 1, 4, 16, 4))
        aiter = MagicMock()
        aiter.compute_prefill_schedule.return_value = (None, None, 0)
        aiter_module = "aiter.ops.flydsl.kernels.mqa_logits.pa_mqa_logits_fp4_prefill"
        with (
            patch.dict(sys.modules, {aiter_module: aiter}),
            patch.object(ks, "cpu", side_effect=AssertionError("device ks copy")),
        ):
            fp4_ragged_mqa_logits(
                query, torch.ones(10, 16), 1.0, keys, ks, ke, ks_cpu=ks_cpu
            )
        calls = aiter.flydsl_pa_mqa_logits_fp4_prefill.call_args_list
        # (rows, table width) of each kernel launch
        self.assertEqual(
            [(len(c.args[0]), c.args[9]) for c in calls],
            [(4, 370), (3, 306), (3, 114)],
        )

    def test_extend_ragged_topk_indices_offset_avoids_host_sync(self):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        table = torch.arange(2 * 16, dtype=torch.int32, device=device).reshape(2, 16)
        seq_lens_cpu = torch.tensor([6, 8], dtype=torch.int32)
        extend_seq_lens_cpu = [4, 5]
        extend_prefix_lens_cpu = [2, 3]
        batch = SimpleNamespace(
            batch_size=2,
            seq_lens=seq_lens_cpu.to(device),
            seq_lens_cpu=seq_lens_cpu,
            req_pool_indices=torch.tensor([0, 1], dtype=torch.int32, device=device),
            forward_mode=ForwardMode.EXTEND,
            extend_seq_lens_cpu=extend_seq_lens_cpu,
            extend_seq_lens=torch.tensor(
                extend_seq_lens_cpu, dtype=torch.int32, device=device
            ),
            extend_prefix_lens_cpu=extend_prefix_lens_cpu,
            extend_prefix_lens=torch.tensor(
                extend_prefix_lens_cpu, dtype=torch.int32, device=device
            ),
            extend_num_tokens=sum(extend_seq_lens_cpu),
            seq_lens_sum=int(seq_lens_cpu.sum().item()),
        )
        backend = SimpleNamespace(
            device=device,
            draft_decode_len=0,
            speculative_num_draft_tokens=0,
            req_to_token=table,
            req_to_token_pool=SimpleNamespace(req_to_token=table),
            token_to_kv_pool=SimpleNamespace(
                size=1024, page_size=64, dtype=torch.bfloat16
            ),
            max_kv_len=table.shape[1],
            _kv_shard_pool=None,
            set_dsa_prefill_impl=lambda _: None,
            dsa_prefill_impl="flashmla_sparse",
            dsa_decode_impl="triton",
            use_mha=False,
            get_topk_transform_method=lambda _: TopkTransformMethod.RAGGED,
            dsa_index_kpool=1,
            dsa_shards_index_k=False,
            dsa_index_topk=4,
            physical_page_size=64,
            get_device_int32_arange=lambda n: torch.arange(
                n, dtype=torch.int32, device=device
            ),
            _cal_indexer_k_start_end=lambda *args: (None, None, None),
            _transform_table_1_to_real=lambda tbl: tbl,
            _build_topk_v2_plan=lambda _: None,
            _dcp_topk_length_buffer=lambda *args: None,
            _prefill_shard_q_bounds=lambda *args: {},
            init_kernel_metadata=lambda _: None,
            _init_kpool_metadata=lambda metadata, *args, **kwargs: metadata,
            runner_ids=None,
        )
        for name in ("_read_v2p", "_gather_token_table"):
            method = getattr(module.DeepseekSparseAttnBackend, name)
            setattr(backend, name, MethodType(method, backend))

        def cumulative(lengths):
            return torch.cat(
                (
                    torch.zeros(1, dtype=torch.int32, device=lengths.device),
                    lengths.cumsum(0).to(torch.int32),
                )
            )

        orig_repeat_interleave = torch.repeat_interleave
        seen_output_sizes = []

        def checked_repeat_interleave(*args, **kwargs):
            seen_output_sizes.append(kwargs.get("output_size"))
            return orig_repeat_interleave(*args, **kwargs)

        with (
            patch.object(module, "compute_cu_seqlens", side_effect=cumulative),
            patch.object(
                module,
                "compute_dsa_seqlens",
                side_effect=lambda original_seq_lens, **kwargs: original_seq_lens.clamp(
                    max=4
                ),
            ),
            patch.object(
                module, "pad_dsa_cache_seqlens", side_effect=lambda b, lens: lens
            ),
            patch.object(module, "can_dsa_prefill_cp_interleave", return_value=False),
            patch.object(module, "is_cuda", return_value=False),
            patch.object(
                torch, "repeat_interleave", side_effect=checked_repeat_interleave
            ),
        ):
            # Warm up once, then verify GPU queue remains async on CUDA.
            module.DeepseekSparseAttnBackend.init_forward_metadata(backend, batch)
            seen_output_sizes.clear()
            if device.type == "cuda":
                torch.cuda.synchronize()
                torch.cuda._sleep(300_000_000)
            module.DeepseekSparseAttnBackend.init_forward_metadata(backend, batch)
            if device.type == "cuda":
                self.assertFalse(
                    torch.cuda.current_stream().query(),
                    "EXTEND RAGGED metadata synchronized the CUDA stream",
                )
                torch.cuda.synchronize()

        self.assertEqual(seen_output_sizes, [sum(extend_seq_lens_cpu)])
        expected_offsets = torch.tensor([0, 0, 0, 0, 6, 6, 6, 6, 6], dtype=torch.int32)
        self.assertTrue(
            torch.equal(
                backend.forward_metadata.topk_indices_offset.cpu(), expected_offsets
            )
        )

    def test_target_verify_eager_fills_qo_lengths_without_pageable_h2d(self):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        table = torch.arange(2 * 16, dtype=torch.int32, device=device).reshape(2, 16)
        seq_lens_cpu = torch.tensor([5, 7], dtype=torch.int32)
        batch = SimpleNamespace(
            batch_size=2,
            seq_lens=seq_lens_cpu.to(device),
            seq_lens_cpu=seq_lens_cpu,
            req_pool_indices=torch.tensor([0, 1], dtype=torch.int32, device=device),
            forward_mode=ForwardMode.TARGET_VERIFY,
            extend_seq_lens_cpu=None,
            extend_seq_lens=None,
            extend_prefix_lens_cpu=None,
            extend_prefix_lens=None,
            extend_num_tokens=6,
            seq_lens_sum=12,
        )
        backend = SimpleNamespace(
            device=device,
            draft_decode_len=0,
            speculative_num_draft_tokens=3,
            req_to_token=table,
            req_to_token_pool=SimpleNamespace(req_to_token=table),
            max_kv_len=table.shape[1],
            _kv_shard_pool=None,
            set_dsa_prefill_impl=lambda _: None,
            dsa_decode_impl="triton",
            use_mha=False,
            get_topk_transform_method=lambda _: TopkTransformMethod.PAGED,
            dsa_index_kpool=1,
            dsa_shards_index_k=False,
            dsa_index_topk=4,
            physical_page_size=1,
            get_device_int32_arange=lambda n: torch.arange(
                n, dtype=torch.int32, device=device
            ),
            _cal_indexer_k_start_end=lambda *args: (None, None, None),
            _transform_table_1_to_real=lambda tbl: tbl,
            _build_topk_v2_plan=lambda _: None,
            _dcp_topk_length_buffer=lambda *args: None,
            _prefill_shard_q_bounds=lambda *args: {},
            init_kernel_metadata=lambda _: None,
            _init_kpool_metadata=lambda metadata, *args, **kwargs: metadata,
            runner_ids=None,
        )
        for name in ("_read_v2p", "_gather_token_table"):
            method = getattr(module.DeepseekSparseAttnBackend, name)
            setattr(backend, name, MethodType(method, backend))

        def cumulative(lengths):
            return torch.cat(
                (
                    torch.zeros(1, dtype=torch.int32, device=lengths.device),
                    lengths.cumsum(0).to(torch.int32),
                )
            )

        with (
            patch.object(module, "compute_cu_seqlens", side_effect=cumulative),
            patch.object(
                module,
                "seqlens_expand_triton",
                side_effect=lambda extend, lens, *args: lens.repeat_interleave(
                    extend, output_size=6
                ),
            ),
            patch.object(
                module,
                "compute_dsa_seqlens",
                side_effect=lambda original_seq_lens, **kwargs: original_seq_lens.clamp(
                    max=4
                ),
            ),
            patch.object(
                module, "pad_dsa_cache_seqlens", side_effect=lambda b, lens: lens
            ),
            patch.object(module, "is_cuda", return_value=False),
            patch.object(
                torch,
                "tensor",
                side_effect=AssertionError("unexpected pageable torch.tensor H2D"),
            ),
        ):
            module.DeepseekSparseAttnBackend.init_forward_metadata(backend, batch)
            if device.type == "cuda":
                torch.cuda.synchronize()
                torch.cuda._sleep(300_000_000)
                module.DeepseekSparseAttnBackend.init_forward_metadata(backend, batch)
                self.assertFalse(
                    torch.cuda.current_stream().query(),
                    "TARGET_VERIFY eager metadata synchronized the CUDA stream",
                )
                torch.cuda.synchronize()

        self.assertEqual(batch.extend_seq_lens_cpu, [3, 3])

    def test_interleave_cp_moe_token_count_and_kpool_avoid_host_sync(self):
        from sglang.srt.layers.cp import base as cp_base
        from sglang.srt.layers.cp import interleave_kpool
        from sglang.srt.layers.cp.interleave import (
            InterleaveContextParallelMetadata,
            InterleaveCPStrategy,
        )

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        strategy = InterleaveCPStrategy(cp_size=4)
        input_ids = torch.zeros(8, dtype=torch.int64, device=device)
        req_pool_indices = torch.tensor([10, 20, 30], dtype=torch.int32, device=device)
        parallel = SimpleNamespace(attn_cp_rank=1, attn_cp_size=4)

        def make_batch():
            meta = InterleaveContextParallelMetadata(
                per_rank_actual_token=[11520, 11521, 11522, 11523],
                max_rank_len=[11523] * 4,
                total_seq_lens=46086,
                bs=1,
            )
            return SimpleNamespace(
                attn_cp_metadata=meta,
                input_ids=input_ids,
                forward_mode=ForwardMode.EXTEND,
                extend_seq_lens_cpu=[5, 0, 7],
                req_pool_indices=req_pool_indices,
            )

        # Verify CPU & CUDA correctness and no pageable torch.tensor sync on moe_num_token_non_padded.
        batch = make_batch()
        with (
            patch.object(cp_base, "get_parallel", return_value=parallel),
            patch.object(
                torch,
                "tensor",
                side_effect=AssertionError("unexpected pageable torch.tensor H2D"),
            ),
        ):
            count = strategy.moe_num_token_non_padded(batch)
        self.assertEqual(count.shape, ())
        self.assertEqual(count.dtype, torch.int32)
        self.assertEqual(count.device.type, device.type)
        self.assertEqual(count.item(), 11521)

        # Verify local_query_inputs uses async_h2d and returns the expected subset.
        kpool_meta = SimpleNamespace(
            real_page_table=None,
            dsa_seqlens_expanded=None,
            dsa_extend_seq_lens_list=[1, 2],
            indexer_seq_lens_cpu=torch.tensor([5, 7], dtype=torch.int32),
        )
        with (
            patch.object(cp_base, "get_parallel", return_value=parallel),
            patch.object(interleave_kpool, "is_interleave_extend", return_value=True),
            patch.object(interleave_kpool, "get_parallel", return_value=parallel),
        ):
            out = interleave_kpool.local_query_inputs(make_batch(), kpool_meta)
            self.assertEqual(out["local_req_pool_indices"].tolist(), [10, 30])

            if device.type == "cuda":
                torch.cuda.synchronize()
                torch.cuda._sleep(300_000_000)
                _ = strategy.moe_num_token_non_padded(make_batch())
                _ = interleave_kpool.local_query_inputs(make_batch(), kpool_meta)
                self.assertFalse(
                    torch.cuda.current_stream().query(),
                    "Interleave CP metadata synchronized the CUDA stream",
                )
                torch.cuda.synchronize()


if __name__ == "__main__":
    unittest.main()
