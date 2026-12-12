# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ******************************************************************************
"""The problem corpus: CI's models, their routings, the problem list and the candidate space."""

import json
import os
import unittest

from grp_matmul_tuning import problems as PR
from grp_matmul_tuning import space as SP
from grp_matmul_tuning.tests.helpers import TempDirCase, problem

HAVE_INPUTS = os.path.isdir(PR.INPUTS)


class TestCorpus(TempDirCase):
    @unittest.skipUnless(HAVE_INPUTS, "no benchdnn moe_fused inputs")
    def test_the_ci_corpus(self):
        probs, notes = PR.build_problems(PR.MODELS, ["bf16", "s8", "s4"], ["decode", "prompt"], [8, 32], 32)
        by = {p.pid: p for p in probs}
        self.assertEqual(len(by), len(probs))
        # gpt-oss (h = i = 2880) and gemma4 (i = 704) have no s4 problems at group 128.
        self.assertEqual(len(probs), 8 * 2 * 2 * 2 + 6 * 2 * 2)
        self.assertEqual(sum("s4" in n and "skipped" in n for n in notes), 2)
        q = by["qwen3_30b.s8.prompt.bs8"]
        self.assertEqual((q.tokens, q.e, q.topk, q.h, q.i, q.act), (897, 128, 8, 2048, 768, "silu"))
        self.assertTrue(q.routing.startswith("profiled:") and q.routing.endswith(
            "qwen3_30b/int8/qwen3_30b_moe_prompt_bs8_fused_profiled.txt"))
        self.assertTrue(by["qwen3_30b.bf16.decode.bs8"].routing.endswith(
            "qwen3_30b/bf16/qwen3_30b_moe_decode_bs8_fused_profiled.txt"))
        self.assertEqual(by["mixtral.s8.prompt.bs32"].tokens, 3969)
        self.assertEqual(by["gpt_oss.bf16.decode.bs32"].act, "swiglu_oai")
        g = by["gemma4.bf16.decode.bs32"]
        self.assertEqual((g.routing, g.tokens, g.act), ("zipf:1.0", 32, "gelu"))
        self.assertTrue(any("gemma4 decode bs32: no profiled file" in n for n in notes))
        self.assertEqual(by["gemma4.bf16.prompt.bs32"].tokens, 2048)
        lfm = by["lfm2_5.s4.prompt.bs8"]
        self.assertEqual((lfm.routing, lfm.tokens, lfm.group, lfm.routings), ("zipf:1.0", 512, 128, 8))
        self.assertEqual(q.routings, 0)
        self.assertIn("--group", lfm.replay_args())
        self.assertNotIn("--group", by["lfm2_5.s8.prompt.bs8"].replay_args())

    def test_profiled_files(self):
        path = self.path("x_moe_decode_bs8_fused_profiled.txt")
        with open(path, "w") as f:
            f.write("# header\n# DECODE (reduced): tokens=8, topk=8 -> total_M=64\n"
                    "3, 4:2:1, 2048, 1536, 100, bf16:s8:bf16, true  # freq=7\n"
                    "2, 5:3, 2048, 1536, 100, bf16:s8:bf16, true\n")
        self.assertEqual(PR.profiled_tokens(path), 8)
        self.assertEqual(PR.read_profiled(path), [((4, 2, 1), 7), ((5, 3), 1)])

    def test_problems_round_trip_and_replay_arguments(self):
        p = problem(dtype="s4", group=128)
        path = self.path("p.jsonl")
        PR.write_problems(path, [p])
        self.assertEqual(PR.read_problems(path), [p])
        with open(path) as f:
            self.assertEqual(json.loads(f.readline())["id"], p.pid)
        self.assertEqual(p.replay_args(), ["--shape", "E=64,H=1536,I=512,topk=6,act=silu", "--dtype", "s4",
                                           "--group", "128", "--tokens", "8", "--routing", "zipf:1.0",
                                           "--routings", "8", "--threads", "32"])
        self.assertNotIn("--routings", problem(routing="profiled:/x", routings=8).replay_args())
        self.assertNotIn("--routings", problem(routings=0).replay_args())
        self.assertEqual(p.class_key, ("s4", "decode", 64, 1536, 512, 6, "silu", 32))

    def test_hf_configs_nested_or_not(self):
        root = self.path("hf")
        for hf, doc in [("org/flat", {"num_local_experts": 8, "num_experts_per_tok": 2, "hidden_size": 4096,
                                      "intermediate_size": 14336, "hidden_act": "silu"}),
                        ("org/nested", {"model_type": "x", "text_config": {
                            "num_experts": 128, "top_k_experts": 8, "hidden_size": 2816, "moe_intermediate_size": 704,
                            "intermediate_size": 2112, "hidden_activation": "gelu_pytorch_tanh"}}),
                        ("org/oss", {"model_type": "gpt_oss", "num_local_experts": 32, "num_experts_per_tok": 4,
                                     "hidden_size": 2880, "intermediate_size": 2880, "hidden_act": "silu"})]:
            d = os.path.join(root, "models--" + hf.replace("/", "--"), "snapshots", "abc")
            os.makedirs(d)
            with open(os.path.join(d, "config.json"), "w") as f:
                json.dump(doc, f)
        self.assertEqual(PR.hf_shape(root, "org/flat"), {"e": 8, "topk": 2, "h": 4096, "i": 14336, "act": "silu"})
        self.assertEqual(PR.hf_shape(root, "org/nested"), {"e": 128, "topk": 8, "h": 2816, "i": 704, "act": "gelu"})
        self.assertEqual(PR.hf_shape(root, "org/oss")["act"], "swiglu_oai")
        self.assertIsNone(PR.hf_shape(root, "org/none"))
        m = PR.Model("m", "m", "org/flat", 8, 2, 4096, 14000, "silu", 32)
        self.assertEqual(PR.verify_models([m], root), ["m: i=14336 in config.json, 14000 in the table"])

    @unittest.skipUnless(os.path.isdir(PR.HF_CACHE), "no HF cache")
    def test_the_model_table_matches_the_hf_cache(self):
        diffs = [d for d in PR.verify_models(PR.MODELS) if "not in" not in d]
        self.assertEqual(diffs, [])


class TestSpace(unittest.TestCase):
    def test_a_phase_searches_its_settings(self):
        d, p = SP.values(problem(phase="decode")), SP.values(problem(phase="prompt"))
        self.assertEqual(list(d), ["units", "unit_order", "share_mib", "share_chunks", "share_min_steps",
                                   "cost_wei_mult", "l2_frac", "subtile_rows", "u8_src"])
        self.assertEqual(list(p), ["prompt_units", "sweep_rows", "heavy_light", "cost_wei_mult", "chunk_rows",
                                   "l2_frac", "subtile_rows", "u8_src"])
        self.assertNotIn("u8_src", SP.values(problem(dtype="bf16")))
        self.assertEqual(len(SP.singles(problem(phase="decode"))), 26)
        self.assertEqual(len(SP.singles(problem(phase="prompt"))), 21)
        self.assertEqual(SP.values(problem(), ["units", "chunk_rows"]), {"units": (1, 3, 4, 6)})

    def test_pairs_keep_to_one_scope(self):
        got = SP.pairs([{"units": 3}, {"l2_frac": 0.65}, {"share_chunks": 8}, {"units": 4}, {"subtile_rows": 8}])
        self.assertEqual([SP.text(c) for c in got],
                         ["units=3,share_chunks=8", "l2_frac=0.65,subtile_rows=8", "units=4,share_chunks=8"])


if __name__ == "__main__":
    unittest.main()
