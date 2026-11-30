import unittest

import torch

from pilot import routing


class GroupRoutingTest(unittest.TestCase):
    def test_group_score_uses_experts_per_selected_group(self):
        cfg = dict(n_group=8, topk_group=2, num_experts_per_tok=32)
        scores = torch.zeros(1, 128)
        scores[:, :2] = 1
        scores[:, 16:32] = 0.7
        scores[:, 32:48] = 0.6

        selected, _, _ = routing(scores, cfg)
        self.assertEqual(set(selected.flatten().tolist()), set(range(16, 48)))

        legacy, _, _ = routing(scores, cfg, legacy_top_two=True)
        self.assertEqual(set(legacy.flatten().tolist()), set(range(32)))

        cfg["num_experts_per_tok"] = 4
        selected, _, _ = routing(scores, cfg)
        self.assertEqual(set((selected // 16).flatten().tolist()), {0, 1})
