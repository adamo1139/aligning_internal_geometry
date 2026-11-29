"""Check mapping orientation and Gram invariance to SwiGLU neuron permutations."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file
from scipy.spatial.distance import cdist

from pilot import group_assignment
from weight_baseline import layer_features


class WeightBaselineTest(unittest.TestCase):
    def test_recovers_group_and_neuron_relabelling_under_residual_rotation(self):
        rng = np.random.default_rng(37)
        p = [3, 2, 0, 1]
        rotation, _ = np.linalg.qr(rng.normal(size=(8, 8)))
        sketch, _ = np.linalg.qr(rng.normal(size=(8, 3)))
        gain = rng.uniform(0.5, 2, 8)
        router, bias = rng.normal(size=(4, 8)), rng.normal(size=4)
        a = {"post_attention_layernorm.weight": gain, "mlp.gate.weight": router,
             "mlp.gate.expert_bias": bias}
        b = {"post_attention_layernorm.weight": np.ones(8),
             "mlp.gate.weight": ((router * gain) @ rotation)[p], "mlp.gate.expert_bias": bias[p]}
        for dst, src in enumerate(p):
            neurons = rng.permutation(5)
            for proj in ("gate_proj", "up_proj", "down_proj"):
                w = rng.normal(size=(5, 8))
                old = f"mlp.experts.{src}.{proj}.weight"
                new = f"mlp.experts.{dst}.{proj}.weight"
                if proj == "down_proj":
                    a[old], b[new] = w.T, rotation.T @ w[neurons].T
                else:
                    a[old], b[new] = w, ((w * gain) @ rotation)[neurons]
        with tempfile.TemporaryDirectory() as tmp:
            banks = []
            for label, weights, basis in (("a", a, np.eye(8)), ("b", b, rotation.T)):
                path = Path(tmp) / label
                path.mkdir()
                (path / "config.json").write_text(json.dumps(dict(num_experts=4, n_group=2)))
                save_file({"model.layers.1." + k: np.ascontiguousarray(v, dtype=np.float32)
                           for k, v in weights.items()}, str(path / "model.safetensors"))
                banks.append(layer_features(path, 1, basis, sketch))
            for i in (0, 1):
                cost = cdist(banks[1][i], banks[0][i])
                np.testing.assert_array_equal(group_assignment(-cost, 2), p)
                np.testing.assert_allclose(banks[1][i], banks[0][i][p], rtol=2e-5, atol=2e-5)


if __name__ == "__main__":
    unittest.main()
