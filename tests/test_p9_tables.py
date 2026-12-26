import json
import tempfile
import unittest
from pathlib import Path

import torch

from extended.controls import RANDOM_CONTROLS, modify, random_seed
from extended.score import _mean_random_values, _random_control_names


ROOT = Path(__file__).resolve().parents[1]


class P9ConfigurationTest(unittest.TestCase):
    def test_table6_and_table18_preset_matches_locked_p9(self):
        chair = json.loads(
            (ROOT / "configs/llava_chair_p9.json").read_text(encoding="utf8")
        )["chair"]
        self.assertEqual(chair["layers"], [26, 31])
        self.assertEqual(chair["threshold"], 0.62)
        self.assertEqual(chair["ratio"], 0.49)
        self.assertEqual(chair["ot_tau"], 0.5)
        self.assertEqual(chair["enhance"], 1.36)
        self.assertEqual(chair["suppress"], 0.88)
        self.assertEqual(chair["prefill"], "bidirectional")
        self.assertTrue(chair["include_last"])
        self.assertEqual(chair["batch"], 24)
        self.assertEqual(chair["max_tokens"], 64)

    def test_random_control_names_keep_seed_42_default(self):
        self.assertEqual(RANDOM_CONTROLS, tuple(f"random_{seed}" for seed in range(42, 47)))
        self.assertEqual(random_seed("random"), 42)
        self.assertEqual(random_seed("random_42"), 42)
        self.assertEqual(random_seed("random_46"), 46)
        with self.assertRaises(ValueError):
            random_seed("random_41")

    def test_random_42_matches_historical_random_and_other_seeds_are_deterministic(self):
        generator = torch.Generator(device="cpu").manual_seed(618)
        z = torch.randn(104, 5, generator=generator)
        views = torch.randn(12, 3, 5, generator=generator)
        info = {
            "tau": 0.5,
            "distances": [0.4] * 12,
            "kept": [0, 2, 5],
        }
        random, random_info = modify(z, views, info, "chair/val2014/example.jpg", "random")
        seed42, seed42_info = modify(
            z, views, info, "chair/val2014/example.jpg", "random_42"
        )
        seed43_a, seed43_info_a = modify(
            z, views, info, "chair/val2014/example.jpg", "random_43"
        )
        seed43_b, seed43_info_b = modify(
            z, views, info, "chair/val2014/example.jpg", "random_43"
        )
        self.assertTrue(torch.equal(random, seed42))
        self.assertEqual(random_info["patch"]["used"], seed42_info["patch"]["used"])
        self.assertEqual(seed43_info_a["patch"]["used"], seed43_info_b["patch"]["used"])
        self.assertEqual(seed43_info_a["patch"]["control"], "random_43")
        self.assertTrue(torch.equal(seed43_a, seed43_b))

    def test_score_discovers_all_fixed_seeds_and_reports_column_means(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for seed in range(42, 47):
                folder = root / f"random_{seed}"
                folder.mkdir()
                (folder / "chair_air.jsonl").write_text("{}\n", encoding="utf8")
            self.assertEqual(
                _random_control_names(root),
                [f"random_{seed}" for seed in range(42, 47)],
            )
        self.assertEqual(
            _mean_random_values(
                {"random_42": [1.0, 2.0], "random_43": [3.0, 4.0]}
            ),
            [2.0, 3.0],
        )


if __name__ == "__main__":
    unittest.main()
