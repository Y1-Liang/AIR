import ast
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import air_utils


class AirSelectionTest(unittest.TestCase):
    @staticmethod
    def _original_tokens():
        """Return more than TOP_Q deterministic tokens for selector tests."""
        generator = torch.Generator(device="cpu").manual_seed(1234)
        return torch.randn(104, 5, generator=generator)

    @staticmethod
    def _views():
        generator = torch.Generator(device="cpu").manual_seed(5678)
        return torch.randn(12, 3, 5, generator=generator)

    def test_filter_tokens_selects_exact_farthest_tokens(self):
        # The vectors sum to zero, so their distances from the prototype are
        # their norms.  The six norms are distinct, making the top-k order
        # unambiguous.
        tokens = torch.tensor(
            [
                [10.0, 0.0],
                [0.0, 3.0],
                [-4.0, 0.0],
                [0.0, -2.0],
                [-1.0, -1.0],
                [-5.0, 0.0],
            ]
        )

        selected = air_utils.filter_tokens(tokens, q=3)

        expected = tokens[[0, 5, 2]]
        self.assertTrue(torch.equal(selected, expected))

    def test_transport_cost_returns_ordered_finite_crop_costs(self):
        reduced = torch.tensor([[1.0, 0.0, 0.2], [0.1, 1.0, 0.3], [-0.6, 0.2, 1.0]])
        views = torch.tensor(
            [
                [[1.0, 0.0, 0.2], [0.1, 1.0, 0.3], [-0.6, 0.2, 1.0]],
                [[-0.9, 0.1, 0.1], [0.3, -0.8, 0.2], [0.2, 0.4, -0.7]],
                [[1.0, 0.1, 0.1], [0.3, 1.0, -0.2], [-0.5, 0.2, 0.9]],
            ]
        )

        costs = air_utils.transport_cost(reduced, views)

        self.assertEqual(costs.shape, (3,))
        self.assertEqual(costs.device.type, "cpu")
        self.assertTrue(torch.isfinite(costs).all())
        self.assertTrue(torch.all(costs >= 0))
        # The identical crop should be cheapest; the anti-aligned crop should
        # be more expensive than the partially aligned crop.
        self.assertLess(float(costs[0]), float(costs[2]))
        self.assertLess(float(costs[2]), float(costs[1]))

    def test_select_patches_keeps_multiple_crops_at_threshold_boundary(self):
        original = self._original_tokens()
        views = self._views()
        costs = torch.tensor(
            [
                air_utils.TAU,
                air_utils.TAU + 0.001,
                air_utils.TAU - 0.001,
                air_utils.TAU + 0.010,
                air_utils.TAU,
                air_utils.TAU + 0.100,
                air_utils.TAU + 1.000,
                air_utils.TAU - 0.020,
                air_utils.TAU + 0.010,
                air_utils.TAU + 0.020,
                air_utils.TAU + 0.030,
                air_utils.TAU - 0.030,
            ]
        )

        with patch.object(air_utils, "transport_cost", return_value=costs) as cost_fn:
            fused, info = air_utils.select_patches(original, views)

        keep = [0, 2, 4, 7, 11]
        reduced = air_utils.filter_tokens(original)
        expected = torch.cat((reduced, views[keep].flatten(0, 1)), dim=0)
        self.assertEqual(info["kept"], keep)
        self.assertEqual(len(info["distances"]), 12)
        self.assertTrue(torch.equal(fused, expected))
        self.assertEqual(fused.shape, (air_utils.TOP_Q + len(keep) * 3, 5))
        cost_fn.assert_called_once()
        passed_reduced, passed_views = cost_fn.call_args.args
        self.assertTrue(torch.equal(passed_reduced, reduced))
        self.assertTrue(torch.equal(passed_views, views))

    def test_select_patches_keeps_no_crops_when_all_costs_exceed_threshold(self):
        original = self._original_tokens()
        views = self._views()
        costs = torch.full((12,), air_utils.TAU + 0.001)

        with patch.object(air_utils, "transport_cost", return_value=costs):
            fused, info = air_utils.select_patches(original, views)

        reduced = air_utils.filter_tokens(original)
        self.assertEqual(info["kept"], [])
        self.assertEqual(len(info["distances"]), 12)
        self.assertTrue(torch.equal(fused, reduced))
        self.assertEqual(fused.shape, reduced.shape)

    @staticmethod
    def _module_tree(relative_path):
        root = Path(__file__).resolve().parents[1]
        return ast.parse((root / relative_path).read_text(encoding="utf-8"))

    @staticmethod
    def _called_name(call):
        if isinstance(call.func, ast.Name):
            return call.func.id
        if isinstance(call.func, ast.Attribute):
            return call.func.attr
        return None

    @staticmethod
    def _imported_names(tree, module):
        names = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == module:
                names.update(alias.name for alias in node.names)
        return names

    def test_generate_uses_shared_grid_selector_call_path(self):
        tree = self._module_tree("generate.py")
        self.assertTrue(
            {"GRID", "SELECTOR", "process_images_patches", "select_patches"}
            <= self._imported_names(tree, "air_utils")
        )

        calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
        process_calls = [
            node
            for node in calls
            if self._called_name(node) == "process_images_patches"
        ]
        selector_calls = [
            node for node in calls if self._called_name(node) == "select_patches"
        ]
        self.assertTrue(process_calls)
        self.assertTrue(selector_calls)
        self.assertTrue(
            any(
                len(node.args) >= 3
                and isinstance(node.args[2], ast.Call)
                and self._called_name(node.args[2]) == "SimpleNamespace"
                and any(
                    isinstance(keyword.value, ast.Name)
                    and keyword.arg == "patch_grid"
                    and keyword.value.id == "GRID"
                    for keyword in node.args[2].keywords
                )
                for node in process_calls
            )
        )
        self.assertTrue(
            any(
                len(node.args) == 2
                and isinstance(node.args[0], ast.Name)
                and node.args[0].id == "z"
                and isinstance(node.args[1], ast.Name)
                and node.args[1].id == "views"
                and any(
                    isinstance(stmt, ast.Assign)
                    and isinstance(stmt.targets[0], ast.Name)
                    and stmt.targets[0].id == "views"
                    and isinstance(stmt.value, ast.Call)
                    and self._called_name(stmt.value) == "enc"
                    for stmt in ast.walk(tree)
                )
                for node in selector_calls
            )
        )

    def test_backend_uses_grid_split_and_shared_selector_call_path(self):
        tree = self._module_tree("additional/backend.py")
        self.assertTrue(
            {"GRID", "select_patches"} <= self._imported_names(tree, "air_utils")
        )

        split_functions = [
            node
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == "split"
        ]
        self.assertEqual(len(split_functions), 1)
        split_assignments = [
            node
            for node in ast.walk(split_functions[0])
            if isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Name)
            and node.value.id == "GRID"
        ]
        self.assertTrue(split_assignments)

        selector_calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and self._called_name(node) == "select_patches"
        ]
        self.assertTrue(
            any(
                len(node.args) == 2
                and isinstance(node.args[0], ast.Subscript)
                and isinstance(node.args[0].value, ast.Attribute)
                and isinstance(node.args[0].value.value, ast.Name)
                and node.args[0].value.value.id == "self"
                and node.args[0].value.attr == "original"
                and isinstance(node.args[1], ast.Name)
                and node.args[1].id == "views"
                for node in selector_calls
            )
        )


if __name__ == "__main__":
    unittest.main()
