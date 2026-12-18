"""The pure planning and guard functions of the every-export check (`coverage.py`), standard library only.

Run on any machine, the Mac included: `/usr/bin/python3 -B -m unittest discover -s tests -p 'test_coverage.py'`
from the leaf folder. These tests read no export and import no numpy or torch.
"""
import sys
import unittest
from pathlib import Path

LEAF = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LEAF))

import coverage  # noqa: E402


class LayerIndices(unittest.TestCase):
    def test_full_is_every_layer(self):
        self.assertEqual(coverage.layer_indices("full", 6), [0, 1, 2, 3, 4, 5])
        self.assertEqual(coverage.layer_indices("full", 24), list(range(24)))

    def test_sampled_is_first_middle_last(self):
        self.assertEqual(coverage.layer_indices("sampled", 6), [0, 3, 5])
        self.assertEqual(coverage.layer_indices("sampled", 12), [0, 6, 11])
        self.assertEqual(coverage.layer_indices("sampled", 24), [0, 12, 23])

    def test_sampled_of_one_layer_is_that_layer(self):
        self.assertEqual(coverage.layer_indices("sampled", 1), [0])

    def test_unknown_scope_raises(self):
        with self.assertRaises(ValueError):
            coverage.layer_indices("half", 6)


class Routes(unittest.TestCase):
    def test_decode_only_at_one_token(self):
        self.assertEqual(coverage.routes(1), ("decode",))

    def test_two_routes_above_one_token(self):
        for n in (2, 7, 8, 97, 128):
            self.assertEqual(coverage.routes(n), ("baseline", "dual"))


class Layout(unittest.TestCase):
    def test_good_layout_returns_the_layer_count(self):
        for model, count in coverage.LAYERS.items():
            names = [f"layer{i}" for i in range(count)]
            self.assertEqual(coverage.check_layout(names, model), count)

    def test_missing_layer_fails(self):
        with self.assertRaises(ValueError):
            coverage.check_layout([f"layer{i}" for i in range(11)], "pythia160m")

    def test_extra_layer_fails(self):
        with self.assertRaises(ValueError):
            coverage.check_layout([f"layer{i}" for i in range(13)], "pythia160m")

    def test_out_of_order_fails(self):
        with self.assertRaises(ValueError):
            coverage.check_layout(["layer1", "layer0"], "pythia70m")

    def test_unknown_model_fails(self):
        with self.assertRaises(ValueError):
            coverage.check_layout([], "pythia1b")


class Plan(unittest.TestCase):
    def test_full_plan_of_the_declared_defaults(self):
        # 6 exports per model, 2 routes per batch size above one token, 1 at one token.
        routes_per_layer = sum(len(coverage.routes(n)) for n in coverage.N_VALUES)
        expected = sum(len(coverage.DENSITIES) * coverage.LAYERS[m] * routes_per_layer
                       for m in coverage.MODELS)
        self.assertEqual(coverage.plan_rows(coverage.MODELS, coverage.DENSITIES, "full",
                                            coverage.N_VALUES), expected)
        self.assertEqual(expected, 6 * (6 + 12 + 24) * (1 + 2 * 4))

    def test_sampled_plan_is_smaller(self):
        full = coverage.plan_rows(coverage.MODELS, coverage.DENSITIES, "full", coverage.N_VALUES)
        sampled = coverage.plan_rows(coverage.MODELS, coverage.DENSITIES, "sampled",
                                     coverage.N_VALUES)
        self.assertLess(sampled, full)
        self.assertEqual(sampled, 6 * (3 + 3 + 3) * (1 + 2 * 4))


class Scope(unittest.TestCase):
    def test_defaults_are_full(self):
        self.assertEqual(coverage.scope_of(coverage.MODELS, coverage.DENSITIES, None,
                                           coverage.N_VALUES), "full")

    def test_each_narrowing_is_a_subset(self):
        self.assertEqual(coverage.scope_of(("pythia70m",), coverage.DENSITIES, None,
                                           coverage.N_VALUES), "subset")
        self.assertEqual(coverage.scope_of(coverage.MODELS, (10,), None,
                                           coverage.N_VALUES), "subset")
        self.assertEqual(coverage.scope_of(coverage.MODELS, coverage.DENSITIES, [0],
                                           coverage.N_VALUES), "subset")
        self.assertEqual(coverage.scope_of(coverage.MODELS, coverage.DENSITIES, None, (1, 8)),
                         "subset")


class Guard(unittest.TestCase):
    CPUINFO = "processor\t: 0\nflags\t\t: fpu vme de pse tsc msr avx avx2 fma sse4_2\n"

    def test_a_x86_linux_passes(self):
        self.assertEqual(coverage.guard_problems("Linux", "x86_64", self.CPUINFO,
                                                 "/srv/envs/ML",
                                                 "/srv/envs"), [])

    def test_the_mac_is_refused(self):
        problems = coverage.guard_problems("Darwin", "arm64", "", "/opt/homebrew", "/srv/envs")
        # not Linux, not x86_64, no avx2, no fma, interpreter outside the envs root
        self.assertEqual(len(problems), 5)
        joined = " ".join(problems)
        self.assertIn("Linux", joined)
        self.assertIn("x86_64", joined)

    def test_a_missing_flag_is_refused(self):
        problems = coverage.guard_problems("Linux", "x86_64", "flags : avx2 sse4_2",
                                           "/srv/envs/ML", "/srv/envs")
        self.assertEqual(len(problems), 1)
        self.assertIn("fma", problems[0])

    def test_a_foreign_interpreter_is_refused(self):
        problems = coverage.guard_problems("Linux", "x86_64", self.CPUINFO,
                                           "/srv/venv_other", "/srv/envs")
        self.assertEqual(len(problems), 1)
        self.assertIn("venv_other", problems[0])

    def test_no_envs_root_is_not_checked(self):
        self.assertEqual(coverage.guard_problems("Linux", "x86_64", self.CPUINFO, "/anywhere"), [])

    def test_the_envs_root_tolerates_a_trailing_slash(self):
        self.assertEqual(coverage.guard_problems("Linux", "x86_64", self.CPUINFO,
                                                 "/srv/envs/ML",
                                                 "/srv/envs/"), [])


if __name__ == "__main__":
    unittest.main()
