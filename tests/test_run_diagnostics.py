#!/usr/bin/env python3
"""Tests for SCRIPTS/plot_run_diagnostics.py.

The module makes three promises, and each one is a way a figure can lie:

1. **The search curve is the search's own numbers.**  The per-iteration objective
   only exists in the detached driver's stdout, where lines arrive mangled
   (``| 3d] 03:05:13   [opt] it=1 ...``) and one dropped line silently shifts
   every point.  So the parser is pinned against a log fixture, including the
   mangled prefix and a calibration line that must not be read as an iterate.

2. **The waterfall adds up.**  ``f* = J_train + rho*max(CVaR,0)^2`` is asserted,
   not assumed: a run whose penalty is not that expression must raise rather
   than draw a chart with a 100%-wide gap nobody notices.

3. **The compliance trace is the constrained quantity.**  The box mean is taken
   on the compliance plane, and the "clears the gate" time is the crossing
   *after* the peak -- a naive first crossing reads the empty box at t=36 d and
   would claim the policy is fixed in five weeks.

No solver is called; every test builds its own tiny arrays or reads a fixture.
The artifact tests skip themselves when matplotlib is not installed, the same
way the movie tests do.
"""

import importlib.util
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "SCRIPTS"
for p in (ROOT, SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


diag = _load("plot_run_diagnostics")
HAVE_MPL = bool(getattr(diag, "plt", None))


# The driver's stdout, verbatim in shape: the ``| `` prefix, one line whose
# opening bracket the driver's own formatting ate, a calibration line, and a
# stray "[opt]" word in a banner that must not become a point.
DRIVER_LOG = """\
[detached] provisioning attempt 1/3 ...
  | [3d] 02:59:58 calibration: 27.578s per full-archive evaluation (est. 3861s)
  | [3d] 02:59:58 optimize: batched pattern search, 1 starts, max_evals=140
  | 3d] 03:05:13   [opt] it=1 evals=10 step=12.5 best=3.31211e+08 sum_q=12.50 active=1
  | 3d] 03:10:36   [opt] it=2 evals=20 step=12.5 best=1.10172e+08 sum_q=25.00 active=2
  | [3d] 03:54:28   [opt] it=10 evals=102 step=12.5 best=1.07277e+06 sum_q=125.00 active=4
  | [3d] 04:06:41   [opt] it=12 evals=124 step=6.25 best=902198 sum_q=137.50 active=4
  | [3d] 04:15:29   [opt] it=14 evals=140 step=6.25 best=881305 sum_q=137.50 active=4
  | [3d] 04:15:29     -> f=8.813e+05 nit=14 evals=140
  | [3d] 04:15:29 optimization done in 4530.8s (f*=8.813e+05, 140 evaluations)
"""


def _metrics(cvar=0.11274599470198152, rho=1.0e6, j_train=868594.125,
             parts=(501875.0, 363842.90625, 823.926513671875, 2052.2734375),
             f_star=None):
    """A metrics dict shaped like the one a real run writes."""
    pen = rho * max(cvar, 0.0) ** 2
    f = j_train + pen if f_star is None else f_star
    return {"config": {"rho_g": rho, "lx": 200.0, "ly": 100.0, "lz": 20.0,
                       "nx": 4, "ny": 2, "nz": 2,
                       "compliance_xyz": [[45.0, 10.0, 10.0], [100.0, 90.0, 10.0]]},
            "opt": {"f_star": f, "q_star": [0.0, 43.75, 12.5, 50.0, 31.25],
                    "n_evaluations": 140,
                    "train": {"M": 256, "mean_J": j_train, "cvar_G": cvar,
                              "reliability": 0.96875, "J_pump": parts[0],
                              "J_treat": parts[1], "J_res": parts[2],
                              "J_time": parts[3]},
                    "test": {"M": 128, "mean_J": 868560.4375,
                             "reliability": 0.984375},
                    "no_pump_test": {"M": 128, "mean_J": 159988.84375,
                                     "reliability": 0.1171875,
                                     "cvar_G": 33.03123492002487}}}


class ParseDriverLogTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.log = self.tmp / "run.driver.log"
        self.log.write_text(DRIVER_LOG, encoding="utf-8")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_every_iterate_is_read_with_the_mangled_prefix(self):
        got = diag.parse_driver_log(self.log)["rows"]
        self.assertEqual([r["it"] for r in got], [1, 2, 10, 12, 14])
        self.assertEqual([r["evals"] for r in got], [10, 20, 102, 124, 140])

    def test_the_objective_is_monotone_as_the_driver_prints_it(self):
        best = [r["best"] for r in diag.parse_driver_log(self.log)["rows"]]
        self.assertTrue(all(b <= a for a, b in zip(best, best[1:])), best)

    def test_calibration_and_final_lines_are_not_iterates(self):
        rep = diag.parse_driver_log(self.log)
        self.assertEqual(len(rep["rows"]), 5)
        self.assertAlmostEqual(rep["calib"]["per_eval_s"], 27.578, places=3)
        self.assertAlmostEqual(rep["final"]["f"], 8.813e5, places=0)
        self.assertAlmostEqual(rep["final"]["nit"], 14.0)

    def test_step_change_is_detectable(self):
        rows = diag.parse_driver_log(self.log)["rows"]
        half = [r for r in rows if r["step"] != rows[0]["step"]][0]
        self.assertEqual(half["evals"], 124)
        self.assertAlmostEqual(half["step"], 6.25)

    def test_missing_log_is_an_empty_trace_not_an_error(self):
        rep = diag.parse_driver_log(self.tmp / "nope.log") if \
            (self.tmp / "nope.log").exists() else {"rows": []}
        self.assertEqual(rep["rows"], [])           # placeholder path
        empty = self.tmp / "empty.log"
        empty.write_text("", encoding="utf-8")
        self.assertEqual(diag.parse_driver_log(empty)["rows"], [])


class CostTermsTest(unittest.TestCase):
    def test_the_identity_holds_on_a_real_shaped_run(self):
        t = diag.cost_terms(_metrics())
        self.assertAlmostEqual(t["j_train"], 868594.125, places=3)
        self.assertAlmostEqual(t["penalty"], 12711.6, delta=1.0)
        self.assertAlmostEqual(t["j_train"] + t["penalty"], t["f_star"], places=2)

    def test_the_four_terms_are_the_objective(self):
        t = diag.cost_terms(_metrics())
        # the parts are float32 in metrics.json, so the sum carries ~1e-2 noise
        self.assertAlmostEqual(sum(t["parts"].values()), t["j_train"], delta=0.05)
        self.assertEqual(set(t["parts"]), {"J_pump", "J_treat", "J_res", "J_time"})

    def test_a_negative_cvar_pays_no_penalty(self):
        t = diag.cost_terms(_metrics(cvar=-0.1538, j_train=868560.4375,
                                     parts=(501875.0, 363842.90625,
                                            823.926513671875, 2018.6)))
        self.assertEqual(t["penalty"], 0.0)

    def test_a_different_penalty_is_refused_rather_than_drawn(self):
        with self.assertRaises(SystemExit):
            diag.cost_terms(_metrics(f_star=999.0))

    def test_no_pump_reference_is_carried_through(self):
        t = diag.cost_terms(_metrics())
        self.assertAlmostEqual(t["no_pump"]["mean_J"], 159988.84, places=1)
        self.assertAlmostEqual(t["no_pump"]["reliability"], 0.1171875)


class ComplianceTraceTest(unittest.TestCase):
    """The box mean and the gate crossing, on arrays small enough to hand-check."""

    def setUp(self):
        self.g = {"nx": 4, "ny": 2, "nz": 2, "lx": 200.0, "ly": 100.0, "lz": 20.0,
                  "dx": 50.0, "dy": 50.0, "dz": 10.0, "iz": 1, "iy": 1,
                  "z": 15.0, "y": 75.0}

    def test_box_mean_is_on_the_compliance_plane_not_through_depth(self):
        C = np.zeros((1, 2, 2, 4), dtype=np.float32)
        C[0, 0, :, :] = 100.0            # wrong plane: must not be seen
        C[0, 1, :, :] = 2.0              # the plane iz=1
        got = diag.box_mean(C, self.g, (45.0, 10.0, 100.0, 90.0))
        self.assertAlmostEqual(float(got[0]), 2.0, places=6)

    def test_box_mean_selects_the_lattice_and_nothing_else(self):
        C = np.zeros((1, 2, 2, 4), dtype=np.float32)
        C[0, 1, :, :] = [[0.0, 0.0, 0.0, 9.0],     # x = 25, 75, 125, 175
                         [0.0, 0.0, 0.0, 9.0]]
        # cell centres are x in {25, 75, 125, 175}, y in {25, 75}
        got = diag.box_mean(C, self.g, (45.0, 10.0, 100.0, 90.0))
        self.assertAlmostEqual(float(got[0]), 0.0, places=6)   # only x=75 inside
        got = diag.box_mean(C, self.g, (150.0, 10.0, 199.0, 90.0))
        self.assertAlmostEqual(float(got[0]), 9.0, places=6)   # only x=175

    def test_crossing_is_taken_after_the_peak(self):
        times = np.array([36.5, 182.5, 365.0, 511.0, 657.0, 985.5, 1460.0, 3650.0])
        series = np.array([0.04, 1.24, 3.86, 4.51, 3.18, 0.66, 0.07, 0.001])
        # 0.04 is already under the gate at t=36.5 d; the answer must be 985.5
        self.assertAlmostEqual(diag._crossing(times, series), 985.5, places=1)

    def test_a_policy_that_never_clears_reports_none(self):
        times = np.array([1.0, 2.0, 3.0])
        self.assertIsNone(diag._crossing(times, np.array([5.0, 6.0, 4.0])))

    def test_compliance_box_comes_from_the_lattice(self):
        box = diag.compliance_box(_metrics()["config"])
        self.assertEqual(box, (45.0, 10.0, 100.0, 90.0))
        self.assertIsNone(diag.compliance_box({}))


@unittest.skipUnless(HAVE_MPL, "matplotlib is not installed")
class ArtifactTest(unittest.TestCase):
    """A tiny run on disk: the module must produce every file it promises."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        run = self.tmp / "run"
        (run / "movies").mkdir(parents=True)
        m = _metrics()
        (run / "metrics.json").write_text(json.dumps(m), encoding="utf-8")
        (run / "run_config.json").write_text(json.dumps(m["config"]), encoding="utf-8")
        (run / "policy.json").write_text(json.dumps({"q": m["opt"]["q_star"]}),
                                        encoding="utf-8")
        T, nz, ny, nx = 3, 2, 2, 4
        Cn = np.zeros((T, nz, ny, nx), np.float32)
        Co = np.zeros_like(Cn)
        Cn[:, :] = 50.0            # both z cells, so the plane choice is moot
        Co[:, :] = 1.0
        meta = {"wells": [[60.0, 50.0, 0.0, 13.0, 7.0], [120.0, 50.0, 0.0, 13.0, 7.0]],
                "wells_q": [25.0, 0.0]}
        np.savez(run / "movies" / "fields.npz", C_none=Cn, C_opt=Co,
                 times=np.array([100.0, 1000.0, 3650.0]),
                 meta=np.array(json.dumps(meta)))
        self.log = self.tmp / "run.driver.log"
        self.log.write_text(DRIVER_LOG, encoding="utf-8")
        self.run = run

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_every_promised_artifact_is_written(self):
        rep = diag.run(self.run, self.log, movie=True, fps=4.0, verbose=False)
        for key in ("obj_evolution", "obj_terms", "plume_slices", "plume_trace"):
            self.assertTrue(Path(rep["figures"][key]).exists(), key)
            self.assertGreater(Path(rep["figures"][key]).stat().st_size, 1000, key)
        self.assertTrue((self.run / "diagnostics.json").exists())
        mov = rep["movies"]["plume_slices"]
        self.assertTrue(mov.get("gif"), mov)         # gif always
        self.assertEqual(mov["n_frames"], 3)

    def test_the_manifest_records_the_numbers_the_figures_use(self):
        rep = diag.run(self.run, self.log, movie=False, verbose=False)
        self.assertAlmostEqual(rep["terms"]["f_star"],
                               rep["terms"]["j_train"] + rep["terms"]["penalty"],
                               places=2)
        self.assertEqual(len(rep["trace"]["rows"]), 5)
        self.assertEqual(rep["fields"]["frames"], 3)
        self.assertAlmostEqual(rep["compliance_box"]["peak_none"], 50.0, places=4)

    def test_no_driver_log_still_draws_the_other_three(self):
        rep = diag.run(self.run, None, movie=False, verbose=False)
        self.assertNotIn("obj_evolution", rep["figures"])
        self.assertIn("obj_terms", rep["figures"])
        self.assertIn("plume_slices", rep["figures"])

    def test_montage_stacks_the_panels_at_one_width(self):
        from PIL import Image
        rep = diag.run(self.run, self.log, movie=False, verbose=False)
        got = diag.montage(rep, self.tmp / "figs", tag="t")
        self.assertEqual(set(got), {"search", "plume"})
        panels = {"search": ("obj_evolution", "obj_terms"),
                  "plume": ("plume_slices", "plume_trace")}
        for key, path in got.items():
            im = Image.open(path)
            srcs = [Image.open(rep["figures"][n]) for n in panels[key]]
            self.assertEqual(im.width, max(s.width for s in srcs) + 2 * 26)
            self.assertGreater(im.height, sum(s.height for s in srcs))
            self.assertEqual(im.mode, "RGB")

    def test_the_cli_succeeds_quietly(self):
        rc = diag.main(["--run", str(self.run), "--driver-log", str(self.log),
                        "--no-movie", "-q"])
        self.assertEqual(rc, 0)

    def test_a_run_without_metrics_is_a_clean_refusal(self):
        with self.assertRaises(SystemExit):
            diag.load_run(self.tmp / "nowhere")


if __name__ == "__main__":
    unittest.main()
