"""
CPU unit tests of the allocation-study tooling (no data, no GPU):  python -m unittest tests.test_alloc -v
"""

import os
import json
import time
import shutil
import tempfile
import unittest
import threading

import numpy as np

from alloc.spec import load_spec, costs as compute_costs, matrix_jobs, job_command, grad_accum, final_jobs
from alloc import budget as B
from alloc.journal import Journal, JournalError, take_lease
from alloc.plan import init_journal
from alloc.sft_mixture import steps_executed, effective_schedule
from alloc import persist as P
from alloc import analyze as A


class TestPlan(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = load_spec()
        cls.c = compute_costs(cls.spec)

    def test_q_and_F(self):
        self.assertEqual(self.c.F, 773_851_824)
        self.assertEqual(self.c.tokens_per_step, 524_288)
        self.assertAlmostEqual(self.c.q / 4.0572e14, 1.0, places=4)

    def test_matrix_and_lineages(self):
        jobs = matrix_jobs(self.spec)
        self.assertEqual(sum(j.steps for j in jobs.values()), 4595)
        rows = {r["cell"]: r for r in B.lineage_table(self.spec, self.c)}
        self.assertEqual({k: v["lineage_steps"] for k, v in rows.items()}, {"A": 1830, "B": 2085, "C": 2085, "D": 2340})
        eq = B.equality_check(list(rows.values()))
        self.assertTrue(eq["equal_up_to_fp"])
        self.assertEqual(eq["increment_B_minus_A"], eq["increment_C_minus_A"])
        self.assertAlmostEqual(eq["increment_B_minus_A"] / self.c.q, 255, places=6)
        for r in rows.values():
            self.assertLess(r["C_total"], 3e18)

    def test_exploration_and_final_pools(self):
        planned = B.planned_exploration_flops(self.spec, self.c)
        self.assertAlmostEqual(planned / self.c.q, 4595, places=6)
        self.assertLess(planned + self.c.steps_flops(self.spec["retry_pool_steps"]) + self.spec["probe_allowance_flops"],
                        self.spec["exploration_cap_flops"])
        fin = B.final_lineage_flops(self.spec, self.c)
        self.assertLess(fin, 3e18)
        self.assertGreater(fin, 0.998 * 3e18)  # uses the whole budget
        for S in self.spec["final"]["sft_candidates"]:
            B.check_final_lineage(self.spec, self.c, self.spec["final"]["lineage_steps"] - S, S)
        with self.assertRaises(B.BudgetRefusal):
            B.check_final_lineage(self.spec, self.c, 7395, 0)  # 7395 q > 3e18
        self.assertGreater(fin / self.c.steps_flops(2520 + 85), 2.8)  # 2.8x the baseline's compute

    def test_final_base_uses_overrides(self):
        topo = {"nproc": 1, "device_batch_size": 16, "device_type": "cuda"}
        jobs = final_jobs(self.spec, {"base_steps": 7040, "sft_steps": 340})
        base = job_command(self.spec, jobs["final_base"], topo)
        self.assertIn("--save-every=200", base)
        self.assertIn("--num-iterations=7040", base)
        sft = job_command(self.spec, jobs["final_sft"], topo)
        self.assertIn("--model-tag=final_b7040", sft)
        self.assertIn("--num-iterations=340", sft)

    def test_commands_explicit(self):
        topo = {"nproc": 1, "device_batch_size": 16, "device_type": "cuda"}
        self.assertEqual(grad_accum(self.spec, topo), 32)
        jobs = matrix_jobs(self.spec)
        base = " ".join(job_command(self.spec, jobs["base_b2000"], topo))
        for flag in ("--depth=12", "--head-dim=128", "--max-seq-len=1024", "--window-pattern=L", "--batch-size=512",
                     "--num-iterations=2000", "--model-tag=alloc_b2000", "--device-batch-size=16"):
            self.assertIn(flag, base)
        sft = " ".join(job_command(self.spec, jobs["sft_C"], topo))
        for flag in ("--model-tag=alloc_b1745", "--model-step=1745", "--output-tag=alloc_C_b1745_s340", "--num-iterations=340",
                     "--load-optimizer=1", "--batch-size=512", "--max-seq-len=1024", "--mixture=gsm8k:40,mbpp:80,tinygsm:10,smoltalk:10"):
            self.assertIn(flag, sft)
        resumed = job_command(self.spec, jobs["base_b1745"], topo, resume_from_step=1700)
        self.assertIn("--resume-from-step=1700", resumed)

    def test_sft_mixture_keeps_baseline_ratios(self):
        parts = dict(p.split(":") for p in self.spec["sft_mixture"].split(","))
        self.assertEqual(parts["gsm8k"], "40")
        r = [float(parts[k]) for k in ("gsm8k", "mbpp", "tinygsm", "smoltalk")]
        self.assertEqual([x / r[2] for x in r], [4, 8, 1, 1])


class TestSFTStopping(unittest.TestCase):
    def test_prefetch_off_by_one(self):
        for N in (85, 340):
            for G in (2, 4, 16, 32):
                self.assertEqual(steps_executed(N, G, None), N)
            self.assertEqual(steps_executed(N, 1, None), N - 1)

    def test_exhaustion(self):
        G = 16
        self.assertEqual(steps_executed(340, G, 339 * G + 2), 340)  # just long enough
        self.assertEqual(steps_executed(340, G, 339 * G + 1), 339)  # one micro-batch short

    def test_schedule_last_step_zero_lr(self):
        lrm = effective_schedule(85, 16, 0.0, 0.5, 0.0)
        self.assertEqual(len(lrm), 85)
        self.assertEqual(lrm[0], 1.0)
        self.assertEqual(lrm[-1], 0.0)
        self.assertEqual(sum(1 for x in lrm if x == 0.0), 1)


class TestJournalAndGuard(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.spec = load_spec()
        self.c = compute_costs(self.spec)
        self.j = Journal(self.tmp)
        init_journal(self.j, self.spec, self.c)

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def _attempt(self, job, charged, status="completed", start=0):
        with self.j.transaction() as d:
            d["jobs"][job]["attempts"].append({"attempt_id": f"{job}-{len(d['jobs'][job]['attempts'])}", "charged_steps": charged,
                                               "status": status, "start_step": start, "reserved_steps": charged})
            d["jobs"][job]["state"] = "completed" if status == "completed" else "interrupted"

    def test_initial_commitment_equals_plan(self):
        s = B.summary(self.spec, self.c, self.j.read())
        self.assertAlmostEqual(s["committed"], B.planned_exploration_flops(self.spec, self.c))
        self.assertLess(s["committed"], self.spec["exploration_cap_flops"])
        self.assertAlmostEqual(s["overrun_over_plan"], 0.0, delta=1)

    def test_first_launch_ok_retry_needs_flag(self):
        d = self.j.read()
        B.check_launch(self.spec, self.c, d, "base_b1745", 1745)
        # an interrupted attempt that did 1000 steps, checkpoint persisted at 900
        self._attempt("base_b1745", 1001, status="interrupted")
        with self.j.transaction() as d:
            d["jobs"]["base_b1745"]["persisted_step"] = 900
        d = self.j.read()
        with self.assertRaises(B.BudgetRefusal):
            B.check_launch(self.spec, self.c, d, "base_b1745", 845)
        after = B.check_launch(self.spec, self.c, d, "base_b1745", 845, allow_retry=True)
        self.assertAlmostEqual(after["overrun_over_plan"] / self.c.q, 101, places=6)
        # other planned jobs are still launchable without the flag (they add nothing beyond the plan)
        B.check_launch(self.spec, self.c, d, "base_b2000", 2000)

    def test_retry_pool_and_cap(self):
        self._attempt("sft_C", 340, status="interrupted")  # a full wasted SFT branch
        self._attempt("sft_D", 340, status="interrupted")
        d = self.j.read()
        with self.assertRaises(B.BudgetRefusal):  # 680 q of waste > 400 q pool
            B.check_launch(self.spec, self.c, d, "sft_D", 340, allow_retry=True)

    def test_external_spend_cannot_cross_cap(self):
        with self.j.transaction() as d:
            d["external"].append({"flops": 0.7e18, "note": "test"})  # 1.86e18 + 0.7e18 > exploration cap 2.5e18
        d = self.j.read()
        with self.assertRaises(B.BudgetRefusal):
            B.check_launch(self.spec, self.c, d, "base_b1745", 1745)

    def test_final_jobs_guard(self):
        with self.j.transaction() as d:
            for jid, job in final_jobs(self.spec, {"base_steps": 7040, "sft_steps": 340}).items():
                d["jobs"][jid] = {"kind": job.kind, "steps": job.steps, "tag": job.tag, "final": True, "state": "planned",
                                  "persisted_step": 0, "attempts": []}
        d = self.j.read()
        B.check_launch(self.spec, self.c, d, "final_base", 7040)  # lineage 7380 q < B; exploration cap irrelevant
        with self.j.transaction() as d:
            d["jobs"]["final_base"]["steps"] = 7100  # 7440 q > B
        with self.assertRaises(B.BudgetRefusal):
            B.check_launch(self.spec, self.c, self.j.read(), "final_base", 7100)
        # exploration spend never blocks the final run (it does not count toward B)
        with self.j.transaction() as d:
            d["jobs"]["final_base"]["steps"] = 7040
            d["external"].append({"flops": 2.4e18, "note": "lots of exploration"})
        B.check_launch(self.spec, self.c, self.j.read(), "final_base", 7040)

    def test_lease_blocks_second_launcher(self):
        with self.j.transaction() as d:
            take_lease(d, "holder-1", "base_b1745", 600)
        d = self.j.read()
        with self.assertRaises(JournalError):
            take_lease(d, "holder-2", "base_b2000", 600)

    def test_lost_update_detected(self):
        with self.assertRaises(JournalError):
            with self.j.transaction() as d:
                # a concurrent writer bumps the revision behind our back
                other = self.j.read()
                other["revision"] += 1
                self.j._write(other)
                d["external"].append({"flops": 1.0, "note": "x"})

    def test_atomic_files(self):
        with self.j.transaction() as d:
            d["external"].append({"flops": 1.0, "note": "x"})
        self.assertTrue(os.path.exists(self.j.prev_path))
        self.assertFalse([f for f in os.listdir(self.tmp) if ".tmp." in f])


class TestFinalRule(unittest.TestCase):
    def _summary(self, db, db_lo, bc, d, d255):
        mk = lambda e, lo=None: {"final": {"estimate": e, "ci95": [lo if lo is not None else e - 1, e + 1]}}
        return {"contrasts": [{"contrast": "D-B", **mk(db, db_lo)}, {"contrast": "B-C", **mk(bc)}],
                "ablations": {"all_scores": {"D": d, "D@255": d255}}}

    def test_rule(self):
        from alloc.final import apply_rule
        spec = load_spec()
        self.assertEqual(apply_rule(spec, self._summary(2.0, 0.5, -1.0, 12.0, 11.0))[0], 680)
        self.assertEqual(apply_rule(spec, self._summary(2.0, 0.5, +1.0, 12.0, 11.0))[0], 340)  # pretraining won B-C
        self.assertEqual(apply_rule(spec, self._summary(2.0, -0.5, -1.0, 12.0, 11.0))[0], 340)  # CI includes 0
        self.assertEqual(apply_rule(spec, self._summary(2.0, 0.5, -1.0, 12.0, 12.5))[0], 340)  # saturated at 340
        self.assertEqual(apply_rule(spec, self._summary(-0.3, -2.0, -1.0, 12.0, 11.0))[0], 85)
        self.assertEqual(apply_rule(spec, self._summary(0.0, -1.0, -1.0, 12.0, 11.0))[0], 85)


class TestPersist(unittest.TestCase):
    def test_prune_never_deletes_newer(self):
        d = tempfile.mkdtemp()
        for s in (100, 200, 300):
            for f in (f"model_{s:06d}.pt", f"meta_{s:06d}.json", f"optim_{s:06d}_rank0.pt"):
                open(os.path.join(d, f), "w").write("{}")
        P.prune(d, {200})  # a stale view that believes 200 is newest
        self.assertEqual(sorted(P.checkpoint_steps(d, 1)), [200, 300])
        shutil.rmtree(d)


class TestAnalysis(unittest.TestCase):
    def _records(self, rng, p):
        recs = {}
        sizes = {"math/arithmetic": 200, "math/gsm8k_easy": 147, "code/python_math": 200, "code/mbpp_easy": 91}
        for cell, probs in p.items():
            out = []
            for s, n in sizes.items():
                fam, sub = s.split("/")
                corr = rng.random(n) < probs[s]
                out += [{"id": f"{s}-{i}", "family": fam, "subset": sub, "correct": bool(c)} for i, c in enumerate(corr)]
            recs[cell] = out
        return recs

    def test_scores_match_official_aggregation_and_bootstrap(self):
        from tasks.eval_suite import aggregate_scores
        rng = np.random.default_rng(1)
        base = {"math/arithmetic": 0.05, "math/gsm8k_easy": 0.08, "code/python_math": 0.3, "code/mbpp_easy": 0.02}
        p = {c: {k: v + d for k, v in base.items()} for c, d in (("A", 0), ("B", 0.02), ("C", 0.08), ("D", 0.1))}
        recs = self._records(rng, p)
        cells = list("ABCD")
        mat = A.correctness_matrix(recs, cells)
        pts = A.point_scores(mat, cells)
        for c in cells:
            self.assertAlmostEqual(pts[c]["final"], 100 * aggregate_scores(recs[c])["final_score"], places=9)
        boot = A.bootstrap(mat, cells, 4000, 0)
        d = A.contrast_values(boot["final"], cells, ["C"], ["A"])
        self.assertGreater(np.percentile(d, 2.5), 0)  # +8 points on every subset is detectable
        # identical cells give a degenerate (zero-width) paired interval
        recs["E"] = recs["A"]
        mat2 = A.correctness_matrix(recs, ["A", "E"])
        b2 = A.bootstrap(mat2, ["A", "E"], 500, 0)
        self.assertEqual(float(np.abs(A.contrast_values(b2["final"], ["A", "E"], ["E"], ["A"])).max()), 0.0)

    def test_winner_tiebreak(self):
        scores = {"A": {"final": 10.0}, "B": {"final": 12.0}, "C": {"final": 12.0}, "D": {"final": 12.0}}
        flops = {"A": 1.0, "B": 2.085, "C": 2.085, "D": 2.34}
        valid = {c: {"valid": True} for c in scores}
        self.assertEqual(A.choose_winner(scores, flops, valid), "B")  # tie with C at equal FLOPs -> cell id
        valid["B"]["valid"] = False
        self.assertEqual(A.choose_winner(scores, flops, valid), "C")
        scores["D"]["final"] = 12.5
        self.assertEqual(A.choose_winner(scores, flops, valid), "D")


if __name__ == "__main__":
    unittest.main()
