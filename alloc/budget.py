"""
Budget arithmetic of the allocation study, as pure functions of (spec, costs, journal dict).

Limits enforced:
  (1) OFFICIAL (course rule, brief eq. 1): the inherited ledger of every candidate lineage -- each exploration cell and
      the final run -- is STRICTLY below B = 3e18. The final run is planned at final.lineage_steps x q = 2.9942e18;
      the 5% grading tolerance is never used.
  (2) EXPLORATION (practical, your GPU hours; brief FAQ: exploratory runs do not count toward B): all physical
      exploration training -- matrix jobs, probes, interrupted attempts, replayed steps, spend recorded by hand --
      stays below exploration_cap_flops. Work beyond the written plan (retries/replays) needs --allow-retry and must
      fit in the retry pool. All of it is reported (the brief asks for the total exploration compute).
  Final-run replays after a crash do not enter its ledger (only the steps of the submitted lineage do); they are
  recorded as physical spend and need --allow-retry too.

Units: one "step" of the d12 is q = F x 524,288 FLOPs (F = estimate_flops() of the configured d12).
Shared bases are counted once in physical spend and once in each descendant's official lineage.
"""

import copy
import math

from alloc.spec import matrix_jobs, cell_lineage_steps

FINAL_STATES = ("completed", "invalid", "incomplete")


def attempt_flops(job, costs):
    return sum(costs.steps_flops(a.get("charged_steps", 0)) for a in job.get("attempts", []))


def job_pending_steps(job):
    """Steps still required to finish a job (0 while an attempt is running: its reservation is already charged)."""
    if job["state"] in FINAL_STATES or job["state"] == "running":
        return 0
    if job["kind"] == "base":
        return int(job["steps"]) - int(job.get("persisted_step", 0))
    return int(job["steps"]) # SFT has no mid-stage resume: a restart reruns the whole schedule


def spent_breakdown(journal, costs):
    jobs = journal["jobs"]
    matrix = sum(attempt_flops(j, costs) for j in jobs.values() if not j.get("final"))
    final = sum(attempt_flops(j, costs) for j in jobs.values() if j.get("final"))
    probes = sum(float(p["flops"]) for p in journal.get("probes", []))
    external = sum(float(e["flops"]) for e in journal.get("external", []))
    exploration = matrix + probes + external
    return {"matrix": matrix, "probes": probes, "external": external, "exploration": exploration, "final": final,
            "total": exploration + final}


def planned_exploration_flops(spec, costs):
    return costs.steps_flops(sum(j.steps for j in matrix_jobs(spec).values()))


def final_lineage_flops(spec, costs):
    return costs.steps_flops(int(spec["final"]["lineage_steps"]))


def summary(spec, costs, journal):
    spent = spent_breakdown(journal, costs)
    pending_matrix = sum(costs.steps_flops(job_pending_steps(j)) for j in journal["jobs"].values() if not j.get("final"))
    committed = spent["exploration"] + pending_matrix
    planned = planned_exploration_flops(spec, costs)
    allowed_plan = planned + spent["probes"] + spent["external"]
    fj = {k: j for k, j in journal["jobs"].items() if j.get("final")}
    final_lineage = sum(costs.steps_flops(int(j["steps"])) for j in fj.values()) if fj else final_lineage_flops(spec, costs)
    final_replays = spent["final"] - sum(costs.steps_flops(int(j["steps"])) for j in fj.values() if j["state"] == "completed")
    return {
        "spent": spent, "pending_matrix": pending_matrix, "committed": committed,
        "planned_exploration": planned, "overrun_over_plan": committed - allowed_plan,
        "retry_pool": costs.steps_flops(spec["retry_pool_steps"]),
        "probe_allowance": float(spec["probe_allowance_flops"]),
        "exploration_cap": float(spec["exploration_cap_flops"]),
        "remaining_exploration": float(spec["exploration_cap_flops"]) - committed,
        "cap": costs.budget, "final_lineage": final_lineage, "final_margin": costs.budget - final_lineage,
        "final_replays": max(0.0, final_replays) if fj else 0.0,
    }


class BudgetRefusal(RuntimeError):
    pass


def check_final_lineage(spec, costs, base_steps, sft_steps):
    lineage = costs.steps_flops(base_steps) + costs.steps_flops(sft_steps)
    if not lineage < costs.budget:
        raise BudgetRefusal(f"REFUSED: final lineage {lineage:.6e} is not strictly below B = {costs.budget:.1e}")
    if base_steps + sft_steps > int(spec["final"]["lineage_steps"]):
        raise BudgetRefusal(f"REFUSED: final lineage {base_steps + sft_steps} steps > planned {spec['final']['lineage_steps']}")
    return lineage


def check_launch(spec, costs, journal, job_id, reserve_steps, allow_retry=False):
    """
    Would charging `reserve_steps` to `job_id` keep every limit? Returns the summary after the launch, or raises
    BudgetRefusal. A retry (any job with earlier attempts) needs allow_retry=True; exploration retries must fit in the
    retry pool and nothing crosses the exploration cap; the final run's lineage must stay strictly below B.
    """
    before = summary(spec, costs, journal)
    job0 = journal["jobs"][job_id]
    prior = job0.get("attempts", [])
    if prior and not allow_retry:
        wasted = before["overrun_over_plan"]
        raise BudgetRefusal(
            f"REFUSED {job_id}: this is a RETRY ({len(prior)} earlier attempt(s)); exploration work beyond the written plan so "
            f"far {wasted:.3e} FLOPs ({wasted / costs.q:.1f} steps) of the retry pool {before['retry_pool']:.3e}. Retries are never "
            f"automatic: rerun with --allow-retry after reviewing `python -m alloc.plan --status`.")
    if job0.get("final"):
        fj = {k: j for k, j in journal["jobs"].items() if j.get("final")}
        b = int(fj["final_base"]["steps"]) if "final_base" in fj else 0
        s_ = int(fj["final_sft"]["steps"]) if "final_sft" in fj else 0
        check_final_lineage(spec, costs, b, s_)
        return before
    trial = copy.deepcopy(journal)
    job = trial["jobs"][job_id]
    job.setdefault("attempts", []).append({"charged_steps": int(reserve_steps), "status": "trial"})
    job["state"] = "running"
    after = summary(spec, costs, trial)
    eps = 1e-9 * costs.budget
    if not after["committed"] < after["exploration_cap"]:
        raise BudgetRefusal(f"REFUSED {job_id}: exploration commitments would be {after['committed']:.4e} >= exploration cap "
                            f"{after['exploration_cap']:.2e} (a practical limit in configs/alloc/experiment.json)")
    added = after["overrun_over_plan"] - before["overrun_over_plan"]
    if added > eps and not allow_retry:
        raise BudgetRefusal(
            f"REFUSED {job_id}: this launch adds {added:.3e} FLOPs ({added / costs.q:.1f} steps) beyond the written plan. "
            f"Rerun with --allow-retry after reviewing `python -m alloc.plan --status`.")
    if after["overrun_over_plan"] > after["retry_pool"] + eps:
        raise BudgetRefusal(f"REFUSED {job_id}: overrun {after['overrun_over_plan']:.3e} exceeds the retry pool {after['retry_pool']:.3e}")
    return after


def check_probe(spec, costs, journal, probe_flops):
    spent = spent_breakdown(journal, costs)
    if spent["probes"] + probe_flops > float(spec["probe_allowance_flops"]):
        raise BudgetRefusal(f"REFUSED probe: probes would total {spent['probes'] + probe_flops:.3e} > allowance "
                            f"{float(spec['probe_allowance_flops']):.3e}")
    after = summary(spec, costs, journal)
    if not after["committed"] + probe_flops < after["exploration_cap"]:
        raise BudgetRefusal("REFUSED probe: would cross the exploration cap")
    return after


# -----------------------------------------------------------------------------
# The dry-run plan table

def lineage_table(spec, costs):
    rows = []
    for cell, c in spec["cells"].items():
        b, s = cell_lineage_steps(spec, cell)
        pre, sft = costs.steps_flops(b), costs.steps_flops(s)
        rows.append({"cell": cell, "role": c["role"], "base_steps": b, "sft_steps": s, "lineage_steps": b + s,
                     "pretrain_tokens": b * costs.tokens_per_step, "sft_tokens": s * costs.tokens_per_step,
                     "C_pretrain": pre, "C_SFT": sft, "C_total": pre + sft, "share_of_B": (pre + sft) / costs.budget})
    return rows


def equality_check(rows):
    by = {r["cell"]: r for r in rows}
    b, c = by["B"]["C_total"], by["C"]["C_total"]
    rel = abs(b - c) / max(b, c)
    return {"B": b, "C": c, "abs_diff": abs(b - c), "rel_diff": rel,
            "equal_up_to_fp": rel <= 4 * 2.0 ** -52, "increment_B_minus_A": b - by["A"]["C_total"],
            "increment_C_minus_A": c - by["A"]["C_total"]}


def format_plan(spec, costs, journal=None):
    L = []
    q = costs.q
    L.append(f"Allocation study '{spec['name']}'  (spec {spec['_path']} sha256 {spec['_sha256'][:12]})")
    L.append(f"Model: d{spec['model']['depth']}, width {costs.width}, {costs.heads} heads x {spec['model']['head_dim']}, context "
             f"{spec['model']['max_seq_len']}, vocab {spec['model']['vocab_size']}, window '{spec['model']['window_pattern']}'")
    L.append(f"F = estimate_flops() = {costs.F:,} FLOPs/token ({costs.matmul_params:,} matmul params incl. gates)")
    L.append(f"Global batch {spec['batch_size_seqs']} x {spec['model']['max_seq_len']} = {costs.tokens_per_step:,} charged tokens/step (both stages)")
    L.append(f"q = F x {costs.tokens_per_step:,} = {q:.6e} FLOPs per optimizer step | B = {costs.budget:.1e} = {costs.budget / q:.2f} q")
    L.append("")
    L.append("Physical jobs (each executed once; shared bases counted once in physical spend)")
    L.append(f"  {'job':12s} {'stage':6s} {'steps':>6s} {'tokens':>15s} {'FLOPs':>12s} {'parent':>18s}  cells")
    total_steps = 0
    for jid, j in matrix_jobs(spec).items():
        parent = f"{j.parent_tag}@{j.parent_step}" if j.parent_tag else "random init"
        L.append(f"  {jid:12s} {j.kind:6s} {j.steps:6d} {j.steps * costs.tokens_per_step:15,d} {costs.steps_flops(j.steps):12.4e} "
                 f"{parent:>18s}  {','.join(j.cells)}")
        total_steps += j.steps
    L.append(f"  {'matrix total':12s} {'':6s} {total_steps:6d} {total_steps * costs.tokens_per_step:15,d} {costs.steps_flops(total_steps):12.4e}")
    L.append("")
    sps = 101 * 60 / 2520  # brief, Table 2: baseline d12 pretraining, 2520 steps in ~101 min on one A100-80GB
    L.append(f"  time estimate on one A100-80GB at the brief's measured {sps:.2f} s/step (+ ~2-5 min startup/compile per job; "
             f"slower GPUs proportionally longer):")
    for jid, j in matrix_jobs(spec).items():
        L.append(f"    {jid:12s} ~{j.steps * sps / 60:5.0f} min")
    L.append(f"    matrix total ~{total_steps * sps / 3600:.1f} h of training; plus data prep (CPU) and ~5 min of evaluation per checkpoint")
    L.append("")
    L.append("Official lineage cost per cell (inherited ledger = C_pretrain + C_SFT; C_RL = 0)")
    L.append(f"  {'cell':4s} {'base':>5s} {'sft':>4s} {'steps':>6s} {'C_pretrain':>12s} {'C_SFT':>12s} {'C_total':>12s} {'% of B':>7s}  role")
    rows = lineage_table(spec, costs)
    for r in rows:
        L.append(f"  {r['cell']:4s} {r['base_steps']:5d} {r['sft_steps']:4d} {r['lineage_steps']:6d} {r['C_pretrain']:12.4e} "
                 f"{r['C_SFT']:12.4e} {r['C_total']:12.4e} {100 * r['share_of_B']:6.2f}%  {r['role']}")
    eq = equality_check(rows)
    L.append(f"  B == C: {eq['B']!r} vs {eq['C']!r} (|diff| {eq['abs_diff']:.3g}, rel {eq['rel_diff']:.2g}) -> "
             f"{'EQUAL up to floating point' if eq['equal_up_to_fp'] else 'NOT EQUAL'}; increments over A: B {eq['increment_B_minus_A']:.4e}, "
             f"C {eq['increment_C_minus_A']:.4e} (= {eq['increment_B_minus_A'] / q:.0f} q each)")
    L.append("")
    planned = planned_exploration_flops(spec, costs)
    cap = float(spec["exploration_cap_flops"])
    pool, probes = costs.steps_flops(spec["retry_pool_steps"]), float(spec["probe_allowance_flops"])
    L.append("EXPLORATION budget (does not count toward B; a practical limit on your GPU time, reported in the report)")
    L.append(f"  matrix ({total_steps} q)                         {planned:12.4e}")
    L.append(f"  retry pool (needs --allow-retry, {spec['retry_pool_steps']} q)    {pool:12.4e}")
    L.append(f"  probe allowance                             {probes:12.4e}")
    L.append(f"  maximum                                     {planned + pool + probes:12.4e}  <  exploration cap {cap:.2e}")
    assert planned + pool + probes < cap, "exploration plan does not fit under exploration_cap_flops"
    L.append("")
    fin = spec["final"]
    Lf = int(fin["lineage_steps"])
    L.append(f"FINAL run (official, the submitted lineage): {Lf} steps = {costs.steps_flops(Lf):.6e} FLOPs = "
             f"{100 * costs.steps_flops(Lf) / costs.budget:.2f}% of B (strictly below B; margin {costs.budget - costs.steps_flops(Lf):.3e})")
    L.append(f"  SFT steps chosen after the exploration by the pre-registered rule: {fin['rule']}")
    L.append(f"  {'SFT':>5s} {'base':>6s} {'base tokens':>15s} {'C_pretrain':>12s} {'C_SFT':>12s} {'C_total':>12s} {'x baseline':>10s} {'~A100-80GB':>11s}")
    base_flops_baseline = costs.steps_flops(2520 + 85)
    for S in fin["sft_candidates"]:
        b = Lf - S
        tot = costs.steps_flops(b) + costs.steps_flops(S)
        assert tot < costs.budget
        L.append(f"  {S:5d} {b:6d} {b * costs.tokens_per_step:15,d} {costs.steps_flops(b):12.4e} {costs.steps_flops(S):12.4e} "
                 f"{tot:12.4e} {tot / base_flops_baseline:9.2f}x {Lf * sps / 3600:9.1f} h")
    L.append(f"  baseline (brief Table 2): 2520 + 85 steps = {base_flops_baseline:.3e}, validation score {fin['baseline_validation_score']}; "
             f"the final run must beat it (gate: python -m alloc.final --gate)")
    if journal is not None:
        L.append("")
        L += format_status(spec, costs, journal)
    return "\n".join(L)


def format_status(spec, costs, journal):
    s = summary(spec, costs, journal)
    q = costs.q
    L = [f"Journal status (revision {journal['revision']}, updated {journal['updated_at']})"]
    L.append(f"  {'job':12s} {'state':11s} {'steps':>6s} {'persisted':>9s} {'attempts':>8s} {'charged q':>10s} {'pending q':>10s}")
    for jid, j in journal["jobs"].items():
        charged = sum(a.get("charged_steps", 0) for a in j.get("attempts", []))
        L.append(f"  {jid:12s} {j['state']:11s} {j['steps']:6d} {j.get('persisted_step', 0):9d} {len(j.get('attempts', [])):8d} "
                 f"{charged:10d} {job_pending_steps(j):10d}")
    sp = s["spent"]
    L.append(f"  EXPLORATION spent: matrix {sp['matrix']:.4e} | probes {sp['probes']:.4e} | external {sp['external']:.4e} | "
             f"total {sp['exploration']:.4e} ({sp['exploration'] / q:.1f} q)")
    L.append(f"  pending matrix work {s['pending_matrix']:.4e} | committed {s['committed']:.4e} of exploration cap {s['exploration_cap']:.2e} "
             f"(remaining {s['remaining_exploration']:.4e})")
    L.append(f"  beyond written plan (retries/replays): {s['overrun_over_plan']:.4e} of retry pool {s['retry_pool']:.4e}")
    L.append(f"  FINAL run: lineage {s['final_lineage']:.6e} ({100 * s['final_lineage'] / costs.budget:.2f}% of B, margin {s['final_margin']:.3e}); "
             f"physical spend {sp['final']:.4e} (replays not in the ledger: {s['final_replays']:.3e})")
    return L
