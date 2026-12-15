"""Generates notebooks/CS433_alloc_colab.ipynb (python notebooks/build_notebook.py). Edit the cells here, not the .ipynb."""
import json
import os

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(keepends=True)})


md(r"""
# CS-433 · Compute allocation: pretraining vs SFT, then one full-budget final run

**Phase 1, exploration** (does not count toward B, brief FAQ). For a fixed d12 learning math + Python, does an equal
increment of training FLOPs buy more validation accuracy in pretraining or in SFT, and does longer pretraining change
the return on extra SFT?

| cell | base steps | SFT steps | lineage (q = 4.0572e14 FLOPs) |
|---|---:|---:|---:|
| A | 1745 | 85 | 1830 q |
| B | 2000 | 85 | 2085 q |
| C | 1745 | 340 | 2085 q |
| D | 2000 | 340 | 2340 q |

**Phase 2, final run** (the submission; the only lineage that counts): the same recipe with **7380 q = 2.9942e18 FLOPs
(99.8% of B, 2.8x the baseline)**. The pretraining/SFT split is chosen by a pre-registered rule from the
exploration results (`alloc.final --freeze`), and a gate checks that it beats the baseline's validation score of 8.87.

**How to use.** Run the cells top to bottom. The notebook starts in **dry-run mode** (`DRY_RUN = True`): it
installs the locked environment, checks the GPU, prints the exact plan and asks the guard about every launch using a
scratch journal, but trains nothing. Set `DRY_RUN = False` only when you start for real. Every training launch goes
through `alloc/run.py`, which records it in the **team journal on Drive**. The guard refuses:
- a double launch (completed jobs are skipped, so rerunning a cell is safe);
- a retry without `ALLOW_RETRY = True`;
- changed data, tokenizer, topology or protected files;
- a final lineage that is not strictly below B.

**After a crashed or disconnected session**:
1. Rerun Setup → Environment → Preparation (it restores the data).
2. Run the "Recover" cell.
3. Rerun the training cells. Base runs resume from their last persisted checkpoint; an interrupted SFT branch restarts
   from its parent.
""")

md("## 0 · Settings")
code(r"""
DRY_RUN = True            # True: plan + guard checks only, no training. Set False for the real study.
ALLOW_RETRY = False       # never spend the retry pool automatically; set True only for a deliberate retry/replay

DRIVE_ROOT   = "/content/drive/MyDrive/cs433_alloc"          # durable, shared by the team (journal, checkpoints, logs)
PROJECT_ZIP  = f"{DRIVE_ROOT}/cs433_alloc_project.zip"        # the project ZIP (or set GIT_URL and leave the zip absent)
GIT_URL      = ""                                              # alternative: your team repo (https), cloned if set
PROJECT_DIR  = "/content/project"
SCRATCH      = "/content/nanochat"                             # fast local disk: active I/O (data, checkpoints)
FINAL_SCRATCH = SCRATCH      # the final run reuses the built data (its tokenizer is retrained and hash-checked)
JOURNAL      = f"{DRIVE_ROOT}/journal"                         # THE team spend journal (one per team!)
PERSIST      = f"{DRIVE_ROOT}/persist"
PERSIST_DATA_TAR = False   # True: keep a tarball of the built data on Drive (~35-40 GB!) so new sessions skip the rebuild

NPROC = 1                  # GPUs per job; Colab: 1
DEVICE_BATCH_SIZE = None   # None = choose from GPU memory (80 GB: 32, 40 GB: 16). Frozen after the first launch.
""")

md("## 1 · Setup: Drive, project files")
code(r"""
import os, subprocess, sys, json, shutil, glob
from google.colab import drive
drive.mount("/content/drive")
os.makedirs(DRIVE_ROOT, exist_ok=True)
if not os.path.exists(f"{PROJECT_DIR}/alloc/run.py"):
    if GIT_URL:
        subprocess.run(["git", "clone", GIT_URL, PROJECT_DIR], check=True)
    else:
        assert os.path.exists(PROJECT_ZIP), f"upload the project zip to {PROJECT_ZIP}"
        subprocess.run(["unzip", "-q", "-o", PROJECT_ZIP, "-d", "/content/_unz"], check=True)
        top = [d for d in glob.glob("/content/_unz/*") if os.path.exists(f"{d}/alloc/run.py")][0]
        shutil.move(top, PROJECT_DIR)
os.chdir(PROJECT_DIR)
print(os.getcwd(), sorted(os.listdir()))
""")

md("## 2 · Locked environment (pyproject.toml + uv.lock)")
code(r"""
if subprocess.run("command -v uv", shell=True).returncode:
    subprocess.run("curl -LsSf https://astral.sh/uv/install.sh | sh", shell=True, check=True)
os.environ["PATH"] = os.path.expanduser("~/.local/bin") + ":" + os.environ["PATH"]
subprocess.run(["uv", "sync", "--locked", "--extra", "gpu", "--group", "dev"], check=True)
VENV_PY = f"{PROJECT_DIR}/.venv/bin/python"

os.makedirs(SCRATCH, exist_ok=True)
os.environ.update({"NANOCHAT_BASE_DIR": SCRATCH, "ALLOC_PERSIST": PERSIST, "OMP_NUM_THREADS": "1",
                   "PATH": f"{PROJECT_DIR}/.venv/bin:" + os.environ["PATH"], "VIRTUAL_ENV": f"{PROJECT_DIR}/.venv"})
DRY_JOURNAL = "/content/dryrun_journal"
os.environ["ALLOC_JOURNAL"] = DRY_JOURNAL if DRY_RUN else JOURNAL

def sh(*args, check=True, env=None):
    # run a command with the project's venv python, streaming its output
    cmd = [VENV_PY if a == "PY" else str(a) for a in args]
    print("$", " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                         env={**os.environ, **(env or {})})
    for line in p.stdout:
        print(line, end="")
    rc = p.wait()
    if check and rc:
        raise RuntimeError(f"exit code {rc}")
    return rc

RETRY = ["--allow-retry"] if ALLOW_RETRY else []
# Hugging Face token (optional, strongly recommended: much higher download rate limits). Store it as a Colab secret
# named HF_TOKEN (key icon in the left bar); it is read here and never written to any file.
try:
    from google.colab import userdata
    os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN") or ""
except Exception:
    pass
print("HF_TOKEN set:", bool(os.environ.get("HF_TOKEN")))
print("journal:", os.environ["ALLOC_JOURNAL"], "| DRY_RUN:", DRY_RUN)
""")

md("## 3 · Protected files, GPU / driver / dtype / disks")
code(r"""
sh("PY", "-m", "alloc.protected")
rc = sh("PY", "-m", "alloc.env_check", "--scratch", SCRATCH, "--persist", PERSIST, check=False)
info = json.loads(subprocess.run([VENV_PY, "-m", "alloc.env_check", "--scratch", SCRATCH, "--persist", PERSIST],
                                 capture_output=True, text=True).stdout)
if DEVICE_BATCH_SIZE is None:
    DEVICE_BATCH_SIZE = info.get("suggested_device_batch_size", 16)
print("device micro-batch:", DEVICE_BATCH_SIZE, "| grad accumulation:", 512 // (DEVICE_BATCH_SIZE * NPROC))
if info["problems"]:
    print("PROBLEMS:", info["problems"])
    assert DRY_RUN, "fix the environment problems before training (bf16 GPU, disk space)"
""")

md("## 4 · Dry-run plan: exact per-job and per-cell steps, tokens and FLOPs; exploration pool; final-run options")
code(r"""
sh("PY", "-m", "alloc.plan", "--cross-check", "--json", f"{PROJECT_DIR}/results/alloc/plan.json")
if DRY_RUN:
    shutil.rmtree(DRY_JOURNAL, ignore_errors=True)
if not os.path.exists(f"{os.environ['ALLOC_JOURNAL']}/journal.json"):
    sh("PY", "-m", "alloc.plan", "--init-journal")
sh("PY", "-m", "alloc.run", "--set-topology", "--nproc", NPROC, "--device-batch-size", DEVICE_BATCH_SIZE, "--device-type", "cuda")
sh("PY", "-m", "alloc.plan", "--status")
""")

md(r"""
## 5 · Bounded smoke test (optional)
`runs/smoke_cpu.sh` in its own base dir (tiny data from the catalog, tiny tokenizer, d4): every stage end to end,
~10 minutes, charged to the journal from its ledgers (~1e13 FLOPs).
""")
code(r"""
RUN_SMOKE = False
if RUN_SMOKE and not DRY_RUN:
    sh("PY", "-m", "alloc.run", "--probe", "probe_cpu_smoke", "--persist", PERSIST)
""")

md(r"""
## 6 · Preparation: data, tokenizer, fingerprints, SFT replay, probes
Data and tokenizer are CPU work (not charged). With `PERSIST_DATA_TAR` the built data is restored from Drive in later
sessions; the fingerprints and tokenizer hash are frozen in the journal at the first build and verified before
every launch. The SFT replay (`alloc.sft_mixture`) proves that every branch runs exactly 85 / 340 optimizer steps at
the chosen accumulation and reports the actual mixing, repetition, padding and truncation.
""")
code(r"""
import sys
sys.path.insert(0, PROJECT_DIR)
from alloc import persist as P
restored = False
if os.path.exists(f"{PERSIST}/data_tar/data.tar") and not os.path.exists(f"{SCRATCH}/data"):
    restored = P.untar_data(PERSIST, SCRATCH)
if os.path.isdir(f"{PERSIST}/base_dir/tokenizer") and not os.path.isdir(f"{SCRATCH}/tokenizer"):
    P.sync_tokenizer(SCRATCH, PERSIST, direction="down")
print("data restored from Drive:", restored)
if DRY_RUN:
    print("DRY_RUN: data not built. Real run: python -m alloc.run --prepare-data --persist", PERSIST)
else:
    sh("PY", "-m", "alloc.run", "--prepare-data", "--persist", PERSIST)   # skips sources already built
    if PERSIST_DATA_TAR and not os.path.exists(f"{PERSIST}/data_tar/data.tar"):
        print("writing data tarball to Drive ...", P.tar_data(SCRATCH, PERSIST))
""")
code(r"""
# If this fails (the shared mixture would run out before 340 steps), raise the x5 factor of "sft_mixture" in
# configs/alloc/experiment.json BEFORE any training, then: sh("PY", "-m", "alloc.plan", "--reinit-unspent")
# (allowed only while the journal records no spend at all).
if not DRY_RUN:
    sh("PY", "-m", "alloc.run", "--sft-preflight")
    for f in glob.glob(f"{PROJECT_DIR}/results/alloc/sft_mixture_*.json"):
        P.copy_verified(f, f"{PERSIST}/results/{os.path.basename(f)}")
""")
code(r"""
# cheap probes, charged to the journal: off-by-one at the chosen accumulation (tiny model), 5 real d12 steps
# (peak memory + throughput at the chosen micro-batch)
if not DRY_RUN:
    sh("PY", "-m", "alloc.run", "--probe", "probe_sft_offbyone", "--persist", PERSIST)
    sh("PY", "-m", "alloc.run", "--probe", "probe_d12_mem", "--persist", PERSIST)
""")

md("## 7 · Recover after a crashed / disconnected session (only when the status shows a `running` job with no live launcher)")
code(r"""
RECOVER = False
if RECOVER:
    sh("PY", "-m", "alloc.run", "--reconcile-stale")
""")

md(r"""
## 8 · Training: two base runs, four SFT branches
Each cell is one guarded job. Before launching, the guard prints prior exploration spend, pending required work and
the remaining exploration allowance. Base runs save every 100 steps (persisted to Drive, older ones pruned) and
resume with `--resume-from-step`; SFT has no exact mid-stage resume: an interrupted branch restarts from its parent.
""")
for job, note in (("base_b1745", "pretraining, 1745 steps (cells A, C)"), ("base_b2000", "pretraining, 2000 steps (cells B, D)"),
                  ("sft_A", "SFT 85 steps from alloc_b1745@1745"), ("sft_B", "SFT 85 steps from alloc_b2000@2000"),
                  ("sft_C", "SFT 340 steps from alloc_b1745@1745"), ("sft_D", "SFT 340 steps from alloc_b2000@2000")):
    code(f"""
# {note}
sh("PY", "-m", "alloc.run", "--job", "{job}", "--persist", PERSIST, *RETRY, *(["--dry-run"] if DRY_RUN else []), check=not DRY_RUN)
""")

md("## 9 · Official evaluation (full 638 problems, greedy, calculator, 512 tokens; not charged): the 4 cells + free ablations (2 bases before SFT, C and D at 85/170/255)")
code(r"""
if not DRY_RUN:
    sh("PY", "-m", "alloc.evaluate_cells", "--nproc", NPROC, "--persist", PERSIST)
""")

md("## 10 · Analysis: table, contrasts with paired bootstrap CIs, gain per 1e17 FLOPs, plot, errors, resources")
code(r"""
if not DRY_RUN:
    sh("PY", "-m", "alloc.analyze", "--persist", PERSIST)
    from IPython.display import Image, Markdown, display
    A = f"{PROJECT_DIR}/results/alloc/analysis"
    display(Markdown(open(f"{A}/table.md").read())); display(Markdown(open(f"{A}/contrasts.md").read()))
    display(Image(f"{A}/figure.png"))
    display(Markdown(open(f"{A}/time_costs.md").read())); display(Markdown(open(f"{A}/ablations.md").read()))
    display(Image(f"{A}/figure_curves.png"))
    for f in glob.glob(f"{A}/*"):
        P.copy_verified(f, f"{PERSIST}/results/analysis/{os.path.basename(f)}")
""")

md(r"""
## 11 · Freeze the FINAL allocation (explicit)
1. A data check: is there enough pretraining data for the final run without repeating? It uses the pre-packing
   ratio and the fraction of each source read, both measured on `base_b2000`.
2. The pre-registered rule, applied to the analysis:
   - **680 SFT steps** if the extra SFT on the longer base (D−B) is clearly positive, SFT beat pretraining at
     equal FLOPs (B−C < 0), and D was still improving at 340;
   - otherwise **340** if D−B > 0;
   - otherwise **85**.

   Pretraining gets the rest of the 7380 steps. The rule writes `configs/alloc/final.json` (**commit it**:
   `runs/experiment.sh` reads it) and the two final jobs into the journal.
""")
code(r"""
FREEZE_FINAL = False
if not DRY_RUN:
    sh("PY", "-m", "alloc.final", "--data-check")
if FREEZE_FINAL and not DRY_RUN:
    sh("PY", "-m", "alloc.final", "--freeze")
    P.copy_verified(f"{PROJECT_DIR}/configs/alloc/final.json", f"{DRIVE_ROOT}/final.json", hash_check=True)
    sh("PY", "-m", "alloc.runner_check", "--nproc", NPROC, "--device-batch-size", DEVICE_BATCH_SIZE)
    print(open(f"{PROJECT_DIR}/configs/alloc/final.json").read())
""")

md(r"""
## 12 · The FINAL run: `runs/experiment.sh` (data, tokenizer, ~7000 pretraining steps, SFT, evaluation, packaging)
This takes about 5 h of training on an A100-80GB, and longer on a 40GB card. Each training stage goes through the guard
(`ALLOC_JOURNAL`), which checks the commands against the plan and the lineage against B. Base checkpoints are saved
every 200 steps and persisted to Drive.

If the session dies during pretraining:
1. Rerun cells 1–3.
2. Run cell 7 with `RECOVER = True`.
3. Set `ALLOW_RETRY = True` and run the next cell, `RESUME_FINAL_BASE`. It resumes from the last checkpoint.
4. Rerun this cell. The completed base stage is skipped, and SFT, evaluation and packaging follow.

Replayed steps do not enter the ledger; only the submitted lineage counts.
""")
code(r"""
RUN_FINAL = False
if RUN_FINAL and not DRY_RUN:
    sh("bash", "runs/experiment.sh", env={"NANOCHAT_BASE_DIR": FINAL_SCRATCH, "ALLOC_JOURNAL": JOURNAL,
       "ALLOC_PERSIST": PERSIST, "NPROC": str(NPROC), "DEVICE_BATCH_SIZE": str(DEVICE_BATCH_SIZE),
       "SUBMISSION_DIR": f"{FINAL_SCRATCH}/submission"})
    shutil.make_archive(f"{DRIVE_ROOT}/submission", "zip", f"{FINAL_SCRATCH}/submission")
    for f in glob.glob(f"{PROJECT_DIR}/results/final/*"):
        P.copy_verified(f, f"{PERSIST}/results/final/{os.path.basename(f)}")
""")
code(r"""
RESUME_FINAL_BASE = False   # only after an interrupted final pretraining (needs ALLOW_RETRY = True)
if RESUME_FINAL_BASE and not DRY_RUN:
    sh("PY", "-m", "alloc.run", "--job", "final_base", "--persist", PERSIST, *RETRY, env={"NANOCHAT_BASE_DIR": FINAL_SCRATCH})
""")

md(r"""
## 13 · Gate: does the final model beat the baseline?
The gate compares the final validation score, with a 95% question-bootstrap interval, against the baseline (8.87)
and against the best exploration cell (paired). **FAIL** means: do not submit; check the analysis first.
The grade uses the hidden test suite; validation is its proxy.
""")
code(r"""
if not DRY_RUN and os.path.exists(f"{PROJECT_DIR}/configs/alloc/final.json"):
    sh("PY", "-m", "alloc.final", "--gate", check=False)
""")

md("## 14 · Status and verification of the persisted artifacts")
code(r"""
sh("PY", "-m", "alloc.plan", "--status")
jd = json.load(open(f"{os.environ['ALLOC_JOURNAL']}/journal.json"))
for jid, j in jd["jobs"].items():
    if j["state"] != "completed":
        continue
    kind = P.CKPT_DIRS[j["kind"]]
    root = f"{PERSIST}/final" if j.get("final") else PERSIST
    d = f"{root}/base_dir/{kind}/{j['tag']}"
    steps = P.checkpoint_steps(d, NPROC, need_optim=(j["kind"] == "base"))
    print(f"{jid:13s} persisted complete checkpoints: {steps}  ({d})")
print("tokenizer on Drive:", P.tokenizer_hash(f"{PERSIST}/base_dir"), "| frozen:", jd["frozen"].get("tokenizer"))
print("logs on Drive:", len(glob.glob(f"{PERSIST}/logs/*.log")))
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "A100"},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "CS433_alloc_colab.ipynb")
with open(out, "w") as f:
    json.dump(nb, f, indent=1)
print(out)
