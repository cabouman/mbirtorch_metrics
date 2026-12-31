# Nightly regression harness

This is a standing, fire-on-change check on mbirtorch.  It watches a few branches.  Whenever one
moves, it measures every geometry, operator, size, and device count, recording minimum time, peak
memory, and a tolerant correctness fingerprint.  It then compares the run against that branch's own
previous run and flags regressions.  Cross-branch context and best-ever drift are shown on the
dashboard rather than gated here.

The harness runs in two places.  On a Mac it runs through launchd and measures the CPU series.  On
Purdue's Gautschi cluster it runs through a SLURM `scrontab` entry and measures the GPU series.
`enable_nightly.sh` and `disable_nightly.sh` install and remove both.

## Layout

The harness and the data live entirely in this repository, so edit them here directly.  There is no
deploy step.

```
action_scripts/          top-level entry points + run_configs.env (the run knobs); see its README
tooling/scaling_tests/   the engine: performance_tracking.py, scaling_common.py,
                         regression_to_table.py, test_gate.py, and the two manual entry points
tooling/regression/      this wrapper: run_regression.sh, regression.env, lib_env.sh,
                         lib_lock.sh, lib_mac_entry.sh, enable/disable/status_nightly.sh, recent_runs.py,
                         com.mbirtorch.regression.plist (macOS), nightly_regression.slurm +
                         cluster_preamble.sh.example (cluster), sbatch_submit.sh, README.md
results/<plat>/<branch>/ regression_<plat>_<commit-time>_<sha8>.yaml (the time series), a sibling
                         _table.yaml (a browsable geometry/op/size/n view, written per run by the
                         engine), records_<plat>.yaml (best-ever), and tests_*.txt
state/<plat>/<branch>    the last MEASURED commit per branch, which is what fire-on-change reads
```

mbirtorch itself is only the library under test.  The nightly clones it fresh per changed branch and
never edits it.

## What a run does (`run_regression.sh`)

The wrapper has two phases and six steps.

1. **Bootstrap.**  Source the node preamble for the cluster proxy and modules, take the lock, delete
   old logs, update or clone the persistent metrics clone at `$WORK_DIR/metrics`, and re-exec that
   copy.  Remote harness, config, and engine changes are therefore always picked up.  The bootstrap
   itself runs from the checkout that the schedule points at, and nothing updates that one.  After
   a change to the bootstrap or to `lib_lock.sh`, run `git pull` in the cluster checkout, and
   re-run `enable_nightly.sh` on the Mac.
2. Activate the dedicated conda env and install the harness dependencies.
3. For each tracked branch, read its remote tip with `git ls-remote`, and skip it when the tip
   matches `state/`.
4. For each changed branch, shallow-clone the tip, install it into the dedicated env, run its test
   suite, and run the engine.
5. Commit and push `results/` and `state/`.  A push failure is not fatal; the next run retries it.
6. Exit 1 on a hard-gate regression, and 2 when the night could not measure.  Either one makes
   SLURM mail a failure.

The published dashboard rebuilds separately.  A GitHub Action regenerates it from the pushed YAML
and deploys it to Pages, so the nightly only needs to push data.

## When a run stalls or is killed

**The lock.**  One run at a time holds `$WORK_DIR/.lock.d`, and its `owner` file records the host,
process, start time, Slurm job and log of that run (`lib_lock.sh`; checks in `test_lib_lock.sh`).  A
run that finds the lock tests whether its owner is still running.  If the owner has ended, the new
run logs a warning that names the old log, and takes the lock over.  If the owner is running, or
cannot be checked, the new run exits with status 2.  An owner that cannot be checked counts as ended
after 24 hours.

**The measurement limit.**  Each measurement worker may take `MEASUREMENT_TIMEOUT_MIN` minutes
(`run_configs.env`).  When one passes the limit, the engine prints its Python stacks to the log,
kills it, and aborts.  The abort is mailed, no record is written, and the branch is measured again
the next night.  The test suite has no such limit.

**The logs.**  On the cluster each run writes its own `$WORK_DIR/nightly-<date>-<time>.log`.  Slurm's
`nightly-<jobid>.log` holds only a line naming that file, because scron reuses the job id and
overwrites it every night.  Each run deletes the `*.log` files in `$WORK_DIR` that are more than
`LOG_KEEP_DAYS` old (`regression.env`).  On the Mac, launchd appends every run to
`launchd.out.log` and `launchd.err.log`, which are never deleted.

## Three guards specific to this harness

The platform key is declared by the wrapper and verified by the engine.  A GPU night on which CUDA
cannot initialise aborts loudly instead of filing itself under the CPU key.

Every measured row pins its device count and then asserts the realized device list.  An unpinned
mbirtorch model auto-widens on a multi-GPU node, so without the pin an all-device run would be filed
under a cell labelled n=1.  One unpinned settle per night, the `auto-choice` check, covers the
automatic path a user hits by default.

The engine refuses to measure under `MBIRTORCH_MEMORY_CALIBRATION`.  That mode resets and owns the
peak-memory counter, which is the ruler these rows read.

## The check of the memory estimate

mbirtorch estimates the GPU memory of a reconstruction before it starts.  After the measurements of a
GPU run, the engine compares this estimate with the peak memory of each test.  It compares the
projections and the reconstructions in parallel, cone, and multi-axis parallel beam.  The run file
holds the estimate of each test as `mem_estimate_mb`.

A mail lists the tests whose estimate is lower than the measured memory.  It leaves out a test whose
estimate was already too low in the branch's previous run.  If the engine cannot make the comparison,
the mail gives the error.  The comparison never fails a run, and it has no part in the verdict on a
new torch version.

## One-time setup

1. Clone this repo somewhere stable.  That clone is the entry point.
2. Create the dedicated env, or let the harness create it on the first run:
   `conda create -n mbirtorch_regression python=3.12`.  Do not reuse a development env; the
   per-branch editable installs churn it.
3. Set the run knobs in `action_scripts/run_configs.env` and the infrastructure in `regression.env`.
   The nightly pulls the repo before each run, so committed and pushed edits propagate on their own.
4. For the unattended push, create a fine-grained personal access token with write access to
   `cabouman/mbirtorch_metrics` only, using `action_scripts/create_token.sh`.  Point `TOKEN_FILE` at
   the file it writes.

Then schedule it with `action_scripts/enable_nightly.sh`, or remove the schedule with
`disable_nightly.sh`.  On macOS these load and unload a launchd agent.  On the cluster they write
and remove a managed `scrontab` block.  The cluster needs two preparation steps first: copy the
preamble with `cp tooling/regression/cluster_preamble.sh.example "$HOME/load_conda_cuda.sh"`, and
create the push token.

## Is it on, and what has it done?

`tooling/regression/status_nightly.sh` is read-only.  It reports both layers that must hold for a
nightly to run: the schedule, and the `ENABLED` kill-switch in `regression.env`.  It then prints the
last wake time and a table of recent runs, followed by a summary of any unacknowledged correctness
divergences.  On the cluster it also shows any nightly currently in `squeue`.

The recent-runs table comes from `recent_runs.py`, which reuses the dashboard's own
`collect_data()`.  One parser serves both, so the table and the dashboard can never disagree about
what a run says.

## The torch-release watch and the dependency canary

The watch runs every night, including no-change nights.  It compares PyPI's latest torch with the
ledger's newest version (`TORCH_LAST_REVIEWED` left empty; set it only to silence the line by hand)
and prints two lines when a newer one exists: what shipped, and whether that version can install on
the regression env's Python.  Both lines also go into the notify email.

The canary is the measuring half, ON since 2026-09-03 on the platforms in `DEP_CANARY_PLATFORMS`
(gpu; the watch reads the GPU ledger).  It implements the torch version policy (plans repo:
`plans/mbirtorch_metrics/torch_version_policy_plan.md`):

- **The ledger**, `state/<plat>/torch_ledger.txt`: append-only `<version> <state> <date>
  <evidence>` lines, the latest line per version wins, states `candidate | validated | rejected |
  unavailable`.  The nightly writes it (`lib_ledger.sh`); mbirtorch's dependency watch reads the
  GPU one over GitHub to decide floor advances and exclusions.  `.gitattributes` merges it by
  union, so a hand edit and the nightly's append never conflict.
- **Every night** the env must run the ledger's newest validated torch: the wrapper re-pins it at
  start and refuses to measure (exit 2, Slurm FAIL mail) when that fails.
- **A new release** is what the pinned wheel index would install (`pip index versions`), not what
  PyPI has, and it counts while the ledger holds it as neither validated nor rejected.  The
  wrapper upgrades the env, confirms the installed torch is the release, writes `candidate`, and
  measures the canary branch under it BEFORE the branch loop: the tip when it did not move
  (`torch-step`), the previous tip when it did (the loop then measures the new tip as
  `code-step`).  That run, with the test suite, decides:
  - **At once.**  Failing tests, an abort, a wrong result, or any other hard gate line except
    memory gives `rejected`.
  - **On two nights.**  A warning about time or memory can come from normal variation between runs.
    The version stays a `candidate`, the ledger's evidence names the run and the warnings, and the
    next night measures the version again.  The same warning for the same test then gives
    `rejected`.  Other warnings start a new first night.
  - **Never.**  A warning about speedup does not reject, because a test that became faster on one
    GPU also lowers the speedup.  Notes such as "new cell, no baseline" do not reject either.
  - A run with none of these gives `validated`.  `DEP_CANARY_WARN_IS_REJECT=0` also validates a
    version with warnings about time or memory.

  Every outcome except `validated` restores the ledger's torch and untags the night, so nothing
  else is measured under an unvalidated torch.  It also moves the verdict run out of the reach of
  the gate and the dashboard: to `results/<plat>/<branch>/rejected/` after a rejection, and to
  `unconfirmed/` after a first night.  A clone or install failure is no outcome: the candidate line
  stays and tomorrow retries.  A PyPI release the pinned index does not serve is `unavailable`,
  retried nightly, and a reminder that `TORCH_INDEX_URL_<plat>` may need to move.
- **After a change of the test sizes** the canary branch's newest run lacks the new tests, so they
  could not judge a new release.  The nightly then measures the branch under the ledger's torch
  first, and the release waits for the next night.
- **A CUDA build change** is a move of `TORCH_INDEX_URL_<plat>` to another build (`cu130` to
  `cu132`, say).  The next night sees that the installed torch's local label differs from the
  index's last path part, reinstalls the ledger's torch version as the new build, and measures the
  canary branch under it before the branch loop (`build-step`, with the test suite), choosing the
  tip or the previous tip as the verdict run does.  A newer torch on the new index waits for the
  next night, so the build and the version never change in one comparison.  The ledger gets no
  line, and the step's outcome is always mailed; moving the index back undoes the change the same
  way.  `state/<plat>/build_pending` keeps the step until it has an outcome, so a night whose
  clone or install failed retries it.  A failed reinstall leaves the env on the old build, and it
  is mailed and retried each night.
- **Mail**: any new `rejected` or `unavailable` line, a first night with warnings, or a validation
  with a WARN, forces the notify mail with the gate lines.  A rejection is overridden by editing
  the ledger line to `validated` (the next start re-pins the env); a rejected version is re-tested
  by changing its line to `candidate`.
- **Run files** made under a new dependency set carry `_gNNNN`; the engine compares such a run
  with the same commit's previous run, so the change is torch's alone.  Every
  `DEP_FULL_REFRESH_DAYS` days every other dependency is eager-upgraded with torch held at the
  ledger's version and the canary tip re-measured (`deps-step`).

## The weekly cluster probe (`cluster_probe.sh`)

The nightly proves the library; the probe watches the cluster underneath it.  It runs from a
second managed scrontab block (`enable_probe.sh` / `disable_probe.sh`, markers
`# mbirtorch-probe-BEGIN/END`) on one GPU, Monday 08:00 by default, and takes a few minutes.  It
reads, never changes: the Slurm version, driver and CUDA ceiling, the `ai` partition limits, each
env's Python / torch / CUDA-build / triton versions plus a real GPU matmul, whether
`~/load_conda_cuda.sh` still matches `cluster_preamble.sh.example` (comments aside; the copy in
the nightly's metrics clone, which the nightly refreshes on every wake — nothing updates the
checkout the probe runs from, and its stale example once reported a correct preamble as wrong
for two weeks), hollow conda envs left by the scratch purge, home / scratch-inode / depot quota
usage, the `slist` balance and its weekly burn, the scrontab (no `#DISABLED:` entries, the
nightly still installed), the nightly's queue entry (not held: a scron job that Slurm requeued
and held after a failed launch stays PENDING forever, passes the `#DISABLED:` scan, and cannot
be released with `scontrol` — only re-registering the scrontab, i.e. re-running
`enable_nightly.sh`, replaces it), the nightly's lock (not left by a killed run), the nightly's newest log (age, clean last line, nothing
unpushed in its metrics clone), and the public web root (readable, nothing world-writable, no
data or source files, no symlinks escaping it).

Every fact is `key=value` or `key=UNKNOWN:<reason>`; every UNKNOWN is a finding, and every
threshold test passes only if the value parses and satisfies the rule.  Identity facts are
compared with the previous run's file, which then advances, so a change mails once.  A fact the
previous run could not read is compared with the last value read, which an UNKNOWN fact carries
forward as `last_read.<key>`.  A value that comes back unchanged is a recovery note, not a
finding, and a value that comes back different is still a `changed:` finding.  A failed env check
records why it failed: a timeout (`PROBE_ENV_TIMEOUT`, 300 s), an exit status or a signal, with
the elapsed time and the last line printed.  That reason is the finding's hint and the
`env.<env>.fail` fact, and every check's time is the `env.<env>.check_s` fact.  The report
(stdout, the mail body, `history/report-<date>.txt`) has four parts, and each fact appears in
exactly one of them: the findings, each with a hint saying what it means and what to do; a
`checks` table with every rule and its `ok` / `FAIL` / `UNKNOWN` / `skip`; the identity facts
with changes marked; and the informational rest.  The raw `key=value` list is the facts file
only.  Fact names avoid a `www.` prefix (the web-root facts are `web.*`): Outlook rewrites
anything that looks like a hostname into a Safe Links URL.  The facts,
the previous facts, a one-line status and a dated history go to `PROBE_STATUS_DIR`
(`/depot/bouman/data/cluster_status`, readable by the whole group); when that is not writable
they go to `~/.mbirtorch/probe/` and that is itself a finding.  The report is mailed to `NOTIFY`
on **every** run, so a Monday without a probe mail is the signal that the probe died; the job
also carries `--mail-type=FAIL,TIME_LIMIT`, so a script that dies at line 1 still produces a
Slurm mail.  Exit 1 on any finding.  Knobs: the `PROBE_*` block in `regression.env`; any of them
can be overridden for one run with `sbatch --export=...`.  `status_nightly.sh` shows the block,
warns on `#DISABLED:` entries, and prints the last verdict with its age.

Trial runs, from the cluster checkout (no user environment, as under scron):

```
cd ~/.mbirtorch/regression
P="bash $HOME/PycharmProjects/mbirtorch_metrics/tooling/regression/cluster_probe.sh"
COMMON="-A bouman -p ai -N1 --gpus-per-node=1 -n 14 -t 0:15:00"
sbatch --export=PROBE_MAIL=0 $COMMON -J probe-t2 -o probe-t2-%j.log --wrap "$P"        # expect PASS, exit 0
sbatch --export=PROBE_MAIL=0,PROBE_HOME_PCT_MAX=1 $COMMON -J probe-t3 -o probe-t3-%j.log --wrap "$P"   # exit 1, one finding
sbatch --export=PROBE_MAIL=0,PROBE_STATUS_DIR=/depot/nonexistent/x $COMMON -J probe-t4 -o probe-t4-%j.log --wrap "$P"   # exit 1, output in ~/.mbirtorch/probe
```

A live scheduled firing is the last step: `PROBE_SCHEDULE="<M> <H> * * *" ./enable_probe.sh`
with a time a few minutes ahead, wait for the mail, then `./enable_probe.sh` again for the
weekly schedule.  Note that `myquota` must run with the proxy variables unset (the probe does
that): with `HTTPS_PROXY` set it prints only its header.

## Verify before scheduling


```
REG_SMOKE=1 bash tooling/regression/run_regression.sh   # a one-cell plumbing check, no push
action_scripts/run_one_night.sh                          # one real pass: clone, test, measure, push
```

Confirm that a `results/<plat>/<branch>/regression_<plat>_<...>.yaml` appears and that
`state/<plat>/<branch>` updates.  A second immediate run should report no changed branch, which is
fire-on-change working.

## Trial knobs

These exist for pre-schedule runs.  Production leaves all of them unset.

| knob | effect |
|---|---|
| `REG_SMOKE=1` | a toy one-cell sweep into a temp directory, for plumbing checks |
| `REG_NO_PUSH=1` | write results and state locally, and skip the commit and push |
| `REG_FORCE=1` | treat every tracked branch as changed, so an unmoved tip is re-measured |
| `REG_VENV=<dir>` | use an existing venv instead of the dedicated conda env |
| `REG_NO_WATCHDOG=1` | skip the dependency-watch watchdog line |
| `METRICS_URL=<path>` (exported) | clone the harness from a scratch copy with uncommitted changes instead of GitHub |

## Notes and current limits

The macOS schedule runs at `MACOS_NIGHTLY_TIME`.  Pick a time the Mac is normally awake.  A
scheduled wake from sleep is a dark wake, and launchd will not run a LaunchAgent during one, so a
middle-of-the-night time on a laptop that sleeps never fires.  The launchd agent also runs from an
entry clone outside `~/Documents`, because macOS privacy protection stops a launchd process from
reading anything there.  `lib_mac_entry.sh` explains that in full.

The cluster ignores `MACOS_NIGHTLY_TIME` and uses the `POLL_SCHEDULE` cron expression, passed
straight to `scrontab`.  Its job uses QoS `normal`, because the `ai` H100 partition rejects
`standby`.  Most of the cost is the measurement sweeps; fire-on-change exits in seconds otherwise.

Per-branch test results are logged but not gated or diffed.  The engine gate is the alert path.

The engine gate compares each run only against that branch's own previous run.  The dashboard layers
on the broader correctness checks, which are against `main`, single device against multiple devices,
and CPU against GPU.  All of them are derived from the tracked runs themselves, with no
hand-captured reference snapshots.
