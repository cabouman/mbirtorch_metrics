#!/usr/bin/env bash
# run_regression.sh — fire-on-change nightly regression driver for mbirtorch.
#
# Phase 1 (bootstrap, runs from wherever scrontab/launchd invokes it): source the node preamble
#   (proxy + modules), update (or clone) the PERSISTENT metrics clone at $WORK_DIR/metrics, and
#   re-exec ITS copy of this script — so harness/engine/wrapper updates on the remote are always used.
# Phase 2 (work, runs from the persistent metrics clone): for each tracked branch whose remote head
#   moved since last measured (git ls-remote vs metrics state/<plat>/), make a SHALLOW single-branch
#   clone of the mbirtorch tip, install it into the dedicated env, run its test suite, run the
#   engine (performance_tracking.py — gate + records + dashboard files), record results + the
#   measured SHA into the metrics clone, and push (non-fatal).
#
# Config: regression.env.  Exit 1 is a hard-gate regression.  Exit 2 means the night could not
# measure: a live run holds the lock, or the setup failed.  Either makes slurm mail a failure from the
# mbirtorch-nightly job; smaller setup and transport hiccups are WARNs.
#
# Trial knobs (production leaves all of them unset):
#   REG_SMOKE=1     a toy one-cell sweep into a temp directory, for plumbing checks
#   REG_NO_PUSH=1   write results and state locally, skip the commit and push
#   REG_FORCE=1     treat every tracked branch as changed, to re-measure an unmoved tip
#   REG_VENV=<dir>  use this existing venv instead of the dedicated conda env (see lib_env.sh)
#
# Watchdog knob (production leaves it unset):
#   REG_NO_WATCHDOG=1  skip the dependency-watch watchdog line (see its block below) — the
#                         one way to silence it without editing this file
set -uo pipefail
# Keep an INTERACTIVE terminal open on a nonzero exit so the message stays visible; a tty-less run
# (launchd/scrontab/slurm) skips the pause.  Exit 1 is a REGRESSION (an alert — the run completed),
# exit >=2 is a harness/setup error.
if [ -t 0 ]; then
  trap '_ec=$?;
    if [ "$_ec" -eq 1 ]; then
      echo; echo ">>> $(basename "$0"): regression(s) DETECTED (exit 1) — an alert, not a failure.  Press Enter to close."; read -r _ || true
    elif [ "$_ec" -ne 0 ]; then
      echo; echo ">>> $(basename "$0") exited with status $_ec (harness/setup error) — press Enter to close."; read -r _ || true
    fi' EXIT
fi
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$HERE/regression.env"
source "$HERE/lib_lock.sh"
log() { echo "[$(date '+%F %T')] $*"; }
LOCK="$WORK_DIR/.lock.d"

# An unattended cluster run writes its own dated log.  scron reuses one job id, so Slurm's
# nightly-<jobid>.log is overwritten every night, which is how the output of the run that stalled on
# 2026-12-08 was lost.  Slurm's file keeps only the line below, plus any error from before this point.
if [ -z "${REG_FRESH:-}" ] && [ -n "${SLURM_JOB_ID:-}" ] && [ ! -t 0 ] && [ ! -t 1 ]; then
  mkdir -p "$WORK_DIR"
  REG_LOG="$WORK_DIR/nightly-$(date '+%Y%m%d-%H%M%S').log"
  if : >>"$REG_LOG"; then
    log "this run's log: $REG_LOG"
    export REG_LOG
    exec >>"$REG_LOG" 2>&1
    log "job $SLURM_JOB_ID on $(hostname -s)"
  else unset REG_LOG; fi
fi

[ "${ENABLED:-0}" = "1" ] || { log "ENABLED=0 — nothing to do."; exit 0; }

# Node preamble (cluster: `module load` conda/cuda + export HTTPS_PROXY; absent on the Mac).
# SOURCED in BOTH phases — conda's shell function does not survive the phase-1->2 exec.
if [ -n "${PREAMBLE_FILE:-}" ] && [ -f "$PREAMBLE_FILE" ]; then
  # shellcheck disable=SC1090
  source "$PREAMBLE_FILE"
  set -uo pipefail   # re-assert in case the preamble changed shell options
fi

# ── Phase 1: bootstrap — lock, update/clone the persistent metrics clone, re-exec ─────────────
if [ -z "${REG_FRESH:-}" ]; then
  mkdir -p "$WORK_DIR"
  # Single-instance lock (lib_lock.sh).  It is $WORK_DIR-scoped, so it serialises runs of THIS
  # nightly against each other.  Another nightly on the same machine holds its lock in its own
  # WORK_DIR.  A lock left by a killed run is taken over.  A live one stops this run with exit 2,
  # so that Slurm mails a failure: a night that measured nothing must not look like a success.
  lock_acquire "$LOCK" || exit 2
  # Delete logs older than LOG_KEEP_DAYS: the dated nightly logs, and the probe, install and
  # engine logs beside them.  launchd's two files are excluded: they are open for this run.
  find "$WORK_DIR" -maxdepth 1 -type f -name '*.log' ! -name 'launchd.*' -mtime "+$((${LOG_KEEP_DAYS:-7} - 1))" -print -delete 2>/dev/null \
    | while IFS= read -r f; do log "deleted old log $(basename "$f")"; done
  MC="$WORK_DIR/metrics"
  # Clone into a new directory, and replace $MC only after that clone succeeds.  A failed clone
  # then leaves the existing clone in place.  The weekly cluster probe runs from $MC, so deleting
  # it before a clone that fails would also stop the probe.  When the cluster proxy stopped
  # answering on 2026-10-28, the old code deleted the clone, and no clone existed until one was
  # made by hand on 2026-11-01.
  replace_metrics_clone() {
    local new="$MC.new.$$"
    rm -rf "$new"
    if ! git clone --quiet "$METRICS_URL" "$new"; then
      rm -rf "$new"
      log "FATAL: clone metrics failed; the existing clone at $MC is unchanged."
      lock_release "$LOCK"; exit 2
    fi
    if ! { rm -rf "$MC" && mv "$new" "$MC"; }; then
      log "FATAL: could not move the new clone $new to $MC."
      lock_release "$LOCK"; exit 2
    fi
  }
  # A clone of a DIFFERENT repository must never be reused.  This directory was the mbirtorch
  # nightly's work dir while that nightly still lived in mbirjax_metrics, so an existing clone here
  # can point at the wrong origin.  Fetching into it would rebase this repository's work onto
  # another repository's history, and the re-exec below would then look for a wrapper that is not
  # there.  Replace it instead.
  MC_ORIGIN=""
  [ -d "$MC/.git" ] && MC_ORIGIN="$(git -C "$MC" remote get-url origin 2>/dev/null || true)"
  if [ ! -d "$MC/.git" ]; then
    log "cloning metrics -> $MC"
    replace_metrics_clone
  elif [ "${MC_ORIGIN%.git}" != "${METRICS_URL%.git}" ]; then
    log "metrics clone at $MC points at '${MC_ORIGIN:-<none>}', not '$METRICS_URL' — re-cloning."
    replace_metrics_clone
  else
    log "updating metrics clone (fetch + rebase) -> $MC"
    if ! { git -C "$MC" fetch -q origin && git -C "$MC" pull -q --rebase --autostash; }; then
      # A failed rebase stops partway.  Abort it so the old clone stays usable if the clone fails.
      git -C "$MC" rebase --abort 2>/dev/null || true
      log "metrics clone could not be updated — re-cloning."
      replace_metrics_clone
    fi
  fi
  exec env REG_FRESH=1 "$MC/tooling/regression/run_regression.sh"
fi

# ── Phase 2: work — running from the persistent metrics clone ─────────────────────────────────
trap 'lock_release "$LOCK"' EXIT
# Phase 1 comes from a checkout that nothing updates, so an older one may have left no owner record.
[ -f "$LOCK/owner" ] || lock_record "$LOCK"
METRICS_REPO="$(cd "$HERE/../.." && pwd)"        # = $WORK_DIR/metrics
HARNESS_DIR="$METRICS_REPO/tooling"

# Dedicated env (create if missing) + activate + harness deps; REG_VENV substitutes an
# existing venv for trial runs (see lib_env.sh).
# shellcheck disable=SC1091
source "$HARNESS_DIR/regression/lib_env.sh"
source "$HARNESS_DIR/regression/lib_ledger.sh"
reg_activate_env || exit $?

# Platform DECLARATION (nvidia-smi signal, no torch import).  The engine VERIFIES this claim
# against torch.cuda.is_available() and hard-aborts on disagreement — a GPU night on which CUDA
# cannot initialise becomes a loud failure, never a run silently filed under the other key.
# The lesson comes from the mbirjax nightly on 2026-07-21, which measured a whole GPU sweep on
# CPU and filed it under results/gpu/ with no other symptom.
PLAT="$(reg_plat)"
RES="$METRICS_REPO/results/$PLAT"; STATE="$METRICS_REPO/state/$PLAT"
mkdir -p "$RES" "$STATE"
log "platform=$PLAT env=${REG_VENV:-$CONDA_ENV} metrics=$METRICS_REPO"
LEDGER="$STATE/torch_ledger.txt"
CANARY_ON=0
case " ${DEP_CANARY_PLATFORMS:-gpu} " in *" $PLAT "*) [ "${DEP_CANARY_ENABLED:-0}" = "1" ] && CANARY_ON=1 ;; esac
# ── torch invariant: the env runs the ledger's newest validated torch, or the night does not run ─
# A restore that failed last night (rejection, walltime kill) is repaired here, and a repair that
# fails refuses to measure, so the env can never sit on a rejected torch unnoticed.
RUNS_ON="$(ledger_runs_on "$LEDGER")"
if [ -n "$RUNS_ON" ] && [ "${REG_SMOKE:-0}" != "1" ]; then
  _inst="$(reg_installed_torch)"
  if [ "$_inst" != "$RUNS_ON" ]; then
    log "torch invariant: env has torch '${_inst:-none}', the ledger says $RUNS_ON — re-pinning."
    if reg_pin_torch "$RUNS_ON" >"$WORK_DIR/pin_torch.log" 2>&1; then log "torch invariant: restored torch $RUNS_ON."
    else log "FATAL: could not restore torch $RUNS_ON (see $WORK_DIR/pin_torch.log) — refusing to measure."; exit 2; fi
  fi
fi

# Credential for unattended push (cluster), scoped to this repository only.
# GIT_TERMINAL_PROMPT=0 makes a missing credential fail fast instead of hanging the job.
export GIT_TERMINAL_PROMPT=0
if [ -n "${TOKEN_FILE:-}" ] && [ -f "$TOKEN_FILE" ]; then
  # RESET the helper list before adding ours.  git consults every configured credential.helper in
  # config order, system then global then local, and uses the FIRST credential returned.  A global
  # `credential.helper = store` reads ~/.git-credentials, which matches by HOST only, so its
  # github.com entry answers for every github.com request including this one.  On the cluster that
  # entry holds another repository's token, and the push fails with
  #     remote: Permission to cabouman/mbirtorch_metrics.git denied to <user>.
  # even though TOKEN_FILE holds a token that works.  An EMPTY first value resets the list, which
  # makes TOKEN_FILE the only helper for this repository.  Diagnosed 2026-08-24.
  git -C "$METRICS_REPO" config --local --replace-all credential.helper ""
  git -C "$METRICS_REPO" config --local --add credential.helper "store --file=$TOKEN_FILE"
fi

# ── Dependency-watch watchdog ─────────────────────────────────────────────────────────────────
# Design record: mbirtorch_plans/plans/torch_port/closed/python_matrix_nightly_check.md.
# THE WATCH is a scheduled GitHub Actions workflow in cabouman/mbirtorch.  It compares the CI
# Python test matrix and the torch floor against the Python versions torch publishes wheels for,
# and on a divergence it opens a ready-made pull request.  It can die without anyone noticing:
# GitHub disables a schedule after 60 days of repository quiet, scheduled runs are best-effort and
# can be skipped, and a failing scheduled run emails only whoever last touched the workflow file.
# None of those surfaces is watched daily, so "the watch found nothing" and "the watch is dead"
# look identical from the outside.
#
# THE WATCHDOG LINE is this nightly's independent second opinion.  It re-runs the watch's own
# checker (so detection is never reimplemented here), reads the repository's pull requests, and
# prints THREE FACTS SEPARATELY — the divergence, the pull-request state, the verdict — because a
# read that FAILED must never print as "no divergence".  Items the checker holds back (a Python
# version still waiting for a dependency's wheels, a torch rejection measured on older code, an
# entry in mbirtorch's .github/dependency-deferrals.json) are not a divergence; they are listed on
# the divergence line as "held".  Five verdicts:
#   quiet    no divergence; nothing for the watch to propose.
#   ok       a divergence, and its pull request is open or merged: the watch is working.
#   declined a divergence whose pull request was closed unmerged: the maintainers' answer.  It is
#            not an alarm.  To put an item off until a date, add it to the deferral file.
#   waiting  a divergence with no pull request, first seen less than WATCHDOG_ALARM_NIGHTS nights
#            ago: the watch confirms a divergence on two nights before it acts.
#   ALARM    a divergence with no pull request for WATCHDOG_ALARM_NIGHTS nights or more: the
#            watch is broken or disabled.
#   UNKNOWN  the watchdog itself could not read something.  Distinct from every verdict above.
#
# Read-only.  Its one piece of state is $WORK_DIR/watchdog_divergence, which records the branch
# name and the date a divergence was first seen, outside the metrics clone.  It fetches nothing but the checker script; --remote then makes the
# checker read the version file and pyproject straight from the public prerelease branch, so no
# mbirtorch checkout is needed — and on an unchanged night there is none.  It passes no --state:
# the two-night confirmation file is the Action's own business, and the watchdog reports what is
# true TONIGHT.  With no --state and no --act the checker writes nothing anywhere.  Both network
# reads are unauthenticated because the repository is public (the cluster reaches both through the
# preamble's HTTPS_PROXY, which curl and python's urllib each honour from the environment).
#
# FAILURE ISOLATION is absolute: every step is captured and no step is fatal, and every step that
# touches the network is hard-bounded — 10 s to fetch the checker, 90 s to run it (it reads PyPI
# for each dependency when a Python version is due), 10 s for the
# pull-request read, so 110 s is the worst case (measured at 40 s with a 30 s checker bound, the checker hung and the API
# host blackholed).  Nothing here can change this script's exit status or delay the nightly.
#
# It runs on the CLUSTER ONLY.  PLAT is the wrapper's own platform signal: gautschi's nightly is
# gpu and the Mac's is cpu, and Greg ruled the slurm jobs the more reliable host for
# the backstop.  REG_NO_WATCHDOG=1 silences it without an edit.
#
# Placement: UNCONDITIONAL, above the no-change exit.  A watch that only reported on nights when
# some branch happened to move would not be a watchdog.
# The checker's run-time bound, and how many nights a divergence may wait for its pull request.
# The watch confirms on two consecutive nights and runs after this nightly, so its pull request
# exists by the third night.
WATCHDOG_CHECKER_S=90
WATCHDOG_ALARM_NIGHTS=2
watchdog_line() {
  local tmp py ck url api slug sha out rc br detail torch_v raw code body cls tok
  local ck_pid waited why f_div f_pr verdict held seen first nights

  # WATCHDOG_CHECKER_URL / WATCHDOG_PR_API override the two endpoints; they exist so this block
  # can be exercised against a fixture without touching GitHub, and production leaves both unset.
  # The repository slug comes from MBIRTORCH_URL, so the watchdog always watches the same
  # repository this nightly measures.
  slug="$(printf '%s' "${MBIRTORCH_URL:-}" | sed -n 's#^https://github.com/\(.*\)\.git$#\1#p')"
  [ -n "$slug" ] || slug="cabouman/mbirtorch"
  url="${WATCHDOG_CHECKER_URL:-https://raw.githubusercontent.com/$slug/prerelease/ci/dependency_watch.py}"
  api="${WATCHDOG_PR_API:-https://api.github.com/repos/$slug/pulls}"

  tmp="$(mktemp -d 2>/dev/null)" || { log "watchdog: VERDICT UNKNOWN — no temp dir; the watchdog did not run."; return 0; }
  py="$(command -v python || command -v python3 || true)"

  # ── Fact 1: the divergence, from the watch's own checker ───────────────────────────────────
  ck="$tmp/dependency_watch.py"; sha="?"
  if [ -z "$py" ]; then
    f_div="UNKNOWN — no python on PATH to run the checker"
  elif ! curl -fsSL --max-time 10 "$url" -o "$ck" 2>"$tmp/curl.err"; then
    f_div="UNKNOWN — could not fetch the checker from $url ($(head -1 "$tmp/curl.err" 2>/dev/null || echo 'curl failed'))"
  else
    # Record WHICH checker ran: a watchdog that silently switched code is not a witness.
    if command -v sha256sum >/dev/null 2>&1; then sha="$(sha256sum "$ck" | cut -c1-12)"
    elif command -v shasum >/dev/null 2>&1;    then sha="$(shasum -a 256 "$ck" | cut -c1-12)"; fi
    # The checker's own network reads are urllib, not curl, so --max-time cannot reach them and
    # their 60 s-per-fetch timeout is well over this budget.  Bound it from outside instead: run
    # it in the background and kill it at WATCHDOG_CHECKER_S seconds.  Deliberately NOT `timeout`, which macOS does not
    # ship — a missing `timeout` would have removed the bound on exactly the host where a hang is
    # least expected and hardest to notice.  This poll needs nothing but bash, and it preserves
    # the checker's own exit status; 124 is kept as the killed-by-timeout code, as `timeout` uses.
    "$py" "$ck" --remote --json >"$tmp/checker.out" 2>&1 &
    ck_pid=$!; waited=0
    while kill -0 "$ck_pid" 2>/dev/null && [ "$waited" -lt "$WATCHDOG_CHECKER_S" ]; do sleep 1; waited=$((waited + 1)); done
    if kill -0 "$ck_pid" 2>/dev/null; then
      kill -9 "$ck_pid" 2>/dev/null; wait "$ck_pid" 2>/dev/null; rc=124
    else
      wait "$ck_pid"; rc=$?
    fi
    out="$(cat "$tmp/checker.out" 2>/dev/null)"
    br="$(printf '%s\n' "$out" | sed -n 's/^dependency-watch: DIVERGENCE -> branch //p' | head -1)"
    torch_v="$(printf '%s\n' "$out" | sed -n 's/^dependency-watch: torch \([^ ]*\) supports.*$/\1/p' | head -1)"
    detail="$(printf '%s\n' "$out" | awk '/^dependency-watch:   /{sub(/^dependency-watch: +/,""); printf "%s%s", s, $0; s="; "}')"
    held="$(printf '%s\n' "$out" | awk '/^dependency-watch: held: /{sub(/^dependency-watch: held: /,""); printf "%s%s", s, $0; s="; "}')"
    if [ "$rc" -ne 0 ]; then
      # 124 is the kill above; anything else is the checker's own failure (its "VERSION FILE NOT
      # READ" path exits 1 for exactly this reason).  Report the last line it managed to print.
      if [ "$rc" = "124" ]; then why="timed out after $WATCHDOG_CHECKER_S s"
      else why="$(printf '%s\n' "$out" | grep -v '^$' | tail -1)"; fi
      f_div="UNKNOWN — the checker exited $rc (${why:-no output})"
    elif [ -n "$br" ]; then
      f_div="DUE on branch $br (torch ${torch_v:-?}; $detail${held:+; held: $held})"
    elif printf '%s\n' "$out" | grep -q '^dependency-watch: verdict UNKNOWN'; then
      # The checker read the index and the matrix but not the torch ledger: the Python part is
      # checked, the torch floor and exclusions are not.  Not "no divergence".
      f_div="UNKNOWN — $(printf '%s\n' "$out" | sed -n 's/^dependency-watch: verdict UNKNOWN *//p' | head -1)"
    elif printf '%s\n' "$out" | grep -q '^dependency-watch: verdict none'; then
      f_div="none (torch ${torch_v:-?}; nothing to propose${held:+; held: $held})"
    else
      # The checker succeeded but said neither thing — its output shape changed under us.  This is
      # the case the three-facts rule exists for: it is NOT "no divergence".
      f_div="UNKNOWN — the checker reported neither a divergence nor 'verdict none'"
    fi
  fi

  # ── Fact 2: the pull-request state, from the public API ────────────────────────────────────
  # No -f: a 403 rate-limit or a 404 still has a readable body, and its message is reported as
  # itself.  The body and the status code come back in one call, newline-separated.
  cat >"$tmp/prs.py" <<'PY'
# Classify the repository's pull requests for the watchdog line.  Reads the API's JSON array on
# stdin; argv is the divergence's branch ("" when there is none) and the automated-branch prefix.
# Prints one line, "<token>|<human text>".
import json, sys
branch, prefix = sys.argv[1], sys.argv[2]
try:
    prs = json.load(sys.stdin)
    if not isinstance(prs, list):
        why = prs.get("message", "not a list") if isinstance(prs, dict) else "not a list"
        raise ValueError(why)
except Exception as e:
    print("unreadable|the pull-request list did not parse (%s)" % e)
    raise SystemExit(0)

def ref(p):
    return str((p.get("head") or {}).get("ref", ""))

def state(p):
    if p.get("merged_at"):
        return "MERGED"
    return "OPEN" if p.get("state") == "open" else "CLOSED UNMERGED"

def describe(ps):
    return ", ".join("#%d %s (%s)" % (p["number"], ref(p), state(p)) for p in ps)

read = "%d pull request%s read" % (len(prs), "" if len(prs) == 1 else "s")
if len(prs) >= 100:
    read += " (the 100 newest only; older ones were not read)"
auto = [p for p in prs if ref(p).startswith(prefix)]
# The plan's duplicate rule keys on the pull request, not the branch: merged or open means the
# watch acted, so prefer those over a closed one when a branch has several.
rank = {"MERGED": 0, "OPEN": 1, "CLOSED UNMERGED": 2}
mine = sorted((p for p in auto if branch and ref(p) == branch), key=lambda p: rank[state(p)])
if mine:
    p = mine[0]
    s = state(p)
    tok = {"MERGED": "merged", "OPEN": "open", "CLOSED UNMERGED": "closed"}[s]
    print("%s|%s; #%d for %s is %s" % (tok, read, p["number"], branch, s))
elif branch:
    others = describe(auto)
    tail = ("; other %s branches: " % prefix) + others if others else ""
    print("none|%s; NO pull request for %s%s" % (read, branch, tail))
else:
    listed = describe(auto)
    tail = ("%s pull requests: " % prefix) + listed if listed else "none on a %s branch" % prefix
    print("n/a|%s; %s" % (read, tail))
PY
  tok="unreadable"
  if [ -z "$py" ]; then
    f_pr="UNKNOWN — no python on PATH to parse the pull-request list"
  else
    raw="$(curl -sS --max-time 10 -H 'Accept: application/vnd.github+json' -w '\n%{http_code}' \
             "$api?state=all&per_page=100&sort=created&direction=desc" 2>&1)"; rc=$?
    code="${raw##*$'\n'}"; body="${raw%$'\n'*}"
    if [ "$rc" -ne 0 ]; then
      f_pr="UNKNOWN — the pull-request read failed: curl exited $rc ($(printf '%s' "$raw" | head -1))"
    elif [ "$code" != "200" ]; then
      f_pr="UNKNOWN — the pull-request read failed: HTTP $code from $api"
    else
      cls="$(printf '%s' "$body" | "$py" "$tmp/prs.py" "${br:-}" "nightly/" 2>&1)"
      case "$cls" in
        *"|"*) tok="${cls%%|*}"; f_pr="${cls#*|}" ;;
        *)     f_pr="UNKNOWN — the pull-request read could not be classified ($cls)" ;;
      esac
      [ "$tok" = "unreadable" ] && f_pr="UNKNOWN — the pull-request read failed: $f_pr"
    fi
  fi

  # ── Fact 3: the verdict ────────────────────────────────────────────────────────────────────
  case "$f_div" in
    UNKNOWN*) verdict="UNKNOWN — the watchdog could not check tonight; the watch's health is unproven, which is NOT the same as healthy." ;;
    none*)    rm -f "$WORK_DIR/watchdog_divergence" 2>/dev/null   # a later divergence starts its own count
              case "$f_pr" in
                UNKNOWN*) verdict="UNKNOWN — no divergence was found, but the pull-request read failed, so a suppressed one cannot be ruled out." ;;
                *)        verdict="quiet — no divergence tonight, so the watch has nothing to propose." ;;
              esac ;;
    *)        case "$tok" in
                open|merged) verdict="ok — a divergence, and its pull request is open or merged: the watch is working." ;;
                closed)      verdict="declined — the pull request for this divergence was closed unmerged.  To revisit it on a date, add it to .github/dependency-deferrals.json in $slug." ;;
                none)        # How many nights this branch has been due, from the first night seen.
                             seen="$WORK_DIR/watchdog_divergence"
                             first="$(awk -v b="$br" '$1==b {print $2}' "$seen" 2>/dev/null)"
                             [ -n "$first" ] || { first="$(date +%F)"; printf '%s %s\n' "$br" "$first" >"$seen" 2>/dev/null; }
                             nights="$(( ( $(date +%s) - $(date -d "$first" +%s 2>/dev/null || date -j -f %F "$first" +%s 2>/dev/null || date +%s) ) / 86400 ))"
                             if [ "$nights" -lt "$WATCHDOG_ALARM_NIGHTS" ]; then
                               verdict="waiting — a divergence first seen $first, with no pull request yet: the watch acts after its two-night confirmation."
                             else
                               verdict="ALARM (no pull request) — a divergence due since $first with no pull request: the watch is broken or disabled.  Check the dependency_watch workflow's runs in $slug."
                             fi ;;
                *)           verdict="UNKNOWN — a divergence was found, but the pull-request read failed, so it is not known whether the watch acted." ;;
              esac ;;
  esac

  log "watchdog: checker $url @ sha256 $sha"
  log "watchdog: divergence: $f_div"
  log "watchdog: pull requests: $f_pr"
  log "watchdog: VERDICT $verdict"
  rm -rf "$tmp"
  return 0
}

if [ "${REG_NO_WATCHDOG:-0}" = "1" ]; then
  log "watchdog: skipped (REG_NO_WATCHDOG=1) — no verdict tonight."
elif [ "$PLAT" != "gpu" ]; then
  log "watchdog: not run on $PLAT — the cluster (gpu) nightly owns it."
else
  # The `|| true` is belt to the function's own braces: the watchdog can never fail the nightly.
  watchdog_line || true
fi

# ── torch-release watch (best-effort, NON-FATAL, runs every night even on no-change) ──────────
# Warn when a torch newer than TORCH_LAST_REVIEWED ships, so a release that changes performance
# gets re-tested with measure_one_cell.py instead of riding in silently on the next clean install.
# The companion --headroom line says whether that newer torch can even install on this env's
# Python.  Both are captured rather than only printed, so the notify email below can carry them.
# This block sits BEFORE the no-change exit, so it fires regardless of branch activity.
ENV_PY="$(python -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null || echo "")"
TORCHWATCH=""; HEADROOM=""
# TORCH_LAST_REVIEWED left empty means "the ledger's newest version" (validated, rejected or
# unavailable alike), so the line quiets itself once the canary has reacted to a release.
[ -n "${TORCH_LAST_REVIEWED:-}" ] || TORCH_LAST_REVIEWED="$(ledger_newest "$LEDGER")"
if [ -n "${TORCH_LAST_REVIEWED:-}" ] && [ -f "$HERE/check_torch_release.py" ]; then
  TORCHWATCH="$(python "$HERE/check_torch_release.py" "$TORCH_LAST_REVIEWED" 2>/dev/null || true)"
  # Diagnose headroom ONLY when a newer torch exists, so bumping TORCH_LAST_REVIEWED quiets both
  # lines.  An already-reviewed, held-back torch does not nag nightly, and the pair re-appears the
  # moment a genuinely new torch ships.
  if [ -n "$TORCHWATCH" ]; then
    log "$TORCHWATCH"
    HEADROOM="$(python "$HERE/check_torch_release.py" --headroom "$ENV_PY" 2>/dev/null || true)"
    [ -n "$HEADROOM" ] && log "$HEADROOM"
  fi
fi

# ── Change detection via ls-remote (don't clone mbirtorch unless something moved) ──────────────
# EMPTY-ARRAY EXPANSION.  macOS ships bash 3.2, where `"${arr[@]}"` on an EMPTY array raises
# "unbound variable" under `set -u` and aborts the script; `${#arr[@]}` is safe, and bash 4.4 and
# later are safe both ways.  Every expansion of an array that can be empty therefore uses the
# `${arr[@]+"${arr[@]}"}` form, which expands to nothing when the array is empty.  This is not
# hypothetical: the same construct aborted the mbirjax macOS nightly on every run from 2026-08-18,
# and the only symptom was a log that stopped mid-run.
CHANGED_BR=()
for BR in ${TRACKED_BRANCHES[@]+"${TRACKED_BRANCHES[@]}"}; do
  SHA="$(git ls-remote "$MBIRTORCH_URL" "refs/heads/$BR" 2>/dev/null | awk '{print $1}')"
  [ -n "$SHA" ] || { log "skip $BR: not found on remote."; continue; }
  SLUG="${BR//\//_}"
  LAST="$(cat "$STATE/$SLUG" 2>/dev/null || true)"
  if [ "$SHA" = "$LAST" ] && [ "${REG_FORCE:-0}" != "1" ]; then
    log "$BR @ ${SHA:0:8}: unchanged — skip."
  else
    [ -n "$LAST" ] && WAS="${LAST:0:8}" || WAS="none"
    if [ "$SHA" = "$LAST" ]; then
      log "$BR @ ${SHA:0:8}: unchanged but REG_FORCE=1 — re-measuring."
    else
      log "$BR @ ${SHA:0:8}: CHANGED (was $WAS)."
    fi
    CHANGED_BR+=("$BR")
  fi
done

# ── Dependency canary: a NEW torch counts as a change ─────────────────────────────────────────
# Guarded by DEP_CANARY_ENABLED and DEP_CANARY_PLATFORMS.  The candidate is what the PINNED WHEEL
# INDEX would install; PyPI's newest matters only when the index lags it, which becomes an
# `unavailable` ledger line and a mail.  A candidate is NEW while its latest ledger line is neither
# `validated` nor `rejected` (missing, candidate, unavailable all re-fire, so a night killed between
# the candidate line and the verdict is retried; the old torch_seen files are retired).  The env is
# upgraded FIRST, the release counts only when the installed torch IS the candidate, and the verdict
# run further down decides BEFORE any other branch is measured.  Design record: the plans repo's
# plans/mbirtorch_metrics/torch_version_policy_plan.md.
NEW_TORCH=0; TORCH_EFFECTIVE=0; FULL_REFRESH=0; DEP_GEN=""; FULL_GEN=""; RAN_TORCH_STEP=0
BUILD_STEP=0; BUILD_EFFECTIVE=0; IDX_BUILD=""; INST_BUILD=""
PYPI_TORCH=""; IDX_TORCH=""; CANDIDATE=""; CANARY=""; CANARY_PREV=""; CANARY_TIP=""; CANARY_ADDED=0
LEDGER_DIRTY=0; LEDGER_ALERT=""
_newer() { [ "$1" != "$2" ] && [ "$(printf '%s\n%s\n' "$1" "$2" | _ledger_vsort_desc | head -1)" = "$1" ]; }
if [ "$CANARY_ON" = "1" ] && [ -f "$HERE/check_torch_release.py" ]; then
  CANARY="${DEP_CANARY_BRANCH:-main}"; _g="$(cat "$STATE/depgen" 2>/dev/null || echo 0)"
  PYPI_TORCH="$(python "$HERE/check_torch_release.py" --print-latest 2>/dev/null || true)"
  IDX_TORCH="$(reg_index_newest_torch)"
  CANDIDATE="${IDX_TORCH:-$PYPI_TORCH}"
  if [ -n "$PYPI_TORCH" ] && [ -n "$IDX_TORCH" ] && _newer "$PYPI_TORCH" "$IDX_TORCH"; then
    if ledger_append "$LEDGER" "$PYPI_TORCH" unavailable "index=$(reg_torch_index) index-newest=$IDX_TORCH python=$ENV_PY"; then
      LEDGER_DIRTY=1
      LEDGER_ALERT="torch $PYPI_TORCH is on PyPI but the pinned wheel index ($(reg_torch_index)) stops at $IDX_TORCH: TORCH_INDEX_URL_$PLAT in run_configs.env may need to move (check the driver's CUDA ceiling in the cluster probe's facts first).  Ledger: $LEDGER"
    fi
  fi
  # A CUDA build change comes first.  When the pinned index serves another build than the installed
  # torch's (TORCH_INDEX_URL_<plat> moved from cu130 to cu132, say), tonight reinstalls the SAME
  # torch version from the new index and measures the canary branch under it (build-step).  The
  # CUDA build and the torch version then change on different nights, so each comparison changes
  # one thing.  A newer torch on the new index waits for the next night.  state/<plat>/build_pending
  # holds "<old build> <new build>" from the reinstall until the build step has an outcome, so a
  # night whose build step could not clone or install retries the step the next night.
  IDX_BUILD="$(reg_index_build)"; INST_BUILD="$(reg_installed_build)"
  _pending="$(cat "$STATE/build_pending" 2>/dev/null || true)"
  if [ -n "$RUNS_ON" ] && [ -n "$IDX_BUILD" ] && [ -n "$INST_BUILD" ] && [ "${REG_SMOKE:-0}" != "1" ] \
     && { [ "$IDX_BUILD" != "$INST_BUILD" ] || [ "${_pending#* }" = "$IDX_BUILD" ]; }; then
    BUILD_STEP=1
    if [ "$IDX_BUILD" = "$INST_BUILD" ]; then   # reinstalled on an earlier night; measure it now
      BUILD_EFFECTIVE=1; INST_BUILD="${_pending%% *}"
      log "dep-canary: the build step for torch $RUNS_ON +$INST_BUILD -> +$IDX_BUILD had no outcome yet — retrying it tonight."
    else
      log "dep-canary: the env runs torch $RUNS_ON+$INST_BUILD, but the pinned index serves $IDX_BUILD — reinstalling torch $RUNS_ON+$IDX_BUILD ..."
    fi
    if [ "$BUILD_EFFECTIVE" = "1" ]; then
      :
    elif reg_rebuild_torch "$RUNS_ON" >"$WORK_DIR/rebuild_torch.log" 2>&1; then
      BUILD_EFFECTIVE=1; echo "$INST_BUILD $IDX_BUILD" >"$STATE/build_pending"
      log "dep-canary: env now runs torch $RUNS_ON+$IDX_BUILD; the build step measures it tonight, and a newer torch waits for tomorrow."
    else
      _inst="$(reg_installed_torch)+$(reg_installed_build)"
      log "dep-canary: the reinstall did not land torch $RUNS_ON+$IDX_BUILD (env has $_inst; see $WORK_DIR/rebuild_torch.log) — no build step tonight; it is retried tomorrow."
      LEDGER_ALERT="${LEDGER_ALERT:+$LEDGER_ALERT  }torch $RUNS_ON could not be reinstalled as the $IDX_BUILD build from $(reg_torch_index) (the env has $_inst; see $WORK_DIR/rebuild_torch.log).  The canary tests no newer torch until this build change lands.  To undo the build change, move TORCH_INDEX_URL_$PLAT back in action_scripts/run_configs.env."
      if [ "$(reg_installed_torch)" != "$RUNS_ON" ]; then   # hold the invariant
        if reg_pin_torch "$RUNS_ON" >>"$WORK_DIR/rebuild_torch.log" 2>&1; then log "dep-canary: env held at torch $RUNS_ON."
        else log "FATAL: env left on torch $(reg_installed_torch) and could not restore $RUNS_ON — refusing to measure."; exit 2; fi
      fi
    fi
  fi
  # A rejection holds only for the canary-branch commit it was measured on.  When the branch has
  # moved and its new tip already has a record under the torch the env runs on, the rejected
  # candidate becomes a candidate again, so tonight's verdict run measures it on the current code.
  # A tip with no record yet waits one night: the loop below records it first, which gives the
  # verdict run a baseline on the same code.  mbirtorch's dependency watch does not propose an
  # exclusion from a rejection on an older commit.
  if [ -n "$CANDIDATE" ] && [ "$(ledger_state "$LEDGER" "$CANDIDATE")" = "rejected" ] && [ "${REG_SMOKE:-0}" != "1" ]; then
    _rej="$(ledger_latest_lines "$LEDGER" | awk -v v="$CANDIDATE" '$1==v' \
            | grep -oE '_[0-9a-f]{8}_g[0-9]+\.yaml' | head -1 | cut -c2-9)"
    _tip="$(git ls-remote "$MBIRTORCH_URL" "refs/heads/$CANARY" 2>/dev/null | awk '{print $1}')"
    _measured="$(cat "$STATE/${CANARY//\//_}" 2>/dev/null || true)"
    if [ -n "$_rej" ] && [ -n "$_tip" ] && [ "${_tip:0:8}" != "$_rej" ]; then
      if [ "$_measured" = "$_tip" ]; then
        if ledger_append "$LEDGER" "$CANDIDATE" candidate "remeasure: rejected on $CANARY $_rej, now at ${_tip:0:8} python=$ENV_PY"; then
          LEDGER_DIRTY=1
          log "dep-canary: torch $CANDIDATE was rejected on $CANARY @ $_rej; $CANARY is now at ${_tip:0:8}, so the canary measures it again tonight."
        fi
      else
        log "dep-canary: torch $CANDIDATE was rejected on $CANARY @ $_rej; it is measured again once $CANARY @ ${_tip:0:8} has a record."
      fi
    fi
  fi
  _st="$(ledger_state "$LEDGER" "$CANDIDATE")"
  if [ -n "$CANDIDATE" ] && [ "$CANDIDATE" != "$RUNS_ON" ] && [ "$_st" != "validated" ] && [ "$_st" != "rejected" ]; then
    if [ "$BUILD_STEP" = "1" ]; then log "dep-canary: torch $CANDIDATE waits until the build change is measured."
    else NEW_TORCH=1; fi
  fi
  # A new torch is judged against the canary branch's newest run.  After a change of the test sizes,
  # that run lacks the new tests.  Tonight then measures the branch under the ledger's torch, and the
  # new torch waits for the next night.  The loop measures the branch when its tip moved, and the
  # full refresh does so otherwise.
  if [ "$NEW_TORCH" = "1" ]; then
    _missing="$(python "$HERE/canary_checks.py" baseline "$RES/${CANARY//\//_}" "$PLAT")" \
      || log "dep-canary: WARN could not check the tests of the newest run of $CANARY."
    if [ -n "$_missing" ]; then
      NEW_TORCH=0
      log "dep-canary: torch $CANDIDATE waits, because the newest run of $CANARY lacks tests of the present sweep: $(echo $_missing)."
      case " ${CHANGED_BR[*]+"${CHANGED_BR[*]}"} " in *" $CANARY "*) ;; *) FULL_REFRESH=1 ;; esac
    fi
  fi
  _last="$(cat "$STATE/last_full_refresh" 2>/dev/null || echo 0)"
  _now="$(date +%s)"
  _days="${DEP_FULL_REFRESH_DAYS:-14}"
  [ "$(( (_now - _last) / 86400 ))" -ge "$_days" ] && FULL_REFRESH=1
  if [ "$NEW_TORCH" = "1" ] && [ "${REG_SMOKE:-0}" != "1" ]; then
    log "dep-canary: torch $CANDIDATE is the index's newest (ledger: ${_st:-none}; PyPI ${PYPI_TORCH:-?}) — upgrading in ${REG_VENV:-$CONDA_ENV} ..."
    if reg_upgrade_torch >"$WORK_DIR/upgrade_torch.log" 2>&1 && [ "$(reg_installed_torch)" = "$CANDIDATE" ]; then
      TORCH_EFFECTIVE=1
      ledger_append "$LEDGER" "$CANDIDATE" candidate "index python=$ENV_PY" && LEDGER_DIRTY=1
      log "dep-canary: env now runs torch $CANDIDATE (candidate); the verdict run decides tonight."
    else
      _inst="$(reg_installed_torch)"
      log "dep-canary: the upgrade did not land torch $CANDIDATE (env has ${_inst:-none}; see $WORK_DIR/upgrade_torch.log) — no verdict tonight, retry tomorrow."
      if [ -n "$RUNS_ON" ] && [ "${_inst:-}" != "$RUNS_ON" ]; then   # hold the invariant
        if reg_pin_torch "$RUNS_ON" >>"$WORK_DIR/upgrade_torch.log" 2>&1; then log "dep-canary: env held at torch $RUNS_ON."
        else log "FATAL: env left on torch ${_inst:-none} and could not restore $RUNS_ON — refusing to measure."; exit 2; fi
      fi
    fi
  fi
  # The full refresh measures the canary tip.  On a night with a new torch or a build change, the
  # verdict run or the build step (or the loop, when the tip moved) measures that tip under the same
  # generation number, so one record would replace the other.  The refresh therefore waits for a
  # night without either.
  { [ "$TORCH_EFFECTIVE" = "1" ] || [ "$BUILD_EFFECTIVE" = "1" ]; } && FULL_REFRESH=0
  if [ "$TORCH_EFFECTIVE" = "1" ] || [ "$BUILD_EFFECTIVE" = "1" ] || [ "$FULL_REFRESH" = "1" ]; then
    DEP_GEN="$(( _g + 1 ))"; FULL_GEN="$DEP_GEN"
    CANARY_TIP="$(git ls-remote "$MBIRTORCH_URL" "refs/heads/$CANARY" 2>/dev/null | awk '{print $1}')"
    CANARY_PREV="$(cat "$STATE/${CANARY//\//_}" 2>/dev/null || true)"
    # Both changed: a new torch (or build) AND a moved canary tip.  The verdict run (or the build
    # step) measures the PREVIOUS tip under the new torch, which isolates the dependency; the loop
    # then measures the new tip.
    { [ "$TORCH_EFFECTIVE" = "1" ] || [ "$BUILD_EFFECTIVE" = "1" ]; } && [ -n "$CANARY_PREV" ] && \
      [ -n "$CANARY_TIP" ] && [ "$CANARY_PREV" != "$CANARY_TIP" ] && RAN_TORCH_STEP=1
    log "dep-canary: TORCH_EFFECTIVE=$TORCH_EFFECTIVE BUILD=$BUILD_EFFECTIVE FULL=$FULL_REFRESH  gen=$DEP_GEN  prev=${CANARY_PREV:0:8} tip=${CANARY_TIP:0:8}"
    if [ "$TORCH_EFFECTIVE" = "1" ]; then   # keep the night alive for the verdict run
      _in=0; for _b in ${CHANGED_BR[@]+"${CHANGED_BR[@]}"}; do [ "$_b" = "$CANARY" ] && _in=1; done
      [ "$_in" = "0" ] && [ -n "$CANARY_TIP" ] && { CHANGED_BR+=("$CANARY"); CANARY_ADDED=1; }
    fi
  fi
fi

# Proceed when a branch changed, the canary has a step to run, the ledger gained a line that must
# be published, or the canary has an alert to mail.  An `unavailable` written on a quiet night
# would otherwise never be committed, and a failed build reinstall would never be mailed.
if [ "${#CHANGED_BR[@]}" -eq 0 ] && [ "$FULL_REFRESH" != "1" ] && [ "$BUILD_EFFECTIVE" != "1" ]; then
  if [ "$LEDGER_DIRTY" = "1" ]; then
    log "no tracked branch changed — publishing the ledger only."
  elif [ -n "$LEDGER_ALERT" ]; then
    log "no tracked branch changed — mailing the dep-canary alert only."
  else
    log "no tracked branch changed — done."; exit 0
  fi
fi

DATE="$(date '+%Y%m%d')"
# Engine output that means the run left no usable record.  The setup marker names the setup
# worker: a failed automatic-device-choice check prints "the auto-choice worker produced no
# result", but that run still writes its record, so it is a gate failure (exit 1), not an abort.
ENGINE_ABORT_RE="MEASUREMENT TIMED OUT|setup worker produced no result|CUDA error|CUDA_ERROR|PLATFORM MISMATCH|DEVICE PIN FAILED"
export REG_WORKER_TIMEOUT_MIN="${MEASUREMENT_TIMEOUT_MIN:-}"   # the engine's limit on each worker
GATE_FAIL=0
TEST_FAIL=0
# Alert email: accumulate per-branch hard-gate items + test failures, sent ONCE at the end.  The
# exit code, and therefore slurm's --mail-type=FAIL mail, tracks GATE_FAIL only.  A test-only
# failure emails its detail WITHOUT flipping the exit code.
ALERT_BODY="$(mktemp)"
# The engine adds text to this file when mbirtorch's memory estimate is too low.  The text is mailed.
# It does not count as a failure.
export REG_ESTIMATE_MAIL="$(mktemp)"
MAIL_TO="${REG_MAIL_TO:-buzzard@purdue.edu}"

# measure_commit: run the engine for ONE (branch, sha) at a given dependency generation and reason.
# This is the vehicle for the canary steps that are not the plain per-branch loop below, which are
# the torch step on the PREVIOUS canary tip and the full-dependency refresh.  It clones that exact
# sha into a throwaway directory, fetching it directly when it is older than the tip, installs it,
# runs the engine, and cleans up.  It runs no tests and writes no branch state; the caller owns
# those.  It returns the engine's exit code.
measure_commit() {   # $1=branch $2=sha $3=outdir $4=dep_gen $5=reason $6=upgrade(none|full) [$7=tests 0|1] [$8=engine log]
  local _br="$1" _sha="$2" _out="$3" _dg="$4" _reason="$5" _upg="${6:-none}" _tests="${7:-0}" _elog="${8:-}" _rc=0
  local _wt="$WORK_DIR/canary_${_br//\//_}_${_sha:0:8}"; rm -rf "$_wt"
  MC_ENGINE_RC=""; MC_ABORTED=0; MC_WARN=0; MC_WARN_PERF=0; MC_TESTS_OK=""; MC_RUN=""   # the step's outcome
  if ! git clone --quiet --depth 1 --branch "$_br" --single-branch "$MBIRTORCH_URL" "$_wt"; then
    log "  dep-canary: clone of $_br failed — skip step."; rm -rf "$_wt"; return 2; fi
  if [ "$(git -C "$_wt" rev-parse HEAD)" != "$_sha" ]; then   # older than the tip -> fetch that commit
    if ! { git -C "$_wt" fetch --quiet --depth 1 origin "$_sha" && git -C "$_wt" checkout --quiet "$_sha"; }; then
      log "  dep-canary: could not check out ${_sha:0:8} of $_br — skip step."; rm -rf "$_wt"; return 2; fi
  fi
  local _ilog="$WORK_DIR/install_canary_${_br//\//_}.log"
  if [ "$_upg" = "full" ]; then
    reg_upgrade_all "$_wt" "$(reg_installed_torch)" >"$_ilog" 2>&1 || log "  dep-canary: WARN full upgrade issue (see $_ilog)."
  elif ! reg_install_lib "$_wt" >"$_ilog" 2>&1; then
    log "  dep-canary: install of ${_sha:0:8} failed (see $_ilog) — skip step."; rm -rf "$_wt"; return 2; fi
  mkdir -p "$_out"
  if [ "$_tests" = "1" ] && [ "${RUN_TESTS:-0}" = "1" ]; then
    if canary_run_suite "$_wt" "$_out/tests_${PLAT}_${DATE}_${_reason}.txt" "$_br @ ${_sha:0:8} ($_reason, torch $(reg_installed_torch))"; then MC_TESTS_OK=1; else MC_TESTS_OK=0; fi
  fi
  [ -n "$_elog" ] || _elog="$(mktemp)"
  REG_LIB_ROOT="$_wt" REG_OUT_DIR="$_out" REG_DATE="$DATE" REG_GATE=1 REG_RUN_TAG="$_br" \
    REG_PLATFORM="$PLAT" REG_SKIP_TESTS=1 REG_DEP_GEN="$_dg" REG_RUN_REASON="$_reason" \
    REG_TORCH_AVAILABLE="$PYPI_TORCH" REG_DEVICE_COUNTS="${DEVICE_COUNTS:-1}" \
    REG_MEM_GATE_WINDOW="${MEM_GATE_WINDOW:-}" \
    python "$HARNESS_DIR/scaling_tests/performance_tracking.py" 2>&1 | tee "$_elog"
  _rc="${PIPESTATUS[0]}"
  MC_ENGINE_RC="$_rc"
  grep -qaE "$ENGINE_ABORT_RE" "$_elog" 2>/dev/null && MC_ABORTED=1
  grep -qa "GATE: WARN" "$_elog" 2>/dev/null && MC_WARN=1
  # A WARN counts against the release only when a soft line reports a PERFORMANCE change (time,
  # speedup, memory) against the prior.  "new cell, no baseline" and "gained sharding" notes are
  # informational: the trial of 2026-09-03 rejected torch 2.14.0 on eighteen new-cell notes left
  # by a widened sweep, which is exactly the false rejection this distinction prevents.
  MC_WARN_PERF=0
  if grep -aE '^[[:space:]]*warn[[:space:]]' "$_elog" 2>/dev/null | grep -avE 'new cell|no baseline|gained sharding|gained banding' \
       | grep -qaE '[[:space:]](time|speedup|mem)[[:space:]]'; then MC_WARN_PERF=1; fi
  # The run file, from the engine's own output.  It stays empty when the engine wrote none.
  MC_RUN="$(sed -n 's/^Output written to: //p' "$_elog" 2>/dev/null | tail -1)"
  rm -rf "$_wt"; return "$_rc"
}

# canary_run_suite WT LOG LABEL : the mbirtorch suite for a canary step, by the loop's rules (crash
# markers count as failure); appends to ALERT_BODY; returns 0 ok, 1 failures, 2 crashed.
canary_run_suite() {
  local _wt="$1" _tlog="$2" _label="$3" _trc _crashed _np
  _np=$([ "$PLAT" = "gpu" ] && echo 4 || echo 8)
  log "dep-canary: running the mbirtorch suite for $_label (xdist -n $_np) -> $(basename "$_tlog") ..."
  if [ -f "$_wt/dev_scripts/run_tests.sh" ]; then
    ( cd "$_wt/dev_scripts" && PYTEST_NPROC="$_np" bash run_tests.sh ) 2>&1 | tee "$_tlog"
  else
    ( cd "$_wt" && python -m pytest tests -ra -n "$_np" ) 2>&1 | tee "$_tlog"
  fi
  _trc="${PIPESTATUS[0]}"
  if grep -qaE "maximum crashed workers reached|Fatal Python error|INTERNALERROR|node down" "$_tlog" 2>/dev/null; then _crashed=1; else _crashed=0; fi
  if [ "$_trc" -eq 0 ] && [ "$_crashed" -eq 0 ]; then log "dep-canary: tests done."; return 0; fi
  TEST_FAIL=1
  { echo "### dep-canary $_label — $([ "$_crashed" = 1 ] && echo 'TEST RUN CRASHED' || echo 'TEST FAILURES')"
    grep -aE "^FAILED |[0-9]+ (failed|error)|maximum crashed workers reached|Fatal Python error|node down|INTERNALERROR" "$_tlog" | sort -u | tail -20
    echo; } >>"$ALERT_BODY"
  if [ "$_crashed" = 1 ]; then return 2; else return 1; fi
}

# (The torch upgrade happened in the canary block above, BEFORE the decision to measure.)
# ── dep-canary: the verdict run, BEFORE the branch loop ─────────────────────────────────────
# One measurement of the canary branch under the candidate torch decides.  With an unmoved tip it
# IS the tip under the new torch (torch-step); with a moved tip it is the PREVIOUS tip, so the
# dependency is isolated and the loop below measures the new tip as the code step.
#
# Failing tests, a crash, a wrong result or a lost sharded path rejects the torch version at once.  A
# warning about time or memory does not, because one run in unchanged conditions can give one.  The
# version then stays a candidate: the ledger line names the run, and the run is set aside under
# unconfirmed/.  The next night measures the version again, and it is rejected when the same test
# gives the same warning again.  Other warnings start a new first night.  A warning about speedup
# never rejects.
#
# Every outcome except a validation restores the ledger's torch, sets the verdict run aside, and
# untags the night, so no other branch is ever measured under a torch the ledger does not hold as
# validated.
CANARY_ELOG="$WORK_DIR/canary_engine.log"
if [ "$TORCH_EFFECTIVE" = "1" ] && [ "${REG_SMOKE:-0}" != "1" ]; then
  _sha="$CANARY_TIP"; _reason="torch-step"
  [ "$RAN_TORCH_STEP" = "1" ] && _sha="$CANARY_PREV"
  # The run of the first night, when the ledger's line for this candidate names one.
  _first="$RES/${CANARY//\//_}/unconfirmed/$(ledger_run_file "$LEDGER" "$CANDIDATE")"
  [ -f "$_first" ] || _first=""
  log "dep-canary: verdict run — $CANARY @ ${_sha:0:8} under torch $CANDIDATE ($_reason, gen $DEP_GEN${_first:+; second night after $(basename "$_first")})."
  _rc=0; measure_commit "$CANARY" "$_sha" "$RES/${CANARY//\//_}" "$DEP_GEN" "$_reason" none 1 "$CANARY_ELOG" || _rc=$?
  _inst="$(reg_installed_torch)"; _why=""; _outcome=1; _warned=""; _repeated=""
  if [ -z "$MC_ENGINE_RC" ]; then
    _outcome=0
    log "dep-canary: NO OUTCOME (setup rc=$_rc: clone or install failed) — the candidate line stays and tomorrow retries."
  elif [ "$_inst" != "$CANDIDATE" ]; then
    _why="measured under torch ${_inst:-none}, not $CANDIDATE (the branch's own pyproject holds torch back)"
  else
    [ "$MC_ABORTED" = "1" ] && _why="engine aborted"
    [ "$MC_ENGINE_RC" -ge 2 ] 2>/dev/null && _why="${_why:+$_why; }engine rc=$MC_ENGINE_RC"
    [ "$MC_TESTS_OK" = "0" ] && _why="${_why:+$_why; }tests failed"
    if [ ! -f "$MC_RUN" ]; then
      [ "$MC_ENGINE_RC" = "1" ] && _why="${_why:+$_why; }the engine stopped without a run file"
    elif _found="$(python "$HERE/canary_checks.py" warnings "$MC_RUN" ${_first:+"$_first"})"; then
      printf '%s\n' "$_found" | grep -q '^reject ' && _why="${_why:+$_why; }hard gate FAIL"
      if [ "${DEP_CANARY_WARN_IS_REJECT:-1}" = "1" ]; then
        _warned="$(printf '%s\n' "$_found" | awk '$1=="warning" || $1=="repeated" {printf "%s%s %s", s, $2, $3; s=", "}')"
        _repeated="$(printf '%s\n' "$_found" | awk '$1=="repeated" {printf "%s%s %s", s, $2, $3; s=", "}')"
        [ -n "$_repeated" ] && _why="${_why:+$_why; }the same warnings on two nights: $_repeated"
      fi
    else
      _why="${_why:+$_why; }the gate of $(basename "$MC_RUN") could not be read"
    fi
  fi
  # The evidence always names the measured commit, because the re-measure block above and mbirtorch's
  # dependency watch read it from there.
  _ev="$(basename "${MC_RUN:-no_run_file_${_sha:0:8}_g$(printf '%04d' "$DEP_GEN").yaml}")"
  if [ "$MC_WARN_PERF" = "1" ]; then _ev="$_ev warn=perf"; elif [ "$MC_WARN" = "1" ]; then _ev="$_ev warn=info"; fi
  if [ "$MC_WARN" = "1" ] || [ "$MC_ENGINE_RC" = "1" ]; then   # the gate's lines are visible whichever way the verdict goes
    # The pattern matches only the gate's own lines.  A bare "warn" also matched library warnings
    # such as Triton 3.9's UserWarning, which every worker prints, and on 2026-11-26 those filled
    # all 25 lines and hid the gate lines.
    { echo "### dep-canary $CANARY @ ${_sha:0:8} under torch $CANDIDATE — gate lines"
      grep -aE "GATE: (WARN|FAIL)|^ *(SOFT|HARD) |^[[:space:]]*warn[[:space:]]" "$CANARY_ELOG" | head -25; echo; } >>"$ALERT_BODY"
  fi
  _aside=""   # the folder that takes the verdict run when it does not become the branch's newest run
  if [ "$_outcome" = "0" ]; then
    :
  elif [ -z "$_why" ] && [ -n "$_warned" ]; then
    _aside="unconfirmed"
    ledger_write "$LEDGER" "$CANDIDATE" candidate "$_ev: first night of $_warned python=$ENV_PY"; LEDGER_DIRTY=1
    log "dep-canary: torch $CANDIDATE stays a candidate; the next night decides about these warnings: $_warned."
    LEDGER_ALERT="torch $CANDIDATE gave warnings about time or memory on one night: $_warned.  The next night measures it again and rejects it only if the same warning comes back.  Env restored to ${RUNS_ON:-?}.  Ledger: $LEDGER"
  elif [ -z "$_why" ]; then
    ledger_append "$LEDGER" "$CANDIDATE" validated "$_ev python=$ENV_PY" && LEDGER_DIRTY=1
    RUNS_ON="$CANDIDATE"
    log "dep-canary: torch $CANDIDATE VALIDATED ($_ev) — the nightly runs on it from now on."
    if [ -n "$_first" ]; then
      LEDGER_ALERT="torch $CANDIDATE validated: the warnings of the first night did not come back.  Ledger: $LEDGER"
    elif [ "$MC_WARN_PERF" = "1" ]; then
      LEDGER_ALERT="torch $CANDIDATE validated, with warnings that do not reject it; the gate lines follow.  Ledger: $LEDGER"
    fi
  else
    _aside="rejected"
    ledger_append "$LEDGER" "$CANDIDATE" rejected "$_ev: $_why python=$ENV_PY" && LEDGER_DIRTY=1
    log "dep-canary: torch $CANDIDATE REJECTED ($_why)."
    LEDGER_ALERT="torch $CANDIDATE REJECTED by the canary: $_why.  Env restored to ${RUNS_ON:-?}; the verdict run is set aside under results/$PLAT/${CANARY//\//_}/rejected/.  To accept the release anyway, edit its line in $LEDGER to 'validated' (the next start re-pins the env); to re-test it, change the line to 'candidate'."
  fi
  if [ -n "$_aside" ] && [ -n "$MC_RUN" ] && [ -f "$MC_RUN" ]; then
    mkdir -p "$(dirname "$MC_RUN")/$_aside"
    for _f in "$MC_RUN" "${MC_RUN%.yaml}_table.yaml"; do [ -f "$_f" ] && mv -f "$_f" "$(dirname "$MC_RUN")/$_aside/"; done
    log "dep-canary: set aside $(basename "$MC_RUN") (and its table) under $_aside/."
  fi
  if [ "$_outcome" = "0" ] || [ -n "$_aside" ]; then   # the rest of the night runs on the ledger's torch
    if [ -n "$RUNS_ON" ] && [ "$(reg_installed_torch)" != "$RUNS_ON" ]; then
      if reg_pin_torch "$RUNS_ON" >"$WORK_DIR/pin_torch.log" 2>&1; then log "dep-canary: env restored to torch $RUNS_ON."
      else log "FATAL: could not restore torch $RUNS_ON (see $WORK_DIR/pin_torch.log) — not measuring the other branches tonight."; GATE_FAIL=1; CHANGED_BR=(); fi
    fi
    TORCH_EFFECTIVE=0; [ "$FULL_REFRESH" = "1" ] || DEP_GEN=""
  fi
  # An unmoved canary tip was in tonight's list only for the verdict run; the loop need not repeat it.
  if [ "$CANARY_ADDED" = "1" ]; then
    _keep=(); for _b in ${CHANGED_BR[@]+"${CHANGED_BR[@]}"}; do [ "$_b" = "$CANARY" ] || _keep+=("$_b"); done
    CHANGED_BR=(${_keep[@]+"${_keep[@]}"})
  fi
fi

# ── dep-canary: the build step, BEFORE the branch loop ──────────────────────────────────────
# One measurement of the canary branch under the ledger's torch, rebuilt tonight for the CUDA that
# the pinned index serves (see the canary block).  It takes the tip, or the previous tip when the
# tip moved, as the verdict run does.  The ledger gets no line, because its versions did not
# change.  The run's outcome is always mailed: the index is configuration, so a regression is
# undone by moving TORCH_INDEX_URL_<plat> back, which the next night measures the same way.
if [ "$BUILD_EFFECTIVE" = "1" ] && [ -n "$CANARY_TIP" ]; then
  _sha="$CANARY_TIP"; [ "$RAN_TORCH_STEP" = "1" ] && _sha="$CANARY_PREV"
  log "dep-canary: build step — $CANARY @ ${_sha:0:8} under torch $RUNS_ON+$IDX_BUILD (was +$INST_BUILD; build-step, gen $DEP_GEN)."
  _rc=0; measure_commit "$CANARY" "$_sha" "$RES/${CANARY//\//_}" "$DEP_GEN" "build-step" none 1 "$CANARY_ELOG" || _rc=$?
  if [ -z "$MC_ENGINE_RC" ]; then _res="the clone or install failed (setup rc=$_rc)"
  elif [ "$MC_ABORTED" = "1" ] || [ "$MC_ENGINE_RC" -ge 2 ] 2>/dev/null; then _res="engine aborted (rc=$MC_ENGINE_RC)"
  elif [ "$MC_ENGINE_RC" = "1" ]; then _res="hard gate FAIL"; GATE_FAIL=1
  elif [ "$MC_WARN_PERF" = "1" ]; then _res="gate WARN on time/speedup/memory"
  else _res="gate pass"; fi
  case "${MC_TESTS_OK:-}" in 1) _res="$_res, tests passed";; 0) _res="$_res, tests FAILED";; esac
  log "dep-canary: build step result: $_res."
  if [ -n "$MC_ENGINE_RC" ]; then
    rm -f "$STATE/build_pending"
    _did="and $CANARY @ ${_sha:0:8} was measured under it: $_res."
    _next="The canary tests a newer torch on this index from the next night."
  else
    _did="but $CANARY @ ${_sha:0:8} could not be measured under it: $_res."
    _next="The build step is retried tomorrow, and a newer torch waits until it has an outcome."
  fi
  if [ "$MC_WARN" = "1" ] || [ "$MC_ENGINE_RC" = "1" ]; then
    { echo "### dep-canary build step: $CANARY @ ${_sha:0:8}, torch $RUNS_ON +$INST_BUILD -> +$IDX_BUILD — gate lines"
      grep -aE "GATE: (WARN|FAIL)|^ *(SOFT|HARD) |^[[:space:]]*warn[[:space:]]" "$CANARY_ELOG" | head -25; echo; } >>"$ALERT_BODY"
  fi
  LEDGER_ALERT="${LEDGER_ALERT:+$LEDGER_ALERT  }torch $RUNS_ON was rebuilt for $IDX_BUILD (was $INST_BUILD), $_did  $_next  To undo the build change, move TORCH_INDEX_URL_$PLAT back in action_scripts/run_configs.env."
fi

# dep-canary full refresh: eager-upgrade every dependency and re-measure the canary tip, which
# catches drift in packages other than torch.
if [ "$FULL_REFRESH" = "1" ] && [ -n "$CANARY_TIP" ] && [ "${REG_SMOKE:-0}" != "1" ]; then
  log "dep-canary: full refresh — re-measuring $CANARY @ ${CANARY_TIP:0:8} with all deps upgraded (gen $FULL_GEN)."
  measure_commit "$CANARY" "$CANARY_TIP" "$RES/${CANARY//\//_}" "$FULL_GEN" "deps-step" full \
    || log "dep-canary: full refresh returned non-zero (gate or setup) — continuing."
  if [ "$MC_ABORTED" = "1" ]; then
    TEST_FAIL=1
    { echo "### dep-canary full refresh: $CANARY @ ${CANARY_TIP:0:8} — ENGINE ABORTED (no record; see the full log)"; echo; } >>"$ALERT_BODY"
  fi
  date +%s >"$STATE/last_full_refresh"
fi

for BR in ${CHANGED_BR[@]+"${CHANGED_BR[@]}"}; do
  SLUG="${BR//\//_}"
  WT="$WORK_DIR/lib_$SLUG"; rm -rf "$WT"
  log "$BR: shallow-cloning the mbirtorch tip -> $WT"
  if ! git clone --quiet --depth 1 --branch "$BR" --single-branch "$MBIRTORCH_URL" "$WT"; then
    log "ERROR $BR: shallow clone failed — skip."; continue
  fi
  SHA="$(git -C "$WT" rev-parse HEAD)"   # the tip we actually got; recorded as state below

  # The install log lives OUTSIDE the clone, for two reasons.  Inside the clone it survives
  # neither path: a failed install deletes the clone with the log in it, and on success the
  # untracked file makes git_provenance read the pristine origin tip as git_dirty: true
  # (mbirtorch's .gitignore has no *.log rule), stamping a false dirty badge on every nightly
  # row.
  ILOG="$WORK_DIR/install_${SLUG}.log"
  log "$BR: installing mbirtorch [$INSTALL_EXTRAS] into ${REG_VENV:-$CONDA_ENV} ..."
  if ! reg_install_lib "$WT" >"$ILOG" 2>&1; then
    log "ERROR $BR: install of '$WT' failed (see $ILOG) — skip."
    rm -rf "$WT"; continue
  fi

  # REG_SMOKE = isolated plumbing test: a toy 1-cell sweep into a TEMP dir; skip tests /
  # commit / push / state below — never touches real data.
  if [ "${REG_SMOKE:-0}" = "1" ]; then
    OUT="$(mktemp -d)"; log "$BR: REG_SMOKE — toy output to $OUT (skipping tests / commit / push / state)."
  else
    OUT="$RES/$SLUG"
  fi
  mkdir -p "$OUT"

  # Tests FIRST, then the engine.  NON-FATAL (logged and emailed, not gated).  The wrapper owns
  # this step, for the live output, the crash markers, and the alert lines; the engine's own
  # built-in suite run is switched off below via REG_SKIP_TESTS.
  if [ "${RUN_TESTS:-0}" = "1" ] && [ "${REG_SMOKE:-0}" != "1" ]; then
    TLOG="$OUT/tests_${PLAT}_${DATE}.txt"
    # xdist workers: 4 on GPU (concurrent CUDA inits abort in numbers), 8 on CPU.
    NPROC=$([ "$PLAT" = "gpu" ] && echo 4 || echo 8)
    log "$BR: running the mbirtorch suite (xdist -n $NPROC) -> $(basename "$TLOG") ..."
    if [ -f "$WT/dev_scripts/run_tests.sh" ]; then
      # run_tests.sh resolves ../tests RELATIVE to dev_scripts/, so it must run from there.
      ( cd "$WT/dev_scripts" && PYTEST_NPROC="$NPROC" bash run_tests.sh ) 2>&1 | tee "$TLOG"
    else
      ( cd "$WT" && python -m pytest tests -ra -n "$NPROC" ) 2>&1 | tee "$TLOG"
    fi
    tests_rc="${PIPESTATUS[0]}"
    # A wholesale crash (xdist workers dying at import) can exit 0 with zero FAILED lines — scan
    # for crash markers so a run where NO tests ran cannot look green (the 2026-07-10 lesson).
    if grep -qaE "maximum crashed workers reached|Fatal Python error|INTERNALERROR|node down" "$TLOG" 2>/dev/null; then crashed=1; else crashed=0; fi
    if [ "$tests_rc" -eq 0 ] && [ "$crashed" -eq 0 ]; then
      log "$BR: tests done."
    elif [ "$crashed" -eq 1 ]; then
      TEST_FAIL=1
      log "$BR: TEST RUN CRASHED — xdist workers died; NO test results (emailed; see $(basename "$TLOG"))."
      { echo "### $BR @ ${SHA:0:8} — TEST RUN CRASHED (xdist workers died — no results)"
        grep -aE "maximum crashed workers reached|Fatal Python error|node down|INTERNALERROR" "$TLOG" | sort -u | head -6
        echo; } >>"$ALERT_BODY"
    else
      TEST_FAIL=1
      log "$BR: tests reported failures (non-fatal; emailed — see $(basename "$TLOG"))."
      { echo "### $BR @ ${SHA:0:8} — TEST FAILURES"
        grep -aE "^FAILED |[0-9]+ (failed|error)" "$TLOG" | tail -20
        echo; } >>"$ALERT_BODY"
    fi
  fi

  # The engine (gate + records + dashboard files).  It re-verifies the platform claim, pins
  # and asserts the device count on every row, and exits 1 on a hard-gate regression / >=2 on a
  # setup failure.  MBIRTORCH_MEMORY_CALIBRATION must be absent (the engine asserts it too).
  # Tag the run with tonight's dependency generation when the env changed under it (a validated
  # new torch, or the periodic refresh), and say why the canary branch is measured: code-step is
  # the moved tip under the new torch after the verdict run measured the previous tip.
  _reason="commit"
  [ -n "$DEP_GEN" ] && [ "$TORCH_EFFECTIVE" = "1" ] && [ "$BR" = "$CANARY" ] && _reason="code-step"
  log "$BR: running the measurement engine (output follows)..."
  GLOG="$(mktemp)"
  unset MBIRTORCH_MEMORY_CALIBRATION
  REG_LIB_ROOT="$WT" REG_OUT_DIR="$OUT" REG_DATE="$DATE" REG_GATE=1 \
       REG_RUN_TAG="$BR" REG_PLATFORM="$PLAT" REG_SKIP_TESTS=1 \
       REG_DEVICE_COUNTS="${DEVICE_COUNTS:-1}" \
       REG_MEM_GATE_WINDOW="${MEM_GATE_WINDOW:-}" \
       REG_DEP_GEN="${DEP_GEN:-}" REG_RUN_REASON="$_reason" REG_TORCH_AVAILABLE="${PYPI_TORCH:-}" \
       python "$HARNESS_DIR/scaling_tests/performance_tracking.py" 2>&1 | tee "$GLOG"
  engine_rc="${PIPESTATUS[0]}"
  # The engine can in principle print an abort yet exit 0, so catch CUDA and setup markers from
  # the output too.  A no-record night must be loud, not silently green.
  if grep -qaE "$ENGINE_ABORT_RE" "$GLOG" 2>/dev/null; then engine_aborted=1; else engine_aborted=0; fi
  if [ "$engine_rc" -eq 0 ] && [ "$engine_aborted" -eq 0 ]; then
    log "$BR: engine ok."
  elif [ "$engine_rc" -eq 1 ] && [ "$engine_aborted" -eq 0 ]; then
    GATE_FAIL=1; log "$BR: GATE FAIL (regression) — see $OUT."
    { echo "### $BR @ ${SHA:0:8} — GATE FAIL (vs prior baseline)"
      grep -aE "GATE: FAIL|^ *HARD " "$GLOG" | head -25
      echo; } >>"$ALERT_BODY"
  else
    TEST_FAIL=1
    log "$BR: ENGINE ABORTED (rc=$engine_rc) — no usable record; emailed."
    { echo "### $BR @ ${SHA:0:8} — TORCH ENGINE ABORTED (rc=$engine_rc; no record -> no dashboard entry)"
      grep -aE "$ENGINE_ABORT_RE|Traceback" "$GLOG" | sort -u | head -6
      echo; } >>"$ALERT_BODY"
  fi
  rm -f "$GLOG"

  # Record the measured commit LAST, and only when the engine produced a record (rc 0 or 1 — a
  # gate FAIL still measured; an abort re-measures next run instead of being marked done).
  if [ "${REG_SMOKE:-0}" != "1" ] && [ "$engine_aborted" != "1" ] && [ "$engine_rc" -le 1 ]; then
    echo "$SHA" >"$STATE/$SLUG"
  fi
  rm -rf "$WT"
done

# dep-canary bookkeeping: the dependency generation.  torch_seen / torch_seen_python are retired —
# the ledger is the record of what was reacted to.
if [ -n "$DEP_GEN" ] && [ "${REG_SMOKE:-0}" != "1" ]; then
  echo "$DEP_GEN" >"$STATE/depgen"
fi
rm -f "$STATE/torch_seen" "$STATE/torch_seen_python"

# ── Publish to the metrics repo (conflict-safe; NON-FATAL) ────────────────────────────────────
# This wrapper stages ONLY its own platform's paths (results/<plat>/, state/<plat>/), so the GPU
# and CPU nightlies conflict only at the git level, where the rebase-retry below resolves them.
# A failed push self-heals: state was not pushed, so the next run re-measures.  Skipped under REG_SMOKE and under REG_NO_PUSH (the trial seam).
if [ "${REG_SMOKE:-0}" = "1" ]; then
  log "REG_SMOKE — skipping commit/push."
elif [ "${REG_NO_PUSH:-0}" = "1" ]; then
  log "REG_NO_PUSH — results committed locally are NOT pushed (trial seam)."
else
git -C "$METRICS_REPO" add "results/$PLAT" "state/$PLAT" >/dev/null 2>&1 || true
git -C "$METRICS_REPO" diff --cached --name-only 2>/dev/null | while IFS= read -r f; do
  [ -f "$METRICS_REPO/$f" ] || continue
  mb=$(( $(wc -c <"$METRICS_REPO/$f") / 1048576 ))
  if [ "$mb" -gt "${MAX_PUSH_FILE_MB:-25}" ]; then
    git -C "$METRICS_REPO" reset -q -- "$f"
    log "WARN: not pushing oversized file ($mb MB > ${MAX_PUSH_FILE_MB:-25} MB): $f"
  fi
done
CHANGED_SUMMARY="$(IFS=,; echo "${CHANGED_BR[*]}")"
if git -C "$METRICS_REPO" commit -q -m "regression $PLAT $DATE [$CHANGED_SUMMARY]" >/dev/null 2>&1; then
  pushed=0
  for attempt in 1 2 3; do
    git -C "$METRICS_REPO" pull --rebase --autostash -q >/dev/null 2>&1 || true
    if git -C "$METRICS_REPO" push -q >/dev/null 2>&1; then pushed=1; break; fi
    log "push attempt $attempt failed (concurrent update?); rebasing + retrying."
  done
  [ "$pushed" = "1" ] && log "pushed results to metrics." \
    || log "WARN: push failed after 3 attempts; results not persisted (re-measures next run)."
else
  log "nothing new to commit."
fi
fi   # end publish guard

# ── Alert email: gate + test detail, addressed from the mbirtorch-nightly identity ────────────
_what=""
[ -s "$REG_ESTIMATE_MAIL" ] && _what="memory estimate"
if [ "$GATE_FAIL" != "0" ] || [ "$TEST_FAIL" != "0" ] || [ -n "$LEDGER_ALERT" ]; then _what="regression"; fi
if [ -n "$_what" ]; then
  SM="$(command -v sendmail || echo /usr/sbin/sendmail)"
  if [ -x "$SM" ]; then
    _brs="$(IFS=,; echo "${CHANGED_BR[*]}")"
    # The body holds UTF-8 text (the em dashes of the log lines).  Without a charset header some
    # mail readers decode it as Latin-1 and show each dash as "â€”".
    { printf 'Subject: [mbirtorch-nightly] %s %s: %s\nTo: %s\nMIME-Version: 1.0\nContent-Type: text/plain; charset=UTF-8\nContent-Transfer-Encoding: 8bit\n\n' "$PLAT" "$_what" "${_brs:-<none>}" "$MAIL_TO"
      echo "mbirtorch nightly ($PLAT) on $(hostname) at $(date '+%F %T')."
      [ -n "$TORCHWATCH" ] && { echo; echo "$TORCHWATCH"; [ -n "$HEADROOM" ] && echo "$HEADROOM"; echo; }
      echo "Branches measured this run: ${_brs:-<none>}"
      echo
      [ -n "$LEDGER_ALERT" ] && { echo "dep-canary: $LEDGER_ALERT"; echo; }
      cat "$ALERT_BODY" "$REG_ESTIMATE_MAIL"
      [ -n "${SLURM_JOB_ID:-}" ] && echo "Full log: ${REG_LOG:-$WORK_DIR/nightly-${SLURM_JOB_ID}.log}"
      echo "Records:  $RES/<branch>/  (record book records_${PLAT}.yaml)"
      if [ "$_what" = "regression" ]; then
        echo
        echo "Note: a hard-gate regression AUTO-ADVANCES the baseline, so an alert fires ONCE per"
        echo "regressing change — review and revert if it is not an expected/accepted change.  Test"
        echo "failures are non-fatal (they do not change the exit code)."
      fi
    } | "$SM" -t && log "notify email sent to $MAIL_TO." || log "WARN: notify email send failed (non-fatal)."
  else
    log "WARN: no sendmail found — notify email skipped (slurm --mail-type=FAIL still covers gate fails)."
  fi
fi
rm -f "$ALERT_BODY" "$REG_ESTIMATE_MAIL"

[ "$GATE_FAIL" = "0" ] || { log "REGRESSION DETECTED — exit 1 (alert)."; exit 1; }
[ "$TEST_FAIL" = "0" ] && log "done — no regressions." \
  || log "done — no gate regression, but test failures/aborts occurred (emailed, non-fatal)."
exit 0
