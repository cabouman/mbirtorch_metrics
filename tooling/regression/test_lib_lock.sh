#!/usr/bin/env bash
# test_lib_lock.sh — unit checks for lib_lock.sh in a temp directory.   bash test_lib_lock.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$HERE/lib_lock.sh"
T="$(mktemp -d)"; L="$T/.lock.d"; trap 'rm -rf "$T"' EXIT
log() { echo "$*" >>"$T/log"; }
fail() { echo "FAIL: $*"; exit 1; }
state_is() { case "$(lock_state "$L")" in "$1"*) ;; *) fail "$2: got '$(lock_state "$L")'";; esac; }
owner() { mkdir -p "$L"; printf 'host=%s\npid=%s\nstarted=%s\njob=%s\nlog=/old.log\n' "$@" >"$L/owner"; }
unset SLURM_JOB_ID
# A fake squeue: SQ is its output, SQ_RC its exit status.
mkdir "$T/bin"; printf '#!/bin/sh\necho "$SQ"\nexit "$SQ_RC"\n' >"$T/bin/squeue"; chmod +x "$T/bin/squeue"
export PATH="$T/bin:$PATH" SQ="" SQ_RC=0

state_is none "no directory"
lock_acquire "$L" || fail "a free lock is taken"
state_is live "our own lock"
[ "$(lock_field "$L" pid)" = "$$" ] || fail "the owner is this process"
if (lock_acquire "$L"); then fail "a live lock must refuse"; fi
grep -q "FATAL: another run holds the lock" "$T/log" || fail "a refusal is logged as FATAL"
bash -c 'source "$1"; lock_release "$2"' _ "$HERE/lib_lock.sh" "$L"
[ -d "$L" ] || fail "another process must not release our lock"
lock_release "$L"; [ ! -d "$L" ] || fail "the owner releases its lock"

# exec keeps the pid and the start time, as from phase 1 to phase 2.
bash -c 'log() { :; }; source "$1"; lock_acquire "$2"; exec bash -c '\''source "$1"; lock_state "$2"; lock_release "$2"'\'' _ "$1" "$2"' \
  _ "$HERE/lib_lock.sh" "$L" | grep -q '^live' || fail "the lock stays live across exec"
[ ! -d "$L" ] || fail "the process after exec releases the lock"

# A run killed with SIGKILL leaves its lock; the next run takes it over and names the old log.
REG_LOG=/killed.log bash -c 'log() { :; }; source "$1"; lock_acquire "$2"; kill -9 $$' _ "$HERE/lib_lock.sh" "$L" 2>/dev/null || true
state_is stale "a killed run on this host"
lock_acquire "$L" || fail "a stale lock is taken over"
grep -q "Its log: /killed.log" "$T/log" || fail "the takeover names the old log"
lock_release "$L"; [ -z "$(ls -d "$L"* 2>/dev/null)" ] || fail "the takeover leaves nothing behind"

owner "$(hostname -s)" $$ "Thu Jan 1 00:00:00 1970" "";  state_is stale "a reused pid"
owner elsewhere 1 then 77
SQ=RUNNING;                                   state_is live  "its job is running on another node"
SQ=PENDING;                                   state_is stale "its scron job waits for the next night"
SQ="";                                        state_is stale "its job has left the queue"
SQ="slurm_load_jobs error: Invalid job id specified" SQ_RC=1; state_is stale "Slurm has forgotten its job"
SQ="Unable to contact slurm controller"       SQ_RC=1; state_is live  "a failed squeue is not evidence of a dead run"
(export SLURM_JOB_ID=77; state_is stale "the same scron job on another node") || exit 1
owner elsewhere 1 then "";                    state_is live  "an owner that cannot be checked"
rm "$L/owner";                                state_is live  "a fresh lock without an owner record"
touch -t 202001010000 "$L";                   state_is stale "an old lock without an owner record"
echo "lib_lock: all checks passed"
