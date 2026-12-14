#!/usr/bin/env bash
# lib_lock.sh — the nightly's single-instance lock.  Sourced by run_regression.sh, which takes and
# releases it, and by cluster_probe.sh, which only asks for its state.  Works in bash 3.2 (macOS).
#
# The lock is a directory, because mkdir is atomic everywhere and macOS has no flock.  Its `owner`
# file says which process holds it, so a lock whose run was killed can be told from a live one.
# Slurm kills a job at its time limit without running the wrapper's EXIT trap.  On 2026-12-08 that
# left a bare lock directory behind, and every later nightly exited on it until 2026-12-14.
#
#   lock_acquire DIR   take the lock, replacing a stale one; returns 1 when a live run holds it
#   lock_record DIR    write this process into an existing lock
#   lock_release DIR   remove the lock if this process owns it
#   lock_state DIR     print "none", "live: <why>" or "stale: <why>"
#   lock_field DIR KEY print one field of the owner file: host, pid, started, job, log
#
# The caller provides log().

LOCK_MAX_AGE_MIN=1440   # used only when the owner cannot be checked; far above any walltime

# A pid alone can be reused, so an owner is its pid plus the time that process started.  The start
# time survives exec, so it stays valid when phase 1 of the wrapper becomes phase 2.
_lock_started() { LC_ALL=C TZ=UTC ps -o lstart= -p "$1" 2>/dev/null | awk '{$1=$1; print}'; }

lock_field() { sed -n "s/^$2=//p" "$1/owner" 2>/dev/null | head -1; }

lock_record() {
  { printf 'host=%s\npid=%s\nstarted=%s\n' "$(hostname -s)" "$$" "$(_lock_started $$)"
    printf 'job=%s\nlog=%s\n' "${SLURM_JOB_ID:-}" "${REG_LOG:-}"; } 2>/dev/null >"$1/owner"
}

_lock_state_by_age() {   # $1=dir  $2=why the owner could not be checked
  if [ -n "$(find "$1" -maxdepth 0 -mmin "+$LOCK_MAX_AGE_MIN" 2>/dev/null)" ]; then
    echo "stale: $2, and the lock is over $((LOCK_MAX_AGE_MIN / 60)) hours old"
  else echo "live: $2, so it is assumed to be running"; fi
}

lock_state() {
  local d="$1" host pid started job out
  [ -d "$d" ] || { echo none; return 0; }
  host="$(lock_field "$d" host)"; pid="$(lock_field "$d" pid)"
  started="$(lock_field "$d" started)"; job="$(lock_field "$d" job)"
  if [ -z "$host" ] || [ -z "$pid" ] || [ -z "$started" ]; then
    _lock_state_by_age "$d" "the lock has no owner record"; return 0; fi
  if [ "$host" = "$(hostname -s)" ]; then
    if [ "$(_lock_started "$pid")" = "$started" ]; then echo "live: process $pid is running on $host"
    else echo "stale: process $pid on $host has ended"; fi
    return 0
  fi
  if [ -z "$job" ] || ! command -v squeue >/dev/null 2>&1; then
    _lock_state_by_age "$d" "process $pid on $host cannot be checked from here"; return 0; fi
  # scron gives every night the same job id.  This job runs here, so a lock that it took on another
  # node belongs to an earlier night.
  if [ "$job" = "${SLURM_JOB_ID:-}" ]; then echo "stale: an earlier run of job $job on $host has ended"; return 0; fi
  if out="$(squeue -h -j "$job" -o %T 2>&1)"; then
    case "$out" in
      ""|*PENDING*) echo "stale: job $job is no longer running on $host" ;;   # PENDING: the next night
      *)            echo "live: job $job is $out on $host" ;;
    esac
  else
    case "$out" in
      *"Invalid job id"*) echo "stale: job $job has ended" ;;
      *) _lock_state_by_age "$d" "squeue could not report on job $job" ;;
    esac
  fi
}

lock_acquire() {
  local d="$1" st="none" old
  for _ in 1 2; do
    if mkdir "$d" 2>/dev/null; then lock_record "$d"; return 0; fi
    st="$(lock_state "$d")"
    case "$st" in
      stale:*)
        old="$(lock_field "$d" log)"
        log "WARN: taking over a stale lock (${st#stale: }).  That run never finished.${old:+  Its log: $old}"
        # Rename first: of two runs that both see a stale lock, only one rename succeeds.
        mv "$d" "$d.stale.$$" 2>/dev/null && rm -rf "$d.stale.$$" ;;
      none) ;;   # released between the mkdir and the check, or mkdir itself failed: try again
      *) break ;;
    esac
  done
  if [ "$st" = none ]; then log "FATAL: could not create the lock $d (disk full, or no permission)."
  else log "FATAL: another run holds the lock $d (${st#live: }) — this run measured nothing."; fi
  return 1
}

lock_release() {
  [ "$(lock_field "$1" host)" = "$(hostname -s)" ] && [ "$(lock_field "$1" pid)" = "$$" ] && rm -rf "$1"
  return 0
}
