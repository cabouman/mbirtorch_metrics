#!/usr/bin/env python3
"""The two checks of run files that the nightly's torch canary makes.  run_regression.sh calls them.

    python canary_checks.py baseline RESULTS_DIR PLATFORM

checks that the sweep of the newest run in RESULTS_DIR contains every test of the present sweep.
It prints the tests that are missing there, or nothing.  A missing test has no earlier time, so a
new torch version could not be judged by it.

    python canary_checks.py warnings RUN_FILE [EARLIER_RUN_FILE]

sorts the findings of a run's gate.  It prints one line for each finding that bears on the verdict:

    reject   <gate line>              this finding rejects the torch version at once
    warning  <test> <time|memory>     this finding rejects it only if it comes back on a second night
    repeated <test> <time|memory>     the same finding is also in EARLIER_RUN_FILE

Findings about speedup print nothing, because a test that became faster on one GPU also lowers the
speedup.  The nightly's mail still lists them.
"""
import os
import re
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, os.pardir, "scaling_tests"))

import performance_tracking as pt   # noqa: E402
import scaling_common as sc         # noqa: E402

# The gate writes "[<reference>] <geometry>|<op>|<size>|<number of devices> <quantity> <values>".
_WARNING = re.compile(r"^\[[^\]]*\] (\S+\|\S+\|\S+\|\d+) (time|memory) ")


def missing_tests(results_dir, platform_key):
    """The tests of the present sweep that the sweep of the newest run in ``results_dir`` lacks."""
    def tests(config):
        return pt._expected_cells({"config": config, "platform": platform_key, "device_counts": [1]})

    # "~" sorts after every tag, so this finds the run that the next measurement is compared with.
    newest = pt._find_prior(results_dir, platform_key, "~")
    measured = tests((sc.load_yaml(newest) or {}).get("config") or {}) if newest else set()
    return sorted(key.rsplit("|", 1)[0] for key in tests(pt.Config().to_dict()) - measured)


def gate_findings(run_file):
    """Return (reject, warnings) for one run: the gate lines that reject at once, and the set of
    "<test> <time|memory>" strings that need a second night."""
    gate = sc.load_yaml(run_file)["gate"]
    reject, warnings = [], set()
    for line in gate["hard"]:
        match = _WARNING.match(line)
        if match:
            warnings.add(" ".join(match.groups()))
        else:
            reject.append(line)
    for line in gate["soft"]:
        match = _WARNING.match(line)
        if match:
            warnings.add(" ".join(match.groups()))
    return reject, warnings


def main(argv):
    if len(argv) == 3 and argv[0] == "baseline":
        for test in missing_tests(argv[1], argv[2]):
            print(test)
        return 0
    if len(argv) in (2, 3) and argv[0] == "warnings":
        reject, warnings = gate_findings(argv[1])
        earlier = gate_findings(argv[2])[1] if len(argv) == 3 else set()
        for line in reject:
            print("reject", line)
        for warning in sorted(warnings):
            print("repeated" if warning in earlier else "warning", warning)
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
