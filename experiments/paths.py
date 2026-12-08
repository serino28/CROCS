"""Where the code, the results and Arditi et al.'s checkout live; every experiment script imports this first.

    CROCS_RESULTS   results folder (default: <repo>/results)
    CROCS_ARDITI    checkout of github.com/andyrdt/refusal_direction at 9d852fa (default: <repo>/third_party/refusal_direction,
                    created by setup.sh)
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.abspath(os.environ.get("CROCS_RESULTS", os.path.join(ROOT, "results")))
EXT = os.path.abspath(os.environ.get("CROCS_ARDITI", os.path.join(ROOT, "third_party", "refusal_direction")))

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)          # the h4s package
if EXT not in sys.path:
    sys.path.append(EXT)              # Arditi et al.'s `pipeline` package
