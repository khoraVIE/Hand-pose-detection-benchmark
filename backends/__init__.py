"""The backends, by name: the `--backend` flag of run.py.

To add one, write `backends/<name>.py` (start from backends/mint.py) and add its class to BACKENDS.
"""

from backends.ace import AceHaworBackend, AceLingbotBackend, AceVipeBackend
from backends.base import JobBackend, Pose4DBackend
from backends.dynhamr import DynhamrBackend
from backends.hawor import HaworBackend
from backends.mint import MintBackend

BACKENDS: dict[str, type[Pose4DBackend]] = {
    cls.name: cls
    for cls in (MintBackend, HaworBackend, DynhamrBackend, AceVipeBackend, AceHaworBackend, AceLingbotBackend)
}

# Every method of the study, in leaderboard order. A name moves into BACKENDS when its adapter and env are ported
# (the status table in README.md); until then its leaderboard rows read TODO.
STUDY = ("mint", "hawor", "dynhamr", "ace_vipe", "ace_hawor", "ace_lingbot")

__all__ = ["BACKENDS", "STUDY", "JobBackend", "Pose4DBackend"]
