"""How many frames a job may decode more or fewer than the dataset's metadata says, before the clip is rejected.

Shared by the adapters (backends/*.py, on the export) and the jobs (backends/envs/*/job.py, on the frames they
extract): this module imports nothing, so a job env can import it by path.
"""

FRAME_COUNT_TOLERANCE_MIN = 10
FRAME_COUNT_TOLERANCE_RATIO = 0.005


def frame_counts_match(n: int, expected: int) -> bool:
    """Whether a count of `n` frames is close enough to the `expected` one."""
    return abs(n - expected) <= max(FRAME_COUNT_TOLERANCE_MIN, FRAME_COUNT_TOLERANCE_RATIO * expected)
