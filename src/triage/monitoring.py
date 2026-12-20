"""Bounded, process-local aggregates for a single loaded model."""

from collections import Counter
from threading import Lock

WINDOW = 50
THRESHOLD = 0.3


def distance(reference: Counter, current: Counter) -> float:
    return sum(
        abs(reference[k] - current[k]) for k in reference.keys() | current.keys()
    ) / (2 * WINDOW)


class Monitor:
    def __init__(self):
        self.lock = Lock()
        self.statuses = Counter()
        self.latency_ms = 0.0
        self.labels = Counter()
        self.lengths = Counter()
        self.reference = None
        self.windows = 0
        self.result = {"status": "collecting"}

    def record(self, status: int, elapsed_ms: float, observation=None):
        with self.lock:
            self.statuses[status] += 1
            self.latency_ms += elapsed_ms
            if status != 200 or observation is None:
                return
            label, length = observation
            self.labels[label] += 1
            bucket = "short" if length <= 50 else "medium" if length <= 150 else "long"
            self.lengths[bucket] += 1
            if self.labels.total() == WINDOW:
                self._complete_window()

    def _complete_window(self):
        self.windows += 1
        if self.reference is None:
            self.reference = self.labels, self.lengths
        else:
            label_shift = distance(self.reference[0], self.labels)
            length_shift = distance(self.reference[1], self.lengths)
            self.result = {
                "status": "alert"
                if max(label_shift, length_shift) >= THRESHOLD
                else "stable",
                "label_distance": label_shift,
                "length_distance": length_shift,
                "labels": dict(self.labels),
                "lengths": dict(self.lengths),
            }
        self.labels, self.lengths = Counter(), Counter()

    def snapshot(self):
        with self.lock:
            count = self.statuses.total()
            return {
                "requests": count,
                "http_status": dict(self.statuses),
                "mean_latency_ms": round(self.latency_ms / count, 3) if count else None,
                "drift": {
                    **self.result,
                    "threshold": THRESHOLD,
                    "window_size": WINDOW,
                    "completed_windows": self.windows,
                    "pending": self.labels.total(),
                },
            }
