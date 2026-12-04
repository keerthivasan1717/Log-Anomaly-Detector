"""Sliding-window feature extraction over parsed Drain3 log streams."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from src.collector import LogEvent
from src.parser import ParsedLog


@dataclass(frozen=True)
class WindowSample:
    """Feature vector and metadata for a single time window."""

    start_time: float
    end_time: float
    num_logs: int
    features: np.ndarray  # shape: (vocab_size + 7,)
    top_templates: list[str]


class WindowFeatureExtractor:
    """Converts (LogEvent, ParsedLog) streams into fixed-size numerical vectors.

    Features per window:
      [0 .. vocab_size-1] : counts for known Drain3 cluster_ids seen at fit time
      [vocab_size]        : count of UNSEEN cluster_ids (novelty signal)
      [vocab_size + 1]    : total log count in window
      [vocab_size + 2]    : unique template count
      [vocab_size + 3]    : error ratio (priority <= 3)
      [vocab_size + 4]    : warning ratio (priority == 4)
      [vocab_size + 5]    : Shannon entropy of template distribution
      [vocab_size + 6]    : mean inter-arrival time (seconds)
    """

    NUM_SUMMARY_FEATURES = 7

    def __init__(self, window_sec: float = 30.0, stride_sec: float = 5.0) -> None:
        self.window_sec = window_sec
        self.stride_sec = stride_sec
        self.cluster_to_idx: dict[int, int] = {}

    def fit_vocab(self, parsed_logs: Sequence[ParsedLog]) -> None:
        """Freeze the known Drain3 cluster vocabulary from normal training logs."""
        unique_ids = sorted({p.cluster_id for p in parsed_logs})
        self.cluster_to_idx = {cid: idx for idx, cid in enumerate(unique_ids)}

    @property
    def feature_dim(self) -> int:
        return len(self.cluster_to_idx) + self.NUM_SUMMARY_FEATURES

    def extract_window(
        self,
        events: Sequence[LogEvent],
        parsed: Sequence[ParsedLog],
        start_time: float,
        end_time: float,
    ) -> WindowSample:
        """Build a feature vector for events inside [start_time, end_time)."""
        vocab_size = len(self.cluster_to_idx)
        vec = np.zeros(vocab_size + self.NUM_SUMMARY_FEATURES, dtype=np.float32)
        n = len(events)
        if n == 0:
            return WindowSample(start_time, end_time, 0, vec, [])

        cluster_counts: Counter[int] = Counter()
        template_counts: Counter[str] = Counter()
        err_count = 0
        warn_count = 0

        for ev, p in zip(events, parsed):
            cluster_counts[p.cluster_id] += 1
            template_counts[p.template] += 1
            idx = self.cluster_to_idx.get(p.cluster_id)
            if idx is not None:
                vec[idx] += 1.0
            else:
                vec[vocab_size] += 1.0  # UNSEEN template bucket

            if ev.priority <= 3:
                err_count += 1
            elif ev.priority == 4:
                warn_count += 1

        # Shannon entropy of templates in this window
        entropy = 0.0
        for count in cluster_counts.values():
            prob = count / n
            entropy -= prob * math.log2(prob)

        # Mean inter-arrival time
        if n > 1:
            timestamps = sorted(ev.timestamp for ev in events)
            mean_iat = (timestamps[-1] - timestamps[0]) / (n - 1)
        else:
            mean_iat = self.window_sec

        vec[vocab_size + 1] = float(n)
        vec[vocab_size + 2] = float(len(cluster_counts))
        vec[vocab_size + 3] = err_count / n
        vec[vocab_size + 4] = warn_count / n
        vec[vocab_size + 5] = entropy
        vec[vocab_size + 6] = mean_iat

        top_templates = [t for t, _ in template_counts.most_common(3)]
        return WindowSample(start_time, end_time, n, vec, top_templates)

    def transform_stream(
        self,
        events: Sequence[LogEvent],
        parsed: Sequence[ParsedLog],
    ) -> list[WindowSample]:
        """Slice a chronological log stream into sliding windows."""
        if not events:
            return []

        t_min = events[0].timestamp
        t_max = events[-1].timestamp
        windows: list[WindowSample] = []

        cur = t_min
        left = 0
        right = 0
        n = len(events)

        while cur <= t_max:
            win_end = cur + self.window_sec
            while left < n and events[left].timestamp < cur:
                left += 1
            while right < n and events[right].timestamp < win_end:
                right += 1

            if right > left:
                windows.append(
                    self.extract_window(
                        events[left:right],
                        parsed[left:right],
                        start_time=cur,
                        end_time=win_end,
                    )
                )
            cur += self.stride_sec

        return windows

