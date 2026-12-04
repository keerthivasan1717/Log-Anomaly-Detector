"""Drain3 log template parser with domain-specific masking."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from drain3 import TemplateMiner
from drain3.file_persistence import FilePersistence
from drain3.masking import MaskingInstruction
from drain3.template_miner_config import TemplateMinerConfig

ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


@dataclass(frozen=True)
class ParsedLog:
    """Result of parsing a raw log message into a Drain3 template."""

    cluster_id: int
    template: str
    change_type: str  # "none", "cluster_created", "cluster_template_changed"
    cluster_size: int


def build_drain_config(
    sim_th: float = 0.4,
    depth: int = 4,
    max_children: int = 100,
    max_clusters: int = 1024,
) -> TemplateMinerConfig:
    """Create a Drain3 config tuned for Linux systemd/syslog messages."""
    config = TemplateMinerConfig()
    config.drain_sim_th = sim_th
    config.drain_depth = depth
    config.drain_max_children = max_children
    config.drain_max_clusters = max_clusters
    config.drain_extra_delimiters = ["=", ":", ",", "[", "]", "(", ")"]
    config.masking_instructions = [
        MaskingInstruction(
            r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}",
            "UUID",
        ),
        MaskingInstruction(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", "IP"),
        MaskingInstruction(r"\b0x[0-9a-fA-F]+\b", "HEX"),
        MaskingInstruction(r"(?<=[^A-Za-z0-9])[-+]?\d+(?:\.\d+)?\b|^\d+\b", "NUM"),
    ]
    return config


class LogParser:
    """Stateful Drain3 wrapper with optional disk persistence."""

    def __init__(
        self,
        persistence_path: str | Path | None = None,
        sim_th: float = 0.4,
        depth: int = 4,
    ) -> None:
        config = build_drain_config(sim_th=sim_th, depth=depth)
        persistence = (
            FilePersistence(str(persistence_path)) if persistence_path else None
        )
        self.miner = TemplateMiner(persistence_handler=persistence, config=config)

    def parse(self, message: str, unit: str = "") -> ParsedLog:
        """Parse a log message (optionally prefixed by systemd unit) into a template."""
        clean_msg = ANSI_ESCAPE_RE.sub("", message)
        text = f"[{unit}] {clean_msg}" if unit else clean_msg
        result = self.miner.add_log_message(text)
        return ParsedLog(
            cluster_id=int(result["cluster_id"]),
            template=result["template_mined"],
            change_type=result["change_type"],
            cluster_size=int(result["cluster_size"]),
        )

    @property
    def num_clusters(self) -> int:
        return len(self.miner.drain.clusters)
