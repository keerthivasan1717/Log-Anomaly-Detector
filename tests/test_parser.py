"""Unit tests for journalctl collector and Drain3 parser."""

from src.collector import LogEvent
from src.parser import LogParser


def test_log_event_handles_binary_message():
    raw = {
        "__REALTIME_TIMESTAMP": "1700000000000000",
        "_SYSTEMD_UNIT": "sshd.service",
        "PRIORITY": "4",
        "MESSAGE": [72, 101, 108, 108, 111],  # "Hello" as byte list
        "_PID": "1234",
    }
    ev = LogEvent.from_journal_json(raw)
    assert ev.timestamp == 1700000000.0
    assert ev.unit == "sshd.service"
    assert ev.priority == 4
    assert ev.message == "Hello"
    assert ev.pid == "1234"


def test_drain3_groups_similar_logs_and_masks_variables():
    parser = LogParser()
    r1 = parser.parse("Failed password for invalid user admin from 192.168.1.10 port 51234 ssh2", unit="sshd.service")
    r2 = parser.parse("Failed password for invalid user test from 10.0.0.5 port 44112 ssh2", unit="sshd.service")
    r3 = parser.parse("Started Session 42 of User root.", unit="systemd-logind.service")

    assert r1.cluster_id == r2.cluster_id
    assert r1.cluster_id != r3.cluster_id
    assert "<IP>" in r2.template
    assert "<NUM>" in r2.template
    assert parser.num_clusters == 2
