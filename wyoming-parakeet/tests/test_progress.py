import logging

import pytest

from wyoming_parakeet.progress import Progress


def test_logs_every_five_percent_with_rate_and_finish(
    caplog: pytest.LogCaptureFixture,
) -> None:
    now = [0.0]
    logger = logging.getLogger("test.progress")
    progress = Progress(logger, "download x", 100 * 1024 * 1024, clock=lambda: now[0])

    with caplog.at_level(logging.INFO, logger="test.progress"):
        for _ in range(100):
            now[0] += 0.5
            progress.update(1024 * 1024)
        progress.finish("complete")

    lines = [r.getMessage() for r in caplog.records]
    assert len(lines) == 21
    assert lines[0].startswith("download x   5% (5.0/100.0 MB) 2.00 MB/s now")
    assert lines[19].startswith("download x 100%")
    assert lines[20] == "download x complete: 100.0 MB in 50s (2.00 MB/s avg)"


def test_heartbeat_when_progress_is_slow(caplog: pytest.LogCaptureFixture) -> None:
    now = [0.0]
    logger = logging.getLogger("test.progress")
    progress = Progress(logger, "unpack x", 1000, clock=lambda: now[0])

    with caplog.at_level(logging.INFO, logger="test.progress"):
        now[0] = 31.0
        progress.update(1)

    assert [r.getMessage()[:15] for r in caplog.records] == ["unpack x   0% ("]
