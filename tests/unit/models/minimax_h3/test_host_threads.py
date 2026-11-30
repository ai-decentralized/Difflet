from __future__ import annotations

from difflet.models.minimax_h3 import host_components


def test_host_threads_follow_the_cpus_this_process_may_use(monkeypatch):
    # a gateway backend pinned to a 14-CPU share of a 192-CPU host: 7 threads, not 96
    monkeypatch.setattr(host_components.os, "sched_getaffinity", lambda pid: set(range(14)),
                        raising=False)
    monkeypatch.setattr(host_components.os, "cpu_count", lambda: 192)
    assert host_components.default_threads() == 7
    monkeypatch.setattr(host_components.os, "sched_getaffinity", lambda pid: set(range(384)),
                        raising=False)
    assert host_components.default_threads() == 96  # capped
    monkeypatch.setattr(host_components.os, "sched_getaffinity", lambda pid: {0}, raising=False)
    assert host_components.default_threads() == 1
