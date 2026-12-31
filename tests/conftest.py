"""Offline compatibility fixtures shared by ingestion and archive replay tests."""

import socket

import pytest


@pytest.fixture
def legacy_eastmoney(monkeypatch):
    """Simulate the old producer with fake responses only. Return a restore hook for replay."""
    from ashare_quant.data import source_policy

    def unexpected_network(*args, **kwargs):
        pytest.fail("legacy fixtures must never connect to a provider")

    monkeypatch.setattr(socket.socket, "connect", unexpected_network)
    retired = source_policy.RETIRED_DATASETS
    monkeypatch.setattr(source_policy, "RETIRED_DATASETS", frozenset())

    def restore():
        monkeypatch.setattr(source_policy, "RETIRED_DATASETS", retired)

    return restore
