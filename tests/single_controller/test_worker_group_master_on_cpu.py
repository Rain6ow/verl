# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import errno
import gc
import os
import socket
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from unittest.mock import Mock, call

import pytest
import ray
import torch
import torch.distributed as dist

from verl.single_controller.base.worker import Worker
from verl.single_controller.ray import base
from verl.single_controller.ray.base import RayResourcePool, RayWorkerGroup
from verl.utils.distributed.distributed import initialize_global_process_group_ray


def test_worker_group_keeps_the_master_address_and_port_it_is_given(monkeypatch):
    """``WorkerGroup.__init__`` resets both values, so a pair supplied by the
    caller is set again after it and the group's blocking lookup is skipped."""
    lookups = []
    monkeypatch.setattr(base, "start_master_store", lambda *args, **kwargs: lookups.append(args))
    monkeypatch.setattr(
        RayWorkerGroup, "_init_with_resource_pool", lambda self, **kwargs: self._get_master_addr_port(pg=None)
    )

    group = RayWorkerGroup(
        resource_pool=RayResourcePool(process_on_nodes=[1]), master_addr="10.0.0.1", master_port=29500
    )

    assert (group._master_addr, group._master_port) == ("10.0.0.1", 29500)
    assert lookups == []


def test_live_master_store():
    @ray.remote
    class _GlooWorker(Worker):
        def __init__(self):
            super().__init__()
            assert os.environ["TORCHELASTIC_USE_AGENT_STORE"] == "True"
            if self.rank == 0:
                # CheckpointEngineWorker initializes Gloo in its constructor.
                initialize_global_process_group_ray(timeout_second=30, backend="cpu:gloo")

        def reduce(self):
            if self.rank != 0:
                dist.init_process_group(backend="gloo", timeout=timedelta(seconds=30))
            try:
                value = torch.tensor([self.rank + 1])
                dist.all_reduce(value)
                return value.item()
            finally:
                dist.destroy_process_group()

    ray.init(num_cpus=2, include_dashboard=False)
    try:
        pool = RayResourcePool([2], use_gpu=False, max_colocate_count=1)
        group = RayWorkerGroup(resource_pool=pool, ray_cls_with_init=base.RayClassWithInitArgs(_GlooWorker))
        addr, port = group.master_address, int(group.master_port)
        workers = group.workers
        # Rollout replicas retain only the handles. Drop the group before Gloo can finish.
        del group
        gc.collect()
        family = socket.AF_INET6 if ":" in addr else socket.AF_INET
        client = dist.TCPStore(addr, port, is_master=False, timeout=timedelta(seconds=5))
        client.set("probe", "ready")
        assert client.get("probe") == b"ready"
        del client
        # Winsock allows a second bind to libuv's SO_REUSEADDR listener.
        if sys.platform != "win32":
            with socket.socket(family) as competitor, pytest.raises(OSError) as exc:
                competitor.bind((addr, port))
            assert exc.value.errno == errno.EADDRINUSE
        assert ray.get([w.reduce.remote() for w in workers], timeout=90) == [3, 3]
        for worker in workers:
            ray.kill(worker)

        # Ray releases the store owner asynchronously after rank zero exits.
        deadline = time.monotonic() + 30
        while True:
            with socket.socket(family) as probe:
                probe.settimeout(1)
                if probe.connect_ex((addr, port)) != 0:
                    break
            assert time.monotonic() < deadline, "TCPStore still listening after worker shutdown"
            time.sleep(0.1)
    finally:
        ray.shutdown()


def test_concurrent_stores_are_isolated():
    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = pool.map(base._bind_master_store, ["127.0.0.1"] * 2)
    assert first.port != second.port
    first.set("group", "first")
    second.set("group", "second")
    assert first.get("group") == b"first"
    assert second.get("group") == b"second"


def test_master_port_range(monkeypatch):
    bind = Mock(side_effect=[RuntimeError("EADDRINUSE"), "store"])
    monkeypatch.setattr(base, "create_tcp_store", bind)
    assert base._bind_master_store("host", [20000, 20002]) == "store"
    options = dict(is_master=True, world_size=None, wait_for_workers=False)
    assert bind.call_args_list == [call("host", port, **options) for port in (20000, 20001)]
    bind.side_effect = RuntimeError("EADDRINUSE")
    with pytest.raises(RuntimeError, match="Could not find a free port"):
        base._bind_master_store("host", [20000, 20001])
    bind.side_effect = RuntimeError("unreachable")
    with pytest.raises(RuntimeError, match="unreachable"):
        base._bind_master_store("host", [20000, 20002])


@pytest.mark.parametrize("method", ["file:///shared/store", "tcp://example.org:23456"])
def test_explicit_rendezvous_keeps_its_own_store(monkeypatch, method):
    monkeypatch.delenv("TORCHELASTIC_USE_AGENT_STORE", raising=False)
    monkeypatch.setenv("VERL_RAY_MASTER_STORE", "1")
    monkeypatch.setenv("DIST_INIT_METHOD", method)
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("MASTER_ADDR", "localhost")
    monkeypatch.setenv("MASTER_PORT", "12345")
    monkeypatch.setattr(Worker, "_setup_env_cuda_visible_devices", lambda self: None)
    monkeypatch.setattr(Worker, "_configure_with_store", lambda self, store: None)
    Worker()
    assert "TORCHELASTIC_USE_AGENT_STORE" not in os.environ


def test_worker_creation_failure_releases_store(monkeypatch):
    owner, worker = Mock(), Mock()
    killed = []
    monkeypatch.setattr(base, "start_master_store", lambda *args, **kwargs: owner)
    monkeypatch.setattr(ray, "get", lambda ref, **kwargs: ("host", "12345"))
    monkeypatch.setattr(ray, "kill", killed.append)

    def fail(self, **kwargs):
        self._get_master_addr_port(pg=None)
        self._workers.append(worker)
        raise ValueError("failed to submit second worker")

    monkeypatch.setattr(RayWorkerGroup, "_init_with_resource_pool", fail)
    with pytest.raises(ValueError, match="failed to submit"):
        RayWorkerGroup(resource_pool=RayResourcePool([2], use_gpu=False))
    assert killed == [owner, worker]
