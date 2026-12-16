from __future__ import annotations

import multiprocessing
import queue
import time
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F  # noqa: N812

from tests.fixtures.hier_graph import single_exam_ring_inputs, tiny_hier_model
from training import ddp
from training.checkpoint import unwrap_model
from training.train import run_training_step

pytestmark = pytest.mark.integration

_PROCESS_TIMEOUT = 120
_POLL = 0.2
_DRAIN = 1.0


def _real_gloo_scenario(rank, events):
    assert ddp.is_distributed() and ddp.rank() == rank and ddp.world_size() == 2
    uneven = ddp.all_gather_concat(
        torch.tensor([[10, 11], [12, 13]] if rank == 0 else [[20, 21]], dtype=torch.int64)
    )
    assert uneven.device.type == "cpu" and uneven.tolist() == [[10, 11], [12, 13], [20, 21]]
    one_empty = ddp.all_gather_concat(
        torch.empty((0, 2), dtype=torch.int64)
        if rank == 0
        else torch.tensor([[30, 31], [32, 33]], dtype=torch.int64)
    )
    assert one_empty.device.type == "cpu" and one_empty.tolist() == [[30, 31], [32, 33]]
    release_r1, r0_entered, r0_returned = events
    if rank == 0:
        r0_entered.set()
        ddp.barrier()
        r0_returned.set()
    else:
        assert release_r1.wait(timeout=_PROCESS_TIMEOUT)
        ddp.barrier()
    return {
        "rank": ddp.rank(),
        "world_size": ddp.world_size(),
        "uneven": uneven.tolist(),
        "one_empty": one_empty.tolist(),
    }


def _distributed_child(rank, rendezvous_uri, scenario, result_queue, events):
    initialized = False
    try:
        try:
            dist.init_process_group(
                backend="gloo",
                init_method=rendezvous_uri,
                rank=rank,
                world_size=2,
                timeout=timedelta(seconds=_PROCESS_TIMEOUT),
            )
            initialized = True
            with patch.object(torch.cuda, "is_available", return_value=False):
                payload = scenario(rank, events)
        finally:
            if initialized:
                ddp.shutdown_distributed()
        lifecycle = {
            "is_distributed": ddp.is_distributed(),
            "rank": ddp.rank(),
            "world_size": ddp.world_size(),
        }
        assert lifecycle == {"is_distributed": False, "rank": 0, "world_size": 1}
        result_queue.put(("success", rank, payload, lifecycle))
    except BaseException as error:
        result_queue.put(("error", rank, type(error).__name__, str(error)))
        raise


def _run_two_rank_gloo(tmp_path, scenario, events=(), during_run=None):
    ctx = multiprocessing.get_context("spawn")
    q = ctx.Queue()
    uri = (tmp_path / f"gloo-{uuid4().hex}").resolve().as_uri()
    procs = [
        ctx.Process(target=_distributed_child, args=(r, uri, scenario, q, events)) for r in range(2)
    ]
    deadline = time.monotonic() + _PROCESS_TIMEOUT
    reports: list = []
    try:
        for p in procs:
            p.start()
        if during_run is not None:
            during_run(procs, deadline)
        while len(reports) < 2:
            try:
                reports.append(q.get(timeout=_POLL))
            except queue.Empty:
                if any(p.exitcode not in (None, 0) for p in procs) or time.monotonic() > deadline:
                    pytest.fail(
                        f"Gloo child failed/timed out; exitcodes={[p.exitcode for p in procs]}, reports={reports}"
                    )
        for p in procs:
            p.join(timeout=max(_DRAIN, deadline - time.monotonic()))
        assert not [r for r in reports if r[0] == "error"], reports
        assert {r[1] for r in reports} == {0, 1} and all(p.exitcode == 0 for p in procs)
        return {r[1]: r[2:] for r in reports}
    finally:
        for p in procs:
            if p.pid is not None and p.is_alive():
                p.terminate()
            if p.pid is not None:
                p.join(timeout=15)
        q.cancel_join_thread()
        q.close()


@pytest.mark.skipif(not dist.is_available(), reason="torch.distributed is unavailable")
def test_real_gloo_gathers_barrier_and_lifecycle(tmp_path):
    ctx = multiprocessing.get_context("spawn")
    release_r1, r0_entered, r0_returned = ctx.Event(), ctx.Event(), ctx.Event()

    def observe(procs, deadline):
        while not r0_entered.wait(timeout=_POLL):
            if any(p.exitcode not in (None, 0) for p in procs) or time.monotonic() > deadline:
                pytest.fail("rank 0 did not enter barrier")
        assert not r0_returned.wait(timeout=0.5)
        release_r1.set()
        assert r0_returned.wait(timeout=max(_DRAIN, deadline - time.monotonic()))

    reports = _run_two_rank_gloo(
        tmp_path,
        _real_gloo_scenario,
        events=(release_r1, r0_entered, r0_returned),
        during_run=observe,
    )
    assert reports[0][0]["uneven"] == reports[1][0]["uneven"] == [[10, 11], [12, 13], [20, 21]]
    assert reports[0][0]["one_empty"] == reports[1][0]["one_empty"] == [[30, 31], [32, 33]]
    assert reports[0][1] == reports[1][1] == {"is_distributed": False, "rank": 0, "world_size": 1}


class _RingBatch(SimpleNamespace):
    def to(self, device, non_blocking=False):
        return self


def _train_steps_scenario(rank, _events):
    torch.manual_seed(0)
    model = ddp.wrap_and_compile_model(tiny_hier_model(), use_compile=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    torch.manual_seed(1 + rank)
    losses = []
    for _ in range(3):
        inputs = single_exam_ring_inputs()
        batch = _RingBatch(
            **{k: v for k, v in inputs.items() if k != "batch_size"},
            num_graphs=inputs["batch_size"],
            y=(torch.rand(1, 5) > 0.5).float(),
        )
        _, loss = run_training_step(
            model, optimizer, batch, torch.device("cpu"), F.binary_cross_entropy_with_logits, None
        )
        losses.append(loss.item())
    return {
        "losses": losses,
        "weights": {k: p.detach().tolist() for k, p in unwrap_model(model).named_parameters()},
    }


@pytest.mark.skipif(not dist.is_available(), reason="torch.distributed is unavailable")
def test_default_ddp_training_keeps_rank_weights_equal(tmp_path):
    reports = _run_two_rank_gloo(tmp_path, _train_steps_scenario)
    assert reports[0][0]["losses"] != reports[1][0]["losses"]
    assert reports[0][0]["weights"] == reports[1][0]["weights"]


@pytest.mark.skipif(not dist.is_available(), reason="torch.distributed is unavailable")
def test_find_ddp_module_unwraps_ddp_and_compile(tmp_path):
    store = dist.FileStore(str(tmp_path / "store"), 1)
    dist.init_process_group(backend="gloo", store=store, rank=0, world_size=1)
    try:
        base = torch.nn.Linear(2, 2)
        ddp_model = torch.nn.parallel.DistributedDataParallel(base)
        wrapped = SimpleNamespace(_orig_mod=ddp_model)
        assert ddp.find_ddp_module(ddp_model) is ddp_model
        assert ddp.find_ddp_module(wrapped) is ddp_model
        assert ddp.find_ddp_module(SimpleNamespace(_orig_mod=base)) is None
        assert unwrap_model(torch.compile(ddp_model)) is base
        with ddp.no_sync_context(ddp_model, sync=True):
            assert ddp_model.require_backward_grad_sync is True
        for candidate in (ddp_model, wrapped):
            with ddp.no_sync_context(candidate, sync=False):
                assert ddp_model.require_backward_grad_sync is False
            assert ddp_model.require_backward_grad_sync is True
    finally:
        dist.destroy_process_group()
