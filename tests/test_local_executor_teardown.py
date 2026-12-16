import asyncio
import threading
import time
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from functools import partial
from types import SimpleNamespace

import pytest

from snakemake.exceptions import CacheMissException
from snakemake.executors.local import Executor as LocalExecutor
from snakemake.scheduling.job_scheduler import JobScheduler
from snakemake.workflow import Workflow


def test_scheduler_shutdown_and_cancel_include_local_executor():
    class _RecordingExecutor:
        def __init__(self, fail_on=None):
            self.calls = []
            self.fail_on = fail_on

        def shutdown(self):
            self.calls.append("shutdown")
            if self.fail_on == "shutdown":
                raise RuntimeError("shutdown boom")

        def cancel(self):
            self.calls.append("cancel")
            if self.fail_on == "cancel":
                raise RuntimeError("cancel boom")

    primary = _RecordingExecutor()
    local = _RecordingExecutor()
    scheduler = SimpleNamespace(_executor=primary, _local_executor=local)

    JobScheduler._shutdown_executors(scheduler)
    JobScheduler._cancel_executors(scheduler)
    assert primary.calls == ["shutdown", "cancel"]
    assert local.calls == ["shutdown", "cancel"]

    primary_no_wait = _RecordingExecutor()
    local_no_wait = _RecordingExecutor()
    scheduler_no_wait = SimpleNamespace(
        _executor=primary_no_wait, _local_executor=local_no_wait
    )
    JobScheduler._shutdown_executors(scheduler_no_wait, wait_local=False)
    assert primary_no_wait.calls == ["shutdown"]
    assert local_no_wait.calls == ["cancel"]

    # Local executor is still cleaned up if primary raises, and None is tolerated
    failing_primary = _RecordingExecutor(fail_on="shutdown")
    local2 = _RecordingExecutor()
    scheduler2 = SimpleNamespace(_executor=failing_primary, _local_executor=local2)
    with pytest.raises(RuntimeError, match="shutdown boom"):
        JobScheduler._shutdown_executors(scheduler2)
    assert local2.calls == ["shutdown"]

    failing_cancel = _RecordingExecutor(fail_on="cancel")
    local3 = _RecordingExecutor()
    scheduler3 = SimpleNamespace(_executor=failing_cancel, _local_executor=local3)
    with pytest.raises(RuntimeError, match="cancel boom"):
        JobScheduler._cancel_executors(scheduler3)
    assert local3.calls == ["cancel"]

    none_local = _RecordingExecutor()
    scheduler_no_local = SimpleNamespace(_executor=none_local, _local_executor=None)
    JobScheduler._shutdown_executors(scheduler_no_local)
    JobScheduler._cancel_executors(scheduler_no_local)
    assert none_local.calls == ["shutdown", "cancel"]

    def _make_schedule_stub(finish_fn):
        stub = SimpleNamespace(
            workflow=SimpleNamespace(
                dag=SimpleNamespace(
                    queue_input_jobs=False,
                    has_unfinished_queue_input_jobs=lambda: False,
                ),
                remote_execution_settings=SimpleNamespace(immediate_submit=False),
                linemaps={},
            ),
            _open_jobs=threading.Semaphore(1),
            _lock=threading.Lock(),
            _finish_jobs=finish_fn,
            _error_jobs=lambda: None,
            open_jobs=[],
            running=set(),
            _errors=False,
            _executor_error=None,
            _user_kill=None,
            keepgoing=False,
            remaining_jobs=[],
            _executor=_RecordingExecutor(),
            _local_executor=_RecordingExecutor(),
        )
        stub._shutdown_executors = partial(JobScheduler._shutdown_executors, stub)
        stub._cancel_executors = partial(JobScheduler._cancel_executors, stub)
        return stub

    # Exception during schedule() cancels both executors and re-raises
    def _raise_boom():
        raise RuntimeError("schedule boom")

    failing_stub = _make_schedule_stub(_raise_boom)
    with pytest.raises(RuntimeError, match="schedule boom"):
        JobScheduler.schedule(failing_stub)
    assert failing_stub._executor.calls == ["cancel"]
    assert failing_stub._local_executor.calls == ["cancel"]

    # Normal exit from schedule() shuts down both executors
    ok_stub = _make_schedule_stub(lambda: None)
    assert JobScheduler.schedule(ok_stub) is True
    assert ok_stub._executor.calls == ["shutdown"]
    assert ok_stub._local_executor.calls == ["shutdown"]

    # executor_error while jobs are running shuts down primary and cancels local executor
    err_stub = _make_schedule_stub(lambda: None)
    err_stub._executor_error = RuntimeError("remote boom")
    err_stub.running = {object()}
    assert JobScheduler.schedule(err_stub) is False
    assert err_stub._executor.calls == ["shutdown"]
    assert err_stub._local_executor.calls == ["cancel"]


def test_workflow_tear_down_skips_running_event_loop():
    wf = SimpleNamespace(
        injected_conda_envs=[],
        _workdir_handler=None,
        _snakemake_tmp_dir=SimpleNamespace(cleanup=lambda: None),
        _async_lock=threading.Lock(),
        _async_runners={},
        _async_executor=ThreadPoolExecutor(max_workers=2),
    )

    async def _noop():
        return None

    Workflow.async_run(wf, _noop())
    main_loop = wf._async_runners[threading.get_ident()]._loop

    entered = threading.Event()
    release = threading.Event()
    bg_errors = []
    bg_tid = None

    def _bg_worker():
        nonlocal bg_tid
        bg_tid = threading.get_ident()

        async def _hold():
            entered.set()
            while not release.is_set():
                await asyncio.sleep(0.01)

        try:
            Workflow.async_run(wf, _hold())
        except Exception as exc:
            bg_errors.append(exc)

    thread = threading.Thread(target=_bg_worker, daemon=True)
    thread.start()
    try:
        assert entered.wait(timeout=5)
        bg_loop = wf._async_runners[bg_tid]._loop

        # Should not raise Cannot close a running event loop
        Workflow.tear_down(wf)

        assert main_loop.is_closed()
        assert bg_tid in wf._async_runners
        assert not bg_loop.is_closed()
    finally:
        release.set()
        thread.join(timeout=5)

    assert not thread.is_alive()
    assert bg_errors == []

    # Once the worker thread finishes, a subsequent tear_down closes its loop cleanly
    Workflow.tear_down(wf)
    assert bg_loop.is_closed()
    assert wf._async_runners == {}


def test_local_executor_cached_or_run_outside_event_loop():
    async_calls = []

    def _fake_async_run(coro):
        async_calls.append(coro)
        return asyncio.run(coro)

    def _make_executor():
        return SimpleNamespace(
            _cancelled=False,
            workflow=SimpleNamespace(
                workflow_settings=SimpleNamespace(cache=None),
                async_run=_fake_async_run,
            ),
        )

    # 1. Caching disabled: run_func executes with no running event loop and no async_run calls
    run_calls = []

    def _record_run(arg):
        with pytest.raises(RuntimeError):
            asyncio.get_running_loop()
        run_calls.append(arg)

    executor = _make_executor()
    job_no_cache = SimpleNamespace(rule=SimpleNamespace(cache=None))
    LocalExecutor.cached_or_run(executor, job_no_cache, _record_run, "no_cache")
    assert run_calls == ["no_cache"]
    assert async_calls == []

    # 2. Caching enabled + cache miss: fetch awaited, run_func outside event loop, store awaited
    run_calls.clear()
    async_calls.clear()
    cache_events = []

    class _MissCache:
        output = True

        async def fetch(self, job):
            cache_events.append(("fetch", job))
            raise CacheMissException("miss")

        async def store(self, job):
            cache_events.append(("store", job))

    executor.workflow.workflow_settings.cache = object()
    job_miss = SimpleNamespace(rule=SimpleNamespace(cache=_MissCache()))
    LocalExecutor.cached_or_run(executor, job_miss, _record_run, "miss")
    assert run_calls == ["miss"]
    assert cache_events == [("fetch", job_miss), ("store", job_miss)]
    assert len(async_calls) == 2

    # 3. Caching enabled + cache hit: fetch awaited, run_func and store skipped
    run_calls.clear()
    async_calls.clear()
    cache_events.clear()

    class _HitCache:
        output = True

        async def fetch(self, job):
            cache_events.append(("fetch", job))

        async def store(self, job):
            cache_events.append(("store", job))

    job_hit = SimpleNamespace(rule=SimpleNamespace(cache=_HitCache()))
    LocalExecutor.cached_or_run(executor, job_hit, _record_run, "hit")
    assert run_calls == []
    assert cache_events == [("fetch", job_hit)]
    assert len(async_calls) == 1

    # 4. Cancelled during run_func: cache.store is skipped
    run_calls.clear()
    async_calls.clear()
    cache_events.clear()

    def _cancelling_run(arg):
        run_calls.append(arg)
        executor._cancelled = True

    job_cancelled = SimpleNamespace(rule=SimpleNamespace(cache=_MissCache()))
    LocalExecutor.cached_or_run(executor, job_cancelled, _cancelling_run, "cancelled")
    assert run_calls == ["cancelled"]
    assert cache_events == [("fetch", job_cancelled)]
    assert len(async_calls) == 1

    # 5. Already cancelled before cached_or_run starts: raises CancelledError immediately
    run_calls.clear()
    async_calls.clear()
    cache_events.clear()
    with pytest.raises(CancelledError):
        LocalExecutor.cached_or_run(executor, job_miss, _record_run, "pre_cancelled")
    assert run_calls == []
    assert cache_events == []
    assert async_calls == []


def test_local_executor_cancel_does_not_wait_and_cancels_queued():
    pool = ThreadPoolExecutor(max_workers=1)
    successes = []
    errors = []
    executor = SimpleNamespace(
        pool=pool,
        _cancelled=False,
        workflow=SimpleNamespace(linemaps={}),
        report_job_success=successes.append,
        report_job_error=errors.append,
        handle_job_error=lambda job: None,
    )
    executor._callback = partial(LocalExecutor._callback, executor)

    entered = threading.Event()
    release = threading.Event()
    queued_ran = threading.Event()

    def _blocking_job():
        entered.set()
        release.wait(timeout=5)

    def _queued_job():
        queued_ran.set()

    running_future = pool.submit(_blocking_job)
    running_future.add_done_callback(
        partial(executor._callback, SimpleNamespace(job="running"))
    )
    queued_future = pool.submit(_queued_job)
    queued_future.add_done_callback(
        partial(executor._callback, SimpleNamespace(job="queued"))
    )

    try:
        assert entered.wait(timeout=5)
        start = time.monotonic()
        LocalExecutor.cancel(executor)
        elapsed = time.monotonic() - start

        assert elapsed < 1.0
        assert not release.is_set()
        assert executor._cancelled is True
        assert queued_future.cancelled()
        assert not queued_ran.is_set()
        assert errors == []
    finally:
        release.set()
        running_future.result(timeout=5)
        pool.shutdown(wait=True)

    # Normal shutdown still waits for running jobs to finish
    pool2 = ThreadPoolExecutor(max_workers=1)
    finished = threading.Event()
    executor2 = SimpleNamespace(pool=pool2)

    def _short_job():
        time.sleep(0.05)
        finished.set()

    pool2.submit(_short_job)
    LocalExecutor.shutdown(executor2)
    assert finished.is_set()


def test_local_executor_run_group_job_terminates_service_on_cancel(monkeypatch):
    terminated = []
    killed = []
    monkeypatch.setattr(
        "snakemake.executors.local.shell",
        SimpleNamespace(terminate=terminated.append, kill=killed.append),
    )

    service_job = SimpleNamespace(is_service=True, jobid=1)
    consumer_job = SimpleNamespace(is_service=False, jobid=2)
    group = [service_job, consumer_job]

    # Case A: queued consumer future is cancelled while service future is still pending
    terminated.clear()
    killed.clear()
    service_future = Future()
    consumer_future = Future()
    assert consumer_future.cancel()
    executor = SimpleNamespace(
        _cancelled=False,
        run_single_job=lambda j: service_future if j.is_service else consumer_future,
        workflow=SimpleNamespace(linemaps={}),
        report_job_success=lambda info: pytest.fail("should not report success"),
        report_job_error=lambda info: pytest.fail("should not report error"),
        handle_job_error=lambda job: None,
    )
    with pytest.raises(CancelledError):
        LocalExecutor.run_group_job(executor, group)
    assert terminated == [1]
    assert killed == [2]
    assert service_future.cancelled()

    group_future = Future()
    group_future.set_exception(CancelledError())
    LocalExecutor._callback(executor, SimpleNamespace(job=group), group_future)

    # Case B: consumer raises CancelledError inside cached_or_run before starting
    terminated.clear()
    killed.clear()
    service_future2 = Future()
    consumer_future2 = Future()
    consumer_future2.set_exception(CancelledError())
    executor2 = SimpleNamespace(
        _cancelled=False,
        run_single_job=lambda j: service_future2 if j.is_service else consumer_future2,
    )
    with pytest.raises(CancelledError):
        LocalExecutor.run_group_job(executor2, group)
    assert terminated == [1]
    assert killed == [2]

    # Case C: pool shuts down mid-submission while _cancelled becomes True
    terminated.clear()
    killed.clear()
    service_future3 = Future()

    def _submit_mid_cancel(j):
        if j.is_service:
            return service_future3
        executor3._cancelled = True
        raise RuntimeError("cannot schedule new futures after shutdown")

    executor3 = SimpleNamespace(_cancelled=False, run_single_job=_submit_mid_cancel)
    with pytest.raises(CancelledError):
        LocalExecutor.run_group_job(executor3, group)
    assert terminated == [1]
    assert killed == [2]
