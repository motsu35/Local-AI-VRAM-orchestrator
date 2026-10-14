from vram_orchestrator.scheduler import MiB, Load, Scheduler, Unload

GB = 1024 * MiB
CTX = 400 * MiB  # per-process CUDA context that never goes away


def make(total=10 * GB, starvation=30, **services):
    s = Scheduler(safety_margin=0, starvation_seconds=starvation)
    s.set_services({sid: cfg for sid, cfg in services.items()})
    s.observe_gpu(True, total, total)
    return s


def observe(s, now, busy=(), **usage):
    """usage: service -> bytes held including context; recomputes free memory."""
    used = 0
    for sid in s.services:
        u = usage.get(sid, CTX)
        s.observe_service(sid, running=True, usage=u, busy=sid in busy, now=now)
        used += u
    s.observe_gpu(True, s.total, s.total - used)


def test_fcfs_grant_when_free():
    s = make(a=(0, False))
    observe(s, 0)
    assert s.request("a", "m", 4 * GB, 0).status == "granted"


def test_small_model_skips_line_when_it_fits():
    # The user's example: 10 GB card, A holds 6 GB, B (9 GB) waits, C (2 GB) fits next to A.
    s = make(a=(0, False), b=(0, False), c=(0, False))
    observe(s, 0, busy=("a",), a=6 * GB, b=CTX, c=CTX)
    free_after_ctx = s.free
    assert free_after_ctx < 9 * GB
    assert s.request("b", "big", 9 * GB, 0).status == "wait"
    assert s.request("c", "small", 1 * GB, 1).status == "granted"


def test_no_skipping_past_starved_head():
    s = make(starvation=30, a=(0, False), b=(0, False), c=(0, False))
    observe(s, 0, busy=("a",), a=6 * GB)
    assert s.request("b", "big", 9 * GB, 0).status == "wait"
    observe(s, 31, busy=("a",), a=6 * GB)
    assert s.request("c", "small", 1 * GB, 31).status == "wait"


def test_waiting_head_evicts_idle_service_and_is_granted_after():
    s = make(a=(0, False), b=(0, False))
    observe(s, 0, a=6 * GB)
    assert s.request("b", "big", 7 * GB, 0).status == "wait"
    actions = s.tick(1)
    assert [type(a) for a in actions] == [Unload]
    assert actions[0].service == "a" and not actions[0].force
    observe(s, 2, a=CTX)  # a unloaded
    s.tick(2)
    assert s.request("b", "big", 7 * GB, 2).status == "granted"


def test_busy_service_unloads_only_after_job_finishes():
    s = make(a=(0, False), b=(0, False))
    observe(s, 0, busy=("a",), a=6 * GB)
    s.request("b", "big", 7 * GB, 0)
    assert s.tick(1) == []  # a is mid-job
    observe(s, 5, a=6 * GB)  # job done
    actions = s.tick(5)
    assert len(actions) == 1 and actions[0].service == "a"


def test_deferring_service_gets_unload_immediately():
    s = make(a=(0, True), b=(0, False))
    observe(s, 0, busy=("a",), a=6 * GB)
    s.request("b", "big", 7 * GB, 0)
    actions = s.tick(1)
    assert len(actions) == 1 and actions[0].service == "a"


def test_evicted_service_waits_behind_head():
    s = make(a=(0, False), b=(0, False))
    observe(s, 0, a=6 * GB)
    s.request("b", "big", 7 * GB, 0)
    s.tick(1)  # a told to unload
    assert s.request("a", "other", 1 * GB, 1).status == "wait"


def test_idle_timeout_unloads():
    s = make(a=(60, False))
    observe(s, 0, a=6 * GB)
    assert s.tick(30) == []
    observe(s, 61, a=6 * GB)
    actions = s.tick(61)
    assert len(actions) == 1 and actions[0].reason == "idle"


def test_force_load_internal_jumps_queue_and_emits_load():
    s = make(a=(0, False), b=(0, False), llama=(0, False))
    observe(s, 0, busy=("a",), a=6 * GB)
    s.request("b", "big", 9 * GB, 0)
    s.force_load("llama", "qwen", 5 * GB, 1)
    assert s.status(1)["queue"][0]["service"] == "llama"
    observe(s, 3, a=CTX)
    actions = s.tick(3)
    assert Load("llama", "qwen") in actions


def test_service_may_reuse_its_own_memory():
    s = make(a=(0, False), b=(0, False))
    observe(s, 0, a=8 * GB)
    # a swaps to a different 7 GB model; it can evict its own 7.6 GB, b holds nothing.
    assert s.request("a", "other", 7 * GB, 0).status == "granted"


def test_oversized_request_capped_to_whole_card():
    s = make(a=(0, False))
    observe(s, 0)
    assert s.request("a", "huge", 40 * GB, 0).status == "granted"


def test_reservation_blocks_double_booking():
    s = make(a=(0, False), b=(0, False))
    observe(s, 0)
    assert s.request("a", "m", 6 * GB, 0).status == "granted"
    # a has not started allocating yet; b must not take the same memory.
    assert s.request("b", "m", 6 * GB, 0).status == "wait"


def test_stale_request_expires():
    s = make(a=(0, False), b=(0, False))
    observe(s, 0, a=6 * GB)
    s.request("b", "big", 9 * GB, 0)
    s.tick(100)
    assert s.status(100)["queue"] == []


def test_no_gpu_info_fails_open():
    s = make(a=(0, False))
    s.observe_gpu(False, 0, 0)
    assert s.request("a", "m", 99 * GB, 0).status == "granted"
