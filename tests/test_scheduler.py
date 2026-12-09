from vram_orchestrator.scheduler import Load, MiB, Scheduler, Unload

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


def test_cuda_context_of_a_late_starting_process_is_not_a_model():
    """ComfyUI: 0 bytes before CUDA is set up, then a 400 MB context that never goes away. The idle
    timeout must not unload that context over and over (it used to, every UNLOAD_TIMEOUT)."""
    s = make(a=(60, True))
    observe(s, 0, a=0)
    observe(s, 1, a=CTX)
    assert not s.services["a"].loaded
    observe(s, 2, a=CTX + 6 * GB)
    assert s.services["a"].loaded
    observe(s, 3, a=CTX)  # unloaded again
    assert not s.services["a"].loaded
    assert s.tick(200) == []  # idle long past the timeout, but nothing to unload


def test_process_that_drops_to_zero_after_using_the_gpu_counts_zero():
    """llama.cpp router: model processes come and go, so 0 after a load is the real floor."""
    s = make(a=(0, False))
    observe(s, 0, a=0)
    observe(s, 1, a=3 * GB)
    observe(s, 2, a=0)
    observe(s, 3, a=500 * MiB)  # a small model: loaded, now that the floor is known to be 0
    assert s.services["a"].baseline == 0 and s.services["a"].loaded


def test_request_cancels_own_idle_unload():
    """A new job on a service whose idle unload is pending is granted at once, instead of waiting
    for that unload to finish (up to UNLOAD_TIMEOUT)."""
    s = make(a=(60, True))
    observe(s, 0, a=CTX)
    observe(s, 1, a=CTX + 6 * GB)
    actions = s.tick(100)
    assert [type(x) for x in actions] == [Unload] and s.services["a"].unload == "graceful"
    observe(s, 101, a=CTX + 6 * GB)  # the unload has not shown up yet
    assert s.request("a", "sdxl", 1 * GB, 101).status == "granted"
    assert s.services["a"].unload is None


def test_request_still_waits_for_an_unload_making_room():
    s = make(a=(0, False), b=(0, False))
    observe(s, 0, a=CTX + 6 * GB)
    s.request_unload("a", force=False, reason="making room for b")
    assert s.request("a", "m", 1 * GB, 1).status == "wait"


def test_what_an_unload_leaves_behind_is_learned_as_overhead():
    """The floor was learned as 0 anyway (a helper process that used CUDA and exited, or a missed
    NVML reading): after an unload settles, the ~0.4 GB left is overhead, not a model."""
    s = make(a=(60, True))
    observe(s, 0, a=0)
    observe(s, 1, a=CTX)
    observe(s, 2, a=0)  # the bad reading
    observe(s, 3, a=CTX)
    assert s.services["a"].loaded  # the context looks like a model
    actions = s.tick(100)
    assert [type(x) for x in actions] == [Unload]
    observe(s, 105, a=CTX)
    s.tick(105)
    assert s.services["a"].unload == "graceful"  # not settled yet
    observe(s, 111, a=CTX)
    s.tick(111)
    assert not s.services["a"].loaded and s.services["a"].unload is None
    observe(s, 300, a=CTX)
    assert s.tick(300) == []  # no more idle unloads


def test_a_model_that_did_not_unload_is_not_mistaken_for_overhead():
    s = make(a=(60, True))
    observe(s, 0, a=CTX)
    observe(s, 1, a=CTX + 6 * GB)
    s.tick(100)
    for t in (110, 120, 130):
        observe(s, t, a=CTX + 6 * GB)  # the tool ignored the unload
        s.tick(t)
    assert s.services["a"].loaded  # still counted, so its memory is not handed out twice


def test_whole_card_request_is_not_stuck_behind_an_idle_cuda_context():
    """The reported case: PolyStrata asks for more than the card (its expert cache takes whatever is
    free) while ComfyUI sits at 0.25 GB with no model. Nothing can be unloaded, so the request must
    be capped to what is actually free and granted, not wait forever."""
    s = make(total=12 * GB, comfy=(60, True), strata=(300, False))
    s.safety_margin = 512 * MiB
    observe(s, 0, comfy=0, strata=0)
    observe(s, 1, comfy=250 * MiB, strata=0)  # the CUDA context: not a model
    observe(s, 2, comfy=0, strata=0)  # a stray 0 reading: its floor is 0, as on the machine it happened on
    observe(s, 3, comfy=250 * MiB, strata=0)
    assert s.services["comfy"].baseline == 0
    s.observe_gpu(True, s.total, s.total - 250 * MiB - 1500 * MiB)  # + desktop and driver
    assert not s.services["comfy"].loaded
    decision = s.request("strata", "q2_0", 11 * GB, 4)
    assert decision.status == "granted", decision.message
    assert s.reservations[0].bytes <= s.free - s.safety_margin  # what was granted is really free


# ----- waiting for follow-up requests before a model switch ------------------------------------


def agents(follow_up=15):
    """llama has its model loaded and is busy with an agent; polystrata waits for the card."""
    s = make(llama=(0, False), poly=(0, False))
    s.follow_up_seconds = follow_up
    observe(s, 0, busy=("llama",), llama=8 * GB)
    assert s.request("poly", "Qwen", 8 * GB, 0).status == "wait"
    return s


def unloads(actions) -> list[str]:
    return [a.service for a in actions if isinstance(a, Unload)]


def test_without_the_wait_a_finished_request_unloads_at_once():
    s = agents(follow_up=0)
    assert unloads(s.tick(1)) == []  # busy: its job finishes first
    observe(s, 2, llama=8 * GB)  # the tool call ran; llama is idle
    assert unloads(s.tick(2)) == ["llama"]
    observe(s, 3, llama=8 * GB)
    assert s.request("llama", "Coder", 8 * GB, 3).status == "wait"  # its next tool call queues behind


def test_a_follow_up_within_the_wait_keeps_the_model_loaded():
    s = agents()
    observe(s, 2, llama=8 * GB)  # the request finished at 2
    assert unloads(s.tick(2)) == [] and s.services["llama"].unload_held
    observe(s, 10, llama=8 * GB)
    assert unloads(s.tick(10)) == []  # 8 s quiet: still waiting
    s.asked("llama", 12)  # the next tool call (its model is loaded: granted without the queue)
    assert s.services["llama"].unload is None  # the unload is called off
    observe(s, 13, busy=("llama",), llama=8 * GB)
    assert unloads(s.tick(13)) == []  # planned again for poly, held again while llama works
    assert s.services["llama"].unload_held
    observe(s, 20, llama=8 * GB)  # its last tool call finished at 20
    assert unloads(s.tick(30)) == []
    assert "llama unloads once 15 s pass without a request from it" in s.request("poly", "Qwen", 8 * GB, 30).message
    observe(s, 35, llama=8 * GB)
    assert unloads(s.tick(35)) == ["llama"]  # 15 s without one: the switch
    observe(s, 36, llama=CTX)
    s.tick(36)
    assert s.request("poly", "Qwen", 8 * GB, 36).status == "granted"


def test_a_request_for_another_model_does_not_call_the_switch_off():
    s = agents()
    observe(s, 2, llama=8 * GB)
    s.tick(2)
    assert s.request("llama", "Other", 8 * GB, 5).status == "wait"  # behind poly, first in line
    assert s.services["llama"].unload_held  # its own model stays for now: the wait starts again
    observe(s, 21, llama=8 * GB)
    assert unloads(s.tick(21)) == ["llama"]  # 15 s on, poly gets the card; llama's request is next


def test_a_forced_request_does_not_wait_for_follow_ups():
    s = agents()
    observe(s, 2, llama=8 * GB)
    s.tick(2)
    assert s.services["llama"].unload_held
    s.force_load("poly", None, 0, 3)
    observe(s, 3, llama=8 * GB)
    assert unloads(s.tick(3)) == ["llama"]
    assert not s.services["llama"].unload_held


def test_idle_and_manual_unloads_do_not_wait_for_follow_ups():
    s = make(llama=(10, False))
    s.follow_up_seconds = 15
    observe(s, 0, llama=8 * GB)
    assert unloads(s.tick(10)) == ["llama"]  # its idle timeout is its own setting
    s = make(llama=(0, False))
    s.follow_up_seconds = 15
    observe(s, 0, llama=8 * GB)
    s.request_unload("llama", force=False)
    assert unloads(s.tick(1)) == ["llama"]


def test_the_cap_ends_the_wait_for_follow_ups(cap=60):
    s = agents()
    s.follow_up_cap = cap
    for t in range(2, 60, 10):  # an agent that never stops: a tool call every 10 s
        observe(s, t, llama=8 * GB)
        s.asked("llama", t)
        s.request("poly", "Qwen", 8 * GB, t)  # poly keeps asking, as its client does
        assert unloads(s.tick(t)) == [] and s.services["llama"].unload_held
    assert "(in 2 s at the latest, then once its current job is done)" in s.request("poly", "Qwen", 8 * GB, 58).message
    observe(s, 60, busy=("llama",), llama=8 * GB)  # 60 s after poly asked, llama is mid-call
    assert unloads(s.tick(60)) == [] and not s.services["llama"].unload_held  # no longer held...
    s.asked("llama", 61)
    assert s.services["llama"].unload == "graceful"  # ...nor called off by a follow-up
    observe(s, 62, llama=8 * GB)
    assert unloads(s.tick(62)) == ["llama"]  # the switch, once its current job is done
