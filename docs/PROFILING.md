# Profiling

The **CUDA profiler** section under the timeline (click the arrow to open it; drag the handle to
share the space with the graph) has two parts: a CUDA trace of one service, and the GPU's
hardware counters.

## CUDA trace

Uses [Nsight Systems](https://developer.nvidia.com/nsight-systems) (`nsys`, part of the CUDA
toolkit). No extra permissions are needed.

1. Pick the service and press **Restart under profiler**. `nsys` cannot attach to a running
   process, so the service restarts under `nsys launch`, which loads the tracing hooks without
   recording (a few percent slower while hooked). Child processes are traced too.
2. Press **Record**, run your request, then **Stop**. Or tick **Auto record**: it records each of
   this service's requests, from when it starts working until it has been idle for half a second.
   `nsys` takes about half a second to start, so the very start of a request is missed.
3. The table lists:
   - **Kernels**: launches, GPU time and share, average and longest launch, and how often the GPU
     went idle right after it. Open a kernel for its first launch and the idle gaps (2 ms or more)
     that followed it; gaps that keep following one kernel point at CPU-side work at that step
     (sampling, a CPU layer, waiting for the disk).
   - **Memory copies** per direction, with bytes and bandwidth, and beneath them copy bursts of
     32 MB or more.
   - **Allocations** of 64 MB or more, and how long the host waited for the GPU.

Events are also dots on a **CUDA** lane under the graph, and red `[ ]` marks show where the trace
starts and ends. Clicking an event row pauses the graph on it; clicking a kernel row marks each of
its launches; clicking a dot selects its row. **Open in Nsight Systems** opens the full capture,
**Clear** empties the table. Press **Restart without profiler** when done.

Only the latest capture per service is kept, in `state/profiles/`. Only services the orchestrator
starts can be profiled, one at a time.

## GPU counters

![GPU counters](images/timeline_counters.png)

The **GPU counters** row records the whole card's hardware counters 1000 times a second: SMs
active, instruction issue, tensor cores, occupancy (warps in flight, unused warp slots), VRAM read
and write bandwidth, PCIe both ways, copy engines, the graphics/compute engine and the clock. Once
recorded they appear under **Vertical axis** (the line is the average per pixel, the band the
lowest to highest sample) and in the hover text; blue `[ ]` marks each recording.

The driver lets only root read these counters, so they come from a small helper,
`helpers/gpu_counters_helper.py`, the only code in the project that runs as root. Install it once
(and again after updating the project):

```bash
sudo helpers/install_gpu_counters_helper.sh            # --uninstall removes it
```

That copies it to `/usr/local/libexec/vram-orchestrator/gpu-counters-helper`, owned by root, and adds
a polkit action so the password prompt says what it is for. The orchestrator only ever runs that
copy: the one in the project folder is yours to edit, so running it as root would let anything
running as you change what root runs. The orchestrator refuses a copy that is not root-owned all
the way up, or that differs from the project's version.

- **Start helper…** runs it through `pkexec` (one password prompt) until **Stop helper** or until
  the orchestrator quits. It records only on **Record** / **Stop**, or with **Auto record** for
  each request of any service.
- It reads only `start`, `stop` and `quit` from the pipe the orchestrator opened (no socket or
  port), and runs one Nsight Systems session that collects GPU metrics only, around
  `sleep infinity` run as you.
- It takes the user from pkexec (`PKEXEC_UID`), runs only an `nsys` that is owned and writable only
  by root along its whole path, gives nsys a fixed environment with its temporary files in the
  helper's private folder, hands each recording to you as your file, stops a recording after 15
  minutes, and cleans up when it exits. It is standard-library Python and refuses to run outside
  isolated mode (`python3 -I`).

## Instruction-level profiling (left out on purpose)

Which instructions inside a kernel take the time (Nsight Compute) is not part of this project. The
driver checks the permission of the program being profiled, not of the profiler, so it only works
with `options nvidia NVreg_RestrictProfilingToAdminUsers=0` in `/etc/modprobe.d/` and a reboot. That
lets every user on the machine read the GPU's performance counters again, which reopens a known
side channel: [CVE-2018-6260](https://nvd.nist.gov/vuln/detail/CVE-2018-6260), through which a
local user may read data another program processes on the GPU (see NVIDIA's
[ERR_NVGPUCTRPERM](https://developer.nvidia.com/ERR_NVGPUCTRPERM)). It is a minor risk on a
single-user machine, but not one this project asks anyone to take, so the feature was left out. You
are welcome to add it in your own fork; please do not open pull requests that add it or issues that
ask for it.
