"""Benchmark: how fast each GGUF weight format runs a mixture-of-experts model's routed experts on this
GPU, measured with PolyStrata's own kernels (strata::kernels::native_mmvq_ids, as strata-poly's decoding
calls it for experts in VRAM). A smaller format is not always a faster one, so it helps to choose which
quantisation of a model to download. No model is loaded.

helpers/expert_fmt_bench.cu does the measuring. It is compiled for the card against PolyStrata's kernel
library (its setup's build when there is one, else built here from the checkout's sources) and ggml's CPU
library, which makes the test weights. What is built stays in state/benchmarks/work/formats for the next
run; the checkout is only read.
"""

from __future__ import annotations

import os
import re
import shutil
import statistics
from dataclasses import dataclass, field
from pathlib import Path

from .bench_servers import StrataSource, by_engine, facts_of, models
from .bench_suite import BenchError, Run, Tool
from .bench_types import Best, Column, Kind, Setting, Table
from .config import APP_DIR
from .control import RpcError

SOURCE = APP_DIR / "helpers" / "expert_fmt_bench.cu"
# The static libraries it may need, in link order; one a build does not have is left out.
LIBRARIES = ("libstrata_kernels.a", "libstrata_pf_fp4.a", "libstrata_core.a", "libstrata_quant.a")
TARGETS = ("strata_kernels", "strata_pf_fp4", "strata_core", "strata_quant")
# Where PolyStrata's setup builds its engine, in the checkout.
BUILDS = ("terminal/build-poly", "build-poly", "terminal/build", "build", "engine/build-poly", "engine/build")
WARP = "STRATA_SLOTS_WARP"
# Every format the bench knows (helpers/expert_fmt_bench.cu), by the bits a weight takes, roughly.
FORMATS = {
    "1 bit": ["IQ1_S", "IQ1_M"],
    "2 bits": ["IQ2_XXS", "IQ2_XS", "IQ2_S", "Q2_0", "Q2_K"],
    "3 bits": ["IQ3_XXS", "IQ3_S", "Q3_K"],
    "4 bits": ["IQ4_XS", "IQ4_NL", "Q4_0", "Q4_K", "MXFP4", "NVFP4"],
    "5 bits": ["Q5_0", "Q5_1", "Q5_K"],
    "6 bits": ["Q6_K"],
    "8 bits": ["Q8_0"],
}
NO_MODEL = "None: the sizes in the settings"
NOISE = "Differences under about 5% are noise: the GPU's clocks drift between runs."


# ----- what the bench prints -----------------------------------------------------------------------------------


@dataclass
class Measured:
    """One run of the bench (its INFO, WARN, SKIP, CHECK and CSV lines)."""

    info: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    skipped: dict[str, str] = field(default_factory=dict)
    right: dict[str, bool] = field(default_factory=dict)  # format -> the kernel's results are those ggml's weights give
    rows: dict[str, dict[str, float]] = field(default_factory=dict)  # format -> its figures


def parse(text: str) -> Measured:
    out, header = Measured(), None
    for line in text.splitlines():
        kind, *p = line.split(",")
        if kind == "INFO" and len(p) >= 2:
            out.info[p[0]] = ",".join(p[1:])
        elif kind == "WARN":
            out.warnings.append(",".join(p))
        elif kind == "SKIP" and p:
            out.skipped[p[0]] = ",".join(p[1:])
        elif kind == "CHECK" and len(p) >= 5:
            out.right[p[0]] = p[4] == "1"
        elif kind == "CSV" and p and p[0] == "format":
            header = p[1:]
        elif kind == "CSV" and header:
            out.rows[p[0]] = {k: float(v) for k, v in zip(header, p[1:])}
    if not out.rows:
        raise BenchError("the bench printed no results: " + " / ".join(text.splitlines()[-3:]))
    return out


def averaged(runs: list[Measured]) -> dict[str, dict[str, float]]:
    return {f: {k: statistics.fmean(r.rows[f][k] for r in runs) for k in row} for f, row in runs[0].rows.items()}


def results(usual: list[Measured], warp: list[Measured]) -> Table:
    """The table, fastest format first."""
    mean, with_warp = averaged(usual), averaged(warp) if warp else {}
    order = sorted(mean, key=lambda f: mean[f]["step_us"])
    fastest = mean[order[0]]["step_us"]
    best = lambda figures, key, unit="µs": (  # noqa: E731
        f"Best here: {(f := min(figures, key=lambda x: figures[x][key]))} ({figures[f][key]:.{2 if unit == 'MiB' else 1}f} {unit}).")
    experts = usual[0].info.get("experts", "its")
    columns = [
        Column("Format", "The GGUF weight format of the expert tensors: the quantisation in a model's file name.",
               text=True),
        Column("Bits/weight", "Storage per weight. Lower: a smaller download, and more of the model in VRAM. Higher usually "
                              "means quality closer to the original. A format that is both faster and larger than another is "
                              "usually a free upgrade over it."),
        Column("MiB/expert", "VRAM one expert takes. Lower: more of them fit, and one on the CPU costs far more than any "
                             "difference here. " + best(mean, "mib_per_expert", "MiB"), best=Best.LOW),
        Column("Gate or up µs", f"Time to multiply one token by one input matrix of its {experts} experts. Lower is better. "
                                + best(mean, "gate_us"), best=Best.LOW),
        Column("Down µs", "The same for their down matrices: as many weights, in short rows. Much slower than gate or up: the "
                          "kernel uses the GPU poorly for this format. " + best(mean, "down_us"), best=Best.LOW),
        Column("Expert total µs", "The main figure: GPU time for one token's experts in one layer, with the engine's default "
                                  "settings. Times the model's layers: the cost per token. " + best(mean, "step_us"),
               best=Best.LOW, main=True),
        Column("Vs. fastest", "Expert total, divided by the fastest format's."),
        Column("4 tokens µs", "Expert total for 4 tokens in one go, as when 4 drafted tokens are checked. "
                              + best(mean, "step4_us"), best=Best.LOW),
    ]
    if warp:
        columns.append(Column("Slots warp µs", f"Expert total with the engine switch {WARP}=1 (off by default on NVIDIA cards); it "
                              "applies to every format at once. If you run the engine with it, go by this column. "
                              + best(with_warp, "step_us"), best=Best.LOW))
    rows, wrong = [], [i for i, f in enumerate(order) if not all(r.right.get(f, True) for r in usual)]
    for i, f in enumerate(order):
        m = mean[f]
        row = [f"{f} (wrong results)" if i in wrong else f, f"{m['bpw']:.2f}",
               f"{m['mib_per_expert']:.2f}", f"{m['gate_us']:.1f}", f"{m['down_us']:.1f}", f"{m['step_us']:.1f}",
               f"{m['step_us'] / fastest:.2f}×", f"{m['step4_us']:.1f}"]
        if warp:
            w = with_warp[f]["step_us"]
            row.append(f"{w:.1f} ({100 * (w / m['step_us'] - 1):+.0f}%)")
        rows.append(row)
    return Table("Weight formats, fastest first", columns, rows, NOISE, wrong)


def notes(usual: list[Measured]) -> list[str]:
    i = usual[0].info
    out = [f"{i.get('device', 'GPU')}: hidden size {i.get('hidden')}, expert feed-forward {i.get('ff')}, {i.get('experts')} "
           f"experts per token; {i.get('pool_experts')} experts per format in VRAM.",
           "Only the GPU time of the routed experts: not attention, the router, or experts on the CPU."]
    if len(usual) > 1:
        apart = [100 * (max(v) / min(v) - 1) for f in usual[0].rows if (v := [r.rows[f]["step_us"] for r in usual])]
        out.append(f"The {len(usual)} runs were up to {max(apart):.1f}% apart.")
    out += usual[0].warnings
    out += [f"{f} was left out: {reason}." for f, reason in usual[0].skipped.items()]
    return out


# ----- building it ---------------------------------------------------------------------------------------------


def toolkit_path() -> str:
    """PATH with the CUDA toolkit on it: a program started from a desktop menu often lacks it."""
    path = os.environ.get("PATH", "")
    if shutil.which("nvcc", path=path):
        return path
    found = sorted(Path("/usr/local").glob("cuda*/bin/nvcc"), key=lambda p: [int(n) for n in re.findall(r"\d+", str(p))])
    return os.pathsep.join([*(str(p.parent) for p in found[-1:]), "/opt/cuda/bin", path])


class Builder:
    def __init__(self, run: Run, checkout: Path):
        self.run, self.work = run, run.work
        self.env = {**os.environ, "PATH": toolkit_path()}
        self.engine = next((d for d in (checkout / "engine", checkout)
                            if (d / "include/strata/kernels/native_mmvq.hpp").is_file()), None)
        if self.engine is None:
            raise BenchError(f"{checkout} has no engine sources (engine/include/strata/kernels/native_mmvq.hpp).")
        self.checkout = checkout
        self.generator = ["-G", "Ninja"] if self.which("ninja") else []

    def which(self, tool: str) -> str | None:
        return shutil.which(tool, path=self.env["PATH"])

    def need(self, *tools: str) -> None:
        if missing := [t for t in tools if not self.which(t)]:
            raise BenchError(f"{', '.join(missing)} not found: the bench is compiled for your GPU, which takes the CUDA toolkit "
                             "(nvcc), cmake and a C++ compiler.")

    def tool(self, argv: list, name: str, env: dict | None = None) -> str:
        return self.run.output_of([self.which(str(argv[0])) or argv[0], *argv[1:]], self.run.folder / f"{name}.log",
                                  env or self.env)

    def architecture(self, gpu: int) -> str:
        """The card's, as nvcc names it: "86"."""
        self.need("nvidia-smi")
        out = self.tool(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader", "-i", str(gpu)], "gpu")
        if not re.fullmatch(r"\d+\.\d+", out.strip()):
            raise BenchError(f"nvidia-smi did not say what the GPU can do: {out.strip()}")
        return out.strip().replace(".", "")

    def kernels(self, arch: str, rebuild: bool) -> Path:
        """The folder with PolyStrata's kernel library, built when there is none to use."""
        if not rebuild:
            for folder in (self.checkout / b for b in BUILDS):
                if (folder / LIBRARIES[0]).is_file() and self._current(folder / LIBRARIES[0]):
                    return folder
        self.need("cmake", "nvcc")
        folder = self.work / f"engine-sm_{arch}"
        self.run.say("Building PolyStrata's kernels (several minutes, the first time)", 0.02)
        self.tool(["cmake", "-S", self.engine, "-B", folder, "-DCMAKE_BUILD_TYPE=Release", "-DSTRATA_ENABLE_CUDA=ON",
                   "-DSTRATA_ENABLE_HIP=OFF", "-DSTRATA_BUILD_TESTS=OFF", f"-DCMAKE_CUDA_ARCHITECTURES={arch}",
                   *self.generator], "engine-configure")
        known = self.tool(["cmake", "--build", folder, "--target", "help"], "engine-targets").split()
        wanted = [t for t in TARGETS if any(k.split(":")[0] == t for k in known)]
        self.tool(["cmake", "--build", folder, "--config", "Release", "-j", str(os.cpu_count() or 4),
                   *(x for t in wanted for x in ("--target", t))], "engine-build")
        return folder

    def _current(self, library: Path) -> bool:
        """It has the call that is measured (older engines do not). Without nm the linker will tell."""
        if not self.which("nm"):
            return True
        return "strata::kernels::native_mmvq_ids(" in self.tool(["nm", "-C", library], "kernel-symbols")

    def ggml(self) -> Path:
        source = self.engine / "third_party" / "strata-ggml" / "ggml"
        if not (source / "CMakeLists.txt").is_file():
            raise BenchError(f"There is no ggml in {source}; the bench makes its test weights with it.")
        folder = self.work / "ggml"
        library = folder / "src" / "libggml-base.a"
        if not library.is_file():
            self.need("cmake")
            self.run.say("Building ggml", 0.06)
            self.tool(["cmake", "-S", source, "-B", folder, "-DCMAKE_BUILD_TYPE=Release", "-DGGML_CUDA=OFF",
                       "-DBUILD_SHARED_LIBS=OFF", "-DGGML_BUILD_TESTS=OFF", "-DGGML_BUILD_EXAMPLES=OFF", "-DGGML_OPENMP=OFF",
                       *self.generator], "ggml-configure")
            self.tool(["cmake", "--build", folder, "--target", "ggml-base", "--config", "Release"], "ggml-build")
        return library

    def bench(self, arch: str, kernels: Path, ggml: Path) -> Path:
        program, made_for = self.work / "expert_fmt_bench", self.work / "expert_fmt_bench.for"
        libraries = [kernels / n for n in LIBRARIES if (kernels / n).is_file()]
        inputs, what = [SOURCE, ggml, *libraries], f"{arch} {kernels}"
        if program.is_file() and made_for.is_file() and made_for.read_text() == what \
                and all(program.stat().st_mtime > p.stat().st_mtime for p in inputs):
            return program
        self.need("nvcc")
        self.run.say("Compiling the bench", 0.08)
        self.tool(["nvcc", "-O2", "-std=c++17", f"-arch=sm_{arch}", f"-I{self.engine / 'include'}",
                   f"-I{self.engine / 'third_party/strata-ggml/ggml/include'}", SOURCE, "-o", program, "-Xlinker",
                   "--start-group", *libraries, ggml, "-Xlinker", "--end-group", "-lcudart", "-lpthread", "-ldl"],
                  "bench-compile")
        made_for.write_text(what)
        return program


# ----- the benchmark ---------------------------------------------------------------------------------------------


class ExpertFormats(Tool):
    id = "formats"
    title = "Weight formats"
    about = ("How fast each quantisation (IQ1_S … Q8_0) runs a mixture-of-experts model's experts on your GPU, with "
             "PolyStrata's own kernels. A smaller one is not always faster: it helps to choose which to download. "
             "No model is loaded; 10 to 15 minutes with every format.")

    def settings(self, config) -> list[Setting]:
        StrataSource(config)  # its kernels are what is measured
        groups = moe_models(config)
        fitting = [label for labels in groups.values() for label in labels]
        shape = lambda key, label, usual, help, low, high: Setting(  # noqa: E731
            key, label, Kind.INT, None if fitting else usual, help, low, high, from_model=key, manual=usual, follows=True)
        return [
            Setting("model", "Shape of", Kind.CHOICE, fitting[0] if fitting else NO_MODEL, "The model whose experts' shape is "
                    "measured (its weights are not read: random ones do). Only mixture-of-experts models are listed. "
                    "None: type the sizes in the settings.", choices=[NO_MODEL, *fitting], main=True,
                    groups={"": [NO_MODEL], **groups}),
            Setting("formats", "Formats", Kind.PICK, [], "Uncheck the ones you would not use: fewer take less time.",
                    choices=[f for fs in FORMATS.values() for f in fs], groups=FORMATS),
            shape("hidden", "Hidden size", 2048, "The model's embedding length. Taken from the model above; choose None "
                  "there to type it.", 256, 16384),
            shape("ff", "Expert feed-forward size", 512, "The model's expert feed-forward length, as above. A format whose blocks "
                  "do not divide it is left out.", 64, 16384),
            shape("experts", "Experts per token", 8, "The model's experts used, as above.", 1, 64),
            Setting("runs", "Runs", Kind.INT, 2, "How often everything is measured; the runs are averaged.", 1, 10),
            Setting("rounds", "Rounds per run", Kind.INT, 15, "More: less noise. 3 is a quick look.", 1, 100),
            Setting("warp", f"Also with {WARP}=1", Kind.BOOL, True, "An engine switch that is off by default on NVIDIA cards and "
                    "changes how the down matrices are computed. Doubles the time."),
            Setting("share", "Share of the free VRAM", Kind.FLOAT, 0.6, "What the test weights may take, so that they are read "
                    "from VRAM and not from the GPU's cache.", 0.05, 0.9),
            Setting("rebuild", "Build PolyStrata's kernels afresh", Kind.BOOL, False, "Even if its setup has built them. "
                    "Several minutes."),
        ]

    def facts(self, config, model: str) -> dict[str, int]:
        return facts_of(config, model)

    def run(self, run: Run) -> None:
        s = run.settings
        formats = [f for fs in FORMATS.values() for f in fs if f not in s["formats"]]
        gpu = run.config.general.gpu_index
        build = Builder(run, StrataSource(run.config).install.checkout)
        run.say("Looking for PolyStrata's kernels", 0.01)
        arch = build.architecture(gpu)
        program = build.bench(arch, build.kernels(arch, s["rebuild"]), build.ggml())
        argv = [program, "--hidden", s["hidden"], "--ff", s["ff"], "--experts", s["experts"], "--rounds", s["rounds"],
                "--vram-frac", s["share"], *(["--formats", ",".join(formats)] if s["formats"] else [])]
        # The engine's defaults: none of its switches from the orchestrator's environment.
        env = {k: v for k, v in build.env.items() if not k.startswith("STRATA_")}
        env |= {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(gpu)}
        kinds = ["usual", "warp"] if s["warp"] else ["usual"]
        measured: dict[str, list[Measured]] = {k: [] for k in kinds}
        total, done = s["runs"] * len(kinds), 0
        for i in range(s["runs"]):  # in turns, so that the card warming up affects both alike
            for kind in kinds:
                switch = f" with {WARP}=1" if kind == "warp" else ""
                run.say(f"Measuring, run {i + 1} of {s['runs']}{switch}", 0.1 + 0.9 * done / total)
                text = run.output_of(argv, run.folder / f"measured-{kind}-{i + 1}.log", env | ({WARP: "1"} if switch else {}))
                measured[kind].append(parse(text))
                done += 1
            run.table(results(measured["usual"], measured.get("warp", [])))
        run.state.notes = notes(measured["usual"])


def moe_models(config) -> dict[str, list[str]]:
    """The labels of the models with routed experts, by engine."""
    try:
        found = models(config)
    except RpcError:
        return {}
    return by_engine([label for label, m in found.items() if "experts" in m.source.facts(m.name)], found)
