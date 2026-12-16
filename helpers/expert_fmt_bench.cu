// expert_fmt_bench.cu - what one decode token's routed experts cost on this GPU, per GGUF weight format, through
// PolyStrata's own decode kernel (strata::kernels::native_mmvq_ids, called the way strata-poly's Engine::moe_card
// calls it for experts held in VRAM: gate and up as one call of 2*FF rows, then down).
//
// Built and run by vram_orchestrator/bench_formats.py (Performance -> Benchmarks); it can also be run by hand:
//
//     expert_fmt_bench [--hidden 2048] [--ff 512] [--experts 8] [--formats IQ4_XS,Q4_K,...]
//                      [--pool 0] [--vram-frac 0.6] [--rounds 15]
//
// Weights are random N(0, 0.02) rows quantized by ggml (uniform importance matrix).  16 distinct experts are copied
// into a pool of --pool slots per format (0 = as many as fit in --vram-frac of the free VRAM, at most 256), so the
// weights are read from VRAM, not from the L2 cache; every timed call routes to a fresh random set of --experts
// experts.  Each phase runs as a CUDA graph of 64 calls; formats are interleaved over --rounds rounds and the median
// is reported, so clock drift affects every format alike.
//
// Before timing, every format's output is compared with a float64 product of ggml's dequantized weights; the
// remaining difference is the q8_1 rounding of the activations (about 0.5-1.5%).  Over 5% is reported as MISMATCH.
//
// Output, one record per line (parsed by bench_formats.py):
//     INFO,<key>,<value>                 device and settings
//     WARN,<text>
//     SKIP,<format>,<reason>             a format this engine build or shape cannot run
//     CHECK,<format>,<bpw>,<err gate/up>,<err down>,<ok 0|1>
//     CSV,<format>,...                   timings in microseconds (header line: CSV,format,...)
#include "strata/kernels/native_mmvq.hpp"
#include "ggml.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace K = strata::kernels;

#define CK(x)                                                                                                       \
    do {                                                                                                            \
        cudaError_t e_ = (x);                                                                                       \
        if (e_ != cudaSuccess) {                                                                                    \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_));                 \
            std::exit(1);                                                                                           \
        }                                                                                                           \
    } while (0)

namespace {

constexpr int kUniq = 16;        // distinct experts quantized per format (quantizing is the slow part)
constexpr int kCalls = 64;       // calls per CUDA graph, each with its own routing
constexpr int kReplays = 5;      // graph replays per timed sample
constexpr int kMaxPool = 256;
constexpr int kTokens[2] = {1, 4};   // a plain decode step, and an MTP verify window of 4 tokens
constexpr double kMaxErr = 0.05;

struct Fmt {
    int type;
    const char* name;
};
// Every format native_mmvq_ids() has a kernel for, roughly by size.
constexpr Fmt kFmts[] = {
    {19, "IQ1_S"},  {29, "IQ1_M"},  {16, "IQ2_XXS"}, {17, "IQ2_XS"}, {22, "IQ2_S"}, {42, "Q2_0"},  {10, "Q2_K"},
    {18, "IQ3_XXS"}, {21, "IQ3_S"}, {11, "Q3_K"},    {23, "IQ4_XS"}, {20, "IQ4_NL"}, {2, "Q4_0"},  {12, "Q4_K"},
    {39, "MXFP4"},  {40, "NVFP4"},  {6, "Q5_0"},     {7, "Q5_1"},    {13, "Q5_K"},   {14, "Q6_K"}, {8, "Q8_0"},
};

// Phases timed per token count: gate only (one FF-row matrix = the "gate or up" column), gate+up as the engine
// launches it, down, and gate+up followed by down (the expert step).
enum Phase { kGate, kGateUp, kDown, kStep, kPhases };

struct Options {
    int hidden = 2048, ff = 512, experts = 8, pool = 0, rounds = 15;
    double vram_frac = 0.6;
    std::string formats;   // empty = all
};

[[noreturn]] void usage(const char* msg) {
    std::fprintf(stderr, "expert_fmt_bench: %s\nusage: expert_fmt_bench [--hidden N] [--ff N] [--experts N] "
                         "[--formats A,B] [--pool N] [--vram-frac F] [--rounds N]\n", msg);
    std::exit(2);
}

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (i + 1 >= argc) usage(("missing value for " + a).c_str());
        const char* v = argv[++i];
        if (a == "--hidden") o.hidden = std::atoi(v);
        else if (a == "--ff") o.ff = std::atoi(v);
        else if (a == "--experts") o.experts = std::atoi(v);
        else if (a == "--pool") o.pool = std::atoi(v);
        else if (a == "--rounds") o.rounds = std::atoi(v);
        else if (a == "--vram-frac") o.vram_frac = std::atof(v);
        else if (a == "--formats") o.formats = v;
        else usage(("unknown option " + a).c_str());
    }
    if (o.hidden <= 0 || o.ff <= 0 || o.experts < 1 || o.experts > 16 || o.rounds < 1 || o.pool < 0)
        usage("bad value (hidden/ff > 0, experts 1..16, rounds >= 1, pool >= 0)");
    return o;
}

bool wanted(const Options& o, const char* name) {
    return o.formats.empty() || ("," + o.formats + ",").find(std::string(",") + name + ",") != std::string::npos;
}

void quantize_rows(ggml_type t, const float* src, uint8_t* dst, int64_t nrows, int64_t n_per_row, const float* imat) {
    const size_t rb = ggml_row_size(t, n_per_row);
    const int nth = (int) std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::thread> th;
    for (int i = 0; i < nth; ++i)
        th.emplace_back([&, i] {
            const int64_t r0 = nrows * i / nth, r1 = nrows * (i + 1) / nth;
            if (r1 > r0) ggml_quantize_chunk(t, src + r0 * n_per_row, dst + r0 * rb, 0, r1 - r0, n_per_row, imat);
        });
    for (auto& x : th) x.join();
}

// One format's expert blob, laid out as strata-poly keeps a cached expert: [gate rows | up rows | down rows].
struct Layout {
    size_t gu_row = 0, d_row = 0, gu_bytes = 0, gu2 = 0, d_bytes = 0, slot = 0;
    double bpw = 0;
};

// Empty string = supported; otherwise why not.
std::string layout_of(const Fmt& f, const Options& o, Layout& L) {
    const auto t = (ggml_type) f.type;
    if (!K::native_mmvq_ids_supported(f.type)) return "no native_mmvq_ids kernel in this engine build";
    if (f.type >= GGML_TYPE_COUNT || ggml_get_type_traits(t)->blck_size == 0) return "unknown to this ggml";
    const int64_t blk = ggml_blck_size(t);
    if (o.hidden % blk || o.ff % blk) return "block size " + std::to_string(blk) + " does not divide hidden/ff";
    L.gu_row = ggml_row_size(t, o.hidden);
    L.d_row = ggml_row_size(t, o.ff);
    if (L.gu_row * o.ff != K::native_mmvq_weight_bytes(f.type, o.hidden, o.ff))
        return "ggml and the engine disagree on the block size";
    L.gu_bytes = L.gu_row * o.ff;
    L.gu2 = 2 * L.gu_bytes;
    L.d_bytes = L.d_row * o.hidden;
    L.slot = (L.gu2 + L.d_bytes + 255) / 256 * 256;
    L.bpw = 8.0 * (L.gu2 + L.d_bytes) / (3.0 * o.hidden * o.ff);
    return {};
}

struct Bench {
    Fmt f;
    Layout L;
    void** d_table = nullptr;
    cudaGraphExec_t graph[2][kPhases] = {};
    std::vector<double> us[2][kPhases];
};

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const Options o = parse(argc, argv);
    const int H = o.hidden, FF = o.ff, NU = o.experts;

    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    std::printf("INFO,device,%s\nINFO,compute_capability,%d.%d\nINFO,sms,%d\nINFO,l2_kib,%d\nINFO,vram_mib,%zu\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount, prop.l2CacheSize / 1024,
                prop.totalGlobalMem >> 20);
    std::printf("INFO,hidden,%d\nINFO,ff,%d\nINFO,experts,%d\n", H, FF, NU);

    // ---- the formats to run, and a pool size that fits them all at once (they are interleaved while timed)
    std::vector<Bench> benches;
    size_t slot_sum = 0, slot_min = SIZE_MAX;
    for (const Fmt& f : kFmts) {
        if (!wanted(o, f.name)) continue;
        Bench b;
        b.f = f;
        const std::string why = layout_of(f, o, b.L);
        if (!why.empty()) {
            std::printf("SKIP,%s,%s\n", f.name, why.c_str());
            continue;
        }
        slot_sum += b.L.slot;
        slot_min = std::min(slot_min, b.L.gu_bytes);
        benches.push_back(b);
    }
    if (benches.empty()) usage("no format to run");
    size_t free_b = 0, total_b = 0;
    CK(cudaMemGetInfo(&free_b, &total_b));
    int pool = o.pool;
    if (pool == 0) pool = (int) std::min<size_t>(kMaxPool, (size_t) (o.vram_frac * (double) free_b) / slot_sum);
    if (pool < 4 * NU) {
        std::fprintf(stderr, "expert_fmt_bench: only %d experts per format fit in %.0f%% of the free VRAM (%zu MiB); "
                             "need %d.  Close other GPU programs, raise --vram-frac or run fewer --formats.\n",
                     pool, 100 * o.vram_frac, free_b >> 20, 4 * NU);
        return 3;
    }
    std::printf("INFO,pool_experts,%d\nINFO,pool_mib,%zu\n", pool, (size_t) pool * slot_sum >> 20);
    // a call's gate matrices come from a pool this many times the L2; below ~8x some reads would hit the cache
    const double l2_ratio = (double) pool * slot_min / prop.l2CacheSize;
    if (l2_ratio < 8)
        std::printf("WARN,the smallest format's gate matrices are only %.1fx the L2 cache; its times may be optimistic\n",
                    l2_ratio);

    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.f, 1.f);
    const int max_rows = 4 * NU;

    // ---- activations: 4 tokens of H (gate/up input), max_rows rows of FF (down input), as q8_1
    std::vector<float> hx((size_t) 4 * H), hh((size_t) max_rows * FF);
    for (auto& v : hx) v = nd(rng);
    for (auto& v : hh) v = nd(rng);
    float *dx, *dh, *dy;
    void *dxq, *dhq, *dgrp;
    CK(cudaMalloc(&dx, hx.size() * 4));
    CK(cudaMalloc(&dh, hh.size() * 4));
    CK(cudaMalloc(&dy, (size_t) max_rows * std::max(2 * FF, H) * 4));
    CK(cudaMalloc(&dxq, K::native_q8_1_bytes(H, 4)));
    CK(cudaMalloc(&dhq, K::native_q8_1_bytes(FF * max_rows, 1)));
    CK(cudaMalloc(&dgrp, K::kMmvqIdsGroupBytes));
    CK(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dh, hh.data(), hh.size() * 4, cudaMemcpyHostToDevice));
    K::native_quantize_q8_1(dx, dxq, H, 4, st);
    K::native_quantize_q8_1(dh, dhq, FF * max_rows, 1, st);   // rows back to back, as the engine quantizes them

    // ---- routings: kCalls calls x tokens x NU distinct experts per token
    std::vector<int32_t> hid[2];
    int32_t* did[2];
    for (int ti = 0; ti < 2; ++ti) {
        std::vector<int32_t> p(pool);
        for (int c = 0; c < kCalls; ++c)
            for (int t = 0; t < kTokens[ti]; ++t) {
                for (int i = 0; i < pool; ++i) p[i] = i;
                std::shuffle(p.begin(), p.end(), rng);
                hid[ti].insert(hid[ti].end(), p.begin(), p.begin() + NU);
            }
        CK(cudaMalloc((void**) &did[ti], hid[ti].size() * 4));
        CK(cudaMemcpy(did[ti], hid[ti].data(), hid[ti].size() * 4, cudaMemcpyHostToDevice));
    }

    // ---- source weights: kUniq experts of gate+up (2*FF rows of H) and down (H rows of FF)
    std::vector<float> wgu((size_t) kUniq * 2 * FF * H), wd((size_t) kUniq * H * FF);
    for (auto& v : wgu) v = nd(rng) * 0.02f;
    for (auto& v : wd) v = nd(rng) * 0.02f;
    const std::vector<float> ones_h(H, 1.f), ones_f(FF, 1.f);
    const size_t xr = K::native_q8_1_bytes(H), hr = K::native_q8_1_bytes(FF);

    for (Bench& b : benches) {
        const Layout& L = b.L;
        const auto t = (ggml_type) b.f.type;
        std::vector<uint8_t> qgu((size_t) kUniq * L.gu2), qd((size_t) kUniq * L.d_bytes);
        quantize_rows(t, wgu.data(), qgu.data(), (int64_t) kUniq * 2 * FF, H, ones_h.data());
        quantize_rows(t, wd.data(), qd.data(), (int64_t) kUniq * H, FF, ones_f.data());
        std::vector<uint8_t> uniq((size_t) kUniq * L.slot, 0);
        for (int e = 0; e < kUniq; ++e) {
            std::memcpy(uniq.data() + e * L.slot, qgu.data() + (size_t) e * L.gu2, L.gu2);
            std::memcpy(uniq.data() + e * L.slot + L.gu2, qd.data() + (size_t) e * L.d_bytes, L.d_bytes);
        }
        uint8_t* d_pool;
        CK(cudaMalloc((void**) &d_pool, (size_t) pool * L.slot));
        std::vector<void*> table(pool);
        for (int i = 0; i < pool; ++i) {
            table[i] = d_pool + (size_t) i * L.slot;
            CK(cudaMemcpy(table[i], uniq.data() + (size_t) (i % kUniq) * L.slot, L.slot, cudaMemcpyHostToDevice));
        }
        CK(cudaMalloc((void**) &b.d_table, pool * sizeof(void*)));
        CK(cudaMemcpy(b.d_table, table.data(), pool * sizeof(void*), cudaMemcpyHostToDevice));
        const auto* tab = (const void* const*) b.d_table;

        // ---- check: the first one-token call against ggml's dequantized weights, in float64
        double err_gu, err_d;
        {
            const K::MmvqIds gu{tab, did[0], 0, dxq, xr, NU, dy, (size_t) 2 * FF};
            K::native_mmvq_ids(b.f.type, gu, NU, H, 2 * FF, st);
            std::vector<float> ygu((size_t) NU * 2 * FF), yd((size_t) NU * H);
            CK(cudaMemcpyAsync(ygu.data(), dy, ygu.size() * 4, cudaMemcpyDeviceToHost, st));
            const K::MmvqIds dn{tab, did[0], L.gu2, dhq, hr, 1, dy, (size_t) H};
            K::native_mmvq_ids(b.f.type, dn, NU, FF, H, st);
            CK(cudaMemcpyAsync(yd.data(), dy, yd.size() * 4, cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            const auto* tr = ggml_get_type_traits(t);
            std::vector<float> row(std::max(H, FF));
            double n_gu = 0, s_gu = 0, n_d = 0, s_d = 0;
            for (int j = 0; j < NU; ++j) {
                const int u = hid[0][j] % kUniq;
                for (int r = 0; r < 2 * FF; ++r) {
                    tr->to_float(qgu.data() + (size_t) u * L.gu2 + (size_t) r * L.gu_row, row.data(), H);
                    double s = 0;
                    for (int k = 0; k < H; ++k) s += (double) row[k] * hx[k];
                    const double d = ygu[(size_t) j * 2 * FF + r] - s;
                    n_gu += d * d;
                    s_gu += s * s;
                }
                for (int r = 0; r < H; ++r) {
                    tr->to_float(qd.data() + (size_t) u * L.d_bytes + (size_t) r * L.d_row, row.data(), FF);
                    double s = 0;
                    for (int k = 0; k < FF; ++k) s += (double) row[k] * hh[(size_t) j * FF + k];
                    const double d = yd[(size_t) j * H + r] - s;
                    n_d += d * d;
                    s_d += s * s;
                }
            }
            err_gu = std::sqrt(n_gu / s_gu);
            err_d = std::sqrt(n_d / s_d);
        }
        const bool ok = err_gu < kMaxErr && err_d < kMaxErr;
        std::printf("CHECK,%s,%.4f,%.5f,%.5f,%d\n", b.f.name, L.bpw, err_gu, err_d, (int) ok);

        // ---- one CUDA graph per (token count, phase); with several tokens the engine dedups the picks first
        for (int ti = 0; ti < 2; ++ti) {
            const int rows = kTokens[ti] * NU;
            void* grp = kTokens[ti] > 1 && rows <= 64 ? dgrp : nullptr;
            for (int ph = 0; ph < kPhases; ++ph) {
                cudaGraph_t gr;
                CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
                for (int c = 0; c < kCalls; ++c) {
                    const int32_t* ids = did[ti] + (size_t) c * rows;
                    if (grp) K::native_mmvq_ids_group(ids, rows, grp, st);
                    if (ph != kDown) {
                        const K::MmvqIds gu{tab, ids, 0, dxq, xr, NU, dy, (size_t) 2 * FF, false, grp, grp != nullptr};
                        K::native_mmvq_ids(b.f.type, gu, rows, H, ph == kGate ? FF : 2 * FF, st);
                    }
                    if (ph == kDown || ph == kStep) {
                        const K::MmvqIds dn{tab, ids, L.gu2, dhq, hr, 1, dy, (size_t) H, false, grp, grp != nullptr};
                        K::native_mmvq_ids(b.f.type, dn, rows, FF, H, st);
                    }
                }
                CK(cudaStreamEndCapture(st, &gr));
                CK(cudaGraphInstantiate(&b.graph[ti][ph], gr, 0));
                CK(cudaGraphDestroy(gr));
            }
        }
    }

    // ---- timing: warm the clocks up, then every (format, tokens, phase) once per round
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    // at least 2 s of work, however few formats run: the card's clocks take a moment to come up
    for (auto t0 = std::chrono::steady_clock::now(); std::chrono::steady_clock::now() - t0 < std::chrono::seconds(2);) {
        for (auto& b : benches) CK(cudaGraphLaunch(b.graph[0][kStep], st));
        CK(cudaStreamSynchronize(st));
    }
    for (int round = 0; round < o.rounds; ++round)
        for (auto& b : benches)
            for (int ti = 0; ti < 2; ++ti)
                for (int ph = 0; ph < kPhases; ++ph) {
                    CK(cudaGraphLaunch(b.graph[ti][ph], st));   // untimed
                    CK(cudaEventRecord(e0, st));
                    for (int r = 0; r < kReplays; ++r) CK(cudaGraphLaunch(b.graph[ti][ph], st));
                    CK(cudaEventRecord(e1, st));
                    CK(cudaEventSynchronize(e1));
                    float ms;
                    CK(cudaEventElapsedTime(&ms, e0, e1));
                    b.us[ti][ph].push_back(1e3 * ms / (kReplays * kCalls));
                }

    std::printf("CSV,format,bpw,mib_per_expert,gate_us,gateup_us,down_us,step_us,gate4_us,gateup4_us,down4_us,step4_us\n");
    for (auto& b : benches) {
        std::printf("CSV,%s,%.4f,%.4f", b.f.name, b.L.bpw, (b.L.gu2 + b.L.d_bytes) / 1048576.0);
        for (int ti = 0; ti < 2; ++ti)
            for (int ph = 0; ph < kPhases; ++ph) std::printf(",%.3f", median(b.us[ti][ph]));
        std::printf("\n");
    }
    return 0;
}
