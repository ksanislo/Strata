// src/kernels/q8_rows_bench.cpp - STRATA_Q8_ROWS_SM75: bit-for-bit parity against the default Q8_0 kernels, then a
// per-shape timing sweep of every variant against the live path (STRATA_SM75_Q8G) and a selection of the class tables.
//
//     build/q8_rows_bench --parity                          synthetic edge shapes, every variant, 1-8 columns, + pairs
//     build/q8_rows_bench --sweep --gguf a.gguf[,b...]      the model's dense Q8_0 matrices; prints SELECT lines
//         [--cols 1,..,8] [--bw 320] [--ms 20] [--margin 0.98]
//
// Sweep arms per (shape, columns): A = default kernels (both switches off), G = live (STRATA_SM75_Q8G=1, rows 2), and
// each variant character with G still on (as in the config); forward then reverse order, enough copies to miss L2.
// Selection (fixed before the card run): per n_out class and column count, the variant with the least call-weighted time
// over the class's shapes (weights = calls per decode window, below) is taken if it is <= margin x G's; else '0'.
// Every timed variant is also compared bit for bit with A; any difference fails the run (exit 1).
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace K = strata::kernels;

namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
std::vector<int> ints(const std::string& s) {
    std::vector<int> v;
    std::stringstream ss(s);
    std::string t;
    while (std::getline(ss, t, ',')) v.push_back(std::atoi(t.c_str()));
    return v;
}
const char* VARIANTS = "ijkloqprabcsu";   // rows inner R 1 2 4 8, outer R 1 4 2 8 (any order), split R 1 2 4, R 16 s / u
bool inexact(char v) { return v == 'u'; }   // 'u': one accumulator set, a different summation order (reference only)
std::string fill8(char c) { return std::string(8, c); }

// calls per decode window (QFN: 36 GDN + 12 QSA layers; hc matrices run in fused_gr, not here)
int calls_per_window(int n_in, int n_out) {
    static const std::map<std::pair<int, int>, int> w = {
        {{2560, 10240}, 36}, {{2560, 6144}, 36}, {{6144, 2560}, 48}, {{2560, 12288}, 12}, {{2560, 512}, 24},
        {{2560, 640}, 96},   {{640, 2560}, 48},  {{2560, 48}, 72},   {{2560, 2560}, 1},   {{2560, 248320}, 1},
    };
    const auto it = w.find({n_in, n_out});
    return it == w.end() ? 0 : it->second;
}
int n_out_class(int n_out) { return n_out < 2048 ? 0 : n_out >= 65536 ? 2 : 1; }

void random_q8_0(std::vector<uint8_t>& host, size_t bytes, std::mt19937& rng) {
    host.resize(bytes);
    std::uniform_real_distribution<float> sc(1e-3f, 0.1f);
    for (size_t b = 0; b < bytes; b += 34) {
        const __half_raw h = __half_raw(__float2half(rng() & 1 ? sc(rng) : -sc(rng)));
        std::memcpy(&host[b], &h, 2);
        for (int k = 0; k < 32; ++k) host[b + 2 + k] = (uint8_t) (rng() & 0xff);
    }
}

struct Dev {
    void* xq = nullptr;
    float *x = nullptr, *y = nullptr, *y2 = nullptr, *z = nullptr, *z2 = nullptr;
    cudaStream_t st{};
    Dev(int n_in, int n_out, int maxc, std::mt19937& rng) {
        std::vector<float> xh((size_t) n_in * maxc);
        for (auto& v : xh) v = std::normal_distribution<float>(0.f, 1.f)(rng);
        ck(cudaMalloc(&x, xh.size() * 4), "x");
        ck(cudaMemcpy(x, xh.data(), xh.size() * 4, cudaMemcpyHostToDevice), "x copy");
        ck(cudaMalloc(&xq, K::native_q8_1_bytes(n_in, maxc)), "xq");
        for (float** p : {&y, &y2, &z, &z2}) ck(cudaMalloc(p, (size_t) n_out * maxc * 4), "y");
        ck(cudaStreamCreate(&st), "stream");
    }
    ~Dev() {
        cudaFree(x); cudaFree(xq); cudaFree(y); cudaFree(y2); cudaFree(z); cudaFree(z2);
        cudaStreamDestroy(st);
    }
};

size_t count_diff(const float* a, const float* b, size_t n) {
    std::vector<uint32_t> ha(n), hb(n);
    ck(cudaMemcpy(ha.data(), a, n * 4, cudaMemcpyDeviceToHost), "read a");
    ck(cudaMemcpy(hb.data(), b, n * 4, cudaMemcpyDeviceToHost), "read b");
    size_t d = 0;
    for (size_t i = 0; i < n; ++i) d += ha[i] != hb[i];
    return d;
}

// ---- parity: every variant against the default kernels (both switches off), synthetic shapes incl. odd ones
int parity() {
    struct S { int n_in, n_out; };
    const S shapes[] = {{2560, 10240}, {2560, 6144}, {6144, 2560}, {2560, 12288}, {2560, 512}, {2560, 640}, {640, 2560},
                        {2560, 48},    {320, 10240}, {10240, 320}, {10240, 4},   {2560, 1001}, {96, 777},  {32, 3000},
                        {6144, 77},    {2592, 2049}, {2560, 248320}};
    std::mt19937 rng(11);
    int bad = 0, cases = 0, untaken = 0;
    for (const S& s : shapes) {
        const size_t bytes = (size_t) s.n_out * (s.n_in / 32) * 34;
        std::vector<uint8_t> host, host2;
        random_q8_0(host, bytes, rng);
        random_q8_0(host2, bytes, rng);
        void *w = nullptr, *w2 = nullptr;
        ck(cudaMalloc(&w, bytes), "w");
        ck(cudaMalloc(&w2, bytes), "w2");
        ck(cudaMemcpy(w, host.data(), bytes, cudaMemcpyHostToDevice), "w copy");
        ck(cudaMemcpy(w2, host2.data(), bytes, cudaMemcpyHostToDevice), "w2 copy");
        Dev d(s.n_in, s.n_out, 8, rng);
        for (int c = 1; c <= 8; ++c) {
            K::native_quantize_q8_1(d.x, d.xq, s.n_in, c, d.st);
            const size_t n = (size_t) s.n_out * c;
            K::native_q8_0_turing_tune(0, 0, -1);
            K::native_q8_0_rows_tune(0, nullptr, nullptr, nullptr);
            K::native_mmvq(8, w, d.xq, d.y, s.n_in, s.n_out, c, d.st);
            K::native_mmvq(8, w2, d.xq, d.z, s.n_in, s.n_out, c, d.st);
            std::string line;
            for (const char* v = VARIANTS; *v; ++v) {
                const std::string t = fill8(*v);
                K::native_q8_0_rows_tune(1, t.c_str(), t.c_str(), t.c_str());
                const bool took = K::native_q8_0_rows_variant(s.n_in, s.n_out, c) != '0';
                cudaMemsetAsync(d.y2, 0xff, n * 4, d.st);
                K::native_mmvq(8, w, d.xq, d.y2, s.n_in, s.n_out, c, d.st);
                ck(cudaStreamSynchronize(d.st), "run");
                size_t diff = count_diff(d.y, d.y2, n);
                // the pair (gate and up of one input): split variants run both in one launch
                cudaMemsetAsync(d.y2, 0xff, n * 4, d.st);
                cudaMemsetAsync(d.z2, 0xff, n * 4, d.st);
                if (!K::native_mmvq_pair(8, w, w2, d.xq, d.y2, d.z2, s.n_in, s.n_out, c, d.st)) {
                    K::native_mmvq(8, w, d.xq, d.y2, s.n_in, s.n_out, c, d.st);
                    K::native_mmvq(8, w2, d.xq, d.z2, s.n_in, s.n_out, c, d.st);
                }
                ck(cudaStreamSynchronize(d.st), "pair");
                diff += count_diff(d.y, d.y2, n) + count_diff(d.z, d.z2, n);
                ++cases;
                untaken += !took;
                bad += diff != 0 && !inexact(*v);
                line += diff ? std::string(" ") + *v + ":DIFF(" + std::to_string(diff) + ")" : std::string(" ") + *v + (took ? ":ok" : ":-");
            }
            std::printf("%6d x %-7d %d col%s%s\n", s.n_in, s.n_out, c, c == 1 ? " " : "s", line.c_str());
        }
        cudaFree(w);
        cudaFree(w2);
    }
    K::native_q8_0_rows_tune(-1, nullptr, nullptr, nullptr);
    K::native_q8_0_turing_tune(-1, 0, -1);
    std::printf("q8_rows_bench parity: %d cases (%d not taken: '-'), %d differ -> %s\n", cases, untaken, bad,
                bad ? "FAIL" : "PASS (bitwise)");
    return bad ? 1 : 0;
}

// ---- sweep: the model's matrices, A / G / variants, then the selection
int sweep(const std::string& ggufs, std::vector<int> cols, double bw, double ms_target, double margin) {
    struct Mat { std::string what; int n_in, n_out; std::vector<std::vector<uint8_t>> copies; };
    std::map<std::pair<int, int>, Mat> by;
    std::vector<std::unique_ptr<strata::GgufFile>> files;
    std::stringstream ss(ggufs);
    std::string path;
    while (std::getline(ss, path, ',')) {
        files.push_back(std::make_unique<strata::GgufFile>(path));
        for (const auto& t : files.back()->tensors()) {
            if (t.type != 8 || t.shape.size() != 2) continue;
            const int n_in = (int) t.shape[0], n_out = (int) t.shape[1];
            const bool hc = t.name.find("hc_") != std::string::npos && n_out >= 64;
            if (calls_per_window(n_in, n_out) == 0 && !hc) continue;   // never the embeddings' huge tables
            Mat& m = by[{n_in, n_out}];
            const size_t bytes = (size_t) n_out * (n_in / 32) * 34;
            if (m.copies.empty()) { m.what = t.name; m.n_in = n_in; m.n_out = n_out; }
            if (m.copies.size() >= 16 || (!m.copies.empty() && bytes * (m.copies.size() + 1) > ((size_t) 512 << 20))) continue;
            const uint8_t* src = files.back()->tensor_data(t);
            m.copies.emplace_back(src, src + bytes);
        }
    }
    std::mt19937 rng(7);
    int bad = 0;
    // t[shape][cols][arm]: arm 0 = A, 1 = G, 2.. = VARIANTS
    const int NV = (int) std::strlen(VARIANTS);
    std::map<std::pair<int, int>, std::map<int, std::vector<double>>> t;
    std::printf("q8_rows_bench sweep: arms A = default, G = live STRATA_SM75_Q8G, then %s (us per call, %% of %.0f GB/s)\n",
                VARIANTS, bw);
    for (auto& kv : by) {
        const Mat& s = kv.second;
        const size_t bytes = (size_t) s.n_out * (s.n_in / 32) * 34;
        const int copies = (int) std::max<size_t>(s.copies.size(), std::min<size_t>(16, ((size_t) 512 << 20) / bytes));
        std::vector<void*> w(copies);
        for (int i = 0; i < copies; ++i) {
            ck(cudaMalloc(&w[i], bytes), "malloc w");
            ck(cudaMemcpy(w[i], s.copies[i % s.copies.size()].data(), bytes, cudaMemcpyHostToDevice), "copy w");
        }
        Dev d(s.n_in, s.n_out, 8, rng);
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        auto set_arm = [&](int arm) {
            K::native_q8_0_turing_tune(arm == 0 ? 0 : 1, 0, -1);
            if (arm < 2) { K::native_q8_0_rows_tune(0, nullptr, nullptr, nullptr); return; }
            const std::string v = fill8(VARIANTS[arm - 2]);
            K::native_q8_0_rows_tune(1, v.c_str(), v.c_str(), v.c_str());
        };
        auto time = [&](int c, int iters) {
            for (int i = 0; i < 3; ++i) K::native_mmvq(8, w[i % copies], d.xq, d.y2, s.n_in, s.n_out, c, d.st);
            cudaEventRecord(e0, d.st);
            for (int i = 0; i < iters; ++i) K::native_mmvq(8, w[i % copies], d.xq, d.y2, s.n_in, s.n_out, c, d.st);
            cudaEventRecord(e1, d.st);
            ck(cudaEventSynchronize(e1), "sync");
            float ms = 0;
            cudaEventElapsedTime(&ms, e0, e1);
            return 1000.0 * ms / iters;
        };
        const int wgt = calls_per_window(s.n_in, s.n_out);
        std::printf("\n%s (%d->%d): %.2f MB, %d copies, %d calls a window\n", s.what.c_str(), s.n_in, s.n_out, bytes / 1e6,
                    copies, wgt);
        for (int c : cols) {
            K::native_quantize_q8_1(d.x, d.xq, s.n_in, c, d.st);
            const size_t n = (size_t) s.n_out * c;
            set_arm(0);
            K::native_mmvq(8, w[0], d.xq, d.y, s.n_in, s.n_out, c, d.st);
            const double est = time(c, 3);
            const int iters = (int) std::max(5.0, std::min(400.0, ms_target * 1000.0 / std::max(est, 1.0)));
            std::vector<double> tt(2 + NV, 0.0);
            std::vector<int> order;
            for (int a = 0; a < 2 + NV; ++a) order.push_back(a);
            for (int pass = 0; pass < 2; ++pass) {
                for (int a : order) { set_arm(a); tt[a] += time(c, iters) / 2; }
                std::reverse(order.begin(), order.end());
            }
            std::string row;
            char buf[96];
            for (int a = 0; a < 2 + NV; ++a) {
                set_arm(a);
                const bool took = a >= 2 && K::native_q8_0_rows_variant(s.n_in, s.n_out, c) != '0';
                size_t diff = 0;
                if (a >= 1) {
                    cudaMemsetAsync(d.y2, 0xff, n * 4, d.st);
                    K::native_mmvq(8, w[0], d.xq, d.y2, s.n_in, s.n_out, c, d.st);
                    ck(cudaStreamSynchronize(d.st), "check");
                    diff = count_diff(d.y, d.y2, n);
                    bad += diff != 0 && !(a >= 2 && inexact(VARIANTS[a - 2]));
                }
                const char name = a == 0 ? 'A' : a == 1 ? 'G' : VARIANTS[a - 2];
                std::snprintf(buf, sizeof buf, " %c %.1f%s%s", name, tt[a], a >= 2 && !took ? "-" : "", diff ? "!DIFF" : "");
                row += buf;
                std::printf("RES %d %d %d %c %.3f %d\n", s.n_in, s.n_out, c, name, tt[a], diff ? 1 : 0);
            }
            const int best = int(std::min_element(tt.begin() + 2, tt.end()) - tt.begin());
            std::printf("  %d col%s:%s | best %c %.1f us = %.0f%% bw, vs G %.3f, vs A %.3f\n", c, c == 1 ? " " : "s",
                        row.c_str(), VARIANTS[best - 2], tt[best], 100.0 * bytes / (tt[best] * 1e3) / bw, tt[best] / tt[1],
                        tt[best] / tt[0]);
            t[{s.n_in, s.n_out}][c] = tt;
        }
        for (auto p : w) cudaFree(p);
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
    }
    K::native_q8_0_rows_tune(-1, nullptr, nullptr, nullptr);
    K::native_q8_0_turing_tune(-1, 0, -1);

    // selection: per class and column count, the least call-weighted time over the class's shapes
    std::string tab[3] = {"00000000", "00000000", "00000000"};
    double win_live = 0, win_new = 0;   // us a window per column count, summed over the column counts swept
    for (int cls = 0; cls < 3; ++cls)
        for (int c : cols) {
            std::vector<double> sum(2 + NV, 0.0);
            bool any = false;
            for (auto& kv : t) {
                const int wgt = calls_per_window(kv.first.first, kv.first.second);
                if (wgt == 0 || n_out_class(kv.first.second) != cls || !kv.second.count(c)) continue;
                any = true;
                for (int a = 0; a < 2 + NV; ++a) sum[a] += wgt * kv.second[c][a];
            }
            if (!any) continue;
            int best = 2;
            for (int a = 2; a < 2 + NV; ++a)
                if (!inexact(VARIANTS[a - 2]) && (inexact(VARIANTS[best - 2]) || sum[a] < sum[best])) best = a;
            const int iu = int(std::strchr(VARIANTS, 'u') - VARIANTS) + 2;
            std::printf("class %d %d cols: inexact u %.1f us/window (%.3f of live)\n", cls, c, sum[iu], sum[iu] / sum[1]);
            const bool take = sum[best] <= margin * sum[1];
            if (take) tab[cls][std::size_t(c - 1)] = VARIANTS[best - 2];
            win_live += sum[1];
            win_new += take ? sum[best] : sum[1];
            std::printf("class %s %d col%s: live %.1f us/window, best %c %.1f (%.3f) -> %c\n",
                        cls == 0 ? "small" : cls == 1 ? "mid  " : "head ", c, c == 1 ? " " : "s", sum[1], VARIANTS[best - 2],
                        sum[best], sum[best] / sum[1], take ? VARIANTS[best - 2] : '0');
        }
    std::printf("dense Q8_0 per window, summed over the swept column counts: live %.0f us, selected %.0f us (%.3f)\n",
                win_live, win_new, win_new / std::max(win_live, 1.0));
    std::printf("SELECT STRATA_Q8_ROWS_SM75_SMALL=%s\nSELECT STRATA_Q8_ROWS_SM75_MID=%s\nSELECT STRATA_Q8_ROWS_SM75_HEAD=%s\n",
                tab[0].c_str(), tab[1].c_str(), tab[2].c_str());
    std::printf("q8_rows_bench sweep: %d variant/shape/column case(s) differ from A -> %s\n", bad, bad ? "FAIL" : "PASS (bitwise)");
    return bad ? 1 : 0;
}
}  // namespace

int main(int argc, char** argv) {
    std::vector<int> cols = {1, 2, 3, 4, 5, 6, 7, 8};
    double bw = 320, ms = 20, margin = 0.98;
    bool do_parity = false, do_sweep = false;
    std::string ggufs;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--cols" && i + 1 < argc) cols = ints(argv[++i]);
        else if (a == "--bw" && i + 1 < argc) bw = std::atof(argv[++i]);
        else if (a == "--ms" && i + 1 < argc) ms = std::atof(argv[++i]);
        else if (a == "--margin" && i + 1 < argc) margin = std::atof(argv[++i]);
        else if (a == "--gguf" && i + 1 < argc) ggufs = argv[++i];
        else if (a == "--parity") do_parity = true;
        else if (a == "--sweep") do_sweep = true;
    }
    cudaDeviceProp prop;
    ck(cudaGetDeviceProperties(&prop, 0), "props");
    std::printf("q8_rows_bench: %s (cc %d.%d)\n", prop.name, prop.major, prop.minor);
    int rc = 0;
    if (do_parity) rc |= parity();
    if (do_sweep) {
        if (ggufs.empty()) { std::fprintf(stderr, "--sweep needs --gguf\n"); return 2; }
        rc |= sweep(ggufs, cols, bw, ms, margin);
    }
    if (!do_parity && !do_sweep) { std::fprintf(stderr, "use --parity and/or --sweep --gguf ...\n"); return 2; }
    return rc;
}
