// q8_rows_sm75.cuh - included by native_mmvq.cu (inside its anonymous namespace, after STRATA_SM75_Q8G).
//
// STRATA_Q8_ROWS_SM75=1 (Turing, opt-in): the dense Q8_0 decode GEMVs (1-8 columns) on the GGUF layout, no extra VRAM.
// Exactness: the default kernels give each output row 128 thread partials (thread t = 32 w + l adds blocks t / 4 + 32 i in
// order), then warp 0 adds warps 1, 2, 3 in that order and runs the XOR tree. Here lane l's chunk m (blocks 8 m .. 8 m + 7)
// is thread 32 (m % 4) + l's pass m / 4 ("virtual warp" v = m % 4); each virtual warp's sum keeps its order, the four are
// added v = 0, 1, 2, 3 and the same tree follows: every output is bitwise the default kernel's (ncols = 1 included).
// Two layouts:
//   rows  - a warp does all four virtual warps of R rows; activations staged in shared memory once per workgroup;
//           persistent grid. Order "inner" walks the row front to back (4 accumulator sets), "outer" one virtual warp
//           at a time (2 sets: running sum + current), which leaves registers for more rows or columns.
//   split - four warps share R rows, warp v doing virtual warp v (as the default kernel), partials through shared memory;
//           for the small matrices (n_out < 2048), where the rows layout has too few warps to fill 40 SMs.
// Per call the variant comes from three 8-character tables (one character per column count 1..8), by n_out class:
//   STRATA_Q8_ROWS_SM75_SMALL (n_out < 2048, default "bbbbbbbb"), _MID (default "04444444"), _HEAD (n_out >= 65536,
//   default "44444444"); '0' = not taken; rows layout with R = 1, 2, 4, 8 rows a warp: '1' '2' '4' '8' (order auto:
//   inner while 4 R ncols <= 64), 'i' 'j' 'k' 'l' (inner), 'o' 'p' 'q' 'r' (outer); split layout 'a' 'b' 'c' (R = 1, 2, 4).
//   8 rows are taken up to 4 columns (4 beyond).
//   's' = rows, R = 16, outer, one chunk in flight (exact; up to 4 columns, 4 beyond).
//   'u' = rows, R = 16, ONE accumulator per output (lane's chunks in natural order, then the tree): NOT bitwise the default
//   kernels (different summation order), bench reference only (the "1 warp, 16 rows" llama.cpp layout).
#if !defined(__HIPCC__)
constexpr int Q8R_WARPS = 8;
constexpr std::size_t Q8R_MAX_SMEM = 64 * 1024;   // Turing's per-workgroup maximum (opt-in above 48 KB)

int g_q8r_force = -1;        // native_q8_0_rows_tune: -1 env, 0 off, 1 on (any CUDA card)
std::string g_q8r_tab[3];    // tune overrides of the class tables (empty: env / default)

int q8r_env_int(const char* name, int dflt) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' ? std::atoi(v) : dflt;
}

bool q8r_valid_tab(const std::string& s) {
    if (s.size() != 8) return false;
    for (char c : s)
        if (std::string("01248ijklopqrabcsu").find(c) == std::string::npos) return false;
    return true;
}

const std::string& q8r_tab(int cls) {   // 0 small, 1 mid, 2 head
    static const std::string env[3] = {
        [] { const char* v = std::getenv("STRATA_Q8_ROWS_SM75_SMALL"); return std::string(v && q8r_valid_tab(v) ? v : "bbbbbbbb"); }(),
        [] { const char* v = std::getenv("STRATA_Q8_ROWS_SM75_MID"); return std::string(v && q8r_valid_tab(v) ? v : "04444444"); }(),
        [] { const char* v = std::getenv("STRATA_Q8_ROWS_SM75_HEAD"); return std::string(v && q8r_valid_tab(v) ? v : "44444444"); }(),
    };
    return q8r_valid_tab(g_q8r_tab[cls]) ? g_q8r_tab[cls] : env[cls];
}

// a table character: layout 0 none, 1 rows, 2 split; rows a warp; order 0 auto, 1 inner, 2 outer, 3 single (inexact)
struct Q8rV { int layout = 0, r = 0, order = 0; };
Q8rV q8r_decode(char c) {
    Q8rV v;
    const std::string rows = "1248ijklopqr", split = "abc";
    if (const auto p = rows.find(c); p != std::string::npos) { v.layout = 1; v.r = 1 << (p % 4); v.order = int(p / 4); }
    else if (const auto q = split.find(c); q != std::string::npos) { v.layout = 2; v.r = 1 << q; }
    else if (c == 's') { v.layout = 1; v.r = 16; v.order = 2; }
    else if (c == 'u') { v.layout = 1; v.r = 16; v.order = 3; }
    return v;
}

bool q8r_on() {
    if (g_q8r_force >= 0) return g_q8r_force > 0;
    static const bool env = [] {
        const bool yes = q8r_env_int("STRATA_Q8_ROWS_SM75", 0) != 0;
        if (yes)
            std::fprintf(stderr, "strata: STRATA_Q8_ROWS_SM75=1: Q8_0 GEMVs of 1-8 columns on the Turing row kernels "
                         "(small %s, mid %s, head %s)\n", q8r_tab(0).c_str(), q8r_tab(1).c_str(), q8r_tab(2).c_str());
        return yes;
    }();
    if (!env) return false;
    static int ok[16] = {};   // per device: 1 a Turing card (or STRATA_EMULATE_CC=75), -1 not
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) { cudaGetLastError(); return false; }
    if (ok[dev] == 0) {
        int major = 0, minor = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        cudaGetLastError();
        ok[dev] = strata::is_sm75(major, minor) ? 1 : -1;
    }
    return ok[dev] > 0;
}

std::size_t q8r_smem(int ncols, int n_in) { return std::size_t(ncols) * (std::size_t(n_in) + std::size_t(n_in / 32) * sizeof(float)); }

// the variant for a call: '0' = not taken
char q8r_variant(int n_in, int n_out, int ncols) {
    if (ncols < 1 || ncols > MAX_NCOLS || (ncols > 1 && !g_multi_exact) || n_in <= 0 || n_in % 32 != 0 || n_out <= 0 ||
        !q8r_on())
        return '0';
    const int cls = n_out < 2048 ? 0 : n_out >= 65536 ? 2 : 1;
    const char c = q8r_tab(cls)[std::size_t(ncols - 1)];
    return q8r_decode(c).layout == 1 && q8r_smem(ncols, n_in) > Q8R_MAX_SMEM ? '0' : c;
}

// STRATA_Q8_ROWS_SM75_CHECK (debug): 1 = also run the default kernel first and count outputs that differ, keeping the
// new ones; 2 = the same, keeping the default's.  native_q8_0_rows_report prints the counts.
int q8r_check_mode() {
    static const int v = q8r_env_int("STRATA_Q8_ROWS_SM75_CHECK", 0);
    return v == 1 || v == 2 ? v : 0;
}
__device__ unsigned long long g_q8r_chk[3];   // calls, outputs, outputs that differ
__device__ unsigned int g_q8r_first[7];        // the first difference: n_in, n_out, ncols, row, column, default bits, new bits

__device__ __forceinline__ void q8r_store(float* out, float v, int check, int n_in, int n_out, int ncols, int row, int col) {
    if (!check) { *out = v; return; }
    const unsigned a = __float_as_uint(*out), b = __float_as_uint(v);
    if (a != b && atomicAdd(&g_q8r_chk[2], 1ull) == 0) {
        const unsigned rec[7] = {unsigned(n_in), unsigned(n_out), unsigned(ncols), unsigned(row), unsigned(col), a, b};
        for (int k = 0; k < 7; ++k) g_q8r_first[k] = rec[k];
    }
    if (check == 1) *out = v;
}

// lane's activation int pair and scale of column j, block kbx: staged (rows layout) or from the q8_1 blocks
template<bool SMEM>
__device__ __forceinline__ void q8r_act(const int* sq, const float* sd, const Q81Block* __restrict__ x, int n_in, int nb,
                                        int j, int kbx, int kqs, int2& u, float& d1) {
    if constexpr (SMEM) {
        u = *reinterpret_cast<const int2*>(sq + std::size_t(j) * (n_in / 4) + 8 * kbx + kqs);
        d1 = sd[j * nb + kbx];
    } else {
        const Q81Block* b = x + std::size_t(j) * nb + kbx;
        const int* q = reinterpret_cast<const int*>(b->qs);
        u.x = q[kqs];
        u.y = q[kqs + 1];
        d1 = __low2float(b->ds);
    }
}

// R rows' weights of one chunk (block kbx clamped into the row; the caller drops the sums of an out-of-row block)
template<int R>
struct Q8rW { int v0[R], v1[R]; float d0[R]; };
template<int R>
__device__ __forceinline__ Q8rW<R> q8r_load(const Q80Block* const (&wr)[R], int kb, int kqs) {
    Q8rW<R> w;
#pragma unroll
    for (int i = 0; i < R; ++i) {
        const Q80Block* b = wr[i] + kb;
        w.v0[i] = load_int_b2(b->qs, kqs);
        w.v1[i] = load_int_b2(b->qs, kqs + 1);
        w.d0[i] = b->d;
    }
    return w;
}

// one chunk's terms, the default kernel's expression (SmallTraits<Q80Block, 8>::apply / small_q8_dot)
template<int NCOLS, int R, bool SMEM>
__device__ __forceinline__ void q8r_apply(const Q8rW<R>& w, const int* sq, const float* sd, const Q81Block* __restrict__ x,
                                          int n_in, int nb, int kbx, int kqs, float (&acc)[R][NCOLS]) {
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
        int2 u;
        float d1;
        q8r_act<SMEM>(sq, sd, x, n_in, nb, j, kbx, kqs, u, d1);
#pragma unroll
        for (int i = 0; i < R; ++i) {
            int sumi = 0;
            sumi = STRATA_DP4A(w.v0[i], u.x, sumi);
            sumi = STRATA_DP4A(w.v1[i], u.y, sumi);
            acc[i][j] += w.d0[i] * d1 * float(sumi);
        }
    }
}

// virtual warp v of R rows, its chunks m = v, v + 4, ... in order, two chunks' weights in flight
template<int NCOLS, int R, bool SMEM>
__device__ __forceinline__ void q8r_virtual_warp(const Q80Block* const (&wr)[R], const int* sq, const float* sd,
                                                 const Q81Block* __restrict__ x, int n_in, int nb, int nm, int v, int lane,
                                                 int kqs, float (&acc)[R][NCOLS]) {
#pragma unroll
    for (int i = 0; i < R; ++i)
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) acc[i][j] = 0.0f;
    for (int m = v; m < nm; m += 8) {
        const int ka = 8 * m + lane / 4, kb = ka + 32;
        const Q8rW<R> wa = q8r_load<R>(wr, min(ka, nb - 1), kqs);
        const Q8rW<R> wb = q8r_load<R>(wr, min(kb, nb - 1), kqs);
        if (ka < nb) q8r_apply<NCOLS, R, SMEM>(wa, sq, sd, x, n_in, nb, ka, kqs, acc);
        if (kb < nb) q8r_apply<NCOLS, R, SMEM>(wb, sq, sd, x, n_in, nb, kb, kqs, acc);
    }
}

// the same, one chunk's weights in flight (R = 16: two would not fit the registers beside 2 R ncols accumulators)
template<int NCOLS, int R, bool SMEM>
__device__ __forceinline__ void q8r_virtual_warp1(const Q80Block* const (&wr)[R], const int* sq, const float* sd,
                                                  const Q81Block* __restrict__ x, int n_in, int nb, int nm, int v, int lane,
                                                  int kqs, float (&acc)[R][NCOLS]) {
#pragma unroll
    for (int i = 0; i < R; ++i)
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) acc[i][j] = 0.0f;
    for (int m = v; m < nm; m += 4) {
        const int ka = 8 * m + lane / 4;
        const Q8rW<R> wa = q8r_load<R>(wr, min(ka, nb - 1), kqs);
        if (ka < nb) q8r_apply<NCOLS, R, SMEM>(wa, sq, sd, x, n_in, nb, ka, kqs, acc);
    }
}

template<int R>
__device__ __forceinline__ void q8r_rows_of(const Q80Block* __restrict__ w1, const Q80Block* __restrict__ w2, int n_out,
                                            int rows, int nb, int row0, const Q80Block* (&wr)[R]) {
#pragma unroll
    for (int i = 0; i < R; ++i) {
        const int row = min(row0 + i, rows - 1);   // a partial last group recomputes its last row
        wr[i] = row < n_out ? w1 + std::size_t(row) * nb : w2 + std::size_t(row - n_out) * nb;
    }
}

template<int NCOLS, int R>
__device__ __forceinline__ void q8r_write(float (&s)[R][NCOLS], float* __restrict__ y1, float* __restrict__ y2, int n_in,
                                          int n_out, int rows, int row0, int lane, int check) {
#pragma unroll
    for (int i = 0; i < R; ++i)
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            const float t = warp_sum(s[i][j]);
            const int row = row0 + i;
            if (lane == 0 && row < rows) {
                float* out = row < n_out ? y1 + std::size_t(j) * n_out + row : y2 + std::size_t(j) * n_out + (row - n_out);
                q8r_store(out, t, check, n_in, n_out, NCOLS, row, j);
            }
        }
}

// rows layout: a warp per R rows (w2 != nullptr: rows n_out.. are w2's into y2), persistent workgroups
// ORD: 0 inner, 1 outer, 2 single (one accumulator set, chunks in natural order: inexact)
template<int NCOLS, int R, int ORD>
__launch_bounds__(Q8R_WARPS * WARP)
__global__ void q8r_rows_kernel(const Q80Block* __restrict__ w1, const Q80Block* __restrict__ w2, const Q81Block* __restrict__ x,
                                float* __restrict__ y1, float* __restrict__ y2, int n_in, int n_out, int check) {
    extern __shared__ int4 q8r_smem_buf[];
    int* sq = reinterpret_cast<int*>(q8r_smem_buf);                               // [NCOLS][n_in / 4]
    float* sd = reinterpret_cast<float*>(sq + std::size_t(NCOLS) * (n_in / 4));   // [NCOLS][n_in / 32]
    const int nb = n_in / 32;
    for (int i = int(threadIdx.x); i < NCOLS * nb * 8; i += Q8R_WARPS * WARP) {
        const Q81Block& b = x[i >> 3];
        sq[i] = reinterpret_cast<const int*>(b.qs)[i & 7];
        if ((i & 7) == 0) sd[i >> 3] = __low2float(b.ds);
    }
    __syncthreads();
    const int rows = w2 != nullptr ? 2 * n_out : n_out;
    if (check && blockIdx.x == 0 && threadIdx.x == 0) {
        atomicAdd(&g_q8r_chk[0], 1ull);
        atomicAdd(&g_q8r_chk[1], (unsigned long long) rows * NCOLS);
    }
    const int lane = int(threadIdx.x) & (WARP - 1);
    const int kqs = 2 * (lane % 4);
    const int nm = (nb + 7) / 8;
    for (int grp = int(blockIdx.x) * Q8R_WARPS + (int(threadIdx.x) >> 5); grp * R < rows; grp += int(gridDim.x) * Q8R_WARPS) {
        const int row0 = grp * R;
        const Q80Block* wr[R];
        q8r_rows_of<R>(w1, w2, n_out, rows, nb, row0, wr);
        float s[R][NCOLS];
        if constexpr (ORD == 2) {
#pragma unroll
            for (int i = 0; i < R; ++i)
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) s[i][j] = 0.0f;
            for (int m = 0; m < nm; ++m) {
                const int ka = 8 * m + lane / 4;
                const Q8rW<R> wa = q8r_load<R>(wr, min(ka, nb - 1), kqs);
                if (ka < nb) q8r_apply<NCOLS, R, true>(wa, sq, sd, x, n_in, nb, ka, kqs, s);
            }
        } else if constexpr (ORD == 1) {
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                float acc[R][NCOLS];
                if constexpr (R >= 16) q8r_virtual_warp1<NCOLS, R, true>(wr, sq, sd, x, n_in, nb, nm, v, lane, kqs, acc);
                else q8r_virtual_warp<NCOLS, R, true>(wr, sq, sd, x, n_in, nb, nm, v, lane, kqs, acc);
#pragma unroll
                for (int i = 0; i < R; ++i)
#pragma unroll
                    for (int j = 0; j < NCOLS; ++j) {
                        if (v == 0) s[i][j] = acc[i][j];
                        else s[i][j] += acc[i][j];
                    }
            }
        } else {
            float acc[4][R][NCOLS];
#pragma unroll
            for (int v = 0; v < 4; ++v)
#pragma unroll
                for (int i = 0; i < R; ++i)
#pragma unroll
                    for (int j = 0; j < NCOLS; ++j) acc[v][i][j] = 0.0f;
            for (int m0 = 0; m0 < nm; m0 += 4) {
                Q8rW<R> w[4];
#pragma unroll
                for (int v = 0; v < 4; ++v) w[v] = q8r_load<R>(wr, min(8 * (m0 + v) + lane / 4, nb - 1), kqs);
#pragma unroll
                for (int v = 0; v < 4; ++v) {
                    const int kbx = 8 * (m0 + v) + lane / 4;
                    if (kbx < nb) q8r_apply<NCOLS, R, true>(w[v], sq, sd, x, n_in, nb, kbx, kqs, acc[v]);
                }
            }
#pragma unroll
            for (int i = 0; i < R; ++i)
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) {
                    s[i][j] = acc[0][i][j];
                    s[i][j] += acc[1][i][j];
                    s[i][j] += acc[2][i][j];
                    s[i][j] += acc[3][i][j];
                }
        }
        q8r_write<NCOLS, R>(s, y1, y2, n_in, n_out, rows, row0, lane, check);
    }
}

// split layout: four warps per R rows, warp v = virtual warp v, the default kernel's cross-warp order; one group a quad
template<int NCOLS, int R>
__launch_bounds__(Q8R_WARPS * WARP)
__global__ void q8r_split_kernel(const Q80Block* __restrict__ w1, const Q80Block* __restrict__ w2, const Q81Block* __restrict__ x,
                                 float* __restrict__ y1, float* __restrict__ y2, int n_in, int n_out, int check) {
    __shared__ float part[Q8R_WARPS / 4][3][R][NCOLS][WARP];
    const int warp = int(threadIdx.x) >> 5, lane = int(threadIdx.x) & (WARP - 1);
    const int quad = warp >> 2, v = warp & 3;
    const int nb = n_in / 32, nm = (nb + 7) / 8, kqs = 2 * (lane % 4);
    const int rows = w2 != nullptr ? 2 * n_out : n_out;
    if (check && blockIdx.x == 0 && threadIdx.x == 0) {
        atomicAdd(&g_q8r_chk[0], 1ull);
        atomicAdd(&g_q8r_chk[1], (unsigned long long) rows * NCOLS);
    }
    const int row0 = (int(blockIdx.x) * (Q8R_WARPS / 4) + quad) * R;
    float acc[R][NCOLS];
    if (row0 < rows) {
        const Q80Block* wr[R];
        q8r_rows_of<R>(w1, w2, n_out, rows, nb, row0, wr);
        q8r_virtual_warp<NCOLS, R, false>(wr, nullptr, nullptr, x, n_in, nb, nm, v, lane, kqs, acc);
    } else {
#pragma unroll
        for (int i = 0; i < R; ++i)
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) acc[i][j] = 0.0f;
    }
    if (v > 0) {
#pragma unroll
        for (int i = 0; i < R; ++i)
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) part[quad][v - 1][i][j][lane] = acc[i][j];
    }
    __syncthreads();
    if (v != 0 || row0 >= rows) return;
#pragma unroll
    for (int i = 0; i < R; ++i)
#pragma unroll
        for (int j = 0; j < NCOLS; ++j)
#pragma unroll
            for (int l = 0; l < 3; ++l) acc[i][j] += part[quad][l][i][j][lane];
    q8r_write<NCOLS, R>(acc, y1, y2, n_in, n_out, rows, row0, lane, check);
}

template<int NCOLS, int R, int ORD>
void q8r_rows_launch(const Q80Block* w1, const Q80Block* w2, const Q81Block* x, float* y1, float* y2, int n_in, int n_out,
                     cudaStream_t s) {
    static std::atomic<int> smem_set[16];   // per device: the largest dynamic shared memory opted in so far
    static std::atomic<int> sms[16];
    int dev = 0;
    cudaGetDevice(&dev);
    dev = dev >= 0 && dev < 16 ? dev : 0;
    const std::size_t smem = q8r_smem(NCOLS, n_in);
    if (smem > 48 * 1024 && int(smem) > smem_set[dev].load()) {
        cudaFuncSetAttribute(q8r_rows_kernel<NCOLS, R, ORD>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem));
        cudaGetLastError();
        smem_set[dev] = int(smem);
    }
    if (sms[dev].load() == 0) {
        int m = 0;
        cudaDeviceGetAttribute(&m, cudaDevAttrMultiProcessorCount, dev);
        cudaGetLastError();
        sms[dev] = m > 0 ? m : 40;
    }
    // workgroups resident per SM at this n_in's shared memory (registers, threads, shared memory), cached per device
    static std::atomic<long long> occ[16][8];   // (n_in << 8) | per_sm
    int per_sm = 0;
    for (auto& e : occ[dev]) {
        const long long v = e.load();
        if (v == 0) {
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, q8r_rows_kernel<NCOLS, R, ORD>, Q8R_WARPS * WARP, smem);
            cudaGetLastError();
            per_sm = std::max(1, std::min(per_sm, 255));
            e = (static_cast<long long>(n_in) << 8) | per_sm;
            break;
        }
        if ((v >> 8) == n_in) { per_sm = int(v & 255); break; }
    }
    if (per_sm == 0) {   // more than 8 widths: ask each time
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, q8r_rows_kernel<NCOLS, R, ORD>, Q8R_WARPS * WARP, smem);
        cudaGetLastError();
    }
    const int rows = w2 != nullptr ? 2 * n_out : n_out;
    const int groups = (rows + R - 1) / R;
    const int grid = std::min((groups + Q8R_WARPS - 1) / Q8R_WARPS, sms[dev].load() * std::max(1, per_sm));
    q8r_rows_kernel<NCOLS, R, ORD><<<unsigned(grid), Q8R_WARPS * WARP, smem, s>>>(w1, w2, x, y1, y2, n_in, n_out,
                                                                                   q8r_check_mode());
}

template<int NCOLS, int R>
void q8r_rows_order(int o, const Q80Block* w1, const Q80Block* w2, const Q81Block* x, float* y1, float* y2, int n_in,
                    int n_out, cudaStream_t s) {
    if constexpr (R >= 16) {   // 's' (outer) and 'u' (single) only
        if (o == 3) q8r_rows_launch<NCOLS, R, 2>(w1, w2, x, y1, y2, n_in, n_out, s);
        else q8r_rows_launch<NCOLS, R, 1>(w1, w2, x, y1, y2, n_in, n_out, s);
        return;
    }
    const bool outer = o >= 2 || (o == 0 && 4 * R * NCOLS > 64);
    if constexpr (4 * R * NCOLS <= 128) {   // inner keeps 4 R ncols accumulators: not instantiated beyond 128
        if (!outer) { q8r_rows_launch<NCOLS, R, 0>(w1, w2, x, y1, y2, n_in, n_out, s); return; }
    }
    q8r_rows_launch<NCOLS, R, 1>(w1, w2, x, y1, y2, n_in, n_out, s);
}

template<int NCOLS, int R>
void q8r_split_launch(const Q80Block* w1, const Q80Block* w2, const Q81Block* x, float* y1, float* y2, int n_in, int n_out,
                      cudaStream_t s) {
    const int rows = w2 != nullptr ? 2 * n_out : n_out;
    const int quads = (rows + R - 1) / R;
    const int grid = (quads + Q8R_WARPS / 4 - 1) / (Q8R_WARPS / 4);
    q8r_split_kernel<NCOLS, R><<<unsigned(grid), Q8R_WARPS * WARP, 0, s>>>(w1, w2, x, y1, y2, n_in, n_out, q8r_check_mode());
}

template<int NCOLS>
void q8r_launch_n(char c, const Q80Block* w1, const Q80Block* w2, const Q81Block* x, float* y1, float* y2, int n_in, int n_out,
                  cudaStream_t s) {
    const Q8rV v = q8r_decode(c);
    if (v.layout == 1) {
        switch (v.r) {
            case 1: q8r_rows_order<NCOLS, 1>(v.order, w1, w2, x, y1, y2, n_in, n_out, s); break;
            case 2: q8r_rows_order<NCOLS, 2>(v.order, w1, w2, x, y1, y2, n_in, n_out, s); break;
            case 16: if constexpr (NCOLS <= 4) { q8r_rows_order<NCOLS, 16>(v.order, w1, w2, x, y1, y2, n_in, n_out, s); break; }
                    [[fallthrough]];
            case 8: if constexpr (NCOLS <= 4) { q8r_rows_order<NCOLS, 8>(v.order, w1, w2, x, y1, y2, n_in, n_out, s); break; }
                    [[fallthrough]];
            default: q8r_rows_order<NCOLS, 4>(v.order, w1, w2, x, y1, y2, n_in, n_out, s); break;
        }
        return;
    }
    switch (v.r) {
        case 1: q8r_split_launch<NCOLS, 1>(w1, w2, x, y1, y2, n_in, n_out, s); break;
        case 4: q8r_split_launch<NCOLS, 4>(w1, w2, x, y1, y2, n_in, n_out, s); break;
        default: q8r_split_launch<NCOLS, 2>(w1, w2, x, y1, y2, n_in, n_out, s); break;
    }
}

void q8r_launch(char c, const void* w1, const void* w2, const void* x_q8_1, float* y1, float* y2, int n_in, int n_out,
                int ncols, void* stream) {
    const auto* a = static_cast<const Q80Block*>(w1);
    const auto* b = static_cast<const Q80Block*>(w2);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    switch (ncols) {
        case 1: q8r_launch_n<1>(c, a, b, x, y1, y2, n_in, n_out, s); break;
        case 2: q8r_launch_n<2>(c, a, b, x, y1, y2, n_in, n_out, s); break;
        case 3: q8r_launch_n<3>(c, a, b, x, y1, y2, n_in, n_out, s); break;
        case 4: q8r_launch_n<4>(c, a, b, x, y1, y2, n_in, n_out, s); break;
        case 5: q8r_launch_n<5>(c, a, b, x, y1, y2, n_in, n_out, s); break;
        case 6: q8r_launch_n<6>(c, a, b, x, y1, y2, n_in, n_out, s); break;
        case 7: q8r_launch_n<7>(c, a, b, x, y1, y2, n_in, n_out, s); break;
        default: q8r_launch_n<8>(c, a, b, x, y1, y2, n_in, n_out, s); break;
    }
}

// true when the call ran here
bool q8r_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    const char c = q8r_variant(n_in, n_out, ncols);
    if (c == '0') return false;
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    if (q8r_check_mode()) small_mmvq<Q80Block, 8>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
    q8r_launch(c, weights, nullptr, x_q8_1, y, nullptr, n_in, n_out, ncols, stream);
    launch_check();
    return true;
}

// gate and up of one input in one launch (the split layout only; a rows variant leaves them to two calls)
bool q8r_pair(const void* w1, const void* w2, const void* x_q8_1, float* y1, float* y2, int n_in, int n_out, int ncols,
              void* stream) {
    const char c = q8r_variant(n_in, n_out, ncols);
    if (q8r_decode(c).layout != 2 || !w1 || !w2 || !y1 || !y2) return false;
    validate_pointer(w1);
    validate_pointer(w2);
    validate_pointer(x_q8_1);
    validate_stream(stream);
    if (q8r_check_mode()) {
        small_mmvq<Q80Block, 8>(w1, x_q8_1, y1, n_in, n_out, ncols, stream);
        small_mmvq<Q80Block, 8>(w2, x_q8_1, y2, n_in, n_out, ncols, stream);
    }
    q8r_launch(c, w1, w2, x_q8_1, y1, y2, n_in, n_out, ncols, stream);
    launch_check();
    return true;
}

void q8r_report() {
    if (!q8r_check_mode()) return;
    int cur = 0, n = 0;
    cudaGetDevice(&cur);
    cudaGetDeviceCount(&n);
    for (int d = 0; d < n; ++d) {
        unsigned long long c[3] = {};
        unsigned int fst[7] = {};
        if (cudaSetDevice(d) != cudaSuccess || cudaMemcpyFromSymbol(c, g_q8r_chk, sizeof c) != cudaSuccess ||
            cudaMemcpyFromSymbol(fst, g_q8r_first, sizeof fst) != cudaSuccess) { cudaGetLastError(); continue; }
        std::fprintf(stderr, "strata: STRATA_Q8_ROWS_SM75_CHECK=%d: device %d: %llu calls, %llu outputs, %llu differ from "
                     "the default kernel", q8r_check_mode(), d, c[0], c[1], c[2]);
        if (c[2] != 0)
            std::fprintf(stderr, " (first: %u x %u, %u columns, row %u column %u: default 0x%08x new 0x%08x)", fst[0], fst[1],
                         fst[2], fst[3], fst[4], fst[5], fst[6]);
        std::fprintf(stderr, "\n");
    }
    cudaSetDevice(cur);
}
#else
char q8r_variant(int, int, int) { return '0'; }
bool q8r_mmvq(const void*, const void*, float*, int, int, int, void*) { return false; }
bool q8r_pair(const void*, const void*, const void*, float*, float*, int, int, int, void*) { return false; }
void q8r_report() {}
#endif
