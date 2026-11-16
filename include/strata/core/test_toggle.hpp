// include/strata/core/test_toggle.hpp - STRATA_TEST_TOGGLE=1 (tests only): whitelisted prompt-path switches changed in
// one load.  A Knob holds a switch's live value where its once-read static was: the env's on first use, unchanged unless
// a SET line changes it at the serve loop's quiet point, so without a SET every read returns what the static held.
// The rest is pure (parsing, the whitelist, the quiet-point queue): test_toggle_test.cpp.
#pragma once

#include <atomic>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <string>
#include <utility>

namespace strata::core::tog {

using ParseFn = int (*)(const char* v);   // v: the env value, nullptr when unset - the old static's own parse

inline int parse_atoi0(const char* v) { return v != nullptr ? std::atoi(v) : 0; }
inline int parse_flag(const char* v) { return v != nullptr && std::atoi(v) != 0 ? 1 : 0; }
inline int parse_first1(const char* v) { return v != nullptr && v[0] == '1' ? 1 : 0; }
inline int parse_unset_m1(const char* v) { return v != nullptr ? std::atoi(v) : -1; }
inline int parse_empty_m1(const char* v) { return v != nullptr && v[0] != '\0' ? std::atoi(v) : -1; }

// STRATA_BF16_TC_SKIP's classes (prefill.cpp's kTc* bits): words found anywhere in the value, + _SKIP_INDEXER=1
enum : int { kTcIndexer = 1, kTcRouter = 2, kTcSsm = 4, kTcHc = 8, kTcPle = 16, kTcAll = 31 };
inline int skip_words(const char* v) {
    const std::string s = v != nullptr ? v : "";
    int r = 0;
    for (const auto& [w, bit] : {std::pair<const char*, int>{"indexer", kTcIndexer}, {"router", kTcRouter}, {"ssm", kTcSsm},
                                 {"hc", kTcHc}, {"ple", kTcPle}})
        if (s.find(w) != std::string::npos) r |= bit;
    return r;
}
inline int parse_tc_skip(const char* v) {
    int r = skip_words(v);
    if (const char* i = std::getenv("STRATA_BF16_TC_SKIP_INDEXER"); i != nullptr && std::atoi(i) != 0) r |= kTcIndexer;
    return r;
}

struct Knob {
    const char* env;
    ParseFn parse;
    std::atomic<int> v{INT_MIN};
    constexpr Knob(const char* e, ParseFn p) : env(e), parse(p) {}
    int load() const { return parse(std::getenv(env)); }   // the value the load would have (env fixed after start)
    int get() {
        int x = v.load(std::memory_order_relaxed);
        if (x != INT_MIN) return x;
        const int y = load();
        v.compare_exchange_strong(x, y, std::memory_order_relaxed);   // (a SET first: it stays)
        return v.load(std::memory_order_relaxed);
    }
    void set(int y) { v.store(y, std::memory_order_relaxed); }
};

// prompt-path branches, taken per chunk on the host (no CUDA graph holds them, no buffer is sized by them)
inline Knob mmq_direct{"STRATA_MMQ_DIRECT", parse_atoi0};           // prefill.cpp chunk loop (plan + guard: the load's)
inline Knob mmq_ktail{"STRATA_MMQ_KTAIL", parse_flag};              // mirror of strata_kq_tab's own flag
inline Knob mmq_swiglu_q8{"STRATA_MMQ_SWIGLU_Q8", parse_flag};      // moe_mmq.cu swiglu_q8_requested
inline Knob bf16_tc{"STRATA_BF16_TC", parse_empty_m1};              // gemm.cu bf16_path
inline Knob bf16_tc_skip{"STRATA_BF16_TC_SKIP", parse_tc_skip};     // prefill.cpp bf16_tc_skip (bit mask)
inline Knob select_sm75{"STRATA_SELECT_SM75", parse_first1};        // qsa_select.cu block_scores_sm75
inline Knob gdn_keyhead{"STRATA_GDN_KEYHEAD", parse_unset_m1};      // kernels.cu gdn_keyhead_ok

inline bool enabled() {
    const char* s = std::getenv("STRATA_TEST_TOGGLE");
    return s != nullptr && std::atoi(s) != 0;
}

struct Rule {
    const char* name;
    Knob* knob;
    int lo, hi;             // allowed values
    bool up_to_load;        // a nonzero value only if it is the load's (what it needs was made at load)
};
inline const Rule* rules(int& n) {
    static const Rule r[] = {
        {"STRATA_MMQ_DIRECT", &mmq_direct, 0, 1, true},
        {"STRATA_MMQ_KTAIL", &mmq_ktail, 0, 1, false},
        {"STRATA_MMQ_SWIGLU_Q8", &mmq_swiglu_q8, 0, 1, false},
        {"STRATA_BF16_TC", &bf16_tc, 0, 1, true},
        {"STRATA_BF16_TC_SKIP", &bf16_tc_skip, 0, kTcAll, false},
        {"STRATA_SELECT_SM75", &select_sm75, 0, 1, false},
        {"STRATA_GDN_KEYHEAD", &gdn_keyhead, -1, 1, false},
    };
    n = (int) (sizeof r / sizeof r[0]);
    return r;
}
// MAYA_X / X -> STRATA_X
inline std::string canon(std::string s) {
    if (s.rfind("MAYA_", 0) == 0) s.erase(0, 5);
    if (s.rfind("STRATA_", 0) != 0) s = "STRATA_" + s;
    return s;
}
inline const Rule* find(const std::string& name) {
    int n = 0;
    const Rule* r = rules(n);
    for (int i = 0; i < n; ++i)
        if (name == r[i].name) return &r[i];
    return nullptr;
}
// why a reviewed switch is not on the list (docs/qfn-test-toggle.md); unknown: not reviewed
inline const char* refused_why(const std::string& name) {
    static const char* const graph[] = {"STRATA_KQL", "STRATA_SM75_Q8G", "STRATA_ARGMAX_ROWS_SM70", "STRATA_KQ_SPLIT",
                                        "STRATA_EXPERT_V2K", "STRATA_SM75_Q8ROWS1", "STRATA_SIDE_MIXER", "STRATA_QSA_ROWS",
                                        "STRATA_ATTN_DAILY"};
    static const char* const load[] = {
        "STRATA_MMQ_KQ", "STRATA_SM75_PERF", "STRATA_SM75_STACK", "STRATA_NO_LARGEPAGES", "STRATA_STAGE_SERVE",
        "STRATA_NUMA_PLACE", "STRATA_NUMA_POOL", "STRATA_PARALLEL_LOAD", "STRATA_PARALLEL_LOAD_REGISTER",
        "STRATA_ELASTIC_SLOTS", "STRATA_ELASTIC_SLOTS_GIVE", "STRATA_ELASTIC_IDLE", "STRATA_ELASTIC_IDLE_S",
        "STRATA_PIPED_MTP", "STRATA_PIPED_MTP_DRAFTS", "STRATA_PIPED_MTP_MAX", "STRATA_SLOT_ADMIT",
        "STRATA_SLOT_ADMIT_MULTI", "STRATA_SLOT_ADMIT_CHUNK", "STRATA_P2P_HANDOFF", "STRATA_SHORT_READS",
        "STRATA_READ_YIELD", "STRATA_READ_YIELD_CHUNK", "STRATA_BATCH_READS",
        "STRATA_BATCH_READS_FAST", "STRATA_BATCH_READS_FAST_SHRINK", "STRATA_BATCH_READS_DECODE_WINDOWS",
        "STRATA_BATCH_READS_DECODE_SHARE", "STRATA_BATCH_READS_MAX", "STRATA_FAST_LANE",
        "STRATA_FAST_LANE_MAX", "STRATA_PARK_FAST", "STRATA_YARN_ELASTIC",
        "STRATA_CACHE_MESSAGE_BOUNDARY", "STRATA_SLOT_GRID", "STRATA_SLOT_COPY_DIRECT", "STRATA_ADAPT_LAG",
        "STRATA_ADAPT_NOWAIT", "STRATA_PREFILL_PIPE", "STRATA_XN_F16", "STRATA_MMQ_GROUP_SORT", "STRATA_TEST_TOGGLE"};
    static const char* const server[] = {"STRATA_REPLY_REUSE", "STRATA_BATCH_WRAP_SPILL"};
    static const char* const inert[] = {"STRATA_BATCH_READS_OVERTAKE", "STRATA_PARK_STAGING_MIB"};
    for (const char* x : server)
        if (name == x) return "read by serve/server.py from its own env, not by the engine";
    for (const char* x : inert)
        if (name == x) return "not read by this engine build";
    for (const char* g : graph)
        if (name == g) return "class b: read inside captured decode graphs (not re-captured on a change)";
    for (const char* l : load)
        if (name == l) return "class c: load-time (sizes memory, placement or the serve loop's set-up)";
    return "not a runtime switch (not reviewed)";
}
// "SET <NAME> <value>": the name as given and the value's token
inline bool parse_set(const std::string& l, std::string& name, std::string& val) {
    name.clear(), val.clear();
    if (l.rfind("SET ", 0) != 0) return false;
    const size_t a = l.find_first_not_of(' ', 4);
    if (a == std::string::npos) return false;
    const size_t b = l.find(' ', a);
    name = l.substr(a, b == std::string::npos ? std::string::npos : b - a);
    if (b == std::string::npos) return false;
    const size_t c = l.find_first_not_of(' ', b);
    if (c == std::string::npos) return false;
    const size_t d = l.find(' ', c);
    val = l.substr(c, d == std::string::npos ? std::string::npos : d - c);
    return d == std::string::npos || l.find_first_not_of(' ', d) == std::string::npos;
}
// an int; STRATA_BF16_TC_SKIP also takes its env form (none, or words: indexer,router,ssm,hc,ple)
inline bool parse_value(const std::string& name, const std::string& tok, int& v) {
    if (tok.empty()) return false;
    char* end = nullptr;
    const long x = std::strtol(tok.c_str(), &end, 10);
    if (end != tok.c_str() && *end == '\0' && x > INT_MIN && x <= INT_MAX) {
        v = (int) x;
        return true;
    }
    if (name != "STRATA_BF16_TC_SKIP") return false;
    if (tok == "none") return v = 0, true;
    const int w = skip_words(tok.c_str());
    for (char ch : tok)   // (only the words' letters and commas)
        if (!(ch == ',' || (ch >= 'a' && ch <= 'z'))) return false;
    return w != 0 ? (v = w, true) : false;
}
// the whitelist's verdict on v (load: the switch's load value)
inline bool check(const Rule& r, int v, int load, std::string& err) {
    if (v < r.lo || v > r.hi) {
        err = "value not allowed (" + std::to_string(r.lo) + ".." + std::to_string(r.hi) + ")";
        return false;
    }
    if (r.up_to_load && v != 0 && v != load) {
        err = "only 0 or the load's value " + std::to_string(load) + " (its buffers / plan are made at load)";
        return false;
    }
    return true;
}

// the serve loop's quiet point: nothing decoding, no pipelined window in flight, no prompt read running or held
struct Busy {
    bool decoding = false, pipe = false, reading = false, held = false;
};
inline bool quiet(const Busy& b) { return !b.decoding && !b.pipe && !b.reading && !b.held; }

// SETs taken while busy, applied in order at the next quiet point
struct Pending {
    std::deque<std::pair<std::string, int>> q;
    double t0_ms = 0.0;   // when the oldest was taken
    void push(const std::string& name, int v, double now_ms) {
        if (q.empty()) t0_ms = now_ms;
        q.emplace_back(name, v);
    }
    template <class F>
    size_t flush(bool is_quiet, F&& apply) {
        if (!is_quiet || q.empty()) return 0;
        const size_t n = q.size();
        for (const auto& x : q) apply(x.first, x.second, t0_ms);
        q.clear();
        return n;
    }
};

}  // namespace strata::core::tog
