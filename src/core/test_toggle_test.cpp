// STRATA_TEST_TOGGLE's pure parts (include/strata/core/test_toggle.hpp): the knobs keep the old statics' parse, SET
// lines parse strictly, the whitelist refuses what it must, and SETs wait for a quiet point and apply in order.
#include "strata/core/test_toggle.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace tog = strata::core::tog;

static int checks = 0, bad = 0;
static void ok(bool c, const char* what) {
    ++checks;
    if (!c) {
        ++bad;
        std::printf("FAIL %s\n", what);
    }
}

// the old statics' parses, verbatim (gemm.cu bf16_path, qsa_select.cu, kernels.cu, moe_mmq.cu / moe_mmq_tab.cuh)
static int old_bf16_tc(const char* v) { return v != nullptr && v[0] != '\0' ? std::atoi(v) : -1; }
static int old_select(const char* v) { return v != nullptr && v[0] == '1'; }
static int old_keyhead(const char* v) { return v != nullptr ? std::atoi(v) : -1; }
static int old_flag(const char* v) { return v != nullptr && std::atoi(v) != 0; }

int main() {
    // 1. each knob's parse is its old static's, over a spread of env values (nullptr: unset)
    const std::vector<const char*> vals = {nullptr, "", "0", "1", "2", "-1", "10", "abc", "1x", " 1"};
    for (const char* v : vals) {
        const std::string w = v ? v : "(unset)";
        ok(tog::parse_empty_m1(v) == old_bf16_tc(v), ("bf16_tc " + w).c_str());
        ok(tog::parse_first1(v) == old_select(v), ("select_sm75 " + w).c_str());
        ok(tog::parse_unset_m1(v) == old_keyhead(v), ("gdn_keyhead " + w).c_str());
        ok(tog::parse_flag(v) == old_flag(v), ("flag " + w).c_str());
        ok((tog::parse_atoi0(v) != 0) == old_flag(v), ("mmq_direct != 0 " + w).c_str());
    }
    // STRATA_BF16_TC_SKIP: words anywhere (prefill.cpp's find), + STRATA_BF16_TC_SKIP_INDEXER
    unsetenv("STRATA_BF16_TC_SKIP_INDEXER");
    ok(tog::parse_tc_skip(nullptr) == 0, "skip unset");
    ok(tog::parse_tc_skip("none") == 0, "skip none");
    ok(tog::parse_tc_skip("indexer,router,ssm") == 7, "skip q8 cfg");
    ok(tog::parse_tc_skip("hc,ple") == 24, "skip hc ple");
    setenv("STRATA_BF16_TC_SKIP_INDEXER", "1", 1);
    ok(tog::parse_tc_skip("router") == 3, "skip _INDEXER adds 1");
    unsetenv("STRATA_BF16_TC_SKIP_INDEXER");

    // 2. a knob: the env's on first get, a SET stays, load() is always the env's
    setenv("STRATA_SELECT_SM75", "1", 1);
    ok(tog::select_sm75.get() == 1 && tog::select_sm75.load() == 1, "knob from env");
    tog::select_sm75.set(0);
    ok(tog::select_sm75.get() == 0 && tog::select_sm75.load() == 1, "knob set, load unchanged");
    tog::select_sm75.set(1);
    ok(tog::select_sm75.get() == 1, "knob back");
    {
        tog::Knob k{"STRATA_TEST_TOGGLE_UNIT_X", tog::parse_unset_m1};
        unsetenv("STRATA_TEST_TOGGLE_UNIT_X");
        k.set(5);   // a SET before any read: it stays
        ok(k.get() == 5, "set before first get");
    }

    // 3. SET lines
    std::string n, v;
    ok(tog::parse_set("SET STRATA_MMQ_DIRECT 0", n, v) && n == "STRATA_MMQ_DIRECT" && v == "0", "set plain");
    ok(tog::parse_set("SET  MMQ_KTAIL   1  ", n, v) && n == "MMQ_KTAIL" && v == "1", "set spaces");
    ok(!tog::parse_set("SET MMQ_KTAIL", n, v), "set no value");
    ok(!tog::parse_set("SET MMQ_KTAIL 1 2", n, v), "set two values");
    ok(!tog::parse_set("SET", n, v) && !tog::parse_set("SETX A 1", n, v), "not a SET");
    ok(tog::canon("MMQ_KTAIL") == "STRATA_MMQ_KTAIL" && tog::canon("MAYA_MMQ_KTAIL") == "STRATA_MMQ_KTAIL" &&
       tog::canon("STRATA_MMQ_KTAIL") == "STRATA_MMQ_KTAIL", "canon");
    int x = 0;
    ok(tog::parse_value("STRATA_MMQ_DIRECT", "1", x) && x == 1, "value int");
    ok(tog::parse_value("STRATA_GDN_KEYHEAD", "-1", x) && x == -1, "value negative");
    ok(!tog::parse_value("STRATA_MMQ_DIRECT", "1x", x) && !tog::parse_value("STRATA_MMQ_DIRECT", "", x) &&
       !tog::parse_value("STRATA_MMQ_DIRECT", "on", x), "value junk");
    ok(tog::parse_value("STRATA_BF16_TC_SKIP", "indexer,router,ssm", x) && x == 7, "skip words");
    ok(tog::parse_value("STRATA_BF16_TC_SKIP", "none", x) && x == 0, "skip none");
    ok(tog::parse_value("STRATA_BF16_TC_SKIP", "24", x) && x == 24, "skip int");
    ok(!tog::parse_value("STRATA_BF16_TC_SKIP", "router;ssm", x) && !tog::parse_value("STRATA_BF16_TC_SKIP", "xyz", x),
       "skip junk");
    ok(!tog::parse_value("STRATA_MMQ_DIRECT", "none", x), "words only for the skip");

    // 4. the whitelist
    std::string err;
    const tog::Rule* d = tog::find("STRATA_MMQ_DIRECT");
    ok(d != nullptr && tog::check(*d, 0, 1, err) && tog::check(*d, 1, 1, err), "direct off/on under a direct load");
    ok(d != nullptr && !tog::check(*d, 1, 0, err), "direct on refused under an off load");
    ok(d != nullptr && !tog::check(*d, 2, 1, err), "direct 2 refused");
    const tog::Rule* t = tog::find("STRATA_BF16_TC");
    ok(t != nullptr && tog::check(*t, 0, 1, err) && !tog::check(*t, 1, -1, err) && !tog::check(*t, 2, 2, err),
       "bf16_tc up to the load");
    const tog::Rule* s = tog::find("STRATA_BF16_TC_SKIP");
    ok(s != nullptr && tog::check(*s, 31, 0, err) && !tog::check(*s, 32, 0, err) && !tog::check(*s, -1, 0, err),
       "skip mask range");
    const tog::Rule* k = tog::find("STRATA_GDN_KEYHEAD");
    ok(k != nullptr && tog::check(*k, -1, 1, err) && tog::check(*k, 1, -1, err) && !tog::check(*k, 2, 1, err),
       "keyhead both ways");
    ok(tog::find("STRATA_MMQ_KTAIL") && tog::find("STRATA_MMQ_SWIGLU_Q8") && tog::find("STRATA_SELECT_SM75"), "listed");
    ok(tog::find("STRATA_KQL") == nullptr && std::string(tog::refused_why("STRATA_KQL")).rfind("class b", 0) == 0,
       "KQL is class b");
    ok(tog::find("STRATA_MMQ_KQ") == nullptr && std::string(tog::refused_why("STRATA_MMQ_KQ")).rfind("class c", 0) == 0,
       "MMQ_KQ is class c");
    ok(std::string(tog::refused_why("STRATA_NO_SUCH")).rfind("not a runtime", 0) == 0, "unknown refused");
    int nr = 0;
    const tog::Rule* all = tog::rules(nr);
    for (int i = 0; i < nr; ++i)
        ok(std::string(tog::refused_why(all[i].name)).rfind("not a runtime", 0) == 0, "whitelisted is not also b/c");

    // 5. the quiet point: SETs wait while anything runs, then apply in order with the oldest's time
    ok(tog::quiet(tog::Busy{}), "idle is quiet");
    for (int i = 0; i < 4; ++i) {
        tog::Busy b;
        (i == 0 ? b.decoding : i == 1 ? b.pipe : i == 2 ? b.reading : b.held) = true;
        ok(!tog::quiet(b), "busy is not quiet");
    }
    tog::Pending p;
    std::vector<std::string> got;
    double t0 = -1;
    auto apply = [&](const std::string& name, int val, double t) {
        got.push_back(name + "=" + std::to_string(val));
        t0 = t;
    };
    p.push("STRATA_MMQ_DIRECT", 0, 10.0);
    p.push("STRATA_MMQ_KTAIL", 1, 20.0);
    ok(p.flush(false, apply) == 0 && got.empty() && p.q.size() == 2, "held while busy");
    ok(p.flush(true, apply) == 2 && got.size() == 2 && got[0] == "STRATA_MMQ_DIRECT=0" && got[1] == "STRATA_MMQ_KTAIL=1" &&
       t0 == 10.0 && p.q.empty(), "applied in order at the quiet point");
    ok(p.flush(true, apply) == 0, "nothing left");
    p.push("STRATA_SELECT_SM75", 0, 30.0);
    ok(p.flush(true, apply) == 1 && t0 == 30.0, "a later wait has its own start");

    unsetenv("STRATA_TEST_TOGGLE");
    ok(!tog::enabled(), "off by default");
    setenv("STRATA_TEST_TOGGLE", "1", 1);
    ok(tog::enabled(), "on");

    std::printf("test_toggle_test: %d checks, %d failed\n", checks, bad);
    return bad == 0 ? 0 : 1;
}
