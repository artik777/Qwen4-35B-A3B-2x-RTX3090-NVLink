#include "engine/verify_policy.h"
#include "engine/speculation.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>

namespace {
using namespace qwengine;
using namespace qwengine::engine;

void require(bool ok, const char* label) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}

void check_counts() {
    int cases = 0;
    for (int model = 0; model <= 15; ++model) {
        for (int lookup = 0; lookup <= 15 - model; ++lookup) {
            for (int accepted = 0; accepted <= model + lookup; ++accepted) {
                SpeculativeStats s{};
                RuntimeStats r{};
                record_offers(s, r, model, lookup, accepted);
                require(s.rounds == 1 && s.plain_steps == (model + lookup == 0), "round count");
                require(s.mtp_rounds == (model > 0) && s.lookup_rounds == (lookup > 0), "sources");
                require(s.mtp_drafted == unsigned(model) && s.lookup_drafted == unsigned(lookup), "offered");
                require(s.drafted_tokens == unsigned(model + lookup) &&
                        s.accepted_tokens == unsigned(accepted), "totals");
                require(s.mtp_accepted + s.lookup_accepted == s.accepted_tokens &&
                        s.lookup_accepted == unsigned(std::max(0, accepted - model)), "split");
                require(r.mtp_accepted_tokens == s.mtp_accepted && r.lookup_accepted_tokens == s.lookup_accepted
                     && r.mtp_drafted_tokens == s.mtp_drafted && r.lookup_drafted_tokens == s.lookup_drafted,
                        "global vs request");
                ++cases;
            }
        }
    }
    std::printf("PASS: %d model/suffix/accepted combinations\n", cases);
}

void check_rates() {
    require(VerifyRates::bucket(2047) == 0 && VerifyRates::bucket(2048) == 1 &&
            VerifyRates::bucket(8192) == 2 && VerifyRates::bucket(16384) == 3, "context buckets");
    for (int limit = 3; limit <= 8; ++limit) {
        for (int winner = 3; winner <= limit; ++winner) {
            VerifyRates r;
            for (int i = 0; i < 128; ++i) {
                const int w = r.choose(limit);
                require(w >= 3 && w <= limit, "width bounds");
                if (i >= 30 && i % 32 != 0) require(w == winner, "use actual rate, not maximum tokens");
                r.observe(limit, w, 10*w, 0.001*w*(w == winner ? 0.7 : 1.0));
            }
        }
    }
    VerifyRates noisy;
    for (int i = 0; i < 128; ++i) {
        const int w = noisy.choose(6);
        if (i >= 20 && i % 32 != 0) require(w == 6, "3% switching gate");
        noisy.observe(6, w, 100, w == 3 ? 0.0098 : 0.010);
        noisy.observe(6, w, 0, 0.01);
        noisy.observe(6, w, 10, std::numeric_limits<double>::quiet_NaN());
        noisy.observe(6, 9, 10, 0.001);
    }
    std::puts("PASS: width selection, hysteresis, bounds, invalid observations");
}

void check_mode(int expected_greedy, int expected_sampled) {
    SpeculationController c(SpeculationMode::DFlash, 7);
    // Identical confidence arrays can also mean a uniform sampled distribution.
    const std::array<float,7> q{0.6f,0.6f,0.6f,0.6f,0.6f,0.6f,0.6f};
    require(c.decide(7, 0, 0, 0, q, q, true).k == expected_greedy, "greedy confidence");
    require(c.decide(7, 0, 0, 0, q, q, false).k == expected_sampled, "sampled confidence");
    require(c.decide_batched(5, 7, 0, 0, q, q, false).k == 5, "default batch no trim");
    std::printf("PASS: greedy=%d sampled=%d\n", expected_greedy, expected_sampled);
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 1 && argc != 3) return 2;
    check_counts();
    check_rates();
    check_mode(argc == 1 ? 3 : std::atoi(argv[1]), argc == 1 ? 2 : std::atoi(argv[2]));
}
