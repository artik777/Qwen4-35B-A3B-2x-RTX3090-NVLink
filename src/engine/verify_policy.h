#pragma once

#include "qwengine/types.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace qwengine::engine {

// A mixed round offers the model prefix first, then the lookup suffix. Count
// one round overall and one participation for each source actually offered.
inline void record_offers(SpeculativeStats& request, RuntimeStats& totals,
                          int model, int lookup, int accepted) {
    const int accepted_model = std::min(model, accepted);
    const int accepted_lookup = accepted - accepted_model;
    ++request.rounds;
    request.drafted_tokens += model + lookup;
    request.accepted_tokens += accepted;
    if (!model && !lookup) ++request.plain_steps;
    if (model) {
        ++request.mtp_rounds;
        ++totals.mtp_rounds;
        request.mtp_drafted += model;
        request.mtp_accepted += accepted_model;
        totals.mtp_drafted_tokens += model;
        totals.mtp_accepted_tokens += accepted_model;
    }
    if (lookup) {
        ++request.lookup_rounds;
        ++totals.lookup_rounds;
        request.lookup_drafted += lookup;
        request.lookup_accepted += accepted_lookup;
        totals.lookup_drafted_tokens += lookup;
        totals.lookup_accepted_tokens += accepted_lookup;
    }
}

// Experimental *greedy only* online policy. Measured output per wall second
// includes padding costs, not padded tokens. Never infer speed from kernel sums.
// A cell serves one live B and context bucket with a fixed maximum width.
class VerifyRates {
    struct Sample {
        double tokens = 0, seconds = 0;
        unsigned seen = 0;
        double rate() const { return seconds > 0 ? tokens / seconds : 0; }
    };
    std::array<Sample, 9> stats_{};
    int incumbent_ = 0, challenger_ = 0, streak_ = 0;
    unsigned rounds_ = 0;

public:
    static constexpr int bucket(int max_context) {
        return max_context < 2048 ? 0 : max_context < 8192 ? 1 : max_context < 16384 ? 2 : 3;
    }

    int choose(int limit) {
        if (limit < 3 || limit > 8) return limit;
        if (!incumbent_) incumbent_ = limit;
        // Probe widths round-robin. B>=13 needs W3..6; B<=12 may also use W7/8.
        const int count = limit - 2;
        const unsigned r = rounds_++;
        if (r < unsigned(count * 4)) return limit - int(r % count);
        if (r % 32 == 0) return limit - int((r / 32) % count);
        return std::min(incumbent_, limit);
    }

    void observe(int limit, int actual, int tokens, double wall) {
        if (actual < 3 || actual > limit || limit > 8 || tokens <= 0 ||
            !std::isfinite(wall) || wall <= 0) return;
        auto& sample = stats_[actual];
        if (++sample.seen == 1) return; // lazy graph capture or first use
        const double alpha = sample.seen <= 4 ? 1.0 / (sample.seen - 1) : 0.2;
        sample.tokens += alpha * (tokens - sample.tokens);
        sample.seconds += alpha * (wall - sample.seconds);
        if (!incumbent_ || stats_[incumbent_].seen < 4) return;
        int best = incumbent_;
        for (int w = 3; w <= limit; ++w) {
            if (stats_[w].seen >= 4 && stats_[w].rate() > stats_[best].rate()) best = w;
        }
        if (stats_[best].rate() <= 1.03 * stats_[incumbent_].rate()) {
            challenger_ = streak_ = 0;
            return;
        }
        if (best != challenger_) { challenger_ = best; streak_ = 0; }
        if (++streak_ >= 3) { incumbent_ = best; challenger_ = streak_ = 0; }
    }
};

} // namespace qwengine::engine
