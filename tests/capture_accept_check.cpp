// Checks the `capture_accept` option of the skip predicate on a binpack.
// Usage: capture_accept_check <file.binpack> [max_entries]
//        capture_accept_check --layout   (prints the DataloaderSkipConfig layout)
// Exits non-zero if a check fails. Built and run by tests/test_capture_accept.py.
//
// The predicate keeps thread-local state (RNG, placeholder and piece-count
// history), so every run uses a fresh thread and is deterministic.

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

#include "training_data_loader_internal.h"

using binpack::TrainingDataEntry;

static constexpr int VALUE_NONE      = 32002;
static constexpr int TREE_SAMPLE_PLY = 9999;

static DataloaderSkipConfig default_config() {
    // Mirrors the defaults of data_loader/config.py.
    DataloaderSkipConfig c{};
    c.filtered                = true;
    c.random_fen_skipping     = 3;
    c.wld_filtered            = true;
    c.early_fen_skipping      = 18;
    c.soft_early_fen_skipping = 32;
    c.simple_eval_skipping    = -1;
    c.param_index             = 0;
    c.pc_y0                   = -0.2;
    c.pc_y1                   = 0.45;
    c.pc_y2                   = 1.0;
    c.pc_y3                   = 0.95;
    c.pc_y4                   = 0.75;
    c.ply_x1                  = 0.0;
    c.ply_y1                  = 0.025;
    c.ply_x2                  = 22.0;
    c.ply_y2                  = 0.05;
    c.ply_x3                  = 25.5;
    c.ply_y3                  = 0.2;
    c.ply_x4                  = 29.5;
    c.ply_y4                  = 0.8;
    c.tree_sample_accept      = 0.12;
    c.decided_score           = 1000;
    c.decided_accept          = 0.3;
    c.capture_accept          = 0.0;
    return c;
}

// Returns skip decisions (true = skipped) for `entries`, run on a fresh thread.
static std::vector<char> run(const DataloaderSkipConfig&           config,
                             const std::vector<TrainingDataEntry>& entries) {
    std::vector<char> skip(entries.size(), 1);
    std::thread       t([&]() {
        auto pred = make_skip_predicate(config);
        for (std::size_t i = 0; i < entries.size(); ++i)
            skip[i] = pred ? pred(entries[i]) : 0;
    });
    t.join();
    return skip;
}

static bool is_capture(const TrainingDataEntry& e) { return e.isCapturingMove() && !e.isInCheck(); }

static int failures = 0;

static void check(bool ok, const std::string& what) {
    std::printf("%s: %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok)
        ++failures;
}

// Decisions of `config` on `entries` must equal the decisions of `ref_config`
// on the entries for which `keep_in_ref` holds; the others must be skipped.
template<typename Pred>
static bool same_as_reference(const DataloaderSkipConfig&           config,
                              const DataloaderSkipConfig&           ref_config,
                              const std::vector<TrainingDataEntry>& entries,
                              Pred                                  keep_in_ref) {
    std::vector<TrainingDataEntry> sub;
    std::vector<std::size_t>       idx;
    for (std::size_t i = 0; i < entries.size(); ++i)
        if (keep_in_ref(entries[i]))
        {
            sub.push_back(entries[i]);
            idx.push_back(i);
        }

    const auto got = run(config, entries);
    const auto ref = run(ref_config, sub);

    std::vector<char> expected(entries.size(), 1);
    for (std::size_t j = 0; j < sub.size(); ++j)
        expected[idx[j]] = ref[j];
    return got == expected;
}

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--layout")
    {
        std::printf("%zu %zu %zu\n", sizeof(DataloaderSkipConfig),
                    offsetof(DataloaderSkipConfig, decided_accept),
                    offsetof(DataloaderSkipConfig, capture_accept));
        return 0;
    }
    if (argc < 2)
    {
        std::fprintf(stderr, "usage: %s <file.binpack> [max_entries]\n", argv[0]);
        return 2;
    }
    const std::size_t max_entries = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 2'000'000;

    std::vector<TrainingDataEntry> raw;
    {
        binpack::CompressedTrainingDataEntryReader reader(argv[1]);
        while (reader.hasNext() && raw.size() < max_entries)
            raw.push_back(reader.next());
    }

    std::size_t n_check = 0, n_capture = 0, n_capture_check = 0;
    for (const auto& e : raw)
    {
        n_check += e.isInCheck();
        n_capture += is_capture(e);
        n_capture_check += e.isCapturingMove() && e.isInCheck();
    }
    std::printf("entries: %zu\n", raw.size());
    std::printf("in check: %zu (%.2f%%)\n", n_check, 100.0 * n_check / raw.size());
    std::printf("non-check captures: %zu (%.2f%%)\n", n_capture, 100.0 * n_capture / raw.size());
    std::printf("captures in check: %zu\n", n_capture_check);

    const auto base = default_config();

    // 1. Default config on the raw data: capture_accept 0 never keeps a capture
    //    or a check; 1 keeps captures but never a check.
    for (double p : {0.0, 1.0})
    {
        auto c           = base;
        c.capture_accept = p;
        const auto  s    = run(c, raw);
        std::size_t kept = 0, kept_cap = 0, kept_check = 0;
        for (std::size_t i = 0; i < raw.size(); ++i)
            if (!s[i] && raw[i].ply != TREE_SAMPLE_PLY)
            {
                ++kept;
                kept_cap += raw[i].isCapturingMove();
                kept_check += raw[i].isInCheck();
            }
        std::printf("default config, capture_accept=%.2f: kept %zu, captures %zu, checks %zu\n", p,
                    kept, kept_cap, kept_check);
        check(kept > 0 && kept_check == 0, "no position in check kept");
        check(p == 0.0 ? kept_cap == 0 : kept_cap > 0,
              p == 0.0 ? "capture_accept=0 keeps no capture" : "capture_accept=1 keeps captures");
    }

    // Exact checks need the filtered stage to be the only place where removing
    // an entry changes later decisions: no random fen skipping (it draws before
    // the stage), no placeholder-zero heuristic (score 0 -> 1), no VALUE_NONE
    // or tree samples. All filters after the stage (WLD, decided, soft early
    // ply, piece count) stay on.
    std::vector<TrainingDataEntry> entries;
    for (auto e : raw)
    {
        if (e.ply == TREE_SAMPLE_PLY || e.score == VALUE_NONE)
            continue;
        if (e.score == 0)
            e.score = 1;
        entries.push_back(e);
    }
    auto exact                = base;
    exact.random_fen_skipping = 0;
    auto unfiltered           = exact;
    unfiltered.filtered       = false;

    // 2. capture_accept 0: exactly the upstream filter (captures and checks
    //    skipped, no extra random numbers drawn).
    {
        auto c           = exact;
        c.capture_accept = 0.0;
        check(same_as_reference(
                c, unfiltered, entries,
                [](const TrainingDataEntry& e) { return !e.isCapturingMove() && !e.isInCheck(); }),
              "capture_accept=0 == unfiltered run without captures and checks");
    }
    // 3. capture_accept 1: every non-check capture passes the stage, no extra
    //    random numbers drawn.
    {
        auto c           = exact;
        c.capture_accept = 1.0;
        check(same_as_reference(c, unfiltered, entries,
                                [](const TrainingDataEntry& e) { return !e.isInCheck(); }),
              "capture_accept=1 == unfiltered run without checks");
    }
    // 4. Intermediate value: the capture share of kept positions scales by
    //    about p relative to capture_accept 1. Only the minimal filters are on
    //    here (piece-count filter is always on), so the downstream filters
    //    barely depend on which captures got through.
    {
        auto minimal                    = exact;
        minimal.wld_filtered            = false;
        minimal.early_fen_skipping      = -1;
        minimal.soft_early_fen_skipping = 0;
        minimal.decided_score           = 0;

        auto ratio = [&](double p) {
            auto c           = minimal;
            c.capture_accept = p;
            const auto  s    = run(c, entries);
            std::size_t cap = 0, other = 0;
            for (std::size_t i = 0; i < entries.size(); ++i)
                if (!s[i])
                    (is_capture(entries[i]) ? cap : other) += 1;
            std::printf("minimal config, capture_accept=%.2f: kept captures %zu, other %zu\n", p,
                        cap, other);
            return other ? double(cap) / other : 0.0;
        };
        const double r1 = ratio(1.0);
        for (double p : {0.25, 0.5})
        {
            const double frac = r1 > 0 ? ratio(p) / r1 : 0.0;
            std::printf("capture_accept=%.2f: kept capture fraction relative to 1.0: %.3f\n", p,
                        frac);
            check(std::abs(frac - p) < 0.05, "intermediate capture_accept keeps about p");
        }
    }

    std::printf(failures ? "FAILED (%d)\n" : "OK\n", failures);
    return failures ? 1 : 0;
}
