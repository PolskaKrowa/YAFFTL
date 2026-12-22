// usage: ./bench <check|sweep|cache|unaligned|denormal|api|conv|threads|twiddle|all> [max_log2=22] [sec_per_case=0.5]
#include "yafftl.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>

using vec = std::vector<double>;
using std::size_t;
static double secs = 0.5;

static void keep(const void *p) { asm volatile("" : : "g"(p) : "memory"); }

static vec noise(size_t n, double scale = 1.0) {
    std::mt19937_64 g(n);
    std::uniform_real_distribution<double> d(-scale, scale);
    vec v(n);
    for (auto &x : v) x = d(g);
    return v;
}

// One untimed warm-up (builds twiddles), then repeat for `secs`. n = transform length, ffts = transforms per call.
template <class F>
static void run(const char *name, size_t n, int ffts, F f) {
    using clk = std::chrono::steady_clock;
    f();
    size_t it = 0;
    double t = 0;
    for (auto t0 = clk::now(); t < secs; ++it) {
        f();
        t = std::chrono::duration<double>(clk::now() - t0).count();
    }
    const double per = t / it;
    std::printf("%-12s n=%-9zu %12.2f us  %6.3f ns/(n*log2n)\n", name, n, per * 1e6,
                per * 1e9 / (ffts * n * std::log2(double(n))));
    std::fflush(stdout);
}

// Forward + inverse keeps values bounded; forward alone would overflow to inf.
static void roundtrip(double *re, double *im, size_t n, yafftl::Options o = {}) {
    yafftl::transform(re, im, n, false, o);
    yafftl::transform(re, im, n, true, o);
    keep(re); keep(im);
}

// Guards against "optimisations" that break results.
static void check() {
    double worst = 0;
    for (int k = 0; k <= 14; ++k) {
        const size_t n = size_t(1) << k;
        vec a = noise(n), b = noise(n), want(2 * n - 1, 0.0);
        for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j < n; ++j) want[i + j] += a[i] * b[j];
        const vec got = yafftl::convolve(a, b);
        vec re = a, im = b;
        roundtrip(re.data(), im.data(), n);
        double err = 0;
        for (size_t i = 0; i < want.size(); ++i) err = std::max(err, std::abs(got[i] - want[i]) / std::sqrt(double(n)));
        for (size_t i = 0; i < n; ++i) err = std::max({err, std::abs(re[i] - a[i]), std::abs(im[i] - b[i])});
        worst = std::max(worst, err);
        if (!(err < 1e-10)) { std::printf("FAIL n=%zu err=%g\n", n, err); std::exit(1); }
    }
    std::printf("check OK, worst error %g\n", worst);
}

int main(int argc, char **argv) {
    const std::string mode = argc > 1 ? argv[1] : "all";
    const int maxk = argc > 2 ? std::atoi(argv[2]) : 22;
    if (argc > 3) secs = std::atof(argv[3]);
    if (maxk < 12 || maxk > 26) { std::fprintf(stderr, "max_log2 must be 12..26\n"); return 1; }
    const size_t big = size_t(1) << maxk;
    auto on = [&](const char *s) { return mode == s || mode == "all"; };
    bool ran = false;

    if (on("check")) { ran = true; check(); }

    // Every size: all leaf codelets, both radices, every cache level.
    if (on("sweep")) { ran = true;
        for (int k = 1; k <= maxk; ++k) {
            const size_t n = size_t(1) << k;
            vec re = noise(n), im = noise(n);
            run("sweep", n, 2, [&] { roundtrip(re.data(), im.data(), n); });
        }
    }

    // Rotate through many buffers so data is never already cached (and twiddle sizes are interleaved).
    if (on("cache")) { ran = true;
        for (int k : {6, 10, 12}) {
            const size_t n = size_t(1) << k, count = big * 4 / n;
            vec re = noise(n * count), im = noise(n * count);
            size_t i = 0;
            run("cache", n, 2, [&] {
                i = (i + 7919) % count; // prime stride defeats the prefetcher
                roundtrip(re.data() + i * n, im.data() + i * n, n);
            });
        }
    }

    // Data pointers 8 bytes off SIMD alignment: every vector load may split a cache line.
    if (on("unaligned")) { ran = true;
        for (int k : {10, 16, maxk}) {
            const size_t n = size_t(1) << k;
            vec re = noise(n + 8), im = noise(n + 8);
            for (int off : {0, 1}) {
                double *r = re.data(), *i = im.data();
                while (reinterpret_cast<std::uintptr_t>(r) % 64) ++r;
                while (reinterpret_cast<std::uintptr_t>(i) % 64) ++i;
                run(off ? "unaligned" : "aligned", n, 2, [&] { roundtrip(r + off, i + off, n); });
            }
        }
    }

    // Subnormal inputs: exposes microcode assists (fix would be FTZ/DAZ).
    if (on("denormal")) { ran = true;
        for (int k : {10, 16}) {
            const size_t n = size_t(1) << k;
            vec re = noise(n, 1e-310), im = noise(n, 1e-310);
            run("denormal", n, 2, [&] { roundtrip(re.data(), im.data(), n); });
        }
    }

    // High-level wrappers: allocation and copies. Size 2^k+1 is the worst case for padding.
    if (on("api")) { ran = true;
        for (int k : {4, 10, 16, maxk - 1}) {
            const size_t n = size_t(1) << (k + 1);
            const vec x = noise(n / 2 + 1);
            run("fft_real", n, 1, [&] { auto s = yafftl::fft(x); keep(s.data()); });
            const auto spec = yafftl::fft(x);
            run("fft_cplx", n, 1, [&] { auto s = yafftl::fft(spec); keep(s.data()); });
            run("ifft", n, 1, [&] { auto s = yafftl::ifft(spec); keep(s.data()); });
        }
    }

    if (on("conv")) { ran = true;
        for (int k : {6, 10, 16, maxk}) {
            const size_t n = size_t(1) << k;
            const vec a = noise(n / 2), b = noise(n / 2), l = noise(n - 63), s = noise(64);
            run("conv_even", n, 3, [&] { auto c = yafftl::convolve(a, b); keep(c.data()); });
            run("conv_skewed", n, 3, [&] { auto c = yafftl::convolve(l, s); keep(c.data()); });
        }
    }

    // Threshold lowered to 4096 so fork/join overhead shows up at small sizes.
    if (on("threads")) { ran = true;
        for (int k : {12, 16, 18, maxk}) {
            const size_t n = size_t(1) << k;
            vec re = noise(n), im = noise(n);
            for (unsigned t : {1u, 2u, 4u, 8u, 16u}) {
                const std::string name = "threads=" + std::to_string(t);
                run(name.c_str(), n, 2, [&] { roundtrip(re.data(), im.data(), n, {t, 4096}); });
            }
        }
    }

    // First-use cost. The public cache builds once per process, so call the builder directly.
    if (on("twiddle")) { ran = true;
        for (int k : {10, 16, maxk}) {
            const size_t n = size_t(1) << k;
            run("twiddle", n, 1, [&] {
                yafftl::detail::TwiddleSet ts;
                yafftl::detail::build_twiddle_set(ts, n);
                keep(ts.storage.data());
            });
        }
    }

    if (!ran) { std::fprintf(stderr, "unknown scenario: %s\n", mode.c_str()); return 1; }
}