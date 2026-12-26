// usage: ./bench <check|sweep|cache|unaligned|denormal|api|conv|threads|twiddle|plan|modconv|mul|multhreads|setup|all> [max_log2=22] [sec_per_case=0.5]
#include "yafftl.hpp"
#include <algorithm>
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

using limbs = std::vector<std::uint64_t>;

static limbs rand_limbs(size_t n, std::uint64_t seed = 0) {
    std::mt19937_64 g(n + seed);
    limbs v(n);
    for (auto &x : v) x = g();
    return v;
}

static yafftl::MultiplyOptions backend(const std::string &b, unsigned threads = 0) {
    yafftl::MultiplyOptions o;
    o.threads = threads;
    o.use_fft = b != "ntt";
    o.force_fft = b == "fft";
    return o;
}

static limbs schoolbook_ref(const limbs &a, const limbs &b) {
    limbs o(a.size() + b.size(), 0);
    for (size_t i = 0; i < a.size(); ++i) {
        unsigned __int128 c = 0;
        for (size_t j = 0; j < b.size(); ++j) {
            const auto t = static_cast<unsigned __int128>(a[i]) * b[j] + o[i + j] + c;
            o[i + j] = static_cast<std::uint64_t>(t);
            c = t >> 64;
        }
        o[i + b.size()] = static_cast<std::uint64_t>(c);
    }
    while (!o.empty() && !o.back()) o.pop_back();
    return o;
}

static void fail(const char *what, size_t n) {
    std::printf("FAIL %s n=%zu\n", what, n);
    std::exit(1);
}

template <class Plan>
static void check_plan(const char *what) {
    for (int k = 1; k <= 11; ++k) {
        const size_t n = size_t(1) << k;
        const Plan plan(n);
        const std::uint64_t p = plan.modulus();
        limbs a = rand_limbs(n / 2), b = rand_limbs(n / 2, 1), want(n - 1, 0);
        for (auto &x : a) x %= p;
        for (auto &x : b) x %= p;
        for (size_t i = 0; i < a.size(); ++i)
            for (size_t j = 0; j < b.size(); ++j)
                want[i + j] = (want[i + j] + static_cast<unsigned __int128>(a[i]) * b[j] % p) % p;
        if (plan.convolve(a, b) != want) fail(what, n);
        limbs r = a;
        r.resize(n);
        const limbs orig = r;
        plan.forward(r);
        plan.inverse(r);
        if (r != orig) fail(what, n);
    }
}

static void check_modular() {
    check_plan<yafftl::FFTPlan>("FFTPlan");
    check_plan<yafftl::NTTPlan>("NTTPlan");
    for (size_t n : {1, 16, 17, 100, 1000, 4096})
        for (bool ones : {false, true}) {
            const limbs a = ones ? limbs(n, ~0ull) : rand_limbs(n);
            const limbs b = ones ? limbs(n / 3 + 1, ~0ull) : rand_limbs(n / 3 + 1, 1);
            const limbs want = schoolbook_ref(a, b);
            for (const char *be : {"auto", "ntt", "fft"})
                if (yafftl::multiply(a, b, backend(be)) != want) fail(be, n);
        }
    std::printf("modular check OK\n");
}

// Forward + inverse through a plan; residues stay canonical.
template <class Plan>
static void bench_plan(const char *name, int maxk) {
    for (int k = 4; k <= maxk; k += 2) {
        const size_t n = size_t(1) << k;
        const Plan plan(n, yafftl::ModularTransformOptions{1});
        limbs d = rand_limbs(n);
        run(name, n, 2, [&] { plan.forward(d); plan.inverse(d); keep(d.data()); });
    }
}

template <class Plan>
static void bench_modconv(const char *name, int maxk) {
    for (int k : {6, 10, 16, maxk}) {
        const size_t n = size_t(1) << k;
        const Plan plan(n, yafftl::ModularTransformOptions{1});
        const limbs a = rand_limbs(n / 2), b = rand_limbs(n / 2, 1);
        run(name, n, 3, [&] { auto c = plan.convolve(a, b); keep(c.data()); });
    }
}

int main(int argc, char **argv) {
    const std::string mode = argc > 1 ? argv[1] : "all";
    const int maxk = argc > 2 ? std::atoi(argv[2]) : 22;
    if (argc > 3) secs = std::atof(argv[3]);
    if (maxk < 12 || maxk > 26) { std::fprintf(stderr, "max_log2 must be 12..26\n"); return 1; }
    const size_t big = size_t(1) << maxk;
    auto on = [&](const char *s) { return mode == s || mode == "all"; };
    bool ran = false;

    if (on("check")) { ran = true; check(); check_modular(); }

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

    // the new stuff (v1)

    if (on("plan")) { ran = true;
        bench_plan<yafftl::FFTPlan>("fftplan", maxk);
        bench_plan<yafftl::NTTPlan>("nttplan", maxk);
    }

    if (on("modconv")) { ran = true;
        bench_modconv<yafftl::FFTPlan>("fft_conv", maxk);
        bench_modconv<yafftl::NTTPlan>("ntt_conv", maxk);
    }

    // Big-integer multiply. n = total input limbs. Capped at 2^18: it needs far more memory and time.
    // "fft" uses IFMA where the CPU has it, otherwise the scalar fallback.
    const int mulk = std::min(maxk, 18);
    if (on("mul")) { ran = true;
        for (int k : {5, 6, 10, 14, mulk})
            for (const char *be : {"auto", "ntt", "fft"}) {
                const size_t n = size_t(1) << k;
                const limbs a = rand_limbs(n / 2), b = rand_limbs(n / 2, 1);
                const limbs l = rand_limbs(n - n / 16), s = rand_limbs(n / 16, 1);
                const auto o = backend(be);
                run(("mul_" + std::string(be)).c_str(), n, 1, [&] { auto c = yafftl::multiply(a, b, o); keep(c.data()); });
                run(("skew_" + std::string(be)).c_str(), n, 1, [&] { auto c = yafftl::multiply(l, s, o); keep(c.data()); });
            }
    }

    if (on("multhreads")) { ran = true;
        for (int k : {12, mulk}) {
            const size_t n = size_t(1) << k;
            const limbs a = rand_limbs(n / 2), b = rand_limbs(n / 2, 1);
            for (unsigned t : {1u, 2u, 4u, 8u, 16u}) {
                const std::string name = "mul_t=" + std::to_string(t);
                run(name.c_str(), n, 1, [&] { auto c = yafftl::multiply(a, b, backend("auto", t)); keep(c.data()); });
            }
        }
    }

    // Plan construction: prime search, root finding and twiddle tables.
    if (on("setup")) { ran = true;
        for (int k : {10, 16, maxk}) {
            const size_t n = size_t(1) << k;
            run("fft_setup", n, 1, [&] { yafftl::FFTPlan p(n); keep(&p); });
            run("ntt_setup", n, 1, [&] { yafftl::NTTPlan p(n); keep(&p); });
        }
    }

    if (!ran) { std::fprintf(stderr, "unknown scenario: %s\n", mode.c_str()); return 1; }
}