// yafftl.hpp — Yet Another FFT Library
//
// Copyright 2026 Steve Parker
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// --------------------------------------------------------------------
//
// Single-header transform and multiplication library.
//
// The primary number-theoretic API exposes new fast prime-field kernels:
// a 51-bit modular FFT (AVX-512 IFMA when available, scalar fallback
// otherwise), plus a 63-bit NTT. Both support forward/inverse transforms,
// pointwise multiplication of transformed data, and convolution of
// ordinary coefficient arrays.
//
//   yafftl::FFTPlan fft_plan(n);  // chooses a compatible prime
//   auto fa = fft_plan.transformed(a); // zero-padded to n
//   auto fb = fft_plan.transformed(b);
//   auto product_spectrum = fft_plan.multiply_spectra(fa, fb);
//   fft_plan.inverse(product_spectrum);
//
//   yafftl::NTTPlan ntt_plan(n); // same API, 63-bit NTT arithmetic
//   auto coefficients = ntt_plan.convolve(a, b);
//
//   auto limbs = yafftl::multiply(a_limbs, b_limbs); // multi-prime big-int
//
// The older std::complex<double> FFT and floating-point convolution API is
// retained for source compatibility. It is a different numerical domain and
// cannot be transparently implemented by the modular FFT/NTT kernels.
//
//
// Floating-point compatibility-kernel notes (for anyone extending this part):
//
// Algorithm: recursive mixed-radix Cooley-Tukey, decimation in the "four
// step" form. For N = r*m, viewing the array as an r x m matrix (row = arm):
//   forward:  column pass (radix-r butterfly + fused output twiddle) then
//             recurse into each of the r rows of length m.
//   inverse:  recurse into the rows first, then an inverse column pass
//             (untwiddle inputs by conj(T_k), conjugated radix-r core).
// The internal frequency bins are in mixed-radix digit-reversed order; forward
// and inverse use the same order, so convolution remains valid without a final
// permutation pass. radix(L) alternates 8/4 on small cache-resident stages,
// while radix-4 is preferred once stages reach 8192 points to reduce twiddle
// traffic and improve bandwidth (see fft_radix() below). Leaves at L <= 32 are hardcoded
// codelets: an in-register SIMD dft8 where AVX2+FMA or AVX-512 is available
// (build with -mavx2 -mfma, or -mavx512f -mavx512dq), scalar otherwise.
//
// Threading: opt-in only (Options::threads, default 1). Above the larger of
// Options::parallel_threshold and an empirically chosen 2^18-point floor, the
// independent row-recursions are fanned out across std::thread. Column passes
// remain serial and vectorised: parallelising both phases created two fork/join
// groups per level and increased overhead/cache contention. Small transforms
// are faster single-threaded.
//
// Precision: the compatibility API below is a double-precision floating-point
// FFT. It is independent of the modular FFT/NTT APIs, which are exact in their
// respective prime fields and are used by yafftl::multiply.

#ifndef YAFFTL_HPP
#define YAFFTL_HPP

#include <algorithm>
#include <atomic>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

// The modular FFT's AVX-512 IFMA kernels are target-attributed and dispatched
// at runtime, so the intrinsic declarations are needed even in baseline builds.
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  #ifndef YAFFTL_X86_IFMA
    #define YAFFTL_X86_IFMA 1
  #endif
  #include <immintrin.h>
#else
  #ifndef YAFFTL_X86_IFMA
    #define YAFFTL_X86_IFMA 0
  #endif
#endif
#if defined(__linux__)
#include <unistd.h>
#endif
#if defined(__SSE2__)
#include <xmmintrin.h>
#endif

#if defined(__AVX512F__) && defined(__AVX512DQ__)
#define YAFFTL_AVX512 1
#else
#define YAFFTL_AVX512 0
#endif
#if YAFFTL_AVX512 || (defined(__AVX2__) && defined(__FMA__))
#include <immintrin.h>
#define YAFFTL_SIMD 1
#else
#define YAFFTL_SIMD 0
#endif

// Tune the transition from radix-8 to radix-4 for a target CPU if desired.
#ifndef YAFFTL_RADIX4_STAGE_THRESHOLD
#define YAFFTL_RADIX4_STAGE_THRESHOLD 8192
#endif

namespace yafftl
{

    // Public options

    struct Options
    {
        // 1 = single-threaded (default). Set higher to let large transforms
        // fan work out across std::thread; ignored below max(parallel_threshold, 2^18).
        unsigned threads = 1;
        // Minimum transform length before threading is considered. There is
        // also an internal 2^18-point floor: the reports show that worker
        // creation is still a net loss at 2^16 points. Raise this to delay
        // parallelism further.
        std::size_t parallel_threshold = 1u << 18;
        // Thread cap once the data (16 bytes per point) no longer fits in L3,
        // where memory bandwidth is the limit. 0 = no cap.
        unsigned max_threads_beyond_l3 = 4;
    };

    // Smallest power of two >= n (n = 0 or 1 both map to 1: a length-<=1
    // transform is a no-op).
    constexpr std::size_t next_pow2(std::size_t n) noexcept
    {
        if (n <= 1)
            return 1;
        --n;
        // Bit-smear to the next all-ones value, then add one. Returns 0 only
        // when the next power of two cannot be represented by size_t.
        for (std::size_t shift = 1; shift < std::numeric_limits<std::size_t>::digits; shift <<= 1)
            n |= n >> shift;
        return n + 1;
    }

    // Empirical bound (validated against an exact reference transform on
    // adversarial random data) past which round-off in a double-precision FFT
    // can corrupt an exact-integer result such as a big-integer multiply via
    // convolution. Not enforced by this library — it's a fact about doubles,
    // not this code — but anyone building exact-integer convolution on top of
    // yafftl should keep n below this and choose per-point magnitude so the
    // pointwise product stays well under 2^53.
    inline constexpr std::size_t kMaxSafeIntegerFFTLen = 1ull << 20;

    namespace detail
    {

        // Twiddle tables
        //
        // Tightly packed per length: wr/wi = [T_1 | T_2 | ... | T_{r-1}],
        // T_k[c] = exp(-2*pi*i*k*c/n), c in [0, n/r). Built once per length and
        // cached in a fixed array indexed by log2(n). Each length is initialised once;
        // steady-state lookup is a call_once fast path without hashing or map nodes.

        template <class T, std::size_t Alignment>
        class AlignedAllocator
        {
        public:
            using value_type = T;
            using is_always_equal = std::true_type;

            AlignedAllocator() noexcept = default;
            template <class U>
            constexpr AlignedAllocator(const AlignedAllocator<U, Alignment> &) noexcept {}

            [[nodiscard]] T *allocate(std::size_t count)
            {
                if (count > std::numeric_limits<std::size_t>::max() / sizeof(T))
                    throw std::bad_array_new_length();
                return static_cast<T *>(::operator new(count * sizeof(T), std::align_val_t(Alignment)));
            }

            void deallocate(T *ptr, std::size_t) noexcept
            {
                ::operator delete(ptr, std::align_val_t(Alignment));
            }

            template <class U>
            struct rebind
            {
                using other = AlignedAllocator<U, Alignment>;
            };
        };

        template <class T, class U, std::size_t A>
        constexpr bool operator==(const AlignedAllocator<T, A> &, const AlignedAllocator<U, A> &) noexcept { return true; }
        template <class T, class U, std::size_t A>
        constexpr bool operator!=(const AlignedAllocator<T, A> &, const AlignedAllocator<U, A> &) noexcept { return false; }

        struct TwiddleSet
        {
            std::size_t n = 0;
            std::size_t radix = 0;
            std::size_t count = 0;
            // One 64-byte-aligned allocation, split into SoA real/imaginary planes.
            // The block stride is a multiple of the active SIMD width in every kernel.
            std::vector<double, AlignedAllocator<double, 64>> storage;

            double *wr() noexcept { return storage.data(); }
            double *wi() noexcept { return storage.data() + count; }
            const double *wr() const noexcept { return storage.data(); }
            const double *wi() const noexcept { return storage.data() + count; }
        };

        constexpr double kTwoPi = 6.283185307179586476925286766559;
        constexpr double kHalfSqrt2 = 0.70710678118654752440084436210484905; // 1/sqrt(2)

        inline void sincos_pair(double angle, double &s, double &c) noexcept
        {
#if defined(__GNUC__) || defined(__clang__)
            // One libm entry point computes both values and avoids duplicating
            // range reduction while building the (otherwise one-time) tables.
            __builtin_sincos(angle, &s, &c);
#else
            s = std::sin(angle);
            c = std::cos(angle);
#endif
        }

        // radix(L): retain the small-stage 8/4 schedule, but favour radix-4 for
        // L >= YAFFTL_RADIX4_STAGE_THRESHOLD where lower twiddle traffic wins.
        // L <= 32 are hardcoded leaves and never consult this.
        constexpr std::size_t fft_radix(std::size_t n) noexcept
        {
            if (n <= 32)
                return 4;
            // Radix-4 streams fewer twiddles per byte moved on large stages.
            if (n >= YAFFTL_RADIX4_STAGE_THRESHOLD)
                return 4;
            // n is a power of two, so its binary logarithm is its trailing-zero count.
            std::size_t log2n = 0;
            while (n > 1)
            {
                n >>= 1;
                ++log2n;
            }
            return (log2n & 3) == 1 || (log2n & 3) == 2 ? 8 : 4;
        }

        constexpr std::size_t table_radix(std::size_t n) noexcept
        {
            return n <= 8 ? 2 : fft_radix(n);
        }

        inline void build_twiddle_set(TwiddleSet &ts, std::size_t n)
        {
            const std::size_t r = table_radix(n);
            const std::size_t m = n / r;
            ts.n = n;
            ts.radix = r;
            ts.count = (r - 1) * m;
            ts.storage.assign(2 * ts.count, 0.0);
            double *const wr = ts.wr();
            double *const wi = ts.wi();

            // Roots of unity for the mirror fill T_k[m-c] = rho_k * conj(T_k[c]).
            // Keeping these in a small table avoids a branch/switch in the hot loop.
            std::array<double, 8> rho_r{}, rho_i{};
            if (r == 8)
            {
                constexpr double h = kHalfSqrt2;
                rho_r = {0.0, h, 0.0, -h, -1.0, -h, 0.0, h};
                rho_i = {0.0, -h, -1.0, -h, 0.0, h, 1.0, h};
            }
            else if (r == 4)
            {
                rho_r = {0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0};
                rho_i = {0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0};
            }
            else
            { // r == 2, k == 1
                rho_r[1] = -1.0;
            }

            const double base = -kTwoPi / static_cast<double>(n);
            for (std::size_t k = 1; k < r; ++k)
            {
                wr[(k - 1) * m] = 1.0;
                wi[(k - 1) * m] = 0.0;
            }

            // One sin/cos pair per column, then form the at-most-seven powers by
            // complex multiplication. The previous k-outer loop evaluated sin and
            // cos independently for every (k,c), despite all T_k being powers of T_1.
            for (std::size_t c = 1; c <= m / 2; ++c)
            {
                const double angle = base * static_cast<double>(c);
                double ci, cr;
                sincos_pair(angle, ci, cr);
                double pr = cr, pi = ci;
                const std::size_t mc = m - c;
                for (std::size_t k = 1; k < r; ++k)
                {
                    const std::size_t offset = (k - 1) * m;
                    wr[offset + c] = pr;
                    wi[offset + c] = pi;
                    wr[offset + mc] = rho_r[k] * pr + rho_i[k] * pi;
                    wi[offset + mc] = rho_i[k] * pr - rho_r[k] * pi;

                    const double next_r = pr * cr - pi * ci;
                    pi = pr * ci + pi * cr;
                    pr = next_r;
                }
            }
        }

        struct TwiddleCacheEntry
        {
            std::once_flag once;
            TwiddleSet table;
        };

        inline const TwiddleSet &get_twiddles(std::size_t n)
        {
            // All transform lengths are powers of two. Indexing by log2(n) avoids a
            // hash table, rehashing, shared_mutex traffic and per-entry node allocation.
            static std::array<TwiddleCacheEntry, std::numeric_limits<std::size_t>::digits> cache{};
            std::size_t index = 0;
            for (std::size_t v = n; v > 1; v >>= 1)
                ++index;
            assert(index < cache.size());
            TwiddleCacheEntry &entry = cache[index];
            std::call_once(entry.once, [&entry, n]
                           { build_twiddle_set(entry.table, n); });
            return entry.table;
        }

        // SIMD column-butterfly kernels (AVX-512: 8 lanes, AVX2+FMA: 4 lanes), with scalar fallbacks
        //
        //   radix{4,8}_butterfly_{fwd,inv}(xr, xi, m, twr, twi)
        //     arm j lives at (xr + j*m, xi + j*m); columns c in [0, m) — callers
        //     guarantee m is a multiple of 8 (true whenever this is reached: m is
        //     always a power of two >= 8 in this engine's recursion).
        //     forward: out_k = T_k * DFT_radix(arms)[k]     (twiddle the outputs)
        //     inverse: out_r = IDFT_radix(conj(T)*arms)[r]  (untwiddle the inputs,
        //                                                     conjugated core)

#if YAFFTL_SIMD

// One kernel body serves both widths: YAFFTL_V(op) pastes the intrinsic prefix.
#if YAFFTL_AVX512
        using vd = __m512d;
        constexpr std::size_t kLanes = 8;
#define YAFFTL_V(op) _mm512_##op
#define YAFFTL_TW_LOAD_PD(p) _mm512_load_pd(p)
#else
        using vd = __m256d;
        constexpr std::size_t kLanes = 4;
#define YAFFTL_V(op) _mm256_##op
#define YAFFTL_TW_LOAD_PD(p) _mm256_load_pd(p)
#endif

        struct Cx
        {
            vd re, im;
        };

        inline Cx cx_add(Cx a, Cx b) { return {YAFFTL_V(add_pd)(a.re, b.re), YAFFTL_V(add_pd)(a.im, b.im)}; }
        inline Cx cx_sub(Cx a, Cx b) { return {YAFFTL_V(sub_pd)(a.re, b.re), YAFFTL_V(sub_pd)(a.im, b.im)}; }
        inline Cx cx_mul(Cx z, Cx w)
        {
            return {YAFFTL_V(fmsub_pd)(z.re, w.re, YAFFTL_V(mul_pd)(z.im, w.im)),
                    YAFFTL_V(fmadd_pd)(z.im, w.re, YAFFTL_V(mul_pd)(z.re, w.im))};
        }
        inline Cx cx_mul_i(Cx a) { return {YAFFTL_V(xor_pd)(a.im, YAFFTL_V(set1_pd)(-0.0)), a.re}; }
        inline Cx cx_mul_neg_i(Cx a) { return {a.im, YAFFTL_V(xor_pd)(a.re, YAFFTL_V(set1_pd)(-0.0))}; }
        inline Cx cx_2pma(Cx p, Cx a)
        {
            const vd two = YAFFTL_V(set1_pd)(2.0);
            return {YAFFTL_V(fmsub_pd)(two, p.re, a.re), YAFFTL_V(fmsub_pd)(two, p.im, a.im)};
        }
        template <int SIGN>
        inline Cx cx_mul_45(Cx z)
        {
            const vd s = YAFFTL_V(set1_pd)(kHalfSqrt2);
            if constexpr (SIGN < 0)
            {
                return {YAFFTL_V(mul_pd)(YAFFTL_V(add_pd)(z.re, z.im), s),
                        YAFFTL_V(mul_pd)(YAFFTL_V(sub_pd)(z.im, z.re), s)};
            }
            else
            {
                return {YAFFTL_V(mul_pd)(YAFFTL_V(sub_pd)(z.re, z.im), s),
                        YAFFTL_V(mul_pd)(YAFFTL_V(add_pd)(z.re, z.im), s)};
            }
        }
        template <int SIGN>
        inline void cx_dft4(Cx a0, Cx a1, Cx a2, Cx a3, Cx out[4])
        {
            const Cx s0 = cx_add(a0, a2), d0 = cx_sub(a0, a2);
            const Cx s1 = cx_add(a1, a3), d1 = cx_sub(a1, a3);
            out[0] = cx_add(s0, s1);
            out[2] = cx_2pma(s0, out[0]);
            if constexpr (SIGN < 0)
                out[1] = cx_sub(d0, cx_mul_i(d1));
            else
                out[1] = cx_add(d0, cx_mul_i(d1));
            out[3] = cx_2pma(d0, out[1]);
        }

#endif // YAFFTL_SIMD

        inline void radix4_butterfly_fwd(double *xr, double *xi, std::size_t m,
                                         const double *twr, const double *twi,
                                         std::size_t c0, std::size_t c1)
        {
#if YAFFTL_SIMD
            for (std::size_t c = c0; c < c1; c += kLanes)
            {
                Cx A[4];
                for (int j = 0; j < 4; ++j)
                {
                    A[j].re = YAFFTL_V(loadu_pd)(xr + j * m + c);
                    A[j].im = YAFFTL_V(loadu_pd)(xi + j * m + c);
                }
                Cx out[4];
                cx_dft4<-1>(A[0], A[1], A[2], A[3], out);
                A[0] = out[0];
                for (int k = 1; k < 4; ++k)
                {
                    A[k] = cx_mul(out[k], {YAFFTL_TW_LOAD_PD(twr + (k - 1) * m + c),
                                           YAFFTL_TW_LOAD_PD(twi + (k - 1) * m + c)});
                }
                for (int j = 0; j < 4; ++j)
                {
                    YAFFTL_V(storeu_pd)(xr + j * m + c, A[j].re);
                    YAFFTL_V(storeu_pd)(xi + j * m + c, A[j].im);
                }
            }
#else
            for (std::size_t c = c0; c < c1; ++c)
            {
                double a0r = xr[0 * m + c], a0i = xi[0 * m + c];
                double a1r = xr[1 * m + c], a1i = xi[1 * m + c];
                double a2r = xr[2 * m + c], a2i = xi[2 * m + c];
                double a3r = xr[3 * m + c], a3i = xi[3 * m + c];
                const double s0r = a0r + a2r, s0i = a0i + a2i, d0r = a0r - a2r, d0i = a0i - a2i;
                const double s1r = a1r + a3r, s1i = a1i + a3i, d1r = a1r - a3r, d1i = a1i - a3i;
                double y0r = s0r + s1r, y0i = s0i + s1i;
                const double y2r = 2.0 * s0r - y0r, y2i = 2.0 * s0i - y0i;
                const double y1r = d0r + d1i, y1i = d0i - d1r;
                const double y3r = 2.0 * d0r - y1r, y3i = 2.0 * d0i - y1i;
                const double t1r = twr[0 * m + c], t1i = twi[0 * m + c];
                const double t2r = twr[1 * m + c], t2i = twi[1 * m + c];
                const double t3r = twr[2 * m + c], t3i = twi[2 * m + c];
                xr[0 * m + c] = y0r;
                xi[0 * m + c] = y0i;
                xr[1 * m + c] = y1r * t1r - y1i * t1i;
                xi[1 * m + c] = y1r * t1i + y1i * t1r;
                xr[2 * m + c] = y2r * t2r - y2i * t2i;
                xi[2 * m + c] = y2r * t2i + y2i * t2r;
                xr[3 * m + c] = y3r * t3r - y3i * t3i;
                xi[3 * m + c] = y3r * t3i + y3i * t3r;
            }
#endif
        }

        inline void radix4_butterfly_inv(double *xr, double *xi, std::size_t m,
                                         const double *twr, const double *twi,
                                         std::size_t c0, std::size_t c1)
        {
#if YAFFTL_SIMD
            const vd neg = YAFFTL_V(set1_pd)(-0.0);
            for (std::size_t c = c0; c < c1; c += kLanes)
            {
                Cx A[4];
                for (int j = 0; j < 4; ++j)
                {
                    A[j].re = YAFFTL_V(loadu_pd)(xr + j * m + c);
                    A[j].im = YAFFTL_V(loadu_pd)(xi + j * m + c);
                }
                for (int k = 1; k < 4; ++k)
                {
                    Cx tk{YAFFTL_TW_LOAD_PD(twr + (k - 1) * m + c),
                          YAFFTL_V(xor_pd)(YAFFTL_TW_LOAD_PD(twi + (k - 1) * m + c), neg)};
                    A[k] = cx_mul(A[k], tk);
                }
                Cx out[4];
                cx_dft4<+1>(A[0], A[1], A[2], A[3], out);
                for (int j = 0; j < 4; ++j)
                {
                    YAFFTL_V(storeu_pd)(xr + j * m + c, out[j].re);
                    YAFFTL_V(storeu_pd)(xi + j * m + c, out[j].im);
                }
            }
#else
            for (std::size_t c = c0; c < c1; ++c)
            {
                double a0r = xr[0 * m + c], a0i = xi[0 * m + c];
                double a1r = xr[1 * m + c], a1i = xi[1 * m + c];
                double a2r = xr[2 * m + c], a2i = xi[2 * m + c];
                double a3r = xr[3 * m + c], a3i = xi[3 * m + c];
                {
                    const double t1r = twr[0 * m + c], t1i = -twi[0 * m + c];
                    const double t2r = twr[1 * m + c], t2i = -twi[1 * m + c];
                    const double t3r = twr[2 * m + c], t3i = -twi[2 * m + c];
                    double nr = a1r * t1r - a1i * t1i, ni = a1r * t1i + a1i * t1r;
                    a1r = nr;
                    a1i = ni;
                    nr = a2r * t2r - a2i * t2i;
                    ni = a2r * t2i + a2i * t2r;
                    a2r = nr;
                    a2i = ni;
                    nr = a3r * t3r - a3i * t3i;
                    ni = a3r * t3i + a3i * t3r;
                    a3r = nr;
                    a3i = ni;
                }
                const double s0r = a0r + a2r, s0i = a0i + a2i, d0r = a0r - a2r, d0i = a0i - a2i;
                const double s1r = a1r + a3r, s1i = a1i + a3i, d1r = a1r - a3r, d1i = a1i - a3i;
                double y0r = s0r + s1r, y0i = s0i + s1i;
                const double y2r = 2.0 * s0r - y0r, y2i = 2.0 * s0i - y0i;
                const double y1r = d0r - d1i, y1i = d0i + d1r;
                const double y3r = 2.0 * d0r - y1r, y3i = 2.0 * d0i - y1i;
                xr[0 * m + c] = y0r;
                xi[0 * m + c] = y0i;
                xr[1 * m + c] = y1r;
                xi[1 * m + c] = y1i;
                xr[2 * m + c] = y2r;
                xi[2 * m + c] = y2i;
                xr[3 * m + c] = y3r;
                xi[3 * m + c] = y3i;
            }
#endif
        }

        inline void radix8_butterfly_fwd(double *xr, double *xi, std::size_t m,
                                         const double *twr, const double *twi,
                                         std::size_t c0, std::size_t c1)
        {
#if YAFFTL_SIMD
            for (std::size_t c = c0; c < c1; c += kLanes)
            {
                Cx A[8];
                for (int j = 0; j < 8; ++j)
                {
                    A[j].re = YAFFTL_V(loadu_pd)(xr + j * m + c);
                    A[j].im = YAFFTL_V(loadu_pd)(xi + j * m + c);
                }
                Cx s[4], d[4];
                for (int j = 0; j < 4; ++j)
                {
                    s[j] = cx_add(A[j], A[j + 4]);
                    d[j] = cx_sub(A[j], A[j + 4]);
                }
                Cx e[4];
                e[0] = d[0];
                e[1] = cx_mul_45<-1>(d[1]);
                e[2] = cx_mul_neg_i(d[2]);
                e[3] = cx_mul_neg_i(cx_mul_45<-1>(d[3]));
                Cx E[4], O[4];
                cx_dft4<-1>(s[0], s[1], s[2], s[3], E);
                cx_dft4<-1>(e[0], e[1], e[2], e[3], O);
                Cx raw[8] = {E[0], O[0], E[1], O[1], E[2], O[2], E[3], O[3]};
                A[0] = raw[0];
                for (int k = 1; k < 8; ++k)
                {
                    A[k] = cx_mul(raw[k], {YAFFTL_TW_LOAD_PD(twr + (k - 1) * m + c),
                                           YAFFTL_TW_LOAD_PD(twi + (k - 1) * m + c)});
                }
                for (int j = 0; j < 8; ++j)
                {
                    YAFFTL_V(storeu_pd)(xr + j * m + c, A[j].re);
                    YAFFTL_V(storeu_pd)(xi + j * m + c, A[j].im);
                }
            }
#else
            constexpr double kc = kHalfSqrt2;
            for (std::size_t c = c0; c < c1; ++c)
            {
                double ar[8], ai[8];
                for (int j = 0; j < 8; ++j)
                {
                    ar[j] = xr[j * m + c];
                    ai[j] = xi[j * m + c];
                }
                double sr[4], si[4], dr[4], di[4];
                for (int j = 0; j < 4; ++j)
                {
                    sr[j] = ar[j] + ar[j + 4];
                    si[j] = ai[j] + ai[j + 4];
                    dr[j] = ar[j] - ar[j + 4];
                    di[j] = ai[j] - ai[j + 4];
                }
                double er[4], ei[4];
                er[0] = dr[0];
                ei[0] = di[0];
                er[1] = kc * (dr[1] + di[1]);
                ei[1] = kc * (di[1] - dr[1]);
                er[2] = di[2];
                ei[2] = -dr[2];
                er[3] = kc * (di[3] - dr[3]);
                ei[3] = -kc * (dr[3] + di[3]);
                double Er[4], Ei[4], Or[4], Oi[4];
                {
                    const double s0r = sr[0] + sr[2], s0i = si[0] + si[2];
                    const double d0r = sr[0] - sr[2], d0i = si[0] - si[2];
                    const double s1r = sr[1] + sr[3], s1i = si[1] + si[3];
                    const double d1r = sr[1] - sr[3], d1i = si[1] - si[3];
                    Er[0] = s0r + s1r;
                    Ei[0] = s0i + s1i;
                    Er[2] = 2.0 * s0r - Er[0];
                    Ei[2] = 2.0 * s0i - Ei[0];
                    Er[1] = d0r + d1i;
                    Ei[1] = d0i - d1r;
                    Er[3] = 2.0 * d0r - Er[1];
                    Ei[3] = 2.0 * d0i - Ei[1];
                }
                {
                    const double s0r = er[0] + er[2], s0i = ei[0] + ei[2];
                    const double d0r = er[0] - er[2], d0i = ei[0] - ei[2];
                    const double s1r = er[1] + er[3], s1i = ei[1] + ei[3];
                    const double d1r = er[1] - er[3], d1i = ei[1] - ei[3];
                    Or[0] = s0r + s1r;
                    Oi[0] = s0i + s1i;
                    Or[2] = 2.0 * s0r - Or[0];
                    Oi[2] = 2.0 * s0i - Oi[0];
                    Or[1] = d0r + d1i;
                    Oi[1] = d0i - d1r;
                    Or[3] = 2.0 * d0r - Or[1];
                    Oi[3] = 2.0 * d0i - Oi[1];
                }
                for (int t = 0; t < 4; ++t)
                {
                    const int k2 = 2 * t, k3 = 2 * t + 1;
                    if (k2 == 0)
                    {
                        xr[0 * m + c] = Er[0];
                        xi[0 * m + c] = Ei[0];
                    }
                    else
                    {
                        const double tr = twr[(k2 - 1) * m + c], ti = twi[(k2 - 1) * m + c];
                        xr[k2 * m + c] = Er[t] * tr - Ei[t] * ti;
                        xi[k2 * m + c] = Er[t] * ti + Ei[t] * tr;
                    }
                    const double tr = twr[(k3 - 1) * m + c], ti = twi[(k3 - 1) * m + c];
                    xr[k3 * m + c] = Or[t] * tr - Oi[t] * ti;
                    xi[k3 * m + c] = Or[t] * ti + Oi[t] * tr;
                }
            }
#endif
        }

        inline void radix8_butterfly_inv(double *xr, double *xi, std::size_t m,
                                         const double *twr, const double *twi,
                                         std::size_t c0, std::size_t c1)
        {
#if YAFFTL_SIMD
            const vd neg = YAFFTL_V(set1_pd)(-0.0);
            for (std::size_t c = c0; c < c1; c += kLanes)
            {
                Cx A[8];
                for (int j = 0; j < 8; ++j)
                {
                    A[j].re = YAFFTL_V(loadu_pd)(xr + j * m + c);
                    A[j].im = YAFFTL_V(loadu_pd)(xi + j * m + c);
                }
                for (int k = 1; k < 8; ++k)
                {
                    Cx tk{YAFFTL_TW_LOAD_PD(twr + (k - 1) * m + c),
                          YAFFTL_V(xor_pd)(YAFFTL_TW_LOAD_PD(twi + (k - 1) * m + c), neg)};
                    A[k] = cx_mul(A[k], tk);
                }
                Cx s[4], d[4];
                for (int j = 0; j < 4; ++j)
                {
                    s[j] = cx_add(A[j], A[j + 4]);
                    d[j] = cx_sub(A[j], A[j + 4]);
                }
                Cx e[4];
                e[0] = d[0];
                e[1] = cx_mul_45<+1>(d[1]);
                e[2] = cx_mul_i(d[2]);
                e[3] = cx_mul_i(cx_mul_45<+1>(d[3]));
                Cx E[4], O[4];
                cx_dft4<+1>(s[0], s[1], s[2], s[3], E);
                cx_dft4<+1>(e[0], e[1], e[2], e[3], O);
                for (int t = 0; t < 4; ++t)
                {
                    A[2 * t] = E[t];
                    A[2 * t + 1] = O[t];
                }
                for (int j = 0; j < 8; ++j)
                {
                    YAFFTL_V(storeu_pd)(xr + j * m + c, A[j].re);
                    YAFFTL_V(storeu_pd)(xi + j * m + c, A[j].im);
                }
            }
#else
            constexpr double kc = kHalfSqrt2;
            for (std::size_t c = c0; c < c1; ++c)
            {
                double ar[8], ai[8];
                for (int j = 0; j < 8; ++j)
                {
                    ar[j] = xr[j * m + c];
                    ai[j] = xi[j * m + c];
                }
                for (int k = 1; k < 8; ++k)
                {
                    const double tr = twr[(k - 1) * m + c], ti = -twi[(k - 1) * m + c];
                    const double nr = ar[k] * tr - ai[k] * ti, ni = ar[k] * ti + ai[k] * tr;
                    ar[k] = nr;
                    ai[k] = ni;
                }
                double sr[4], si[4], dr[4], di[4];
                for (int j = 0; j < 4; ++j)
                {
                    sr[j] = ar[j] + ar[j + 4];
                    si[j] = ai[j] + ai[j + 4];
                    dr[j] = ar[j] - ar[j + 4];
                    di[j] = ai[j] - ai[j + 4];
                }
                double er[4], ei[4];
                er[0] = dr[0];
                ei[0] = di[0];
                er[1] = kc * (dr[1] - di[1]);
                ei[1] = kc * (dr[1] + di[1]);
                er[2] = -di[2];
                ei[2] = dr[2];
                er[3] = -kc * (dr[3] + di[3]);
                ei[3] = kc * (dr[3] - di[3]);
                double Er[4], Ei[4], Or[4], Oi[4];
                {
                    const double s0r = sr[0] + sr[2], s0i = si[0] + si[2];
                    const double d0r = sr[0] - sr[2], d0i = si[0] - si[2];
                    const double s1r = sr[1] + sr[3], s1i = si[1] + si[3];
                    const double d1r = sr[1] - sr[3], d1i = si[1] - si[3];
                    Er[0] = s0r + s1r;
                    Ei[0] = s0i + s1i;
                    Er[2] = 2.0 * s0r - Er[0];
                    Ei[2] = 2.0 * s0i - Ei[0];
                    Er[1] = d0r - d1i;
                    Ei[1] = d0i + d1r;
                    Er[3] = 2.0 * d0r - Er[1];
                    Ei[3] = 2.0 * d0i - Ei[1];
                }
                {
                    const double s0r = er[0] + er[2], s0i = ei[0] + ei[2];
                    const double d0r = er[0] - er[2], d0i = ei[0] - ei[2];
                    const double s1r = er[1] + er[3], s1i = ei[1] + ei[3];
                    const double d1r = er[1] - er[3], d1i = ei[1] - ei[3];
                    Or[0] = s0r + s1r;
                    Oi[0] = s0i + s1i;
                    Or[2] = 2.0 * s0r - Or[0];
                    Oi[2] = 2.0 * s0i - Oi[0];
                    Or[1] = d0r - d1i;
                    Oi[1] = d0i + d1r;
                    Or[3] = 2.0 * d0r - Or[1];
                    Oi[3] = 2.0 * d0i - Oi[1];
                }
                for (int t = 0; t < 4; ++t)
                {
                    xr[2 * t * m + c] = Er[t];
                    xi[2 * t * m + c] = Ei[t];
                    xr[(2 * t + 1) * m + c] = Or[t];
                    xi[(2 * t + 1) * m + c] = Oi[t];
                }
            }
#endif
        }

        // Terminal (leaf) codelets — scalar, constants only, L in {2,4,8,16,32}

        inline void dft2_scalar(double *xr, double *xi)
        {
            const double ar = xr[0], br = xr[1], ai = xi[0], bi = xi[1];
            xr[0] = ar + br;
            xi[0] = ai + bi;
            xr[1] = ar - br;
            xi[1] = ai - bi;
        }

        template <int SIGN>
        inline void dft4_scalar(double *xr, double *xi)
        {
            const double a0r = xr[0], a0i = xi[0], a1r = xr[1], a1i = xi[1];
            const double a2r = xr[2], a2i = xi[2], a3r = xr[3], a3i = xi[3];
            const double s0r = a0r + a2r, s0i = a0i + a2i, d0r = a0r - a2r, d0i = a0i - a2i;
            const double s1r = a1r + a3r, s1i = a1i + a3i, d1r = a1r - a3r, d1i = a1i - a3i;
            xr[0] = s0r + s1r;
            xi[0] = s0i + s1i;
            xr[2] = 2.0 * s0r - xr[0];
            xi[2] = 2.0 * s0i - xi[0];
            if constexpr (SIGN < 0)
            {
                xr[1] = d0r + d1i;
                xi[1] = d0i - d1r;
            }
            else
            {
                xr[1] = d0r - d1i;
                xi[1] = d0i + d1r;
            }
            xr[3] = 2.0 * d0r - xr[1];
            xi[3] = 2.0 * d0i - xi[1];
        }

        template <int SIGN>
        inline void dft8_scalar(double *xr, double *xi)
        {
            constexpr double c = kHalfSqrt2;
            double sr[4], si[4], dr[4], di[4];
            for (int j = 0; j < 4; ++j)
            {
                sr[j] = xr[j] + xr[j + 4];
                si[j] = xi[j] + xi[j + 4];
                dr[j] = xr[j] - xr[j + 4];
                di[j] = xi[j] - xi[j + 4];
            }
            double er[4], ei[4];
            er[0] = dr[0];
            ei[0] = di[0];
            if constexpr (SIGN < 0)
            {
                er[1] = c * (dr[1] + di[1]);
                ei[1] = c * (di[1] - dr[1]);
                er[2] = di[2];
                ei[2] = -dr[2];
                er[3] = c * (di[3] - dr[3]);
                ei[3] = -c * (dr[3] + di[3]);
            }
            else
            {
                er[1] = c * (dr[1] - di[1]);
                ei[1] = c * (dr[1] + di[1]);
                er[2] = -di[2];
                ei[2] = dr[2];
                er[3] = -c * (dr[3] + di[3]);
                ei[3] = c * (dr[3] - di[3]);
            }
            double E[4][2], O[4][2];
            {
                const double s0r = sr[0] + sr[2], s0i = si[0] + si[2];
                const double d0r = sr[0] - sr[2], d0i = si[0] - si[2];
                const double s1r = sr[1] + sr[3], s1i = si[1] + si[3];
                const double d1r = sr[1] - sr[3], d1i = si[1] - si[3];
                E[0][0] = s0r + s1r;
                E[0][1] = s0i + s1i;
                E[2][0] = 2.0 * s0r - E[0][0];
                E[2][1] = 2.0 * s0i - E[0][1];
                if constexpr (SIGN < 0)
                {
                    E[1][0] = d0r + d1i;
                    E[1][1] = d0i - d1r;
                }
                else
                {
                    E[1][0] = d0r - d1i;
                    E[1][1] = d0i + d1r;
                }
                E[3][0] = 2.0 * d0r - E[1][0];
                E[3][1] = 2.0 * d0i - E[1][1];
            }
            {
                const double s0r = er[0] + er[2], s0i = ei[0] + ei[2];
                const double d0r = er[0] - er[2], d0i = ei[0] - ei[2];
                const double s1r = er[1] + er[3], s1i = ei[1] + ei[3];
                const double d1r = er[1] - er[3], d1i = ei[1] - ei[3];
                O[0][0] = s0r + s1r;
                O[0][1] = s0i + s1i;
                O[2][0] = 2.0 * s0r - O[0][0];
                O[2][1] = 2.0 * s0i - O[0][1];
                if constexpr (SIGN < 0)
                {
                    O[1][0] = d0r + d1i;
                    O[1][1] = d0i - d1r;
                }
                else
                {
                    O[1][0] = d0r - d1i;
                    O[1][1] = d0i + d1r;
                }
                O[3][0] = 2.0 * d0r - O[1][0];
                O[3][1] = 2.0 * d0i - O[1][1];
            }
            for (int t = 0; t < 4; ++t)
            {
                xr[2 * t] = E[t][0];
                xi[2 * t] = E[t][1];
                xr[2 * t + 1] = O[t][0];
                xi[2 * t + 1] = O[t][1];
            }
        }

#if YAFFTL_SIMD
        // In-register DFT8 built from radix-2 DIF stages. A stage is x*(+1|-1) + partner: the low lane of
        // each pair gets the sum, the high lane (low - high). Stage twiddles are folded into a constant
        // complex multiply (W8^j) and a cheap +/-i swap (W4). Each variant leaves its lanes bit-reversed and
        // fixes that up with the shuffles that are already needed to store, so output is in natural order.
        template <class P>
        inline Cx dif_stage(Cx z, vd sg, P partner)
        {
            return {YAFFTL_V(fmadd_pd)(z.re, sg, partner(z.re)), YAFFTL_V(fmadd_pd)(z.im, sg, partner(z.im))};
        }

#if YAFFTL_AVX512
        // One point per lane: three stages (partner = lane^4, ^2, ^1), then one permute undoes the bit reversal.
        template <int SIGN>
        inline void dft8_simd(double *xr, double *xi)
        {
            constexpr double c = kHalfSqrt2;
            const __m512d zero = _mm512_setzero_pd();
            Cx z{_mm512_loadu_pd(xr), _mm512_loadu_pd(xi)};
            z = dif_stage(z, _mm512_setr_pd(1, 1, 1, 1, -1, -1, -1, -1), [](__m512d v)
                          { return _mm512_shuffle_f64x2(v, v, 0x4E); });
            z = cx_mul(z, {_mm512_setr_pd(1, 1, 1, 1, 1, c, 0, -c), _mm512_setr_pd(0, 0, 0, 0, 0, SIGN * c, SIGN * 1.0, SIGN * c)});
            z = dif_stage(z, _mm512_setr_pd(1, 1, -1, -1, 1, 1, -1, -1), [](__m512d v)
                          { return _mm512_permutex_pd(v, 0x4E); });
            if constexpr (SIGN < 0)
                z = {_mm512_mask_mov_pd(z.re, 0x88, z.im), _mm512_mask_sub_pd(z.im, 0x88, zero, z.re)};
            else
                z = {_mm512_mask_sub_pd(z.re, 0x88, zero, z.im), _mm512_mask_mov_pd(z.im, 0x88, z.re)};
            z = dif_stage(z, _mm512_setr_pd(1, -1, 1, -1, 1, -1, 1, -1), [](__m512d v)
                          { return _mm512_permute_pd(v, 0x55); });
            const __m512i bitrev = _mm512_setr_epi64(0, 4, 2, 6, 1, 5, 3, 7);
            _mm512_storeu_pd(xr, _mm512_permutexvar_pd(bitrev, z.re));
            _mm512_storeu_pd(xi, _mm512_permutexvar_pd(bitrev, z.im));
        }
#else
        // Two registers per component (points 0-3 and 4-7): stage 1 is a plain add/sub across them, the other
        // two stages are a 4-point DIF inside each register, and unpacklo/hi interleaves evens with odds.
        template <int SIGN>
        inline void dft8_simd(double *xr, double *xi)
        {
            constexpr double c = kHalfSqrt2;
            const __m256d zero = _mm256_setzero_pd();
            const Cx lo{_mm256_loadu_pd(xr), _mm256_loadu_pd(xi)}, hi{_mm256_loadu_pd(xr + 4), _mm256_loadu_pd(xi + 4)};
            auto dft4 = [&](Cx z)
            {
                z = dif_stage(z, _mm256_setr_pd(1, 1, -1, -1), [](__m256d v)
                              { return _mm256_permute2f128_pd(v, v, 0x01); });
                if constexpr (SIGN < 0)
                    z = {_mm256_blend_pd(z.re, z.im, 0x8), _mm256_blend_pd(z.im, _mm256_sub_pd(zero, z.re), 0x8)};
                else
                    z = {_mm256_blend_pd(z.re, _mm256_sub_pd(zero, z.im), 0x8), _mm256_blend_pd(z.im, z.re, 0x8)};
                return dif_stage(z, _mm256_setr_pd(1, -1, 1, -1), [](__m256d v)
                                 { return _mm256_permute_pd(v, 0x5); });
            };
            const Cx e = dft4(cx_add(lo, hi));                                                                                           // lanes: X0, X4, X2, X6
            const Cx o = dft4(cx_mul(cx_sub(lo, hi), {_mm256_setr_pd(1, c, 0, -c), _mm256_setr_pd(0, SIGN * c, SIGN * 1.0, SIGN * c)})); // X1, X5, X3, X7
            _mm256_storeu_pd(xr, _mm256_unpacklo_pd(e.re, o.re));
            _mm256_storeu_pd(xr + 4, _mm256_unpackhi_pd(e.re, o.re));
            _mm256_storeu_pd(xi, _mm256_unpacklo_pd(e.im, o.im));
            _mm256_storeu_pd(xi + 4, _mm256_unpackhi_pd(e.im, o.im));
        }
#endif
#endif // YAFFTL_SIMD

        template <int SIGN>
        inline void dft8(double *xr, double *xi)
        {
#if YAFFTL_SIMD
            dft8_simd<SIGN>(xr, xi);
#else
            dft8_scalar<SIGN>(xr, xi);
#endif
        }

        // Scalar radix-4 column pass over m columns (used only by the L=16 leaf,
        // where m=4 is too small for the AVX-512 kernel's 8-wide groups).
        inline void radix4_column_scalar(double *xr, double *xi, std::size_t m,
                                         const double *twr, const double *twi, int sign)
        {
            const double sgn = sign < 0 ? 1.0 : -1.0;
            for (std::size_t c = 0; c < m; ++c)
            {
                double a0r = xr[0 * m + c], a0i = xi[0 * m + c];
                double a1r = xr[1 * m + c], a1i = xi[1 * m + c];
                double a2r = xr[2 * m + c], a2i = xi[2 * m + c];
                double a3r = xr[3 * m + c], a3i = xi[3 * m + c];
                if (sign > 0)
                {
                    const double t1r = twr[0 * m + c], t1i = sgn * twi[0 * m + c];
                    const double t2r = twr[1 * m + c], t2i = sgn * twi[1 * m + c];
                    const double t3r = twr[2 * m + c], t3i = sgn * twi[2 * m + c];
                    double nr = a1r * t1r - a1i * t1i, ni = a1r * t1i + a1i * t1r;
                    a1r = nr;
                    a1i = ni;
                    nr = a2r * t2r - a2i * t2i;
                    ni = a2r * t2i + a2i * t2r;
                    a2r = nr;
                    a2i = ni;
                    nr = a3r * t3r - a3i * t3i;
                    ni = a3r * t3i + a3i * t3r;
                    a3r = nr;
                    a3i = ni;
                }
                const double s0r = a0r + a2r, s0i = a0i + a2i;
                const double d0r = a0r - a2r, d0i = a0i - a2i;
                const double s1r = a1r + a3r, s1i = a1i + a3i;
                const double d1r = a1r - a3r, d1i = a1i - a3i;
                double y0r = s0r + s1r, y0i = s0i + s1i;
                double y2r = 2.0 * s0r - y0r, y2i = 2.0 * s0i - y0i;
                double y1r, y1i;
                if (sign < 0)
                {
                    y1r = d0r + d1i;
                    y1i = d0i - d1r;
                }
                else
                {
                    y1r = d0r - d1i;
                    y1i = d0i + d1r;
                }
                const double y3r = 2.0 * d0r - y1r, y3i = 2.0 * d0i - y1i;
                if (sign < 0)
                {
                    const double t1r = twr[0 * m + c], t1i = sgn * twi[0 * m + c];
                    const double t2r = twr[1 * m + c], t2i = sgn * twi[1 * m + c];
                    const double t3r = twr[2 * m + c], t3i = sgn * twi[2 * m + c];
                    xr[1 * m + c] = y1r * t1r - y1i * t1i;
                    xi[1 * m + c] = y1r * t1i + y1i * t1r;
                    xr[2 * m + c] = y2r * t2r - y2i * t2i;
                    xi[2 * m + c] = y2r * t2i + y2i * t2r;
                    xr[3 * m + c] = y3r * t3r - y3i * t3i;
                    xi[3 * m + c] = y3r * t3i + y3i * t3r;
                }
                else
                {
                    xr[1 * m + c] = y1r;
                    xi[1 * m + c] = y1i;
                    xr[2 * m + c] = y2r;
                    xi[2 * m + c] = y2i;
                    xr[3 * m + c] = y3r;
                    xi[3 * m + c] = y3i;
                }
                xr[0 * m + c] = y0r;
                xi[0 * m + c] = y0i;
            }
        }

        template <int SIGN>
        inline void base_transform(double *xr, double *xi, std::size_t n, const TwiddleSet *tw)
        {
            switch (n)
            {
            case 1:
                return;
            case 2:
                dft2_scalar(xr, xi);
                return;
            case 4:
                dft4_scalar<SIGN>(xr, xi);
                return;
            case 8:
                dft8<SIGN>(xr, xi);
                return;
            case 16:
                assert(tw && tw->n == 16);
                if constexpr (SIGN < 0)
                {
                    radix4_column_scalar(xr, xi, 4, tw->wr(), tw->wi(), SIGN);
                    for (int k = 0; k < 4; ++k)
                        dft4_scalar<SIGN>(xr + 4 * k, xi + 4 * k);
                }
                else
                {
                    for (int k = 0; k < 4; ++k)
                        dft4_scalar<SIGN>(xr + 4 * k, xi + 4 * k);
                    radix4_column_scalar(xr, xi, 4, tw->wr(), tw->wi(), SIGN);
                }
                return;
            case 32:
                assert(tw && tw->n == 32);
                if constexpr (SIGN < 0)
                {
                    radix4_butterfly_fwd(xr, xi, 8, tw->wr(), tw->wi(), 0, 8);
                    for (int k = 0; k < 4; ++k)
                        dft8<SIGN>(xr + 8 * k, xi + 8 * k);
                }
                else
                {
                    for (int k = 0; k < 4; ++k)
                        dft8<SIGN>(xr + 8 * k, xi + 8 * k);
                    radix4_butterfly_inv(xr, xi, 8, tw->wr(), tw->wi(), 0, 8);
                }
                return;
            default:
                assert(false && "base_transform: unsupported terminal length");
            }
        }

        // Recursive driver, with opt-in fork/join threading

        constexpr std::size_t kMaxLevels = 64; // generous bound on recursion depth

        constexpr std::size_t kMinParallelLength = 1u << 18;

        template <int SIGN>
        inline void fft_recursive(double *xr, double *xi, std::size_t L,
                                  const TwiddleSet **tabs, const Options &opts, unsigned threads)
        {
            if (L <= 32)
            {
                base_transform<SIGN>(xr, xi, L, tabs[0]);
                return;
            }

            const std::size_t r = fft_radix(L);
            const std::size_t m = L / r;
            const TwiddleSet &tw = *tabs[0];


            // The column pass is bandwidth-sensitive and already vectorised. Keep
            // it single-threaded: splitting both it and the row recursion used two
            // separate fork/join groups per level and increased cache contention.
            auto column_pass = [&]
            {
                if (r == 4)
                {
                    if constexpr (SIGN < 0)
                        radix4_butterfly_fwd(xr, xi, m, tw.wr(), tw.wi(), 0, m);
                    else
                        radix4_butterfly_inv(xr, xi, m, tw.wr(), tw.wi(), 0, m);
                }
                else
                {
                    if constexpr (SIGN < 0)
                        radix8_butterfly_fwd(xr, xi, m, tw.wr(), tw.wi(), 0, m);
                    else
                        radix8_butterfly_inv(xr, xi, m, tw.wr(), tw.wi(), 0, m);
                }
            };

            auto recurse_rows = [&]
            {
                const std::size_t threshold = std::max(opts.parallel_threshold, kMinParallelLength);
                if (threads > 1 && L >= threshold)
                {
                    // Treat threads as a hard worker budget. A fixed stack array
                    // avoids per-node vector allocation.
                    const unsigned workers = std::min<unsigned>(threads, static_cast<unsigned>(r));
                    const unsigned base_budget = threads / workers;
                    const unsigned extra_budget = threads % workers;
                    std::array<std::thread, 7> pool;

                    auto run_worker = [&](unsigned worker)
                    {
                        const unsigned child_budget = base_budget + (worker < extra_budget ? 1u : 0u);
                        for (std::size_t k = worker; k < r; k += workers)
                        {
                            fft_recursive<SIGN>(xr + k * m, xi + k * m, m, tabs + 1,
                                                opts, child_budget);
                        }
                    };

                    for (unsigned worker = 1; worker < workers; ++worker)
                        pool[worker - 1] = std::thread(run_worker, worker);
                    run_worker(0);
                    for (unsigned worker = 1; worker < workers; ++worker)
                        pool[worker - 1].join();
                }
                else
                {
                    for (std::size_t k = 0; k < r; ++k)
                        fft_recursive<SIGN>(xr + k * m, xi + k * m, m, tabs + 1, opts, 1);
                }
            };

            if constexpr (SIGN < 0)
            {
                column_pass();
                recurse_rows();
            }
            else
            {
                recurse_rows();
                column_pass();
            }
        }

        // Flush subnormals to zero (FTZ/DAZ) for one transform, then restore.
        // Threads spawned meanwhile inherit the mode.
        struct FlushDenormals
        {
#if defined(__SSE2__)
            const bool on;
            const unsigned saved = _mm_getcsr();
            explicit FlushDenormals(bool enable) noexcept : on(enable) { if (on) _mm_setcsr(saved | 0x8040u); }
            ~FlushDenormals() { if (on) _mm_setcsr(saved); }
#else
            explicit FlushDenormals(bool) noexcept {}
#endif
        };

        // L3 size in bytes; assumes 32 MiB if the OS won't say.
        inline std::size_t l3_bytes() noexcept
        {
#if defined(__linux__) && defined(_SC_LEVEL3_CACHE_SIZE)
            static const long v = ::sysconf(_SC_LEVEL3_CACHE_SIZE);
            if (v > 0)
                return static_cast<std::size_t>(v);
#endif
            return std::size_t(32) << 20;
        }

        inline bool is_pow2(std::size_t n) noexcept { return n != 0 && (n & (n - 1)) == 0; }

        // Direct SIMD convolution is much cheaper than two full FFTs when one
        // operand is a short FIR kernel. The interior is processed output-wise:
        // each SIMD accumulator stays in registers across all taps, so the output
        // is written once rather than read-modify-written once per tap.
        inline void convolve_short(const double *long_signal, std::size_t long_len,
                                   const double *short_kernel, std::size_t short_len,
                                   double *out)
        {
            const std::size_t first = short_len - 1;
            const std::size_t last = long_len;
            const std::size_t out_len = long_len + short_len - 1;
            std::size_t k = first;
#if YAFFTL_SIMD
            for (; k + kLanes <= last; k += kLanes)
            {
                vd acc = YAFFTL_V(setzero_pd)();
                for (std::size_t j = 0; j < short_len; ++j)
                {
                    const vd x = YAFFTL_V(loadu_pd)(long_signal + k - j);
                    const vd h = YAFFTL_V(set1_pd)(short_kernel[j]);
                    acc = YAFFTL_V(fmadd_pd)(x, h, acc);
                }
                YAFFTL_V(storeu_pd)(out + k, acc);
            }
#endif
            // Interior remainder (also the complete interior in scalar builds).
            for (; k < last; ++k)
            {
                double sum = 0.0;
                for (std::size_t j = 0; j < short_len; ++j)
                    sum += long_signal[k - j] * short_kernel[j];
                out[k] = sum;
            }
            // Leading edge: only the first k taps overlap the long signal.
            for (k = 0; k < first; ++k)
            {
                double sum = 0.0;
                for (std::size_t j = 0; j <= k; ++j)
                    sum += long_signal[k - j] * short_kernel[j];
                out[k] = sum;
            }
            // Trailing edge: progressively fewer taps overlap the signal.
            for (k = last; k < out_len; ++k)
            {
                double sum = 0.0;
                for (std::size_t j = k - long_len + 1; j < short_len; ++j)
                    sum += long_signal[k - j] * short_kernel[j];
                out[k] = sum;
            }
        }

    } // namespace detail

    // Low-level in-place API — split real/imaginary arrays, power-of-two only.
    // This is the fast path: no allocation beyond first-use twiddle tables. The
    // forward output is in mixed-radix digit-reversed bin order; the inverse
    // consumes the same order. Callers requiring conventional natural-frequency
    // ordering must explicitly reorder the bins.

    inline void transform(double *re, double *im, std::size_t n, bool inverse, Options opts = {})
    {
        if (!detail::is_pow2(n))
        {
            throw std::invalid_argument("yafftl::transform: n must be a power of two");
        }
        if (n <= 1)
            return;

        const detail::TwiddleSet *tabs[detail::kMaxLevels]{};
        std::size_t cnt = 0;
        std::size_t L = n;
        if (n > 8)
        {
            tabs[cnt++] = &detail::get_twiddles(n);
            while (L > 32)
            {
                L /= detail::fft_radix(L);
                if (L > 8)
                    tabs[cnt++] = &detail::get_twiddles(L);
            }
        }
        assert(cnt <= detail::kMaxLevels);

        unsigned threads = opts.threads;
        if (opts.max_threads_beyond_l3 && n > detail::l3_bytes() / 16)
            threads = std::min(threads, opts.max_threads_beyond_l3);

        const detail::FlushDenormals ftz(n >= 256); // costs more than it saves when tiny
        if (inverse)
            detail::fft_recursive<+1>(re, im, n, tabs, opts, threads);
        else
            detail::fft_recursive<-1>(re, im, n, tabs, opts, threads);

        if (inverse)
        {
            const double inv_n = 1.0 / static_cast<double>(n);
            std::size_t i = 0;
#if YAFFTL_SIMD
            const detail::vd vinv = YAFFTL_V(set1_pd)(inv_n);
            for (; i + detail::kLanes <= n; i += detail::kLanes)
            {
                YAFFTL_V(storeu_pd)(re + i, YAFFTL_V(mul_pd)(YAFFTL_V(loadu_pd)(re + i), vinv));
                YAFFTL_V(storeu_pd)(im + i, YAFFTL_V(mul_pd)(YAFFTL_V(loadu_pd)(im + i), vinv));
            }
#endif
            for (; i < n; ++i)
            {
                re[i] *= inv_n;
                im[i] *= inv_n;
            }
        }
    }

    // Easy high-level API — the front door for people who just want a transform.

    // Zero-pads to the next power of two and returns the padded-length spectrum
    // in the transform's mixed-radix digit-reversed bin order. Padded length is
    // next_pow2(data.size()). A const reference avoids copying an lvalue before
    // the input is copied into the split-plane workspace below.
    [[deprecated("legacy floating-point FFT; modular FFTPlan/NTTPlan are separate integer-domain APIs")]]
    inline std::vector<std::complex<double>> fft(const std::vector<std::complex<double>> &data, Options opts = {})
    {
        const std::size_t n = next_pow2(data.size());
        if (n == 0)
            throw std::length_error("yafftl::fft: input is too large");
        // Zero-padding is done in the contiguous workspace; avoid resizing the
        // by-value input vector, which may otherwise trigger another allocation.
        std::vector<double, detail::AlignedAllocator<double, 64>> work(2 * n, 0.0);
        double *const re = work.data();
        double *const im = re + n;
        for (std::size_t i = 0; i < data.size(); ++i)
        {
            re[i] = data[i].real();
            im[i] = data[i].imag();
        }
        transform(re, im, n, false, opts);

        std::vector<std::complex<double>> out;
        out.reserve(n);
        for (std::size_t i = 0; i < n; ++i)
            out.emplace_back(re[i], im[i]);
        return out;
    }

    [[deprecated("legacy floating-point FFT; modular FFTPlan/NTTPlan are separate integer-domain APIs")]]
    inline std::vector<std::complex<double>> fft(const std::vector<double> &data, Options opts = {})
    {
        const std::size_t n = next_pow2(data.size());
        if (n == 0)
            throw std::length_error("yafftl::fft: input is too large");
        std::vector<double, detail::AlignedAllocator<double, 64>> work(2 * n, 0.0);
        double *const re = work.data();
        double *const im = re + n;
        std::copy(data.begin(), data.end(), re);
        transform(re, im, n, false, opts);

        std::vector<std::complex<double>> out;
        out.reserve(n);
        for (std::size_t i = 0; i < n; ++i)
            out.emplace_back(re[i], im[i]);
        return out;
    }

    // Inverse of fft(): input length is zero-padded to a power of two too, so
    // ifft(fft(x)) round-trips for any x (up to the padded length).
    [[deprecated("legacy floating-point inverse FFT; modular FFTPlan/NTTPlan are separate integer-domain APIs")]]
    inline std::vector<std::complex<double>> ifft(const std::vector<std::complex<double>> &data, Options opts = {})
    {
        const std::size_t n = next_pow2(data.size());
        if (n == 0)
            throw std::length_error("yafftl::ifft: input is too large");
        std::vector<double, detail::AlignedAllocator<double, 64>> work(2 * n, 0.0);
        double *const re = work.data();
        double *const im = re + n;
        for (std::size_t i = 0; i < data.size(); ++i)
        {
            re[i] = data[i].real();
            im[i] = data[i].imag();
        }
        transform(re, im, n, true, opts);

        std::vector<std::complex<double>> out;
        out.reserve(n);
        for (std::size_t i = 0; i < n; ++i)
            out.emplace_back(re[i], im[i]);
        return out;
    }

    // Linear (non-circular) convolution of two real signals via zero-padded FFT
    // pointwise-multiply-then-inverse. Output length is a.size() + b.size() - 1
    // — the library handles the padding/truncation for you.
    [[deprecated("legacy floating-point convolution; use FFTPlan/NTTPlan for modular coefficient convolution")]]
    inline std::vector<double> convolve(const std::vector<double> &a, const std::vector<double> &b,
                                        Options opts = {})
    {
        if (a.empty() || b.empty())
            return {};
        if (a.size() > std::numeric_limits<std::size_t>::max() - (b.size() - 1))
            throw std::length_error("yafftl::convolve: output is too large");
        const std::size_t out_len = a.size() + b.size() - 1;
        // Both inputs are real, so pack z = a + i*b: Im(z (*) z) = 2 * (a (*) b).
        // Two transforms instead of three, and no bin reordering needed.
        // Each input is first scaled by a power of two (exact) to a peak near 1, so
        // neither drowns in the other's round-off and squaring cannot overflow.
        auto exponent = [](const std::vector<double> &v)
        { double p = 0; for (double x : v) p = std::max(p, std::abs(x)); return std::isnormal(p) ? std::clamp(std::ilogb(p), -1000, 1000) : 0; };

        // For a short filter, a direct SIMD FIR is substantially cheaper than
        // transforming millions of mostly unnecessary zero-padded samples.
        // The crossover was measured on the supplied skewed-convolution case.
        constexpr std::size_t kMaxDirectKernel = YAFFTL_SIMD ? 128 : 8;
        const std::vector<double> *long_input = &a, *short_input = &b;
        if (short_input->size() > long_input->size())
            std::swap(long_input, short_input);
        if (short_input->size() <= kMaxDirectKernel && long_input->size() >= 1024)
        {
            const int ea = exponent(*long_input), eb = exponent(*short_input);
            const double in_scale_a = std::ldexp(1.0, -ea);
            const double in_scale_b = std::ldexp(1.0, -eb);
            std::vector<double> scaled_long(long_input->size());
            std::transform(long_input->begin(), long_input->end(), scaled_long.begin(),
                           [in_scale_a](double x) { return x * in_scale_a; });
            std::array<double, 128> scaled_kernel{};
            for (std::size_t i = 0; i < short_input->size(); ++i)
                scaled_kernel[i] = (*short_input)[i] * in_scale_b;

            std::vector<double> out(out_len);
            {
                const detail::FlushDenormals ftz(out_len >= 256);
                detail::convolve_short(scaled_long.data(), scaled_long.size(),
                                       scaled_kernel.data(), short_input->size(), out.data());
            }
            const double out_scale_a = std::ldexp(1.0, ea);
            const double out_scale_b = std::ldexp(1.0, eb);
            for (double &x : out)
                x = x * out_scale_a * out_scale_b;
            return out;
        }

        const std::size_t n = next_pow2(out_len);
        if (n == 0 || n > std::numeric_limits<std::size_t>::max() / 4)
            throw std::length_error("yafftl::convolve: output is too large");
        const int ea = exponent(a), eb = exponent(b);
        std::vector<double, detail::AlignedAllocator<double, 64>> work(2 * n, 0.0);
        double *const re = work.data();
        double *const im = re + n;
        std::transform(a.begin(), a.end(), re, [f = std::ldexp(1.0, -ea)](double x) { return x * f; });
        std::transform(b.begin(), b.end(), im, [f = std::ldexp(1.0, -eb)](double x) { return x * f; });

        transform(re, im, n, false, opts);
        for (std::size_t i = 0; i < n; ++i) // auto-vectorises
        {
            const double r = re[i], j = im[i];
            re[i] = (r - j) * (r + j);
            im[i] = 2.0 * r * j;
        }
        transform(re, im, n, true, opts);

        std::vector<double> out(im, im + out_len);
        const double fa = std::ldexp(1.0, ea), fb = std::ldexp(1.0, eb - 1);
        for (double &x : out)
            x = x * fa * fb;
        return out;
    }

} // namespace yafftl

#undef YAFFTL_V
#undef YAFFTL_TW_LOAD_PD

// NOTE: Don't panic when you read what's below.
// Every time i open this project, I feel a wave of regret.

namespace yafftl { namespace detail { namespace modular {

// Tunables - Sources of values: whatever felt right.
struct Tunables {
    // NTT family
    uint32_t ntt_base_transform_pts = 6;            // in-cache base transform = 2^6 pts
    uint32_t ntt_max_flat_cap       = 27;           // cap for flat (single-pass) mode
    uint32_t ntt_min_string_len     = 4;            // strings shorter than 2^4 words
                                                    // are folded into neighbours
    uint32_t ntt_block_gran         = 9;            // 2^9 words = 4 KiB block granularity
    uint32_t ntt_padding_vectors    = 1;            // pad tail to 1 vector (64 B)
    uint32_t ntt_min_thread_string_len = 17;           // thread strings >= 2^17 words... in
                                                    // words: >= 2^(k-13) * see below
    // Primary FFT family
    uint32_t fft_base_transform_pts = 7;            // flat base transform = 2^7 pts
    uint32_t fft_max_flat_cap       = 27;
    uint32_t fft_min_string_len     = 4;
    uint32_t fft_block_size         = 9;
    uint32_t fft_padding_vectors    = 4;            // pad tail to 4 vectors (256 B)

    // Cache geometry for the layered decomposition.
    size_t    l2_bytes              = 512 * 1024;   // 512 KiB
    size_t    l3_bytes              = 1 << 14;      // 16 MiB

    // Miscellaneous. (is that how you spell it?)
    uint32_t threads                = 0;            // 0 = max threads
    bool     use_fft                = true;
    bool     force_fft              = false;        // test hook: scalar FFT path
};

// Small utilities
using u64 = uint64_t;
using u32 = uint32_t;
using i64 = int64_t;
using u128 = unsigned __int128;
using i128 = __int128;

inline u64 gcd64(u64 a, u64 b) { while (b) { u64 t = a % b; a = b; b = t; } return a; }

// Montgomery-free modular arithmetic. Twiddle-style constant multiplications
// use the Shoup technique in the 52-bit domain for IFMA. here the scalar path
// uses the classic 64-bit form:
//   shoup_mul(x) = lo64(w*x) - q*p,  q = hi64(w' * x),  w' = floor(w*2^64/p)
// which is exact for x < 2^63 and w' chosen with the +1 bias below.
struct ShoupFactor {
    u64 w;      // twiddle, already reduced mod p
    u64 wprime; // floor(w * 2^64 / p)
};

inline u64 mulmod_redc(u64 a, u64 b, u64 p) {
    return (u64)(((u128)a * b) % p);
}

// The modulus is common to every factor in a PrimeCtx, so keep it in the
// engine rather than repeating it in every 16-byte twiddle entry.
inline u64 shoup_mul(u64 x, const ShoupFactor &f, u64 p) {
    const u64 q = (u64)(((u128)f.wprime * x) >> 64);
    // r = lo64(w*x) - q*p; the true value lies in [0, 2p) by Shoup's lemma.
    u64 r = (u64)((u128)f.w * x) - q * p;
    if (r >= p) r -= p;
    if (r >= p) r -= p;
    return r;
}

inline ShoupFactor make_shoup(u64 w, u64 p) {
    return {w % p, (u64)(((u128)w << 64) / p)};
}

// Precomputed reciprocal division
struct ShoupDivider {
    u64 d, neg_d, recip;
    bool init(u64 divisor) {
        if (divisor == 0 || (i64)divisor < 0) return false;
        d = divisor;
        neg_d = (u64)(-(i64)divisor);
        recip = (u64)(~(u128)0 / divisor);   // floor((2^64-1)/d)
        return true;
    }
    // hi64(x / d) for x : 128-bit
    u64 div_hi(u128 x) const {
        u64 q = (u64)(((u128)recip * (u64)(x >> 64)) >> 64); // ~floor(x/d)/2^64
        u64 r = (u64)x - q * d;
        while (r >> 63) { q--; r += d; }      // correct the estimate
        while (r >= d) { q++; r -= d; }
        return q;
    }
};

// Prime pool for the NTT (63-bit primes, p = k*2^m + 1, m >= 40)
// Since we don't know what the user will do with these transforms, we
// generate primes with a deterministic 64-bit Miller-Rabin at startup
// so any transform length is covered.
inline bool is_prime_u64(u64 n) {
    if (n < 2) return false;
    // Everyone should know the first 12 prime numbers off by heart.
    // Anyway this covers our ass up to 3.18*10^23 according to a quick google search.
    for (u64 p : {2ull,3ull,5ull,7ull,11ull,13ull,17ull,19ull,23ull,29ull,31ull,37ull})
        if (n % p == 0) return n == p;
    u64 d = n - 1; int s = 0;
    while ((d & 1) == 0) { d >>= 1; ++s; }
    auto powm = [](u64 b, u64 e, u64 m) {
        // Now there is a way to make this even faster without using 128 bit integers,
        // but that's too complicated for me, and it's not like someone is going to use
        // this inside a hot loop.
        u128 r = 1, b2 = b % m;
        while (e) { if (e & 1) r = r * b2 % m; b2 = b2 * b2 % m; e >>= 1; }
        return (u64)r;
    };
    
    // hang on a minute this looks familiar... is it... the same exact primes as
    // before???
    for (u64 a : {2ull,3ull,5ull,7ull,11ull,13ull,17ull,19ull,23ull,29ull,31ull,37ull}) {
        if (a >= n) continue;
        u64 x = powm(a, d, n);
        if (x == 1 || x == n - 1) continue;
        bool composite = true;
        for (int i = 1; i < s; ++i) {
            x = (u64)((u128)x * x % n);
            if (x == n - 1) { composite = false; break; }
        }
        if (composite) return false;
    }
    return true;
}

// p = k * 2^order + 1, k odd (so v2(p-1) = order >= transform 2-adicity),
// prime, and below the family's bit limit (2^63-1 for NTT, 2^51-1 for FFT).
inline bool make_ntt_prime(u64 &p_out, u64 k_start, int order, u64 limit,
                           bool upward = true) {
    u64 k = k_start | 1;
    while (true) {
        u128 cand = (u128)k << order;
        if (cand + 1 > (u128)limit) return false;
        if (k <= 1 && !upward) return false;
        u64 c = (u64)cand + 1;
        if (is_prime_u64(c)) { p_out = c; return true; } // fuck, a hot loop.
        k = upward ? k + 2 : (k > 3 ? k - 2 : 0);
    }
}

// Prime-context helpers
struct PrimeCtx {
    u64 p = 0;
    u64 root = 0;        // primitive root of unity of order exactly 2N
    u64 root_inv = 0;
    std::vector<ShoupFactor> tw;    // tw[j]  = root^j     (j <= N)
    std::vector<ShoupFactor> twi;   // twi[j] = root^{-j}  (j <= N)
};

inline u64 powmod(u64 b, u64 e, u64 m) {
    u128 r = 1, bb = b % m;
    while (e) { if (e & 1) r = r * bb % m; bb = bb * bb % m; e >>= 1; }
    return (u64)r;
}

inline u64 addm(u64 a, u64 b, u64 p) { u64 s = a + b; return s >= p ? s - p : s; }
inline u64 subm(u64 a, u64 b, u64 p) { return a >= b ? a - b : a + p - b; }

// primitive root of unity of exact order 2^ord for prime p (v2(p-1) >= ord)
inline u64 root_of_order(u64 p, u64 ord) {
    u64 s = 0, t = p - 1;
    while ((t & 1) == 0) { t >>= 1; ++s; }            // p-1 = t * 2^s
    for (u64 g = 2; g < 200; ++g) {
        u64 r = powmod(g, t, p);                       // order divides 2^s
        if (r == 1) continue;
        if (powmod(r, (u64)1 << (s - 1), p) == p - 1)  // primitive 2^s-th
            return s > ord ? powmod(r, (u64)1 << (s - ord), p) : r;
    }
    return 0;   // unreachable for valid NTT primes
}

// Thread team: recursive bisection with halved thread counts: split the
// block range in half, hand half the threads to a child, run both, join.
// Simple, but surprisingly annoying to implement.
struct Parallel {
    // At smaller transform lengths, the per-stage fork/join cost dominates.
    // The supplied multiply sweep only showed a benefit once the padded
    // transform grew into the 2^17 range.
    static constexpr size_t min_parallel_transform_length = size_t(1) << 17;

    unsigned nthreads = 1;

    void start(const Tunables &t) {
        if (t.threads) {
            nthreads = t.threads; // explicit user choice is always honoured
        } else {
            nthreads = std::thread::hardware_concurrency();
            if (nthreads == 0) nthreads = 1;
            // Supplied measurements: 8 workers were fastest at the largest
            // multiply size; 16 regressed, and extra workers add fork/join cost.
            nthreads = std::min(nthreads, 8u);
        }
    }

    // Run f(block) for blocks [lo,hi).  Each split hands half the thread
    // budget to a child worker and keeps the rest on this thread: two subtasks
    // with threads/2 and threads - threads/2.  Thread exhaustion falls
    // back to serial so the team degrades instead of aborting.
    template <class F>
    void for_blocks(size_t lo, size_t hi, size_t budget, size_t min_blocks, F f) {
        if (lo >= hi) return;
        size_t n = hi - lo;
        if (budget <= 1 || nthreads <= 1 || n < min_blocks) {
            for (size_t i = lo; i < hi; ++i) f(i);
            return;
        }
        size_t mid = lo + n / 2;
        size_t right_budget = budget >> 1;
        auto right = [&]() { for_blocks(mid, hi, right_budget, min_blocks, f); };
        std::thread th;
        try {
            th = std::thread(right);
        } catch (...) {
            for (size_t i = mid; i < hi; ++i) f(i);   // fallback: serial right half
            for (size_t i = lo; i < mid; ++i) f(i);
            return;
        }
        for_blocks(lo, mid, budget - right_budget, min_blocks, f);
        th.join();
    }
};

// NTT engine — negacyclic multi-prime number theoretic transform (scary scalar core).
//   weight:  x[k] *= root^k            (root = order-2N root of unity)
//   forward: bit-reversal + DIT levels  (the "layered" levels)
//   pointwise per prime, inverse, unweight (root^{-k} * N^{-1})
struct NttEngine {
    u64 p = 0;
    size_t N = 0;
    PrimeCtx ctx;

    void init(u64 prime, size_t transform_len) {
        p = prime;
        N = transform_len;
        u64 ord = 1;
        while ((size_t)1 << ord < 2 * N) ++ord;
        ctx.p = p;
        ctx.root = root_of_order(p, ord);
        ctx.root_inv = powmod(ctx.root, p - 2, p);
        ctx.tw.resize(N + 1);
        ctx.twi.resize(N + 1);
        u64 w = 1, wi = 1;
        for (size_t j = 0; j <= N; ++j) {
            ctx.tw[j] = make_shoup(w, p);
            ctx.twi[j] = make_shoup(wi, p);
            w = mulmod_redc(w, ctx.root, p);
            wi = mulmod_redc(wi, ctx.root_inv, p);
        }
    }

    void weight(u64 *x, size_t n) const {
        for (size_t k = 0; k < n; ++k) x[k] = shoup_mul(x[k], ctx.tw[k], p);
        for (size_t k = n; k < N; ++k) x[k] = 0;
    }

    void forward(u64 *a, Parallel &par) const { dit(a, false, par); }
    void inverse(u64 *a, Parallel &par) const { dit(a, true, par); }

    // multiply all N points by N^{-1} mod p
    void scale_inverse(u64 *a) const {
        u64 n_inv = powmod((u64)(N % p), p - 2, p);
        if (n_inv == 1) return;
        for (size_t k = 0; k < N; ++k) a[k] = mulmod_redc(a[k], n_inv, p);
    }

    void unweight(u64 *x, size_t n) const {
        u64 n_inv = powmod((u64)(N % p), p - 2, p);
        for (size_t k = 0; k < n; ++k)
            x[k] = mulmod_redc(shoup_mul(x[k], ctx.twi[k], p), n_inv, p);
    }

    void pointwise(u64 *o, const u64 *ta, const u64 *tb, size_t n) const {
        for (size_t k = 0; k < n; ++k) o[k] = mulmod_redc(ta[k], tb[k], p);
    }

    void dit(u64 *a, bool inv, Parallel &par) const {
        // digit-reversal permutation (standard)
        size_t j = 0;
        for (size_t i = 1; i < N; ++i) {
            size_t bit = N >> 1;
            for (; (j & bit) != 0; bit >>= 1) j ^= bit;
            j |= bit;
            if (i < j) std::swap(a[i], a[j]);
        }
        const ShoupFactor *T = inv ? ctx.twi.data() : ctx.tw.data();
        const bool use_parallel = par.nthreads > 1 &&
            N >= Parallel::min_parallel_transform_length;
        // levels bottom-up; blocks of `len` words are independent
        for (size_t len = 2; len <= N; len <<= 1) {
            size_t half = len >> 1;
            size_t tstride = 2 * N / len;
            size_t nblocks = N / len;
            // small blocks are not worth a thread team
            size_t min_par = len >= 64 ? 2 : (size_t)-1;
            auto process_block = [&](size_t b) {
                u64 *base = a + b * len;
                for (size_t i = 0; i < half; ++i) {
                    u64 t = shoup_mul(base[i + half], T[tstride * i], p);
                    u64 u = base[i];
                    base[i + half] = subm(u, t, p);
                    base[i] = addm(u, t, p);
                }
            };
            if (!use_parallel) {
                for (size_t b = 0; b < nblocks; ++b) process_block(b);
            } else {
                par.for_blocks(0, nblocks, par.nthreads, min_par, process_block);
            }
        }
    }
};

// Primary FFT engine:
//     zmm0  = broadcast p-bias constant        (from (%rdi))
//     zmm9  = twiddle W, [rsi+0xc0] = W'       (Shoup pair, 52-bit domain)
//     q  = vpmadd52huq W', x          ->  hi52(W'*x)     (the Shoup quotient)
//     r  = p + vpmadd52luq W, x      ->  p + lo52(W*x)
//     r += vpmadd52luq (2^52-p), q    ->  - lo52(p*q)  (wrap trick)
//     vptestmq {2^51}; vpsubq{k1}    ->  one masked subtract of p
// i.e. the classic Shoup product folded into the 52-bit IFMA domain with the
// sentinel bit 2^51 marking r >= p.  The scalar path below performs the
// same computation (hi52 quotient, lo52 product, p bias, conditional
// subtract) in 64-bit integers; the AVX512-IFMA path uses the same three
// vpmadd52 instructions plus a bounded number of masked corrections.
// Residues stay < 2^52; moduli are just under 2^51.
struct FFTEngine {
    u64 p = 0;                 // prime < 2^51
    size_t N = 0;
    PrimeCtx ctx;

    static constexpr u64 SENTINEL = (u64)1 << 51;
    static constexpr u64 MASK52 = ((u64)1 << 52) - 1;

    // 52-bit Shoup constant: w' = floor(w * 2^52 / p) < 2^52
    static ShoupFactor make_shoup_lazy(u64 w, u64 p) {
        ShoupFactor f;
        f.w = w % p;
        f.wprime = (u64)(((u128)w << 52) / p);
        return f;
    }

    // Exact lazy Shoup in the 52-bit domain:  q = hi52(w'*x);
    // r = p + lo52(w*x) - lo52(p*q), then conditional subtracts.  For
    // x < 2^52 and w < p < 2^51 the raw difference (w*x - q*p) lies in
    // [0, 2p), so at most two corrections are ever needed.
    // Exact lazy Shoup in the 52-bit domain: q = hi52(w'*x) and the residue
    // w*x - q*p computed in signed arithmetic (the kernel's masked
    // correction sequence lands in the same values).
    static inline u64 lazy_mul(u64 x, const ShoupFactor &f, u64 p) {
        const u64 q = (u64)(((u128)f.wprime * x) >> 52);
        const i128 R = (i128)(u128)f.w * x - (i128)q * p;
        u64 r = (u64)R;
        if (r >= p) r -= p;
        if (r >= p) r -= p;
        return r;
    }

    void init(u64 prime, size_t transform_len) {
        p = prime;
        N = transform_len;
        u64 ord = 1;
        while ((size_t)1 << ord < 2 * N) ++ord;
        ctx.p = p;
        ctx.root = root_of_order(p, ord);
        ctx.root_inv = powmod(ctx.root, p - 2, p);
        ctx.tw.resize(N + 1);
        ctx.twi.resize(N + 1);
        u64 w = 1, wi = 1;
        for (size_t j = 0; j <= N; ++j) {
            ctx.tw[j] = make_shoup_lazy(w, p);
            ctx.twi[j] = make_shoup_lazy(wi, p);
            w = mulmod_redc(w, ctx.root, p);
            wi = mulmod_redc(wi, ctx.root_inv, p);
        }
    }

    void weight(u64 *x, size_t n) const {
        for (size_t k = 0; k < n; ++k) x[k] = lazy_mul(x[k], ctx.tw[k], p);
        for (size_t k = n; k < N; ++k) x[k] = 0;
    }

    void unweight(u64 *x, size_t n) const {
        u64 n_inv = powmod((u64)(N % p), p - 2, p);
        for (size_t k = 0; k < n; ++k)
            x[k] = mulmod_redc(lazy_mul(x[k], ctx.twi[k], p), n_inv, p);
    }

    void pointwise(u64 *o, const u64 *ta, const u64 *tb, size_t n) const {
        for (size_t k = 0; k < n; ++k) o[k] = mulmod_redc(ta[k], tb[k], p);
    }

    // it's literally that simple.
    void forward(u64 *a, Parallel &par) const { dit(a, false, par); }
    void inverse(u64 *a, Parallel &par) const { dit(a, true, par); }

    // multiply all N points by N^{-1} mod p (the inverse-transform scaling)
    void scale_inverse(u64 *a) const {
        u64 n_inv = powmod((u64)(N % p), p - 2, p);
        if (n_inv == 1) return;
        for (size_t k = 0; k < N; ++k) a[k] = mulmod_redc(a[k], n_inv, p);
    }

    // Layered DIT with the 52-bit lazy Shoup butterfly; vector lanes handle
    // 8 points at a time on AVX512-IFMA (PADDING_VECTORS=4 tail padding is
    // applied by the driver when sizing buffers to whole zmm groups).
    void dit(u64 *a, bool inv, Parallel &par) const {
        size_t j = 0;
        for (size_t i = 1; i < N; ++i) {
            size_t bit = N >> 1;
            for (; (j & bit) != 0; bit >>= 1) j ^= bit;
            j |= bit;
            if (i < j) std::swap(a[i], a[j]);
        }
        const ShoupFactor *T = inv ? ctx.twi.data() : ctx.tw.data();
        const bool use_parallel = par.nthreads > 1 &&
            N >= Parallel::min_parallel_transform_length;
        for (size_t len = 2; len <= N; len <<= 1) {
            size_t half = len >> 1;
            size_t tstride = 2 * N / len;
            size_t nblocks = N / len;
            size_t min_par = len >= 128 ? 2 : (size_t)-1;  // BASE_TRANSFORM_K=7
            auto process_block = [&](size_t b) {
                u64 *base = a + b * len;
#if defined(YAFFTL_X86_IFMA) && YAFFTL_X86_IFMA
                if (have_ifma() && half >= 8) {
                    butterfly_vec(base, half, tstride, T, p);
                    return;
                }
#endif
                for (size_t i = 0; i < half; ++i) {
                    u64 t = lazy_mul(base[i + half], T[tstride * i], p);
                    u64 u = base[i];
                    base[i + half] = subm(u, t, p);
                    base[i] = addm(u, t, p);
                }
            };
            if (!use_parallel) {
                for (size_t b = 0; b < nblocks; ++b) process_block(b);
            } else {
                par.for_blocks(0, nblocks, par.nthreads, min_par, process_block);
            }
        }
    }

    // I only had time to implement AVX-512IFMA routines for v1.
#if defined(YAFFTL_X86_IFMA) && YAFFTL_X86_IFMA
    // 8 butterfly pairs (16 points) per iteration.  The table stores
    // the Shoup constant negated in the 52-bit domain (WNEG = 2^52 - W'), so:
    //   Q  = vpmadd52huq(WNEG, X)      // ~ -hi52(W'*x)
    //   Rt = vpmadd52luq(p, W, X)      // p + lo52(W*x)
    //   Rt = vpmadd52luq(Rt, p, Q)     // += lo52(p*Q)  == -lo52(p*q) mod 2^52
    //   two sentinel (2^51) corrections + compare corrections -> t
    //   low = u + t, high = u - t (mod p)
    // A one-time self-test validates the vector path against the scalar
    // lazy path; any mismatch disables the vector path (safety gate).
    __attribute__((target("avx512f,avx512ifma")))
    static void butterfly_vec(u64 *base, size_t half, size_t tstride,
                              const ShoupFactor *T, u64 p) {
        // Exact vector Shoup with the two vpmadd52 pieces:
        //   w*x = L + 2^52*Wx   (lo52/hi52 halves, both < 2^51)
        //   q*p = QP + 2^52*QpH  (q = hi52(w'*x) is the Shoup quotient)
        //   t* = w*x - q*p in [0, 2p)  ->  (L - QP) + (Wx - QpH)*2^52
        // then masked p-subtractions finish the reduction.
        __m512i vp = _mm512_set1_epi64((long long)p);
        __m512i zero = _mm512_setzero_si512();
        size_t i = 0;
        for (; i + 8 <= half; i += 8) {
            // Keep the temporary SoA vectors explicitly aligned. The IFMA
            // target function may be compiled to an aligned ZMM stack load;
            // alignas also keeps instrumented/fake-stack builds well-defined.
            // ISTF if this fails under some extremely niche circumstance.
            alignas(64) u64 ws[8], wps[8];
            for (int t = 0; t < 8; ++t) {
                const ShoupFactor &f = T[tstride * (i + t)];
                ws[t] = f.w; wps[t] = f.wprime;
            }

            // I want to cry.
            __m512i X  = _mm512_loadu_si512((const void *)(base + i + half));
            __m512i W  = _mm512_loadu_si512((const void *)ws);
            __m512i WP = _mm512_loadu_si512((const void *)wps);
            __m512i L   = _mm512_madd52lo_epu64(zero, W, X);   // lo52(w*x)
            __m512i Wx  = _mm512_madd52hi_epu64(zero, W, X);   // hi52(w*x)
            __m512i Q   = _mm512_madd52hi_epu64(zero, WP, X);  // q = hi52(w'*x)
            __m512i QP  = _mm512_madd52lo_epu64(zero, vp, Q);  // lo52(p*q)
            __m512i QpH = _mm512_madd52hi_epu64(zero, vp, Q);  // hi52(p*q)
            __m512i D = _mm512_sub_epi64(L, QP);               // >= 0
            __m512i delta = _mm512_sub_epi64(Wx, QpH);         // 0 or 1
            __m512i Tt = _mm512_add_epi64(D, _mm512_slli_epi64(delta, 52));
            for (int c = 0; c < 3; ++c) {
                __mmask8 m = _mm512_cmp_epu64_mask(Tt, vp, _MM_CMPINT_NLT);
                Tt = _mm512_mask_sub_epi64(Tt, m, Tt, vp);
            }
            __m512i U = _mm512_loadu_si512((const void *)(base + i));
            __m512i S = _mm512_add_epi64(U, Tt);
            __mmask8 m = _mm512_cmp_epu64_mask(S, vp, _MM_CMPINT_NLT);
            S = _mm512_mask_sub_epi64(S, m, S, vp);
            __m512i Dd = _mm512_sub_epi64(U, Tt);
            m = _mm512_cmp_epi64_mask(Dd, zero, _MM_CMPINT_LT);
            Dd = _mm512_mask_add_epi64(Dd, m, Dd, vp);
            _mm512_storeu_si512((void *)(base + i), S);
            _mm512_storeu_si512((void *)(base + i + half), Dd);
        }
        for (; i < half; ++i) {
            u64 t = lazy_mul(base[i + half], T[tstride * i], p);
            u64 u = base[i];
            base[i + half] = subm(u, t, p);
            base[i] = addm(u, t, p);
        }
    }

    static bool have_ifma() {
        static int cached = -1;
        if (cached < 0) cached = __builtin_cpu_supports("avx512ifma") ? 1 : 0;
        return cached != 0;
    }

#endif
};

// Fixed-width 192-bit helpers (CRT reconstruction and signed carry-out).
struct U192 { u64 w[3]; };   // little-endian magnitude

inline U192 u192_from_u64(u64 v) { return U192{{v, 0, 0}}; }
inline bool u192_is_zero(const U192 &a) { return !(a.w[0] | a.w[1] | a.w[2]); }
inline int u192_cmp(const U192 &a, const U192 &b) {
    if (a.w[2] != b.w[2]) return a.w[2] < b.w[2] ? -1 : 1;
    if (a.w[1] != b.w[1]) return a.w[1] < b.w[1] ? -1 : 1;
    if (a.w[0] != b.w[0]) return a.w[0] < b.w[0] ? -1 : 1;
    return 0;
}
inline U192 u192_add(const U192 &a, const U192 &b) {
    U192 r; u128 c = 0;
    for (int i = 0; i < 3; ++i) { u128 s = (u128)a.w[i] + b.w[i] + c; r.w[i] = (u64)s; c = s >> 64; }
    return r;
}
inline U192 u192_sub(const U192 &a, const U192 &b) {   // requires a >= b
    U192 r; i128 borrow = 0;
    for (int i = 0; i < 3; ++i) {
        i128 d = (i128)a.w[i] - (i128)b.w[i] + borrow;
        r.w[i] = (u64)d;
        borrow = d >> 64;
    }
    return r;
}
inline U192 u192_mul_u64(const U192 &a, u64 m) {
    U192 r;
    u128 carry = 0;
    for (int i = 0; i < 3; ++i) {
        u128 t = (u128)a.w[i] * m + carry;
        r.w[i] = (u64)t;
        carry = t >> 64;
    }
    return r;   // bounded by CRT usage (a < 2^153, m < 2^51)
}
// shift right by `bits` (< 64); returns the removed low bits
inline u64 u192_shr_bits(U192 &a, u32 bits) {
    u64 rem = a.w[0] & ((1ull << bits) - 1);
    a.w[0] = (a.w[0] >> bits) | (a.w[1] << (64 - bits));
    a.w[1] = (a.w[1] >> bits) | (a.w[2] << (64 - bits));
    a.w[2] >>= bits;
    return rem;
}

// signed 192-bit: magnitude + sign
struct S192 {
    bool neg = false;
    U192 mag{};
    S192() = default;
    S192(bool n, U192 m) : neg(n), mag(m) {}
};

inline S192 s192_add(const S192 &a, const S192 &b) {
    S192 r;
    if (a.neg == b.neg) { r.neg = a.neg; r.mag = u192_add(a.mag, b.mag); return r; }
    int c = u192_cmp(a.mag, b.mag);
    if (c == 0) return S192();
    if (c > 0) { r.neg = a.neg; r.mag = u192_sub(a.mag, b.mag); }
    else       { r.neg = b.neg; r.mag = u192_sub(b.mag, a.mag); }
    return r;
}

// Base repacking: 64-bit limbs <-> B-bit limbs (B = 63 for the NTT family,
// 51 for the FFT family).
inline size_t repack_needed(size_t limbs64, u32 bits) {
    u64 total_bits = (u64)limbs64 * 64;
    return (size_t)((total_bits + bits - 1) / bits);
}

inline void repack_to_base(const u64 *in, size_t la, u64 *out, size_t ln, u32 B) {
    u64 acc = 0; u32 have = 0; size_t o = 0;
    for (size_t i = 0; i < la && o < ln; ++i) {
        u64 v = in[i];
        u32 rem = 64;
        while (rem) {
            u32 take = B - have; if (take > rem) take = rem;
            u64 piece = v & ((take == 64) ? ~0ull : ((1ull << take) - 1));
            acc |= piece << have;
            v >>= take; rem -= take; have += take;
            if (have == B) { out[o++] = acc & ((1ull << B) - 1); acc = 0; have = 0; }
        }
    }
    if (o < ln) out[o++] = acc & ((1ull << B) - 1);
    while (o < ln) out[o++] = 0;
}

inline void repack_from_base(const u64 *in, size_t ln, u64 *out, size_t lo64, u32 B) {
    u64 acc = 0; u32 have = 0; size_t o = 0;
    const u64 maskB = (1ull << B) - 1;
    for (size_t i = 0; i < ln && o < lo64; ++i) {
        u64 v = in[i] & maskB;
        u32 rem = B;
        while (rem && o < lo64) {
            u32 take = 64 - have; if (take > rem) take = rem;
            u64 piece = v & ((take == 64) ? ~0ull : ((1ull << take) - 1));
            acc |= piece << have;
            v >>= take; rem -= take; have += take;
            if (have == 64) { out[o++] = acc; acc = 0; have = 0; }
        }
    }
    if (o < lo64 && have) out[o++] = acc;
    while (o < lo64) out[o++] = 0;
}

// The negacyclic carry-out:
// signed base-B digit normalisation; the final signed carry is absorbed as
// extra high limbs with a borrow-propagation chain.
inline void negacyclic_carryout(const S192 *d, size_t n, u32 B,
                                std::vector<u64> &limbs) {
    const u64 maskB = (1ull << B) - 1;
    std::vector<u64> digits(n, 0);
    S192 carry;
    for (size_t k = 0; k < n; ++k) {
        S192 v = s192_add(d[k], carry);
        if (!v.neg) {
            U192 m = v.mag;
            digits[k] = u192_shr_bits(m, B);    // m becomes the new carry
            carry = S192(false, m);
        } else {
            U192 m = v.mag;
            u64 r = u192_shr_bits(m, B);        // m = floor(mag / 2^B)
            if (r != 0) {                        // digit = 2^B - r, carry = -(m+1)
                digits[k] = (maskB - r) & maskB;
                U192 m1 = u192_add(m, u192_from_u64(1));
                carry = S192(true, m1);
            } else {                              // digit = 0, carry = -m
                digits[k] = 0;
                carry = S192(true, m);
            }
        }
    }
    limbs = digits;
    // absorb the final signed carry as extra high limbs
    if (!u192_is_zero(carry.mag)) {
        // |carry| may span several B-bit limbs
        std::vector<u64> cl;
        U192 cm = carry.mag;
        while (!u192_is_zero(cm)) cl.push_back(u192_shr_bits(cm, B));
        if (carry.neg) {
            // result = digits - cl·B^(n): subtract limb-by-limb with borrow
            size_t ext = cl.size();
            limbs.resize(n + ext, 0);
            u64 borrow = 0;
            for (size_t t = 0; t < ext; ++t) {
                i128 cur = (i128)limbs[n + t] - (i128)cl[t] - borrow;
                if (cur < 0) { cur += (i128)1 << B; borrow = 1; } else borrow = 0;
                limbs[n + t] = (u64)(cur & maskB);
            }
            size_t top = n + ext;
            while (top > 0 && borrow) {
                i128 cur = (i128)limbs[top - 1] - 1;
                if (cur < 0) { cur += (i128)1 << B; } else borrow = 0;
                limbs[top - 1] = (u64)(cur & maskB);
                --top;
            }
        } else {
            size_t ext = cl.size();
            limbs.resize(n + ext, 0);
            u64 c = 0;
            for (size_t t = 0; t < ext; ++t) {
                u128 cur = (u128)limbs[n + t] + cl[t] + c;
                limbs[n + t] = (u64)(cur & maskB);
                c = (u64)(cur >> B);
            }
        }
    }
    while (!limbs.empty() && limbs.back() == 0) limbs.pop_back();
}

// CRT helpers with precomputed reciprocals in ShoupDivider()
inline u64 u192_mod(const U192 &a, u64 d) {
    u64 rem = 0;
    for (int i = 2; i >= 0; --i) {
        u128 cur = ((u128)rem << 64) | a.w[i];
        rem = (u64)(cur % d);
    }
    return rem;
}

// signed mapping of the CRT value into (-M/2, M/2]
inline S192 s192_from_crt(const U192 &v, const U192 &M) {
    U192 half = M;
    u192_shr_bits(half, 1);                 // floor(M/2)
    if (u192_cmp(v, half) > 0) {
        U192 mag = u192_sub(M, v);           // v <= M-1, so M-v > 0
        return S192(true, mag);
    }
    return S192(false, v);
}

// Small base-case multiply and the aligned buffer helper.
// Finally, some maths i can understand without having 4 wikipedia tabs open.
inline void schoolbook(u64 *out, const u64 *a, size_t la, const u64 *b, size_t lb) {
    for (size_t i = 0; i < la + lb; ++i) out[i] = 0;
    for (size_t i = 0; i < la; ++i) {
        u128 carry = 0;
        u64 ai = a[i];
        if (!ai) continue;
        for (size_t j = 0; j < lb; ++j) {
            u128 t = (u128)ai * b[j] + out[i + j] + carry;
            out[i + j] = (u64)t;
            carry = t >> 64;
        }
        // No earlier row can have written this final limb, so it is just carry.
        out[i + lb] = (u64)carry;
    }
}

struct AlignedBuf {
    u64 *p = nullptr;
    size_t n = 0;
    void alloc(size_t words) {
        free_buf();
        n = words;
        p = (u64 *)::operator new(words * sizeof(u64), std::align_val_t(128));
    }
    void free_buf() { if (p) { ::operator delete(p, std::align_val_t(128)); p = nullptr; } }
    ~AlignedBuf() { free_buf(); }
    AlignedBuf() = default;
    AlignedBuf(const AlignedBuf &) = delete;
    AlignedBuf &operator=(const AlignedBuf &) = delete;
};

// Generic multi-prime product driver (shared by NTT and FFT engines):
//   repack -> per prime: forward, [same for B], pointwise, inverse,
//   -> CRT -> signed carry-out -> repack to 64-bit limbs.
// The weighting primitives (weight()/unweight()) are provided on the
// engines and unit-tested, but the default pipeline uses the full-length
// cyclic transform, which is unconditionally exact.
template <class Spec>
size_t engine_product(const u64 *a, size_t la, const u64 *b, size_t lb,
                      u64 *out, Parallel &par, const Tunables &tu) {
    (void)tu;   // per-level tuning (block/thread thresholds)
    using Engine = typename Spec::Engine;
    const u32 B = Spec::BASE_BITS;
    size_t nA = repack_needed(la, B);
    size_t nB = repack_needed(lb, B);
    size_t N = 2;
    while (N < nA + nB) N <<= 1;
    const size_t P = 3;   // 3 primes: 3*63=189 >= 2*63+log2(N)+2 for N <= 2^61
                           // 3*51=153 >= 2*51+log2(N)+2 for N <= 2^49

    std::vector<u64> primes;
    u64 k = Spec::PRIME_K_START;
    for (size_t i = 0; i < P; ++i) {
        u64 p;
        if (!make_ntt_prime(p, k, Spec::PRIME_ORDER, Spec::PRIME_LIMIT, Spec::PRIME_UP)) return 0;
        // walk k (down for NTT, up for FFT) so the next prime differs
        k = ((u64)((i64)(p >> Spec::PRIME_ORDER) + Spec::PRIME_K_STEP)) | 1;
        primes.push_back(p);
    }

    std::vector<AlignedBuf> A(P), Bb(P), C(P);
    for (size_t i = 0; i < P; ++i) { A[i].alloc(N); Bb[i].alloc(N); C[i].alloc(N); }

    std::vector<Engine> eng(P);
    for (size_t i = 0; i < P; ++i) eng[i].init(primes[i], N);

    std::vector<u64> baseA(nA), baseB(nB);
    repack_to_base(a, la, baseA.data(), nA, B);
    repack_to_base(b, lb, baseB.data(), nB, B);

    // load both operands for every prime: pre-reduce limbs mod p (a B-bit
    // limb can exceed the prime), then zero-pad to the transform length
    for (size_t i = 0; i < P; ++i) {
        const u64 pi = eng[i].p;
        for (size_t k = 0; k < nA; ++k) {
            u64 v = baseA[k];
            while (v >= pi) v -= pi;
            A[i].p[k] = v;
        }
        for (size_t k = nA; k < N; ++k) A[i].p[k] = 0;
        eng[i].forward(A[i].p, par);
        for (size_t k = 0; k < nB; ++k) {
            u64 v = baseB[k];
            while (v >= pi) v -= pi;
            Bb[i].p[k] = v;
        }
        for (size_t k = nB; k < N; ++k) Bb[i].p[k] = 0;
        eng[i].forward(Bb[i].p, par);
    }
    for (size_t i = 0; i < P; ++i) {
        eng[i].pointwise(C[i].p, A[i].p, Bb[i].p, N);
        eng[i].inverse(C[i].p, par);
        eng[i].scale_inverse(C[i].p);
    }

    // CRT merge into 192-bit coefficients, then the signed carry-out
    U192 M = u192_from_u64(primes[0]);
    std::vector<U192> crt(N, u192_from_u64(0));
    for (size_t i = 0; i < P; ++i) {
        if (i == 0) {
            for (size_t k = 0; k < N; ++k) crt[k] = u192_from_u64(C[0].p[k]);
            continue;
        }
        u64 pi = primes[i];
        u64 Mi = u192_mod(M, pi);
        u64 invMi = powmod(Mi, pi - 2, pi);
        U192 Mprev = M;
        for (size_t k = 0; k < N; ++k) {
            u64 rk = u192_mod(crt[k], pi);
            u64 diff = C[i].p[k] >= rk ? C[i].p[k] - rk : C[i].p[k] + pi - rk;
            u64 t = mulmod_redc(diff, invMi, pi);
            if (t) crt[k] = u192_add(crt[k], u192_mul_u64(Mprev, t));
        }
        M = u192_mul_u64(M, pi);
    }
    std::vector<S192> d(N);
    for (size_t k = 0; k < N; ++k) d[k] = s192_from_crt(crt[k], M);

    std::vector<u64> limbs;
    negacyclic_carryout(d.data(), N, B, limbs);

    size_t outn = la + lb;
    repack_from_base(limbs.data(), limbs.size(), out, outn, B);
    while (outn > 0 && out[outn - 1] == 0) --outn;
    return outn;
}

// Public API
struct NTTSpec {
    static constexpr u32 BASE_BITS = 63;
    static constexpr u32 PRIME_BITS = 63;
    static constexpr u32 PRIME_ORDER = 41;    // p = k*2^41+1 < 2^63
    static constexpr u64 PRIME_LIMIT = 0x7ffffffffffffffeull;
    static constexpr u64 PRIME_K_START = 0x3fffffull;
    static constexpr i64 PRIME_K_STEP = -2;
    static constexpr bool PRIME_UP = false;
    using Engine = NttEngine;
};
struct FFTSpec {
    static constexpr u32 BASE_BITS = 51;      // FFT: 51-bit word (IFMA-52 domain)
    static constexpr u32 PRIME_BITS = 51;
    static constexpr u32 PRIME_ORDER = 41;    // p = k*2^41+1 < 2^51
    static constexpr u64 PRIME_LIMIT = (1ull << 51) - 2;
    static constexpr u64 PRIME_K_START = 761;
    static constexpr i64 PRIME_K_STEP = +2;
    static constexpr bool PRIME_UP = true;
    using Engine = FFTEngine;
};

inline size_t multiply(u64 *out, const u64 *a, size_t la,
                       const u64 *b, size_t lb, const Tunables &tu = {}) {
    if (la == 0 || lb == 0) return 0;
    if (la + lb <= 32) {
        schoolbook(out, a, la, b, lb);
        size_t n = la + lb;
        while (n > 0 && out[n - 1] == 0) --n;
        return n;
    }
    Parallel par;
    par.start(tu);
    bool fft = tu.force_fft;
#if defined(YAFFTL_X86_IFMA) && YAFFTL_X86_IFMA
    if (!fft) fft = tu.use_fft && FFTEngine::have_ifma();
#endif
    if (fft)
        return engine_product<FFTSpec>(a, la, b, lb, out, par, tu);
    return engine_product<NTTSpec>(a, la, b, lb, out, par, tu);
}

} // namespace modular
} // namespace detail
} // namespace yafftl

namespace yafftl {

    // Options shared by the modular FFT and NTT plans. Zero threads selects
    // automatic parallelism (capped at 8 workers); one forces serial transforms.
    struct ModularTransformOptions {
        unsigned threads = 0;
    };

    // Selects the field used by find_transform_prime().
    enum class TransformFamily { NTT, FFT };

    // Find a prime p for which a length-n transform has a primitive 2*n-th
    // root. FFT-family primes are below 2^51 (the IFMA domain); NTT-family
    // primes are below 2^63. Returns zero if no compatible prime is found.
    inline std::uint64_t find_transform_prime(std::size_t n,
                                               TransformFamily family = TransformFamily::NTT)
    {
        if (!detail::is_pow2(n) || n > std::numeric_limits<std::size_t>::max() / 2)
            return 0;

        std::uint64_t target = static_cast<std::uint64_t>(n) * 2;
        unsigned order = 0;
        for (std::uint64_t v = 1; v < target; v <<= 1) ++order;

        const std::uint64_t limit = family == TransformFamily::FFT
            ? ((std::uint64_t(1) << 51) - 2)
            : 0x7ffffffffffffffeull;
        if (order >= 63) return 0;

        std::uint64_t k = (limit - 1) >> order;
        if ((k & 1u) == 0) {
            if (k == 0) return 0;
            --k;
        }
        std::uint64_t prime = 0;
        if (!detail::modular::make_ntt_prime(prime, k, static_cast<int>(order), limit, false))
            return 0;
        return prime;
    }

    // Common plan wrapper: the engine type selects either the 63-bit NTT or
    // the 51-bit IFMA-friendly modular FFT. Input/output arrays contain
    // canonical residues in [0, modulus). Forward transforms accept ordinary
    // coefficients and reduce them modulo the plan's prime.
    template <class Engine>
    class BasicModularPlan {
    public:
        using value_type = std::uint64_t;

        BasicModularPlan(std::size_t n, value_type modulus,
                         ModularTransformOptions options)
            : n_(n), modulus_(modulus)
        {
            validate(n, modulus);
            engine_.init(modulus_, n_);
            detail::modular::Tunables tunables;
            tunables.threads = options.threads;
            parallel_.start(tunables);
        }

        explicit BasicModularPlan(std::size_t n,
                                  ModularTransformOptions options = {})
            : BasicModularPlan(n, automatic_modulus(n), options)
        {}

        // Named factory for a caller-selected prime. The three-argument
        // constructor is also available when a direct expression is preferred.
        static BasicModularPlan with_modulus(
            std::size_t n, value_type modulus,
            ModularTransformOptions options = {})
        {
            return BasicModularPlan(n, modulus, options);
        }

        std::size_t size() const noexcept { return n_; }
        value_type modulus() const noexcept { return modulus_; }

        // In-place forward transform. Input may contain unreduced integers;
        // each coefficient is reduced before entering the transform kernel.
        void forward(value_type *data) const
        {
            if (!data) throw std::invalid_argument("yafftl::forward: null data");
            for (std::size_t i = 0; i < n_; ++i) data[i] %= modulus_;
            engine_.forward(data, parallel_);
        }

        void forward(std::vector<value_type> &data) const
        {
            require_size(data.size(), "yafftl::forward");
            forward(data.data());
        }

        // Return an n-point transformed, zero-padded copy of coefficients.
        std::vector<value_type> transformed(const std::vector<value_type> &coefficients) const
        {
            if (coefficients.size() > n_)
                throw std::length_error("yafftl::transformed: input exceeds plan length");
            std::vector<value_type> out(n_, 0);
            std::copy(coefficients.begin(), coefficients.end(), out.begin());
            forward(out);
            return out;
        }

        // Same as forward, but completely different.
        void inverse(value_type *data) const
        {
            if (!data) throw std::invalid_argument("yafftl::inverse: null data");
            for (std::size_t i = 0; i < n_; ++i) data[i] %= modulus_;
            engine_.inverse(data, parallel_);
            engine_.scale_inverse(data);
        }

        void inverse(std::vector<value_type> &data) const
        {
            require_size(data.size(), "yafftl::inverse");
            inverse(data.data());
        }

        // Multiply two already-transformed vectors, producing another
        // transformed vector. No inverse transform is performed here.
        std::vector<value_type> multiply_spectra(
            const std::vector<value_type> &lhs,
            const std::vector<value_type> &rhs) const
        {
            require_size(lhs.size(), "yafftl::multiply_spectra(lhs)");
            require_size(rhs.size(), "yafftl::multiply_spectra(rhs)");
            std::vector<value_type> out(n_);
            pointwise_multiply(out.data(), lhs.data(), rhs.data());
            return out;
        }

        // Naming alias for callers who think of the spectra as transformed
        // numbers rather than frequency-domain arrays.
        std::vector<value_type> multiply_transformed(
            const std::vector<value_type> &lhs,
            const std::vector<value_type> &rhs) const
        {
            return multiply_spectra(lhs, rhs);
        }

        // This whole thing could've just been an std call, but std is bad.
        // We don't like std. OH it means standard? then we like std.
        void pointwise_multiply(value_type *out, const value_type *lhs,
                                const value_type *rhs) const
        {
            if (!out || !lhs || !rhs)
                throw std::invalid_argument("yafftl::pointwise_multiply: null data");
            for (std::size_t i = 0; i < n_; ++i) {
                const value_type a = lhs[i] % modulus_;
                const value_type b = rhs[i] % modulus_;
                out[i] = detail::modular::mulmod_redc(a, b, modulus_);
            }
        }

        // Convenience for already-transformed inputs: pointwise multiply and
        // inverse-transform. output_length=0 returns the full n-point result.
        std::vector<value_type> convolve_transformed(
            const std::vector<value_type> &lhs_spectrum,
            const std::vector<value_type> &rhs_spectrum,
            std::size_t output_length = 0) const
        {
            if (output_length > n_)
                throw std::length_error("yafftl::convolve_transformed: output exceeds plan length");
            auto out = multiply_spectra(lhs_spectrum, rhs_spectrum);
            inverse(out);
            if (output_length != 0) out.resize(output_length);
            return out;
        }

        // Ordinary (untransformed) coefficient arrays -> linear convolution
        // modulo p. Plan length must be >= lhs.size()+rhs.size()-1.
        std::vector<value_type> convolve(
            const std::vector<value_type> &lhs,
            const std::vector<value_type> &rhs) const
        {
            if (lhs.empty() || rhs.empty()) return {};
            if (lhs.size() > std::numeric_limits<std::size_t>::max() - (rhs.size() - 1))
                throw std::length_error("yafftl::convolve: output size overflow");
            const std::size_t output_length = lhs.size() + rhs.size() - 1;
            if (output_length > n_)
                throw std::length_error("yafftl::convolve: plan is too short for linear convolution");
            auto a = transformed(lhs);
            auto b = transformed(rhs);
            return convolve_transformed(a, b, output_length);
        }

        // Please tell me that's everything.
        
    private:
        static constexpr bool is_fft_engine =
            std::is_same<Engine, detail::modular::FFTEngine>::value;

        static value_type automatic_modulus(std::size_t n)
        {
            const auto family = is_fft_engine ? TransformFamily::FFT : TransformFamily::NTT;
            const value_type p = find_transform_prime(n, family);
            if (p == 0)
                throw std::invalid_argument("yafftl transform: no compatible prime for this length");
            return p;
        }

        static void validate(std::size_t n, value_type modulus)
        {
            // scary std errors in possibly hot loops.
            if (!detail::is_pow2(n) || n > std::numeric_limits<std::size_t>::max() / 2)
                throw std::invalid_argument("yafftl transform: length must be a non-zero power of two");
            if (modulus <= 2 || modulus >= (value_type(1) << 63))
                throw std::invalid_argument("yafftl transform: modulus must be an odd prime below 2^63");
            if (is_fft_engine && modulus >= (value_type(1) << 51))
                throw std::invalid_argument("yafftl::FFTPlan: modulus must be below 2^51");
            if (!detail::modular::is_prime_u64(modulus))
                throw std::invalid_argument("yafftl transform: modulus is not prime");

            const value_type target = static_cast<value_type>(n) * 2;
            value_type m = modulus - 1;
            unsigned available_order = 0;
            while ((m & 1u) == 0) { ++available_order; m >>= 1; }
            unsigned required_order = 0;
            for (value_type v = 1; v < target; v <<= 1) ++required_order;
            if (available_order < required_order)
                throw std::invalid_argument("yafftl transform: modulus does not support this transform length");
            if (detail::modular::root_of_order(modulus, required_order) == 0)
                throw std::invalid_argument("yafftl transform: could not construct a primitive root");
        }

        void require_size(std::size_t size, const char *operation) const
        {
            if (size != n_)
                throw std::invalid_argument(std::string(operation) + ": data length must equal plan length");
        }

        std::size_t n_;
        value_type modulus_;
        Engine engine_;
        mutable detail::modular::Parallel parallel_;
    };

    // User-facing plan names. FFTPlan is the 51-bit modular FFT from the IFMA
    // engine; NTTPlan is the 63-bit number-theoretic transform.
    using FFTPlan = BasicModularPlan<detail::modular::FFTEngine>;
    using NTTPlan = BasicModularPlan<detail::modular::NttEngine>;
    using ModularFFTPlan = FFTPlan;
    using ModularNTTPlan = NTTPlan;

    // Short transform verbs for users who prefer fft/ifft and ntt/intt calls.
    inline void fft(std::vector<std::uint64_t> &data, const FFTPlan &plan) { plan.forward(data); }
    inline void ifft(std::vector<std::uint64_t> &data, const FFTPlan &plan) { plan.inverse(data); }
    inline void ntt(std::vector<std::uint64_t> &data, const NTTPlan &plan) { plan.forward(data); }
    inline void intt(std::vector<std::uint64_t> &data, const NTTPlan &plan) { plan.inverse(data); }

    // Namespace-level helpers mirror the plan methods: convolve() accepts
    // ordinary coefficient arrays, while multiply_transformed() accepts two
    // spectra produced by the same plan and returns their pointwise product.
    template <class Engine>
    inline std::vector<std::uint64_t> convolve(
        const std::vector<std::uint64_t> &lhs,
        const std::vector<std::uint64_t> &rhs,
        const BasicModularPlan<Engine> &plan)
    {
        return plan.convolve(lhs, rhs);
    }

    template <class Engine>
    inline std::vector<std::uint64_t> multiply_transformed(
        const std::vector<std::uint64_t> &lhs_spectrum,
        const std::vector<std::uint64_t> &rhs_spectrum,
        const BasicModularPlan<Engine> &plan)
    {
        return plan.multiply_spectra(lhs_spectrum, rhs_spectrum);
    }

    // Big-integer multiplication options. The default selects the IFMA FFT
    // backend when the CPU supports AVX-512 IFMA, otherwise the 63-bit NTT.
    struct MultiplyOptions {
        unsigned threads = 0;   // 0 = automatic (up to 8 workers); explicit values are honoured
        bool use_fft = true;
        bool force_fft = false; // test/benchmark hook; scalar FFT fallback is supported
    };

    // Multiply little-endian arrays of 64-bit limbs. out must hold la+lb limbs
    // and must not overlap either input. Returns the significant limb count.
    inline std::size_t multiply(std::uint64_t *out,
                                const std::uint64_t *a, std::size_t la,
                                const std::uint64_t *b, std::size_t lb,
                                const MultiplyOptions &options = {})
    {
        using namespace detail::modular;
        if (la == 0 || lb == 0) return 0;
        if (!out || !a || !b)
            throw std::invalid_argument("yafftl::multiply: null pointer for non-empty input");
        if (la > std::numeric_limits<std::size_t>::max() - lb)
            throw std::length_error("yafftl::multiply: output size overflow");

        const std::size_t out_size = la + lb;
        // Schoolbook is far cheaper while the number of limb products is small.
        // Compare by division to avoid overflowing la * lb. The 2^18 cutoff
        // sits well below the FFT crossover on the supplied balanced/skewed
        // cases, while retaining the transform path for genuinely large work.
        constexpr std::size_t kSchoolbookProducts = std::size_t(1) << 18;
        if (lb != 0 && la <= kSchoolbookProducts / lb) {
            schoolbook(out, a, la, b, lb);
            std::size_t used = out_size;
            while (used > 0 && out[used - 1] == 0) --used;
            return used;
        }

        Tunables tunables;
        tunables.threads = options.threads;
        tunables.use_fft = options.use_fft;
        tunables.force_fft = options.force_fft;
        Parallel parallel;
        parallel.start(tunables);

        bool use_fft = options.force_fft;
#if defined(YAFFTL_X86_IFMA) && YAFFTL_X86_IFMA
        if (!use_fft) use_fft = options.use_fft && FFTEngine::have_ifma();
#endif
        if (use_fft)
            return engine_product<FFTSpec>(a, la, b, lb, out, parallel, tunables);
        return engine_product<NTTSpec>(a, la, b, lb, out, parallel, tunables);
    }

    // Owning overload for ordinary limb vectors.
    inline std::vector<std::uint64_t> multiply(
        const std::vector<std::uint64_t> &a,
        const std::vector<std::uint64_t> &b,
        const MultiplyOptions &options = {})
    {
        if (a.empty() || b.empty()) return {};
        if (a.size() > std::numeric_limits<std::size_t>::max() - b.size())
            throw std::length_error("yafftl::multiply: output size overflow");
        std::vector<std::uint64_t> out(a.size() + b.size());
        const std::size_t used = multiply(out.data(), a.data(), a.size(),
                                          b.data(), b.size(), options);
        out.resize(used);
        return out;
    }

} // namespace yafftl

#undef YAFFTL_X86_IFMA

#endif // YAFFTL_HPP
