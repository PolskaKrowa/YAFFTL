# Contributing to YAFFTL

Thanks for your interest in contributing to YAFFTL's development. We need more people like you!

YAFFTL is far from perfect, and help of every size is welcome, from typo fixes to faster kernels, Bug fixes and whatever else.


## Ways to help

- **Report bugs.** Wrong results, crashes and build failures are all worth an issue.
- **Improve portability.** Better performance on non-AVX-512 hardware, especially ARM, would be very welcome.
- **Improve performance.** Cache handling, tuning, and thread pools are good places to start.
- **Documentation.** I didn't bother with it, Hopefull you might want to make some documentation?

Planning a large change? Please open an issue first so we can talk it through before you put in the work.

## Reporting a bug

Please include:

- your CPU, operating system, compiler and compiler flags
- the transform or function used, and the input size
- a small example that reproduces the problem
- what you expected and what happened

## Submitting a pull request

1. Fork the repository and create a branch for your change.
2. Keep each pull request focused on one thing.
3. Keep the library header-only and match the surrounding code style.
4. Check that results are still correct, for example that `ifft(fft(x))` returns `x` within floating-point error, and that convolution matches a naive implementation.
5. If you touched SIMD code, test the fallback path too, and say which hardware you tested on. Don't have AVX-512? Just mention it.
6. For performance changes, include before and after benchmarks from the same machine, with your CPU and compiler flags.

## Be kind

Be friendly, patient and constructive. Everyone was new to FFTs once.

## Licence

By contributing, you agree that your contributions are licensed under the [Apache License 2.0](LICENSE), the same as the rest of the project.