# Features

### Constants as layer sizes ☑

`compose_layers!` takes layer sizes as const expressions: integer literals, constants (`compose_layers!(Net, INPUT_SIZE, HIDDEN_SIZE, OUTPUT_SIZE)`) or expressions (`N * 2`). Each is put into braces where it is used as a const generic argument.

Legend:
* ☐ - not yet done
* ☑ - done

### Explicit SIMD forward pass ☐

The forward pass relies on the compiler's auto-vectorization with the baseline x86-64 instruction set (SSE2). It doesn't use explicit SIMD (`std::arch` intrinsics, `std::simd` or SIMD crates) or CPU specific instruction sets (AVX2, FMA). Read this before changing that.

**Measurements** (December 2026, Core Ultra 7 265K, pinned to a performance core, `proceed 24-16-16` benchmark, after the "Faster forward pass" changes):

| Build | `proceed 24-16-16` |
|---|---|
| default target (x86-64, SSE2) | 67 ns |
| `RUSTFLAGS="-C target-cpu=native"` (AVX2 + FMA) | 90 ns |

In the `bugs` simulator, the native build made the brain forward pass slower (71 ns → 120 ns) and a whole simulation step equally fast. So simply compiling for a newer CPU is not an improvement.

**Why wider vectors don't help with the current layout.**
- Neurons are computed one at a time. Each neuron's dot product is short (16–24 inputs in `bugs`).
- With 256-bit vectors, the 8 partial sums of `dot` fit in 2 registers, so FMA leaves only 2 dependency chains per neuron.
- The vectors then have to be reduced to a single value with shuffles.
- For such short sums, that overhead outweighs the wider arithmetic.

**Done: several neurons side by side** (branch `transposed-forward`). Each `PerceptronLayer` keeps an input-major copy of its weights (`Transposed`, contiguous across neurons) and accumulates one vector of outputs per input: `out[j] += w[i][j] * input[i]` with `j` vectorized. It needs no horizontal reductions, and every addition is in the same order as a sequential sum (the bias is subtracted at the end). The API and the serialized format are unchanged:
- the copy is made on the first forward pass (`OnceLock`, so layers stay `Send + Sync`), `perceptrons_mut()` drops it, and serde skips it;
- `proceed 24-16-16`: 67.5 ns → 35.7 ns (-47%); `proceed` 16-8-8 is unchanged (its sizes are multiples of the old 8 partial sums, so it had no leftovers).

Wider vectors may help now that neurons are computed side by side: worth measuring again with `target-cpu=native` before any explicit SIMD work.

**Constraints for any explicit SIMD work.**
- **Reproducibility.** Users such as `bugs` rely on seeded runs giving the same results on every machine. FMA rounds differently from a separate multiply and add, and code paths chosen at runtime (`is_x86_feature_detected!`, `#[target_feature]`, `multiversion`) make results depend on the CPU. Either keep one code path for all CPUs, or make CPU-specific paths opt-in and documented as non-reproducible.
- **Stable Rust.** CI builds with stable Rust; `std::simd` is nightly only. Use `std::arch` with runtime detection, or a stable SIMD crate.
- **Generic element type.** `T` is generic and stable Rust has no specialization, so explicit SIMD needs a separate path for concrete types (`f64`, maybe `f32`) next to the generic one.
- **Measure first.** Use the `proceed 24-16-16` benchmark, pinned to a performance core on hybrid CPUs (`taskset -c <core> cargo bench`), and check the effect in the user's benchmarks too. Only change the forward pass if it is a significant share of the user's run time.
