# Energy-Co-Adaptive FPU-Free PCEN for Intermittent Batteryless Acoustic Sensors

`no_std`, zero-allocation Q16.16/Q8.8 fixed-point PCEN front-end that couples IIR smoothing directly to supercapacitor voltage `V_cap`, with FeRAM checkpointing and formal arithmetic safety bounds.

![Intermittent energy harvesting profile and automatic FPU-free pole scaling](paper/figures/fig_supercap_vulgarisation.png)

## Repository Contents

- [`paper/paper.pdf`](paper/paper.pdf) — Preprint (9 pages, 30 references, 6 distinct figures).
- [`paper/paper.tex`](paper/paper.tex) — Standalone LaTeX source.
- [`rust/pcen_nostd.rs`](rust/pcen_nostd.rs) — `no_std` Rust implementation (`supercap_adaptive_pole`, `NoStdPcenState<F>`, `checkpoint_feram`, `restore_feram`).

## Key Properties

- **FPU-free & `no_std`:** pure integer Q16.16/Q8.8 arithmetic (no heap, no division by zero, no overflow in `u64` intermediates).
- **Verified bounds:** non-decreasing monotonicity in `s ∈ [s_min, s_base]`, interpolation error `< 2^-16`, FeRAM truncation error `< 2^-8` for `M_q16 < 2^24`, and BIBO stability.
- **Stress-tested:** 10,000/10,000 adversarial boundary iterations passed with `-C overflow-checks=yes`.

## Author

Florian Angulo — Independent Researcher
