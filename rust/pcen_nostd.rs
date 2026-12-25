// SPDX-FileCopyrightText: 2026 Florian Angulo
// SPDX-License-Identifier: AGPL-3.0-or-later
//! Noyau PCEN causal strictement `no_std`-compatible (zéro heap, zéro `std`, zéro FPU en boucle chaude).
//!
//! Conçu pour compilation directe sur microcontrôleurs ultra-basse consommation
//! (`thumbv6m-none-eabi` / Cortex-M0+ / MSP430 FRAM) :
//! - État IIR `M[F]` stocké sur pile en `u32` (Q16.16) : `4 * F` octets RAM ;
//! - Sérialisation FeRAM ultra-compacte en `u16` (Q8.8) : `2 * F` octets FRAM ;
//! - Filtre IIR par décalage binaire pur `s = 2^-SHIFT_K` ;
//! - Approximation entière rapide de l'AGC/DRC via `leading_zeros` (log2 entier) sans aucun `powf`.

/// État PCEN causal sur pile pour `F` bandes fréquentielles (zéro allocation dynamique).
#[derive(Clone, Debug)]
pub struct NoStdPcenState<const F: usize> {
    pub m_q16: [u32; F],
    pub initialized: bool,
}

impl<const F: usize> Default for NoStdPcenState<F> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const F: usize> NoStdPcenState<F> {
    pub const fn new() -> Self {
        Self {
            m_q16: [0u32; F],
            initialized: false,
        }
    }

    /// Exporte l'état `M[f]` dans un tampon FeRAM compact (`2 * F` octets, Q8.8 saturé).
    pub fn checkpoint_feram(&self, out_u16: &mut [u16; F]) {
        let mut f = 0;
        while f < F {
            let shifted = self.m_q16[f] >> 8;
            out_u16[f] = if shifted > (u16::MAX as u32) {
                u16::MAX
            } else {
                shifted as u16
            };
            f += 1;
        }
    }

    /// Restaure l'état `M[f]` depuis FeRAM avec mélange entier `w_q8 / 256` vers un prior.
    pub fn restore_feram(&mut self, saved_u16: &[u16; F], prior_q16: &[u32; F], w_q8: u32) {
        let w = if w_q8 > 256 { 256 } else { w_q8 };
        let inv_w = 256 - w;
        let mut f = 0;
        while f < F {
            let s_q16 = (saved_u16[f] as u32) << 8;
            let blended = ((s_q16 as u64) * (w as u64) + (prior_q16[f] as u64) * (inv_w as u64)) >> 8;
            self.m_q16[f] = blended as u32;
            f += 1;
        }
        self.initialized = true;
    }

    /// Traite une trame d'énergie `e_q16` (Q16.16) en entier pur (zéro FPU, zéro heap).
    ///
    /// Calcule un proxy AGC+DRC entier (racine carrée entière `isqrt` sur le ratio `E / (M + eps)`),
    /// correspondant au régime `alpha = 1.0, r = 0.5, delta = 0` en Q8.8.
    pub fn step_integer_q8(&mut self, e_q16: &[u32; F], shift_k: u32, eps_q16: u32, out_q8: &mut [u16; F]) {
        let k = shift_k.clamp(1, 15);
        let eps = if eps_q16 == 0 { 1 } else { eps_q16 };

        if !self.initialized {
            let mut f = 0;
            while f < F {
                self.m_q16[f] = e_q16[f];
                f += 1;
            }
            self.initialized = true;
        }

        let mut f = 0;
        while f < F {
            let e = e_q16[f] as i64;
            let prev = self.m_q16[f] as i64;
            let next = prev + ((e - prev) >> k);
            let m = if next < 0 { 0u32 } else { next as u32 };
            self.m_q16[f] = m;

            // AGC entier en Q16.16 : ratio_q16 = (e_q16 << 16) / (m + eps)
            // Avec k in [1..15] et eps >= 1, m >= floor(e / 2^k) => ratio_q16 < 2^31 => root_q8 <= 46_340.
            let denom = (m as u64) + (eps as u64);
            let ratio_q16 = ((e_q16[f] as u64) << 16) / denom;
            // DRC r = 0.5 : isqrt(ratio_q16) donne directement le résultat en Q8.8 !
            let root_q8 = isqrt_u64(ratio_q16);
            debug_assert!(root_q8 <= (u16::MAX as u64));
            out_q8[f] = root_q8 as u16;
            f += 1;
        }
    }
}

/// Racine carrée entière exacte `floor(sqrt(n))` sur `u64` sans débordement (y compris `u64::MAX`).
///
/// Utilise l'estimation initiale par `leading_zeros` (`<= 6` itérations de Newton).
#[inline]
pub const fn isqrt_u64(n: u64) -> u64 {
    if n < 2 {
        return n;
    }
    let bits = 64 - n.leading_zeros();
    let shift = bits.div_ceil(2);
    let mut x = if shift >= 32 {
        1u64 << 32
    } else {
        1u64 << shift
    };
    loop {
        let y = (x + n / x) >> 1;
        if y >= x {
            return x;
        }
        x = y;
    }
}

/// État sPCEN adaptatif causal sur pile (`no_std`, zéro heap, zéro FPU, `10 * F` octets RAM).
///
/// Adapte par trame et par bande :
/// - le pôle IIR `s_q16[f]` entre `s_min_q16` (gel harmonique) et `s_max_q16` (suivi bruit) ;
/// - l'exposant effectif `alpha` entre `alpha = 1.0` (bruit de fond) et `alpha ≈ 0.75` (harmoniques)
///   par interpolation entière entre `m + eps` et `isqrt((m + eps) << 16)`.
#[derive(Clone, Debug)]
pub struct AdaptiveNoStdPcenState<const F: usize> {
    pub m_q16: [u32; F],
    pub e_prev_q16: [u32; F],
    pub s_q16: [u16; F],
    pub initialized: bool,
}

impl<const F: usize> Default for AdaptiveNoStdPcenState<F> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const F: usize> AdaptiveNoStdPcenState<F> {
    pub const S_MIN_Q16: u16 = 524;   // ~0.008 * 65536
    pub const S_MID_Q16: u16 = 2621;  // ~0.040 * 65536
    pub const S_MAX_Q16: u16 = 22938; // ~0.350 * 65536

    pub const fn new() -> Self {
        Self {
            m_q16: [0u32; F],
            e_prev_q16: [0u32; F],
            s_q16: [Self::S_MID_Q16; F],
            initialized: false,
        }
    }

    #[inline]
    const fn min_u32(a: u32, b: u32) -> u32 {
        if a < b { a } else { b }
    }

    #[inline]
    const fn max_u32(a: u32, b: u32) -> u32 {
        if a > b { a } else { b }
    }

    /// Réseau sans branchement à 10 opérations `min`/`max` retournant le 2e minimum de 5 entrées.
    #[inline]
    pub const fn min2_of_5(x0: u32, x1: u32, x2: u32, x3: u32, x4: u32) -> u32 {
        let (a0, b0) = if x0 < x1 { (x0, x1) } else { (x1, x0) };
        let (a1, b1) = if x2 < x3 { (x2, x3) } else { (x3, x2) };
        let (m_lo, m_hi) = if a0 < a1 { (a0, a1) } else { (a1, a0) };
        let s_lo = Self::min_u32(b0, b1);
        let sec4 = Self::min_u32(m_hi, s_lo);
        Self::min_u32(sec4, Self::max_u32(m_lo, x4))
    }

    /// Repli scalaire borné pour `1 <= F <= 3` (évite tout chevauchement ou sous-débordement `F - 2`).
    #[inline]
    fn local_floor_5_small(e_q16: &[u32; F], f: usize) -> u32 {
        if F == 0 {
            return 0;
        }
        let mut min1 = u32::MAX;
        let mut min2 = u32::MAX;
        let mut d: isize = -2;
        while d <= 2 {
            let idx_raw = (f as isize) + d;
            let idx = if idx_raw < 0 {
                0usize
            } else if idx_raw >= (F as isize) {
                F - 1
            } else {
                idx_raw as usize
            };
            let v = e_q16[idx];
            if v <= min1 {
                min2 = min1;
                min1 = v;
            } else if v < min2 {
                min2 = v;
            }
            d += 1;
        }
        if min2 == u32::MAX { min1 } else { min2 }
    }

    /// Pré-calcule en 1 passe le plancher spectral local sur `[f-2..f+2]` pour toutes les bandes.
    ///
    /// Sous garde `F >= 4`, sépare Prologue (`0, 1`) / Corps vectorisable (`2..F-2`, 0 clamping) / Épilogue (`F-2, F-1`).
    pub fn compute_local_floors(e_q16: &[u32; F], out_floors: &mut [u32; F]) {
        if F == 0 {
            return;
        }
        if F < 4 {
            let mut f = 0;
            while f < F {
                out_floors[f] = Self::local_floor_5_small(e_q16, f);
                f += 1;
            }
            return;
        }

        out_floors[0] = Self::min_u32(e_q16[0], Self::max_u32(e_q16[1], e_q16[2]));
        out_floors[1] = Self::min2_of_5(e_q16[0], e_q16[0], e_q16[1], e_q16[2], e_q16[3]);
        let mut f = 2;
        while f < F - 2 {
            out_floors[f] = Self::min2_of_5(
                e_q16[f - 2],
                e_q16[f - 1],
                e_q16[f],
                e_q16[f + 1],
                e_q16[f + 2],
            );
            f += 1;
        }
        out_floors[F - 2] = Self::min2_of_5(
            e_q16[F - 4],
            e_q16[F - 3],
            e_q16[F - 2],
            e_q16[F - 1],
            e_q16[F - 1],
        );
        out_floors[F - 1] = Self::min_u32(e_q16[F - 1], Self::max_u32(e_q16[F - 2], e_q16[F - 3]));
    }

    /// Plancher spectral local (2e plus petite valeur sur `[f-2..f+2]`, zéro allocation).
    #[inline]
    fn local_floor_5(e_q16: &[u32; F], f: usize) -> u32 {
        if F < 4 {
            return Self::local_floor_5_small(e_q16, f);
        }
        if f == 0 {
            Self::min_u32(e_q16[0], Self::max_u32(e_q16[1], e_q16[2]))
        } else if f == 1 {
            Self::min2_of_5(e_q16[0], e_q16[0], e_q16[1], e_q16[2], e_q16[3])
        } else if f + 2 < F {
            Self::min2_of_5(
                e_q16[f - 2],
                e_q16[f - 1],
                e_q16[f],
                e_q16[f + 1],
                e_q16[f + 2],
            )
        } else if f == F - 2 {
            Self::min2_of_5(
                e_q16[F - 4],
                e_q16[F - 3],
                e_q16[F - 2],
                e_q16[F - 1],
                e_q16[F - 1],
            )
        } else {
            Self::min_u32(e_q16[F - 1], Self::max_u32(e_q16[F - 2], e_q16[F - 3]))
        }
    }

    /// Traite une trame d'énergie `e_q16` (Q16.16) en entier pur avec adaptation causale de `s` et `alpha`.
    /// Retourne `out_q8` (Q8.8) et `h_out_q8` (indice harmonique `0..255` par bande).
    pub fn step_adaptive_q8(
        &mut self,
        e_q16: &[u32; F],
        eps_q16: u32,
        out_q8: &mut [u16; F],
        h_out_q8: &mut [u8; F],
    ) {
        if F == 0 {
            return;
        }
        let eps = if eps_q16 == 0 { 1 } else { eps_q16 };

        if !self.initialized {
            let mut f = 0;
            while f < F {
                self.m_q16[f] = e_q16[f];
                self.e_prev_q16[f] = e_q16[f];
                self.s_q16[f] = Self::S_MID_Q16;
                f += 1;
            }
            self.initialized = true;
        }

        // 1. Non-stationnarité large bande du fond (moyenne des écarts plancher vs m_prev)
        //    Pré-calcule fl_buf[F] en une seule passe (élimine la double évaluation de local_floor_5).
        let mut fl_buf = [0u32; F];
        Self::compute_local_floors(e_q16, &mut fl_buf);
        let mut bg_sum: u64 = 0;
        let mut f = 0;
        while f < F {
            let fl = fl_buf[f] as u64;
            let mp = self.m_q16[f] as u64;
            let diff = fl.abs_diff(mp);
            let jump_q8 = (diff * 255) / (fl + mp + (eps as u64));
            bg_sum += jump_q8;
            f += 1;
        }
        let bg_mean_q8 = (bg_sum / (F as u64)) as u32;
        let bg_nonstat_q8 = if bg_mean_q8 > 16 {
            let scaled = ((bg_mean_q8 - 16) * 255) / 112;
            if scaled > 255 { 255 } else { scaled }
        } else {
            0
        };

        let s_bg_q16 = (Self::S_MID_Q16 as u32)
            + ((((Self::S_MAX_Q16 - Self::S_MID_Q16) as u32) * bg_nonstat_q8) >> 8);

        // 2. Mise à jour adaptative par bande
        f = 0;
        while f < F {
            let e = e_q16[f] as u64;
            let ep = self.e_prev_q16[f] as u64;
            let fl = fl_buf[f] as u64;

            let tonal_q8 = if e > fl {
                ((e - fl) * 255) / (e + fl + (eps as u64))
            } else {
                0
            };
            let flux_diff = e.abs_diff(ep);
            let flux_q8 = (flux_diff * 255) / (e + ep + (eps as u64));

            let h_q8 = if tonal_q8 > 64 {
                let raw = ((tonal_q8 - 64) * 255) / 191;
                let boosted = (raw * (192 + (flux_q8 >> 1))) >> 8;
                if boosted > 255 { 255u64 } else { boosted }
            } else {
                0u64
            };
            h_out_q8[f] = h_q8 as u8;

            // Cible de pôle s_target_q16
            let s_target = (((255 - h_q8) * (s_bg_q16 as u64) + h_q8 * (Self::S_MIN_Q16 as u64)) / 255) as i64;
            let s_cur = self.s_q16[f] as i64;
            let s_next = if s_target < s_cur {
                // Gel rapide (eta = 3/4)
                s_cur + (((s_target - s_cur) * 3) >> 2)
            } else {
                // Relâchement doux anti-zipper (eta = 1/8)
                s_cur + ((s_target - s_cur) >> 3)
            };
            let s_clamped = s_next.clamp(Self::S_MIN_Q16 as i64, Self::S_MAX_Q16 as i64) as u16;
            self.s_q16[f] = s_clamped;

            // Récurrence IIR à pôle variable
            let s64 = s_clamped as u64;
            let m_prev = self.m_q16[f] as u64;
            let m_next = (((65536 - s64) * m_prev + s64 * e) >> 16) as u32;
            self.m_q16[f] = m_next;
            self.e_prev_q16[f] = e_q16[f];

            // AGC entier à alpha adaptatif (alpha=1 -> m+eps, alpha=0.5 -> isqrt((m+eps)<<16))
            let denom_a1 = (m_next as u64) + (eps as u64);
            let denom_a05 = isqrt_u64(denom_a1 << 16);
            // h_q8 = 255 -> ~75% alpha=1 + 25% alpha=0.5 (alpha_eff ~ 0.875)
            let w_low = h_q8 >> 2; // 0..63 sur 256
            let denom_eff = ((256 - w_low) * denom_a1 + w_low * denom_a05) >> 8;
            let denom_safe = if denom_eff == 0 { 1 } else { denom_eff };
            // Court-circuit exact : floor(sqrt((e << 16) / denom_safe)) >= 65536 <=> e >= (denom_safe << 16)
            // (denom_safe < 2^33 => denom_safe << 16 < 2^49 < 2^64, sans overflow).
            out_q8[f] = if e >= (denom_safe << 16) {
                u16::MAX
            } else {
                let ratio_q16 = (e << 16) / denom_safe;
                let root_q8 = isqrt_u64(ratio_q16);
                debug_assert!(root_q8 <= (u16::MAX as u64));
                root_q8 as u16
            };
            f += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_nostd_pcen_zero_alloc_and_feram_roundtrip() {
        let mut st = NoStdPcenState::<8>::new();
        let e_bg = [65536u32; 8]; // 1.0 en Q16.16
        let mut out = [0u16; 8];
        st.step_integer_q8(&e_bg, 5, 1, &mut out);
        // ratio = 1.0 -> sqrt(1.0) = 1.0 -> 256 en Q8.8
        assert!((out[0] as i32 - 256).abs() <= 2);

        // Transitoire 16x plus fort sur bande 3 -> sqrt(16) = 4.0 -> ~1024 en Q8.8
        let mut e_burst = e_bg;
        e_burst[3] = 16 * 65536;
        st.step_integer_q8(&e_burst, 5, 1, &mut out);
        assert!(out[3] > 800 && out[3] > out[0] * 3);

        // Roundtrip FeRAM compact (16 octets pour 8 bandes)
        let mut ckpt = [0u16; 8];
        st.checkpoint_feram(&mut ckpt);
        let mut st2 = NoStdPcenState::<8>::new();
        st2.restore_feram(&ckpt, &e_bg, 256);
        assert!((st2.m_q16[3] as i64 - st.m_q16[3] as i64).abs() <= 256);
    }

    #[test]
    fn test_adaptive_nostd_pcen_harmonic_freeze_and_bg_tracking() {
        let mut st = AdaptiveNoStdPcenState::<16>::new();
        let e_bg = [65536u32; 16]; // 1.0 en Q16.16
        let mut out = [0u16; 16];
        let mut h_out = [0u8; 16];

        // Amorçage sur fond stationnaire
        for _ in 0..5 {
            st.step_adaptive_q8(&e_bg, 1, &mut out, &mut h_out);
        }

        // Arrivée d'une harmonique étroite sur la bande 8 (12x le fond)
        let mut e_harm = e_bg;
        e_harm[8] = 12 * 65536;
        st.step_adaptive_q8(&e_harm, 1, &mut out, &mut h_out);

        assert!(h_out[8] > 150, "harmonique non détectée: {}", h_out[8]);
        assert!(h_out[2] == 0, "bruit de fond faussement marqué: {}", h_out[2]);
        assert!(
            st.s_q16[8] < st.s_q16[2],
            "pôle s doit geler sur l'harmonique ({} < {})",
            st.s_q16[8],
            st.s_q16[2]
        );
        assert!(out[8] > out[2] * 2, "contraste harmonique insuffisant");

        // Saut de bruit de fond large bande (4x partout) -> s_q16 doit accélérer
        let e_jump = [4 * 65536u32; 16];
        st.step_adaptive_q8(&e_jump, 1, &mut out, &mut h_out);
        assert!(st.s_q16[2] > AdaptiveNoStdPcenState::<16>::S_MID_Q16);
    }

    #[test]
    fn test_isqrt_u64_no_overflow_and_integer_q8_extremes() {
        assert_eq!(isqrt_u64(0), 0);
        assert_eq!(isqrt_u64(1), 1);
        assert_eq!(isqrt_u64((1u64 << 31) - 1), 46_340);
        let r_max = isqrt_u64(u64::MAX);
        assert_eq!(r_max, (u32::MAX as u64));
        assert!(r_max * r_max <= u64::MAX);

        // Pire cas causal : état restauré à 0, entrée u32::MAX, shift_k = 15, eps = 1
        let mut st = NoStdPcenState::<4>::new();
        st.restore_feram(&[0u16; 4], &[0u32; 4], 256);
        let mut out = [0u16; 4];
        st.step_integer_q8(&[u32::MAX; 4], 15, 1, &mut out);
        assert_eq!(out[0], 46_340);
    }

    #[test]
    fn test_local_floor_5_branchless_parity_and_small_f() {
        fn check_parity<const F: usize>(e: &[u32; F]) {
            let mut got = [0u32; F];
            AdaptiveNoStdPcenState::<F>::compute_local_floors(e, &mut got);
            for (f, &val) in got.iter().enumerate() {
                assert_eq!(val, AdaptiveNoStdPcenState::<F>::local_floor_5_small(e, f));
                assert_eq!(val, AdaptiveNoStdPcenState::<F>::local_floor_5(e, f));
            }
        }

        check_parity::<0>(&[]);
        check_parity::<1>(&[42]);
        check_parity::<2>(&[90, 15]);
        check_parity::<3>(&[300, 10, 200]);
        check_parity::<4>(&[40, 10, 30, 20]);
        check_parity::<5>(&[100, 5, 80, 12, 90]);
        check_parity::<8>(&[70, 20, 90, 10, 60, 30, 80, 40]);

        // Test F=1, 2, 3 et court-circuit saturant u16::MAX sur step_adaptive_q8
        let mut st0 = AdaptiveNoStdPcenState::<0>::new();
        st0.step_adaptive_q8(&[], 1, &mut [], &mut []);

        let mut st3 = AdaptiveNoStdPcenState::<3>::new();
        let mut out3 = [0u16; 3];
        let mut h3 = [0u8; 3];
        st3.step_adaptive_q8(&[100, 200, 300], 1, &mut out3, &mut h3);

        let mut st_sat = AdaptiveNoStdPcenState::<4>::new();
        st_sat.initialized = true;
        st_sat.m_q16 = [0u32; 4];
        let mut out_sat = [0u16; 4];
        let mut h_sat = [0u8; 4];
        st_sat.step_adaptive_q8(&[u32::MAX; 4], 1, &mut out_sat, &mut h_sat);
        // Borne causale IIR uniforme (pcenAgc_uniform_bound) : pour s >= S_MIN_Q16 et eps >= 1,
        // sqrt(e / denom_eff) reste borné (~3274 << u16::MAX en Q8.8, ici 913 pour s = 5160/65536).
        assert_eq!(out_sat[0], 913);
        assert!(out_sat[0] <= 3_300);

        // Cas harmonique gelée (s = S_MIN_Q16 = 524, m_prev = 0, pic e[2] = u32::MAX)
        let mut st_harm = AdaptiveNoStdPcenState::<8>::new();
        st_harm.initialized = true;
        st_harm.s_q16 = [AdaptiveNoStdPcenState::<8>::S_MIN_Q16; 8];
        let mut e_spike = [0u32; 8];
        e_spike[2] = u32::MAX;
        let mut out_spike = [0u16; 8];
        let mut h_spike = [0u8; 8];
        st_harm.step_adaptive_q8(&e_spike, 1, &mut out_spike, &mut h_spike);
        assert!(out_spike[2] > 0 && out_spike[2] <= 3_300);
    }

    #[test]
    fn test_supercap_adaptive_pole_q16_q8() {
        let s_min = 524u32;   // ~0.008 en Q16.16
        let s_base = 5160u32; // ~0.0787 en Q16.16
        let v_low = 2u16 << 8;  // 2.0 V en Q8.8 (512)
        let v_high = 3u16 << 8; // 3.0 V en Q8.8 (768)

        // Sous v_low : repli strict sur s_min
        assert_eq!(supercap_adaptive_pole(s_base, s_min, 256, v_low, v_high), s_min);
        assert_eq!(supercap_adaptive_pole(s_base, s_min, v_low, v_low, v_high), s_min);

        // Au-dessus de v_high : plein régime s_base
        assert_eq!(supercap_adaptive_pole(s_base, s_min, v_high, v_low, v_high), s_base);
        assert_eq!(supercap_adaptive_pole(s_base, s_min, 900, v_low, v_high), s_base);

        // À mi-chemin (2.5 V = 640 en Q8.8) : interpolation exacte à la moyenne
        let mid = supercap_adaptive_pole(s_base, s_min, 640, v_low, v_high);
        assert_eq!(mid, (s_min + s_base) / 2);

        // Cas dégénéré v_high <= v_low : pas de division par zéro
        assert_eq!(supercap_adaptive_pole(s_base, s_min, 640, v_high, v_low), s_base);
        assert_eq!(supercap_adaptive_pole(s_base, s_min, v_high, v_high, v_high), s_base);
    }

    #[test]
    fn test_filter_vcap_q8_lowpass_and_hysteresis() {
        // Jitter ADC dans la bande morte (±4 LSB Q8.8 ~ ±15.6 mV) : ignoré
        assert_eq!(filter_vcap_q8(512, 515, 64, 4), 512);
        assert_eq!(filter_vcap_q8(512, 508, 64, 4), 512);

        // Écart au-delà de l'hystérésis : filtrage passe-bas entier alpha = 64/256 (0.25)
        let up = filter_vcap_q8(512, 640, 64, 4);
        assert_eq!(up, 512 + (128 * 64) / 256); // 544
        let down = filter_vcap_q8(640, 512, 64, 4);
        assert_eq!(down, 640 - (128 * 64) / 256); // 608

        // Garantie de progression >= 1 LSB hors bande morte même si (diff * alpha) < 256
        assert_eq!(filter_vcap_q8(512, 517, 16, 4), 513);
        assert_eq!(filter_vcap_q8(512, 507, 16, 4), 511);

        // alpha = 0 : gel complet ; alpha >= 256 : suivi direct (saturé à 256)
        assert_eq!(filter_vcap_q8(512, 768, 0, 0), 512);
        assert_eq!(filter_vcap_q8(512, 768, 256, 0), 768);
        assert_eq!(filter_vcap_q8(512, 768, 512, 0), 768);
    }

    #[test]
    fn test_supercap_adaptive_pole_multiband_nonuniform() {
        let s_base = [2580u32, 5160, 10320, 16384];
        let s_min = [262u32, 524, 1048, 2048];
        let v_low = 512u16;
        let v_high = 768u16;
        let mut out = [0u32; 4];

        // Sous v_low : toutes les bandes sur leur s_min respectif
        supercap_adaptive_pole_multiband(&s_base, &s_min, 400, v_low, v_high, &mut out);
        assert_eq!(out, s_min);

        // Au-dessus de v_high : toutes les bandes sur leur s_base respectif
        supercap_adaptive_pole_multiband(&s_base, &s_min, 800, v_low, v_high, &mut out);
        assert_eq!(out, s_base);

        // À mi-chemin (640) : chaque bande interpolée indépendamment
        supercap_adaptive_pole_multiband(&s_base, &s_min, 640, v_low, v_high, &mut out);
        for f in 0..4 {
            assert_eq!(out[f], (s_min[f] + s_base[f]) / 2);
        }
    }
}

/// Filtre passe-bas entier Q8.8 du 1er ordre avec bande morte d'hystérésis sur `v_cap`.
///
/// Supprime le jitter ADC près des seuils `v_low`/`v_high` sans FPU ni débordement :
/// - si `|raw_q8 - prev_q8| <= hysteresis_q8`, conserve `prev_q8` ;
/// - sinon applique `prev ± max(1, (|raw - prev| * alpha_q8) >> 8)` avec `alpha_q8` borné à `0..=256`.
#[inline]
pub const fn filter_vcap_q8(
    prev_q8: u16,
    raw_q8: u16,
    alpha_q8: u16,
    hysteresis_q8: u16,
) -> u16 {
    let diff = raw_q8.abs_diff(prev_q8);
    if diff <= hysteresis_q8 {
        return prev_q8;
    }
    let a = if alpha_q8 > 256 { 256 } else { alpha_q8 } as u32;
    let step = ((diff as u32) * a) >> 8;
    let step = if step == 0 && a > 0 { 1 } else { step };
    if raw_q8 > prev_q8 {
        prev_q8.saturating_add(step as u16)
    } else {
        prev_q8.saturating_sub(step as u16)
    }
}

/// Commutation énergétique multi-bandes non uniforme (`no_std`, zéro FPU, `O(F)`).
///
/// Évalue `supercap_adaptive_pole` indépendamment par bande avec des bornes `(s_base_q16[f], s_min_q16[f])`
/// adaptées au contenu fréquentiel (ex. basses lentes contre le vent, aiguës rapides pour les transitoires).
#[inline]
pub fn supercap_adaptive_pole_multiband<const F: usize>(
    s_base_q16: &[u32; F],
    s_min_q16: &[u32; F],
    v_cap_q8: u16,
    v_low_q8: u16,
    v_high_q8: u16,
    out_s_q16: &mut [u32; F],
) {
    let mut f = 0;
    while f < F {
        out_s_q16[f] = supercap_adaptive_pole(
            s_base_q16[f],
            s_min_q16[f],
            v_cap_q8,
            v_low_q8,
            v_high_q8,
        );
        f += 1;
    }
}

/// Commutation énergétique sur supercondensateur (`no_std`, zéro FPU, Q16.16 / Q8.8).
///
/// Couple le pôle adaptatif `s_base_q16` (Q16.16) à la tension du supercondensateur `v_cap_q8` (Q8.8) :
/// - `v_cap_q8 <= v_low_q8` : retourne `s_min_q16` (mode survie / économie d'énergie) ;
/// - `v_cap_q8 >= v_high_q8` : retourne `s_base_q16` (plein régime) ;
/// - entre les deux : interpolation linéaire entière sans débordement.
#[inline]
pub const fn supercap_adaptive_pole(
    s_base_q16: u32,
    s_min_q16: u32,
    v_cap_q8: u16,
    v_low_q8: u16,
    v_high_q8: u16,
) -> u32 {
    if s_base_q16 <= s_min_q16 {
        return s_base_q16;
    }
    if v_high_q8 <= v_low_q8 {
        return if v_cap_q8 >= v_high_q8 { s_base_q16 } else { s_min_q16 };
    }
    if v_cap_q8 <= v_low_q8 {
        return s_min_q16;
    }
    if v_cap_q8 >= v_high_q8 {
        return s_base_q16;
    }
    let span_v = (v_high_q8 - v_low_q8) as u64;
    let delta_v = (v_cap_q8 - v_low_q8) as u64;
    let span_s = (s_base_q16 - s_min_q16) as u64;
    s_min_q16 + ((span_s * delta_v) / span_v) as u32
}
