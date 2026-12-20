// SPDX-License-Identifier: GPL-3.0-only
//! Fixed-source Schur reduction on an unscaled Cadence graph. Caller validates the graph.
use core::slice;

pub const H: usize = 64;
pub const STEPS: usize = 80;
pub const COLUMNS: usize = 69; // 64 association + 2 current + 2 previous motor potentials + count
pub const MAX_INPUTS: usize = 285;
const MOVE_SQUARED: f64 = 1.0e-20;

// Odd / even parts of the [9/9] Padé approximant of exp(2z). Here |z| <= 1.25.
#[inline(always)]
fn small(x: f64) -> f64 {
    let z = 0.5 * x;
    let s = z * z;
    let num = 34459425.0 + s * (4729725.0 + s * (135135.0 + s * (990.0 + s)));
    let den = 34459425.0 + s * (16216200.0 + s * (945945.0 + s * (13860.0 + s * 45.0)));
    let scale = if x < 0.0 { 0.1 } else { 1.0 };
    (z * num / den) * scale
}

#[inline(always)]
pub fn phi(x: f64) -> f64 {
    if x.abs() <= 2.5 {
        return small(x);
    }
    if x.is_nan() {
        return f64::NAN;
    }
    let v = x.abs().min(40.0);
    let k = if v <= 5.0 {
        1
    } else if v <= 10.0 {
        2
    } else if v <= 20.0 {
        3
    } else {
        4
    };
    let mut a = small(v / (1u32 << k) as f64);
    for _ in 0..k {
        a = 2.0 * a / (1.0 + a * a);
    }
    if x < 0.0 {
        -0.1 * a
    } else {
        a
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Recurrent {
    pub w: [[f64; H]; 2],
    pub r: [[f64; H]; 2],
    pub bias: [f64; 2],
}

#[derive(Clone, Copy)]
pub struct Point {
    pub hidden: [f64; H],
    pub volts: [f64; H],
    pub motor: [f64; 2],
    pub previous: [f64; 2],
    pub fired: [f64; 2],
    pub steps: usize,
}

impl Point {
    pub const ZERO: Self = Self {
        hidden: [0.0; H],
        volts: [0.0; H],
        motor: [0.0; 2],
        previous: [0.0; 2],
        fired: [0.0; 2],
        steps: 0,
    };
}

impl Recurrent {
    pub fn solve(&self, offer: &[f64; H], out: &mut Point) -> bool {
        // Decide once for the whole solve. Outside this box use the range-reduced evaluator.
        let fast =
            (0..H).all(|i| offer[i].abs() + self.r[0][i].abs() + self.r[1][i].abs() <= 2.4999);
        if fast {
            #[cfg(target_arch = "x86_64")]
            // These variants use the identical scalar expression and the same reduction order.
            match crate::dispatch::width() {
                512 => return unsafe { self.avx512(offer, out) },
                256 => return unsafe { self.avx2(offer, out) },
                _ => {}
            }
            self.iterate::<true>(offer, out)
        } else {
            self.iterate::<false>(offer, out)
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    unsafe fn avx512(&self, offer: &[f64; H], out: &mut Point) -> bool {
        self.iterate::<true>(offer, out)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn avx2(&self, offer: &[f64; H], out: &mut Point) -> bool {
        self.iterate::<true>(offer, out)
    }

    #[inline(always)]
    fn iterate<const SMALL: bool>(&self, offer: &[f64; H], out: &mut Point) -> bool {
        let mut m = [0.0_f64; 2];
        let mut code = [0.0_f64; 2];
        for k in 1..=STEPS {
            for (i, &fixed) in offer.iter().enumerate() {
                let a = fixed + (code[0] * self.r[0][i] + code[1] * self.r[1][i]);
                out.volts[i] = a;
                out.hidden[i] = if SMALL { small(a) } else { phi(a) };
            }
            let (mut u, mut v) = (0.0, 0.0);
            for i in 0..H {
                u += out.hidden[i] * self.w[0][i];
                v += out.hidden[i] * self.w[1][i];
            }
            u += self.bias[0];
            v += self.bias[1];
            let x = u - m[0];
            let y = v - m[1];
            let delta = x * x + y * y;
            if !delta.is_finite() {
                return false;
            }
            code = [phi(u), phi(v)];
            if delta <= MOVE_SQUARED {
                out.motor = [u, v];
                out.previous = m;
                out.fired = code;
                out.steps = k;
                return true;
            }
            m = [u, v];
        }
        false
    }
}

/// The C caller supplies contiguous binary64 row-major x[n,d], s[64,d], w[2,64],
/// r[64,2], bias[66] and output[n,69]. Only the first d active pure sources contribute.
///
/// # Safety
/// Pointers must be aligned and valid for the specified dimensions. The output must
/// be exclusively owned and disjoint from all inputs. Call only on certified graphs.
#[no_mangle]
pub unsafe extern "C" fn tfcd_solve_batch(
    n: usize,
    d: usize,
    x: *const f64,
    s: *const f64,
    w: *const f64,
    r: *const f64,
    bias: *const f64,
    output: *mut f64,
) -> i32 {
    if !(1..=100_000).contains(&n)
        || !(1..=MAX_INPUTS).contains(&d)
        || [x, s, w, r, bias, output.cast_const()]
            .iter()
            .any(|p| p.is_null() || !p.is_aligned())
    {
        return -1;
    }
    let (obs, source, b, weights, back, result) = unsafe {
        (
            slice::from_raw_parts(x, n * d),
            slice::from_raw_parts(s, H * d),
            &*bias.cast::<[f64; 66]>(),
            &*w.cast::<[[f64; H]; 2]>(),
            &*r.cast::<[[f64; 2]; H]>(),
            slice::from_raw_parts_mut(output, n * COLUMNS),
        )
    };
    if !obs
        .iter()
        .chain(source)
        .chain(b)
        .chain(weights.iter().flatten())
        .chain(back.iter().flatten())
        .all(|t| t.is_finite())
    {
        return -2;
    }
    crate::dispatch::initialize();
    let mut graph = Recurrent {
        w: *weights,
        r: [[0.0; H]; 2],
        bias: [b[64], b[65]],
    };
    for (i, a) in back.iter().enumerate() {
        graph.r[0][i] = a[0];
        graph.r[1][i] = a[1];
    }
    let mut inputs = [0.; MAX_INPUTS];
    let mut offer = [0.; H];
    let mut state = Point::ZERO;
    for (idx, (frame, out)) in obs
        .chunks_exact(d)
        .zip(result.chunks_exact_mut(COLUMNS))
        .enumerate()
    {
        for i in 0..d {
            inputs[i] = phi(frame[i]);
        }
        for (j, row) in source.chunks_exact(d).enumerate() {
            let mut v = 0.;
            for i in 0..d {
                v += row[i] * inputs[i];
            }
            offer[j] = v + b[j];
        }
        if !graph.solve(&offer, &mut state) {
            return (idx + 1) as i32;
        }
        out[..H].copy_from_slice(&state.volts);
        out[64..66].copy_from_slice(&state.motor);
        out[66..68].copy_from_slice(&state.previous);
        out[68] = state.steps as f64;
    }
    0
}

/// Apply the same activation used on the hot path to a diagnostic voltage trace.
///
/// # Safety
/// The buffer must be aligned and exclusively writable for n doubles.
#[no_mangle]
pub unsafe extern "C" fn tfcd_emit(v: *mut f64, n: usize) -> i32 {
    if v.is_null() || !v.is_aligned() || n > 100_000 * 66 {
        return -1;
    }
    for x in unsafe { slice::from_raw_parts_mut(v, n) } {
        if !x.is_finite() {
            return -2;
        }
        *x = phi(*x);
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn activation_extremes_and_joins() {
        for i in -32768..=32768 {
            let v = i as f64 / 256.;
            let target = (v * 0.5).tanh() * if v < 0.0 { 0.1 } else { 1.0 };
            assert!((phi(v) - target).abs() < 4.0e-15);
        }
        assert!(phi(f64::NAN).is_nan());
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn every_supported_width_preserves_the_reduction_order() {
        crate::dispatch::initialize();
        let width = crate::dispatch::width();
        let mut rec = Recurrent {
            w: [[0.; H]; 2],
            r: [[0.; H]; 2],
            bias: [0.015, -0.042],
        };
        for j in 0..2 {
            for i in 0..H {
                rec.r[j][i] = ((i * 7 + j * 13) % 33) as f64 * 0.006 - 0.09;
                rec.w[j][i] = ((i * 13 + j * 7) % 25) as f64 * 0.008 - 0.11;
            }
        }
        for step in 0..256 {
            let offer =
                core::array::from_fn(|i| ((step * 127 + i * 535) % 1000) as f64 * 0.004 - 2.);
            let mut base = Point::ZERO;
            assert!(rec.iterate::<true>(&offer, &mut base));
            for lanes in [256, 512] {
                if width < lanes {
                    continue;
                }
                let mut other = Point::ZERO;
                assert!(if lanes == 512 {
                    unsafe { rec.avx512(&offer, &mut other) }
                } else {
                    unsafe { rec.avx2(&offer, &mut other) }
                });
                assert_eq!(base.motor.map(f64::to_bits), other.motor.map(f64::to_bits));
                assert_eq!(
                    base.previous.map(f64::to_bits),
                    other.previous.map(f64::to_bits)
                );
                assert_eq!(base.volts.map(f64::to_bits), other.volts.map(f64::to_bits));
                assert_eq!(
                    base.hidden.map(f64::to_bits),
                    other.hidden.map(f64::to_bits)
                );
                assert_eq!(base.fired.map(f64::to_bits), other.fired.map(f64::to_bits));
                assert_eq!(base.steps, other.steps);
            }
        }
        println!("dispatch,{width},256,0");
    }

    #[test]
    fn invalid_or_oscillating_graph_is_refused() {
        let mut rec = Recurrent {
            w: [[0.; H]; 2],
            r: [[0.; H]; 2],
            bias: [1., 0.],
        };
        rec.w[0][0] = -16.;
        rec.r[0][0] = 4.;
        let mut state = Point::ZERO;
        assert!(!rec.solve(&[0.; H], &mut state));
        rec.w[0][0] = f64::NAN;
        assert!(!rec.solve(&[0.; H], &mut state));
    }
}
