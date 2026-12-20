// SPDX-License-Identifier: GPL-3.0-only
use core::f64::consts::{E, PI};

#[inline]
pub fn root(v: f64) -> f64 {
    #[cfg(target_arch = "x86_64")]
    {
        use core::arch::x86_64::{_mm_cvtsd_f64, _mm_set_sd, _mm_sqrt_sd};
        let a = unsafe { _mm_set_sd(v) };
        unsafe { _mm_cvtsd_f64(_mm_sqrt_sd(a, a)) }
    }
    #[cfg(target_arch = "aarch64")]
    {
        let x: f64;
        unsafe {
            core::arch::asm!("fsqrt {x:d}, {v:d}",x=out(vreg)x,v=in(vreg)v,options(pure,nomem,nostack));
        }
        x
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        if v == 0. {
            return 0.;
        }
        let mut x = f64::from_bits((v.to_bits() >> 1) + 0x1ff8000000000000);
        for _ in 0..6 {
            x = 0.5 * (x + v / x);
        }
        x
    }
}

// atan on the half angle of atan(sqrt((1-c)/(1+c))). Argument <= sqrt(2)-1.
pub fn angle(c: f64) -> f64 {
    let a = c.abs().min(1.);
    let z = root(1. - a) / (root(1. + a) + core::f64::consts::SQRT_2);
    let mut p = 0.;
    for n in (0..23).rev() {
        p = 1. / (2 * n + 1) as f64 - z * z * p;
    }
    if c < 0. {
        PI - 4. * z * p
    } else {
        4. * z * p
    }
}

pub fn surprise(r: f64) -> f64 {
    if r <= 1. {
        return 0.;
    }
    if r >= E {
        return 1.;
    }
    let z = (r - 1.) / (r + 1.);
    let mut p = 0.;
    for n in (0..26).rev() {
        p = 1. / (2 * n + 1) as f64 + z * z * p;
    }
    2. * z * p
}

#[cfg(test)]
mod tests {
    #[test]
    fn comparison() {
        for k in 0..=4096 {
            let v = k as f64 / 2048. - 1.;
            assert!((super::angle(v) - v.acos()).abs() < 2e-15);
            let q = 2. + v;
            assert!((super::surprise(q) - q.ln().min(1.)).abs() < 2e-15);
        }
    }
}
