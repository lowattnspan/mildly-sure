//! L0, AnyJev's two label-free corrections:
//!
//! 1. Permutation marginalization (Zheng et al., ICLR 2024): show the options in every cyclic shift (for yes/no, both
//!    phrasings), then average each option's log-probability across shifts. If the bias is additive in logit space
//!    this removes it exactly, and the answer no longer depends on how the options were listed.
//! 2. Prior correction: divide by the model's own lean, estimated without labels either from the running mean over
//!    real inputs to the same question (batch, Zhou et al., ICLR 2024; the default) or from content-free inputs
//!    such as "N/A" (Zhao et al., ICML 2021), then renormalize.

pub const EPS_PRIOR: f64 = 1e-8;
const EPS_LOG: f64 = 1e-12;

pub fn softmax(lp: &[f64]) -> Vec<f64> {
    let m = lp.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = lp.iter().map(|x| (x - m).exp()).collect();
    let s: f64 = e.iter().sum();
    if !s.is_finite() || s <= 0.0 {
        // nothing usable came in (all minus infinity, or a NaN): say "no preference", never NaN
        return vec![1.0 / lp.len().max(1) as f64; lp.len()];
    }
    e.iter().map(|x| x / s).collect()
}

/// perm[j] = original option index shown at position j.
pub fn cyclic_shifts(k: usize, max_permutations: Option<usize>) -> Vec<Vec<usize>> {
    let n = max_permutations.map_or(k, |m| m.clamp(1, k));
    (0..n).map(|s| (0..k).map(|j| (j + s) % k).collect()).collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Combine {
    /// Geometric mean of each option's probability across shifts: removes an additive position bias exactly.
    LogMean,
    /// Arithmetic mean, the form in the paper; only invariant to rotations of the original list.
    Mean,
}

/// p_by_perm: [P][K] distributions by position. Returns [K] by original option.
pub fn marginalize(p_by_perm: &[Vec<f64>], perms: &[Vec<usize>], combine: Combine) -> Vec<f64> {
    let k = p_by_perm[0].len();
    let mut per_option = vec![vec![0.0; k]; p_by_perm.len()];
    for (s, perm) in perms.iter().enumerate() {
        for (j, &i) in perm.iter().enumerate() {
            per_option[s][i] = p_by_perm[s][j];
        }
    }
    let p = p_by_perm.len() as f64;
    let out: Vec<f64> = match combine {
        Combine::LogMean => {
            let z: Vec<f64> = (0..k).map(|i| per_option.iter().map(|r| r[i].max(EPS_LOG).ln()).sum::<f64>() / p).collect();
            let m = z.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            z.iter().map(|x| (x - m).exp()).collect()
        }
        Combine::Mean => (0..k).map(|i| per_option.iter().map(|r| r[i]).sum::<f64>() / p).collect(),
    };
    let s: f64 = out.iter().sum();
    out.iter().map(|x| x / s).collect()
}

/// Share of permutations whose top option disagrees with the first permutation's. 0 means order-invariant here.
pub fn flip_rate(p_by_perm: &[Vec<f64>], perms: &[Vec<usize>]) -> f64 {
    let winners: Vec<usize> = p_by_perm.iter().zip(perms).map(|(p, perm)| perm[argmax(p)]).collect();
    if winners.len() <= 1 {
        return 0.0;
    }
    winners[1..].iter().filter(|&&w| w != winners[0]).count() as f64 / (winners.len() - 1) as f64
}

pub fn argmax(p: &[f64]) -> usize {
    p.iter().enumerate().fold((0, f64::NEG_INFINITY), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0
}

fn normalize_floor(mut p: Vec<f64>, eps: f64) -> Vec<f64> {
    for x in p.iter_mut() {
        *x = x.max(eps);
    }
    let s: f64 = p.iter().sum();
    p.iter().map(|x| x / s).collect()
}

/// The mean of several [K] distributions (content-free probes, or a batch of real inputs), floored and renormalized.
pub fn mean_prior(rows: &[Vec<f64>]) -> Vec<f64> {
    let k = rows[0].len();
    let n = rows.len() as f64;
    normalize_floor((0..k).map(|i| rows.iter().map(|r| r[i]).sum::<f64>() / n).collect(), EPS_PRIOR)
}

/// normalize(p_raw / prior^strength)
pub fn apply_contextual(p_raw: &[f64], prior: &[f64], strength: f64) -> Vec<f64> {
    let p = p_raw.iter().zip(prior).map(|(a, b)| a / b.powf(strength).max(EPS_PRIOR)).collect();
    normalize_floor(p, EPS_PRIOR)
}

#[cfg(test)]
mod tests {
    //! The same cases as AnyJev's tests/test_calibrate.py.
    use super::*;

    fn close(a: &[f64], b: &[f64], tol: f64) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() < tol)
    }

    #[test]
    fn contextual_removes_an_additive_prior_exactly() {
        let content = [1.0, 0.2, -0.5];
        let bias = [2.0, -1.0, 0.5];
        let p_raw = softmax(&content.iter().zip(&bias).map(|(c, b)| c + b).collect::<Vec<_>>());
        let prior = mean_prior(&vec![softmax(&bias); 3]);
        assert!(close(&apply_contextual(&p_raw, &prior, 1.0), &softmax(&content), 1e-9));
    }

    #[test]
    fn softmax_of_nothing_usable_is_no_preference() {
        assert_eq!(softmax(&[f64::NEG_INFINITY, f64::NEG_INFINITY]), vec![0.5, 0.5]);
        assert_eq!(softmax(&[f64::NAN, 0.0]), vec![0.5, 0.5]);
        assert!(close(&softmax(&[0.0, f64::NEG_INFINITY]), &[1.0, 0.0], 1e-12));
    }

    #[test]
    fn the_readme_worked_example() {
        // P(Yes) = 0.62 raw, prior P(Yes) = 0.70 -> 0.41 after correction
        let p = apply_contextual(&[0.62, 0.38], &[0.70, 0.30], 1.0);
        assert!((p[0] - 0.4115).abs() < 1e-3, "{p:?}");
    }

    #[test]
    fn cyclic_shifts_cover_every_position() {
        let perms = cyclic_shifts(5, None);
        assert_eq!(perms.len(), 5);
        for i in 0..5 {
            let mut col: Vec<usize> = perms.iter().map(|p| p[i]).collect();
            col.sort();
            assert_eq!(col, vec![0, 1, 2, 3, 4]);
        }
        assert_eq!(cyclic_shifts(5, Some(2)).len(), 2);
    }

    #[test]
    fn marginalize_maps_positions_back_to_options() {
        let perms = cyclic_shifts(3, None);
        let always_first = vec![vec![1.0, 0.0, 0.0]; 3];
        assert!(close(&marginalize(&always_first, &perms, Combine::LogMean), &[1.0 / 3.0; 3], 1e-9));
        assert_eq!(flip_rate(&always_first, &perms), 1.0);
    }

    const CONTENT: [f64; 4] = [0.3, 1.2, -0.4, 0.9];
    const POS_BIAS: [f64; 4] = [1.5, 0.0, 0.0, -0.5];

    fn run(order: [usize; 4], combine: Combine) -> Vec<f64> {
        let perms = cyclic_shifts(4, None);
        let c: Vec<f64> = order.iter().map(|&i| CONTENT[i]).collect();
        let p: Vec<Vec<f64>> = perms.iter().map(|perm| softmax(&(0..4).map(|j| c[perm[j]] + POS_BIAS[j]).collect::<Vec<_>>())).collect();
        let m = marginalize(&p, &perms, combine);
        let mut back = vec![0.0; 4];
        for (pos, &i) in order.iter().enumerate() {
            back[i] = m[pos];
        }
        back
    }

    #[test]
    fn logmean_removes_additive_position_bias_exactly() {
        assert!(close(&run([0, 1, 2, 3], Combine::LogMean), &softmax(&CONTENT), 1e-12));
    }

    #[test]
    fn logmean_ignores_the_original_listing_order() {
        assert!(close(&run([0, 1, 2, 3], Combine::LogMean), &run([2, 0, 3, 1], Combine::LogMean), 1e-12));
    }

    #[test]
    fn mean_is_invariant_to_rotation_only() {
        let a = run([0, 1, 2, 3], Combine::Mean);
        assert!(close(&a, &run([1, 2, 3, 0], Combine::Mean), 1e-12));
        assert!(!close(&a, &run([2, 0, 3, 1], Combine::Mean), 1e-6));
        assert_eq!(argmax(&a), 1);
    }
}
