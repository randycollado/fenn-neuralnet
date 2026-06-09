#![allow(unused)]

use crate::matrixlib::FennVector;

#[macro_export]
macro_rules! normalized_float_with_bound{
    ($f: expr, $upper_bound: expr) => {
        ($f.is_finite() && $f < $upper_bound)
    };
}

// Per-feature min-max normalize into [0, 1]. No-ops constant features.
pub fn normalize_data(data: &mut [(FennVector, FennVector)]) {
    if data.is_empty() {
        return;
    }

    let num_features = data[0].0.len();
    let mut mins = vec![f64::MAX; num_features];
    let mut maxs = vec![f64::MIN; num_features];

    for (x, _) in data.iter() {
        for i in 0..num_features {
            mins[i] = mins[i].min(x[i]);
            maxs[i] = maxs[i].max(x[i]);
        }
    }

    for (x, _) in data.iter_mut() {
        let mut out = Vec::with_capacity(num_features);
        for i in 0..num_features {
            let range = maxs[i] - mins[i];
            if range > 0.0 {
                out.push((x[i] - mins[i]) / range);
            } else {
                out.push(x[i]);
            }
        }
        *x = FennVector::from_vec(out);
    }
}