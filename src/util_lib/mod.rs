#![allow(unused)]

use std::ops::Deref;
use std::sync::LazyLock;
use rand::Rng;

use rand::{distributions::Uniform, rngs::ThreadRng};

use crate::matrixlib::FennVector;

pub fn gen_random_vec(size: usize, min: f64, max: f64) -> Vec<f64>
{
    //Not good at all
    let mut rng = ThreadRng::default();
    let distrib = Uniform::new(min, max);
    let vals = (0..size)
                            .map(|_| rng.sample(distrib))
                            .collect::<Vec<f64>>();

    vals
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