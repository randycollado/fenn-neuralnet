#![allow(unused)]

pub mod modellib;
pub mod util_lib;

// matrixlib was extracted into its own crate; re-export so that
// existing `crate::matrixlib::*` paths keep resolving unchanged.
pub mod matrixlib {
    pub use ::matrixlib::*;
}

use std::fs::File;
use std::io::{BufRead, BufReader};

use rand::Rng;
use rand::distributions::{Distribution, Uniform};

use crate::matrixlib::FennVector;

pub fn load_iris_dataset(path: &str) -> Result<Vec<(FennVector, FennVector)>, std::io::Error> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    let mut data = Vec::new();

    for line in reader.lines() {
        let line = line?;
        if line.is_empty() || line.starts_with("sepal") {
            continue;
        }

        let parts: Vec<&str> = line.split(',').collect();
        if parts.len() < 5 {
            continue;
        }

        let features: Result<Vec<f64>, _> = parts[0..4]
            .iter()
            .map(|s| s.trim().parse::<f64>())
            .collect();

        if let Ok(features) = features {
            let species = parts[4].trim();
            let label = match species {
                "Iris-setosa" => [1.0, 0.0, 0.0],
                "Iris-versicolor" => [0.0, 1.0, 0.0],
                "Iris-virginica" => [0.0, 0.0, 1.0],
                _ => continue,
            };

            data.push((FennVector::from_vec(features), FennVector::from_slice(&label)));
        }
    }

    Ok(data)
}

// Synthetic single-output regression: y = w·x + b + noise, with x, w, b ~ U(-1, 1)
// and noise ~ U(-noise_mag, noise_mag). See sklearn.datasets.make_regression for inspiration
pub fn make_regression(n_samples: usize, n_features: usize, noise_mag: f64) -> Vec<(FennVector, FennVector)> {
    let mut rng = rand::thread_rng();
    let unit = Uniform::new(-1.0, 1.0);

    let true_w: Vec<f64> = (0..n_features).map(|_| unit.sample(&mut rng)).collect();
    let true_b: f64 = unit.sample(&mut rng);

    let mut data = Vec::with_capacity(n_samples);
    for _ in 0..n_samples {
        let x: Vec<f64> = (0..n_features).map(|_| unit.sample(&mut rng)).collect();
        let signal: f64 = true_w.iter().zip(&x).map(|(w, xi)| w * xi).sum::<f64>() + true_b;
        let noise = if noise_mag > 0.0 { rng.gen_range(-noise_mag..noise_mag) } else { 0.0 };
        let y = signal + noise;
        data.push((FennVector::from_vec(x), FennVector::from_vec(vec![y])));
    }
    data
}

// UCI optdigits: 65 comma-separated ints per line, no header.
// First 64 are 8x8 pixel intensities (0..16), last is the digit label (0..9).
pub fn load_digits_dataset(path: &str) -> Result<Vec<(FennVector, FennVector)>, std::io::Error> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    let mut data = Vec::new();

    for line in reader.lines() {
        let line = line?;
        if line.is_empty() {
            continue;
        }
        let parts: Vec<&str> = line.split(',').collect();
        if parts.len() != 65 {
            continue;
        }

        let features: Result<Vec<f64>, _> = parts[0..64]
            .iter()
            .map(|s| s.trim().parse::<f64>())
            .collect();

        let label_idx: Result<usize, _> = parts[64].trim().parse();

        if let (Ok(features), Ok(idx)) = (features, label_idx) {
            if idx >= 10 { continue; }
            let mut label = [0f64; 10];
            label[idx] = 1.0;

            data.push((FennVector::from_vec(features), FennVector::from_slice(&label)));
        }
    }

    Ok(data)
}
