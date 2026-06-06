#![allow(unused)]

pub mod modellib;
pub mod matrixlib;
pub mod util_lib;

use std::fs::File;
use std::io::{BufRead, BufReader};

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
