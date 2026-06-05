#![allow(unused)]

mod modellib;
mod matrixlib;
mod util_lib;

use std::io::{self, Write, Sink, BufRead, BufReader};
use std::fs::File;
use std::path::Path;

use modellib::{Model, Activation, LayerDescriptor};
use matrixlib::FennMatrix;

use crate::modellib::EpochLog::{self, Detailed, Sparse};
use crate::modellib::WeightInitType::{self, One};
use crate::{matrixlib::FennVector, modellib::ModelDescriptor};


fn load_iris_dataset(path: &str) -> Result<Vec<(FennVector, FennVector)>, std::io::Error> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    let mut data = Vec::new();

    for line in reader.lines() {
        let line = line?;
        if line.is_empty() || line.starts_with("sepal") {
            continue; // Skip header
        }

        let parts: Vec<&str> = line.split(',').collect();
        if parts.len() < 5 {
            continue;
        }

        // Parse features: sepal_length, sepal_width, petal_length, petal_width
        let features: Result<Vec<f64>, _> = parts[0..4]
            .iter()
            .map(|s| s.trim().parse::<f64>())
            .collect();

        if let Ok(features) = features {
            // Parse species and convert to label
            let species = parts[4].trim();
            let label = match species {
                "Iris-setosa" => [0.0],
                "Iris-versicolor" => [0.5],
                "Iris-virginica" => [1.0],
                _ => continue,
            };

            let x = FennVector::from_vec(features);
            let y = FennVector::from_slice(&label);
            data.push((x, y));
        }
    }

    Ok(data)
}

// Normalize features to [0, 1] range
fn normalize_data(data: &mut [(FennVector, FennVector)]) {
    if data.is_empty() {
        return;
    }

    // Find min and max for each feature
    let num_features = data[0].0.len();
    let mut mins = vec![f64::MAX; num_features];
    let mut maxs = vec![f64::MIN; num_features];

    for (x, _) in data.iter() {
        for i in 0..num_features {
            mins[i] = mins[i].min(x[i]);
            maxs[i] = maxs[i].max(x[i]);
        }
    }

    // Normalize
    for (x, _) in data.iter_mut() {
        for i in 0..num_features {
            let range = maxs[i] - mins[i];
            if range > 0.0 {
                let normalized = (x[i] - mins[i]) / range;
                // Create a new vector with normalized values
                let mut features = vec![0.0; num_features];
                for j in 0..num_features {
                    features[j] = if i == j { normalized } else { x[j] };
                }
                *x = FennVector::from_vec(features);
            }
        }
    }
}

fn main()
{
    println!("Loading IRIS dataset...");
    match load_iris_dataset("Datasets/IRIS-Flower/IRIS.csv") {
        Ok(mut data) => {
            println!("Loaded {} samples", data.len());
            normalize_data(&mut data);

            // Split into train/test (80/20)
            let split_idx = (data.len() as f64 * 0.8) as usize;
            let test_data = data.split_off(split_idx);
            let train_data = data;

            println!("Training samples: {}, Test samples: {}", train_data.len(), test_data.len());

            // Create model
            let first = LayerDescriptor{
                layer_size: (8, 4),  // 4 IRIS features -> 8 neurons
                weight_init_type: modellib::WeightInitType::One,//modellib::WeightInitType::Random((-0.1, 0.1)),
                bias_init_type: modellib::WeightInitType::Zero,
                activation: Activation::Sig
            };
            let hidden = LayerDescriptor{
                layer_size: (4, 8),  // 8 -> 4 neurons
                weight_init_type: modellib::WeightInitType::One,//modellib::WeightInitType::Random((-0.1, 0.1)),
                bias_init_type: modellib::WeightInitType::Zero,
                activation: Activation::Sig
            };
            let output = LayerDescriptor{
                layer_size: (1, 4),  // 4 -> 1 output
                weight_init_type: modellib::WeightInitType::One,//modellib::WeightInitType::Random((-0.1, 0.1)),
                bias_init_type: modellib::WeightInitType::Zero,
                activation: Activation::Iden
            };

            let layer_descs = vec![first, hidden, output];
            let model_desc = ModelDescriptor{
                layer_descriptors: layer_descs,
                loss_kind: modellib::LossKind::MSE
            };

            let mut model = Model::new(model_desc);

            //println!("{}", model);

            // Training parameters
            const LEARNING_RATE: f64 = 0.05;
            const MAX_EPOCHS: u64 = 5000;
            const STOP_LOSS_VAL: f64 = 1e-2;
            const PRINT_EPOCHS: EpochLog = Sparse;

            // Train on all samples for multiple epochs
            println!("\n=== Starting Training ===");
            model.train(LEARNING_RATE, MAX_EPOCHS, STOP_LOSS_VAL, PRINT_EPOCHS, &train_data);

            // Test on test set
            println!("\n=== Testing ===");
            let mut correct = 0;
            let mut test_loss = 0.0;

            for (x, y_actual) in test_data.iter() {
                let y_pred = model.predict(x, false).expect("Prediction failed");
                let sample_loss = model.calc_loss(&y_pred, y_actual)
                    .fold(0.0, |acc, &val| acc + val);
                test_loss += sample_loss;

                // Check if prediction is close to actual (within 0.2)
                let pred_val = y_pred[0];
                let actual_val = y_actual[0];
                if (pred_val - actual_val).abs() < 0.2 {
                    correct += 1;
                }

                if test_data.len() < 20 {
                    println!("Pred: {:.4}, Actual: {:.4}, Loss: {:.6}", pred_val, actual_val, sample_loss);
                }
            }

            test_loss /= test_data.len() as f64;
            let accuracy = (correct as f64 / test_data.len() as f64) * 100.0;

            println!("\nTest Loss: {:.6}", test_loss);
            println!("Accuracy (within 0.2): {:.2}%", accuracy);
        }
        Err(e) => {
            println!("Error loading dataset: {}", e);
            println!("Make sure IRIS.csv is at Datasets/IRIS-Flower/IRIS.csv");
        }
    }
}