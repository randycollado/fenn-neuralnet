#![allow(unused)]

use rand::seq::SliceRandom;
use rand::thread_rng;

use fenn_networks::matrixlib::*;
use fenn_networks::*;
use fenn_networks::util_lib::normalize_data;
use fenn_networks::modellib::*;
use fenn_networks::modellib::common::*;
use fenn_networks::modellib::multi_layer::*;

fn main() {
    println!("Loading optdigits dataset...");
    let train_path = "Datasets/Digits/optdigits.tra";
    let test_path = "Datasets/Digits/optdigits.tes";

    let train_load = load_digits_dataset(train_path);
    let test_load = load_digits_dataset(test_path);

    match (train_load, test_load) {
        (Ok(mut train_data), Ok(mut test_data)) => {
            println!("Loaded {} train, {} test samples", train_data.len(), test_data.len());

            let mut all = train_data;
            all.append(&mut test_data);
            normalize_data(&mut all);
            let n_train = 3823;
            let mut test_data = all.split_off(n_train);
            let mut train_data = all;
            train_data.shuffle(&mut thread_rng());

            println!("Training samples: {}, Test samples: {}", train_data.len(), test_data.len());

            let first = LayerDescriptor {
                layer_size:       (32, 64),
                weight_init_type: WeightInitType::Random((-0.1, 0.1)),
                bias_init_type:   WeightInitType::Zero,
                activation:       Activation::Sig,
            };
            let hidden1 = LayerDescriptor {
                layer_size:       (16, 32),
                weight_init_type: WeightInitType::Random((-0.1, 0.1)),
                bias_init_type:   WeightInitType::Zero,
                activation:       Activation::Sig,
            };
            let output = LayerDescriptor {
                layer_size:       (10, 16),
                weight_init_type: WeightInitType::Random((-0.1, 0.1)),
                bias_init_type:   WeightInitType::Zero,
                activation:       Activation::Iden,
            };

            let model_desc = ModelDescriptor {
                layer_descriptors: vec![first, hidden1, output],
                loss_kind:         LossKind::MSE,
                optimizer:         Optimizer::adam_default(),
            };

            let mut model = MultiLayerModel::new(model_desc);

            const LEARNING_RATE: f64 = 1e-3;
            const MAX_EPOCHS: u64 = 1000;
            const STOP_LOSS_VAL: f64 = 1e-6;
            const PRINT_EPOCHS: EpochLog = EpochLog::Sparse;

            println!("\n=== Starting Training ===");
            model.train(LEARNING_RATE, MAX_EPOCHS, STOP_LOSS_VAL, PRINT_EPOCHS, &train_data);

            println!("\n=== Testing ===");
            let report = model.evaluate_classification(&test_data);
            println!("Test Loss: {:.6}", report.loss);
            println!("Accuracy: {:.2}%  ({}/{})",
                report.accuracy * 100.0, report.correct, report.total);
        }
        (Err(e), _) | (_, Err(e)) => {
            println!("Error loading dataset: {}", e);
            println!("Expected files at {} and {}", train_path, test_path);
        }
    }
}
