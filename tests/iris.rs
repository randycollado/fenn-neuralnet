use rand::seq::SliceRandom;
use rand::thread_rng;

use main::load_iris_dataset;
use main::modellib::{self, Activation, EpochLog, LayerDescriptor, Model, ModelDescriptor};
use main::util_lib::normalize_data;

#[test]
fn iris_classifier() {
    let mut data = load_iris_dataset("Datasets/IRIS-Flower/IRIS.csv")
        .expect("failed to load IRIS.csv");

    normalize_data(&mut data);
    data.shuffle(&mut thread_rng());

    let split_idx = (data.len() as f64 * 0.8) as usize;
    let test_data = data.split_off(split_idx);
    let train_data = data;

    let first = LayerDescriptor {
        layer_size: (8, 4),
        weight_init_type: modellib::WeightInitType::Random((-0.1, 0.1)),
        bias_init_type: modellib::WeightInitType::Zero,
        activation: Activation::Sig,
    };
    let hidden1 = LayerDescriptor {
        layer_size: (4, 8),
        weight_init_type: modellib::WeightInitType::Random((-0.1, 0.1)),
        bias_init_type: modellib::WeightInitType::Zero,
        activation: Activation::Sig,
    };
    let output = LayerDescriptor {
        layer_size: (3, 4),
        weight_init_type: modellib::WeightInitType::Random((-0.1, 0.1)),
        bias_init_type: modellib::WeightInitType::Zero,
        activation: Activation::Iden,
    };

    let model_desc = ModelDescriptor {
        layer_descriptors: vec![first, hidden1, output],
        loss_kind: modellib::LossKind::MSE,
        optimizer: modellib::Optimizer::adam_default(),
    };

    let mut model = Model::new(model_desc);
    model.train(1e-3, 5000, 1e-4, EpochLog::Sparse, &train_data)
        .expect("training failed");

    let report = model.evaluate_classification(&test_data);
    println!("IRIS — loss {:.6}, accuracy {:.2}% ({}/{})",
        report.loss, report.accuracy * 100.0, report.correct, report.total);

    assert!(report.accuracy >= 0.90,
        "IRIS accuracy below threshold: {:.2}%", report.accuracy * 100.0);
}
