use rand::seq::SliceRandom;
use rand::thread_rng;

use fenn_networks::load_digits_dataset;
use fenn_networks::util_lib::normalize_data;
use fenn_networks::modellib::common::*;
use fenn_networks::modellib::multi_layer::*;

#[test]
fn digits_classifier() {
    let train_data = load_digits_dataset("Datasets/Digits/optdigits.tra")
        .expect("failed to load optdigits.tra");
    let test_data = load_digits_dataset("Datasets/Digits/optdigits.tes")
        .expect("failed to load optdigits.tes");

    let n_train = train_data.len();
    let mut all = train_data;
    all.extend(test_data);
    normalize_data(&mut all);
    let test_data = all.split_off(n_train);
    let mut train_data = all;
    train_data.shuffle(&mut thread_rng());

    let first = LayerDescriptor {
        layer_size: (32, 64),
        weight_init_type: WeightInitType::Random((-0.1, 0.1)),
        bias_init_type: WeightInitType::Zero,
        activation: Activation::Sig,
    };
    let hidden1 = LayerDescriptor {
        layer_size: (16, 32),
        weight_init_type: WeightInitType::Random((-0.1, 0.1)),
        bias_init_type: WeightInitType::Zero,
        activation: Activation::Sig,
    };
    let output = LayerDescriptor {
        layer_size: (10, 16),
        weight_init_type: WeightInitType::Random((-0.1, 0.1)),
        bias_init_type: WeightInitType::Zero,
        activation: Activation::Iden,
    };

    let model_desc = ModelDescriptor {
        layer_descriptors: vec![first, hidden1, output],
        loss_kind: LossKind::MSE,
        optimizer: Optimizer::adam_default(),
    };

    let mut model = MultiLayerModel::new(model_desc);
    model.train(1e-3, 200, 1e-4, EpochLog::Sparse, &train_data)
        .expect("training failed");

    let report = model.evaluate_classification(&test_data);
    println!("digits — loss {:.6}, accuracy {:.2}% ({}/{})",
        report.loss, report.accuracy * 100.0, report.correct, report.total);

    assert!(report.accuracy >= 0.90,
        "digits accuracy below threshold: {:.2}%", report.accuracy * 100.0);
}
