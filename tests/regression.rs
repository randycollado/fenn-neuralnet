use rand::seq::SliceRandom;
use rand::thread_rng;

use main::make_regression;
use main::modellib::{self, Activation, EpochLog, LayerDescriptor, Model, ModelDescriptor};

#[test]
fn linear_regression() {
    let mut data = make_regression(1000, 5, 0.05);
    data.shuffle(&mut thread_rng());
    let test_data = data.split_off(800);
    let train_data = data;

    // Pure linear regression: one Iden layer, no hidden.
    let output = LayerDescriptor {
        layer_size: (1, 5),
        weight_init_type: modellib::WeightInitType::Random((-0.1, 0.1)),
        bias_init_type: modellib::WeightInitType::Zero,
        activation: Activation::Iden,
    };

    let model_desc = ModelDescriptor {
        layer_descriptors: vec![output],
        loss_kind: modellib::LossKind::MSE,
        optimizer: modellib::Optimizer::adam_default(),
    };

    let mut model = Model::new(model_desc);
    model.train(1e-2, 500, 1e-6, EpochLog::Sparse, &train_data)
        .expect("training failed");

    let report = model.evaluate_regression(&test_data);
    println!("linear regression — MSE {:.6}, MAE {:.6}, R² {:.4}, n={}",
        report.mse, report.mae, report.r2, report.total);

    assert!(report.r2 > 0.95,
        "R² {:.4} below threshold — model failed to learn synthetic linear relation", report.r2);
}
