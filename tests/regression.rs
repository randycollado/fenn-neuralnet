use rand::seq::SliceRandom;
use rand::thread_rng;

use fenn_networks::make_regression;
use fenn_networks::modellib::common::*;
use fenn_networks::modellib::linear::*;

#[test]
fn linear_regression() {
    const N_FEATURES: usize = 5;
    let mut data = make_regression(1000, N_FEATURES, 0.05);
    data.shuffle(&mut thread_rng());
    let test_data = data.split_off(800);
    let train_data = data;

    let mut model = LinearRegressionModel::new(N_FEATURES);

    model.train(1e-2, 500, 1e-6, EpochLog::Sparse, &train_data)
        .expect("training failed");

    let report = model.evaluate_regression(&test_data);
    println!("linear regression — MSE {:.6}, MAE {:.6}, R² {:.4}, n={}",
        report.mse, report.mae, report.r2, report.total);

    assert!(report.r2 > 0.95,
        "R² {:.4} below threshold — model failed to learn synthetic linear relation", report.r2);
}
