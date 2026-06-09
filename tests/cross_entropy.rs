use fenn_networks::matrixlib::FennVector;
use fenn_networks::modellib::common::*;
use fenn_networks::modellib::multi_layer::*;

// CrossEntropy returns -one_hot(y_actual) ⊙ log2(y_predict) element-wise, so
// only the argmax index of y_actual survives, with value -log2(y_pred[idx]).
// The negation makes the loss non-negative (matching MSE/SquareResid).
#[test]
fn cross_entropy_picks_one_hot_index() {
    // argmax of y_actual is index 1.
    let y_actual = FennVector::from_slice(&[0.0, 1.0, 0.0]);
    let y_predict = FennVector::from_slice(&[0.2, 0.5, 0.3]);

    let loss = LossKind::CrossEntropy.calc_loss(&y_predict, &y_actual);

    assert_eq!(loss.len(), 3);
    assert_eq!(loss[0], 0.0);
    // -log2(0.5) == 1.0.
    assert!((loss[1] - 1.0).abs() < 1e-12,
        "loss[1] = {} != -log2(0.5) = 1.0", loss[1]);
    assert_eq!(loss[2], 0.0);

    // Summed scalar loss is -log2 of the predicted prob at the true class.
    assert!((loss.sum() - 1.0).abs() < 1e-12);
}

// A confident, correct prediction (prob near 1 at the true class) drives the
// summed cross-entropy loss toward 0, since -log2(~1.0) is near 0. We keep the
// off-class probabilities strictly positive to avoid the log2(0) trap below.
#[test]
fn cross_entropy_near_zero_for_confident_prediction() {
    let y_actual = FennVector::from_slice(&[1.0, 0.0, 0.0]);
    let y_predict = FennVector::from_slice(&[0.98, 0.01, 0.01]);

    let loss = LossKind::CrossEntropy.calc_loss(&y_predict, &y_actual);
    // Only the true class contributes: -log2(0.98) ≈ 0.0291.
    assert!((loss.sum() - (-0.98f64.log2())).abs() < 1e-12);
    assert!(loss.sum() >= 0.0 && loss.sum() < 0.05,
        "confident prediction should be a small non-negative loss, got {}", loss.sum());
}

// Documents a known numerical edge: with an exactly-zero predicted probability
// on an off-class, that term is 0 * log2(0) = 0 * -inf = NaN, which poisons the
// whole loss. calc_loss does not clamp log2, so callers must keep predicted
// probabilities strictly positive (the softmax upstream normally guarantees this).
#[test]
fn cross_entropy_is_nan_when_a_prob_is_exactly_zero() {
    let y_actual = FennVector::from_slice(&[1.0, 0.0, 0.0]);
    let y_predict = FennVector::from_slice(&[1.0, 0.0, 0.0]);

    let loss = LossKind::CrossEntropy.calc_loss(&y_predict, &y_actual);
    assert!(loss.sum().is_nan(), "expected NaN from log2(0) term, got {}", loss.sum());
}

// The non-argmax classes never contribute, regardless of their predicted
// probabilities — only the true class's predicted prob matters.
#[test]
fn cross_entropy_ignores_non_true_classes() {
    let y_actual = FennVector::from_slice(&[0.0, 0.0, 1.0]);
    let y_predict = FennVector::from_slice(&[0.9, 0.9, 0.25]);

    let loss = LossKind::CrossEntropy.calc_loss(&y_predict, &y_actual);
    assert_eq!(loss[0], 0.0);
    assert_eq!(loss[1], 0.0);
    // -log2(0.25) == 2.0.
    assert!((loss[2] - 2.0).abs() < 1e-12);
}

// output_gradient for Softmax + CrossEntropy must return the bare residual
// (y_pred - y_actual), bypassing the activation gradient. Contrast with the
// generic path (here, Softmax + MSE), which multiplies by the softmax gradient
// and therefore differs — confirming the special case actually branches.
#[test]
fn output_gradient_softmax_cross_entropy_is_bare_residual() {
    let y_actual = FennVector::from_slice(&[0.0, 1.0, 0.0]);
    let y_predict = FennVector::from_slice(&[0.2, 0.5, 0.3]);
    let pre_act = FennVector::from_slice(&[0.1, 0.7, 0.2]).to_matrix();

    let ce = LossKind::CrossEntropy.output_gradient(&y_predict, &y_actual, &Activation::Softmax, &pre_act);
    let residual = &y_predict - &y_actual;
    for i in 0..3 {
        assert!((ce[i] - residual[i]).abs() < 1e-12,
            "softmax+CE delta[{i}] = {} != residual {}", ce[i], residual[i]);
    }

    // Generic path (Softmax + MSE) takes the activation gradient into account,
    // so at least one component must differ from the bare residual.
    let mse = LossKind::MSE.output_gradient(&y_predict, &y_actual, &Activation::Softmax, &pre_act);
    let differs = (0..3).any(|i| (mse[i] - residual[i]).abs() > 1e-9);
    assert!(differs, "generic delta should differ from bare residual but matched it");
}

// ∂L/∂a differs per loss variant: SquareResid (L = (a-y)^2) has gradient 2(a-y),
// exactly twice MSE's (L = 0.5(a-y)^2 → a-y). With an Iden output (∂a/∂z = 1) the
// delta is just ∂L/∂a, so the SquareResid delta must be double the MSE delta.
#[test]
fn output_gradient_square_resid_is_double_mse() {
    let y_actual = FennVector::from_slice(&[1.0, 0.0, 2.0]);
    let y_predict = FennVector::from_slice(&[0.5, 0.3, 1.0]);
    let pre_act = y_predict.to_matrix(); // value irrelevant for Iden (gradient is 1)

    let mse = LossKind::MSE.output_gradient(&y_predict, &y_actual, &Activation::Iden, &pre_act);
    let sq = LossKind::SquareResid.output_gradient(&y_predict, &y_actual, &Activation::Iden, &pre_act);
    for i in 0..3 {
        assert!((mse[i] - (y_predict[i] - y_actual[i])).abs() < 1e-12,
            "MSE delta[{i}] = {} != (a - y) {}", mse[i], y_predict[i] - y_actual[i]);
        assert!((sq[i] - 2.0 * mse[i]).abs() < 1e-12,
            "SquareResid delta[{i}] = {} != 2 * MSE delta {}", sq[i], 2.0 * mse[i]);
    }
}

// Three well-separated 2D clusters, built deterministically (no RNG) so the
// test is reproducible. Class c is centered far from the others; a small,
// fixed jitter spreads each cluster out.
fn three_class_blobs() -> Vec<(FennVector, FennVector)> {
    let centers = [(4.0, 4.0), (-4.0, 4.0), (0.0, -4.0)];
    let labels = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let mut data = Vec::new();
    for (c, &(cx, cy)) in centers.iter().enumerate() {
        for i in 0..20 {
            let jitter = (i as f64 - 10.0) * 0.05; // deterministic spread in [-0.5, 0.5)
            let x = FennVector::from_slice(&[cx + jitter, cy - jitter]);
            let y = FennVector::from_slice(&labels[c]);
            data.push((x, y));
        }
    }
    data
}

// End-to-end: a single softmax output layer trained with cross-entropy should
// learn to separate three well-separated clusters, then predict their classes
// via argmax. Uses zero-initialized weights so the run is fully deterministic.
#[test]
fn softmax_cross_entropy_trains_and_predicts() {
    let data = three_class_blobs();

    let output = LayerDescriptor {
        layer_size: (3, 2), // 3 outputs (classes), 2 inputs (features)
        weight_init_type: WeightInitType::Zero,
        bias_init_type: WeightInitType::Zero,
        activation: Activation::Softmax,
    };
    let model_desc = ModelDescriptor {
        layer_descriptors: vec![output],
        loss_kind: LossKind::CrossEntropy,
        optimizer: Optimizer::adam_default(),
    };

    let mut model = MultiLayerModel::new(model_desc);
    model.train(1e-2, 2000, 1e-4, EpochLog::Sparse, &data)
        .expect("training failed");

    // Predicted distributions must stay valid: strictly positive, summing to 1.
    let probe = FennVector::from_slice(&[4.0, 4.0]);
    let pred = model.predict(&probe, false).expect("prediction failed");
    let total: f64 = (0..pred.len()).map(|i| pred[i]).sum();
    assert!((total - 1.0).abs() < 1e-9, "softmax output must sum to 1, got {total}");
    for i in 0..pred.len() {
        assert!(pred[i] > 0.0, "softmax prob {i} not positive: {}", pred[i]);
    }

    // Argmax accuracy across the training set should be high on separable data.
    let report = model.evaluate_classification(&data);
    println!("softmax+CE — loss {:.6}, accuracy {:.2}% ({}/{})",
        report.loss, report.accuracy * 100.0, report.correct, report.total);
    assert!(report.accuracy >= 0.9,
        "softmax+CE accuracy below threshold on separable data: {:.2}%", report.accuracy * 100.0);
}
