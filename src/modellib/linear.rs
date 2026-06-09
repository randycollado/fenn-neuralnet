use crate::modellib::multi_layer::*;
use crate::modellib::common::*;

use crate::matrixlib::*;

#[derive(Debug, Clone)]
pub struct RegressionReport {
    pub mse: f64,
    pub mae: f64,
    pub r2: f64,
    pub total: usize,
}
pub struct LinearRegressionModel {
    inner: MultiLayerModel
}

impl LinearRegressionModel {
    pub fn new(n_features: usize) -> Self
    {
        let output = LayerDescriptor {
            layer_size: (1, n_features),
            weight_init_type: WeightInitType::Random((-0.1, 0.1)),
            bias_init_type: WeightInitType::Zero,
            activation: Activation::Iden,
        };
        LinearRegressionModel {
            inner: MultiLayerModel::new(
                ModelDescriptor { layer_descriptors: vec![output], loss_kind: LossKind::MSE, optimizer: Optimizer::adam_default() })}
    }

    pub fn train(&mut self, learning_rate: f64, max_epochs: u64, stop_loss_val: f64, print_epochs: EpochLog, train_data: &Vec<(FennVector, FennVector)>) -> Result<(), Errors>
    {
        self.inner.train(learning_rate, max_epochs, stop_loss_val, print_epochs, train_data)
    }

    pub fn predict(&self, x: &FennVector, cache_activations: bool) -> Result<FennVector, Errors>
    {
        self.inner.predict(x, cache_activations)
    }

    // Regression eval: element-wise MSE/MAE and a global R^2 across all outputs.
    pub fn evaluate_regression(&self, data: &[(FennVector, FennVector)]) -> RegressionReport {
        let total = data.len();
        if total == 0 {
            return RegressionReport { mse: 0.0, mae: 0.0, r2: 0.0, total: 0 };
        }
        let output_dim = data[0].1.len();
        let n_elements = (total * output_dim) as f64;

        let mut y_sum = vec![0f64; output_dim];
        for (_, y) in data.iter() {
            for i in 0..output_dim {
                y_sum[i] += y[i];
            }
        }
        let y_mean: Vec<f64> = y_sum.iter().map(|s| s / total as f64).collect();

        let mut sse = 0.0;
        let mut sae = 0.0;
        let mut sst = 0.0;
        for (x, y_actual) in data.iter() {
            let y_pred = self.predict(x, false).expect("Prediction failed");
            for i in 0..output_dim {
                let err = y_actual[i] - y_pred[i];
                sse += err * err;
                sae += err.abs();
                let dev = y_actual[i] - y_mean[i];
                sst += dev * dev;
            }
        }

        RegressionReport {
            mse: sse / n_elements,
            mae: sae / n_elements,
            r2: if sst > 0.0 { 1.0 - sse / sst } else { 0.0 },
            total,
        }
    }

}
