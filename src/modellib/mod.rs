#![allow(unused)]

macro_rules! normalized_float_with_bound{
    ($f: expr, $upper_bound: expr) => {
        ($f.is_finite() && $f < $upper_bound)
    };
}

use std::{cell::RefCell, collections::VecDeque, process::exit};

use crate::matrixlib::{FennMatrix, FennVector, Errors};
use libm;
use fnn::activator::{self, Activator};

#[derive(Debug)]
pub enum Activation {
    Iden,
    Tanh,
    Sig,
    ReLU,
}

#[derive(PartialEq, Eq)]
pub enum EpochLog
{
    Detailed,
    Sparse
}

pub enum LossKind
{
    SquareResid,
    MSE
}

pub enum WeightInitType {
    Zero,
    One,
    Random((f64, f64)),
    Pre(FennMatrix)
}

#[derive(Copy, Clone, Debug)]
pub enum Optimizer {
    Sgd,
    Adam { beta1: f64, beta2: f64, eps: f64 },
}

impl Optimizer {
    pub fn adam_default() -> Self {
        Optimizer::Adam { beta1: 0.9, beta2: 0.999, eps: 1e-8 }
    }
}

#[derive(Debug)]
struct AdamLayerState {
    m_w: FennMatrix,
    v_w: FennMatrix,
    m_b: FennVector,
    v_b: FennVector,
}

#[derive(Debug, Clone)]
pub struct EvalReport {
    pub loss: f64,
    pub accuracy: f64,
    pub correct: usize,
    pub total: usize,
}

#[derive(Debug, Clone)]
pub struct RegressionReport {
    pub mse: f64,
    pub mae: f64,
    pub r2: f64,
    pub total: usize,
}
#[derive(Debug, Clone)]
struct TrainingStats
{
    num_epochs: u64,
    loss: f64,
    last_activations: Vec<(FennVector, FennVector)>,
    layer_inputs: Vec<FennVector>
}

impl TrainingStats
{
    pub (crate) fn new() -> Self
    {
        TrainingStats {
            num_epochs: 0u64,
            loss: f64::MAX,
            last_activations: Vec::new(),
            layer_inputs: Vec::new()
        }
    }
    pub(crate) fn reset(&mut self)
    {
        self.num_epochs = 0u64;
        self.loss = f64::MAX;
        self.last_activations.clear();
        self.layer_inputs.clear();
    }
}

impl Default for TrainingStats{
    fn default() -> Self {
        TrainingStats::new()
    }
}

// Dim convention is (ROWS, COLS), but the matrix library will
// do any traversal in (COLS -> ROWS) for cache perf
#[derive(Debug)]
struct Layer {
    dim: (usize, usize),
    weights: FennMatrix,
    bias: FennVector,
    activation: Activation,
}

pub struct LayerDescriptor {
    pub layer_size: (usize, usize),
    pub weight_init_type: WeightInitType,
    pub bias_init_type: WeightInitType,
    pub activation: Activation,
}
pub struct ModelDescriptor {
    pub layer_descriptors: Vec<LayerDescriptor>,
    pub loss_kind: LossKind,
    pub optimizer: Optimizer,
}


impl std::fmt::Display for Activation
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self
        {
            Activation::Iden => write!(f, "Activation::Iden")?,
            Activation::Tanh => write!(f, "Activation::Tanh")?,
            Activation::Sig  => write!(f, "Activation::Sig")?,
            Activation::ReLU => write!(f, "Activation::ReLU")?,
        };
        Ok(())
    }
}
pub struct Model {
    layers: Vec<Layer>,
    loss_kind: LossKind,
    optimizer: Optimizer,
    adam_state: Vec<AdamLayerState>,
    step: u64,

    train_stats: RefCell<TrainingStats>
}

impl Activation {
    fn activate(&self, input: &FennMatrix) -> FennMatrix {
        match self {
            Activation::Iden => input.clone(),
            Activation::Tanh => input.map(|x: &f64| activator::Tanh::activate(*x)),
            Activation::Sig  => input.map(|x: &f64| activator::Sigmoid::activate(*x)),
            Activation::ReLU => input.map(|x: &f64| activator::ReLU::activate(*x)),
        }
    }
    fn inv(&self, input: &FennMatrix) -> FennMatrix {
        match self {
            Activation::Iden => input.map(|_| 1.0),
            Activation::Tanh => input.map(|x: &f64| activator::Tanh::derivative(*x)),
            Activation::Sig  => input.map(|x: &f64| activator::Sigmoid::derivative(*x)),
            Activation::ReLU => input.map(|x: &f64| activator::ReLU::derivative(*x)),
        }
    }
}

impl Layer {
    pub fn new(desc: LayerDescriptor) -> Self {
        let weights = match desc.weight_init_type {
            WeightInitType::Zero => FennMatrix::new(desc.layer_size),
            WeightInitType::One => FennMatrix::ones(desc.layer_size),
            WeightInitType::Random((min, max)) => FennMatrix::rand(desc.layer_size, min, max),
            WeightInitType::Pre(m) => m
        };
        let bias = match desc.bias_init_type {
            WeightInitType::Zero => FennVector::new(desc.layer_size.0),
            WeightInitType::One => FennVector::ones(desc.layer_size.0),
            WeightInitType::Random((min, max)) => FennVector::rand(desc.layer_size.0, min, max),
            WeightInitType::Pre(m) => m.to_vec().expect("Check your dimsssss")
        };
        Layer {
            dim: desc.layer_size,
            weights,
            bias,
            activation: desc.activation,
        }
    }
}

impl Model {
    pub fn new(model_desc: ModelDescriptor) -> Self {
        let layers: Vec<Layer> = model_desc.layer_descriptors.into_iter().map(Layer::new).collect();
        let adam_state = match model_desc.optimizer {
            Optimizer::Adam { .. } => layers.iter().map(|l| AdamLayerState {
                m_w: FennMatrix::new(l.dim),
                v_w: FennMatrix::new(l.dim),
                m_b: FennVector::new(l.dim.0),
                v_b: FennVector::new(l.dim.0),
            }).collect(),
            Optimizer::Sgd => Vec::new(),
        };
        Model {
            layers,
            loss_kind: model_desc.loss_kind,
            optimizer: model_desc.optimizer,
            adam_state,
            step: 0,
            train_stats: TrainingStats::default().into(),
        }
    }

    pub fn predict(&self, x: &FennVector, cache_activations: bool) -> Result<FennVector, Errors>
    {
        let mut post_act = x.to_matrix();
        for l in self.layers.iter()
        {
            if cache_activations {
                self.train_stats.borrow_mut().layer_inputs.push(post_act.to_vec().expect("Should be a vector"));
            }
            let pre_act = (&l.weights * &post_act + &l.bias);
            post_act = l.activation.activate(pre_act.to_matrix_ref());
            if cache_activations
            {
                self.train_stats.borrow_mut()
                                .last_activations.push((pre_act, post_act.to_vec().expect("Should be a vectorrrr")));
            }
        }
        post_act.to_vec()
    }

    pub fn predict_and_cache(&mut self, x: &FennVector) -> Result<FennVector, Errors>
    {
        // Reset cache before prediction
        self.train_stats.borrow_mut().layer_inputs.clear();
        self.train_stats.borrow_mut().last_activations.clear();

        // Predict with caching
        self.predict(x, true)
    }

    pub fn train(&mut self, learning_rate: f64, max_epochs: u64, stop_loss_val: f64, print_epochs: EpochLog, train_data: &Vec<(FennVector, FennVector)>) -> Result<(), Errors>
    {
        for epoch in 0..max_epochs {
                let mut epoch_loss = 0.0;

                for (x, y_actual) in train_data.iter() {
                    let y_pred = self.predict_and_cache(x).expect("Prediction failed");
                    let sample_loss = self.calc_loss(&y_pred, y_actual).sum();

                    #[cfg(debug_assertions)]
                    if !normalized_float_with_bound!(sample_loss, 1e5)
                    {
                        return Ok(());
                    }

                    epoch_loss += sample_loss;

                    #[cfg(debug_assertions)]
                    if !normalized_float_with_bound!(epoch_loss, 1e8)
                    {
                        return Ok(());
                    }

                    self.backprop(&y_pred, y_actual, learning_rate);

                    if print_epochs == EpochLog::Detailed
                    {
                        println!("=================== Epoch {} ===================", self.train_stats.borrow_mut().num_epochs);
                        println!("X:        \n{}", &x);
                        println!("Prediction: {}", &y_pred);
                        println!("Actual:     {}", &y_actual);
                        println!("Loss:       {}", self.train_stats.borrow_mut().loss)
                    }
                }

                epoch_loss /= (train_data.len() as f64);

                #[cfg(debug_assertions)]
                if !normalized_float_with_bound!(epoch_loss, 1e8)
                {
                    return Ok(());
                }

                if print_epochs == EpochLog::Sparse
                {
                    if epoch % 100 == 0 {
                        println!("Epoch {}: Loss = {:.6}", epoch, epoch_loss);
                    }
                }

                if epoch_loss < stop_loss_val {
                    println!("Converged at epoch {} with loss {:.6}", epoch, epoch_loss);
                    break;
                }
            }
        Ok(())
    }

    // Classification eval: mean per-sample loss and argmax-match accuracy.
    pub fn evaluate_classification(&self, data: &[(FennVector, FennVector)]) -> EvalReport {
        let mut total_loss = 0.0;
        let mut correct = 0;
        for (x, y_actual) in data.iter() {
            let y_pred = self.predict(x, false).expect("Prediction failed");
            total_loss += self.calc_loss(&y_pred, y_actual).sum();
            if y_pred.argmax() == y_actual.argmax() {
                correct += 1;
            }
        }
        let total = data.len();
        let denom = total.max(1) as f64;
        EvalReport {
            loss: total_loss / denom,
            accuracy: correct as f64 / denom,
            correct,
            total,
        }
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

    // TODO: Should really be a matrix
    fn compute_losses_for_epoch(&mut self, y_predict: &FennVector, y_actual: &FennVector) -> VecDeque<FennVector>
    {
        let mut losses = VecDeque::with_capacity(self.layers.len());
        let stats = self.train_stats.borrow();
        let output_deriv = self.layers.last().expect("msg")
            .activation.inv(stats.last_activations.last().expect("msg").0.to_matrix_ref())
            .move_to_vec();
        let last_loss = (y_predict - y_actual).element_wise_mult(&output_deriv);
        losses.push_front(last_loss);
        for (i, l) in self.layers.iter().enumerate().rev().skip(1)
        {
            let next_layer_weights = &self.layers[i + 1].weights;
            let deriv = l.activation.inv(stats.last_activations[i].0.to_matrix_ref()).move_to_vec();
            let propagated = next_layer_weights.mul_transposed_lhs_vec(losses.front().expect("msg"));
            let last_loss = propagated.element_wise_mult(&deriv);
            losses.push_front(last_loss);
        }
        losses
    }
    pub fn calc_loss(&self, y_predict: &FennVector, y_actual: &FennVector) -> FennVector
    {
        match &self.loss_kind
        {
            LossKind::SquareResid => (y_predict - y_actual).pow(2.),
            LossKind::MSE => 0.5f64 * ((y_predict - y_actual).abs().pow(2.))
        }
    }

    pub fn backprop(&mut self, y_predict: &FennVector, y_actual: &FennVector, learning_rate: f64)
    {
        let losses = self.compute_losses_for_epoch(y_predict, y_actual);

        match self.optimizer {
            Optimizer::Sgd => {
                let stats = self.train_stats.borrow();
                for (i, loss) in losses.iter().enumerate() {
                    let input = &stats.layer_inputs[i];
                    self.layers[i].weights.sub_outer_product_scaled(learning_rate, loss, input);
                    self.layers[i].bias.sub_scaled(learning_rate, loss);
                }
            }
            Optimizer::Adam { beta1, beta2, eps } => {
                self.step += 1;
                let bias_corr1 = 1.0 - beta1.powi(self.step as i32);
                let bias_corr2 = 1.0 - beta2.powi(self.step as i32);
                let stats = self.train_stats.borrow();
                for (i, loss) in losses.iter().enumerate() {
                    let input = &stats.layer_inputs[i];
                    let state = &mut self.adam_state[i];
                    self.layers[i].weights.adam_update_outer(
                        &mut state.m_w, &mut state.v_w, loss, input,
                        learning_rate, beta1, beta2, eps, bias_corr1, bias_corr2,
                    );
                    self.layers[i].bias.adam_update(
                        &mut state.m_b, &mut state.v_b, loss,
                        learning_rate, beta1, beta2, eps, bias_corr1, bias_corr2,
                    );
                }
            }
        }
    }
}

impl std::fmt::Display for Model
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for (i, l) in self.layers.iter().enumerate()
        {
            writeln!(f, "\tLayer {}", i)?;
            writeln!(f, "\t\tTransform size: {:?}", l.dim)?;
            writeln!(f, "\t\tWeights: ")?; let _ = l.weights.print(5);
            writeln!(f, "\n\t\tBias: ")?; let _ = l.bias.print(5);
            writeln!(f, "\n\t\tActivation: {}", l.activation)?;
        }
        Ok(())
    }
}
