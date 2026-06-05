#![allow(unused)]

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
    pub loss_kind: LossKind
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
            Activation::Iden => input.clone(),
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
        Model {
            layers: model_desc.layer_descriptors.into_iter().map(Layer::new).collect(),
            loss_kind: model_desc.loss_kind,

            train_stats: TrainingStats::default().into()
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
                    let sample_loss = self.calc_loss(&y_pred, y_actual)
                        .fold(0.0, |acc, &val| acc + val);
                    epoch_loss += sample_loss;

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

                epoch_loss /= train_data.len() as f64;

                if print_epochs == EpochLog::Sparse
                {
                    if epoch % 100 == 0 {
                        println!("Epoch {}: Loss = {:.6}", epoch, epoch_loss);
                    }
                }

                if epoch_loss < stop_loss_val{
                    println!("Converged at epoch {} with loss {:.6}", epoch, epoch_loss);
                    break;
                }
            }
        Ok(())
    }

    // TODO: Should really be a matrix
    fn compute_losses_for_epoch(&mut self, y_predict: &FennVector, y_actual: &FennVector) -> VecDeque<FennVector>
    {
        let mut losses = VecDeque::with_capacity(self.layers.len());
        let mut last_loss = (y_predict - y_actual).element_wise_mult(&self.layers.last()
                                                                                         .expect("msg")
                                                                                         .activation.inv(self.train_stats
                                                                                                                    .borrow()
                                                                                                                    .last_activations
                                                                                                                    .last().expect("msg")
                                                                                                                    .0.to_matrix_ref()).to_vec().expect("msg"));
        losses.push_front(last_loss);
        for (i, l) in self.layers.iter().enumerate().rev().skip(1)
        {
            // Get the NEXT layer's weights (the layer we're backpropagating from)
            let next_layer_weights = &self.layers[i + 1].weights;
            let deriv = l.activation.inv(self.train_stats.borrow().last_activations[i].0.to_matrix_ref()).to_vec().expect("Should be vec");
            let a = next_layer_weights.transpose() * losses.front().expect("msg").to_matrix();
            let last_loss = a.to_vec().expect("Should be vec").element_wise_mult(&deriv);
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

        let stats = self.train_stats.borrow();
        for (i, loss) in losses.iter().enumerate() {
            let input = &stats.layer_inputs[i];

            // Compute weight gradient as outer product: loss ⊗ input
            let loss_matrix = loss.to_matrix();  // (n_out, 1)
            let input_matrix = input.to_matrix().transpose();  // (1, n_in) -> (n_in, 1)
            let weight_gradient = &loss_matrix * &input_matrix;  // (n_out, 1) * (1, n_in) = (n_out, n_in)

            // Update weights and bias
            self.layers[i].weights = &self.layers[i].weights - &(learning_rate * &weight_gradient);
            self.layers[i].bias = &self.layers[i].bias - loss.map(|g| learning_rate * g);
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
