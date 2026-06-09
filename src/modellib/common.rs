use std::{cell::RefCell, collections::VecDeque, process::exit};

use crate::{matrixlib::{Errors, FennMatrix, FennVector}};
use fnn::activator::{self, Activator};

#[derive(Debug)]
pub enum Activation {
    Iden,
    Tanh,
    Sig,
    ReLU,
    Softmax,
}

impl Activation {
    pub fn activate(&self, input: &FennMatrix) -> FennMatrix {
        match self {
            Activation::Iden    => input.clone(),
            Activation::Tanh    => input.map(|x: &f64| activator::Tanh::activate(*x)),
            Activation::Sig     => input.map(|x: &f64| activator::Sigmoid::activate(*x)),
            Activation::ReLU    => input.map(|x: &f64| activator::ReLU::activate(*x)),
            Activation::Softmax => input.softmax(),
        }
    }
    pub fn derivative(&self, truth: &FennMatrix, guess: &FennMatrix) -> FennMatrix {
        match self {
            Activation::Iden    => guess.map(|_| 1.0),
            Activation::Tanh    => guess.map(|x: &f64| activator::Tanh::derivative(*x)),
            Activation::Sig     => guess.map(|x: &f64| activator::Sigmoid::derivative(*x)),
            Activation::ReLU    => guess.map(|x: &f64| activator::ReLU::derivative(*x)),
            Activation::Softmax => guess - truth,
        }
    }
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
    MSE,
    CrossEntropy
}
const CROSS_ENTROPY_EPSILON_CLAMP: f64 = 1e-8;

impl LossKind {
    // Per-sample loss vector; callers `.sum()` it for the scalar loss.
    pub fn calc_loss(&self, y_predict: &FennVector, y_actual: &FennVector) -> FennVector {
        match self {
            LossKind::SquareResid  => (y_predict - y_actual).pow(2.),
            LossKind::MSE          => 0.5f64 * ((y_predict - y_actual).abs().pow(2.)),
            LossKind::CrossEntropy => {
                -1. * y_actual.one_hot().element_wise_mult(&y_predict.map(|x| x.log2()))
            },
        }
    }

    // Output-layer error signal δ = ∂L/∂z, given the final layer's activation
    // and its cached pre-activation (the value fed into the activation).
    // ∂L/∂a — gradient of the per-sample loss w.r.t. the network output `a`
    // (= y_predict). Mirrors `calc_loss` term-by-term.
    pub fn output_gradient(&self, y_predict: &FennVector, y_actual: &FennVector, activation: &Activation, out_pre_act: &FennMatrix) -> FennVector {
        let deriv = activation
            .derivative(y_actual.to_matrix_ref(), out_pre_act)
            .move_to_vec();
        match self {
            // L = (a - y)^2          ⟹  ∂L/∂a = 2(a - y)
            LossKind::SquareResid => (2.0 * (y_predict - y_actual)).element_wise_mult(&deriv),
            // L = 0.5 (a - y)^2      ⟹  ∂L/∂a = (a - y)
            LossKind::MSE         => (y_predict - y_actual).element_wise_mult(&deriv),
            // L = -Σ onehot(y)·log2(a)  ⟹  ∂L/∂a = -onehot(y) / (a · ln 2).
            // Only reached for a non-softmax output (softmax+CE uses the shortcut
            // in calc_delta); divides by `a`, so the output must stay positive.
            LossKind::CrossEntropy => {
                // Softmax + cross-entropy: ∂L/∂z collapses to (y_pred - y_actual). Applying
                // the softmax gradient on top would double-count it and square away the sign.
                if matches!(activation, Activation::Softmax)
                {
                    y_predict - y_actual
                }
                else {
                    let inv_ln2 = 1.0 / std::f64::consts::LN_2;
                    y_actual.one_hot().zip(y_predict, move |(yk, ak)| -inv_ln2 * yk / ak).element_wise_mult(&deriv)
                }
            }
        }
    }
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
pub struct AdamLayerState {
    pub m_w: FennMatrix,
    pub v_w: FennMatrix,
    pub m_b: FennVector,
    pub v_b: FennVector,
}

#[derive(Debug, Clone)]
pub struct EvalReport {
    pub loss: f64,
    pub accuracy: f64,
    pub correct: usize,
    pub total: usize,
}

#[derive(Debug, Clone)]
pub(crate) struct TrainingStats
{
    pub(crate) num_epochs: u64,
    pub(crate) loss: f64,
    pub(crate) last_activations: Vec<(FennVector, FennVector)>,
    pub(crate) layer_inputs: Vec<FennVector>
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
pub(crate) struct Layer {
    pub(crate) dim: (usize, usize),
    pub(crate) weights: FennMatrix,
    pub(crate) bias: FennVector,
    pub(crate) activation: Activation,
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
            Activation::Iden    => write!(f, "Activation::Iden")?,
            Activation::Tanh    => write!(f, "Activation::Tanh")?,
            Activation::Sig     => write!(f, "Activation::Sig")?,
            Activation::ReLU    => write!(f, "Activation::ReLU")?,
            Activation::Softmax => write!(f, "Activation::Softmax")?,
        };
        Ok(())
    }
}