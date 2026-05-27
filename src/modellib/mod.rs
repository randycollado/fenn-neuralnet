#![allow(unused)]

use crate::matrixlib::{Matrix, Vector};

pub enum Activation {
    //Tanh,
    Sig,
    ReLU,
}

pub enum WeightInitType {
    Zero,
    One,
    Random((f64, f64))
}

// Dim convention is (ROWS, COLS), but the matrix library will
// do any traversal in (COLS -> ROWS) for cache perf
struct Layer {
    dim: (usize, usize),
    weights: Matrix,
    activation: Activation,
}

pub struct LayerDescriptor {
    pub layer_size: (usize, usize),
    pub weight_init_type: WeightInitType,
    pub activation: Activation,
}


impl std::fmt::Display for Activation
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self
        {
            //Activation::Tanh => write!(f, "Activation::Tanh")?,
            Activation::Sig  => write!(f, "Activation::Sig")?,
            Activation::ReLU => write!(f, "Activation::ReLU")?,
        };
        Ok(())
    }
}
pub struct Model {
    layers: Vec<Layer>,
}

impl Activation {
    fn _activate(&self, input: Vector) -> Vector {
        match &self {
            // Activation::Tanh => vec![],
            Activation::Sig => Vector::from_slice(&[]),
            Activation::ReLU => Vector::from_slice(&[]),
        }
    }
}

impl Layer {
    pub fn new(dim: (usize, usize), weight_init_type: WeightInitType, activation: Activation) -> Self {
        let weights = match weight_init_type {
            WeightInitType::Zero => Matrix::new(dim),
            WeightInitType::One => Matrix::ones(dim),
            WeightInitType::Random((min, max)) => Matrix::rand(dim, min, max),
        };
        Layer {
            dim,
            weights,
            activation,
        }
    }
}

impl Model {
    pub fn new(layer_desc: Vec<LayerDescriptor>) -> Self {
        let mut m = Model {
            layers: Vec::with_capacity(layer_desc.len()),
        };
        for ld in layer_desc {
            m.layers
                .push(Layer::new(ld.layer_size, ld.weight_init_type, ld.activation));
        }
        m
    }

    pub fn predict(&self, x: Vector) -> Vector
    {
        let init_size = self.layers[0].dim;
        let acc = self.layers.iter().map(|l| l.weights.clone())
                         .fold(Matrix::ones(init_size), std::ops::Mul::mul);
        acc.vec_mult(x)
    }
    pub fn backprop(&mut self, loss: Vector) -> Vector
    {
        loss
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
            writeln!(f, "\n\t\tActivation: {}", l.activation)?;
        }
        Ok(())
    }
}
