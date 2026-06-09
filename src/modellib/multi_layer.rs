use crate::modellib::common::*;
use std::cell::RefCell;
use std::collections::VecDeque;

use crate::matrixlib::*;
use crate::normalized_float_with_bound;

pub struct MultiLayerModel {
    layers: Vec<Layer>,
    loss_kind: LossKind,
    optimizer: Optimizer,
    adam_state: Vec<AdamLayerState>,
    step: u64,

    train_stats: RefCell<TrainingStats>
}


impl MultiLayerModel {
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
        MultiLayerModel {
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
                    let sample_loss = self.loss_kind.calc_loss(&y_pred, y_actual).sum();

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
            total_loss += self.loss_kind.calc_loss(&y_pred, y_actual).sum();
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

    // TODO: Should really be a matrix
    fn compute_losses_for_epoch(&mut self, y_predict: &FennVector, y_actual: &FennVector) -> VecDeque<FennVector>
    {
        let mut losses = VecDeque::with_capacity(self.layers.len());
        let stats = self.train_stats.borrow();
        let last_layer = self.layers.last().expect("msg");
        // The output delta depends on both the loss and the final activation, so
        // LossKind::calc_delta owns that branching (incl. the softmax+CE shortcut).
        let out_pre_act = stats.last_activations.last().expect("msg").0.to_matrix_ref();
        let gradient = self.loss_kind.output_gradient(y_predict, y_actual, &last_layer.activation, out_pre_act);
        losses.push_front(gradient);
        for (i, l) in self.layers.iter().enumerate().rev().skip(1)
        {
            let next_layer_weights = &self.layers[i + 1].weights;
            // fnn's Sigmoid/Tanh/ReLU derivatives take the *pre*-activation (`.0`)
            // and recompute the activation internally.
            let deriv = l.activation.derivative(y_actual.to_matrix_ref(),
                                                          stats.last_activations[i].0.to_matrix_ref()).move_to_vec();
            let propagated = next_layer_weights.mul_transposed_lhs_vec(losses.front().expect("msg"));
            let gradient = propagated.element_wise_mult(&deriv);
            losses.push_front(gradient);
        }
        losses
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

impl std::fmt::Display for MultiLayerModel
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
