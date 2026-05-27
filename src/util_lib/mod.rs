#![allow(unused)]

use std::ops::Deref;
use std::sync::LazyLock;
use rand::Rng;

use rand::{distributions::Uniform, rngs::ThreadRng};

pub fn gen_random_vec(size: usize, min: f64, max: f64) -> Vec<f64>
{
    //Not good at all
    let mut rng = ThreadRng::default();
    let distrib = Uniform::new(min, max);
    let vals = (0..size)
                            .map(|_| rng.sample(distrib))
                            .collect::<Vec<f64>>();

    vals
}