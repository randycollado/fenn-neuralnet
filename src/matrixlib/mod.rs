#![allow(unused)]

use std::io::{stdout, sink};
use std::fmt::Write as FmtWrite;
use std::io::Write as IoWrite;
use std::ops::Mul;
use rand;

use crate::util_lib;

// Convention used is (COLS, ROWS) for cache perf
#[derive(Clone)]
pub struct Matrix {
    data: Vec<f64>,
    // Stored in row major order
    dim: (usize, usize),
}

#[derive(Clone)]
pub struct Vector {
    data: Matrix
}

impl std::fmt::Display for Matrix
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.print_internal_fmt(f, 0)
    }
}
impl std::fmt::Display for Vector
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.data.print_internal_fmt(f, 0)
    }
}

impl std::ops::Index<usize> for Matrix
{
    type Output = [f64];

    fn index(&self, row_index: usize) -> &Self::Output {
        assert!(row_index < self.dim.1);
        let row_start = self.dim.0*row_index;
        &self.data[row_start..row_start+self.dim.0]
    }
}

impl std::ops::Index<usize> for Vector
{
    type Output = f64;

    fn index(&self, row_index: usize) -> &Self::Output {
        assert!(row_index < self.data.dim.0);
        &self.data[0][row_index]
    }
}
impl std::ops::IndexMut<usize> for Matrix
{
    fn index_mut(&mut self, row_index: usize) -> &mut Self::Output {
        assert!(row_index < self.dim.1);
        let row_start = self.dim.0*row_index;
        &mut self.data[row_start..row_start+self.dim.0]
    }
}

impl Mul for Matrix
{
    type Output = Self;
    fn mul(self, other: Self) -> Self
    {
        let mut m = Self::new((self.dim.1, other.dim.0));
        for i in 0..other.dim.0
        {
            let c = &self[i];
            let r = other.col(i);
            assert_eq!(c.len(), self.dim.0);
            for j in 0..self.dim.1
            {
                let mut sum = 0f64;
                for k in 0..c.len()
                {
                    sum += r[k]*c[k]
                }

                m[j][i] = sum;
            }
        }
        m
    }
}
impl std::ops::IndexMut<usize> for Vector
{
    fn index_mut(&mut self, row_index: usize) -> &mut Self::Output {
        assert!(row_index < self.data.dim.0);
        &mut self.data[0][row_index]
    }
}

impl Matrix {
    //Dim: (rows, cols) -> (cols, rows)
    pub fn new(dims: (usize, usize)) -> Self {
        Matrix {
            data: vec![0f64; dims.0 * dims.1],
            dim: (dims.1, dims.0),
        }
    }

    pub fn ones(dims: (usize, usize)) -> Self {
        Matrix {
            data: vec![1f64; dims.0 * dims.1],
            dim: (dims.1, dims.0),
        }
    }

    pub fn rand(dims: (usize, usize), min: f64, max: f64) -> Self {
        Matrix {
            data: util_lib::gen_random_vec(dims.1*dims.0, min, max),
            dim: (dims.1, dims.0),
        }
    }

    pub fn from_slice<const COLS: usize, const ROWS: usize> (data: &[[f64; COLS]; ROWS]) -> Self {
        Matrix {
            data: data.iter()
                      .flatten()
                      .copied()
                      .collect::<Vec<f64>>(),
            dim: (COLS, ROWS),
        }
    }

    pub fn from_vec(data: Vec<f64>, dims: (usize, usize)) -> Self {
        Matrix {
            data,
            dim: (dims.1, dims.0)
        }
    }

    pub fn vec_mult(&self, input: Vector) -> Vector {
        assert_eq!(input.len(),
            self.dim.0,
            "Input vector size ({}x1) is not compatible with layer size ({}x{})",
            input.len(), self.dim.0, self.dim.1);
        let mut out = Vector::from_vec(vec![0f64; self.dim.0]);
        for i in 0..self.dim.0
        {
            for j in 0..input.len()
            {
                out[i] += input[j]*self[i][j];
            }
        }
        out
    }

    pub fn col_mut<'matrix>(&'matrix mut self, col_index: usize) -> Vec<& 'matrix mut f64>
    {
        assert!(col_index < self.dim.0);
        let col_size = self.dim.1;
        let mut v = Vec::with_capacity(col_size);
        for r in 0..col_size
        {
           let ptr = &mut self[r][col_index] as *mut f64;
           v.push(unsafe { &mut *ptr });
        }
        v
    }
    pub fn col<'matrix>(&'matrix self, col_index: usize) -> Vec<& 'matrix f64>
    {
        assert!(col_index < self.dim.0);
        let col_size = self.dim.1;
        let mut v = Vec::with_capacity(col_size);
        for r in 0..col_size
        {
           v.push(&self[r][col_index]);
        }
        v
    }

    pub fn print(&self, tabbing: usize) -> std::io::Result<()>
    {
        self.print_internal_io(&mut stdout(), tabbing)
    }

    // FIXME: Should be a macro
    fn print_internal_io<W: IoWrite>(&self, f: &mut W, tabbing: usize) -> std::io::Result<()> {
        let tab_str = "\t".repeat(tabbing);
        write!(f, "{}{}", tab_str, "[")?;
        for r in 0..self.dim.1
        {
            write!(f, "{}", "[")?;
            for c in 0..self.dim.0
            {
                write!(f, "{}", self[r][c])?;
                if c == self.dim.0 - 1
                {
                    write!(f, "{}", "]")?;
                    if r != self.dim.1 - 1
                    {
                        write!(f, "{}{}", "\n", tab_str)?;
                    }
                }
                else {
                    write!(f, "{}", " ")?;
                }
            }
        }
        write!(f, "{}", "]")?;
        Ok(())
    }

    // FIXME: Should be a macro
    fn print_internal_fmt<W: FmtWrite>(&self, f: &mut W, tabbing: usize) -> std::fmt::Result {
        let tab_str = "\t".repeat(tabbing);
        write!(f, "{}{}", tab_str, "[")?;
        for r in 0..self.dim.1
        {
            write!(f, "{}", "[")?;
            for c in 0..self.dim.0
            {
                write!(f, "{}", self[r][c])?;
                if c == self.dim.0 - 1
                {
                    write!(f, "{}", "]")?;
                    if r != self.dim.1 - 1
                    {
                        write!(f, "{}{}", "\n", tab_str)?;
                    }
                }
                else {
                    write!(f, "{}", " ")?;
                }
            }
        }
        write!(f, "{}", "]")?;
        Ok(())
    }
}

impl Vector{
    //Dim: (rows, cols) -> (cols, rows)
    pub fn new(dim: usize) -> Self {
        Vector {
            data: Matrix::new((dim, 1))
        }
    }

    pub fn len(&self) -> usize
    {
        self.data.dim.1
    }

    pub fn from_slice<const SIZE: usize> (data: &[f64; SIZE]) -> Self {
        Vector {
            data: Matrix::from_slice(&[*data])
        }
    }
    pub fn from_vec(data: Vec<f64>) -> Self {
        let len = data.len();
        Vector {
            data: Matrix::from_vec(data, (len, 1))
        }
    }

    pub fn dot(&self, v: &Vector) -> f64
    {
        assert_eq!(self.len(), v.len());
        let mut r = 0f64;
        for i in 0..self.len()
        {
            r += self[i]*v[i];
        }
        r
    }

    pub fn cross(&self, v: &Vector) -> Matrix
    {
        Matrix::new((v.data.dim.1, v.data.dim.1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn create_zero_matrix3x3()
    {
        let m = Matrix::new((2, 3));
        assert_eq!(m[0][0], 0f64);
        assert_eq!(m[0][1], 0f64);
        assert_eq!(m[0][2], 0f64);
        assert_eq!(m[1][0], 0f64);
        assert_eq!(m[1][1], 0f64);
        assert_eq!(m[1][2], 0f64);
    }
    #[test]
    fn create_ones_matrix3x3()
    {
        let m = Matrix::from_slice(&[[1., 2., 3.], [4., 5., 6.]]);
        assert_eq!(m[0][0], 1f64);
        assert_eq!(m[0][1], 2f64);
        assert_eq!(m[0][2], 3f64);
        assert_eq!(m[1][0], 4f64);
        assert_eq!(m[1][1], 5f64);
        assert_eq!(m[1][2], 6f64);
    }

    #[test]
    fn multiply_1x3_3x1_1x1()
    {
        let m2 = Matrix::from_slice(&[[1., 2., 3.]]);
        let m = Matrix::from_slice(&[[1.], [2.], [3.]]);
        let m3 = m2 * m;
        assert_eq!(m3.dim, (1, 1));
        assert_eq!(m3[0][0], 14.0);
    }

    #[test]
    fn multiply_3x3_3x3_3x3()
    {
        let m2 = Matrix::from_slice(&[[1., 2., 3.], [1., 2., 3.], [1., 2., 3.]]);
        let m = Matrix::from_slice(&[[1., 2., 3.], [1., 2., 3.], [1., 2., 3.]]);
        let m3 = m2 * m;
        m3.print(0);
    }

    #[test]
    fn mutate_matrix3x3()
    {
        let mut m = Matrix::from_slice(&[[1., 2., 3.], [4., 5., 6.]]);
        m[0][0] = 64f64;
        m[1][1] = 3434f64;
        m[1][2] = 0.9999f64;

        assert_eq!(m[0][0], 64f64);
        assert_eq!(m[0][1], 2f64);
        assert_eq!(m[0][2], 3f64);
        assert_eq!(m[1][0], 4f64);
        assert_eq!(m[1][1], 3434f64);
        assert_eq!(m[1][2], 0.9999f64);
    }

    fn create_zero_vec3x1()
    {
        let v = Vector::new(3);
        assert_eq!(v[0], 0f64);
        assert_eq!(v[1], 0f64);
        assert_eq!(v[2], 0f64);
    }
    #[test]
    fn create_ones_vec3x1()
    {
        let v = Vector::from_slice(&[1., 2., 3.]);
        assert_eq!(v[0], 1f64);
        assert_eq!(v[1], 2f64);
        assert_eq!(v[2], 3f64);
    }
    #[test]
    fn mutate_vec3x1()
    {
        let mut v = Vector::from_slice(&[1., 2., 3.]);
        v[0] = 64f64;
        v[1] = 3434f64;
        v[2] = 0.9999f64;

        assert_eq!(v[0], 64f64);
        assert_eq!(v[1], 3434f64);
        assert_eq!(v[2], 0.9999f64);
    }

    #[test]
    fn print()
    {
        let m = Matrix::rand((2, 2), 0., 1.);
        let result = std::panic::catch_unwind(|| m.print_internal_io(&mut sink(), 0));
        assert!(result.is_ok());
    }
}
