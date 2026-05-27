#![allow(unused)]

mod modellib;
mod matrixlib;
mod util_lib;

use std::io::{self, Write, Sink};

use modellib::{Model, Activation, LayerDescriptor};
use matrixlib::Matrix;

use crate::matrixlib::Vector;

// enum Category{
//     Str(String),
//     Num(i32)
// }
// #[derive(Debug, Serialize, Deserialize)]
// struct Record{
//     sepal_length: f32,
//     sepal_width:  f32,
//     petal_length: f32,
//     petal_width:  f32,
//     species:      Category
// }

// fn read_dataset(path: &Path) -> Result<Vec<Record>, csv::Error>{
//     let mut csv_rdr = csv::Reader::from_path(path)?;
//     let mut data: Vec<Record> = Vec::new();
//     for result in csv_rdr.deserialize(){
//         let record: Record = result?;
//         data.push(record);
//     }
//     Ok(data)
// }

// fn numerate_category(record: &mut Vec<Record>){
//     let mut cats: HashMap<&str, i32> = HashMap::new();
//     let mut num_cats = 0;
//     record.iter_mut().for_each(|rec| match &rec.species {
//             Category::Str(s) => {
//                 match cats.get(s.as_str()) {
//                     Some(category) => rec.species = Category::Num(*category),
//                     None => {
//                         cats.insert(s.as_str(), num_cats);
//                         num_cats+=1;
//                         rec.species = Category::Num(num_cats);
//                     }
//                 }
//             }
//             Category::Num(_) => {}
//         }
//     );
// }

// fn main(){

//     let x_train = vec![
//         vec![1.0f64, 1.0f64],
//         vec![1.0f64, 0.0f64],
//         vec![0.0f64, 1.0f64],
//         vec![0.0f64, 0.0f64],
//     ];
//     let y_test_xor = vec![
//         vec![0.0f64],
//         vec![1.0f64],
//         vec![1.0f64],
//         vec![0.0f64],
//     ];

//     let y_test_nand = vec![
//         vec![0.0f64],
//         vec![1.0f64],
//         vec![1.0f64],
//         vec![1.0f64],
//     ];
//     let y_test_and = vec![
//         vec![1.0f64],
//         vec![0.0f64],
//         vec![0.0f64],
//         vec![0.0f64],
//     ];
//     let y_test_or = vec![
//         vec![1.0f64],
//         vec![1.0f64],
//         vec![1.0f64],
//         vec![0.0f64],
//     ];

//     let num_epochs = 100;

//     let mut model = DeepModel::new();
//     let _ = model.add_layer(Layer::Input(1)).unwrap();
//     let _ = model.add_layer(Layer::Deep(5)).unwrap();
//     let _ = model.add_layer(Layer::Output(1)).unwrap();
//     let _ = model.init_random().unwrap();
//     println!("{}", model);
//     match model.predict(&vec![
//             vec![1.0f64],
//             vec![0.5f64],
//             vec![-0.5f64]
//         ]
//     ){
//         Ok(a) => for act in a.iter() {
//             match act {
//                 Model::Activation::Linear(v) => { println!("Activation: {:?}", v); }
//             }
//         }
//         Err(e) => { panic!("{:?}", e) }
//     }
//     // //Try making a XOR-model
//     // let _ = model.fit(&x_train, &y_train, num_epochs);
//     // match model.predict(&x_test){
//     //     Ok(a) => for act in a.iter() {
//     //         match act {
//     //             Model::Activation::Linear(v) => { println!("Activation: {:?}", v); }
//     //         }
//     //     }
//     //     Err(e) => { panic!("{:?}", e) }
//     // }
//     // let root_path = Path::new("Datasets");
//     // let iris_dataset_path = Path::new("IRIS-Flower/IRIS.csv");
//     // let mut curr_path = PathBuf::new();
//     // if let Ok(cwd) = std::env::current_dir(){
//     //    curr_path = curr_path
//     //                 .join(cwd)
//     //                 .join(root_path)
//     //                 .join(iris_dataset_path);
//     // }

//     // let data: Vec<Record>;
//     // let data_result = read_dataset(&curr_path);
//     // match data_result {
//     //     Ok(inner) => { data = inner; }
//     //     Err(err) => { panic!("{}: {:?}", err, curr_path.as_os_str()); }
//     // };

//     // data.iter().for_each(|elem| {println!("{:?}\n", elem)});
// }

fn main()
{
    let hidden_0 = LayerDescriptor{ layer_size: (2, 2),
                                                     weight_init_type: modellib::WeightInitType::Random((0., 1.)),
                                                     activation: Activation::ReLU };
    let hidden_1 = LayerDescriptor{ layer_size: (2, 2),
                                                     weight_init_type: modellib::WeightInitType::Random((0., 1.)),
                                                     activation: Activation::ReLU };
    let output = LayerDescriptor{ layer_size: (2, 1),
                                                   weight_init_type: modellib::WeightInitType::Random((0., 1.)),
                                                   activation: Activation::Sig };
    let desc = vec![hidden_0, hidden_1, output];
    let _model = Model::new(desc);
    let x = Vector::from_slice(&[1., 1.]);
    let x_in = x.clone();
    let y =_model.predict(x);
    println!("{}", _model);
    println!("Prediction from {}: {}", x_in, &y);
}