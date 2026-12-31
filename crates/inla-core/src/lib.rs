mod inference;
mod models;
mod sparse;
pub use inference::*;
pub use models::*;
pub use sparse::*;
pub type Result<T> = std::result::Result<T, &'static str>;
