mod utils;
pub use utils::*;

pub mod siws;

#[cfg(feature = "uniffi")]
uniffi::setup_scaffolding!();
