use std::fmt;

/// Error type for all GLM / ANOVA / MANOVA / Repeated-Measures operations.
#[derive(Debug, Clone, PartialEq)]
pub enum GlmError {
    InvalidInput(String),
    DimensionMismatch(String),
    SingularMatrix(String),
    InsufficientDegreesOfFreedom(String),
    NonEstimable(String),
    ConvergenceFailure(String),
}

impl fmt::Display for GlmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GlmError::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            GlmError::DimensionMismatch(msg) => write!(f, "dimension mismatch: {msg}"),
            GlmError::SingularMatrix(msg) => write!(f, "singular matrix: {msg}"),
            GlmError::InsufficientDegreesOfFreedom(msg) => {
                write!(f, "insufficient degrees of freedom: {msg}")
            }
            GlmError::NonEstimable(msg) => write!(f, "non-estimable contrast: {msg}"),
            GlmError::ConvergenceFailure(msg) => write!(f, "convergence failure: {msg}"),
        }
    }
}

impl std::error::Error for GlmError {}

pub type Result<T> = std::result::Result<T, GlmError>;
