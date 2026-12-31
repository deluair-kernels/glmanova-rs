//! `glmanova-core`: Production-grade General Linear Model library in pure Rust.
//!
//! Replaces IBM SPSS GLM Univariate, Multivariate (MANOVA), and Repeated Measures ANOVA:
//! - Exact unbalanced factorial ANOVA & ANCOVA with Type I, II, III, and IV Sums of Squares
//!   (Goodnight 1980 / SPSS estimable-function `L*beta = 0` handling including empty cells)
//! - Within-subjects and mixed split-plot Repeated-Measures ANOVA with Mauchly's W sphericity test,
//!   Greenhouse-Geisser (1959), Huynh-Feldt (1976), and Lower-Bound df corrections
//! - MANOVA via generalized eigenproblem of `H * E^-1` (Pillai's Trace, Wilks' Lambda with Rao's F,
//!   Hotelling-Lawley Trace, Roy's Largest Root)
//! - Levene, Brown-Forsythe (standard + Welch-adjusted df), and Box's M homogeneity tests
//! - Partial eta-squared, eta-squared, partial omega-squared, classical omega-squared, Cohen's f
//! - Estimated Marginal Means (EMMEANS) with Tukey HSD, Games-Howell, Bonferroni, Sidak,
//!   Dunnett (exact unbalanced multivariate-t), and Scheffe post-hoc contrasts.

pub mod design;
pub mod diagnostics;
pub mod error;
pub mod glm;
pub mod linalg;
pub mod manova;
pub mod posthoc;
pub mod repeated;
pub mod special;

pub use design::{DesignLayout, FactorSpec, FactorialDataset, ModelTerm};
pub use diagnostics::{
    box_m_from_cell_sscps, box_m_test, levene_test, BoxMResult, LeveneCenter, LeveneResult,
};
pub use error::{GlmError, Result};
pub use glm::{AnovaRow, AnovaTable, FittedGlm, SsType};
pub use linalg::Matrix;
pub use manova::{multivariate_tests_from_he, ManovaEffect, ManovaResult, MultivariateCriterion};
pub use posthoc::{
    posthoc_from_summaries, posthoc_groups, summarize_groups, EmmeanEntry, EmmeansTable,
    GroupSummary, PairwiseContrast, PostHocMethod, PostHocTable,
};
pub use repeated::{
    compute_sphericity, repeated_measures_anova, AdjustedFTest, BetweenEffectRow,
    RepeatedMeasuresResult, SphericityResult, WithinEffectRow, WithinFactorSpec,
};

mod grouped;
mod svd;
pub use grouped::{Interaction, grouped_interaction};
mod inference;
pub use inference::{ContrastInference, SeMethod};
