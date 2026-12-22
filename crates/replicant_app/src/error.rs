//! Error types for [`App`](crate::App) construction, schedule compilation, and execution.

use std::fmt;

use cerberus::scheduler::{ScheduleError, SystemError};

use crate::schedule::ScheduleLabel;

/// Errors returned while building or running a [`crate::App`] / [`crate::BuiltApp`].
#[derive(Debug)]
pub enum AppError {
    /// A unique [`Plugin`](crate::Plugin) was registered more than once.
    DuplicatePlugin {
        /// Plugin name reported by `Plugin::name()`.
        name: String,
    },
    /// A `SystemSet` ordering cycle was detected before lowering to Cerberus.
    SetCycle {
        /// Schedule where the cycle was found.
        schedule: ScheduleLabel,
        /// Names of sets participating in or blocked by the cycle.
        sets: Vec<String>,
    },
    /// Compiling a schedule into a [`cerberus::scheduler::Schedule`] failed.
    ScheduleBuild {
        /// Schedule that failed to compile.
        schedule: ScheduleLabel,
        /// Underlying Cerberus scheduler error.
        source: ScheduleError,
    },
    /// A fallible system returned an error during schedule execution.
    SystemExecution {
        /// Schedule in which the system failed.
        schedule: ScheduleLabel,
        /// Underlying type-erased system error.
        source: SystemError,
    },
    /// An error returned by a plugin or custom runner.
    Custom(String),
}

impl AppError {
    /// Convenience constructor for [`AppError::Custom`].
    #[must_use]
    pub fn custom(msg: impl Into<String>) -> Self {
        Self::Custom(msg.into())
    }
}

impl fmt::Display for AppError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicatePlugin { name } => {
                write!(f, "duplicate unique plugin registered: `{name}`")
            }
            Self::SetCycle { schedule, sets } => {
                write!(
                    f,
                    "system set ordering cycle detected in schedule `{schedule:?}` involving sets: [{}]",
                    sets.join(", ")
                )
            }
            Self::ScheduleBuild { schedule, source } => {
                write!(f, "failed to build schedule `{schedule:?}`: {source}")
            }
            Self::SystemExecution { schedule, source } => {
                write!(f, "system error in schedule `{schedule:?}`: {source}")
            }
            Self::Custom(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for AppError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::ScheduleBuild { source, .. } => Some(source),
            Self::SystemExecution { source, .. } => Some(source.as_ref()),
            _ => None,
        }
    }
}

impl From<String> for AppError {
    fn from(value: String) -> Self {
        Self::Custom(value)
    }
}

impl From<&str> for AppError {
    fn from(value: &str) -> Self {
        Self::Custom(value.to_owned())
    }
}
