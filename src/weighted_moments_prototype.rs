//! Exact, mergeable weighted-moment summaries for partitioned numeric data.
//!
//! Proposal only: this isolated prototype adds no ViLok syntax, runtime
//! behaviour, dependency, I/O, or permission. It is distinct from the
//! unweighted covariance work in #387; here every observation carries a
//! nonnegative rational *frequency* weight.
//!
//! # Model
//!
//! A [`Summary`] stores only exact, reduced rational intermediates:
//!
//! - `W = sum(w)` — the weighted count,
//! - `S = sum(w * x)` — the weighted sum,
//! - `Q = sum(w * x * x)` — the weighted sum of squares,
//! - the number of observations with positive weight.
//!
//! Merging two summaries adds those components, so merge is associative and
//! commutative with exact equality: partitioning the data, and the order in
//! which partitions are merged, cannot change the result. No floating point
//! is used anywhere; rounding happens only when a caller explicitly asks for
//! a decimal display string.
//!
//! # Conventions and failure semantics
//!
//! - Weights must be nonnegative. A negative weight is
//!   [`Error::NegativeWeight`]; a zero denominator is
//!   [`Error::ZeroDenominator`].
//! - A zero-weight observation is a no-op: it changes neither the moments
//!   nor the observation count, so it is an identity for merging.
//! - The empty summary is the merge identity. Its weighted count and sum are
//!   zero, but mean and variance are undefined and return
//!   [`Error::ZeroTotalWeight`] rather than inventing a value. The same
//!   applies to a summary built only from zero-weight observations.
//! - Population variance is `(Q * W - S * S) / (W * W)`, defined for any
//!   positive total weight (a single observation has variance zero).
//! - Sample variance uses the frequency-weight convention
//!   `population_variance * W / (W - 1)` and needs `W > 1`; otherwise it
//!   returns [`Error::InsufficientWeight`]. Reliability weights, which need a
//!   different correction, are out of scope.
//! - Display formatting rounds half away from zero at exactly the requested
//!   number of places and never prints a negative zero.
//! - Every fallible operation returns a new value and leaves its inputs
//!   unchanged on error. Nothing panics on caller-supplied input.
//!
//! # Resource limits and complexity
//!
//! [`Limits`] bounds the positive-weight observation count (the budget), the
//! magnitude of every reduced rational numerator and denominator, and the
//! display places (at most [`MAX_PLACES`]). Exceeding the observation budget
//! is [`Error::BudgetExceeded`]; exceeding a magnitude or places bound is
//! [`Error::Limit`]; arithmetic that cannot be represented exactly in `i128`
//! intermediates is [`Error::Overflow`]. Adding one observation and merging
//! two summaries are each O(1) time and O(1) extra space (bounded `i128`
//! gcd reductions), so building from `n` observations is O(n).
//!
//! # Limitations
//!
//! Exactness is bought with range: very large values, weights, or partitions
//! can overflow `i128` intermediates even when the final mean would be
//! small, and such input is rejected instead of approximated. Only the
//! first two moments are kept, so quantiles and higher moments cannot be
//! recovered from a summary. A future runtime integration would still need a
//! maintainer decision on syntax and on how these limits map to host budgets.
#![forbid(unsafe_code)]

/// Maximum decimal places a display string may request.
pub const MAX_PLACES: u8 = 18;

/// Caller-supplied resource bounds, checked on every operation.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Limits {
    /// Maximum number of positive-weight observations in one summary.
    pub max_observations: u64,
    /// Maximum magnitude of any reduced rational numerator or denominator.
    pub max_magnitude: i128,
    /// Maximum display places; values above [`MAX_PLACES`] are rejected.
    pub max_places: u8,
}

/// Why an operation was rejected. Inputs are unchanged on every error.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Error {
    /// A rational was built with a zero denominator.
    ZeroDenominator,
    /// A weight was negative.
    NegativeWeight,
    /// Mean or variance was requested with zero total weight.
    ZeroTotalWeight,
    /// Sample variance was requested with total weight at most one.
    InsufficientWeight,
    /// The observation budget in [`Limits`] would be exceeded.
    BudgetExceeded,
    /// A magnitude or display-places bound in [`Limits`] would be exceeded.
    Limit,
    /// The exact result does not fit in `i128` intermediates.
    Overflow,
}

type Result<T> = std::result::Result<T, Error>;

fn validate(limits: Limits) -> Result<()> {
    if limits.max_magnitude < 1 || limits.max_places > MAX_PLACES {
        Err(Error::Limit)
    } else {
        Ok(())
    }
}

fn gcd(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// An exact rational in canonical form: reduced, denominator positive, and
/// zero stored as `0/1`, so derived equality is mathematical equality.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Rational {
    numerator: i128,
    denominator: i128,
}

impl Rational {
    /// Builds a reduced rational, rejecting a zero denominator and any
    /// reduced numerator or denominator beyond `limits.max_magnitude`.
    pub fn new(numerator: i128, denominator: i128, limits: Limits) -> Result<Self> {
        validate(limits)?;
        let value = Self::reduced(numerator, denominator)?;
        value.within(limits)?;
        Ok(value)
    }

    fn reduced(numerator: i128, denominator: i128) -> Result<Self> {
        if denominator == 0 {
            return Err(Error::ZeroDenominator);
        }
        if numerator == 0 {
            return Ok(Self {
                numerator: 0,
                denominator: 1,
            });
        }
        let divisor = i128::try_from(gcd(numerator.unsigned_abs(), denominator.unsigned_abs()))
            .map_err(|_| Error::Overflow)?;
        let sign = if denominator < 0 { -1 } else { 1 };
        Ok(Self {
            numerator: numerator / divisor * sign,
            denominator: denominator / divisor * sign,
        })
    }

    fn within(self, limits: Limits) -> Result<()> {
        let bound = limits.max_magnitude as u128;
        if self.numerator.unsigned_abs() > bound || self.denominator.unsigned_abs() > bound {
            Err(Error::Limit)
        } else {
            Ok(())
        }
    }

    /// The reduced `(numerator, denominator)` pair; denominator is positive.
    pub fn parts(self) -> (i128, i128) {
        (self.numerator, self.denominator)
    }

    pub fn is_zero(self) -> bool {
        self.numerator == 0
    }

    fn add(self, other: Self) -> Result<Self> {
        let common = i128::try_from(gcd(
            self.denominator.unsigned_abs(),
            other.denominator.unsigned_abs(),
        ))
        .map_err(|_| Error::Overflow)?;
        let left = self
            .numerator
            .checked_mul(other.denominator / common)
            .ok_or(Error::Overflow)?;
        let right = other
            .numerator
            .checked_mul(self.denominator / common)
            .ok_or(Error::Overflow)?;
        let numerator = left.checked_add(right).ok_or(Error::Overflow)?;
        let denominator = (self.denominator / common)
            .checked_mul(other.denominator)
            .ok_or(Error::Overflow)?;
        Self::reduced(numerator, denominator)
    }

    fn negated(self) -> Result<Self> {
        Ok(Self {
            numerator: self.numerator.checked_neg().ok_or(Error::Overflow)?,
            denominator: self.denominator,
        })
    }

    fn sub(self, other: Self) -> Result<Self> {
        self.add(other.negated()?)
    }

    fn mul(self, other: Self) -> Result<Self> {
        if self.is_zero() || other.is_zero() {
            return Ok(Self {
                numerator: 0,
                denominator: 1,
            });
        }
        // Cross-cancel before multiplying so representable results are not
        // rejected for intermediate size alone.
        let first = i128::try_from(gcd(
            self.numerator.unsigned_abs(),
            other.denominator.unsigned_abs(),
        ))
        .map_err(|_| Error::Overflow)?;
        let second = i128::try_from(gcd(
            other.numerator.unsigned_abs(),
            self.denominator.unsigned_abs(),
        ))
        .map_err(|_| Error::Overflow)?;
        let numerator = (self.numerator / first)
            .checked_mul(other.numerator / second)
            .ok_or(Error::Overflow)?;
        let denominator = (self.denominator / second)
            .checked_mul(other.denominator / first)
            .ok_or(Error::Overflow)?;
        Self::reduced(numerator, denominator)
    }

    fn div(self, other: Self) -> Result<Self> {
        if other.is_zero() {
            return Err(Error::ZeroDenominator);
        }
        self.mul(Self::reduced(other.denominator, other.numerator)?)
    }

    /// Formats with exactly `places` decimals, rounding half away from zero.
    /// This is the only place rounding occurs; the stored value is exact.
    pub fn format_decimal(self, places: u8, limits: Limits) -> Result<String> {
        validate(limits)?;
        self.within(limits)?;
        if places > limits.max_places {
            return Err(Error::Limit);
        }
        let scale = 10u128.pow(u32::from(places));
        let scaled = self
            .numerator
            .unsigned_abs()
            .checked_mul(scale)
            .ok_or(Error::Overflow)?;
        let denominator = self.denominator as u128;
        let mut rounded = scaled / denominator;
        if 2 * (scaled % denominator) >= denominator {
            rounded += 1;
        }
        let sign = if self.numerator < 0 && rounded != 0 {
            "-"
        } else {
            ""
        };
        if places == 0 {
            Ok(format!("{sign}{rounded}"))
        } else {
            Ok(format!(
                "{sign}{}.{:0width$}",
                rounded / scale,
                rounded % scale,
                width = usize::from(places)
            ))
        }
    }
}

/// A mergeable exact summary of weighted observations. See the module docs
/// for the model, conventions, and limits.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Summary {
    observations: u64,
    weight: Rational,
    weighted_sum: Rational,
    weighted_square_sum: Rational,
}

impl Summary {
    /// The empty summary: the identity element for [`Summary::merge`].
    pub fn empty() -> Self {
        let zero = Rational {
            numerator: 0,
            denominator: 1,
        };
        Self {
            observations: 0,
            weight: zero,
            weighted_sum: zero,
            weighted_square_sum: zero,
        }
    }

    fn within(self, limits: Limits) -> Result<()> {
        if self.observations > limits.max_observations {
            return Err(Error::BudgetExceeded);
        }
        self.weight.within(limits)?;
        self.weighted_sum.within(limits)?;
        self.weighted_square_sum.within(limits)
    }

    /// Returns a new summary including one observation. The weight must be
    /// nonnegative; a zero weight returns `self` unchanged. Values may be
    /// any rational within `limits`, including negative ones.
    pub fn add_observation(
        self,
        value: Rational,
        weight: Rational,
        limits: Limits,
    ) -> Result<Self> {
        validate(limits)?;
        self.within(limits)?;
        value.within(limits)?;
        weight.within(limits)?;
        if weight.numerator < 0 {
            return Err(Error::NegativeWeight);
        }
        if weight.is_zero() {
            return Ok(self);
        }
        let observations = self
            .observations
            .checked_add(1)
            .filter(|count| *count <= limits.max_observations)
            .ok_or(Error::BudgetExceeded)?;
        let summary = Self {
            observations,
            weight: self.weight.add(weight)?,
            weighted_sum: self.weighted_sum.add(weight.mul(value)?)?,
            weighted_square_sum: self
                .weighted_square_sum
                .add(weight.mul(value)?.mul(value)?)?,
        };
        summary.within(limits)?;
        Ok(summary)
    }

    /// Builds a summary from `(value, weight)` pairs in order. Because the
    /// intermediates are exact, the result equals merging any partitioning
    /// of the same pairs.
    pub fn from_observations(
        observations: &[(Rational, Rational)],
        limits: Limits,
    ) -> Result<Self> {
        let mut summary = Self::empty();
        for &(value, weight) in observations {
            summary = summary.add_observation(value, weight, limits)?;
        }
        Ok(summary)
    }

    /// Combines two partition summaries. Associative and commutative with
    /// exact equality, subject to the combined budget and magnitude limits.
    pub fn merge(self, other: Self, limits: Limits) -> Result<Self> {
        validate(limits)?;
        self.within(limits)?;
        other.within(limits)?;
        let observations = self
            .observations
            .checked_add(other.observations)
            .filter(|count| *count <= limits.max_observations)
            .ok_or(Error::BudgetExceeded)?;
        let summary = Self {
            observations,
            weight: self.weight.add(other.weight)?,
            weighted_sum: self.weighted_sum.add(other.weighted_sum)?,
            weighted_square_sum: self.weighted_square_sum.add(other.weighted_square_sum)?,
        };
        summary.within(limits)?;
        Ok(summary)
    }

    /// Number of observations with positive weight.
    pub fn observation_count(self) -> u64 {
        self.observations
    }

    /// Total weight `W`, the weighted count. Zero for an empty summary.
    pub fn weighted_count(self) -> Rational {
        self.weight
    }

    /// Weighted sum `S = sum(w * x)`. Zero for an empty summary.
    pub fn weighted_sum(self) -> Rational {
        self.weighted_sum
    }

    /// Exact mean `S / W`; undefined at zero total weight.
    pub fn mean(self, limits: Limits) -> Result<Rational> {
        validate(limits)?;
        self.within(limits)?;
        if self.weight.is_zero() {
            return Err(Error::ZeroTotalWeight);
        }
        let mean = self.weighted_sum.div(self.weight)?;
        mean.within(limits)?;
        Ok(mean)
    }

    /// Exact population variance `(Q * W - S * S) / (W * W)`; undefined at
    /// zero total weight, zero for a single positive-weight observation.
    pub fn population_variance(self, limits: Limits) -> Result<Rational> {
        validate(limits)?;
        self.within(limits)?;
        if self.weight.is_zero() {
            return Err(Error::ZeroTotalWeight);
        }
        let numerator = self
            .weighted_square_sum
            .mul(self.weight)?
            .sub(self.weighted_sum.mul(self.weighted_sum)?)?;
        // Exact arithmetic guarantees this is nonnegative; a negative value
        // could only mean an internal invariant was broken.
        if numerator.numerator < 0 {
            return Err(Error::Overflow);
        }
        let variance = numerator.div(self.weight.mul(self.weight)?)?;
        variance.within(limits)?;
        Ok(variance)
    }

    /// Exact sample variance under the frequency-weight convention,
    /// `population_variance * W / (W - 1)`. Needs total weight above one.
    pub fn sample_variance(self, limits: Limits) -> Result<Rational> {
        validate(limits)?;
        self.within(limits)?;
        if self.weight.is_zero() {
            return Err(Error::ZeroTotalWeight);
        }
        if self.weight.numerator <= self.weight.denominator {
            return Err(Error::InsufficientWeight);
        }
        let one = Rational {
            numerator: 1,
            denominator: 1,
        };
        let variance = self
            .population_variance(limits)?
            .mul(self.weight)?
            .div(self.weight.sub(one)?)?;
        variance.within(limits)?;
        Ok(variance)
    }
}
