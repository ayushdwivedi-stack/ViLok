#![forbid(unsafe_code)]
#[path = "../src/weighted_moments_prototype.rs"]
mod weighted_moments_prototype;

use weighted_moments_prototype::{Error, Limits, Rational, Summary};

fn limits() -> Limits {
    Limits {
        max_observations: 1_000,
        max_magnitude: i128::MAX,
        max_places: 18,
    }
}

fn r(numerator: i128, denominator: i128) -> Rational {
    Rational::new(numerator, denominator, limits()).unwrap()
}

fn obs(value: i128, weight: i128) -> (Rational, Rational) {
    (r(value, 1), r(weight, 1))
}

/// Weighted classroom results split into three partitions. Together:
/// W = 8, S = 635, Q = 51925, mean = 635/8,
/// population variance = 12175/64, sample variance = 12175/56.
fn partitions() -> [Summary; 3] {
    let first = Summary::from_observations(&[obs(80, 1), obs(90, 2)], limits()).unwrap();
    let second = Summary::from_observations(&[obs(70, 1), obs(100, 1)], limits()).unwrap();
    let third = Summary::from_observations(&[obs(60, 2), obs(85, 1), obs(0, 0)], limits()).unwrap();
    [first, second, third]
}

#[test]
fn classroom_fixture_exact_moments() {
    let [first, second, third] = partitions();
    let total = first
        .merge(second, limits())
        .unwrap()
        .merge(third, limits())
        .unwrap();
    assert_eq!(total.observation_count(), 6);
    assert_eq!(total.weighted_count(), r(8, 1));
    assert_eq!(total.weighted_sum(), r(635, 1));
    assert_eq!(total.mean(limits()), Ok(r(635, 8)));
    assert_eq!(total.population_variance(limits()), Ok(r(12_175, 64)));
    assert_eq!(total.sample_variance(limits()), Ok(r(12_175, 56)));
    // Display rounding is explicit and happens only here.
    assert_eq!(
        total.mean(limits()).unwrap().format_decimal(2, limits()),
        Ok("79.38".to_owned())
    );
    assert_eq!(
        total
            .population_variance(limits())
            .unwrap()
            .format_decimal(2, limits()),
        Ok("190.23".to_owned())
    );
    assert_eq!(
        total
            .sample_variance(limits())
            .unwrap()
            .format_decimal(4, limits()),
        Ok("217.4107".to_owned())
    );
}

#[test]
fn merge_order_and_partitioning_do_not_change_the_result() {
    let [first, second, third] = partitions();
    let orders = [
        first
            .merge(second, limits())
            .unwrap()
            .merge(third, limits())
            .unwrap(),
        first
            .merge(third, limits())
            .unwrap()
            .merge(second, limits())
            .unwrap(),
        second
            .merge(third, limits())
            .unwrap()
            .merge(first, limits())
            .unwrap(),
        third
            .merge(second, limits())
            .unwrap()
            .merge(first, limits())
            .unwrap(),
        first
            .merge(second.merge(third, limits()).unwrap(), limits())
            .unwrap(),
    ];
    for merged in orders {
        assert_eq!(merged, orders[0]);
    }
    // One pass over the unpartitioned data agrees exactly.
    let single = Summary::from_observations(
        &[
            obs(80, 1),
            obs(90, 2),
            obs(70, 1),
            obs(100, 1),
            obs(60, 2),
            obs(85, 1),
        ],
        limits(),
    )
    .unwrap();
    assert_eq!(single, orders[0]);
    // The empty summary is an identity on both sides.
    assert_eq!(Summary::empty().merge(single, limits()), Ok(single));
    assert_eq!(single.merge(Summary::empty(), limits()), Ok(single));
}

#[test]
fn fractional_weights_and_values_stay_exact() {
    // Values 1/2 (weight 1/3) and 3/2 (weight 2/3): W = 1, mean = 7/6,
    // population variance = 2/9, sample variance undefined at W = 1.
    let summary =
        Summary::from_observations(&[(r(1, 2), r(1, 3)), (r(3, 2), r(2, 3))], limits()).unwrap();
    assert_eq!(summary.weighted_count(), r(1, 1));
    assert_eq!(summary.mean(limits()), Ok(r(7, 6)));
    assert_eq!(summary.population_variance(limits()), Ok(r(2, 9)));
    assert_eq!(
        summary.sample_variance(limits()),
        Err(Error::InsufficientWeight)
    );
    // Negative values are ordinary data; only weights are restricted.
    let signed = Summary::from_observations(&[obs(-10, 1), obs(10, 3)], limits()).unwrap();
    assert_eq!(signed.mean(limits()), Ok(r(5, 1)));
    assert_eq!(signed.population_variance(limits()), Ok(r(75, 1)));
}

#[test]
fn zero_weights_and_empty_summaries() {
    let empty = Summary::empty();
    assert_eq!(empty.observation_count(), 0);
    assert_eq!(empty.weighted_count(), r(0, 1));
    assert_eq!(empty.weighted_sum(), r(0, 1));
    assert_eq!(empty.mean(limits()), Err(Error::ZeroTotalWeight));
    assert_eq!(
        empty.population_variance(limits()),
        Err(Error::ZeroTotalWeight)
    );
    assert_eq!(empty.sample_variance(limits()), Err(Error::ZeroTotalWeight));

    // Zero-weight observations are identities, even with extreme values.
    let only_zero = Summary::from_observations(&[obs(100, 0), obs(-5, 0)], limits()).unwrap();
    assert_eq!(only_zero, empty);
    let one = Summary::from_observations(&[obs(42, 2)], limits()).unwrap();
    assert_eq!(
        one.add_observation(r(1_000_000, 1), r(0, 1), limits()),
        Ok(one)
    );
    // A single positive-weight observation has zero population variance but
    // still needs W > 1 for the sample convention.
    assert_eq!(one.mean(limits()), Ok(r(42, 1)));
    assert_eq!(one.population_variance(limits()), Ok(r(0, 1)));
    let unit = Summary::from_observations(&[obs(42, 1)], limits()).unwrap();
    assert_eq!(
        unit.sample_variance(limits()),
        Err(Error::InsufficientWeight)
    );
    assert_eq!(one.sample_variance(limits()), Ok(r(0, 1)));
}

#[test]
fn invalid_weights_and_rationals_are_rejected() {
    let summary = Summary::empty();
    assert_eq!(
        summary.add_observation(r(10, 1), r(-1, 2), limits()),
        Err(Error::NegativeWeight)
    );
    // A negative weight is rejected even though -0 style forms reduce to 0.
    assert_eq!(
        summary.add_observation(r(10, 1), r(0, -3), limits()),
        Ok(summary)
    );
    assert_eq!(Rational::new(1, 0, limits()), Err(Error::ZeroDenominator));
    assert_eq!(Rational::new(0, 0, limits()), Err(Error::ZeroDenominator));
    // Canonical form: sign lives in the numerator, fractions are reduced.
    assert_eq!(r(4, -6).parts(), (-2, 3));
    assert_eq!(r(-4, -6).parts(), (2, 3));
    assert_eq!(r(0, -7).parts(), (0, 1));
    // A rejected observation leaves the original summary usable and intact.
    let kept = summary
        .add_observation(r(10, 1), r(1, 1), limits())
        .unwrap();
    assert_eq!(kept.mean(limits()), Ok(r(10, 1)));
}

#[test]
fn budget_boundaries_are_exact() {
    let budget = Limits {
        max_observations: 3,
        ..limits()
    };
    let three = Summary::from_observations(&[obs(1, 1), obs(2, 1), obs(3, 1)], budget).unwrap();
    assert_eq!(three.observation_count(), 3);
    assert_eq!(
        three.add_observation(r(4, 1), r(1, 1), budget),
        Err(Error::BudgetExceeded)
    );
    // A zero-weight observation does not consume budget.
    assert_eq!(three.add_observation(r(4, 1), r(0, 1), budget), Ok(three));
    // Merging up to the budget works; one observation over it does not.
    let two = Summary::from_observations(&[obs(1, 1), obs(2, 1)], budget).unwrap();
    let one = Summary::from_observations(&[obs(3, 1)], budget).unwrap();
    assert_eq!(two.merge(one, budget).unwrap().observation_count(), 3);
    assert_eq!(two.merge(two, budget), Err(Error::BudgetExceeded));
    // A zero budget admits only the empty summary.
    let none = Limits {
        max_observations: 0,
        ..limits()
    };
    assert_eq!(
        Summary::empty().merge(Summary::empty(), none),
        Ok(Summary::empty())
    );
    assert_eq!(
        Summary::empty().add_observation(r(1, 1), r(1, 1), none),
        Err(Error::BudgetExceeded)
    );
}

#[test]
fn magnitude_and_places_limits_are_exact() {
    let small = Limits {
        max_magnitude: 10,
        max_places: 2,
        ..limits()
    };
    // Reduction happens before the bound: 20/2 is exactly at the limit.
    assert_eq!(Rational::new(20, 2, small).unwrap().parts(), (10, 1));
    assert_eq!(Rational::new(11, 1, small), Err(Error::Limit));
    assert_eq!(Rational::new(1, 11, small), Err(Error::Limit));
    // Intermediates are bounded too: Q would reach 100 here.
    assert_eq!(
        Summary::empty().add_observation(r(10, 1), r(1, 1), small),
        Err(Error::Limit)
    );
    let at_limit = Summary::empty()
        .add_observation(r(1, 1), r(10, 1), small)
        .unwrap();
    assert_eq!(at_limit.weighted_count().parts(), (10, 1));
    // Display places: at the limit works, one past it does not.
    assert_eq!(r(1, 8).format_decimal(2, small), Ok("0.13".to_owned()));
    assert_eq!(r(1, 8).format_decimal(3, small), Err(Error::Limit));
    let too_many = Limits {
        max_places: 19,
        ..limits()
    };
    assert_eq!(r(1, 8).format_decimal(2, too_many), Err(Error::Limit));
    let zero_magnitude = Limits {
        max_magnitude: 0,
        ..limits()
    };
    assert_eq!(Rational::new(1, 1, zero_magnitude), Err(Error::Limit));
}

#[test]
fn overflow_is_reported_not_wrapped() {
    // Squaring 2^64 cannot be represented exactly in i128 intermediates.
    let huge = r(1_i128 << 64, 1);
    assert_eq!(
        Summary::empty().add_observation(huge, r(1, 1), limits()),
        Err(Error::Overflow)
    );
    // A huge weight times a modest value overflows the weighted sum.
    assert_eq!(
        Summary::empty().add_observation(r(2, 1), r(i128::MAX, 1), limits()),
        Err(Error::Overflow)
    );
    // Merging two individually valid summaries can overflow the total.
    let big = Summary::from_observations(&[(r(1, 1), r(i128::MAX / 2 + 1, 1))], limits()).unwrap();
    assert_eq!(big.merge(big, limits()), Err(Error::Overflow));
    // Display scaling overflow is reported the same way.
    assert_eq!(
        r(i128::MAX, 1).format_decimal(18, limits()),
        Err(Error::Overflow)
    );
    // Cross-cancellation keeps representable products exact.
    let cancelled =
        Summary::from_observations(&[(r(i128::MAX, 2), r(2, i128::MAX))], limits()).unwrap();
    assert_eq!(cancelled.weighted_sum(), r(1, 1));
}

#[test]
fn display_rounding_is_half_away_from_zero() {
    for (numerator, denominator, places, expected) in [
        (1, 8, 2, "0.13"),
        (-1, 8, 2, "-0.13"),
        (1, 2, 0, "1"),
        (-1, 2, 0, "-1"),
        (-1, 100, 0, "0"),
        (-1, 100, 2, "-0.01"),
        (2, 3, 4, "0.6667"),
        (5, 1, 3, "5.000"),
        (0, 1, 2, "0.00"),
    ] {
        assert_eq!(
            r(numerator, denominator).format_decimal(places, limits()),
            Ok(expected.to_owned()),
            "{numerator}/{denominator} at {places} places"
        );
    }
}
