// Copyright 2026 Xanadu Quantum Technologies Inc.

// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at

//     http://www.apache.org/licenses/LICENSE-2.0

// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

/**
 * @file Expression.hpp
 *
 * @brief Symbolic polynomial expressions for resource counts.
 *
 * This is a C++ port of `pennylane2/resource/expression.py` (class `Expression`).
 * The arithmetic, normalization, substitution, printing and rounding semantics follow the
 * Python implementation operation-for-operation, including the order in which floating point
 * terms are accumulated, so that both produce bit-identical coefficients.
 *
 * Differences forced by the type system are documented inline and in README.md:
 *  - Python values are either a plain number (`int`/`float`) or an `Expression` object
 *    (`ExprResult = Expression | Real`). Here both are `Expression`, and `isNumber()` records
 *    which one Python would hold. The arithmetic operators dispatch on it exactly as Python's
 *    `__add__`/`__radd__`/`__mul__`/`__rmul__` dispatch on `isinstance(other, Real)`; the two
 *    paths differ observably (e.g. when a float product underflows to zero).
 *  - Coefficients are `double`. Python keeps `int` coefficients exact at any size; here integers
 *    are exact up to 2^53. `fractions.Fraction` coefficients are not supported.
 *  - No exceptions are thrown (LLVM/MLIR targets build with `-fno-exceptions`); conversions that
 *    raise `ValueError` in Python return `std::nullopt` with a `ConversionError` instead.
 *
 * This library has no LLVM/MLIR dependencies and is not yet used by `ResourceAnalysis`.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace catalyst::symbolic {

/// A product of variables, e.g. `{"x", "y"}` for `x*y`; `{}` is the constant term.
/// Python: `tuple[str, ...]` keys of `Expression._data`.
using Monomial = std::vector<std::string>;

/// Ordering of monomials used for display and iteration.
/// Python: `sorted(keys, reverse=True, key=lambda t: (len(t), t))` in `Expression.__init__`.
struct MonomialOrder {
    bool operator()(const Monomial &lhs, const Monomial &rhs) const {
        if (lhs.size() != rhs.size()) {
            return lhs.size() > rhs.size();
        }
        return lhs > rhs;
    }
};

/// Normalized terms of an expression, iterated in Python's display order.
/// Python: `Expression._data` after normalization.
using TermMap = std::map<Monomial, double, MonomialOrder>;

/// Set of variable names. Python: `Expression._vars` (`set[str]` / `frozenset[str]`).
using VarSet = std::set<std::string>;

/// Raw, possibly un-normalized input terms, interpreted like a Python dict literal
/// (insertion ordered; a repeated key overwrites the earlier value).
using RawTerms = std::vector<std::pair<Monomial, double>>;

/// Variable substitutions. Python: `dict[str, Real]` passed to `Expression.subs`.
using Substitutions = std::map<std::string, double>;

/// Reason a conversion to a number failed. Python raises `ValueError`/`OverflowError` instead.
enum class ConversionError {
    None,
    MoreThanOneTerm,   ///< Python: "Expression cannot be converted to ..., more than one term"
    ContainsVariables, ///< Python: "Expression cannot be converted to ..., contains variables"
    NotFinite,         ///< Python: `int(inf)` / `int(nan)` raise
    OutOfRange,        ///< Python ints are unbounded; here `int64_t` is the limit
};

namespace detail {
class OrderedTerms;
} // namespace detail

/**
 * @brief Symbolic resource expression: a polynomial in named variables with real coefficients.
 *
 * Python: `pennylane2.resource.Expression`. Instances are immutable values; every operation
 * returns a new `Expression`.
 */
class Expression {
  public:
    /// The number 0. Python: the int `0` (e.g. `defaultdict(int)` default, many return values).
    Expression();

    /// A plain number (implicit, so numbers and expressions mix like Python's `ExprResult`).
    /// Python: a `Real` value such as `3` or `2.5`, *not* `Expression(3)`; see `fromConstant`.
    Expression(double number); // NOLINT(google-explicit-constructor)

    /// A constant `Expression` object. Python: `Expression(data: Real)`.
    static Expression fromConstant(double constant);

    /// Build from raw terms. Terms are normalized: variable tuples are sorted, like terms are
    /// combined and zero coefficients are dropped. If `vars` is not given it is inferred from the
    /// normalized terms. Python: `Expression(data: dict, vars=None)`.
    explicit Expression(const RawTerms &data, std::optional<VarSet> vars = std::nullopt);

    /// A single variable with coefficient 1. Python: `Expression({(name,): 1})`, the form used by
    /// `parsing.py` for symbolic call counts.
    static Expression symbol(const std::string &name);

    /// Normalized terms in display order. Python: `Expression._data`.
    const TermMap &data() const { return data_; }

    /// Variables of the expression. May be a superset of the variables in `data()`.
    /// Python: `Expression.vars`.
    const VarSet &vars() const { return vars_; }

    /// True if the expression has no variable terms (it may still carry `vars`, as in Python).
    bool isConstant() const;

    /// True if Python would hold this value as a plain number rather than an `Expression`
    /// object. Python: `isinstance(value, Real)`. Implies `isConstant()` and empty `vars()`.
    bool isNumber() const { return isNumber_; }

    /// Substitute values for variables. Python: `Expression.subs`.
    Expression subs(const Substitutions &substitutions) const;

    /// Python: `Expression.__str__`, e.g. `"z*z + x*y + 2*x + 5"`.
    std::string str() const;

    /// Python: `Expression.__repr__`, e.g. `"Expression({('x',): 2, (): 5})"`.
    /// Integral coefficients print as ints (Python would print `2.0` for a float coefficient).
    std::string repr() const;

    /// Equality on terms only (variables are ignored), as in Python `__eq__`.
    bool operator==(const Expression &other) const;
    /// Python: `Expression.__eq__(Real)`.
    bool operator==(double other) const;

    /// Hash consistent with `operator==`. Python: `Expression.__hash__`.
    std::size_t hash() const;

    /// Python: `Expression.__int__` (truncates the constant term toward zero).
    std::optional<std::int64_t> toInt(ConversionError *error = nullptr) const;
    /// Python: `Expression.__float__`.
    std::optional<double> toFloat(ConversionError *error = nullptr) const;

    /// Python: `math.ceil(expr)` -> `__ceil__`. Only the constant term is affected.
    Expression ceil() const;
    /// Python: `math.floor(expr)` -> `__floor__`. Only the constant term is affected.
    Expression floor() const;
    /// Python: `round(expr, ndigits)` -> `__round__`. Only the constant term is affected.
    /// Uses Python's rounding rules (round-half-to-even on the exact binary value).
    Expression round(std::optional<int> ndigits = std::nullopt) const;
    /// Python: `math.trunc(expr)` -> `__trunc__`. Only the constant term is affected.
    Expression trunc() const;

    // Python: `__add__` / `__radd__` / `__mul__` / `__rmul__`.
    friend Expression operator+(const Expression &lhs, const Expression &rhs);
    friend Expression operator+(const Expression &lhs, double rhs);
    friend Expression operator+(double lhs, const Expression &rhs);
    friend Expression operator*(const Expression &lhs, const Expression &rhs);
    friend Expression operator*(const Expression &lhs, double rhs);
    friend Expression operator*(double lhs, const Expression &rhs);

    // Convenience: `a += b` is `a = a + b` (Python has no in-place dunder, so this is identical).
    Expression &operator+=(const Expression &rhs);
    Expression &operator+=(double rhs);
    Expression &operator*=(const Expression &rhs);
    Expression &operator*=(double rhs);

  private:
    TermMap data_;
    VarSet vars_;
    bool isNumber_ = true;

    /// Value of a number / constant term (0 if absent).
    double constantTerm() const;

    /// Python: `Expression.__init__(data, vars, _skip_copy, _skip_normalization)` for internal
    /// callers that already hold an insertion-ordered dict.
    Expression(detail::OrderedTerms data, std::optional<VarSet> vars, bool skipNormalization);

    /// Python: module-level `_cast_if_constant`.
    static Expression castIfConstant(detail::OrderedTerms newData, VarSet vars,
                                     bool skipNormalization);

    /// Python: `Expression.__mul__` / `__add__` with a `Real` or an `Expression` operand.
    static Expression mulReal(const Expression &self, double other);
    static Expression mulExpr(const Expression &self, const Expression &other);
    static Expression addReal(const Expression &self, double other);
    static Expression addExpr(const Expression &self, const Expression &other);

    /// Python: `Expression._builtin_to_int_helper`.
    Expression builtinToIntHelper(const std::function<double(double)> &func) const;
};

inline bool operator==(double lhs, const Expression &rhs) { return rhs == lhs; }
inline bool operator!=(const Expression &lhs, const Expression &rhs) { return !(lhs == rhs); }
inline bool operator!=(const Expression &lhs, double rhs) { return !(lhs == rhs); }
inline bool operator!=(double lhs, const Expression &rhs) { return !(rhs == lhs); }

/// Python: module-level `_term_to_str(vars, coeff)`.
std::string termToStr(const Monomial &vars, double coeff);

/// Python: `str(x)` for a `float` (shortest round-trip repr, e.g. `2.5`, `1e-05`).
std::string formatPythonFloat(double value);

/// Python: built-in `round(x, ndigits)` for a `float`; `ndigits == nullopt` is `round(x)`.
double pythonRound(double value, std::optional<int> ndigits = std::nullopt);

} // namespace catalyst::symbolic

template <> struct std::hash<catalyst::symbolic::Expression> {
    std::size_t operator()(const catalyst::symbolic::Expression &expr) const { return expr.hash(); }
};
