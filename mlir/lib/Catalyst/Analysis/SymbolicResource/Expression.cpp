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

#include "Expression.hpp"

#include <algorithm>
#include <cassert>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <system_error>

namespace catalyst::symbolic {

namespace detail {

/**
 * @brief Insertion-ordered map with Python `dict` semantics.
 *
 * The Python implementation builds intermediate results in a `dict`/`defaultdict(int)` and then
 * normalizes them in insertion order. Mirroring that order keeps floating point accumulation
 * (which is not associative) identical to Python.
 */
class OrderedTerms {
  public:
    OrderedTerms() = default;

    /// Python: `self._data.copy()` of a normalized expression (already in display order).
    static OrderedTerms fromTermMap(const TermMap &terms) {
        OrderedTerms result;
        for (const auto &[key, value] : terms) {
            result.set(key, value);
        }
        return result;
    }

    std::size_t size() const { return liveCount; }

    bool contains(const Monomial &key) const { return index.find(key) != index.end(); }

    /// Python: `d.get(key, 0)`.
    double get(const Monomial &key) const {
        auto it = index.find(key);
        return it == index.end() ? 0.0 : entries[it->second].value;
    }

    /// Python: `d[key] = value` (an existing key keeps its position).
    void set(const Monomial &key, double value) {
        auto it = index.find(key);
        if (it != index.end()) {
            entries[it->second].value = value;
            return;
        }
        index.emplace(key, entries.size());
        entries.push_back({key, value, true});
        ++liveCount;
    }

    /// Python: `defaultdict(int)[key] += value`.
    void accumulate(const Monomial &key, double value) { set(key, get(key) + value); }

    /// Python: `del d[key]`.
    void erase(const Monomial &key) {
        auto it = index.find(key);
        if (it == index.end()) {
            return;
        }
        entries[it->second].alive = false;
        index.erase(it);
        --liveCount;
    }

    /// Python: `list(d.keys())`.
    std::vector<Monomial> keys() const {
        std::vector<Monomial> result;
        result.reserve(liveCount);
        for (const auto &entry : entries) {
            if (entry.alive) {
                result.push_back(entry.key);
            }
        }
        return result;
    }

    template <typename Fn> void forEach(Fn &&fn) const {
        for (const auto &entry : entries) {
            if (entry.alive) {
                fn(entry.key, entry.value);
            }
        }
    }

  private:
    struct Entry {
        Monomial key;
        double value;
        bool alive;
    };
    std::vector<Entry> entries;
    std::map<Monomial, std::size_t> index;
    std::size_t liveCount = 0;
};

/**
 * @brief Python: `Expression._normalize`.
 *
 * Sorts the variables of every term, combines like terms and removes zero coefficients, visiting
 * keys in insertion order.
 *
 * A key that was removed earlier in the loop is skipped. In Python this case reads a missing key:
 * on the `defaultdict(int)` that `__mul__` and `subs` pass in it reads 0 and deletes it again (no
 * effect); on a plain dict passed to the public constructor it raises `KeyError`, e.g.
 * `Expression({("y", "x"): 1, ("x", "y"): -1})`. Skipping gives the `defaultdict` result.
 */
static void normalize(OrderedTerms &data) {
    for (const Monomial &vars : data.keys()) {
        if (!data.contains(vars)) {
            continue;
        }
        double value = data.get(vars);
        if (value == 0) {
            data.erase(vars);
            continue;
        }
        Monomial sortedVars = vars;
        std::sort(sortedVars.begin(), sortedVars.end());
        if (sortedVars != vars) {
            if (!data.contains(sortedVars)) {
                data.set(sortedVars, value);
            } else {
                double merged = data.get(sortedVars) + value;
                data.set(sortedVars, merged);
                if (merged == 0) {
                    data.erase(sortedVars);
                }
            }
            data.erase(vars);
        }
    }
}

static Monomial concat(const Monomial &lhs, const Monomial &rhs) {
    Monomial result;
    result.reserve(lhs.size() + rhs.size());
    result.insert(result.end(), lhs.begin(), lhs.end());
    result.insert(result.end(), rhs.begin(), rhs.end());
    return result;
}

static bool isIntegral(double value) { return std::isfinite(value) && std::trunc(value) == value; }

/// Python: `str(int(value))` for an integral float.
static std::string formatIntegral(double value) {
    if (std::fabs(value) < 9.0e18) {
        return std::to_string(static_cast<std::int64_t>(value));
    }
    // glibc/libc++ print the exact decimal value of the double, which equals Python's int(value).
    char buffer[400];
    std::snprintf(buffer, sizeof(buffer), "%.0f", value);
    return buffer;
}

/// Python: `repr(str)` (debug output only).
static std::string pythonStrRepr(const std::string &value) {
    char quote = (value.find('\'') != std::string::npos && value.find('"') == std::string::npos)
                     ? '"'
                     : '\'';
    std::string result(1, quote);
    for (char c : value) {
        if (c == '\\' || c == quote) {
            result += '\\';
        }
        result += c;
    }
    result += quote;
    return result;
}

} // namespace detail

using detail::OrderedTerms;

//===----------------------------------------------------------------------===//
// Free helpers
//===----------------------------------------------------------------------===//

std::string formatPythonFloat(double value) {
    if (std::isnan(value)) {
        return "nan";
    }
    if (std::isinf(value)) {
        return value > 0 ? "inf" : "-inf";
    }
    if (value == 0) {
        return std::signbit(value) ? "-0.0" : "0.0";
    }

    // Shortest round-trip digits, the same digits Python's repr() chooses.
    char buffer[64];
    auto [end, ec] =
        std::to_chars(buffer, buffer + sizeof(buffer), value, std::chars_format::scientific);
    assert(ec == std::errc() && "to_chars failed");
    std::string_view sci(buffer, static_cast<std::size_t>(end - buffer));

    std::string sign;
    if (sci.front() == '-') {
        sign = "-";
        sci.remove_prefix(1);
    }
    std::size_t ePos = sci.find('e');
    std::string digits;
    for (char c : sci.substr(0, ePos)) {
        if (c != '.') {
            digits += c;
        }
    }
    int exponent = std::atoi(std::string(sci.substr(ePos + 1)).c_str());

    // CPython float_repr_style 'short': fixed notation for 1e-4 <= |x| < 1e16.
    std::string body;
    if (exponent >= -4 && exponent < 16) {
        if (exponent >= 0) {
            std::size_t intLen = static_cast<std::size_t>(exponent) + 1;
            if (digits.size() <= intLen) {
                body = digits + std::string(intLen - digits.size(), '0') + ".0";
            } else {
                body = digits.substr(0, intLen) + "." + digits.substr(intLen);
            }
        } else {
            body = "0." + std::string(static_cast<std::size_t>(-exponent - 1), '0') + digits;
        }
    } else {
        body = digits.substr(0, 1);
        if (digits.size() > 1) {
            body += "." + digits.substr(1);
        }
        char expBuffer[16];
        std::snprintf(expBuffer, sizeof(expBuffer), "e%c%02d", exponent < 0 ? '-' : '+',
                      std::abs(exponent));
        body += expBuffer;
    }
    return sign + body;
}

double pythonRound(double value, std::optional<int> ndigits) {
    if (!ndigits) {
        // Python: float.__round__() rounds half to even. (Python raises for inf/nan.)
        if (!std::isfinite(value)) {
            return value;
        }
        double floored = std::floor(value);
        double diff = value - floored; // exact for doubles
        if (diff > 0.5) {
            return floored + 1;
        }
        if (diff < 0.5) {
            return floored;
        }
        return std::fmod(floored, 2.0) == 0 ? floored : floored + 1;
    }

    // Python: float.__round__(ndigits) (CPython `double_round`): round the exact binary value to
    // `ndigits` decimal places with round-half-even, then convert back to the nearest double.
    const int nd = *ndigits;
    constexpr int ndigitsMax = 323;  // (DBL_MANT_DIG - DBL_MIN_EXP) * 0.30103
    constexpr int ndigitsMin = -308; // -(DBL_MAX_EXP + 1) * 0.30103
    if (!std::isfinite(value) || value == 0 || nd > ndigitsMax) {
        return value;
    }
    if (nd < ndigitsMin) {
        return 0.0 * value;
    }

    // Exact decimal expansion of |value| (1074 fractional digits suffice for any double).
    std::vector<char> buffer(1500);
    std::snprintf(buffer.data(), buffer.size(), "%.1074f", std::fabs(value));
    std::string text(buffer.data());
    std::size_t point = text.find('.');
    std::string digits = text.substr(0, point) + text.substr(point + 1);
    long keep = static_cast<long>(point) + nd;
    if (keep < 1) {
        digits.insert(0, static_cast<std::size_t>(1 - keep), '0');
        keep = 1;
    }
    std::string kept = digits.substr(0, static_cast<std::size_t>(keep));
    std::string_view rest = std::string_view(digits).substr(static_cast<std::size_t>(keep));

    bool roundUp = false;
    if (!rest.empty()) {
        if (rest[0] > '5') {
            roundUp = true;
        } else if (rest[0] == '5') {
            bool exactTie = rest.substr(1).find_first_not_of('0') == std::string_view::npos;
            roundUp = !exactTie || ((kept.back() - '0') % 2 == 1);
        }
    }
    if (roundUp) {
        int i = static_cast<int>(kept.size()) - 1;
        for (; i >= 0 && kept[static_cast<std::size_t>(i)] == '9'; --i) {
            kept[static_cast<std::size_t>(i)] = '0';
        }
        if (i < 0) {
            kept.insert(0, 1, '1');
        } else {
            ++kept[static_cast<std::size_t>(i)];
        }
    }

    std::string decimal = kept + "e" + std::to_string(-nd);
    double magnitude = std::strtod(decimal.c_str(), nullptr);
    return std::signbit(value) ? -magnitude : magnitude;
}

std::string termToStr(const Monomial &vars, double coeff) {
    // Python: integral floats are printed as ints.
    std::string coeffStr =
        detail::isIntegral(coeff) ? detail::formatIntegral(coeff) : formatPythonFloat(coeff);
    if (vars.empty()) {
        return coeffStr;
    }
    std::string joined;
    for (std::size_t i = 0; i < vars.size(); ++i) {
        if (i > 0) {
            joined += "*";
        }
        joined += vars[i];
    }
    if (coeff == 1) {
        return joined;
    }
    return coeffStr + "*" + joined;
}

//===----------------------------------------------------------------------===//
// Construction
//===----------------------------------------------------------------------===//

Expression::Expression() = default;

Expression::Expression(double number) {
    // A plain Python number; stored like `Expression(number)` so that `data()` is uniform.
    if (number != 0) {
        data_.emplace(Monomial{}, number);
    }
}

Expression Expression::fromConstant(double constant) {
    // Python: `if data == 0: self._data = {} else: self._data = {(): data}`
    Expression result(constant);
    result.isNumber_ = false;
    return result;
}

double Expression::constantTerm() const {
    auto it = data_.find(Monomial{});
    return it == data_.end() ? 0.0 : it->second;
}

Expression::Expression(const RawTerms &data, std::optional<VarSet> vars) {
    OrderedTerms terms;
    for (const auto &[key, value] : data) {
        terms.set(key, value); // dict literal semantics
    }
    *this = Expression(std::move(terms), std::move(vars), /*skipNormalization=*/false);
}

Expression::Expression(OrderedTerms data, std::optional<VarSet> vars, bool skipNormalization) {
    isNumber_ = false;
    if (!skipNormalization) {
        detail::normalize(data);
    }
    // TermMap keeps the terms in Python's display order:
    // sorted(keys, reverse=True, key=lambda t: (len(t), t)).
    data.forEach([&](const Monomial &key, double value) {
        [[maybe_unused]] bool inserted = data_.emplace(key, value).second;
        assert(inserted && "duplicate monomial after normalization");
    });

    if (vars) {
        vars_ = std::move(*vars);
    } else {
        for (const auto &[key, value] : data_) {
            vars_.insert(key.begin(), key.end());
        }
    }
}

Expression Expression::symbol(const std::string &name) { return Expression(RawTerms{{{name}, 1}}); }

Expression Expression::castIfConstant(OrderedTerms newData, VarSet vars, bool skipNormalization) {
    // Python checks the raw (pre-normalization) data. A result such as {("y",): 0, (): 3} is
    // therefore not collapsed: it becomes a constant Expression that keeps `vars`.
    if (newData.size() == 0) {
        return Expression();
    }
    if (newData.size() == 1 && newData.contains(Monomial{})) {
        return Expression(newData.get(Monomial{}));
    }
    return Expression(std::move(newData), std::move(vars), skipNormalization);
}

bool Expression::isConstant() const {
    return data_.empty() || (data_.size() == 1 && data_.begin()->first.empty());
}

//===----------------------------------------------------------------------===//
// subs / str / repr / eq / hash
//===----------------------------------------------------------------------===//

Expression Expression::subs(const Substitutions &substitutions) const {
    OrderedTerms newData;
    for (const auto &[vars, coeff] : data_) {
        Monomial newKey;
        double mult = 1;
        for (const auto &var : vars) {
            auto it = substitutions.find(var);
            if (it != substitutions.end()) {
                mult *= it->second;
            } else {
                newKey.push_back(var);
            }
        }
        newData.accumulate(newKey, coeff * mult);
    }

    VarSet newVars;
    for (const auto &var : vars_) {
        if (substitutions.find(var) == substitutions.end()) {
            newVars.insert(var);
        }
    }
    return castIfConstant(std::move(newData), std::move(newVars), /*skipNormalization=*/false);
}

std::string Expression::str() const {
    if (data_.empty()) {
        return "0";
    }
    std::string result;
    bool first = true;
    for (const auto &[vars, coeff] : data_) {
        if (!first) {
            result += " + ";
        }
        first = false;
        result += termToStr(vars, coeff);
    }
    return result;
}

std::string Expression::repr() const {
    std::string result = "Expression({";
    bool first = true;
    for (const auto &[vars, coeff] : data_) {
        if (!first) {
            result += ", ";
        }
        first = false;
        result += "(";
        for (std::size_t i = 0; i < vars.size(); ++i) {
            if (i > 0) {
                result += ", ";
            }
            result += detail::pythonStrRepr(vars[i]);
        }
        if (vars.size() == 1) {
            result += ",";
        }
        result += "): ";
        result +=
            detail::isIntegral(coeff) ? detail::formatIntegral(coeff) : formatPythonFloat(coeff);
    }
    result += "})";
    return result;
}

bool Expression::operator==(const Expression &other) const { return data_ == other.data_; }

bool Expression::operator==(double other) const {
    switch (data_.size()) {
    case 0:
        return other == 0;
    case 1:
        if (data_.begin()->first.empty()) {
            return data_.begin()->second == other;
        }
        return false;
    default:
        return false;
    }
}

std::size_t Expression::hash() const {
    // Python makes constant expressions hash like the number; mirrored for consistency.
    if (data_.empty()) {
        return std::hash<double>{}(0.0);
    }
    if (isConstant()) {
        return std::hash<double>{}(data_.begin()->second);
    }
    std::size_t seed = 0;
    auto combine = [&seed](std::size_t value) {
        seed ^= value + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2);
    };
    for (const auto &[vars, coeff] : data_) {
        combine(vars.size());
        for (const auto &var : vars) {
            combine(std::hash<std::string>{}(var));
        }
        combine(std::hash<double>{}(coeff));
    }
    return seed;
}

//===----------------------------------------------------------------------===//
// int / float conversion
//===----------------------------------------------------------------------===//

static void setError(ConversionError *error, ConversionError value) {
    if (error) {
        *error = value;
    }
}

std::optional<double> Expression::toFloat(ConversionError *error) const {
    setError(error, ConversionError::None);
    if (data_.empty()) {
        return 0.0;
    }
    if (data_.size() > 1) {
        setError(error, ConversionError::MoreThanOneTerm);
        return std::nullopt;
    }
    if (!data_.begin()->first.empty()) {
        setError(error, ConversionError::ContainsVariables);
        return std::nullopt;
    }
    return data_.begin()->second;
}

std::optional<std::int64_t> Expression::toInt(ConversionError *error) const {
    std::optional<double> value = toFloat(error);
    if (!value) {
        return std::nullopt;
    }
    if (!std::isfinite(*value)) {
        setError(error, ConversionError::NotFinite);
        return std::nullopt;
    }
    double truncated = std::trunc(*value); // Python int(float) truncates toward zero
    if (truncated < -9223372036854775808.0 || truncated >= 9223372036854775808.0) {
        setError(error, ConversionError::OutOfRange);
        return std::nullopt;
    }
    return static_cast<std::int64_t>(truncated);
}

//===----------------------------------------------------------------------===//
// Arithmetic
//===----------------------------------------------------------------------===//

// Python: `Expression.__mul__(other: Real)`.
Expression Expression::mulReal(const Expression &self, double other) {
    if (other == 0) {
        return Expression();
    }
    // Scaling can underflow a float coefficient to zero; such terms are dropped so that zero
    // coefficients are never stored. Order is preserved, so normalization is skipped.
    OrderedTerms newData;
    for (const auto &[vars, coeff] : self.data_) {
        double newCoeff = coeff * other;
        if (newCoeff != 0) {
            newData.set(vars, newCoeff);
        }
    }
    return castIfConstant(std::move(newData), self.vars_, /*skipNormalization=*/true);
}

// Python: `Expression.__mul__(other: Expression)`.
Expression Expression::mulExpr(const Expression &self, const Expression &other) {
    OrderedTerms newData;
    for (const auto &[vars1, coeff1] : self.data_) {
        for (const auto &[vars2, coeff2] : other.data_) {
            newData.accumulate(detail::concat(vars1, vars2), coeff1 * coeff2);
        }
    }
    VarSet vars = self.vars_;
    vars.insert(other.vars_.begin(), other.vars_.end());
    return castIfConstant(std::move(newData), std::move(vars), /*skipNormalization=*/false);
}

// Python: `Expression.__add__(other: Real)`.
Expression Expression::addReal(const Expression &self, double other) {
    OrderedTerms newData = OrderedTerms::fromTermMap(self.data_);
    newData.set(Monomial{}, newData.get(Monomial{}) + other);
    return castIfConstant(std::move(newData), self.vars_, /*skipNormalization=*/false);
}

// Python: `Expression.__add__(other: Expression)`.
Expression Expression::addExpr(const Expression &self, const Expression &other) {
    OrderedTerms newData = OrderedTerms::fromTermMap(self.data_);
    for (const auto &[otherVars, coeff] : other.data_) {
        double newVal = newData.get(otherVars) + coeff;
        if (newVal == 0) {
            newData.erase(otherVars);
        } else {
            newData.set(otherVars, newVal);
        }
    }
    VarSet vars = self.vars_;
    vars.insert(other.vars_.begin(), other.vars_.end());
    return castIfConstant(std::move(newData), std::move(vars), /*skipNormalization=*/false);
}

// Python operator dispatch: `a * b` calls `a.__mul__(b)`; a plain number returns NotImplemented
// for an Expression operand, so Python falls back to `b.__rmul__(a)`, which is `b.__mul__(a)`.
// Two plain numbers use built-in arithmetic.
Expression operator*(const Expression &lhs, const Expression &rhs) {
    if (lhs.isNumber_ && rhs.isNumber_) {
        return Expression(lhs.constantTerm() * rhs.constantTerm());
    }
    if (rhs.isNumber_) {
        return Expression::mulReal(lhs, rhs.constantTerm());
    }
    if (lhs.isNumber_) {
        return Expression::mulReal(rhs, lhs.constantTerm()); // __rmul__
    }
    return Expression::mulExpr(lhs, rhs);
}

Expression operator*(const Expression &lhs, double rhs) { return lhs * Expression(rhs); }
Expression operator*(double lhs, const Expression &rhs) { return Expression(lhs) * rhs; }

// Same dispatch as `operator*`, for `__add__` / `__radd__`.
Expression operator+(const Expression &lhs, const Expression &rhs) {
    if (lhs.isNumber_ && rhs.isNumber_) {
        return Expression(lhs.constantTerm() + rhs.constantTerm());
    }
    if (rhs.isNumber_) {
        return Expression::addReal(lhs, rhs.constantTerm());
    }
    if (lhs.isNumber_) {
        return Expression::addReal(rhs, lhs.constantTerm()); // __radd__
    }
    return Expression::addExpr(lhs, rhs);
}

Expression operator+(const Expression &lhs, double rhs) { return lhs + Expression(rhs); }
Expression operator+(double lhs, const Expression &rhs) { return Expression(lhs) + rhs; }

Expression &Expression::operator+=(const Expression &rhs) { return *this = *this + rhs; }
Expression &Expression::operator+=(double rhs) { return *this = *this + rhs; }
Expression &Expression::operator*=(const Expression &rhs) { return *this = *this * rhs; }
Expression &Expression::operator*=(double rhs) { return *this = *this * rhs; }

//===----------------------------------------------------------------------===//
// Rounding (constant term only)
//===----------------------------------------------------------------------===//

Expression Expression::builtinToIntHelper(const std::function<double(double)> &func) const {
    if (data_.empty()) {
        return Expression();
    }
    auto constIt = data_.find(Monomial{});
    if (constIt == data_.end()) {
        return *this;
    }
    OrderedTerms newData = OrderedTerms::fromTermMap(data_);
    newData.set(Monomial{}, func(constIt->second));
    return castIfConstant(std::move(newData), vars_, /*skipNormalization=*/false);
}

Expression Expression::ceil() const {
    return builtinToIntHelper([](double x) { return std::ceil(x); });
}

Expression Expression::floor() const {
    return builtinToIntHelper([](double x) { return std::floor(x); });
}

Expression Expression::round(std::optional<int> ndigits) const {
    return builtinToIntHelper([ndigits](double x) { return pythonRound(x, ndigits); });
}

Expression Expression::trunc() const {
    return builtinToIntHelper([](double x) { return std::trunc(x); });
}

} // namespace catalyst::symbolic
