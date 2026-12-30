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

// Port of PennyLane's tests/resource/test_expression.py. Test names match the Python tests.
// Python `isinstance(result, int|float)` checks are expressed as `result.isNumber()`, and
// `isinstance(result, Expression)` as `!result.isNumber()`.

#include <cmath>
#include <limits>
#include <unordered_map>

#include "Expression.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

using namespace catalyst::symbolic;

namespace {

Expression E(const RawTerms &terms) { return Expression(terms); }

TermMap D(std::initializer_list<std::pair<const Monomial, double>> terms) { return TermMap(terms); }

/// Python: `isinstance(x, (int, float))` for an `ExprResult`.
bool isNumber(const Expression &expr) { return expr.isNumber(); }

Expression sampleExpr() { return E({{{"z", "z"}, 1}, {{"x", "y"}, 1}, {{"x"}, 2}, {{}, 5}}); }

Expression sampleFloatExpr() {
    return E({{{"z", "z"}, 1.5}, {{"x", "y"}, 1.0}, {{"x"}, 2.5}, {{}, 5.0}});
}

enum class RoundFn { Ceil, Floor, Round, Trunc };

Expression applyRound(RoundFn fn, const Expression &expr) {
    switch (fn) {
    case RoundFn::Ceil:
        return expr.ceil();
    case RoundFn::Floor:
        return expr.floor();
    case RoundFn::Round:
        return expr.round();
    case RoundFn::Trunc:
        return expr.trunc();
    }
    return expr;
}

} // namespace

TEST_CASE("test_cast_if_constant (via public operations)", "[Expression]") {
    // `_cast_if_constant` is private; its four branches are reached through public operations.
    Expression zero = E({{{"x"}, 1}}) + E({{{"x"}, -1}});
    CHECK(zero == 0);
    CHECK(isNumber(zero));

    Expression three = E({{{"x"}, 1}, {{}, 3}}) + E({{{"x"}, -1}});
    CHECK(three == 3);
    CHECK(isNumber(three));

    Expression nega = E({{{"x"}, 1}, {{}, -1}}) + E({{{"x"}, -1}});
    CHECK(nega == -1);
    CHECK(isNumber(nega));

    Expression exp = E({{{"x"}, 1}}) + 0;
    CHECK_FALSE(isNumber(exp));
    CHECK(exp == E({{{"x"}, 1}}));
}

TEST_CASE("test_cast_if_constant_floats (via public operations)", "[Expression]") {
    Expression twoAndAHalf = E({{{"x"}, 1}, {{}, 2.5}}) + E({{{"x"}, -1}});
    CHECK(twoAndAHalf == 2.5);
    CHECK(isNumber(twoAndAHalf));

    Expression litZero = E({{{"x"}, 1.5}, {{}, 0.5}}) + E({{{"x"}, -1.5}, {{}, -0.5}});
    CHECK(litZero == 0);
    CHECK(isNumber(litZero));

    Expression nega = E({{{"x"}, 1}, {{}, -1.5}}) + E({{{"x"}, -1}});
    CHECK(nega == -1.5);
    CHECK(isNumber(nega));

    Expression exp = E({{{"x"}, 1.5}}) + 0.0;
    CHECK_FALSE(isNumber(exp));
    CHECK(exp == E({{{"x"}, 1.5}}));
}

TEST_CASE("test_term_to_str", "[Expression]") {
    struct Case {
        Monomial vars;
        double coeff;
        const char *expected;
    };
    auto c = GENERATE(Case{{}, 0, "0"}, Case{{}, 0.0, "0"}, Case{{}, 1, "1"}, Case{{}, 1.0, "1"},
                      Case{{}, 5, "5"}, Case{{}, -0.5, "-0.5"}, Case{{"x"}, 1, "x"},
                      Case{{"x"}, 1.0, "x"}, Case{{"x"}, 3, "3*x"}, Case{{"x"}, 3.0, "3*x"},
                      Case{{"x"}, 2.5, "2.5*x"}, Case{{"x", "x"}, 1, "x*x"},
                      Case{{"x", "y"}, 1, "x*y"}, Case{{"x", "y"}, 2, "2*x*y"},
                      Case{{"x", "y"}, 0.5, "0.5*x*y"}, Case{{"bar", "foo"}, 3, "3*bar*foo"});
    CHECK(termToStr(c.vars, c.coeff) == c.expected);
}

// ---------------------------------------------------------------------------
// TestExpression
// ---------------------------------------------------------------------------

TEST_CASE("TestExpression::test_init_as_int", "[Expression]") {
    Expression expr = Expression::fromConstant(5);
    CHECK(expr.data() == D({{{}, 5}}));
    CHECK(expr.vars().empty());
    CHECK_FALSE(isNumber(expr));

    CHECK(Expression::fromConstant(0).data().empty());
}

TEST_CASE("TestExpression::test_init_as_float", "[Expression]") {
    Expression expr = Expression::fromConstant(2.5);
    CHECK(expr.data() == D({{{}, 2.5}}));
    CHECK(expr.vars().empty());

    Expression zero = Expression::fromConstant(0.0);
    CHECK(zero.data().empty());
    CHECK(zero.vars().empty());
}

TEST_CASE("TestExpression::test_init_normalizes", "[Expression]") {
    Expression expr = E({
        {{"x"}, 1},
        {{"x", "y"}, 1.5}, // combined with the next term
        {{"y", "x"}, 1.0},
        {{"z"}, 0.5},
        {{"foo"}, 0.0}, // disappears
        {{}, 4},
    });
    CHECK(expr.data() == D({{{"x"}, 1}, {{"x", "y"}, 2.5}, {{"z"}, 0.5}, {{}, 4}}));
}

TEST_CASE("TestExpression::test_normalize", "[Expression]") {
    // Python calls _normalize() on an un-normalized expression; here the constructor does it.
    Expression expr = E({{{"x", "y"}, 2}, {{"y", "x"}, -2}, {{"z"}, 1}, {{"foo"}, 0}, {{}, 4}});
    CHECK(expr.data() == D({{{"z"}, 1}, {{}, 4}}));
}

TEST_CASE("TestExpression::test_normalize_cancels_floats", "[Expression]") {
    Expression expr = E({{{"x", "y"}, 1.5}, {{"y", "x"}, -1.5}, {{"z"}, 0.5}, {{}, 4.0}});
    CHECK(expr.data() == D({{{"z"}, 0.5}, {{}, 4.0}}));
}

TEST_CASE("TestExpression::test_vars", "[Expression]") {
    CHECK(sampleExpr().vars() == VarSet{"x", "y", "z"});
}

TEST_CASE("TestExpression::test_subs", "[Expression]") {
    Expression newExpr = sampleExpr().subs({{"x", 3}});
    CHECK(newExpr.data() == D({{{"z", "z"}, 1}, {{"y"}, 3}, {{}, 11}}));
    CHECK(newExpr.vars() == VarSet{"y", "z"});

    Expression newExpr2 = newExpr.subs({{"y", 4}});
    CHECK(newExpr2.data() == D({{{"z", "z"}, 1}, {{}, 23}}));
    CHECK(newExpr2.vars() == VarSet{"z"});

    Expression newExpr3 = newExpr2.subs({{"z", 3}});
    CHECK(isNumber(newExpr3));
    CHECK(newExpr3 == 32);
}

TEST_CASE("TestExpression::test_subs_float", "[Expression]") {
    Expression newExpr = sampleFloatExpr().subs({{"x", 2.0}});
    CHECK(newExpr.data() == D({{{"z", "z"}, 1.5}, {{"y"}, 2.0}, {{}, 10.0}}));
    CHECK(newExpr.vars() == VarSet{"y", "z"});

    Expression expr = E({{{"x"}, 2}, {{"y"}, 1}});
    CHECK(expr.subs({{"x", 1.5}}) == E({{{"y"}, 1}, {{}, 3.0}}));

    Expression result = E({{{"x"}, 1.5}, {{}, 0.5}}).subs({{"x", 2}});
    CHECK(isNumber(result));
    CHECK(result == 3.5);
}

TEST_CASE("TestExpression::test_subs_doesnt_mutate", "[Expression]") {
    Expression s = E({{{"x"}, 1}, {{"y"}, -1}});
    Substitutions input{{"x", 5}};
    Substitutions withY = input;
    withY["y"] = 5;
    (void)s.subs(withY);
    CHECK(input == Substitutions{{"x", 5}});
    CHECK(s == E({{{"x"}, 1}, {{"y"}, -1}}));
}

TEST_CASE("TestExpression::test_subs_cancels_out", "[Expression]") {
    Expression subbed = E({{{"x"}, 1}, {{"y"}, -1}}).subs({{"x", 5}, {"y", 5}});
    CHECK(subbed == 0);
    CHECK(isNumber(subbed));
}

TEST_CASE("TestExpression::test_subs_kwargs", "[Expression]") {
    // Python kwargs and dict forms are the same map here.
    CHECK(sampleExpr().subs({{"x", 2}, {"z", 3}}) == sampleExpr().subs({{"z", 3}, {"x", 2}}));
}

TEST_CASE("TestExpression::test_str", "[Expression]") {
    CHECK(E({}).str() == "0");
    CHECK(E({{{}, 5}}).str() == "5");
    CHECK(E({{{"x"}, 1}}).str() == "x");
    CHECK(E({{{"x"}, 3}}).str() == "3*x");
    CHECK(E({{{"x", "y"}, 2}}).str() == "2*x*y");
}

TEST_CASE("TestExpression::test_str2", "[Expression]") {
    CHECK(sampleExpr().str() == "z*z + x*y + 2*x + 5");
}

TEST_CASE("TestExpression::test_str3", "[Expression]") {
    CHECK(sampleFloatExpr().str() == "1.5*z*z + x*y + 2.5*x + 5");
}

TEST_CASE("TestExpression::test_repr", "[Expression]") {
    // Python: f"Expression({sample_expr._data})"
    CHECK(sampleExpr().repr() == "Expression({('z', 'z'): 1, ('x', 'y'): 1, ('x',): 2, (): 5})");
}

TEST_CASE("TestExpression::test_eq", "[Expression]") {
    Expression expr1 = E({{{"x"}, 1}, {{}, 2}});
    Expression expr2 = E({{{"x"}, 1}, {{}, 2}});
    Expression expr3 = E({{{"x"}, 1}, {{}, 3}});
    Expression expr4 = E({{{"y"}, 1}, {{}, 2}});
    CHECK(expr1 == expr2);
    CHECK(expr1 != expr3);
    CHECK(expr1 != expr4);
    CHECK(expr1 != 1);
    CHECK(expr1 != 2);
    CHECK(expr1 != 3);
}

TEST_CASE("TestExpression::test_eq_with_constants", "[Expression]") {
    CHECK(E({{{}, 2}}) == 2);
    CHECK(E({{{}, 2}}) != 3);
    CHECK(E({}) == 0);
    CHECK(E({}) != 1);
    CHECK(E({{{"x"}, 1}}) != 1);

    CHECK(E({{{}, 2.5}}) == 2.5);
    CHECK(E({{{}, 2.5}}) != 2);
    CHECK(E({}) == 0.0);
    CHECK(E({}) != 0.5);

    CHECK(E({{{}, 2.0}}) == 2);
    CHECK(E({{{}, 2}}) == 2.0);
    CHECK(E({{{}, 2}}) == E({{{}, 2.0}}));
    CHECK(E({{{"x"}, 1.0}}) == E({{{"x"}, 1}}));
}

TEST_CASE("TestExpression::test_hash", "[Expression]") {
    Expression expr1 = E({{{"x"}, 1}, {{}, 2}});
    Expression expr2 = E({{{"x"}, 1}, {{}, 2}});
    Expression expr3 = E({{{"x"}, 1}, {{"y"}, 1}});

    CHECK(expr1.hash() == expr2.hash());
    CHECK(expr1.hash() == expr3.subs({{"y", 2}}).hash());

    CHECK(E({{{}, 3}}).hash() == std::hash<double>{}(3));
    CHECK(E({{{}, 2.5}}).hash() == std::hash<double>{}(2.5));
    CHECK(E({{{}, 0.0}}).hash() == std::hash<double>{}(0));
    CHECK(E({{{"x"}, 1.0}}).hash() == E({{{"x"}, 1}}).hash());

    std::unordered_map<Expression, const char *> lookup{{E({{{}, 2.5}}), "a"}};
    CHECK(lookup.at(Expression(2.5)) == std::string("a"));
}

// ---------------------------------------------------------------------------
// TestExpressionMath
// ---------------------------------------------------------------------------

TEST_CASE("TestExpressionMath::test_int", "[Expression]") {
    CHECK(E({}).toInt() == 0);
    CHECK(E({{{}, 5}}).toInt() == 5);
    CHECK_FALSE(E({{{"x"}, 1}}).toInt().has_value());
    CHECK_FALSE(E({{{"x"}, 1}, {{"y"}, 1}}).toInt().has_value());
}

TEST_CASE("TestExpressionMath::test_add", "[Expression]") {
    Expression expr1 = E({{{"x"}, 1}, {{}, 1}});
    Expression expr2 = E({{{"y"}, 2}, {{}, 2}});
    CHECK((expr1 + expr2).data() == D({{{"x"}, 1}, {{"y"}, 2}, {{}, 3}}));
    CHECK(expr1 + expr2 == expr2 + expr1);
}

TEST_CASE("TestExpressionMath::test_add_with_overlapping_vars", "[Expression]") {
    Expression expr1 = E({{{"x"}, 1}, {{}, 1}});
    Expression expr2 = E({{{"x"}, 2}, {{}, 2}});
    CHECK((expr1 + expr2).data() == D({{{"x"}, 3}, {{}, 3}}));
    CHECK(expr1 + expr2 == expr2 + expr1);
}

TEST_CASE("TestExpressionMath::test_add_int", "[Expression]") {
    Expression expr = E({{{"x"}, 1}, {{}, 2}});
    CHECK((expr + 3).data() == D({{{"x"}, 1}, {{}, 5}}));
    CHECK(expr + 3 == 3 + expr);
}

TEST_CASE("TestExpressionMath::test_add_cancels", "[Expression]") {
    Expression expr1 = E({{{"x"}, 1}, {{}, 1}});
    Expression expr2 = E({{{"x"}, -1}, {{}, 2}});
    Expression expr3 = E({{{"x"}, -1}, {{}, -1}});

    CHECK(expr1 + expr2 == 3);
    CHECK(isNumber(expr1 + expr2));
    CHECK(expr1 + expr3 == 0);
    CHECK(isNumber(expr1 + expr3));
}

TEST_CASE("TestExpressionMath::test_add_casts_to_int", "[Expression]") {
    Expression expr = E({{{}, 2}});
    CHECK(isNumber(expr + 3));
    CHECK(expr + 3 == 5);
    CHECK(isNumber(expr + E({{{}, 3}})));
    CHECK(expr + E({{{}, 3}}) == 5);
}

TEST_CASE("TestExpressionMath::test_mul", "[Expression]") {
    Expression expr1 = E({{{"x"}, 1}, {{}, 2}});
    Expression expr2 = E({{{"y"}, 3}, {{}, 4}});
    CHECK((expr1 * expr2).data() == D({{{"x", "y"}, 3}, {{"x"}, 4}, {{"y"}, 6}, {{}, 8}}));
    CHECK(expr1 * expr2 == expr2 * expr1);
}

TEST_CASE("TestExpressionMath::test_mul_with_overlapping_vars", "[Expression]") {
    Expression expr1 = E({{{"x"}, 1}, {{}, 2}});
    Expression expr2 = E({{{"x"}, 3}, {{}, 4}});
    CHECK((expr1 * expr2).data() == D({{{"x", "x"}, 3}, {{"x"}, 10}, {{}, 8}}));
    CHECK(expr1 * expr2 == expr2 * expr1);
}

TEST_CASE("TestExpressionMath::test_mul_int", "[Expression]") {
    Expression expr = E({{{"x"}, 1}, {{}, 2}});
    CHECK((expr * 3).data() == D({{{"x"}, 3}, {{}, 6}}));
    CHECK(expr * 3 == 3 * expr);
}

TEST_CASE("TestExpressionMath::test_mul_zero", "[Expression]") {
    Expression expr = E({{{"x"}, 1}, {{}, 2}});
    CHECK(isNumber(expr * 0));
    CHECK(expr * 0 == 0 * expr);
    CHECK(expr * 0 == 0);
}

TEST_CASE("TestExpressionMath::test_mul_casts_to_int", "[Expression]") {
    Expression expr = E({{{}, 2}});
    CHECK(isNumber(expr * 3));
    CHECK(expr * 3 == 6);
    CHECK(isNumber(expr * E({{{}, 3}})));
    CHECK(expr * E({{{}, 3}}) == 6);
}

TEST_CASE("TestExpressionMath::test_rounding", "[Expression]") {
    auto fn = GENERATE(RoundFn::Ceil, RoundFn::Floor, RoundFn::Round, RoundFn::Trunc);
    Expression expr = E({{{"x"}, 2}, {{}, 3}});
    CHECK(applyRound(fn, expr).data() == D({{{"x"}, 2}, {{}, 3}}));

    Expression result = applyRound(fn, Expression::fromConstant(0));
    CHECK(result == 0);
    CHECK(isNumber(result));
}

TEST_CASE("TestExpressionMath::test_round_ndigits", "[Expression]") {
    Expression expr = E({{{"x"}, 2}, {{}, 3.14159}});
    CHECK(expr.round(2).data() == D({{{"x"}, 2}, {{}, 3.14}}));
}

// ---------------------------------------------------------------------------
// TestExpressionFloatMath
// ---------------------------------------------------------------------------

TEST_CASE("TestExpressionFloatMath::test_int_truncates", "[Expression]") {
    CHECK(E({{{}, 2.9}}).toInt() == 2);
    CHECK(E({{{}, -2.9}}).toInt() == -2);
    CHECK(E({{{}, 2.5}}).toInt() == 2);

    ConversionError error = ConversionError::None;
    CHECK_FALSE(E({{{"x"}, 1.5}}).toInt(&error).has_value());
    CHECK(error == ConversionError::ContainsVariables);
    CHECK_FALSE(E({{{"x"}, 1.5}, {{}, 1.5}}).toInt(&error).has_value());
    CHECK(error == ConversionError::MoreThanOneTerm);
}

TEST_CASE("TestExpressionFloatMath::test_float", "[Expression]") {
    CHECK(E({}).toFloat() == 0.0);
    CHECK(E({{{}, 2.5}}).toFloat() == 2.5);
    CHECK(E({{{}, 5}}).toFloat() == 5.0);

    ConversionError error = ConversionError::None;
    CHECK_FALSE(E({{{"x"}, 1.5}}).toFloat(&error).has_value());
    CHECK(error == ConversionError::ContainsVariables);
    CHECK_FALSE(E({{{"x"}, 1.5}, {{}, 1.5}}).toFloat(&error).has_value());
    CHECK(error == ConversionError::MoreThanOneTerm);
}

TEST_CASE("TestExpressionFloatMath::test_add", "[Expression]") {
    Expression expr1 = E({{{"x"}, 1.5}, {{}, 0.5}});
    Expression expr2 = E({{{"y"}, 2.5}, {{}, 2.0}});
    CHECK((expr1 + expr2).data() == D({{{"x"}, 1.5}, {{"y"}, 2.5}, {{}, 2.5}}));
    CHECK(expr1 + expr2 == expr2 + expr1);
}

TEST_CASE("TestExpressionFloatMath::test_add_with_overlapping_vars", "[Expression]") {
    Expression expr1 = E({{{"x"}, 1.5}, {{}, 0.5}});
    Expression expr2 = E({{{"x"}, 2.0}, {{}, 2.0}});
    CHECK((expr1 + expr2).data() == D({{{"x"}, 3.5}, {{}, 2.5}}));
    CHECK(expr1 + expr2 == expr2 + expr1);
}

TEST_CASE("TestExpressionFloatMath::test_add_float", "[Expression]") {
    Expression expr = E({{{"x"}, 1}, {{}, 2}});
    CHECK((expr + 0.5).data() == D({{{"x"}, 1}, {{}, 2.5}}));
    CHECK(expr + 0.5 == 0.5 + expr);
}

TEST_CASE("TestExpressionFloatMath::test_add_cancels", "[Expression]") {
    Expression expr1 = E({{{"x"}, 1.5}, {{}, 0.5}});

    Expression result = expr1 + E({{{"x"}, -1.5}, {{}, 2.0}});
    CHECK(result == 2.5);
    CHECK(isNumber(result));

    result = expr1 + E({{{"x"}, -1.5}, {{}, -0.5}});
    CHECK(result == 0);
    CHECK(isNumber(result));
}

TEST_CASE("TestExpressionFloatMath::test_add_casts_to_float", "[Expression]") {
    Expression expr = E({{{}, 2.5}});
    CHECK(isNumber(expr + 1));
    CHECK(expr + 1 == 3.5);
    CHECK(isNumber(expr + E({{{}, 0.5}})));
    CHECK(expr + E({{{}, 0.5}}) == 3.0);
}

TEST_CASE("TestExpressionFloatMath::test_mul", "[Expression]") {
    Expression expr1 = E({{{"x"}, 1.5}, {{}, 2.0}});
    Expression expr2 = E({{{"y"}, 0.5}, {{}, 4.0}});
    CHECK((expr1 * expr2).data() == D({{{"x", "y"}, 0.75}, {{"x"}, 6.0}, {{"y"}, 1.0}, {{}, 8.0}}));
    CHECK(expr1 * expr2 == expr2 * expr1);
}

TEST_CASE("TestExpressionFloatMath::test_mul_with_overlapping_vars", "[Expression]") {
    Expression expr1 = E({{{"x"}, 1.5}, {{}, 2.0}});
    Expression expr2 = E({{{"x"}, 0.5}, {{}, 4.0}});
    CHECK((expr1 * expr2).data() == D({{{"x", "x"}, 0.75}, {{"x"}, 7.0}, {{}, 8.0}}));
    CHECK(expr1 * expr2 == expr2 * expr1);
}

TEST_CASE("TestExpressionFloatMath::test_mul_float", "[Expression]") {
    Expression expr = E({{{"x"}, 2}, {{}, 3}});
    CHECK((expr * 0.5).data() == D({{{"x"}, 1.0}, {{}, 1.5}}));
    CHECK(expr * 0.5 == 0.5 * expr);
}

TEST_CASE("TestExpressionFloatMath::test_mul_float_zero", "[Expression]") {
    Expression expr = E({{{"x"}, 1.5}, {{}, 2.5}});
    CHECK(isNumber(expr * 0.0));
    CHECK(expr * 0.0 == 0.0 * expr);
    CHECK(expr * 0.0 == 0);
}

TEST_CASE("TestExpressionFloatMath::test_mul_casts_to_float", "[Expression]") {
    Expression expr = E({{{}, 2.5}});
    CHECK(isNumber(expr * 2));
    CHECK(expr * 2 == 5.0);
    CHECK(isNumber(expr * E({{{}, 2.0}})));
    CHECK(expr * E({{{}, 2.0}}) == 5.0);
}

TEST_CASE("TestExpressionFloatMath::test_mul_underflow_normalizes", "[Expression]") {
    Expression expr = E({{{"x"}, 5e-324}, {{}, 2.0}});
    Expression newExpr = expr * 0.5;
    CHECK(newExpr == 1.0);
    CHECK(isNumber(newExpr));
}

TEST_CASE("TestExpressionFloatMath::test_rounding_no_constant_term", "[Expression]") {
    auto fn = GENERATE(RoundFn::Ceil, RoundFn::Floor, RoundFn::Round, RoundFn::Trunc);
    Expression expr = E({{{"x"}, 1.5}, {{"y"}, 2.5}});
    Expression result = applyRound(fn, expr);
    // Python checks identity (`func(expr) is expr`); here the copy must be unchanged.
    CHECK(result.data() == expr.data());
    CHECK(result.vars() == expr.vars());
}

TEST_CASE("TestExpressionFloatMath::test_rounding_float_constant_casts_to_int", "[Expression]") {
    auto [fn, expected] = GENERATE(std::pair{RoundFn::Ceil, 3.0}, std::pair{RoundFn::Floor, 2.0},
                                   std::pair{RoundFn::Round, 2.0}, std::pair{RoundFn::Trunc, 2.0});
    Expression result = applyRound(fn, E({{{}, 2.5}}));
    CHECK(result == expected);
    CHECK(isNumber(result));
}

TEST_CASE("TestExpressionFloatMath::test_rounding_negative_float_constant", "[Expression]") {
    auto [fn, expected] =
        GENERATE(std::pair{RoundFn::Ceil, -2.0}, std::pair{RoundFn::Floor, -3.0},
                 std::pair{RoundFn::Round, -2.0}, std::pair{RoundFn::Trunc, -2.0});
    Expression result = applyRound(fn, E({{{}, -2.5}}));
    CHECK(result == expected);
    CHECK(isNumber(result));
}

TEST_CASE("TestExpressionFloatMath::test_rounding_only_constant_term_is_affected", "[Expression]") {
    auto [fn, expected] = GENERATE(std::pair{RoundFn::Ceil, 2.0}, std::pair{RoundFn::Floor, 1.0},
                                   std::pair{RoundFn::Round, 2.0}, std::pair{RoundFn::Trunc, 1.0});
    Expression expr = E({{{"x", "y"}, 1.5}, {{"z"}, 2.5}, {{}, 1.5}});
    Expression result = applyRound(fn, expr);
    CHECK(result.data() == D({{{"x", "y"}, 1.5}, {{"z"}, 2.5}, {{}, expected}}));
    CHECK(result.vars() == VarSet{"x", "y", "z"});
    CHECK(expr.data() == D({{{"x", "y"}, 1.5}, {{"z"}, 2.5}, {{}, 1.5}}));
}

TEST_CASE("TestExpressionFloatMath::test_rounding_zeroed_constant_term_is_dropped",
          "[Expression]") {
    auto [fn, coeff] = GENERATE(std::pair{RoundFn::Ceil, -0.25}, std::pair{RoundFn::Floor, 0.25},
                                std::pair{RoundFn::Round, 0.25}, std::pair{RoundFn::Trunc, 0.25});
    Expression result = applyRound(fn, E({{{"x"}, 1.5}, {{}, coeff}}));
    CHECK_FALSE(isNumber(result));
    CHECK(result.data() == D({{{"x"}, 1.5}}));
}

TEST_CASE("TestExpressionFloatMath::test_math_with_numeric_types", "[Expression]") {
    // The Fraction-typed parts of the Python test have no C++ counterpart (coefficients are
    // double); the float parts are kept.
    Expression expr = E({{{"x"}, 1.5}, {{}, 2.5}});
    CHECK(expr + 0.5 == E({{{"x"}, 1.5}, {{}, 3}}));
}

// ---------------------------------------------------------------------------
// Behaviours of the Python implementation that its tests do not pin down
// ---------------------------------------------------------------------------

TEST_CASE("Python quirk: subs that zeroes a term keeps stale vars", "[Expression][python-parity]") {
    // Python: Expression({("x","y"): 1, (): 3}).subs(x=0) -> Expression({(): 3}), vars {"y"}
    // (_cast_if_constant checks the data before zero terms are removed).
    Expression result = E({{{"x", "y"}, 1}, {{}, 3}}).subs({{"x", 0}});
    CHECK(result == 3);
    CHECK(result.isConstant());
    CHECK_FALSE(result.isNumber());
    CHECK(result.vars() == VarSet{"y"});
    CHECK(result.str() == "3");
}

TEST_CASE("Python quirk: cancelling unsorted key is skipped", "[Expression][python-parity]") {
    // Python's public constructor raises KeyError for this plain dict; the defaultdict that
    // __mul__ and subs pass to the same code gives the result below.
    CHECK(E({{{"y", "x"}, 1}, {{"x", "y"}, -1}}) == 0);
    // Reached through __mul__ in Python without error: (x - y) * (x + y).
    Expression product = E({{{"x"}, 1}, {{"y"}, -1}}) * E({{{"x"}, 1}, {{"y"}, 1}});
    CHECK(product.str() == "-1*y*y + x*x");
}

TEST_CASE("Python dispatch: Real operand vs Expression operand", "[Expression][python-parity]") {
    // Python: `expr * 0.5` (Real path) filters products that underflow to zero before
    // `_cast_if_constant`, so the result collapses to a number. `expr * Expression(0.5)`
    // (Expression path) does not, so it stays an Expression that keeps `vars`.
    Expression expr = E({{{"x"}, 5e-324}, {{}, 2.0}});
    Expression realPath = expr * 0.5;
    CHECK(realPath.isNumber());
    CHECK(realPath.vars().empty());
    Expression exprPath = expr * Expression::fromConstant(0.5);
    CHECK_FALSE(exprPath.isNumber());
    CHECK(exprPath.vars() == VarSet{"x"});
    CHECK(realPath == exprPath);
    // A number on the left uses __rmul__, i.e. the Real path.
    CHECK((Expression(0.5) * expr).isNumber());
    // Two numbers use built-in arithmetic.
    CHECK((Expression(2) * Expression(3)).isNumber());
}

TEST_CASE("Expression::symbol and mixed arithmetic", "[Expression]") {
    Expression a = Expression::symbol("a");
    CHECK(a == E({{{"a"}, 1}}));
    CHECK(a.vars() == VarSet{"a"});
    Expression total = 1 + 2 * a;
    total += a * 3;
    CHECK(total.str() == "5*a + 1");
    CHECK(total.subs({{"a", 2}}) == 11);
}

TEST_CASE("formatPythonFloat matches Python repr", "[Expression][python-parity]") {
    CHECK(formatPythonFloat(2.5) == "2.5");
    CHECK(formatPythonFloat(-0.5) == "-0.5");
    CHECK(formatPythonFloat(0.1) == "0.1");
    CHECK(formatPythonFloat(1.0 / 3.0) == "0.3333333333333333");
    CHECK(formatPythonFloat(0.0001) == "0.0001");
    CHECK(formatPythonFloat(0.00001) == "1e-05");
    CHECK(formatPythonFloat(1.5e-7) == "1.5e-07");
    CHECK(formatPythonFloat(5e-324) == "5e-324");
    CHECK(formatPythonFloat(1e15) == "1000000000000000.0");
    CHECK(formatPythonFloat(1e16) == "1e+16");
    CHECK(formatPythonFloat(123456.789) == "123456.789");
    CHECK(formatPythonFloat(std::numeric_limits<double>::infinity()) == "inf");
    CHECK(termToStr({}, 1e20) == "100000000000000000000");
}

TEST_CASE("pythonRound matches Python round", "[Expression][python-parity]") {
    // Round half to even.
    CHECK(pythonRound(0.5) == 0);
    CHECK(pythonRound(1.5) == 2);
    CHECK(pythonRound(2.5) == 2);
    CHECK(pythonRound(-0.5) == 0);
    CHECK(pythonRound(-1.5) == -2);
    // ndigits rounds the exact binary value: 2.675 is 2.67499999...
    CHECK(pythonRound(2.675, 2) == 2.67);
    CHECK(pythonRound(0.125, 2) == 0.12);
    CHECK(pythonRound(0.375, 2) == 0.38);
    CHECK(pythonRound(1234.5, -1) == 1230);
    CHECK(pythonRound(1235.0, -1) == 1240);
    CHECK(pythonRound(1225.0, -1) == 1220);
    CHECK(pythonRound(5.0, -1) == 0);
    CHECK(pythonRound(15.0, -1) == 20);
    CHECK(pythonRound(3.0000000001, 4) == 3.0);
}
