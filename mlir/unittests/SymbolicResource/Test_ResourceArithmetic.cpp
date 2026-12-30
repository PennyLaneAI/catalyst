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

// Ports of the PennyLane tests for the helpers in ResourceArithmetic.hpp:
//   tests/resource/test_resource.py::test_num_to_letters
//   tests/resource/test_parsing.py::test_generate_display_name_for_symbolic_var
//   tests/resource/test_extension.py::test_weighted_sum
// plus tests for `_safe_ceil` / `_update_resource_dict`, which PennyLane covers only through
// `parse_resources_json`.

#include <map>
#include <string>
#include <unordered_map>

#include "Expression.hpp"
#include "ResourceArithmetic.hpp"

#include <catch2/catch_test_macros.hpp>

using namespace catalyst::symbolic;

TEST_CASE("test_num_to_letters", "[ResourceArithmetic]") {
    CHECK(numToLetters(0) == "a");
    CHECK(numToLetters(1) == "b");
    CHECK(numToLetters(25) == "z");
    CHECK(numToLetters(26) == "aa");
    CHECK(numToLetters(27) == "ab");
    CHECK(numToLetters(51) == "az");
    CHECK(numToLetters(52) == "ba");
}

TEST_CASE("test_generate_display_name_for_symbolic_var", "[ResourceArithmetic]") {
    DisplayNames displayNames;
    CHECK(generateDisplayNameForSymbolicVar("x", displayNames) == "a");
    CHECK(generateDisplayNameForSymbolicVar("y", displayNames) == "b");
    CHECK(generateDisplayNameForSymbolicVar("x", displayNames) == "a");
    CHECK(displayNames == DisplayNames{{"x", "a"}, {"y", "b"}});
}

TEST_CASE("makeSymbolicCallCount", "[ResourceArithmetic]") {
    DisplayNames displayNames;
    Expression count = makeSymbolicCallCount("0x1f2e3d4c5b6a7980", displayNames);
    CHECK(count == Expression(RawTerms{{{"a"}, 1}}));
    CHECK(makeSymbolicCallCount("0x1f2e3d4c5b6a7980", displayNames) == count);
    CHECK(makeSymbolicCallCount("0xdeadbeef", displayNames) == Expression::symbol("b"));
}

TEST_CASE("test_weighted_sum", "[ResourceArithmetic]") {
    ResourceDict incoming{{"Hadamard", 4}};
    ResourceDict total{{"CNOT", 2}};
    CHECK(weightedSum({}, incoming, 3) == ResourceDict{{"Hadamard", 12}});
    CHECK(weightedSum(total, incoming, 3) == ResourceDict{{"CNOT", 2}, {"Hadamard", 12}});
    CHECK(total == ResourceDict{{"CNOT", 2}});
    CHECK(incoming == ResourceDict{{"Hadamard", 4}});
}

TEST_CASE("weighted_sum with a symbolic call count", "[ResourceArithmetic]") {
    // Python docstring example for register_resource_extension.
    Expression a = Expression::symbol("a");
    ResourceDict combined = weightedSum({{"count", 1}}, {{"count", 2}}, a);
    CHECK(combined.at("count").subs({{"a", 0}}) == 1);
    CHECK(combined.at("count").subs({{"a", 3}}) == 7);
}

TEST_CASE("safe_ceil", "[ResourceArithmetic]") {
    // Python: math.ceil(round(value, 4))
    CHECK(safeCeil(Expression(2.00001)) == 2); // float noise below 1e-4 is ignored
    CHECK(safeCeil(Expression(2.0001)) == 3);
    CHECK(safeCeil(Expression(2.5)) == 3);
    CHECK(safeCeil(Expression(7)) == 7);
    // Symbolic: only the constant term is rounded up; variable coefficients are untouched.
    Expression expr(RawTerms{{{"a"}, 0.5}, {{}, 1.25}});
    CHECK(safeCeil(expr) == Expression(RawTerms{{{"a"}, 0.5}, {{}, 2}}));
}

TEST_CASE("update_resource_dict mirrors the merge in parse_resources_json",
          "[ResourceArithmetic]") {
    // Mirrors test_parsing.py::test_parse_resources_json_misc: a dynamic loop (symbolic count
    // `a`) that applies PauliX twice and measures once, called from a circuit that already
    // measures once.
    DisplayNames displayNames;
    Expression callCount = makeSymbolicCallCount("dyn_for_loop_1-hash", displayNames);

    ResourceDict counts{{"Hadamard", 3}};
    ResourceDict measurements{{"expval(PauliZ)", 1}};
    updateResourceDict(counts, callCount, ResourceDict{{"PauliX", 2}});
    updateResourceDict(measurements, callCount, ResourceDict{{"expval(PauliZ)", 1}});

    CHECK(counts == ResourceDict{{"Hadamard", 3}, {"PauliX", Expression(RawTerms{{{"a"}, 2}})}});
    CHECK(measurements.at("expval(PauliZ)") == Expression(RawTerms{{{"a"}, 1}, {{}, 1}}));

    // Numeric call counts and plain double sources (ResourceResult's current value type).
    std::unordered_map<std::string, Expression> result;
    std::map<std::string, double> callee{{"CNOT", 2.0}, {"RZ", 0.5}};
    updateResourceDict(result, 3, callee);
    updateResourceDict(result, Expression::symbol("b"), callee);
    CHECK(result.at("CNOT").str() == "2*b + 6");
    CHECK(result.at("RZ").str() == "0.5*b + 1.5");
}

TEST_CASE("nested symbolic call counts multiply", "[ResourceArithmetic]") {
    // circuit -> dyn loop (a) -> dyn loop (b) -> 1 Hadamard; plus 2 Hadamards in the outer loop.
    ResourceDict inner{{"Hadamard", 1}};
    ResourceDict outer{{"Hadamard", 2}};
    updateResourceDict(outer, Expression::symbol("b"), inner);
    ResourceDict circuit;
    updateResourceDict(circuit, Expression::symbol("a"), outer);
    CHECK(circuit.at("Hadamard").str() == "a*b + 2*a");
    CHECK(circuit.at("Hadamard").subs({{"a", 3}, {"b", 4}}) == 18);
}
