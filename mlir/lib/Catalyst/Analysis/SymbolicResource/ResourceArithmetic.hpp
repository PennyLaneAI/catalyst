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
 * @file ResourceArithmetic.hpp
 *
 * @brief Helpers for combining symbolic resource counts across call sites.
 *
 * C++ ports of the arithmetic helpers PennyLane uses when it resolves Catalyst's resource JSON
 * (`pennylane2/resource/parsing.py`, `extension.py`, `resource.py`):
 *
 * | C++                                | Python                                          |
 * |------------------------------------|-------------------------------------------------|
 * | `numToLetters`                     | `resource.num_to_letters`                       |
 * | `generateDisplayNameForSymbolicVar`| `parsing._generate_display_name_for_symbolic_var` |
 * | `makeSymbolicCallCount`            | `Expression({(var_name,): 1})` in `parsing.py`  |
 * | `safeCeil`                         | `parsing._safe_ceil`                            |
 * | `updateResourceDict`               | `parsing._update_resource_dict`                 |
 * | `weightedSum`                      | `extension.weighted_sum`                        |
 *
 * These are the building blocks for merging a callee's resources into its caller while
 * `ResourceAnalysis` visits call sites in order. They are not wired into `ResourceAnalysis` yet.
 */
#pragma once

#include <cstddef>
#include <map>
#include <string>

#include "Expression.hpp"

namespace catalyst::symbolic {

/// Tolerance (in decimal digits) for float precision issues. Python: `_FLOAT_PRECISION_PLACES`.
inline constexpr int kFloatPrecisionPlaces = 4;

/// Mapping from raw symbolic identifiers (e.g. a dynamic loop hash) to display names.
/// Python: the `display_names: dict[str, str]` threaded through `parsing.py`.
using DisplayNames = std::map<std::string, std::string>;

/// Python: `dict[str, int | float | Expression]` used for resource and extension counts.
using ResourceDict = std::map<std::string, Expression>;

/// Python: `num_to_letters` (0 -> "a", 25 -> "z", 26 -> "aa", 27 -> "ab").
std::string numToLetters(std::size_t num);

/// Return the display name for `var`, assigning the next letter name on first use.
/// `displayNames` is updated in place. Python: `_generate_display_name_for_symbolic_var`.
std::string generateDisplayNameForSymbolicVar(const std::string &var, DisplayNames &displayNames);

/// Symbolic call count for a call whose count is not numeric (e.g. a dynamic loop identified by
/// `rawId`). Python, in `_mlir_resources_to_specs_resources`:
///     var_name = _generate_display_name_for_symbolic_var(call_count, display_names)
///     call_count = Expression({(var_name,): 1})
Expression makeSymbolicCallCount(const std::string &rawId, DisplayNames &displayNames);

/// Round up to the nearest integer after rounding to `kFloatPrecisionPlaces` decimals.
/// For a symbolic value only the constant term is affected. Python: `_safe_ceil`.
Expression safeCeil(const Expression &value);

/**
 * @brief Add `callCount * value` for each entry of `fnResources` into `resultDict`.
 *
 * Python: `_update_resource_dict(result_dict, call_count, fn_resources)`, where `result_dict` is
 * a `defaultdict(int)`:
 *     for label, value in fn_resources.items():
 *         result_dict[label] += call_count * value
 *
 * `ResultMap` needs `operator[]` that default-constructs a missing value (an `Expression` default
 * constructs to 0, like `defaultdict(int)`). `SourceMap` must iterate as `(key, value)` pairs,
 * e.g. `std::map` or `std::unordered_map` (`llvm::StringMap` entries are not pairs and need an
 * adapter).
 */
template <typename ResultMap, typename SourceMap>
void updateResourceDict(ResultMap &resultDict, const Expression &callCount,
                        const SourceMap &fnResources) {
    for (const auto &[label, value] : fnResources) {
        auto &slot = resultDict[label];
        slot = slot + callCount * value;
    }
}

/**
 * @brief Weighted sum of two count dictionaries.
 *
 * Python: `extension.weighted_sum(total, incoming, call_count)`:
 *     result = dict(total)
 *     for name, value in incoming.items():
 *         result[name] = result.get(name, 0) + call_count * value
 *     return result
 */
ResourceDict weightedSum(const ResourceDict &total, const ResourceDict &incoming,
                         const Expression &callCount);

} // namespace catalyst::symbolic
