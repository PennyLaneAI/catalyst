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

#include "ResourceArithmetic.hpp"

namespace catalyst::symbolic {

std::string numToLetters(std::size_t num) {
    static constexpr char asciiLowercase[] = "abcdefghijklmnopqrstuvwxyz";
    if (num < 26) {
        return std::string(1, asciiLowercase[num]);
    }
    return numToLetters(num / 26 - 1) + asciiLowercase[num % 26];
}

std::string generateDisplayNameForSymbolicVar(const std::string &var, DisplayNames &displayNames) {
    auto it = displayNames.find(var);
    if (it == displayNames.end()) {
        it = displayNames.emplace(var, numToLetters(displayNames.size())).first;
    }
    return it->second;
}

Expression makeSymbolicCallCount(const std::string &rawId, DisplayNames &displayNames) {
    return Expression::symbol(generateDisplayNameForSymbolicVar(rawId, displayNames));
}

Expression safeCeil(const Expression &value) {
    // Python: math.ceil(round(value, _FLOAT_PRECISION_PLACES))
    return value.round(kFloatPrecisionPlaces).ceil();
}

ResourceDict weightedSum(const ResourceDict &total, const ResourceDict &incoming,
                         const Expression &callCount) {
    ResourceDict result = total;
    for (const auto &[name, value] : incoming) {
        auto it = result.find(name);
        Expression current = it == result.end() ? Expression() : it->second;
        result[name] = current + callCount * value;
    }
    return result;
}

} // namespace catalyst::symbolic
