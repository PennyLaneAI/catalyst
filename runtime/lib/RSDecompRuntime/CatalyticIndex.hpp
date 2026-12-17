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

#pragma once

#include <cstdint>
#include <utility>
#include <vector>

#include "CatalyticLibrary.hpp"

namespace RSDecomp::Catalytic {

// Gamma_3 only, or Gamma_3, B+ and B-.
enum class Variant : int64_t { SingleCatalyst = 1, Catalysts = 3 };

/**
 * @brief A kernel: a word W on the scratch after a terminal Clifford C_s, between two CY gates
 * controlled by the data. With (u, v) = W C_s |0> in SU(2), measuring the scratch applies
 * RZ(-2 arg u) to the data with probability 1 - q, and RZ(-2 arg v) with probability q = |v|^2.
 * A free S^j on the scratch before C_s shifts both angles by j pi/2.
 */
struct KernelRecord {
    double success;      // -2 arg u modulo 2 pi
    double failure_diff; // (-2 arg v) - (-2 arg u) modulo 2 pi
    double q;
    uint32_t word; // trie node of W
    uint8_t terminal;
    uint8_t cost; // T count
};

/**
 * @brief All kernels with T cost up to `max_cost` and failure probability up to 0.25, sorted by
 * success angle modulo pi/2 within levels of equal cost and failure class.
 */
class KernelIndex {
  public:
    KernelIndex(Variant variant, int max_cost);

    std::vector<Letter> letters;
    std::vector<KernelRecord> records;

    /**
     * @brief Syllables (axis, letter) of a word in time order.
     */
    std::vector<std::pair<int, Letter>> syllables(uint32_t word) const;

    /**
     * @brief Append the records nearest below and above `target` (mod pi/2) of every level.
     */
    void neighbors(double target, int per_side, std::vector<uint32_t> &out) const;

  private:
    std::vector<double> keys; // success modulo pi/2, parallel to records
    std::vector<std::pair<size_t, size_t>> levels;
    std::vector<uint32_t> word_parent;
    std::vector<uint16_t> word_symbol; // axis * letters.size() + letter
};

/**
 * @brief Time-ordered gates of the terminal Clifford C_s, with C_s|0> one of |0>, |1>, |+>, |->,
 * |+i>, |-i>.
 */
const std::vector<GateName> &terminal_gates(int terminal);

/**
 * @brief The shared index of an alphabet and cap, built on first use.
 */
const KernelIndex &get_index(Variant variant, int max_cost);

} // namespace RSDecomp::Catalytic
