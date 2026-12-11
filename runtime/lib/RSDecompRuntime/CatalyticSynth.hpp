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

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "CatalyticIndex.hpp"

/**
 * Catalytic mixed-fallback synthesis of RZ(theta), following arXiv:2612.13839.
 *
 * A protocol is a tree of steps. A step applies gates to the data, a scratch qubit and the
 * catalysts, and either ends or measures the scratch and continues with the node of the outcome.
 * A node picks one of its steps at random with fixed weights. Every branch applies a Z rotation
 * to the data, so the channel is a mixture of Z rotations, and its full diamond-norm distance to
 * RZ(theta) is |c - e^{-i theta}|, with c the average of K00 conj(K11) over the branches.
 *
 * Each node mixes candidate columns with weights from a linear program: minimize the expected T
 * count subject to |sum_j y_j (c_j - e^{-i theta})| <= eps, the disk replaced by an inscribed
 * polygon. The candidates are exact data rotations of the gate set, and kernels from the indexes
 * whose failures are corrected by child protocols at several tolerances. Children are estimated
 * first, and compiled only when the LP selects them.
 */
namespace RSDecomp::Catalytic {

struct Step {
    std::vector<Gate> gates;
    double phase = 0; // the step multiplies the state by e^{i phase}
    bool measure = false;
    // Node for outcome 0 and 1 of the measurement, or next[0] without one; -1 ends the protocol.
    int64_t next[2] = {-1, -1};
};

struct Protocol {
    // The steps of each node with their cumulative weights.
    std::vector<std::vector<std::pair<double, Step>>> nodes;
    double expected_t = 0;
    double error = 0; // full diamond-norm error |c - e^{-i theta}|
};

/**
 * @brief Compile a protocol for RZ(theta) with full diamond-norm error at most `diamond_eps`,
 * which must be at least 2e-12.
 */
Protocol compile_protocol(double theta, double diamond_eps, Variant variant);

/**
 * @brief The step of `node` selected by a uniform sample in [0, 1).
 */
const Step &select_step(const Protocol &protocol, int64_t node, double uniform_sample);

extern "C" {

// The protocol for RZ(theta) with full diamond-norm error at most 2 * epsilon, as for the other
// `rs_*` functions, and `variant` 1 (Gamma_3) or 3 (Gamma_3, B+ and B-). The functions are
// deterministic in their arguments, so calls with the same node and sample refer to the same step.

size_t rs_catalytic_get_size(double theta, double epsilon, int64_t variant, int64_t node,
                             double uniform_sample);

// Fills a memref, unpacked as in `rs_decomposition_get_gates`, with indices into `GATES`.
void rs_catalytic_get_gates(size_t *data_allocated, size_t *data_aligned, size_t offset,
                            size_t size0, size_t stride0, double theta, double epsilon,
                            int64_t variant, int64_t node, double uniform_sample);

// The argument of a GlobalPhase gate (GlobalPhase(x) = e^{-i x}) applied with the step.
double rs_catalytic_get_phase(double theta, double epsilon, int64_t variant, bool ppr_basis,
                              int64_t node, double uniform_sample);

// 1 if the step measures the scratch, 0 otherwise.
int64_t rs_catalytic_measures(double theta, double epsilon, int64_t variant, int64_t node,
                              double uniform_sample);

int64_t rs_catalytic_next(double theta, double epsilon, int64_t variant, int64_t node,
                          double uniform_sample, bool outcome);

} // extern "C"

} // namespace RSDecomp::Catalytic
