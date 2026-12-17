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

#include <array>
#include <complex>
#include <cstdint>
#include <vector>

/**
 * Catalyst states and catalytic gadgets of arXiv:2612.13839.
 *
 * A catalyst |c> is a real eigenstate of a short Clifford+T circuit U on the catalyst qubit, and
 * Y|c> is the other eigenstate. The gadget Z_q CY(q, c) U CY(q, c) applies a phase gate
 * P(angle) = diag(1, e^{i angle}) to q up to a global phase and returns the catalyst exactly:
 *
 * - Gamma_3 with U = T H T applies P(pi/3) with 2 T gates,
 * - B+ with U = T H T^3 H T and B- with U = T H T H T apply P(Phi_+-),
 *   Phi_+- = arccos((2 +- sqrt(2)) / 4), with 3 T gates. The k-th power fuses to
 *   Z_q^k CY U^k CY with U^k = T H T^b (H S H T^b)^{k-1} H T, which has |k| + 2 T gates.
 */
namespace RSDecomp::Catalytic {

using Complex = std::complex<double>;

// Qubits of a protocol: the target, a scratch qubit, and the catalysts.
enum class Role : uint8_t { Data, Scratch, Gamma, BPlus, BMinus };

enum class GateName : uint8_t { H, S, Sdg, T, Tdg, X, Z, CY };

struct Gate {
    GateName name;
    Role q0;
    Role q1; // target of a CY, equal to q0 otherwise
    bool operator==(const Gate &) const = default;
};

/**
 * The gates of protocols. A gate's index in this table is its case in the scf.index_switch that
 * the gridsynth pass builds (catalyticGates in mlir/lib/Quantum/Transforms/GridsynthPatterns.cpp).
 * Protocols with Gamma_3 only use the first 18 gates.
 */
inline constexpr std::array<Gate, 32> GATES = [] {
    using enum GateName;
    using R = Role;
    return std::array<Gate, 32>{{
        {T, R::Data, R::Data},         {Tdg, R::Data, R::Data},       {S, R::Data, R::Data},
        {Sdg, R::Data, R::Data},       {Z, R::Data, R::Data},         {H, R::Scratch, R::Scratch},
        {S, R::Scratch, R::Scratch},   {Sdg, R::Scratch, R::Scratch}, {T, R::Scratch, R::Scratch},
        {Tdg, R::Scratch, R::Scratch}, {X, R::Scratch, R::Scratch},   {Z, R::Scratch, R::Scratch},
        {CY, R::Data, R::Scratch},     {CY, R::Data, R::Gamma},       {CY, R::Scratch, R::Gamma},
        {H, R::Gamma, R::Gamma},       {T, R::Gamma, R::Gamma},       {Tdg, R::Gamma, R::Gamma},
        {CY, R::Data, R::BPlus},       {CY, R::Data, R::BMinus},      {CY, R::Scratch, R::BPlus},
        {CY, R::Scratch, R::BMinus},   {H, R::BPlus, R::BPlus},       {S, R::BPlus, R::BPlus},
        {Sdg, R::BPlus, R::BPlus},     {T, R::BPlus, R::BPlus},       {Tdg, R::BPlus, R::BPlus},
        {H, R::BMinus, R::BMinus},     {S, R::BMinus, R::BMinus},     {Sdg, R::BMinus, R::BMinus},
        {T, R::BMinus, R::BMinus},     {Tdg, R::BMinus, R::BMinus},
    }};
}();

size_t gate_index(const Gate &gate);

/**
 * @brief Argument of the GlobalPhase gate (GlobalPhase(x) = e^{-i x}) that restores a gate from
 * its PPR form.
 */
double ppr_phase_correction(GateName name);

/**
 * @brief A phase letter P(a pi/12 + kp Phi_+ + km Phi_-) and its fused T cost.
 */
struct Letter {
    int a;
    int kp;
    int km;
};

double letter_angle(const Letter &letter);
int letter_cost(const Letter &letter);

/**
 * @brief Append the gates applying P(letter angle) to `q`, up to a global phase, conjugated into a
 * rotation about X (axis 0), Y (1) or Z (2).
 */
void append_letter(const Letter &letter, Role q, std::vector<Gate> &gates, int axis = 2);

/**
 * @brief Real amplitudes (c0, c1) of a catalyst state, c0 |0> + c1 |1>.
 */
std::array<double, 2> catalyst_state(Role catalyst);

/**
 * @brief Amplitudes <data_bit, outcome, catalysts| gates |data_bit, 0, catalysts> for outcomes 0
 * and 1 of the scratch, with ideal catalysts. Their squared norms sum to one iff the catalysts are
 * returned.
 */
std::array<Complex, 2> simulate(const std::vector<Gate> &gates, int data_bit);

/**
 * @brief Amplitudes (l0, l1) with letter gates |b>_q |catalysts> = l_b |b>_q |catalysts>.
 */
std::array<Complex, 2> letter_action(const Letter &letter);

} // namespace RSDecomp::Catalytic
