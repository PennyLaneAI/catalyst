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

#include "CatalyticLibrary.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <map>
#include <mutex>
#include <tuple>

#include "Exception.hpp"

namespace RSDecomp::Catalytic {

namespace {

using enum GateName;

void add(GateName name, Role q, std::vector<Gate> &gates) { gates.push_back({name, q, q}); }

// T^power with at most one T gate.
void t_power(int power, Role q, std::vector<Gate> &gates) {
    power = ((power % 8) + 8) % 8;
    if (power % 2) {
        add(T, q, gates);
    }
    for (int i = 0; i < power / 2; i++) {
        add(S, q, gates);
    }
}

std::vector<Gate> dagger(std::vector<Gate> gates) {
    std::reverse(gates.begin(), gates.end());
    for (Gate &g : gates) {
        g.name = g.name == T     ? Tdg
                 : g.name == Tdg ? T
                 : g.name == S   ? Sdg
                 : g.name == Sdg ? S
                                 : g.name;
    }
    return gates;
}

// Z_q^k CY(q, c) U^k CY(q, c) for the catalyst c, with U = T H T for Gamma_3 (|k| <= 1) and
// U^k = T H T^b (H S H T^b)^(k-1) H T for B+ (b = 3) and B- (b = 1).
void gadget(Role c, int k, Role q, std::vector<Gate> &gates) {
    if (k == 0) {
        return;
    }
    std::vector<Gate> core;
    if (c == Role::Gamma) {
        core = {{T, c, c}, {H, c, c}, {T, c, c}};
    } else {
        const int b = c == Role::BPlus ? 3 : 1;
        add(T, c, core);
        add(H, c, core);
        t_power(b, c, core);
        for (int i = 1; i < std::abs(k); i++) {
            add(H, c, core);
            add(S, c, core);
            add(H, c, core);
            t_power(b, c, core);
        }
        add(H, c, core);
        add(T, c, core);
    }
    if (k < 0) {
        core = dagger(core);
    }
    gates.push_back({CY, q, c});
    gates.insert(gates.end(), core.begin(), core.end());
    gates.push_back({CY, q, c});
    if (std::abs(k) % 2) {
        add(Z, q, gates);
    }
}

constexpr std::array<int, 6> PI12_COST = {0, 3, 2, 1, 2, 3};

} // namespace

size_t gate_index(const Gate &gate) {
    const auto it = std::find(GATES.begin(), GATES.end(), gate);
    RT_FAIL_IF(it == GATES.end(), "Gate not supported by catalytic protocols.");
    return it - GATES.begin();
}

double ppr_phase_correction(GateName name) {
    // T = e^{i pi/8} Z8, S = e^{i pi/4} Z4, H = i Z4 X4 Z4, X = i X2, Z = i Z2, and CY is
    // e^{-i pi/4} times its PPRs.
    switch (name) {
    case T:
        return -M_PI / 8;
    case Tdg:
        return M_PI / 8;
    case S:
        return -M_PI / 4;
    case Sdg:
    case CY:
        return M_PI / 4;
    default:
        return -M_PI / 2;
    }
}

double letter_angle(const Letter &l) {
    return l.a * M_PI / 12 + l.kp * std::acos((2 + std::sqrt(2.0)) / 4) +
           l.km * std::acos((2 - std::sqrt(2.0)) / 4);
}

int letter_cost(const Letter &l) {
    int cost = PI12_COST[((l.a % 6) + 6) % 6];
    for (int k : {l.kp, l.km}) {
        cost += k ? std::abs(k) + 2 : 0;
    }
    return cost;
}

void append_letter(const Letter &l, Role q, std::vector<Gate> &gates, int axis) {
    // Conjugation by B with B Z B^dagger = X (B = H) or Y (B = S H).
    if (axis == 0) {
        add(H, q, gates);
    } else if (axis == 1) {
        add(Sdg, q, gates);
        add(H, q, gates);
    }
    // P(a pi/12) with r = a mod 6 is I, A Tdg, S A^dagger, T, A or S T A^dagger, times
    // S^(a div 6), with the Gamma_3 gadget A = P(pi/3). All gates are diagonal on q.
    const int r = ((l.a % 6) + 6) % 6;
    if (r == 2 || r == 5) {
        add(S, q, gates);
    }
    if (r == 3 || r == 5) {
        add(T, q, gates);
    }
    if (r == 1) {
        add(Tdg, q, gates);
    }
    gadget(Role::Gamma, r == 1 || r == 4 ? 1 : (r == 2 || r == 5 ? -1 : 0), q, gates);
    for (int i = 0; i < (((l.a - r) / 6) % 4 + 4) % 4; i++) {
        add(S, q, gates);
    }
    gadget(Role::BPlus, l.kp, q, gates);
    gadget(Role::BMinus, l.km, q, gates);
    if (axis == 0) {
        add(H, q, gates);
    } else if (axis == 1) {
        add(H, q, gates);
        add(S, q, gates);
    }
}

std::array<double, 2> catalyst_state(Role catalyst) {
    if (catalyst == Role::Gamma) {
        const double s3 = std::sqrt(3.0);
        return {std::sqrt((s3 + 1) / (2 * s3)), std::sqrt((s3 - 1) / (2 * s3))};
    }
    const double r = std::sqrt(7 + (catalyst == Role::BPlus ? 4 : -4) * std::sqrt(2.0));
    return {std::sqrt((r - 1) / (2 * r)), -std::sqrt((r + 1) / (2 * r))};
}

std::array<Complex, 2> simulate(const std::vector<Gate> &gates, int data_bit) {
    // State of (data, scratch, Gamma_3, B+, B-), the data most significant.
    constexpr int n = 5;
    const auto g = catalyst_state(Role::Gamma);
    const auto p = catalyst_state(Role::BPlus);
    const auto m = catalyst_state(Role::BMinus);
    auto catalysts = [&](int bits) {
        return g[(bits >> 2) & 1] * p[(bits >> 1) & 1] * m[bits & 1];
    };
    std::array<Complex, 1 << n> psi{};
    for (int c = 0; c < 8; c++) {
        psi[(data_bit << 4) | c] = catalysts(c);
    }
    const double r = 1 / std::sqrt(2.0);
    const Complex i(0, 1);
    for (const Gate &gate : gates) {
        const int t = n - 1 - static_cast<int>(gate.q1);
        if (gate.name == CY) {
            const int c = n - 1 - static_cast<int>(gate.q0);
            std::array<Complex, 1 << n> out = psi;
            for (int b = 0; b < (1 << n); b++) {
                if ((b >> c) & 1) {
                    // Y|0> = i|1>, Y|1> = -i|0>
                    out[b ^ (1 << t)] = ((b >> t) & 1 ? -i : i) * psi[b];
                }
            }
            psi = out;
            continue;
        }
        std::array<Complex, 4> u;
        if (gate.name == H) {
            u = {r, r, r, -r};
        } else if (gate.name == X) {
            u = {0, 1, 1, 0};
        } else {
            const double angle = gate.name == S     ? M_PI / 2
                                 : gate.name == Sdg ? -M_PI / 2
                                 : gate.name == T   ? M_PI / 4
                                 : gate.name == Tdg ? -M_PI / 4
                                                    : M_PI;
            u = {1, 0, 0, std::polar(1.0, angle)};
        }
        for (int b = 0; b < (1 << n); b++) {
            if (!((b >> t) & 1)) {
                const Complex a0 = psi[b], a1 = psi[b | (1 << t)];
                psi[b] = u[0] * a0 + u[1] * a1;
                psi[b | (1 << t)] = u[2] * a0 + u[3] * a1;
            }
        }
    }
    std::array<Complex, 2> amp{};
    for (int o = 0; o < 2; o++) {
        for (int c = 0; c < 8; c++) {
            amp[o] += catalysts(c) * psi[(data_bit << 4) | (o << 3) | c];
        }
    }
    return amp;
}

std::array<Complex, 2> letter_action(const Letter &letter) {
    static std::mutex mutex;
    static std::map<std::tuple<int, int, int>, std::array<Complex, 2>> cache;
    const auto key = std::make_tuple(letter.a, letter.kp, letter.km);
    std::lock_guard<std::mutex> lock(mutex);
    if (auto it = cache.find(key); it != cache.end()) {
        return it->second;
    }
    std::vector<Gate> gates;
    append_letter(letter, Role::Data, gates);
    return cache[key] = {simulate(gates, 0)[0], simulate(gates, 1)[0]};
}

} // namespace RSDecomp::Catalytic
