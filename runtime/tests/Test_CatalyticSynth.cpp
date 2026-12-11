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

#include <cmath>
#include <random>
#include <vector>

#include "catch2/catch_test_macros.hpp"
#include "catch2/generators/catch_generators.hpp"
#include "catch2/matchers/catch_matchers_floating_point.hpp"

#include "CatalyticSynth.hpp"

using namespace Catch::Matchers;
using namespace RSDecomp::Catalytic;

namespace {

double wrap(double x) { return x - 2 * M_PI * std::floor((x + M_PI) / (2 * M_PI)); }

size_t count_t(const std::vector<Gate> &gates) {
    size_t count = 0;
    for (const Gate &g : gates) {
        count += g.name == GateName::T || g.name == GateName::Tdg;
    }
    return count;
}

// Simulates every step: the catalysts are returned, the channel error is at most eps, and the
// averaged amplitude has the right global phase. The coherence c = E[K00 conj(K11)] of the
// channel gives its full diamond-norm error |c - e^{-i theta}|.
void check_protocol(double theta, double eps, Variant variant) {
    const Protocol protocol = compile_protocol(theta, eps, variant);
    Complex coherence = 0, amplitude = 0;
    double expected_t = 0;
    auto walk = [&](auto &&self, int64_t node, double weight, Complex coh, Complex amp,
                    double phase, double t) -> void {
        if (node < 0) {
            coherence += weight * coh;
            amplitude += weight * amp * std::polar(1.0, phase) / std::abs(amp);
            expected_t += weight * t;
            return;
        }
        double previous = 0;
        for (const auto &[cumulative, step] : protocol.nodes[node]) {
            const double w = cumulative - previous;
            previous = cumulative;
            const auto a0 = simulate(step.gates, 0);
            const auto a1 = simulate(step.gates, 1);
            CHECK_THAT(std::norm(a0[0]) + std::norm(a0[1]), WithinAbs(1.0, 1e-12));
            CHECK_THAT(std::norm(a1[0]) + std::norm(a1[1]), WithinAbs(1.0, 1e-12));
            for (int o = 0; o < (step.measure ? 2 : 1); o++) {
                const double p = std::norm(a0[o]);
                if (p > 1e-15) {
                    self(self, step.next[o], weight * w * p, coh * a0[o] * std::conj(a1[o]) / p,
                         amp * a0[o], phase + step.phase, t + count_t(step.gates));
                }
            }
        }
    };
    walk(walk, 0, 1.0, Complex(1.0), Complex(1.0), 0.0, 0.0);
    const double error = std::abs(coherence - std::polar(1.0, -theta));
    CHECK(error <= eps);
    CHECK_THAT(error, WithinAbs(protocol.error, 1e-12 + 1e-6 * eps));
    CHECK_THAT(expected_t, WithinAbs(protocol.expected_t, 1e-9));
    CHECK(std::abs(amplitude - std::polar(1.0, -theta / 2)) < 2 * eps);
}

} // namespace

TEST_CASE("Catalytic letters apply exact phases and return the catalysts", "[Catalytic]") {
    for (int a = 0; a < 12; a++) {
        for (int k : {-3, -1, 0, 2, 4}) {
            for (const Letter &letter : {Letter{a, k, 0}, Letter{a, 0, k}, Letter{a, k, -k}}) {
                const auto [l0, l1] = letter_action(letter);
                // A unit overlap with the ideal catalysts means that they are returned exactly.
                CHECK_THAT(std::abs(l0), WithinAbs(1.0, 1e-12));
                CHECK_THAT(std::abs(l1), WithinAbs(1.0, 1e-12));
                CHECK_THAT(wrap(std::arg(l1 / l0) - letter_angle(letter)), WithinAbs(0.0, 1e-12));
                std::vector<Gate> gates;
                append_letter(letter, Role::Data, gates);
                CHECK(count_t(gates) == static_cast<size_t>(letter_cost(letter)));
            }
        }
    }
    CHECK(letter_cost({4, 0, 0}) == 2);
    CHECK(letter_cost({0, 3, 0}) == 5);
}

TEST_CASE("Kernel records match their gates", "[Catalytic]") {
    const KernelIndex index(Variant::Catalysts, 5);
    std::mt19937 rng(7);
    std::uniform_int_distribution<size_t> pick(0, index.records.size() - 1);
    for (int trial = 0; trial < 50; trial++) {
        const KernelRecord &r = index.records[pick(rng)];
        std::vector<Gate> gates = {{GateName::CY, Role::Data, Role::Scratch}};
        for (GateName g : terminal_gates(r.terminal)) {
            gates.push_back({g, Role::Scratch, Role::Scratch});
        }
        for (const auto &[axis, letter] : index.syllables(r.word)) {
            append_letter(letter, Role::Scratch, gates, axis);
        }
        gates.push_back({GateName::CY, Role::Data, Role::Scratch});
        CHECK(count_t(gates) == r.cost);
        const auto a0 = simulate(gates, 0);
        const auto a1 = simulate(gates, 1);
        CHECK_THAT(std::norm(a0[1]), WithinAbs(r.q, 1e-12));
        CHECK_THAT(wrap(-std::arg(a0[0] * std::conj(a1[0])) - r.success), WithinAbs(0.0, 1e-12));
        if (r.q > 1e-12) {
            const double failure = -std::arg(a0[1] * std::conj(a1[1]));
            CHECK_THAT(wrap(failure - r.success - r.failure_diff), WithinAbs(0.0, 1e-9));
        }
    }
}

TEST_CASE("Catalytic protocols meet their tolerance", "[Catalytic]") {
    const auto variant = GENERATE(Variant::SingleCatalyst, Variant::Catalysts);
    const double eps = GENERATE(1e-2, 1e-4, 1e-7, 1e-10, 2e-12);
    std::mt19937 rng(static_cast<unsigned>(-std::log10(eps)) + static_cast<unsigned>(variant));
    std::uniform_real_distribution<double> angle(-4 * M_PI, 4 * M_PI);
    for (int trial = 0; trial < 3; trial++) {
        check_protocol(angle(rng), eps, variant);
    }
    check_protocol(M_PI / 3, eps, variant); // exact with Gamma_3
}

TEST_CASE("Catalytic protocols are cheap", "[Catalytic]") {
    // Mean expected T counts at full diamond-norm error 1e-6 are about 6.9 with Gamma_3 and 6.5
    // with all three catalysts (arXiv:2612.13839 fits: 6.6 and 6.1).
    std::mt19937 rng(11);
    std::uniform_real_distribution<double> angle(0, 2 * M_PI);
    for (auto [variant, bound] :
         {std::pair{Variant::SingleCatalyst, 7.5}, std::pair{Variant::Catalysts, 7.2}}) {
        double total = 0;
        for (int trial = 0; trial < 8; trial++) {
            total += compile_protocol(angle(rng), 1e-6, variant).expected_t;
        }
        CHECK(total / 8 < bound);
    }
    REQUIRE_THROWS(compile_protocol(0.1, 1e-12, Variant::Catalysts));
}

TEST_CASE("Catalytic C interface", "[Catalytic]") {
    const double theta = 1.2345, epsilon = 1e-5;
    std::mt19937 rng(3);
    std::uniform_real_distribution<double> uniform(0, 1);
    for (int64_t variant : {1, 3}) {
        int64_t node = 0;
        for (int steps = 0; node >= 0 && steps < 1000; steps++) {
            const double sample = uniform(rng);
            const size_t size = rs_catalytic_get_size(theta, epsilon, variant, node, sample);
            std::vector<size_t> gates(size);
            rs_catalytic_get_gates(gates.data(), gates.data(), 0, size, 1, theta, epsilon, variant,
                                   node, sample);
            for (size_t g : gates) {
                CHECK(g < (variant == 1 ? 18 : GATES.size()));
            }
            CHECK(
                std::isfinite(rs_catalytic_get_phase(theta, epsilon, variant, true, node, sample)));
            const bool measures = rs_catalytic_measures(theta, epsilon, variant, node, sample) != 0;
            node = rs_catalytic_next(theta, epsilon, variant, node, sample,
                                     measures && uniform(rng) < 0.5);
        }
        CHECK(node == -1);
    }
}
