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

#include "CatalyticIndex.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <memory>
#include <mutex>
#include <unordered_map>

namespace RSDecomp::Catalytic {

namespace {

constexpr double QUARTER = M_PI / 2;
constexpr double TWO_PI = 2 * M_PI;
constexpr double MAX_FAILURE = 0.25;
// Kernels are searched separately per failure class, so low-failure kernels are not crowded out.
constexpr std::array<double, 3> FAILURE_CLASSES = {0.01, 0.04, 0.1};
// Kernels of equal cost whose success angles agree to this precision count as equal.
constexpr double COMPACTION_BUCKET = 1e-13;

double mod(double x, double m) { return x - m * std::floor(x / m); }

using Quat = std::array<double, 4>; // w - i (x X + y Y + z Z)

Quat qmul(const Quat &a, const Quat &b) {
    return {a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
            a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
            a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
            a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]};
}

int failure_class(const KernelRecord &r) {
    return std::upper_bound(FAILURE_CLASSES.begin(), FAILURE_CLASSES.end(), r.q) -
           FAILURE_CLASSES.begin();
}

} // namespace

const std::vector<GateName> &terminal_gates(int terminal) {
    using enum GateName;
    static const std::array<std::vector<GateName>, 6> gates = {
        std::vector<GateName>{}, {X}, {H}, {H, Z}, {H, S}, {H, Z, S}};
    return gates[terminal];
}

KernelIndex::KernelIndex(Variant variant, int max_cost) {
    if (variant == Variant::SingleCatalyst) {
        for (int a = 1; a < 6; a++) {
            letters.push_back({a, 0, 0});
        }
    } else {
        for (int a = 0; a < 6; a++) {
            for (int kp = 2 - max_cost; kp <= max_cost - 2; kp++) {
                for (int km = 2 - max_cost; km <= max_cost - 2; km++) {
                    if ((a || kp || km) && letter_cost({a, kp, km}) <= max_cost) {
                        letters.push_back({a, kp, km});
                    }
                }
            }
        }
    }
    const size_t n_letters = letters.size();
    std::vector<int> costs;
    std::vector<double> half_cos, half_sin;
    for (const Letter &l : letters) {
        costs.push_back(letter_cost(l));
        half_cos.push_back(std::cos(letter_angle(l) / 2));
        half_sin.push_back(std::sin(letter_angle(l) / 2));
    }

    // First columns of C_s / sqrt(det C_s) for the terminal Cliffords.
    const double r = 1 / std::sqrt(2.0);
    const Complex i(0, 1), w = std::polar(r, M_PI / 4), wc = std::conj(w);
    const std::array<std::array<Complex, 2>, 6> cols = {
        {{1, 0}, {0, -i}, {-i * r, -i * r}, {r, -r}, {w, i * w}, {wc, -i * wc}}};

    // Depth-first enumeration of the words on alternating axes, keeping per cost and success angle
    // the kernel with the lowest failure probability. A word gets a trie node, with its prefixes,
    // only when it produces a kept kernel.
    word_parent = {0};
    word_symbol = {0};
    std::vector<std::pair<uint16_t, uint32_t>> path; // (symbol, trie node or 0)
    std::unordered_map<uint64_t, uint32_t> slot_of;

    auto materialize = [&]() {
        uint32_t parent = 0;
        for (auto &[symbol, node] : path) {
            if (node == 0) {
                node = static_cast<uint32_t>(word_parent.size());
                word_parent.push_back(parent);
                word_symbol.push_back(symbol);
            }
            parent = node;
        }
        return parent;
    };

    auto visit = [&](auto &&self, const Quat &q, int last_axis, int cost) -> void {
        const Complex u0(q[0], -q[3]), v0(q[2], -q[1]);
        for (uint8_t s = 0; s < 6; s++) {
            const Complex u = u0 * cols[s][0] - std::conj(v0) * cols[s][1];
            const Complex v = v0 * cols[s][0] + std::conj(u0) * cols[s][1];
            KernelRecord rec{mod(-2 * std::arg(u), TWO_PI), 0, std::norm(v), 0, s,
                             static_cast<uint8_t>(cost)};
            if (rec.q > MAX_FAILURE) {
                continue;
            }
            const uint64_t key = (static_cast<uint64_t>(cost) << 48) |
                                 std::llround(mod(rec.success, QUARTER) / COMPACTION_BUCKET);
            auto [it, inserted] = slot_of.try_emplace(key, records.size());
            if (!inserted && records[it->second].q <= rec.q) {
                continue;
            }
            rec.failure_diff = mod(-2 * std::arg(v) - rec.success, TWO_PI);
            rec.word = materialize();
            if (inserted) {
                records.push_back(rec);
            } else {
                records[it->second] = rec;
            }
        }
        for (size_t li = 0; li < n_letters; li++) {
            const int c = cost + costs[li];
            if (c > max_cost) {
                continue;
            }
            for (int axis = 0; axis < 3; axis++) {
                if (axis != last_axis) {
                    Quat rot = {half_cos[li], 0, 0, 0};
                    rot[axis + 1] = half_sin[li];
                    path.push_back({static_cast<uint16_t>(axis * n_letters + li), 0});
                    self(self, qmul(rot, q), axis, c);
                    path.pop_back();
                }
            }
        }
    };
    visit(visit, Quat{1, 0, 0, 0}, -1, 0);

    // Drop the trie nodes of replaced kernels. Parents precede their children.
    std::vector<uint32_t> remap(word_parent.size(), 0);
    std::vector<bool> used(word_parent.size(), false);
    used[0] = true;
    for (const KernelRecord &rec : records) {
        for (uint32_t node = rec.word; !used[node]; node = word_parent[node]) {
            used[node] = true;
        }
    }
    std::vector<uint32_t> parents = {0};
    std::vector<uint16_t> symbols = {0};
    for (uint32_t node = 1; node < word_parent.size(); node++) {
        if (used[node]) {
            remap[node] = static_cast<uint32_t>(parents.size());
            parents.push_back(remap[word_parent[node]]);
            symbols.push_back(word_symbol[node]);
        }
    }
    word_parent = std::move(parents);
    word_symbol = std::move(symbols);

    std::sort(records.begin(), records.end(), [](const KernelRecord &a, const KernelRecord &b) {
        return std::make_tuple(a.cost, failure_class(a), mod(a.success, QUARTER)) <
               std::make_tuple(b.cost, failure_class(b), mod(b.success, QUARTER));
    });
    for (size_t k = 0; k < records.size(); k++) {
        records[k].word = remap[records[k].word];
        keys.push_back(mod(records[k].success, QUARTER));
        if (k == 0 || records[k].cost != records[k - 1].cost ||
            failure_class(records[k]) != failure_class(records[k - 1])) {
            levels.push_back({k, k});
        }
        levels.back().second = k + 1;
    }
}

std::vector<std::pair<int, Letter>> KernelIndex::syllables(uint32_t word) const {
    std::vector<std::pair<int, Letter>> out;
    for (; word != 0; word = word_parent[word]) {
        out.emplace_back(word_symbol[word] / letters.size(),
                         letters[word_symbol[word] % letters.size()]);
    }
    std::reverse(out.begin(), out.end());
    return out;
}

void KernelIndex::neighbors(double target, int per_side, std::vector<uint32_t> &out) const {
    const double t = mod(target, QUARTER);
    for (const auto &[begin, end] : levels) {
        const size_t n = end - begin;
        const size_t k =
            std::lower_bound(keys.begin() + begin, keys.begin() + end, t) - (keys.begin() + begin);
        for (size_t j = 0; j < std::min<size_t>(per_side, n); j++) {
            out.push_back(static_cast<uint32_t>(begin + (k + n - 1 - j) % n));
            out.push_back(static_cast<uint32_t>(begin + (k + j) % n));
        }
    }
}

const KernelIndex &get_index(Variant variant, int max_cost) {
    static std::mutex mutex;
    static std::map<std::pair<Variant, int>, std::unique_ptr<KernelIndex>> indexes;
    std::lock_guard<std::mutex> lock(mutex);
    auto &index = indexes[{variant, max_cost}];
    if (!index) {
        index = std::make_unique<KernelIndex>(variant, max_cost);
    }
    return *index;
}

} // namespace RSDecomp::Catalytic
