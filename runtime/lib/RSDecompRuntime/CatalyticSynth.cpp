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

#include "CatalyticSynth.hpp"

#include <algorithm>
#include <cmath>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <tuple>

#include "DataView.hpp"
#include "Exception.hpp"
#include "RSUtils.hpp"

namespace RSDecomp::Catalytic {

namespace {

constexpr double TWO_PI = 2 * M_PI;
constexpr double QUARTER = M_PI / 2;
// Indexes with larger caps reach this full diamond-norm error with single kernels; below it the
// gridsynth pass uses the mixed fallback method instead.
constexpr double MIN_DIAMOND_EPS = 2e-12;
// Below this full diamond-norm error, the indexes with larger caps are used.
constexpr double FINE_INDEX_EPS = 1e-10;
// The error disk is replaced by an inscribed polygon, of which the LP uses this share.
constexpr int POLYGON = 32;
constexpr double MARGIN = 0.98;

// Search settings, tuned empirically.
constexpr int LEAF_COST = 8; // exact data rotations offered as leaves
constexpr int LEAVES_PER_SIDE = 4;
constexpr int PER_SIDE = 3; // kernels per index level and side of the target
// Child tolerances are these shares of eps / q, at least MIN_GROWTH times eps.
constexpr std::array<double, 4> CHILD_SHARES = {1.0, 0.5, 0.25, 0.125};
constexpr double MIN_GROWTH = 2.0;
constexpr int MAX_DEPTH = 16;
constexpr int KEEP = 128; // columns kept per side of the target before the LP
constexpr int MAX_ROUNDS = 2;
// Deep nodes are rarely reached and hardly change the expected T count, but dominate the size of
// the protocol: a node reached with probability r minimizes E[T] + SIZE_PENALTY / r * steps.
constexpr double SIZE_PENALTY = 1e-3;
constexpr double MAX_STEP_PENALTY = 10.0;

double mod2pi(double x) { return x - TWO_PI * std::floor(x / TWO_PI); }

double wrap(double x) { return mod2pi(x + M_PI) - M_PI; }

// The representative of x modulo 2 pi closest to ref.
double rep(double x, double ref) { return ref + wrap(x - ref); }

struct Leaf {
    double angle;
    int cost;
    Letter letter;
};

// The exact data rotations of a variant with cost up to LEAF_COST, sorted by angle in [0, 2 pi).
const std::vector<Leaf> &leaf_table(Variant variant) {
    static std::mutex mutex;
    static std::map<Variant, std::vector<Leaf>> tables;
    std::lock_guard<std::mutex> lock(mutex);
    std::vector<Leaf> &table = tables[variant];
    if (table.empty()) {
        const int span = variant == Variant::SingleCatalyst ? 0 : LEAF_COST - 2;
        for (int a = 0; a < 24; a++) {
            for (int kp = -span; kp <= span; kp++) {
                for (int km = -span; km <= span; km++) {
                    const Letter l{a, kp, km};
                    if (letter_cost(l) <= LEAF_COST) {
                        table.push_back({mod2pi(letter_angle(l)), letter_cost(l), l});
                    }
                }
            }
        }
        std::sort(table.begin(), table.end(),
                  [](const Leaf &x, const Leaf &y) { return x.angle < y.angle; });
    }
    return table;
}

/**
 * @brief Dense two-phase simplex: minimize c.x subject to A x <= b (b >= 0), sum(x) = 1, x >= 0.
 */
std::optional<std::vector<double>> simplex(const std::vector<double> &c,
                                           const std::vector<std::vector<double>> &a,
                                           const std::vector<double> &b) {
    const size_t n = c.size(), m = b.size(), art = n + m, rhs = n + m + 1, width = n + m + 2;
    // Rows: A x + slack = b, sum(x) + artificial = 1, the costs, and the phase-1 cost (the
    // artificial), the last two in reduced form.
    std::vector<std::vector<double>> t(m + 3, std::vector<double>(width, 0.0));
    std::vector<size_t> basis(m + 1);
    for (size_t i = 0; i < m; i++) {
        std::copy(a[i].begin(), a[i].end(), t[i].begin());
        t[i][n + i] = 1;
        t[i][rhs] = b[i];
        basis[i] = n + i;
    }
    std::fill(t[m].begin(), t[m].begin() + n, 1.0);
    t[m][art] = t[m][rhs] = 1;
    basis[m] = art;
    std::copy(c.begin(), c.end(), t[m + 1].begin());
    for (size_t j = 0; j < width; j++) {
        t[m + 2][j] = j == art ? 0.0 : -t[m][j];
    }

    auto pivot = [&](size_t row, size_t col) {
        const double p = t[row][col];
        for (double &v : t[row]) {
            v /= p;
        }
        for (size_t i = 0; i < m + 3; i++) {
            const double f = t[i][col];
            if (i != row && f != 0) {
                for (size_t j = 0; j < width; j++) {
                    t[i][j] -= f * t[row][j];
                }
            }
        }
        basis[row] = col;
    };
    // Dantzig's rule, and Bland's rule after many iterations against cycling.
    auto run = [&](size_t obj) {
        for (size_t it = 0; it < 50 * width; it++) {
            size_t enter = width;
            for (size_t j = 0; j < art; j++) {
                if (t[obj][j] < -1e-12 &&
                    (enter == width || (it < 5 * width && t[obj][j] < t[obj][enter]))) {
                    enter = j;
                }
            }
            if (enter == width) {
                return true;
            }
            size_t leave = m + 1;
            for (size_t i = 0; i <= m; i++) {
                if (t[i][enter] > 1e-12) {
                    const double r = t[i][rhs] / t[i][enter];
                    const double best = leave > m ? 0 : t[leave][rhs] / t[leave][enter];
                    if (leave > m || r < best - 1e-15 ||
                        (r <= best + 1e-15 && basis[i] < basis[leave])) {
                        leave = i;
                    }
                }
            }
            if (leave > m) {
                return false;
            }
            pivot(leave, enter);
        }
        return false;
    };

    if (!run(m + 2) || t[m + 2][rhs] < -1e-9) {
        return std::nullopt;
    }
    for (size_t i = 0; i <= m; i++) {
        // Pivot a degenerate artificial out of the basis.
        for (size_t j = 0; basis[i] == art && j < art; j++) {
            if (std::abs(t[i][j]) > 1e-12) {
                pivot(i, j);
            }
        }
    }
    if (!run(m + 1)) {
        return std::nullopt;
    }
    std::vector<double> x(n, 0.0);
    for (size_t i = 0; i <= m; i++) {
        if (basis[i] < n) {
            x[basis[i]] = std::max(0.0, t[i][rhs]);
        }
    }
    return x;
}

struct Kernel {
    const KernelIndex *index;
    uint32_t record;
    int spower;
    int offset; // exact data rotation RZ(offset pi/12) deferred until success
    double q;
    double cost;    // T gates, the offset's only on success
    double success; // RZ angle applied on success, near the target
    double failure; // RZ angle applied on failure
};

// A leaf (exact data rotation) or a kernel with an optional failure correction.
struct Column {
    double cost;
    Complex coh;
    double radius = 0; // worst-case error of a correction while it is estimated
    double size = 1;   // steps (estimated while the correction is pending)
    std::optional<Leaf> leaf;
    Kernel kernel{};
    double child_target = 0;
    double child_tol = 0; // tolerance of a pending correction, 0 if none is pending
    double child_reach = 0;
    int child = -1; // compiled correction
};

struct Plan {
    std::vector<Column> columns;
    std::vector<double> weights;
    Complex coh = 0;
    double cost = 0;
    double size = 0;
};

class Synthesizer {
  public:
    Synthesizer(Variant variant, std::vector<const KernelIndex *> indexes)
        : indexes(std::move(indexes)), leaves(leaf_table(variant)),
          cost_offset(variant == Variant::SingleCatalyst ? -0.7 : -1.0) {}

    std::deque<Plan> plans;

    int compile(double theta, double eps, int depth, double reach) {
        const auto key =
            std::make_tuple(std::llround(mod2pi(theta) * 1e13), std::llround(std::log(eps) * 1e6),
                            std::llround(std::log2(reach)));
        if (auto it = memo.find(key); it != memo.end()) {
            return it->second;
        }
        std::vector<Column> cols = leaf_columns(theta);
        if (eps < 2) {
            kernel_columns(theta, eps, depth, reach, cols);
            cols = prefilter(std::move(cols), theta, eps, reach);
        }
        std::vector<double> y;
        for (int round = 0;; round++) {
            auto sol = solve(cols, theta, eps, reach);
            RT_FAIL_IF(!sol, "Catalytic gridsynth found no protocol for the requested epsilon.");
            y = std::move(*sol);
            std::vector<size_t> todo;
            for (size_t i = 0; i < cols.size(); i++) {
                if (y[i] > 1e-12 && cols[i].child_tol > 0) {
                    todo.push_back(i);
                }
            }
            if (todo.empty()) {
                break;
            }
            if (round >= MAX_ROUNDS) {
                // Out of budget: drop the remaining estimates, unless nothing exact is feasible.
                std::vector<Column> exact;
                std::copy_if(cols.begin(), cols.end(), std::back_inserter(exact),
                             [](const Column &col) { return col.child_tol == 0; });
                if (solve(exact, theta, eps, reach)) {
                    cols = std::move(exact);
                    continue;
                }
            }
            for (size_t i : todo) {
                resolve(cols[i], depth);
            }
        }
        Plan plan;
        double total = 0;
        for (size_t i = 0; i < cols.size(); i++) {
            total += y[i] > 1e-12 ? y[i] : 0;
        }
        for (size_t i = 0; i < cols.size(); i++) {
            if (y[i] > 1e-12) {
                plan.weights.push_back(y[i] / total);
                plan.coh += plan.weights.back() * cols[i].coh;
                plan.cost += plan.weights.back() * cols[i].cost;
                plan.size += cols[i].size;
                plan.columns.push_back(std::move(cols[i]));
            }
        }
        plans.push_back(std::move(plan));
        return memo[key] = static_cast<int>(plans.size()) - 1;
    }

  private:
    std::vector<const KernelIndex *> indexes;
    const std::vector<Leaf> &leaves;
    double cost_offset;
    std::map<std::tuple<int64_t, int64_t, int64_t>, int> memo;

    // Expected T count of a child protocol, fitted to this compiler.
    double estimate(double eps) const {
        return eps >= 2 ? 0.0 : std::max(0.0, 0.36 * std::log2(1 / eps) + cost_offset);
    }

    static double estimate_size(double eps) {
        return 1 + 2 * std::max(0.0, std::log10(1e-2 / eps));
    }

    std::vector<Column> leaf_columns(double theta) const {
        const auto n = static_cast<int>(leaves.size());
        const auto k =
            static_cast<int>(std::lower_bound(leaves.begin(), leaves.end(), mod2pi(theta),
                                              [](const Leaf &e, double v) { return e.angle < v; }) -
                             leaves.begin());
        std::vector<Column> cols;
        for (int j = -LEAVES_PER_SIDE; j < LEAVES_PER_SIDE; j++) {
            Leaf leaf = leaves[((k + j) % n + n) % n];
            leaf.angle = rep(leaf.angle, theta);
            cols.push_back({static_cast<double>(leaf.cost), std::polar(1.0, -leaf.angle)});
            cols.back().leaf = leaf;
        }
        return cols;
    }

    void kernel_columns(double theta, double eps, int depth, double reach,
                        std::vector<Column> &cols) const {
        std::set<std::tuple<const KernelIndex *, uint32_t, int>> seen;
        std::vector<uint32_t> records;
        for (const KernelIndex *index : indexes) {
            for (int offset = 0; offset < 6; offset++) {
                const double o_angle = offset * M_PI / 12;
                records.clear();
                index->neighbors(theta - o_angle, PER_SIDE, records);
                for (uint32_t id : records) {
                    if (!seen.insert({index, id, offset}).second) {
                        continue;
                    }
                    const KernelRecord &r = index->records[id];
                    const long j = std::lround((theta - o_angle - r.success) / QUARTER);
                    const double phi = r.success + j * QUARTER;
                    const Kernel k{index,
                                   id,
                                   static_cast<int>(((j % 4) + 4) % 4),
                                   offset,
                                   r.q,
                                   r.cost + (1 - r.q) * letter_cost({offset, 0, 0}),
                                   theta + wrap(phi + o_angle - theta),
                                   phi + r.failure_diff};
                    const Complex succ = (1 - k.q) * std::polar(1.0, -k.success);
                    // Without a correction, and with corrections at several tolerances.
                    Column col{k.cost, succ + k.q * std::polar(1.0, -k.failure)};
                    col.kernel = k;
                    col.size = 1 + (offset != 0);
                    cols.push_back(col);
                    for (double share : CHILD_SHARES) {
                        const double tol = k.q > 0 ? share * eps / k.q : 0;
                        if (depth < MAX_DEPTH && tol < 2 && tol >= MIN_GROWTH * eps) {
                            Column est = col;
                            est.cost += k.q * estimate(tol);
                            est.coh = succ + k.q * std::polar(1.0, -theta);
                            est.radius = k.q * tol;
                            est.size += estimate_size(tol);
                            est.child_target = theta - k.failure;
                            est.child_tol = tol;
                            est.child_reach = reach * k.q;
                            cols.push_back(est);
                        }
                    }
                }
            }
        }
    }

    double step_penalty(double reach) const {
        return std::min(SIZE_PENALTY / reach, MAX_STEP_PENALTY);
    }

    // Keep the leaves, and on each side of the target the cheapest and the most accurate columns.
    std::vector<Column> prefilter(std::vector<Column> cols, double theta, double eps,
                                  double reach) const {
        const Complex rot = std::polar(1.0, theta);
        const double lam = step_penalty(reach);
        std::vector<bool> keep(cols.size(), false);
        for (int side = 0; side < 2; side++) {
            std::vector<std::pair<double, size_t>> by_score, by_error;
            for (size_t i = 0; i < cols.size(); i++) {
                const Complex w = cols[i].coh * rot;
                keep[i] = keep[i] || cols[i].leaf.has_value();
                if (cols[i].leaf || (side == 0 ? w.imag() > 0 : w.imag() < 0)) {
                    continue;
                }
                const double mag = std::abs(w - 1.0) + cols[i].radius;
                // A column with error |w| pairs with a partner of error about 2 eps / |w|, which
                // costs about 2 * 0.36 log2(|w| / sqrt(2 eps)) more than a balanced partner.
                const double excess = std::max(0.0, std::log2(mag / std::sqrt(2 * eps)));
                by_score.push_back({cols[i].cost + lam * cols[i].size + 0.72 * excess, i});
                by_error.push_back({mag, i});
            }
            for (auto [list, take] : {std::pair{&by_score, KEEP}, std::pair{&by_error, KEEP / 2}}) {
                const auto end = list->begin() + std::min<size_t>(take, list->size());
                std::partial_sort(list->begin(), end, list->end());
                for (auto it = list->begin(); it != end; ++it) {
                    keep[it->second] = true;
                }
            }
        }
        std::vector<Column> out;
        for (size_t i = 0; i < cols.size(); i++) {
            if (keep[i]) {
                out.push_back(std::move(cols[i]));
            }
        }
        return out;
    }

    std::optional<std::vector<double>> solve(const std::vector<Column> &cols, double theta,
                                             double eps, double reach) const {
        const Complex rot = std::polar(1.0, theta);
        std::vector<double> c;
        std::vector<std::vector<double>> a(POLYGON);
        for (const Column &col : cols) {
            c.push_back(col.cost + step_penalty(reach) * col.size);
            for (int k = 0; k < POLYGON; k++) {
                const Complex w = std::polar(1.0, -TWO_PI * k / POLYGON) * (col.coh * rot - 1.0);
                a[k].push_back((w.real() + col.radius) / eps);
            }
        }
        return simplex(c, a, std::vector<double>(POLYGON, std::cos(M_PI / POLYGON) * MARGIN));
    }

    void resolve(Column &col, int depth) {
        col.child = compile(col.child_target, col.child_tol, depth + 1, col.child_reach);
        const Plan &child = plans[col.child];
        const Kernel &k = col.kernel;
        col.cost = k.cost + k.q * child.cost;
        col.coh =
            (1 - k.q) * std::polar(1.0, -k.success) + k.q * std::polar(1.0, -k.failure) * child.coh;
        col.size = 1 + (k.offset != 0) + child.size;
        col.radius = 0;
        col.child_tol = 0;
    }
};

// Builds the protocol of a compiled plan, with the global phases of the gates.
class Emitter {
  public:
    Emitter(const Synthesizer &syn, Protocol &out) : syn(syn), out(out) {}

    int64_t emit(int plan_id, double theta) {
        const Plan &plan = syn.plans[plan_id];
        const int64_t node = new_node();
        std::vector<std::pair<double, Step>> steps;
        double cumulative = 0;
        for (size_t i = 0; i < plan.columns.size(); i++) {
            const Column &col = plan.columns[i];
            cumulative = i + 1 == plan.columns.size() ? 1.0 : cumulative + plan.weights[i];
            steps.emplace_back(cumulative, col.leaf ? leaf(col.leaf->letter, theta)
                                                    : kernel(col.kernel, theta, col.child));
        }
        out.nodes[node] = std::move(steps);
        return node;
    }

  private:
    const Synthesizer &syn;
    Protocol &out;

    int64_t new_node() {
        out.nodes.emplace_back();
        return static_cast<int64_t>(out.nodes.size()) - 1;
    }

    // The step applies e^{i g} RZ(phi_s) on success and e^{i g} RZ(phi_f) on failure, and its
    // phase -g - pick the representative of phi_s closest to `success_ref`.
    static Step make_step(std::vector<Gate> gates, bool measure, double success_ref, double &phi_s,
                          double &phi_f) {
        const auto a0 = simulate(gates, 0);
        const auto a1 = simulate(gates, 1);
        phi_s = rep(-std::arg(a0[0] * std::conj(a1[0])), success_ref);
        Step step{std::move(gates), -std::arg(a0[0]) - phi_s / 2, measure};
        phi_f = measure ? -2 * std::arg(a0[1] * std::polar(1.0, step.phase)) : 0;
        return step;
    }

    Step leaf(const Letter &letter, double theta) {
        std::vector<Gate> gates;
        append_letter(letter, Role::Data, gates);
        double phi_s, phi_f;
        return make_step(std::move(gates), false, theta, phi_s, phi_f);
    }

    Step kernel(const Kernel &k, double theta, int child) {
        const KernelRecord &r = k.index->records[k.record];
        std::vector<Gate> gates = {{GateName::CY, Role::Data, Role::Scratch}};
        for (int j = 0; j < k.spower; j++) {
            gates.push_back({GateName::S, Role::Scratch, Role::Scratch});
        }
        for (GateName g : terminal_gates(r.terminal)) {
            gates.push_back({g, Role::Scratch, Role::Scratch});
        }
        for (const auto &[axis, letter] : k.index->syllables(r.word)) {
            append_letter(letter, Role::Scratch, gates, axis);
        }
        gates.push_back({GateName::CY, Role::Data, Role::Scratch});
        double phi_s, phi_f;
        Step step = make_step(std::move(gates), true, theta - k.offset * M_PI / 12, phi_s, phi_f);
        if (k.offset != 0) {
            step.next[0] = new_node();
            out.nodes[step.next[0]] = {{1.0, leaf({k.offset, 0, 0}, theta - phi_s)}};
        }
        if (child >= 0) {
            step.next[1] = emit(child, theta - phi_f);
        } else if (std::lround((phi_f - theta) / TWO_PI) % 2) {
            // RZ(phi_f) = -RZ(theta) RZ(phi_f - theta - 2 pi m) for odd m: fix the global phase.
            step.next[1] = new_node();
            out.nodes[step.next[1]] = {{1.0, Step{{}, M_PI, false}}};
        }
        return step;
    }
};

std::shared_ptr<const Protocol> get_protocol(double theta, double epsilon, int64_t variant) {
    RT_FAIL_IF(!std::isfinite(theta), "Gridsynth requires a finite angle.");
    RT_FAIL_IF(variant != 1 && variant != 3, "Unknown catalytic synthesis variant.");
    static std::mutex mutex;
    static Utils::lru_cache<std::tuple<double, double, int64_t>, std::shared_ptr<const Protocol>,
                            10000>
        cache;
    const auto key = std::make_tuple(theta, epsilon, variant);
    {
        std::lock_guard<std::mutex> lock(mutex);
        if (auto hit = cache.get(key)) {
            return *hit;
        }
    }
    auto protocol = std::make_shared<const Protocol>(
        compile_protocol(theta, 2 * epsilon, static_cast<Variant>(variant)));
    std::lock_guard<std::mutex> lock(mutex);
    cache.put(key, protocol);
    return protocol;
}

} // namespace

Protocol compile_protocol(double theta, double diamond_eps, Variant variant) {
    RT_FAIL_IF(!(diamond_eps >= MIN_DIAMOND_EPS) || !std::isfinite(diamond_eps),
               "Catalytic gridsynth supports epsilon from 1e-12.");
    const bool fine = diamond_eps < FINE_INDEX_EPS;
    std::vector<const KernelIndex *> indexes;
    if (variant == Variant::SingleCatalyst) {
        indexes = {&get_index(variant, fine ? 13 : 12)};
    } else {
        // The Gamma_3 words reach further than the larger alphabet's fine index.
        indexes = {&get_index(variant, fine ? 11 : 10)};
        if (fine) {
            indexes.push_back(&get_index(Variant::SingleCatalyst, 13));
        }
    }
    Synthesizer syn(variant, indexes);
    const int root = syn.compile(theta, diamond_eps, 0, 1.0);
    Protocol protocol;
    Emitter(syn, protocol).emit(root, theta);
    protocol.expected_t = syn.plans[root].cost;
    protocol.error = std::abs(syn.plans[root].coh - std::polar(1.0, -theta));
    return protocol;
}

const Step &select_step(const Protocol &protocol, int64_t node, double uniform_sample) {
    RT_FAIL_IF(node < 0 || node >= static_cast<int64_t>(protocol.nodes.size()),
               "Invalid catalytic protocol node.");
    for (const auto &[cumulative, step] : protocol.nodes[node]) {
        if (uniform_sample < cumulative) {
            return step;
        }
    }
    return protocol.nodes[node].back().second;
}

extern "C" {

size_t rs_catalytic_get_size(double theta, double epsilon, int64_t variant, int64_t node,
                             double uniform_sample) {
    const auto protocol = get_protocol(theta, epsilon, variant);
    return select_step(*protocol, node, uniform_sample).gates.size();
}

void rs_catalytic_get_gates([[maybe_unused]] size_t *data_allocated, size_t *data_aligned,
                            size_t offset, size_t size0, size_t stride0, double theta,
                            double epsilon, int64_t variant, int64_t node, double uniform_sample) {
    const auto protocol = get_protocol(theta, epsilon, variant);
    const Step &step = select_step(*protocol, node, uniform_sample);
    const size_t sizes[1] = {size0};
    const size_t strides[1] = {stride0};
    DataView<size_t, 1> view(data_aligned, offset, sizes, strides);
    RT_FAIL_IF(view.size() < step.gates.size(), "Error: memref allocated too small for gates.\n");
    for (size_t i = 0; i < step.gates.size(); i++) {
        view(i) = gate_index(step.gates[i]);
    }
}

double rs_catalytic_get_phase(double theta, double epsilon, int64_t variant, bool ppr_basis,
                              int64_t node, double uniform_sample) {
    const auto protocol = get_protocol(theta, epsilon, variant);
    const Step &step = select_step(*protocol, node, uniform_sample);
    double phase = -step.phase;
    for (const Gate &g : step.gates) {
        phase += ppr_basis ? ppr_phase_correction(g.name) : 0.0;
    }
    return phase;
}

int64_t rs_catalytic_measures(double theta, double epsilon, int64_t variant, int64_t node,
                              double uniform_sample) {
    const auto protocol = get_protocol(theta, epsilon, variant);
    return select_step(*protocol, node, uniform_sample).measure;
}

int64_t rs_catalytic_next(double theta, double epsilon, int64_t variant, int64_t node,
                          double uniform_sample, bool outcome) {
    const auto protocol = get_protocol(theta, epsilon, variant);
    const Step &step = select_step(*protocol, node, uniform_sample);
    return step.next[step.measure && outcome];
}

} // extern "C"

} // namespace RSDecomp::Catalytic
