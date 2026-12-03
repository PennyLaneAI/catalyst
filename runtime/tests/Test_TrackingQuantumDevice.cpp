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

#include <filesystem>
#include <fstream>
#include <string>

#include "catch2/catch_test_macros.hpp"
#include "catch2/matchers/catch_matchers_string.hpp"

#include "ExecutionContext.hpp"
#include "NullQubit.hpp"
#include "RuntimeCAPI.h"
#include "TestUtils.hpp"
#include "TrackingQuantumDevice.hpp"

#include <unistd.h>

using namespace Catalyst::Runtime;
using namespace Catalyst::Runtime::Devices;
using namespace Catch::Matchers;

namespace {

auto uniqueTempFile(const std::string &tag) -> std::string {
    auto path = std::filesystem::temp_directory_path() /
                ("catalyst_resources_" + tag + "_" + std::to_string(::getpid()) + ".json");
    std::filesystem::remove(path);
    return path.string();
}

auto readFile(const std::string &path) -> std::string {
    std::ifstream input(path);
    return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}

// A target device that returns distinct values and observable ids, and records the observable ids
// it receives, so tests can check that TrackingQuantumDevice forwards them unchanged.
struct FakeDevice final : public QuantumDevice {
    RESULT measure_result{true};
    size_t num_qubits{0};
    size_t shots{0};
    ObsIdType next_obs{40};
    std::vector<ObsIdType> tensor_terms;
    std::vector<ObsIdType> hamiltonian_terms;
    ObsIdType expval_key{-1};
    ObsIdType var_key{-1};

    auto AllocateQubits(size_t n) -> std::vector<QubitIdType> override {
        std::vector<QubitIdType> qubits(n);
        for (auto &q : qubits) {
            q = static_cast<QubitIdType>(num_qubits++);
        }
        return qubits;
    }
    void ReleaseQubits(const std::vector<QubitIdType> &) override {}
    auto GetNumQubits() const -> size_t override { return num_qubits; }
    void SetDeviceShots(size_t s) override { shots = s; }
    auto GetDeviceShots() const -> size_t override { return shots; }
    void NamedOperation(const std::string &, const std::vector<double> &,
                        const std::vector<QubitIdType> &, bool, const std::vector<QubitIdType> &,
                        const std::vector<bool> &, const std::vector<std::string> &) override {}
    void MatrixOperation(const std::vector<std::complex<double>> &,
                         const std::vector<QubitIdType> &, bool, const std::vector<QubitIdType> &,
                         const std::vector<bool> &) override {}
    void SetState(DataView<std::complex<double>, 1> &, std::vector<QubitIdType> &) override {}
    void SetBasisState(DataView<int8_t, 1> &, std::vector<QubitIdType> &) override {}
    auto Measure(QubitIdType, std::optional<int32_t>) -> Result override { return &measure_result; }
    auto PauliMeasure(const std::string &, const std::vector<QubitIdType> &) -> Result override {
        return &measure_result;
    }
    auto Observable(ObsId, const std::vector<std::complex<double>> &,
                    const std::vector<QubitIdType> &) -> ObsIdType override {
        return next_obs++;
    }
    auto TensorObservable(const std::vector<ObsIdType> &obs) -> ObsIdType override {
        tensor_terms = obs;
        return 50;
    }
    auto HamiltonianObservable(const std::vector<double> &, const std::vector<ObsIdType> &obs)
        -> ObsIdType override {
        hamiltonian_terms = obs;
        return 60;
    }
    auto Expval(ObsIdType key) -> double override {
        expval_key = key;
        return 0.5;
    }
    auto Var(ObsIdType key) -> double override {
        var_key = key;
        return 0.25;
    }
    void Sample(DataView<double, 2> &) override {}
    void PartialSample(DataView<double, 2> &, const std::vector<QubitIdType> &) override {}
    void Counts(DataView<double, 1> &, DataView<int64_t, 1> &) override {}
    void PartialCounts(DataView<double, 1> &, DataView<int64_t, 1> &,
                       const std::vector<QubitIdType> &) override {}
    void Probs(DataView<double, 1> &) override {}
    void PartialProbs(DataView<double, 1> &, const std::vector<QubitIdType> &) override {}
    void State(DataView<std::complex<double>, 1> &) override {}
};

} // namespace

TEST_CASE("TrackingQuantumDevice reuses NullQubit resource tracking", "[TrackingQuantumDevice]") {
    auto path = uniqueTempFile("forward");
    {
        auto device =
            std::make_unique<TrackingQuantumDevice>(std::make_unique<NullQubit>(""), path);
        auto qubits = device->AllocateQubits(2);
        device->NamedOperation("Hadamard", {}, {qubits[0]}, false, {}, {}, {});
        device->NamedOperation("RX", {0.5}, {qubits[1]}, true, {qubits[0]}, {true}, {});
        auto observable_x = device->Observable(ObsId::PauliX, {}, {qubits[0]});
        auto observable_z = device->Observable(ObsId::PauliZ, {}, {qubits[0]});
        device->Expval(observable_x);
        device->Expval(observable_z);
        device->ReleaseQubits(qubits);
    }

    auto resources = readFile(path);
    CHECK(resources.find("\"num_wires\": 2") != std::string::npos);
    CHECK(resources.find("\"num_gates\": 2") != std::string::npos);
    CHECK(resources.find("\"Hadamard\": 1") != std::string::npos);
    CHECK(resources.find("\"C(Adjoint(RX))\": 1") != std::string::npos);
    CHECK(resources.find("\"expval(PauliX)\": 1") != std::string::npos);
    CHECK(resources.find("\"expval(PauliZ)\": 1") != std::string::npos);
}

TEST_CASE("TrackingQuantumDevice classifies PauliRot like NullQubit", "[TrackingQuantumDevice]") {
    auto path = uniqueTempFile("paulirot");
    {
        auto device =
            std::make_unique<TrackingQuantumDevice>(std::make_unique<NullQubit>(""), path);
        auto qubits = device->AllocateQubits(2);
        device->NamedOperation("PauliRot", {M_PI}, {qubits[0]}, false, {}, {}, {"X"});
        device->NamedOperation("PauliRot", {M_PI / 2}, {qubits[0], qubits[1]}, false, {}, {},
                               {"XY"});
        device->NamedOperation("PauliRot", {0.3}, {qubits[1]}, false, {}, {}, {"Z"});
        device->ReleaseQubits(qubits);
    }

    auto resources = readFile(path);
    CHECK(resources.find("\"PauliRot-pi-w1\": 1") != std::string::npos);
    CHECK(resources.find("\"PauliRot-pi/2-w2\": 1") != std::string::npos);
    CHECK(resources.find("\"PauliRot-Phi-w1\": 1") != std::string::npos);
}

TEST_CASE("TrackingQuantumDevice computes depth", "[TrackingQuantumDevice]") {
    auto path = uniqueTempFile("depth");
    {
        auto device =
            std::make_unique<TrackingQuantumDevice>(std::make_unique<NullQubit>(""), path);
        auto qubits = device->AllocateQubits(2);
        device->NamedOperation("Hadamard", {}, {qubits[0]}, false, {}, {}, {});
        device->NamedOperation("CNOT", {}, {qubits[0], qubits[1]}, false, {}, {}, {});
        device->ReleaseQubits(qubits);
    }

    CHECK(readFile(path).find("\"depth\": 2") != std::string::npos);
}

TEST_CASE("TrackingQuantumDevice forwards results and observable ids to the target device",
          "[TrackingQuantumDevice]") {
    auto path = uniqueTempFile("forward_ids");
    {
        auto fake = std::make_unique<FakeDevice>();
        FakeDevice *target = fake.get();
        TrackingQuantumDevice device(std::move(fake), path);

        auto qubits = device.AllocateQubits(2);
        auto obs_z = device.Observable(ObsId::PauliZ, {}, {qubits[0]});
        auto obs_x = device.Observable(ObsId::PauliX, {}, {qubits[1]});
        auto tensor = device.TensorObservable({obs_z, obs_x});
        auto hamiltonian = device.HamiltonianObservable({0.5}, {tensor});

        // Composite observables are built from the target's own ids
        CHECK(target->tensor_terms == std::vector<ObsIdType>{40, 41});
        CHECK(target->hamiltonian_terms == std::vector<ObsIdType>{50});

        // Measurements receive the target's ids and return the target's results
        CHECK(device.Expval(obs_z) == 0.5);
        CHECK(target->expval_key == 40);
        CHECK(device.Expval(hamiltonian) == 0.5);
        CHECK(target->expval_key == 60);
        CHECK(device.Var(tensor) == 0.25);
        CHECK(target->var_key == 50);
        CHECK(*device.Measure(qubits[0], std::nullopt) == true);

        device.ReleaseQubits(qubits);
    }

    auto resources = readFile(path);
    CHECK(resources.find("\"expval(PauliZ)\": 1") != std::string::npos);
    CHECK(resources.find("\"expval(Hamiltonian(num_terms=1))\": 1") != std::string::npos);
    CHECK(resources.find("\"var(Prod(num_terms=2))\": 1") != std::string::npos);
    CHECK(resources.find("\"MidMeasure\": 1") != std::string::npos);
}

TEST_CASE("TrackingQuantumDevice tracks state preparation, matrices and measurements",
          "[TrackingQuantumDevice]") {
    auto path = uniqueTempFile("measurements");
    {
        TrackingQuantumDevice device(std::make_unique<FakeDevice>(), path);
        auto qubits = device.AllocateQubits(2);

        std::vector<std::complex<double>> state(4);
        DataView<std::complex<double>, 1> state_view(state);
        device.SetState(state_view, qubits);
        std::vector<int8_t> basis(2);
        DataView<int8_t, 1> basis_view(basis);
        device.SetBasisState(basis_view, qubits);
        device.MatrixOperation({}, {qubits[0]}, true, {}, {});
        device.PauliMeasure("XY", qubits);

        std::vector<double> samples(2);
        size_t sample_sizes[2] = {1, 2};
        size_t sample_strides[2] = {2, 1};
        DataView<double, 2> samples_view(samples.data(), 0, sample_sizes, sample_strides);
        device.Sample(samples_view);
        device.PartialSample(samples_view, {qubits[0]});

        std::vector<double> probs(4);
        DataView<double, 1> probs_view(probs);
        device.Probs(probs_view);
        device.PartialProbs(probs_view, {qubits[0]});

        std::vector<int64_t> counts(4);
        DataView<int64_t, 1> counts_view(counts);
        device.Counts(probs_view, counts_view);
        device.PartialCounts(probs_view, counts_view, {qubits[1]});

        DataView<std::complex<double>, 1> out_state(state);
        device.State(out_state);

        device.ReleaseQubits(qubits);
    }

    auto resources = readFile(path);
    CHECK(resources.find("\"StatePrep\": 1") != std::string::npos);
    CHECK(resources.find("\"BasisState\": 1") != std::string::npos);
    CHECK(resources.find("\"Adjoint(QubitUnitary)\": 1") != std::string::npos);
    CHECK(resources.find("\"PauliMeasure-w2\": 1") != std::string::npos);
    CHECK(resources.find("\"sample(all wires)\": 1") != std::string::npos);
    CHECK(resources.find("\"sample(1 wires)\": 1") != std::string::npos);
    CHECK(resources.find("\"probs(all wires)\": 1") != std::string::npos);
    CHECK(resources.find("\"probs(1 wires)\": 1") != std::string::npos);
    CHECK(resources.find("\"counts(all wires)\": 1") != std::string::npos);
    CHECK(resources.find("\"counts(1 wires)\": 1") != std::string::npos);
    CHECK(resources.find("\"state(all wires)\": 1") != std::string::npos);
}

TEST_CASE("TrackingQuantumDevice rejects a missing device or tracking file",
          "[TrackingQuantumDevice]") {
    REQUIRE_THROWS_WITH(TrackingQuantumDevice(nullptr, uniqueTempFile("no_device")),
                        ContainsSubstring("requires an inner device"));
    REQUIRE_THROWS_WITH(TrackingQuantumDevice(std::make_unique<FakeDevice>(), ""),
                        ContainsSubstring("requires a non-empty tracking file"));
}

TEST_CASE("TrackingQuantumDevice does not throw when the tracking file cannot be written",
          "[TrackingQuantumDevice]") {
    auto path = (std::filesystem::temp_directory_path() / "catalyst_missing_dir" /
                 ("resources_" + std::to_string(::getpid()) + ".json"))
                    .string();
    std::filesystem::remove_all(std::filesystem::path(path).parent_path());

    // The write fails in the destructor, which must warn rather than throw
    REQUIRE_NOTHROW(
        [&]() { TrackingQuantumDevice device(std::make_unique<FakeDevice>(), path); }());
    CHECK_FALSE(std::filesystem::exists(path));
}

TEST_CASE("TrackingQuantumDevice replaces an existing tracking file", "[TrackingQuantumDevice]") {
    auto path = uniqueTempFile("replace");
    {
        std::ofstream stale(path);
        stale << "stale contents";
    }

    // Destruction must not propagate an exception: doing so aborts the host process.
    {
        auto device =
            std::make_unique<TrackingQuantumDevice>(std::make_unique<NullQubit>(""), path);
        auto qubits = device->AllocateQubits(1);
        device->NamedOperation("Hadamard", {}, {qubits[0]}, false, {}, {}, {});
        device->ReleaseQubits(qubits);
    }

    auto resources = readFile(path);
    CHECK(resources.find("stale contents") == std::string::npos);
    CHECK(resources.find("\"Hadamard\": 1") != std::string::npos);
}

TEST_CASE("tracking file selects wrapped vs raw pooled devices", "[TrackingQuantumDevice]") {
    auto path = uniqueTempFile("pool");
    {
        ExecutionContext ctx;
        auto wrapped = ctx.getOrCreateDevice(std::string{"null.qubit"}, std::string{"null_qubit"},
                                             std::string{}, false, path);
        REQUIRE(wrapped);
        wrapped->getQuantumDevicePtr()->AllocateQubits(1);
        ctx.deactivateDevice(wrapped.get());

        auto wrapped_again = ctx.getOrCreateDevice(
            std::string{"null.qubit"}, std::string{"null_qubit"}, std::string{}, false, path);
        CHECK(wrapped_again.get() == wrapped.get());
        ctx.deactivateDevice(wrapped_again.get());

        auto raw = ctx.getOrCreateDevice(std::string{"null.qubit"}, std::string{"null_qubit"},
                                         std::string{}, false);
        CHECK(raw.get() != wrapped.get());
    }

    auto resources = readFile(path);
    CHECK(resources.find("\"total_allocations\": 1") != std::string::npos);
}

TEST_CASE("CAPI device_init tracks NullQubit resources for a tracking file",
          "[TrackingQuantumDevice]") {
    auto path = uniqueTempFile("capi with, punctuation");
    __catalyst__rt__initialize(nullptr);

    std::string rtd_lib = "null.qubit";
    std::string rtd_name = "null_qubit";
    __catalyst__rt__device_init((int8_t *)rtd_lib.c_str(), (int8_t *)rtd_name.c_str(), nullptr, 0,
                                false, (int8_t *)path.c_str());

    QUBIT *q0 = __catalyst__rt__qubit_allocate();
    __catalyst__qis__Hadamard(q0, NO_MODIFIERS);
    __catalyst__rt__qubit_release(q0);
    __catalyst__rt__device_release();
    __catalyst__rt__finalize();

    auto resources = readFile(path);
    CHECK(resources.find("\"num_gates\": 1") != std::string::npos);
    CHECK(resources.find("\"Hadamard\": 1") != std::string::npos);
}
