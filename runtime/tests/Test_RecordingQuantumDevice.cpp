// Copyright 2026 Xanadu Quantum Technologies Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>

#include "catch2/catch_test_macros.hpp"
#include "catch2/matchers/catch_matchers_string.hpp"

#include "NullQubit.hpp"
#include "RecordingQuantumDevice.hpp"
#include "RuntimeCAPI.h"

#include <unistd.h>

using namespace Catalyst::Runtime;
using namespace Catalyst::Runtime::Devices;
using Catch::Matchers::ContainsSubstring;

namespace {

struct TrackingFiles {
    std::filesystem::path directory;

    TrackingFiles() {
        auto pattern =
            (std::filesystem::temp_directory_path() / "catalyst_tracking_XXXXXX").string();
        auto *created = mkdtemp(pattern.data());
        if (!created) {
            throw std::runtime_error("Cannot create temporary tracking directory");
        }
        directory = created;
    }

    ~TrackingFiles() {
        std::error_code error;
        std::filesystem::remove_all(directory, error);
    }

    auto path(const std::string &name) const -> std::string { return (directory / name).string(); }
};

auto readFile(const std::string &path) -> std::string {
    std::ifstream input(path);
    REQUIRE(input.is_open());
    return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}

void initNullDevice(std::string kwargs = "", int64_t shots = 0) {
    std::string library = RTD_NULL_QUBIT_LIB;
    std::string name = "NullQubit";
    __catalyst__rt__device_init(reinterpret_cast<int8_t *>(library.data()),
                                reinterpret_cast<int8_t *>(name.data()),
                                reinterpret_cast<int8_t *>(kwargs.data()), shots, false);
}

void runHadamards(int count) {
    initNullDevice();
    auto *qubit = __catalyst__rt__qubit_allocate();
    for (int index = 0; index < count; index++) {
        __catalyst__qis__Hadamard(qubit, nullptr);
    }
    __catalyst__rt__qubit_release(qubit);
    __catalyst__rt__device_release();
}

struct TrackingRuntimeFixture : TrackingFiles {
    TrackingRuntimeFixture() { __catalyst__rt__initialize(nullptr); }
    ~TrackingRuntimeFixture() { __catalyst__rt__finalize(); }
};

TEST_CASE_METHOD(TrackingRuntimeFixture, "Runtime options complete tracking during finalization",
                 "[RecordingQuantumDevice]") {
    auto output = path("native-options.json");
    RuntimeOptions options{output.c_str()};
    __catalyst__rt__set_runtime_options(&options);
    runHadamards(2);
    REQUIRE_FALSE(std::filesystem::exists(output));

    SECTION("successful execution") {
        __catalyst__rt__finalize_with_status(true);
        CHECK_THAT(readFile(output), ContainsSubstring("\"num_gates\": 2"));
    }
    SECTION("failed execution") {
        __catalyst__rt__finalize_with_status(false);
        CHECK_FALSE(std::filesystem::exists(output));
    }
    SECTION("output failure") {
        {
            std::ofstream existing(output);
            existing << "preserve existing file";
        }
        CHECK_THROWS_WITH(__catalyst__rt__finalize_with_status(true),
                          ContainsSubstring("Error opening file"));
        CHECK(readFile(output) == "preserve existing file");
    }
    CHECK_THROWS_WITH(__catalyst__rt__set_runtime_options(nullptr),
                      ContainsSubstring("before initialization"));

    // A subsequent invocation starts with defaults and can finalize successfully.
    __catalyst__rt__initialize(nullptr);
    __catalyst__rt__set_runtime_options(nullptr);
    runHadamards(1);
    CHECK_NOTHROW(__catalyst__rt__finalize_with_status(true));
}

void runResourceCircuit(QuantumDevice &device) {
    device.SetDeviceShots(2);
    auto qubits = device.AllocateQubits(2);
    device.NamedOperation("Hadamard", {}, {qubits[0]});
    device.NamedOperation("RX", {0.5}, {qubits[1]}, true, {qubits[0]}, {false});
    for (double angle : {0.0, M_PI, M_PI / 2, -M_PI / 4, 2 * M_PI, 0.123}) {
        device.NamedOperation("PauliRot", {angle}, qubits, false, {}, {}, {"XY"});
    }
    device.MatrixOperation({1.0, 0.0, 0.0, 1.0}, {qubits[0]});

    std::vector<std::complex<double>> state{1.0, 0.0, 0.0, 0.0};
    DataView<std::complex<double>, 1> state_view(state);
    device.SetState(state_view, qubits);
    std::vector<int8_t> basis{0, 1};
    DataView<int8_t, 1> basis_view(basis);
    device.SetBasisState(basis_view, qubits);

    auto obs_x = device.Observable(ObsId::PauliX, {}, {qubits[0]});
    auto obs_z = device.Observable(ObsId::PauliZ, {}, {qubits[1]});
    auto tensor = device.TensorObservable({obs_x, obs_z});
    auto hamiltonian = device.HamiltonianObservable({0.5, 0.5}, {obs_x, obs_z});
    device.Expval(obs_x);
    device.Expval(obs_z);
    device.Expval(tensor);
    device.Var(hamiltonian);

    std::vector<double> probabilities(4);
    DataView<double, 1> probabilities_view(probabilities);
    device.Probs(probabilities_view);
    std::vector<double> partial_probabilities(2);
    DataView<double, 1> partial_probabilities_view(partial_probabilities);
    device.PartialProbs(partial_probabilities_view, {qubits[0]});
    std::vector<double> samples(4);
    size_t sample_sizes[]{2, 2};
    size_t sample_strides[]{2, 1};
    DataView<double, 2> samples_view(samples.data(), 0, sample_sizes, sample_strides);
    device.Sample(samples_view);
    size_t partial_sample_sizes[]{2, 1};
    size_t partial_sample_strides[]{1, 1};
    DataView<double, 2> partial_samples_view(samples.data(), 0, partial_sample_sizes,
                                             partial_sample_strides);
    device.PartialSample(partial_samples_view, {qubits[0]});
    std::vector<int64_t> counts(4);
    DataView<int64_t, 1> counts_view(counts);
    device.Counts(probabilities_view, counts_view);
    size_t partial_count_sizes[]{2};
    size_t partial_count_strides[]{1};
    DataView<int64_t, 1> partial_counts_view(counts.data(), 0, partial_count_sizes,
                                             partial_count_strides);
    device.PartialCounts(partial_probabilities_view, partial_counts_view, {qubits[0]});
    device.State(state_view);
    device.Measure(qubits[0], 0);
    device.PauliMeasure("XZ", qubits);
    device.ReleaseQubits(qubits);
}

// Uses deliberately reused observable IDs and distinctive results to check transparency.
struct ProbeDevice final : QuantumDevice {
    NullQubit allocation_device;
    std::mt19937 *generator{nullptr};
    ObsIdType measured_observable{0};
    std::vector<ObsIdType> combined_observables;
    std::vector<std::string> optional_params;
    bool tape_recording{false};
    bool outcome{true};

    auto AllocateQubits(size_t count) -> std::vector<QubitIdType> override {
        return allocation_device.AllocateQubits(count);
    }
    void ReleaseQubits(const std::vector<QubitIdType> &qubits) override {
        allocation_device.ReleaseQubits(qubits);
    }
    auto GetNumQubits() const -> size_t override { return allocation_device.GetNumQubits(); }
    void SetDeviceShots(size_t shots) override { allocation_device.SetDeviceShots(shots); }
    auto GetDeviceShots() const -> size_t override { return allocation_device.GetDeviceShots(); }
    void SetDevicePRNG(std::mt19937 *value) override { generator = value; }
    void NamedOperation(const std::string &, const std::vector<double> &,
                        const std::vector<QubitIdType> &, bool, const std::vector<QubitIdType> &,
                        const std::vector<bool> &,
                        const std::vector<std::string> &params) override {
        optional_params = params;
    }
    auto Measure(QubitIdType, std::optional<int32_t>) -> Result override { return &outcome; }
    auto Observable(ObsId, const std::vector<std::complex<double>> &,
                    const std::vector<QubitIdType> &) -> ObsIdType override {
        return 7;
    }
    auto TensorObservable(const std::vector<ObsIdType> &obs) -> ObsIdType override {
        combined_observables = obs;
        return 11;
    }
    auto HamiltonianObservable(const std::vector<double> &, const std::vector<ObsIdType> &obs)
        -> ObsIdType override {
        combined_observables = obs;
        return 13;
    }
    auto Expval(ObsIdType obs) -> double override {
        measured_observable = obs;
        return -0.375;
    }
    auto Var(ObsIdType obs) -> double override {
        measured_observable = obs;
        return 0.25;
    }
    void State(DataView<std::complex<double>, 1> &state) override {
        std::fill(state.begin(), state.end(), std::complex<double>{0.5, 0.5});
    }
    void StartTapeRecording() override { tape_recording = true; }
    void StopTapeRecording() override { tape_recording = false; }
};

} // namespace

TEST_CASE("RecordingQuantumDevice matches existing null tracking", "[RecordingQuantumDevice]") {
    TrackingFiles files;
    auto baseline = files.path("null.json");
    {
        NullQubit device(
            "{track_resources: True, compute_depth: True, resources_filename: " + baseline + "}");
        runResourceCircuit(device);
        runResourceCircuit(device);
    }

    auto recorded = files.path("recorded.json");
    NullQubit backend;
    RecordingQuantumDevice device(backend);
    runResourceCircuit(device);
    runResourceCircuit(device);
    device.WriteResources(recorded);
    CHECK(readFile(recorded) == readFile(baseline));
    CHECK(readFile(recorded).find("PauliRot-pi/4-w2") != std::string::npos);
}

TEST_CASE("RecordingQuantumDevice preserves backend results and configuration",
          "[RecordingQuantumDevice]") {
    TrackingFiles files;
    ProbeDevice backend;
    RecordingQuantumDevice device(backend);
    std::mt19937 generator(42);
    device.SetDevicePRNG(&generator);
    CHECK(backend.generator == &generator);
    device.SetDeviceShots(19);
    CHECK(device.GetDeviceShots() == 19);
    device.StartTapeRecording();
    CHECK(backend.tape_recording);
    device.StopTapeRecording();
    CHECK_FALSE(backend.tape_recording);

    auto qubits = device.AllocateQubits(2);
    CHECK(device.GetNumQubits() == 2);
    device.NamedOperation("Hadamard", {}, {qubits[0]}, false, {}, {}, {"backend option"});
    CHECK(backend.optional_params == std::vector<std::string>{"backend option"});
    auto obs_x = device.Observable(ObsId::PauliX, {}, {qubits[0]});
    auto obs_z = device.Observable(ObsId::PauliZ, {}, {qubits[1]});
    CHECK(obs_x != obs_z);
    CHECK(device.Expval(obs_x) == -0.375);
    CHECK(backend.measured_observable == 7);
    CHECK(device.Expval(obs_z) == -0.375);
    auto tensor = device.TensorObservable({obs_x, obs_z});
    CHECK(backend.combined_observables == std::vector<ObsIdType>{7, 7});
    CHECK(device.Expval(tensor) == -0.375);
    CHECK(backend.measured_observable == 11);
    auto hamiltonian = device.HamiltonianObservable({0.5, 0.5}, {obs_x, obs_z});
    CHECK(backend.combined_observables == std::vector<ObsIdType>{7, 7});
    CHECK(device.Var(hamiltonian) == 0.25);
    CHECK(backend.measured_observable == 13);
    CHECK(device.Measure(qubits[0], std::nullopt) == &backend.outcome);
    std::vector<std::complex<double>> state(4);
    DataView<std::complex<double>, 1> state_view(state);
    device.State(state_view);
    CHECK(state == std::vector<std::complex<double>>(4, {0.5, 0.5}));
    device.ReleaseQubits(qubits);
    CHECK(backend.GetNumQubits() == 0);

    auto path = files.path("forwarded.json");
    device.WriteResources(path);
    auto resources = readFile(path);
    CHECK(resources.find("\"expval(PauliX)\": 1") != std::string::npos);
    CHECK(resources.find("\"expval(PauliZ)\": 1") != std::string::npos);
    CHECK(resources.find("\"expval(Prod(num_terms=2))\": 1") != std::string::npos);
}

TEST_CASE_METHOD(TrackingRuntimeFixture, "Runtime tracking accumulates across pooled activations",
                 "[RecordingQuantumDevice]") {
    auto path = this->path("resource report, with spaces.json");
    auto configured_path = path;
    __catalyst__rt__set_tracking_file(configured_path.c_str());
    configured_path = "a different path";
    runHadamards(2);
    CHECK_FALSE(std::filesystem::exists(path));
    runHadamards(3);
    CHECK_FALSE(std::filesystem::exists(path));
    CHECK_THROWS_WITH(__catalyst__rt__num_qubits(), ContainsSubstring("No active device"));
    __catalyst__rt__finish_tracking();
    auto resources = readFile(path);
    CHECK(resources.find("\"Hadamard\": 5") != std::string::npos);
    CHECK(resources.find("\"num_gates\": 5") != std::string::npos);
    CHECK(resources.find("\"num_wires\": 1") != std::string::npos);
    CHECK(resources.find("\"total_allocations\": 2") != std::string::npos);
    CHECK(resources.find("\"depth\": 3") != std::string::npos);
    CHECK_NOTHROW(__catalyst__rt__finish_tracking());
    CHECK(readFile(path) == resources);
    CHECK_THROWS_WITH(initNullDevice(), ContainsSubstring("after finishing resource tracking"));
}

TEST_CASE_METHOD(TrackingRuntimeFixture, "Runtime tracking is isolated between invocations",
                 "[RecordingQuantumDevice]") {
    auto first = path("first.json");
    auto second = path("second.json");
    __catalyst__rt__set_tracking_file(first.c_str());
    runHadamards(2);
    __catalyst__rt__finish_tracking();
    auto first_resources = readFile(first);
    __catalyst__rt__finalize();

    __catalyst__rt__initialize(nullptr);
    runHadamards(9);
    __catalyst__rt__finish_tracking();
    __catalyst__rt__finalize();
    CHECK(readFile(first) == first_resources);
    CHECK_FALSE(std::filesystem::exists(second));

    __catalyst__rt__initialize(nullptr);
    __catalyst__rt__set_tracking_file(second.c_str());
    runHadamards(1);
    __catalyst__rt__finish_tracking();
    CHECK(readFile(second).find("\"Hadamard\": 1") != std::string::npos);
}

TEST_CASE_METHOD(TrackingRuntimeFixture, "Runtime tracking options are fixed before execution",
                 "[RecordingQuantumDevice]") {
    auto output = path("fixed.json");
    __catalyst__rt__set_tracking_file(output.c_str());
    initNullDevice();
    CHECK_THROWS_WITH(__catalyst__rt__finish_tracking(), ContainsSubstring("Release the active"));
    CHECK_THROWS_WITH(__catalyst__rt__set_tracking_file(nullptr),
                      ContainsSubstring("before device initialization"));
    __catalyst__rt__device_release();
    CHECK_THROWS_WITH(__catalyst__rt__set_tracking_file("other.json"),
                      ContainsSubstring("before device initialization"));
    CHECK_THROWS_WITH(initNullDevice("{other: backend}"),
                      ContainsSubstring("only one backend instance"));
    __catalyst__rt__finish_tracking();
    CHECK(readFile(output).find("\"num_gates\": 0") != std::string::npos);
}

TEST_CASE_METHOD(TrackingRuntimeFixture,
                 "Runtime tracking file errors propagate without replacing files",
                 "[RecordingQuantumDevice]") {
    auto output = path("existing.json");
    {
        std::ofstream file(output);
        file << "existing contents";
    }
    __catalyst__rt__set_tracking_file(output.c_str());
    runHadamards(2);
    CHECK_THROWS_WITH(__catalyst__rt__finish_tracking(), ContainsSubstring("Error opening file"));
    CHECK(readFile(output) == "existing contents");
    std::filesystem::remove(output);
    __catalyst__rt__finish_tracking();
    CHECK(readFile(output).find("\"Hadamard\": 2") != std::string::npos);
}

TEST_CASE_METHOD(TrackingRuntimeFixture, "Runtime finalization discards incomplete tracking",
                 "[RecordingQuantumDevice]") {
    auto output = path("aborted.json");
    __catalyst__rt__set_tracking_file(output.c_str());
    initNullDevice();
    auto *qubit = __catalyst__rt__qubit_allocate();
    __catalyst__qis__Hadamard(qubit, nullptr);
    CHECK_THROWS(__catalyst__rt__fail_cstr("execution failed"));
    __catalyst__rt__finalize();
    CHECK_FALSE(std::filesystem::exists(output));
    __catalyst__rt__initialize(nullptr);
    runHadamards(1);
    __catalyst__rt__finish_tracking();
    CHECK_FALSE(std::filesystem::exists(output));
}

TEST_CASE_METHOD(TrackingRuntimeFixture, "Runtime tracking can be disabled before execution",
                 "[RecordingQuantumDevice]") {
    auto output = path("disabled.json");
    __catalyst__rt__set_tracking_file(output.c_str());
    SECTION("null path") { __catalyst__rt__set_tracking_file(nullptr); }
    SECTION("empty path") { __catalyst__rt__set_tracking_file(""); }
    runHadamards(1);
    __catalyst__rt__finish_tracking();
    CHECK_FALSE(std::filesystem::exists(output));
}

TEST_CASE("Runtime tracking requires an initialized runtime", "[RecordingQuantumDevice]") {
    CHECK_THROWS_WITH(__catalyst__rt__set_tracking_file("unused.json"),
                      ContainsSubstring("before initialization"));
    CHECK_THROWS_WITH(__catalyst__rt__finish_tracking(),
                      ContainsSubstring("before initialization"));
}
