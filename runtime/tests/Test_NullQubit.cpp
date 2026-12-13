// Copyright 2023-2025 Xanadu Quantum Technologies Inc.

// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at

//     http://www.apache.org/licenses/LICENSE-2.0

// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <cstdint>
#include <cstdio>
#include <fstream>

#include "catch2/catch_test_macros.hpp"
#include "catch2/matchers/catch_matchers_floating_point.hpp"
#include "catch2/matchers/catch_matchers_string.hpp"

#include "ExecutionContext.hpp"
#include "NullQubit.hpp"
#include "QuantumDevice.hpp"
#include "QubitManager.hpp"
#include "RuntimeCAPI.h"
#include "TestUtils.hpp"
#include "Types.h"

using namespace Catch::Matchers;

using namespace Catalyst::Runtime;
using namespace Catalyst::Runtime::Devices;

/**
 * @brief A test fixture that initializes the Catalyst Runtime and sets up a null.qubit runtime
 *        device with shots=0 and auto_qubit_management=false. The teardown operation releases the
 *        device and terminates the Catalyst Runtime.
 */
struct NullQubitRuntimeFixture {
    /**
     * Setup
     *
     * Initialize the Catalyst runtime before each test case.
     */
    NullQubitRuntimeFixture() {
        __catalyst__rt__initialize(nullptr);

        const auto [rtd_lib, rtd_name, rtd_kwargs] =
            std::array<std::string, 3>{"null.qubit", "null_qubit", ""};

        __catalyst__rt__device_init((int8_t *)rtd_lib.c_str(), (int8_t *)rtd_name.c_str(),
                                    (int8_t *)rtd_kwargs.c_str(), 0, /* shots */
                                    false                            /* auto_qubit_management */
        );
    }

    /**
     * Teardown
     *
     * Release the device and finalize the runtime after each test case.
     */
    ~NullQubitRuntimeFixture() {
        __catalyst__rt__device_release();
        __catalyst__rt__finalize();
    }
};

TEST_CASE("Test success of loading a device", "[NullQubit]") {
    std::unique_ptr<ExecutionContext> driver = std::make_unique<ExecutionContext>();
    std::unique_ptr<QuantumDevice> device(
        loadDevice("NullQubit", "librtd_null_qubit" + get_dylib_ext()));

    CHECK(device);
}

TEST_CASE("Test __catalyst__rt__device_init registering device=null.qubit", "[NullQubit]") {
    __catalyst__rt__initialize(nullptr);

    char rtd_name[11] = "null.qubit";
    __catalyst__rt__device_init((int8_t *)rtd_name, nullptr, nullptr, 0, false);

    __catalyst__rt__device_release();

    __catalyst__rt__finalize();
}

TEST_CASE("Test runtime device kwargs parsing", "[NullQubit]") {
    std::unique_ptr<NullQubit> sim0 = std::make_unique<NullQubit>("{foo : bar}");
    auto kwargs0 = sim0->GetDeviceKwargs();
    CHECK(kwargs0["foo"] == "bar");

    std::unique_ptr<NullQubit> sim1 = std::make_unique<NullQubit>("{foo : bar, blah : aloha}");
    auto kwargs1 = sim1->GetDeviceKwargs();
    CHECK(kwargs1["foo"] == "bar");
    CHECK(kwargs1["blah"] == "aloha");

    REQUIRE_THROWS_WITH(
        std::make_unique<NullQubit>("{foo : {blah:bar}}"),
        ContainsSubstring("Nested dictionaries in device kwargs are not supported."));

    REQUIRE_THROWS_WITH(std::make_unique<NullQubit>("}{"),
                        ContainsSubstring("Device kwargs string is malformed."));
}

TEST_CASE("Test automatic qubit management", "[NullQubit]") {
    constexpr size_t shots = 10;
    const auto [rtd_lib, rtd_name, rtd_kwargs] =
        std::array<std::string, 3>{"null.qubit", "null_qubit", ""};
    __catalyst__rt__initialize(nullptr);
    __catalyst__rt__device_init((int8_t *)rtd_lib.c_str(), (int8_t *)rtd_name.c_str(),
                                (int8_t *)rtd_kwargs.c_str(), shots,
                                /*auto_qubit_management=*/true);

    QirArray *qs = __catalyst__rt__qubit_allocate_array(0);

    // a new index `2` will mean 3 new allocations
    QUBIT **target = (QUBIT **)__catalyst__rt__array_get_element_ptr_1d(qs, 2);

    __catalyst__qis__Hadamard(*target, NO_MODIFIERS);

    size_t n = __catalyst__rt__num_qubits();
    CHECK(n == 3);

    std::vector<double> buffer(shots * n);
    MemRefT_double_2d result = {buffer.data(), buffer.data(), 0, {shots, n}, {n, 1}};

    __catalyst__qis__Sample(&result, n);

    __catalyst__rt__qubit_release_array(qs);
    CHECK(__catalyst__rt__num_qubits() == 0);

    __catalyst__rt__device_release();
    __catalyst__rt__finalize();
}

TEST_CASE("Test NullQubit qubit allocation is successful.", "[NullQubit]") {
    std::unique_ptr<NullQubit> sim = std::make_unique<NullQubit>();
    sim->AllocateQubit();
}

TEST_CASE("Test ReleaseQubits", "[NullQubit]") {
    std::unique_ptr<NullQubit> sim = std::make_unique<NullQubit>();
    auto qubits = sim->AllocateQubits(3);
    CHECK(sim->GetNumQubits() == 3);
    std::vector<QubitIdType> qubits_to_release = {qubits[0], qubits[2]};
    sim->ReleaseQubits(qubits_to_release);
    CHECK(sim->GetNumQubits() == 1);
}

TEST_CASE("Test a NullQubit circuit with num_qubits=2 ", "[NullQubit]") {
    std::unique_ptr<NullQubit> sim = std::make_unique<NullQubit>();

    // state-vector with #qubits = n
    constexpr size_t n = 2;
    std::vector<QubitIdType> Qs;
    Qs.reserve(n);

    for (size_t i = 0; i < n; i++) {
        Qs.push_back(sim->AllocateQubit());
    }

    sim->StartTapeRecording();
    sim->NamedOperation("PauliX", {}, {Qs[0]}, false);
    sim->NamedOperation("CNOT", {}, {Qs[0], Qs[1]}, false);

    auto &&[num_ops, num_obs, num_params, op_names, obs_keys] = sim->CacheManagerInfo();
    CHECK((num_ops == 0 && num_obs == 0));
    CHECK(num_params == 0);
    CHECK(op_names.empty());
    CHECK(obs_keys.empty());
}

TEST_CASE("Test a NullQubit circuit with num_qubits=4", "[NullQubit]") {
    std::unique_ptr<NullQubit> sim = std::make_unique<NullQubit>();

    // state-vector with #qubit = n
    constexpr size_t n = 4;
    std::vector<QubitIdType> Qs;
    Qs.reserve(n);

    sim->StartTapeRecording();
    Qs.push_back(sim->AllocateQubit());
    sim->NamedOperation("Hadamard", {}, {Qs[0]}, false);

    Qs.push_back(sim->AllocateQubit());
    sim->NamedOperation("CRX", {0.123}, {Qs[0], Qs[1]}, false);

    Qs.push_back(sim->AllocateQubit());
    sim->NamedOperation("CRY", {0.456}, {Qs[0], Qs[2]}, false);

    Qs.push_back(sim->AllocateQubit());
    sim->NamedOperation("CRZ", {0.789}, {Qs[0], Qs[3]}, false);
    sim->StopTapeRecording();

    auto &&[num_ops, num_obs, num_params, op_names, obs_keys] = sim->CacheManagerInfo();
    CHECK((num_ops == 0 && num_obs == 0));
    CHECK(num_params == 0);
    CHECK(op_names.empty());
    CHECK(obs_keys.empty());
}

TEST_CASE("Test a NullQubit circuit with num_qubits=4 and observables", "[NullQubit]") {
    std::unique_ptr<NullQubit> sim = std::make_unique<NullQubit>();

    // state-vector with #qubits = n
    constexpr size_t n = 4;
    std::vector<QubitIdType> Qs;
    Qs.reserve(n);
    for (size_t i = 0; i < n; i++) {
        Qs.push_back(sim->AllocateQubit());
    }

    sim->StartTapeRecording();
    sim->NamedOperation("PauliX", {}, {Qs[0]}, false);
    sim->NamedOperation("PauliY", {}, {Qs[1]}, false);
    sim->NamedOperation("Hadamard", {}, {Qs[2]}, false);
    sim->NamedOperation("PauliZ", {}, {Qs[3]}, false);

    ObsIdType pz = sim->Observable(ObsId::PauliZ, {}, {Qs[0]});
    ObsIdType px = sim->Observable(ObsId::PauliX, {}, {Qs[1]});
    ObsIdType h = sim->Observable(ObsId::Hadamard, {}, {Qs[0]});
    ObsIdType t = sim->TensorObservable({pz, px});

    sim->Var(h);
    sim->Var(px);
    sim->Expval(pz);
    sim->Expval(t);

    auto &&[num_ops, num_obs, num_params, op_names, obs_keys] = sim->CacheManagerInfo();
    CHECK(num_ops == 0);
    CHECK(num_obs == 0);
    CHECK(num_params == 0);
    CHECK(op_names.empty());
    CHECK(obs_keys.empty());
}

TEST_CASE("Test a NullQubit circuit with num_qubits=1 that performs a measurement", "[NullQubit]") {
    std::unique_ptr<NullQubit> sim = std::make_unique<NullQubit>();

    // state-vector with #qubits = n
    constexpr size_t n = 1;
    std::vector<QubitIdType> Qs;
    Qs.reserve(n);
    Qs.push_back(sim->AllocateQubit());

    sim->StartTapeRecording();
    sim->NamedOperation("Hadamard", {}, {Qs[0]}, false);

    auto m = sim->Measure(Qs[0], {} /*postselect*/);

    auto &&[num_ops, num_obs, num_params, op_names, obs_keys] = sim->CacheManagerInfo();
    CHECK(num_ops == 0);
    CHECK(num_obs == 0);
    CHECK(num_params == 0);
    CHECK(op_names.empty());
    CHECK(obs_keys.empty());
    CHECK(*m == false); // Measurement of NullQubit should always return 0 (false)
}

TEST_CASE_METHOD(NullQubitRuntimeFixture, "Test null qubit circuit with pauli measurement succeeds",
                 "[NullQubit]") {
    QirArray *reg = __catalyst__rt__qubit_allocate_array(3);

    auto reg_vec = *reinterpret_cast<std::vector<QubitIdType> *>(reg);

    RESULT *m = __catalyst__qis__PauliMeasure("XYZ", false, nullptr, false, true, -1, 3, reg_vec[0],
                                              reg_vec[1], reg_vec[2]);
    CHECK(*m == false);

    NullQubit device("{}");
    auto qubits = device.AllocateQubits(1);
    auto result = device.PauliMeasure("X", qubits);
    CHECK(*result == false);
}

TEST_CASE("Test __catalyst__qis__Sample with num_qubits=2 and PartialSample calling Hadamard, "
          "ControlledPhaseShift, IsingYY, and CRX quantum operations",
          "[CoreQIS]") {
    const auto [rtd_lib, rtd_name, rtd_kwargs] =
        std::array<std::string, 3>{"null.qubit", "null_qubit", ""};
    __catalyst__rt__initialize(nullptr);
    __catalyst__rt__device_init((int8_t *)rtd_lib.c_str(), (int8_t *)rtd_name.c_str(),
                                (int8_t *)rtd_kwargs.c_str(), 1000, false);

    QirArray *qs = __catalyst__rt__qubit_allocate_array(2);

    QUBIT **target = (QUBIT **)__catalyst__rt__array_get_element_ptr_1d(qs, 0);
    QUBIT **ctrls = (QUBIT **)__catalyst__rt__array_get_element_ptr_1d(qs, 1);

    // qp.Hadamard(wires=0)
    __catalyst__qis__Hadamard(*target, NO_MODIFIERS);
    // qp.ControlledPhaseShift(0.6, wires=[0,1])
    __catalyst__qis__ControlledPhaseShift(0.6, *target, *ctrls, NO_MODIFIERS);
    // qp.IsingYY(0.2, wires=[0, 1])
    __catalyst__qis__IsingYY(0.2, *target, *ctrls, NO_MODIFIERS);
    // qp.CRX(0.4, wires=[1,0])
    __catalyst__qis__CRX(0.4, *target, *ctrls, NO_MODIFIERS);

    constexpr size_t n = 1;
    constexpr size_t shots = 1000;

    double buffer[shots * n];
    MemRefT_double_2d result = {buffer, buffer, 0, {shots, n}, {n, 1}};
    __catalyst__qis__Sample(&result, 1, ctrls[0]);

    CHECK(shots == 1000);

    auto obs = __catalyst__qis__NamedObs(ObsId::PauliZ, *ctrls);

    CHECK_THAT(__catalyst__qis__Variance(obs), WithinAbs(0.0, 1e-5));

    __catalyst__rt__qubit_release_array(qs);
    __catalyst__rt__device_release();
    __catalyst__rt__finalize();
}

TEST_CASE("Test NullQubit state vector - 0 qubits", "[NullQubit]") {
    std::unique_ptr<NullQubit> sim = std::make_unique<NullQubit>();

    CHECK(sim->GetNumQubits() == 0);

    std::vector<std::complex<double>> state(1U << sim->GetNumQubits());
    DataView<std::complex<double>, 1> view(state);
    sim->State(view);

    CHECK(view.size() == 1);
    CHECK_THAT(view(0).real(), WithinRel(1.0, 1e-5));
    CHECK_THAT(view(0).imag(), WithinRel(0.0, 1e-5));
}

TEST_CASE("Test NullQubit state vector - 1 qubit", "[NullQubit]") {
    std::unique_ptr<NullQubit> sim = std::make_unique<NullQubit>();

    sim->AllocateQubit();

    CHECK(sim->GetNumQubits() == 1);

    std::vector<std::complex<double>> state(1U << sim->GetNumQubits());
    DataView<std::complex<double>, 1> view(state);
    sim->State(view);

    CHECK(view.size() == 2);
    CHECK_THAT(view(0).real(), WithinRel(1.0, 1e-5));
    CHECK_THAT(view(0).imag(), WithinRel(0.0, 1e-5));
    CHECK_THAT(view(1).real(), WithinRel(0.0, 1e-5));
    CHECK_THAT(view(1).imag(), WithinRel(0.0, 1e-5));
}

TEST_CASE("Test NullQubit state vector - 2 qubits", "[NullQubit]") {
    std::unique_ptr<NullQubit> sim = std::make_unique<NullQubit>();

    sim->AllocateQubit();
    sim->AllocateQubit();

    CHECK(sim->GetNumQubits() == 2);

    std::vector<std::complex<double>> state(1U << sim->GetNumQubits());
    DataView<std::complex<double>, 1> view(state);
    sim->State(view);

    CHECK(view.size() == 4);
    CHECK_THAT(view(0).real(), WithinRel(1.0, 1e-5));
    CHECK_THAT(view(0).imag(), WithinRel(0.0, 1e-5));
    CHECK_THAT(view(1).real(), WithinRel(0.0, 1e-5));
    CHECK_THAT(view(1).imag(), WithinRel(0.0, 1e-5));
    CHECK_THAT(view(2).real(), WithinRel(0.0, 1e-5));
    CHECK_THAT(view(2).imag(), WithinRel(0.0, 1e-5));
    CHECK_THAT(view(3).real(), WithinRel(0.0, 1e-5));
    CHECK_THAT(view(3).imag(), WithinRel(0.0, 1e-5));
}

TEST_CASE("Test NullQubit state vector after ReleaseQubit", "[NullQubit]") {
    std::unique_ptr<NullQubit> sim = std::make_unique<NullQubit>();

    sim->AllocateQubit();
    QubitIdType q1 = sim->AllocateQubit();

    CHECK(sim->GetNumQubits() == 2);

    sim->ReleaseQubit(q1);

    CHECK(sim->GetNumQubits() == 1);

    std::vector<std::complex<double>> state(1U << sim->GetNumQubits());
    DataView<std::complex<double>, 1> view(state);
    sim->State(view);

    CHECK(view.size() == 2);
    CHECK_THAT(view(0).real(), WithinRel(1.0, 1e-5));
    CHECK_THAT(view(0).imag(), WithinRel(0.0, 1e-5));
    CHECK_THAT(view(1).real(), WithinRel(0.0, 1e-5));
    CHECK_THAT(view(1).imag(), WithinRel(0.0, 1e-5));
}

TEST_CASE("Test NullQubit state vector after AllocateQubits", "[NullQubit]") {
    std::unique_ptr<NullQubit> sim = std::make_unique<NullQubit>();

    CHECK(sim->AllocateQubits(0).size() == 0);

    sim->AllocateQubits(2);

    CHECK(sim->GetNumQubits() == 2);

    std::vector<std::complex<double>> state(1U << sim->GetNumQubits());
    DataView<std::complex<double>, 1> view(state);
    sim->State(view);

    CHECK(view.size() == 4);
    CHECK_THAT(view(0).real(), WithinRel(1.0, 1e-5));
    CHECK_THAT(view(0).imag(), WithinRel(0.0, 1e-5));
    CHECK_THAT(view(1).real(), WithinRel(0.0, 1e-5));
    CHECK_THAT(view(1).imag(), WithinRel(0.0, 1e-5));
    CHECK_THAT(view(2).real(), WithinRel(0.0, 1e-5));
    CHECK_THAT(view(2).imag(), WithinRel(0.0, 1e-5));
    CHECK_THAT(view(3).real(), WithinRel(0.0, 1e-5));
    CHECK_THAT(view(3).imag(), WithinRel(0.0, 1e-5));
}

TEST_CASE("Test NullQubit state vector after AllocateQubits and ReleaseQubit", "[NullQubit]") {
    std::unique_ptr<NullQubit> sim = std::make_unique<NullQubit>();

    CHECK(sim->AllocateQubits(0).size() == 0);

    auto &&q = sim->AllocateQubits(2);

    CHECK(sim->GetNumQubits() == 2);

    sim->ReleaseQubit(q[0]);

    CHECK(sim->GetNumQubits() == 1);

    std::vector<std::complex<double>> state(1U << sim->GetNumQubits());
    DataView<std::complex<double>, 1> view(state);
    sim->State(view);

    CHECK(view.size() == 2);
    CHECK_THAT(view(0).real(), WithinRel(1.0, 1e-5));
    CHECK_THAT(view(0).imag(), WithinRel(0.0, 1e-5));
    CHECK_THAT(view(1).real(), WithinRel(0.0, 1e-5));
    CHECK_THAT(view(1).imag(), WithinRel(0.0, 1e-5));
}

TEST_CASE("test AllocateQubits generates a proper std::vector<QubitIdType>", "[NullQubit]") {
    std::size_t num_qubits = 4;
    std::unique_ptr<NullQubit> sim = std::make_unique<NullQubit>();

    CHECK(sim->AllocateQubits(0).size() == 0);

    auto q_vec = sim->AllocateQubits(num_qubits);

    QubitManager qm = QubitManager();
    std::vector<QubitIdType> result(num_qubits);
    std::generate_n(result.begin(), num_qubits, [&, n = 0]() mutable { return qm.Allocate(n++); });

    for (std::size_t nn = 0; nn < num_qubits; nn++) {
        CHECK(q_vec[nn] == result[nn]);
    }
}

TEST_CASE("Test allocation of multiple registers", "[NullQubit]") {
    std::unique_ptr<NullQubit> sim = std::make_unique<NullQubit>();

    auto &&reg1 = sim->AllocateQubits(1);
    auto &&reg2 = sim->AllocateQubits(2);

    CHECK(reg1.size() == 1);
    CHECK(reg2.size() == 2);
    CHECK(sim->GetNumQubits() == 3);
}

TEST_CASE_METHOD(NullQubitRuntimeFixture, "Test insertion of qubit into register", "[NullQubit]") {
    // Allocate register with three qubits, [0, 1, 2]
    QirArray *reg = __catalyst__rt__qubit_allocate_array(3);

    auto reg_vec_before = *reinterpret_cast<std::vector<QubitIdType> *>(reg);

    CHECK(reg_vec_before[0] == 0);
    CHECK(reg_vec_before[1] == 1);
    CHECK(reg_vec_before[2] == 2);

    // Release qubit 1; note that array `reg` is still [0, 1, 2]
    __catalyst__rt__qubit_release(reinterpret_cast<QUBIT *>(reg_vec_before[1]));

    // Allocate an individual qubit; internally it has ID 3
    QUBIT *q = __catalyst__rt__qubit_allocate();

    CHECK(reinterpret_cast<QubitIdType>(q) == 3);

    // Insert the individual qubit (ID: 3) into `reg` at position 1
    // Afterwards, `reg` should be [0, 3, 2]
    __catalyst__rt__array_update_element_1d(reg, 1, reinterpret_cast<QUBIT *>(q));

    auto reg_vec_after = *reinterpret_cast<std::vector<QubitIdType> *>(reg);

    CHECK(reg_vec_after[0] == 0);
    CHECK(reg_vec_after[1] == 3);
    CHECK(reg_vec_after[2] == 2);
}

TEST_CASE_METHOD(NullQubitRuntimeFixture,
                 "Test insertion of qubit from a register into another register", "[NullQubit]") {
    // Allocate two registers
    QirArray *reg1 = __catalyst__rt__qubit_allocate_array(1); // [0]
    QirArray *reg2 = __catalyst__rt__qubit_allocate_array(2); // [1, 2]

    auto reg1_vec = *reinterpret_cast<std::vector<QubitIdType> *>(reg1);

    CHECK(reg1_vec[0] == 0);

    auto reg2_vec = *reinterpret_cast<std::vector<QubitIdType> *>(reg2);

    CHECK(reg2_vec[0] == 1);
    CHECK(reg2_vec[1] == 2);

    // Release qubit 0 (from reg1) and qubit 1 (from reg2)
    __catalyst__rt__qubit_release(reinterpret_cast<QUBIT *>(reg1_vec[0]));
    __catalyst__rt__qubit_release(reinterpret_cast<QUBIT *>(reg2_vec[0]));

    // Extract qubit 2 from position 1 in reg2
    QUBIT **q2 = reinterpret_cast<QUBIT **>(__catalyst__rt__array_get_element_ptr_1d(reg2, 1));

    CHECK(reinterpret_cast<QubitIdType>(*q2) == 2);

    // Insert qubit 2 into position 0 of reg1
    __catalyst__rt__array_update_element_1d(reg1, 0, *q2);

    auto reg1_vec_after = *reinterpret_cast<std::vector<QubitIdType> *>(reg1);

    CHECK(reg1_vec_after[0] == 2);
}

TEST_CASE_METHOD(
    NullQubitRuntimeFixture,
    "Test insertion of qubit into register at position beyond its size throws an exception",
    "[NullQubit]") {
    // Allocate register with three qubits, [0, 1, 2]
    QirArray *reg = __catalyst__rt__qubit_allocate_array(3);

    auto reg_vec_before = *reinterpret_cast<std::vector<QubitIdType> *>(reg);

    // Allocate an individual qubit; internally it has ID 3
    QUBIT *q = __catalyst__rt__qubit_allocate();

    // Insert the individual qubit (ID: 3) into `reg` at position 3
    // This should raise an exception position 3 is beyond the size of the register
    CHECK_THROWS_WITH(__catalyst__rt__array_update_element_1d(reg, 3, reinterpret_cast<QUBIT *>(q)),
                      ContainsSubstring("qubit register does not contain the requested wire"));
}

TEST_CASE("Mix Gate test R(X,Y,Z) num_qubits=4", "[NullQubit]") {
    std::unique_ptr<NullQubit> sim = std::make_unique<NullQubit>();

    std::vector<QubitIdType> Qs = sim->AllocateQubits(4);

    sim->NamedOperation("PauliX", {}, {Qs[0]}, false);

    sim->NamedOperation("RX", {0.123}, {Qs[1]}, false);
    sim->NamedOperation("RY", {0.456}, {Qs[2]}, false);
    sim->NamedOperation("RZ", {0.789}, {Qs[3]}, false);

    std::vector<std::complex<double>> state(1U << sim->GetNumQubits());
    DataView<std::complex<double>, 1> view(state);
    sim->State(view);

    CHECK(view.size() == 16);
    CHECK_THAT(view(0).real(), WithinRel(1.0, 1e-5));
    CHECK_THAT(view(0).imag(), WithinRel(0.0, 1e-5));
}

TEST_CASE("Gate PCPhase num_qubits=3", "[NullQubit]") {
    std::unique_ptr<NullQubit> sim = std::make_unique<NullQubit>();

    std::vector<QubitIdType> Qs = sim->AllocateQubits(3);

    sim->NamedOperation("PCPhase", {0.123, 1}, {Qs[0], Qs[1], Qs[2]}, false);
    sim->NamedOperation("PCPhase", {0.123, 2}, {Qs[1], Qs[2]}, true);

    std::vector<std::complex<double>> state(1U << sim->GetNumQubits());
    DataView<std::complex<double>, 1> view(state);
    sim->State(view);

    CHECK(view.size() == 8);
    CHECK_THAT(view(0).real(), WithinRel(1.0, 1e-5));
    CHECK_THAT(view(0).imag(), WithinRel(0.0, 1e-5));
}

TEST_CASE("Test __catalyst__qis__Gradient_params Op=[Hadamard,RZ,RY,RZ,S,T,ParamShift], "
          "Obs=[X]",
          "[Gradient]") {
    const std::vector<double> param{0.3, 0.7, 0.4};

    std::vector<int64_t> trainParams{0, 1, 2};
    size_t J = trainParams.size();
    double *buffer = new double[J];
    MemRefT_double_1d result = {buffer, buffer, 0, {J}, {1}};
    double *buffer_tp = new double[J];
    MemRefT_double_1d result_tp = {buffer_tp, buffer_tp, 0, {J}, {1}};
    int64_t *buffer_tp_memref = trainParams.data();
    MemRefT_int64_1d tp_memref = {buffer_tp_memref, buffer_tp_memref, 0, {trainParams.size()}, {1}};

    __catalyst__rt__initialize(nullptr);

    const auto [rtd_lib, rtd_name, rtd_kwargs] =
        std::array<std::string, 3>{"null.qubit", "null_qubit", ""};

    __catalyst__rt__device_init((int8_t *)rtd_lib.c_str(), (int8_t *)rtd_name.c_str(),
                                (int8_t *)rtd_kwargs.c_str(), 0, false);

    QUBIT *q0 = __catalyst__rt__qubit_allocate();
    QUBIT *q1 = __catalyst__rt__qubit_allocate();

    __catalyst__rt__toggle_recorder(/* activate_cm */ true);

    __catalyst__qis__Hadamard(q0, NO_MODIFIERS);
    __catalyst__qis__RZ(param[0], q0, NO_MODIFIERS);
    __catalyst__qis__RY(param[1], q0, NO_MODIFIERS);
    __catalyst__qis__RZ(param[2], q0, NO_MODIFIERS);
    __catalyst__qis__S(q0, NO_MODIFIERS);
    __catalyst__qis__T(q0, NO_MODIFIERS);

    auto obs_idx_0 = __catalyst__qis__NamedObs(ObsId::PauliX, q0);

    __catalyst__qis__Expval(obs_idx_0);

    __catalyst__qis__Gradient_params(&tp_memref, 1, &result_tp);

    __catalyst__qis__Gradient(1, &result);

    __catalyst__rt__toggle_recorder(/* activate_cm */ false);

    CHECK_THAT(result_tp.data_aligned[0], WithinAbs(0.0, 1e-5));
    CHECK_THAT(result_tp.data_aligned[1], WithinAbs(0.0, 1e-5));
    CHECK_THAT(result_tp.data_aligned[2], WithinAbs(0.0, 1e-5));

    __catalyst__rt__qubit_release(q1);
    __catalyst__rt__qubit_release(q0);
    __catalyst__rt__device_release();
    __catalyst__rt__finalize();

    delete[] buffer;
    delete[] buffer_tp;
}

TEST_CASE("Test __catalyst__rt__result_get_zero", "[CoreQIS]") {
    __catalyst__rt__initialize(nullptr);

    bool *result = __catalyst__rt__result_get_zero();
    CHECK(*result == false);

    __catalyst__rt__finalize();
}

TEST_CASE("Test __catalyst__rt__print_state", "[CoreQIS]") {
    __catalyst__rt__initialize(nullptr);

    bool *result = __catalyst__rt__result_get_one();
    CHECK(*result == true);

    __catalyst__rt__finalize();
}

TEST_CASE("Test __catalyst__rt__print_state", "[NullQubit]") {
    __catalyst__rt__initialize(nullptr);
    auto [rtd_lib, rtd_name, rtd_kwargs] =
        std::array<std::string, 3>{"null.qubit", "null_qubit", ""};
    __catalyst__rt__device_init((int8_t *)rtd_lib.c_str(), (int8_t *)rtd_name.c_str(),
                                (int8_t *)rtd_kwargs.c_str(), 0, false);

    QirArray *qs = __catalyst__rt__qubit_allocate_array(2);

    // Redirect std::cout to inspect the output
    std::ostringstream oss;
    auto stdoutBuffer = std::cout.rdbuf();
    std::cout.rdbuf(oss.rdbuf());

    __catalyst__rt__print_state();

    // Restore the original buffer
    std::cout.rdbuf(stdoutBuffer);

    CHECK_THAT(oss.str(),
               Catch::Matchers::Equals("State = [\n  (1,0),\n  (0,0),\n  (0,0),\n  (0,0),\n]\n"));

    __catalyst__rt__qubit_release_array(qs);
    __catalyst__rt__device_release();
    __catalyst__rt__finalize();
}

TEST_CASE("Test NullQubit measurement processes with num_qubits=0", "[NullQubit]") {
    std::unique_ptr<NullQubit> sim = std::make_unique<NullQubit>();

    constexpr size_t num_qubits = 0;
    constexpr size_t shots = 100;

    sim->SetDeviceShots(shots);

    SECTION("State") {
        std::vector<std::complex<double>> state(1);
        DataView<std::complex<double>, 1> state_view(state);
        sim->State(state_view);

        CHECK_THAT(state_view(0).real(), WithinAbs(1.0, 1e-5));
        CHECK_THAT(state_view(0).imag(), WithinAbs(0.0, 1e-5));
    }

    SECTION("Probs") {
        std::vector<double> probs(1);
        DataView<double, 1> probs_view(probs);
        sim->Probs(probs_view);

        CHECK_THAT(probs_view(0), WithinAbs(1.0, 1e-5));
    }

    SECTION("PartialProbs") {
        std::vector<double> probs(1);
        DataView<double, 1> probs_view(probs);
        std::vector<QubitIdType> wires;
        sim->PartialProbs(probs_view, wires);

        CHECK_THAT(probs_view(0), WithinAbs(1.0, 1e-5));
    }

    SECTION("Sample") {
        double *_data_aligned = nullptr;
        size_t _offset = 0U;
        size_t _sizes[2] = {shots, num_qubits};
        size_t _strides[2] = {1, 1};

        DataView<double, 2> sample_view(_data_aligned, _offset, _sizes, _strides);
        sim->Sample(sample_view);

        CHECK(sample_view.size() == 0);
    }

    SECTION("PartialSample") {
        double *_data_aligned = nullptr;
        size_t _offset = 0U;
        size_t _sizes[2] = {shots, num_qubits};
        size_t _strides[2] = {1, 1};

        DataView<double, 2> sample_view(_data_aligned, _offset, _sizes, _strides);
        std::vector<QubitIdType> wires;
        sim->PartialSample(sample_view, wires);

        CHECK(sample_view.size() == 0);
    }

    SECTION("Counts") {
        std::vector<int64_t> counts(1);
        DataView<int64_t, 1> counts_view(counts);
        std::vector<double> eigvals(1);
        DataView<double, 1> eigvals_view(eigvals);
        sim->Counts(eigvals_view, counts_view);

        CHECK_THAT(eigvals_view(0), WithinAbs(0.0, 1e-5));
        CHECK(counts_view(0) == shots);
    }

    SECTION("PartialCounts") {
        std::vector<int64_t> counts(1);
        DataView<int64_t, 1> counts_view(counts);
        std::vector<double> eigvals(1);
        DataView<double, 1> eigvals_view(eigvals);
        std::vector<QubitIdType> wires;
        sim->PartialCounts(eigvals_view, counts_view, wires);

        CHECK_THAT(eigvals_view(0), WithinAbs(0.0, 1e-5));
        CHECK(counts_view(0) == shots);
    }
}

TEST_CASE("Test NullQubit measurement processes with num_qubits=1", "[NullQubit]") {
    std::unique_ptr<NullQubit> sim = std::make_unique<NullQubit>();

    constexpr size_t num_qubits = 1;
    constexpr size_t shots = 100;

    sim->SetDeviceShots(shots);

    std::vector<QubitIdType> Qs;
    Qs.reserve(num_qubits);
    Qs.push_back(sim->AllocateQubit());

    SECTION("State") {
        std::vector<std::complex<double>> state(2);
        DataView<std::complex<double>, 1> state_view(state);
        sim->State(state_view);

        CHECK_THAT(state_view(0).real(), WithinAbs(1.0, 1e-5));
        CHECK_THAT(state_view(0).imag(), WithinAbs(0.0, 1e-5));
        CHECK_THAT(state_view(1).real(), WithinAbs(0.0, 1e-5));
        CHECK_THAT(state_view(1).imag(), WithinAbs(0.0, 1e-5));
    }

    SECTION("Probs") {
        std::vector<double> probs(2);
        DataView<double, 1> probs_view(probs);
        sim->Probs(probs_view);

        CHECK_THAT(probs_view(0), WithinAbs(1.0, 1e-5));
        CHECK_THAT(probs_view(1), WithinAbs(0.0, 1e-5));
    }

    SECTION("PartialProbs") {
        std::vector<double> probs(2);
        DataView<double, 1> probs_view(probs);
        std::vector<QubitIdType> wires;
        sim->PartialProbs(probs_view, wires);

        CHECK_THAT(probs_view(0), WithinAbs(1.0, 1e-5));
        CHECK_THAT(probs_view(1), WithinAbs(0.0, 1e-5));
    }

    SECTION("Sample") {
        double _data_aligned[shots * num_qubits];
        size_t _offset = 0U;
        size_t _sizes[2] = {shots, num_qubits};
        size_t _strides[2] = {1, 1};

        DataView<double, 2> sample_view(_data_aligned, _offset, _sizes, _strides);
        sim->Sample(sample_view);

        CHECK(sample_view.size() == shots * num_qubits);
        CHECK(sample_view(0, 0) == 0.0);
    }

    SECTION("PartialSample") {
        double _data_aligned[shots * num_qubits];
        size_t _offset = 0U;
        size_t _sizes[2] = {shots, num_qubits};
        size_t _strides[2] = {1, 1};

        DataView<double, 2> sample_view(_data_aligned, _offset, _sizes, _strides);
        std::vector<QubitIdType> wires;
        sim->PartialSample(sample_view, wires);

        CHECK(sample_view.size() == shots * num_qubits);
        CHECK(sample_view(0, 0) == 0.0);
    }

    SECTION("Counts") {
        std::vector<int64_t> counts(2);
        DataView<int64_t, 1> counts_view(counts);
        std::vector<double> eigvals(2);
        DataView<double, 1> eigvals_view(eigvals);
        sim->Counts(eigvals_view, counts_view);

        CHECK_THAT(eigvals_view(0), WithinAbs(0.0, 1e-5));
        CHECK_THAT(eigvals_view(1), WithinAbs(1.0, 1e-5));
        CHECK(counts_view(0) == shots);
        CHECK(counts_view(1) == 0);
    }

    SECTION("PartialCounts") {
        std::vector<int64_t> counts(2);
        DataView<int64_t, 1> counts_view(counts);
        std::vector<double> eigvals(2);
        DataView<double, 1> eigvals_view(eigvals);
        std::vector<QubitIdType> wires;
        sim->PartialCounts(eigvals_view, counts_view, wires);

        CHECK_THAT(eigvals_view(0), WithinAbs(0.0, 1e-5));
        CHECK_THAT(eigvals_view(1), WithinAbs(1.0, 1e-5));
        CHECK(counts_view(0) == shots);
        CHECK(counts_view(1) == 0);
    }
}

TEST_CASE("Test NullQubit device shots methods", "[NullQubit]") {
    std::unique_ptr<NullQubit> sim = std::make_unique<NullQubit>();

    for (size_t i = 0; i < 3; i++) {
        sim->SetDeviceShots(i);
        CHECK(sim->GetDeviceShots() == i);
    }
}

TEST_CASE("Test NullQubit device resource tracking integration", "[NullQubit]") {
    // The name of the file where the resource usage data is stored
    const std::string RESOURCES_FILENAME = "__pennylane_resources_data.json";

    std::unique_ptr<NullQubit> dummy = std::make_unique<NullQubit>();
    CHECK(dummy->IsTrackingResources() == false);

    std::unique_ptr<NullQubit> sim =
        std::make_unique<NullQubit>("{'track_resources':True, 'resources_filename':'" +
                                    RESOURCES_FILENAME + "', 'compute_depth':True}");

    constexpr size_t shots = 100;
    constexpr size_t num_qubits = 4;
    sim->SetDeviceShots(shots);

    CHECK(sim->IsTrackingResources() == true);

    // Ensure data will be written to the correct place
    CHECK(sim->GetResourcesFilename() == RESOURCES_FILENAME);

    std::vector<QubitIdType> Qs = sim->AllocateQubits(num_qubits);

    // Apply set state operations
    {
        std::vector<std::complex<double>> data = {{0.5, 0.5}, {0.0, 0.0}};
        DataView<std::complex<double>, 1> data_view(data);
        std::vector<QubitIdType> wires = {1};
        sim->SetState(data_view, wires);
    }
    {
        std::vector<int8_t> data = {0};
        DataView<int8_t, 1> data_view(data);
        std::vector<QubitIdType> wires = {0};
        sim->SetBasisState(data_view, wires);
    }

    // Apply named gates to test all possible name modifiers
    sim->NamedOperation("PauliX", {}, {Qs[0]}, false);
    sim->NamedOperation("T", {}, {Qs[0]}, true);
    sim->NamedOperation("S", {}, {Qs[0]}, false, {Qs[2]});
    sim->NamedOperation("S", {0.1}, {Qs[0]}, false, {Qs[1], Qs[2]}, {true, true}, {"some_label"});
    sim->NamedOperation("T", {}, {Qs[0]}, true, {Qs[2]});
    sim->NamedOperation("CNOT", {}, {Qs[0], Qs[1]}, false);

    sim->NamedOperation("PauliRot", {0.5}, {Qs[0], Qs[1]}, false);
    sim->NamedOperation("PauliRot", {M_PI}, {Qs[0], Qs[1], Qs[2]}, false);
    sim->NamedOperation("PauliRot", {M_PI / 2}, {Qs[0]}, false);
    sim->NamedOperation("PauliRot", {M_PI / 4}, {Qs[0], Qs[1]}, false);
    sim->NamedOperation("PauliRot", {2 * M_PI}, {Qs[0]}, false);

    sim->PauliMeasure("XY", {Qs[0], Qs[1]});
    sim->PauliMeasure("XYZ", {Qs[0], Qs[1], Qs[2]});

    // Applying an empty matrix is fine for NullQubit
    sim->MatrixOperation({}, {Qs[0]}, false);
    sim->MatrixOperation({}, {Qs[0]}, false, {Qs[1]});
    sim->MatrixOperation({}, {Qs[0]}, true);
    sim->MatrixOperation({}, {Qs[0]}, true, {Qs[1], Qs[2]});

    // Test adding all types of observables
    auto obs1 = sim->Observable(ObsId::PauliZ, {}, {});
    auto obs2 = sim->Observable(ObsId::PauliX, {}, {});
    sim->Observable(ObsId::PauliY, {}, {});
    sim->Observable(ObsId::Hadamard, {}, {});
    sim->Observable(ObsId::Hermitian, {}, {});
    sim->Observable(ObsId::Identity, {}, {});
    auto obs3 = sim->TensorObservable({obs1, obs2});
    auto obs4 = sim->HamiltonianObservable({}, {obs1, obs2});
    CHECK(obs1 == 1);
    CHECK(obs2 == 2);
    CHECK(obs3 == 7);
    CHECK(obs4 == 8);

    // Test expectation value on each observable type
    sim->Expval(obs1);
    sim->Expval(obs3);
    sim->Expval(obs4);

    sim->Var(obs1);
    sim->Measure(Qs[0], 0);

    // Test analytical measurement types
    {
        std::vector<std::complex<double>> state(1U << sim->GetNumQubits());
        DataView<std::complex<double>, 1> view(state);
        sim->State(view);
    }
    {
        std::vector<double> probs(1);
        DataView<double, 1> probs_view(probs);
        sim->Probs(probs_view);
        sim->PartialProbs(probs_view, {Qs[0], Qs[2]});
    }
    {
        std::vector<int64_t> counts(1);
        DataView<int64_t, 1> counts_view(counts);
        std::vector<double> eigvals(1);
        DataView<double, 1> eigvals_view(eigvals);
        sim->Counts(eigvals_view, counts_view);
        sim->PartialCounts(eigvals_view, counts_view, {Qs[1], Qs[3]});
    }
    {
        double *_data_aligned = nullptr;
        size_t _offset = 0U;
        size_t _sizes[2] = {shots, num_qubits};
        size_t _strides[2] = {1, 1};

        DataView<double, 2> sample_view(_data_aligned, _offset, _sizes, _strides);
        sim->Sample(sample_view);
        sim->PartialSample(sample_view, {Qs[0], Qs[2]});
    }

    sim->ReleaseQubits(Qs);

    // Check no prior steps actually wrote the resource file
    std::ifstream resource_file_r(RESOURCES_FILENAME);
    if (resource_file_r.is_open()) {
        std::remove(RESOURCES_FILENAME.c_str());                            // LCOV_EXCL_LINE
        FAIL("Resource file should not exist before releasing the device"); // LCOV_EXCL_LINE
    }

    sim.reset(); // Destroy the device to trigger writing the resource data

    // The destruction of the device should cause the file to be written
    resource_file_r.open(RESOURCES_FILENAME);
    CHECK(resource_file_r.is_open()); // fail-fast if file failed to create

    std::vector<std::string> resource_names = {
        "PauliX",
        "C(Adjoint(T))",
        "Adjoint(T)",
        "C(S)",
        "2C(S)",
        "CNOT",
        "PauliRot-Phi-w2",
        "PauliRot-pi-w3",
        "PauliRot-pi/2-w1",
        "PauliRot-pi/4-w2",
        "PauliRot-identity-w1",
        "PauliMeasure-w2",
        "PauliMeasure-w3",
        "Adjoint(ControlledQubitUnitary)",
        "ControlledQubitUnitary",
        "Adjoint(QubitUnitary)",
        "QubitUnitary",
        "StatePrep",
        "BasisState",
    };

    std::vector<std::string> measurement_names = {"expval(PauliZ)",
                                                  "expval(Prod(num_terms=2))",
                                                  "expval(Hamiltonian(num_terms=2))",
                                                  "var(PauliZ)",
                                                  "MidMeasure",
                                                  "state(all wires)",
                                                  "probs(all wires)",
                                                  "probs(2 wires)",
                                                  "counts(all wires)",
                                                  "counts(2 wires)",
                                                  "sample(all wires)",
                                                  "sample(2 wires)"};

    // Read full Json, check if num_wires and num_gates are correct
    std::string full_json;
    while (resource_file_r) {
        std::string line;
        std::getline(resource_file_r, line);
        if (line.find("num_wires") != std::string::npos) {
            CHECK(line.find("4") != std::string::npos);
        }
        if (line.find("num_gates") != std::string::npos) {
            CHECK(line.find("19") != std::string::npos);
        }
        if (line.find("depth") != std::string::npos) {
            CHECK(line.find("18") != std::string::npos);
        }
        full_json += line + "\n";
    }
    resource_file_r.close();

    // Ensure all expected fields are present
    CHECK(full_json.find("num_wires") != std::string::npos);
    CHECK(full_json.find("num_gates") != std::string::npos);
    CHECK(full_json.find("depth") != std::string::npos);
    for (const auto &name : resource_names) {
        // Check that all operations applied are present in the data
        CHECK(full_json.find(name) != std::string::npos);
    }
    for (const auto &name : measurement_names) {
        // Check that all measurements applied are present in the data
        CHECK(full_json.find(name) != std::string::npos);
    }

    std::remove(RESOURCES_FILENAME.c_str()); // Remove the file automatically created by the device
}

TEST_CASE("Test __catalyst__rt__random_double with a seeded runtime", "[CoreQIS]") {
    uint32_t seed = 42;

    __catalyst__rt__initialize(&seed);
    std::vector<double> first_draw;
    for (size_t i = 0; i < 10; i++) {
        double value = __catalyst__rt__random_double();
        CHECK(value >= 0.0);
        CHECK(value < 1.0);
        first_draw.push_back(value);
    }
    __catalyst__rt__finalize();

    // Same seed: the folding PRNG stream must be reproducible.
    __catalyst__rt__initialize(&seed);
    for (size_t i = 0; i < 10; i++) {
        CHECK(__catalyst__rt__random_double() == first_draw[i]);
    }
    __catalyst__rt__finalize();

    // Different seed: the stream should differ.
    uint32_t other_seed = 43;
    __catalyst__rt__initialize(&other_seed);
    bool all_equal = true;
    for (size_t i = 0; i < 10; i++) {
        all_equal &= (__catalyst__rt__random_double() == first_draw[i]);
    }
    CHECK(!all_equal);
    __catalyst__rt__finalize();
}

TEST_CASE("Test __catalyst__rt__random_double with an unseeded runtime", "[CoreQIS]") {
    __catalyst__rt__initialize(nullptr);
    for (size_t i = 0; i < 10; i++) {
        double value = __catalyst__rt__random_double();
        CHECK(value >= 0.0);
        CHECK(value < 1.0);
    }
    __catalyst__rt__finalize();
}

TEST_CASE("Test __catalyst__rt__random_double before initialization", "[CoreQIS]") {
    REQUIRE_THROWS_WITH(
        __catalyst__rt__random_double(),
        ContainsSubstring("Invalid use of the global driver before initialization"));
}

TEST_CASE_METHOD(NullQubitRuntimeFixture, "Test null qubit provides the delegated extensions",
                 "[NullQubit][DeviceExtensions]") {
    std::string delegated{"Delegated"};
    std::string gadget{"Gadget"};
    std::string records{"Records"};
    REQUIRE_NOTHROW(__catalyst__rt__device_require((int8_t *)delegated.c_str(), 1));
    REQUIRE_NOTHROW(__catalyst__rt__device_require((int8_t *)gadget.c_str(), 1));
    REQUIRE_THROWS_WITH(__catalyst__rt__device_require((int8_t *)delegated.c_str(), 2),
                        ContainsSubstring("needs the device extension Delegated >= 2") &&
                            ContainsSubstring("device NullQubit (device ABI 1)"));
    REQUIRE_THROWS_WITH(__catalyst__rt__device_require((int8_t *)records.c_str(), 1),
                        ContainsSubstring("needs the device extension Records >= 1"));

    // A negated Pauli measurement reads as true, as it does on a device without the table.
    QirArray *reg = __catalyst__rt__qubit_allocate_array(1);
    auto reg_vec = *reinterpret_cast<std::vector<QubitIdType> *>(reg);
    CHECK(*__catalyst__qis__PauliMeasure("Z", true, nullptr, false, true, -1, 1, reg_vec[0]) ==
          true);
    CHECK(*__catalyst__qis__PauliMeasure("Z", false, nullptr, false, true, -1, 1, reg_vec[0]) ==
          false);

    NullQubit device("{}");
    CHECK(device.QueryInterface("Delegated", 1) != nullptr);
    CHECK(device.QueryInterface("Delegated", 2) == nullptr);
    CHECK(device.QueryInterface("Noise", 1) == nullptr);
}

TEST_CASE_METHOD(NullQubitRuntimeFixture, "Test null qubit runs a delegated program",
                 "[NullQubit][DeviceExtensions]") {
    QirArray *reg = __catalyst__rt__qubit_allocate_array(2);
    auto reg_vec = *reinterpret_cast<std::vector<QubitIdType> *>(reg);

    __catalyst__qis__BeginDelegatedProgram(CATALYST_POSTSELECT_FILL_SHOTS);
    RESULT *m0 =
        __catalyst__qis__PauliMeasure("ZZ", true, "ZZ", true, true, 1, 2, reg_vec[0], reg_vec[1]);
    RESULT *m1 = __catalyst__qis__Measure(reinterpret_cast<QUBIT *>(reg_vec[0]), -1);
    RESULT *c = __catalyst__qis__ResultXor(m0, __catalyst__qis__ResultNot(m1));
    __catalyst__qis__PushPredicate(c);
    __catalyst__qis__PauliRot("X", M_PI, nullptr, true, 1, reg_vec[1]);
    __catalyst__qis__PopPredicate();
    RESULT *s = __catalyst__qis__ResultSelect(c, m0, __catalyst__qis__ResultConstant(true));
    __catalyst__qis__ReleaseResult(s);

    __catalyst__qis__BeginGadget("XZ", M_PI / 4, CATALYST_GADGET_VERIFIED, 2, reg_vec[0],
                                 reg_vec[1]);
    __catalyst__qis__EndGadget();
    REQUIRE_THROWS_WITH(__catalyst__qis__BeginGadget("XZ", M_PI / 4, 0, 1, reg_vec[0]),
                        ContainsSubstring("length of the pauli string"));
    REQUIRE_THROWS_WITH(__catalyst__qis__BeginDelegatedProgram(7),
                        ContainsSubstring("Invalid postselection mode"));
}
