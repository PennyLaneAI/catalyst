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

#include "TrackingQuantumDevice.hpp"

#include <algorithm>
#include <exception>
#include <filesystem>
#include <iterator>
#include <system_error>

#include "ResourceTracker.hpp"
#include "Utils.hpp"

namespace Catalyst::Runtime {

TrackingQuantumDevice::TrackingQuantumDevice(std::unique_ptr<QuantumDevice> inner,
                                             const std::string &tracking_file)
    : inner_(std::move(inner)), tracker_(std::make_unique<ResourceTracker>()) {
    RT_FAIL_IF(!inner_, "TrackingQuantumDevice requires an inner device");
    RT_FAIL_IF(tracking_file.empty(), "TrackingQuantumDevice requires a non-empty tracking file");
    // ResourceTracker::WriteOut creates the file exclusively, so a leftover file from a previous
    // execution would make the write fail. The path is explicitly chosen by the user, so each
    // execution replaces it.
    std::error_code remove_error;
    std::filesystem::remove(tracking_file, remove_error);
    tracker_->SetResourcesFilename(tracking_file);
    tracker_->SetComputeDepth(true);
}

TrackingQuantumDevice::~TrackingQuantumDevice() {
    // A throw here would escape a noexcept destructor and abort the whole process.
    try {
        tracker_->WriteOut();
    } catch (const std::exception &e) {
        RT_WARN(e.what());
    } catch (...) {
        RT_WARN("Unknown error while writing tracked device resources");
    }
}

auto TrackingQuantumDevice::rawObservable(ObsIdType id) const -> ObsIdType {
    auto it = raw_observable_ids_.find(id);
    return it == raw_observable_ids_.end() ? id : it->second;
}

auto TrackingQuantumDevice::trackedObservable(ObsIdType id) const -> ObsIdType {
    auto it = tracked_observable_ids_.find(id);
    return it == tracked_observable_ids_.end() ? id : it->second;
}

auto TrackingQuantumDevice::registerObservable(ObsIdType raw_id, ObsIdType tracked_id)
    -> ObsIdType {
    const auto id = next_observable_id_++;
    raw_observable_ids_[id] = raw_id;
    tracked_observable_ids_[id] = tracked_id;
    return id;
}

auto TrackingQuantumDevice::AllocateQubits(size_t num_qubits) -> std::vector<QubitIdType> {
    auto qubits = inner_->AllocateQubits(num_qubits);
    for (auto qubit : qubits) {
        tracker_->AllocateQubit(qubit);
    }
    return qubits;
}

void TrackingQuantumDevice::ReleaseQubits(const std::vector<QubitIdType> &qubits) {
    inner_->ReleaseQubits(qubits);
    for (auto qubit : qubits) {
        tracker_->ReleaseQubit(qubit);
    }
}

auto TrackingQuantumDevice::GetNumQubits() const -> size_t { return inner_->GetNumQubits(); }

auto TrackingQuantumDevice::AllocateQubit() -> QubitIdType {
    auto qubit = inner_->AllocateQubit();
    tracker_->AllocateQubit(qubit);
    return qubit;
}

void TrackingQuantumDevice::ReleaseQubit(QubitIdType qubit) {
    inner_->ReleaseQubit(qubit);
    tracker_->ReleaseQubit(qubit);
}

void TrackingQuantumDevice::SetDeviceShots(size_t shots) { inner_->SetDeviceShots(shots); }

auto TrackingQuantumDevice::GetDeviceShots() const -> size_t { return inner_->GetDeviceShots(); }

void TrackingQuantumDevice::SetDevicePRNG(std::mt19937 *gen) { inner_->SetDevicePRNG(gen); }

void TrackingQuantumDevice::NamedOperation(const std::string &name,
                                           const std::vector<double> &params,
                                           const std::vector<QubitIdType> &wires, bool inverse,
                                           const std::vector<QubitIdType> &controlled_wires,
                                           const std::vector<bool> &controlled_values,
                                           const std::vector<std::string> &optional_params) {
    inner_->NamedOperation(name, params, wires, inverse, controlled_wires, controlled_values,
                           optional_params);
    std::string tracked_name = name;
    if (name == "PauliRot" && !params.empty()) {
        tracked_name = classifyPauliRotAngle(params[0]) + "-w" + std::to_string(wires.size());
    }
    tracker_->NamedOperation(tracked_name, inverse, wires, controlled_wires);
}

auto TrackingQuantumDevice::Measure(QubitIdType wire, std::optional<int32_t> postselect) -> Result {
    auto result = inner_->Measure(wire, postselect);
    tracker_->MidMeasurement();
    return result;
}

void TrackingQuantumDevice::MatrixOperation(const std::vector<std::complex<double>> &matrix,
                                            const std::vector<QubitIdType> &wires, bool inverse,
                                            const std::vector<QubitIdType> &controlled_wires,
                                            const std::vector<bool> &controlled_values) {
    inner_->MatrixOperation(matrix, wires, inverse, controlled_wires, controlled_values);
    tracker_->MatrixOperation(inverse, wires, controlled_wires);
}

void TrackingQuantumDevice::SetBasisState(DataView<int8_t, 1> &n, std::vector<QubitIdType> &wires) {
    inner_->SetBasisState(n, wires);
    tracker_->SetBasisState(wires);
}

void TrackingQuantumDevice::SetState(DataView<std::complex<double>, 1> &state,
                                     std::vector<QubitIdType> &wires) {
    inner_->SetState(state, wires);
    tracker_->SetState(wires);
}

auto TrackingQuantumDevice::Observable(ObsId id, const std::vector<std::complex<double>> &matrix,
                                       const std::vector<QubitIdType> &wires) -> ObsIdType {
    auto raw_id = inner_->Observable(id, matrix, wires);
    return registerObservable(raw_id, tracker_->Observable(id));
}

auto TrackingQuantumDevice::TensorObservable(const std::vector<ObsIdType> &obs) -> ObsIdType {
    std::vector<ObsIdType> raw_obs;
    raw_obs.reserve(obs.size());
    std::transform(obs.begin(), obs.end(), std::back_inserter(raw_obs),
                   [this](ObsIdType id) { return rawObservable(id); });
    auto raw_id = inner_->TensorObservable(raw_obs);
    return registerObservable(raw_id, tracker_->CombinedObservable("Prod", obs.size()));
}

auto TrackingQuantumDevice::HamiltonianObservable(const std::vector<double> &coeffs,
                                                  const std::vector<ObsIdType> &obs) -> ObsIdType {
    std::vector<ObsIdType> raw_obs;
    raw_obs.reserve(obs.size());
    std::transform(obs.begin(), obs.end(), std::back_inserter(raw_obs),
                   [this](ObsIdType id) { return rawObservable(id); });
    auto raw_id = inner_->HamiltonianObservable(coeffs, raw_obs);
    return registerObservable(raw_id, tracker_->CombinedObservable("Hamiltonian", obs.size()));
}

void TrackingQuantumDevice::Sample(DataView<double, 2> &samples) {
    inner_->Sample(samples);
    tracker_->AnalyticalMeasurement("sample", "all");
}

void TrackingQuantumDevice::PartialSample(DataView<double, 2> &samples,
                                          const std::vector<QubitIdType> &wires) {
    inner_->PartialSample(samples, wires);
    tracker_->AnalyticalMeasurement("sample", std::to_string(wires.size()));
}

void TrackingQuantumDevice::Counts(DataView<double, 1> &eigvals, DataView<int64_t, 1> &counts) {
    inner_->Counts(eigvals, counts);
    tracker_->AnalyticalMeasurement("counts", "all");
}

void TrackingQuantumDevice::PartialCounts(DataView<double, 1> &eigvals,
                                          DataView<int64_t, 1> &counts,
                                          const std::vector<QubitIdType> &wires) {
    inner_->PartialCounts(eigvals, counts, wires);
    tracker_->AnalyticalMeasurement("counts", std::to_string(wires.size()));
}

void TrackingQuantumDevice::Probs(DataView<double, 1> &probs) {
    inner_->Probs(probs);
    tracker_->AnalyticalMeasurement("probs", "all");
}

void TrackingQuantumDevice::PartialProbs(DataView<double, 1> &probs,
                                         const std::vector<QubitIdType> &wires) {
    inner_->PartialProbs(probs, wires);
    tracker_->AnalyticalMeasurement("probs", std::to_string(wires.size()));
}

auto TrackingQuantumDevice::Expval(ObsIdType obsKey) -> double {
    auto result = inner_->Expval(rawObservable(obsKey));
    tracker_->ObsMeasurement("expval", trackedObservable(obsKey));
    return result;
}

auto TrackingQuantumDevice::Var(ObsIdType obsKey) -> double {
    auto result = inner_->Var(rawObservable(obsKey));
    tracker_->ObsMeasurement("var", trackedObservable(obsKey));
    return result;
}

void TrackingQuantumDevice::State(DataView<std::complex<double>, 1> &state) {
    inner_->State(state);
    tracker_->AnalyticalMeasurement("state", "all");
}

auto TrackingQuantumDevice::PauliMeasure(const std::string &pauli_word,
                                         const std::vector<QubitIdType> &wires) -> Result {
    auto result = inner_->PauliMeasure(pauli_word, wires);
    tracker_->PauliMeasure("PauliMeasure-w" + std::to_string(wires.size()), wires);
    return result;
}

void TrackingQuantumDevice::Gradient(std::vector<DataView<double, 1>> &gradients,
                                     const std::vector<size_t> &trainParams) {
    inner_->Gradient(gradients, trainParams);
}

void TrackingQuantumDevice::StartTapeRecording() { inner_->StartTapeRecording(); }

void TrackingQuantumDevice::StopTapeRecording() { inner_->StopTapeRecording(); }

} // namespace Catalyst::Runtime
