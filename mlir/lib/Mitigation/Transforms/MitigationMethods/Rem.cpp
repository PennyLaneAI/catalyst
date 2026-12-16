// Copyright 2025-2026 Haiqu, Inc.

// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at

//     http://www.apache.org/licenses/LICENSE-2.0

// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "Rem.hpp"

#include "llvm/Support/Casting.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Types.h"

#include "Catalyst/Utils/CallGraph.h"

// Quantum dialect types and ops
#include "Quantum/IR/QuantumOps.h"

#define DEBUG_TYPE "mitigation-rem"

using namespace mlir;

namespace catalyst {
namespace mitigation {

namespace {

// Emit one calibration circuit as a qnode function of its own, named after the
// user callee, and return it (or the one emitted for an earlier rem op on the
// same callee). It reuses the callee's `quantum.device` attributes verbatim (so
// it inherits the same noise channel) and, when `applyPauliX` is true, applies a
// PauliX gate on every qubit before compbasis to produce the all-ones basis state.
func::FuncOp getOrInsertCalibrationCircuit(PatternRewriter &rewriter, Location loc,
                                           func::FuncOp calleeOp, RankedTensorType tensorTyF64,
                                           RankedTensorType tensorTyI64, bool applyPauliX) {
    const char *tag = applyPauliX ? "rem_ones" : "rem_zeros";

    std::string calibrationName = calleeOp.getSymName().str() + "." + tag;
    if (auto calibrationOp = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
            calleeOp, rewriter.getStringAttr(calibrationName))) {
        return calibrationOp;
    }

    const int64_t qubitCount =
        (*calleeOp.getOps<quantum::AllocOp>().begin()).getNqubitsAttr().value_or(0);
    quantum::DeviceInitOp deviceInitOp = *(calleeOp.getOps<quantum::DeviceInitOp>().begin());
    Operation *shots = deviceInitOp.getShots().getDefiningOp();
    StringAttr lib = deviceInitOp.getLibAttr();
    StringAttr name = deviceInitOp.getDeviceNameAttr();
    StringAttr kwargs = deviceInitOp.getKwargsAttr();

    Operation *measurementProcess =
        (*calleeOp.getOps<quantum::MeasurementProcess>().begin()).getOperation();
    // Counts return their i64 counts tensor, probs and samples an f64 tensor.
    Type resultType = isa<quantum::CountsOp>(measurementProcess) ? tensorTyI64 : tensorTyF64;

    PatternRewriter::InsertionGuard insertGuard(rewriter);
    rewriter.setInsertionPointToEnd(calleeOp->getParentOfType<ModuleOp>().getBody());
    auto calibrationOp = func::FuncOp::create(rewriter, loc, calibrationName,
                                              rewriter.getFunctionType({}, resultType));
    calibrationOp->setDiscardableAttrs(calleeOp->getDiscardableAttrDictionary());
    rewriter.setInsertionPointToStart(calibrationOp.addEntryBlock());

    Operation *shotsLocal = shots->clone();
    rewriter.insert(shotsLocal);
    auto devInit =
        quantum::DeviceInitOp::create(rewriter, loc, shotsLocal->getResult(0), lib, name, kwargs);
    LLVM_DEBUG(llvm::dbgs() << "[mitigation.rem] quantum.device initialization (" << tag
                            << ") OK, op=" << devInit << "\n");

    IntegerAttr qubitCountAttr = rewriter.getI64IntegerAttr(qubitCount);
    Value numberQubitsValue = arith::ConstantOp::create(rewriter, loc, qubitCountAttr);
    Type qregType = quantum::QuregType::get(rewriter.getContext());
    auto qreg =
        quantum::AllocOp::create(rewriter, loc, qregType, numberQubitsValue, qubitCountAttr);
    LLVM_DEBUG(llvm::dbgs() << "[mitigation.rem] quantum.alloc (" << tag
                            << ") addition OK, op=" << qreg << "\n");

    Value currentQreg = qreg.getResult();
    if (applyPauliX) {
        // For each qubit: extract -> PauliX -> insert. Each insert produces a
        // fresh register SSA Value so the chain threads correctly.
        for (int64_t i = 0; i < qubitCount; ++i) {
            auto idxAttr = rewriter.getI64IntegerAttr(i);
            auto extracted =
                quantum::ExtractOp::create(rewriter, loc, rewriter.getType<quantum::QubitType>(),
                                           currentQreg, nullptr, idxAttr);
            auto xgate = quantum::CustomOp::create(rewriter, loc, /*gate_name=*/"PauliX",
                                                   mlir::ValueRange({extracted.getResult()}));
            auto inserted = quantum::InsertOp::create(rewriter, loc, qreg.getType(), currentQreg,
                                                      nullptr, idxAttr, xgate.getResult(0));
            currentQreg = inserted.getResult();
        }
    }

    Type obsType = ::catalyst::quantum::ObservableType::get(rewriter.getContext());
    auto compbasis = quantum::ComputationalBasisOp::create(rewriter, loc, TypeRange{obsType},
                                                           ValueRange{}, currentQreg);
    LLVM_DEBUG(llvm::dbgs() << "[mitigation.rem] quantum.compbasis (" << tag
                            << ") addition OK, op=" << compbasis << "\n");

    ValueRange calibratedResult;
    if (isa<quantum::ProbsOp>(measurementProcess)) {
        auto insertedMP = quantum::ProbsOp::create(rewriter, loc, TypeRange{tensorTyF64},
                                                   compbasis.getResult(), Value(), Value());
        LLVM_DEBUG(llvm::dbgs() << "[mitigation.rem] quantum.probs (" << tag
                                << ") addition OK, op=" << insertedMP << "\n");
        calibratedResult = insertedMP->getResults();
    } else if (isa<quantum::CountsOp>(measurementProcess)) {
        auto insertedMP =
            quantum::CountsOp::create(rewriter, loc, TypeRange{tensorTyF64, tensorTyI64},
                                      compbasis.getResult(), Value(), Value(), Value());
        LLVM_DEBUG(llvm::dbgs() << "[mitigation.rem] quantum.counts (" << tag
                                << ") addition OK, op=" << insertedMP << "\n");
        // Drop the eigvals half; only the counts tensor feeds calibration.
        calibratedResult = insertedMP->getResults().drop_front();
    } else if (isa<quantum::SampleOp>(measurementProcess)) {
        auto insertedMP = quantum::SampleOp::create(rewriter, loc, TypeRange{tensorTyF64},
                                                    compbasis.getResult(), ValueRange{}, Value());
        LLVM_DEBUG(llvm::dbgs() << "[mitigation.rem] quantum.sample (" << tag
                                << ") addition OK, op=" << insertedMP << "\n");
        // Return the f64 samples, the type of the rem op's zeros/ones results. The
        // callee's post-processing of its own samples (the conversion to integers)
        // is not cloned: its types follow the wires the callee measures, which can
        // differ from the calibrated ones, and the REM post-processing converts
        // the calibration samples itself.
        calibratedResult = insertedMP->getResults();
    } else {
        // matchAndRewrite emits an error for any other measurement process before creating IR.
        llvm_unreachable("unsupported measurement process in the REM calibration circuit");
    }

    auto dealloc = quantum::DeallocOp::create(rewriter, loc, currentQreg);
    LLVM_DEBUG(llvm::dbgs() << "[mitigation.rem] quantum.dealloc (" << tag
                            << ") addition OK, op=" << dealloc << "\n");
    auto deinit = quantum::DeviceReleaseOp::create(rewriter, loc);
    LLVM_DEBUG(llvm::dbgs() << "[mitigation.rem] quantum.deinit (" << tag
                            << ") addition OK, op=" << deinit << "\n");
    func::ReturnOp::create(rewriter, loc, calibratedResult);
    return calibrationOp;
}

} // namespace

LogicalResult RemLowering::matchAndRewrite(mitigation::RemOp op, PatternRewriter &rewriter) const {
    // The Rem lowering will produce three groups of results:
    //  1) the original callee results
    //  2) probabilities from an all-zeroes calibration circuit
    //  3) probabilities from an all-ones calibration circuit
    Location loc = op.getLoc();

    auto runCalibration = op.getRunCalibrationAttr();
    LLVM_DEBUG({
        llvm::dbgs() << "[mitigation.rem] runCalibration: " << runCalibration << "\n";
        for (auto v : op.getResultTypes()) {
            llvm::dbgs() << "[mitigation.rem] Result type: " << v << "\n";
        }
    });
    // Resolve callee
    func::FuncOp calleeOp =
        SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(op, op.getCalleeAttr());
    if (!calleeOp) {
        return op.emitOpError("cannot resolve callee ") << op.getCalleeAttr();
    }

    const bool doCalib = runCalibration.getValue();
    if (!doCalib) {
        LLVM_DEBUG(
            llvm::dbgs() << "[mitigation.rem] doCalibration == false, replacing RemOp with wrapped "
                            "callee circuit function call..."
                         << "\n");
        // The zeros/ones result groups are empty variadics when doCalib is false,
        // so the op is replaced by only the callee's SSA values.
        auto callOp = func::CallOp::create(rewriter, loc, calleeOp, op.getArgs());
        rewriter.replaceOp(op, callOp.getResults());
        return success();
    }

    // The checks below emit an error and return before any IR is created: a pattern that fails
    // must leave the IR unchanged. MitigationLoweringPass then fails because the op is left.

    // Determine quantum device information, specifically number of qubits and shots.
    // Get the number of qubits from quantum.alloc operation inside callee function (FuncOp).
    auto qubitCountAttr = (*calleeOp.getOps<quantum::AllocOp>().begin()).getNqubitsAttr();
    // Check for dynamic number of qubits (not supported currently)
    if (!qubitCountAttr) {
        return op.emitOpError("dynamic number of qubits in callee ")
               << op.getCalleeAttr() << " not supported currently";
    }
    const int64_t qubitCount = qubitCountAttr.value_or(0);
    // Check for non-zero wires
    if (qubitCount == 0) {
        return op.emitOpError("invalid number of wires: ")
               << qubitCount << " in callee " << op.getCalleeAttr();
    }
    // Get the device using quantom.device operation  inside callee function (FuncOp)
    quantum::DeviceInitOp deviceInitOp = *(calleeOp.getOps<quantum::DeviceInitOp>().begin());
    // shots value could be a result of some operation, and not just a literal value, which is why
    // pointer to the operation is stored
    Operation *shots = deviceInitOp.getShots().getDefiningOp();
    LLVM_DEBUG(llvm::dbgs() << "[mitigation.rem] qubitCount: " << qubitCount
                            << ", shots: " << *shots << ", lib: " << deviceInitOp.getLibAttr()
                            << ", name: " << deviceInitOp.getDeviceNameAttr() << ", kwargs"
                            << deviceInitOp.getKwargsAttr() << "\n");

    // check for MP type: Sample, Probs or Counts
    auto measurementProcesses = calleeOp.getOps<quantum::MeasurementProcess>();
    if (measurementProcesses.empty()) {
        return op.emitOpError("no valid MP found in callee ") << op.getCalleeAttr();
    }
    Operation *measurementProcess = (*measurementProcesses.begin()).getOperation();
    LLVM_DEBUG(llvm::dbgs() << "[mitigation.rem] MP name: " << measurementProcess->getName()
                            << "\n");

    // pre-compute MP and attribute-dependent values
    RankedTensorType tensorTyI64;
    RankedTensorType tensorTyF64;
    if (isa<quantum::ProbsOp, quantum::CountsOp>(measurementProcess)) {
        // avoid undefined behaviour due to integer overflow
        if (qubitCount >= 63) {
            // in practice, due to exponential memory growth, users will
            // OOM much earlier, at < 30 qubits
            return op.emitOpError("qubit count ")
                   << qubitCount << " exceeds maximum simulated register size (62 qubits)";
        }
        const int64_t calibrationTensorShape = static_cast<int64_t>(1ULL << qubitCount);
        tensorTyF64 = RankedTensorType::get({calibrationTensorShape}, rewriter.getF64Type());
        tensorTyI64 = RankedTensorType::get({calibrationTensorShape}, rewriter.getI64Type());
    } else if (isa<quantum::SampleOp>(measurementProcess)) {
        auto shotsConstOp = llvm::dyn_cast<arith::ConstantOp>(shots);
        // shots must be a compile-time arith.constant with a non-zero value. (dynamic shots not
        // supported)
        if (!shotsConstOp) {
            return op.emitOpError("dynamic number of shots not supported currently");
        }
        auto shotsAttr = llvm::dyn_cast_if_present<IntegerAttr>(
            shotsConstOp.getValue()); // same as shots->getAttrOfType<IntegerAttr>("value");
        if (!shotsAttr || shotsAttr.getInt() <= 0) {
            return op.emitOpError("shots constant missing non-zero integer value, sample MP not "
                                  "supported for analytic simulation (shots must be > 0)");
        }
        const int64_t shotCount = shotsAttr.getInt();
        LLVM_DEBUG(llvm::dbgs()
                   << "[mitigation.rem] Shots is a arth.constant op, shots known at compile time: "
                   << shotCount << "\n");
        tensorTyI64 = RankedTensorType::get({shotCount, qubitCount}, rewriter.getI64Type());
        tensorTyF64 = RankedTensorType::get({shotCount, qubitCount}, rewriter.getF64Type());
    } else {
        return op.emitOpError("supported measurement processes are quantum.counts, quantum.probs "
                              "and quantum.sample, ")
               << measurementProcess->getName() << " is not supported";
    }

    LLVM_DEBUG(llvm::dbgs()
               << "[mitigation.rem] doCalibration == true, start adding all-zeroes and all-ones "
                  "circuits..."
               << "\n");

    // Call the original callee
    SmallVector<Value> callArgs(op.getArgs().begin(), op.getArgs().end());
    auto callOp = func::CallOp::create(rewriter, loc, calleeOp, callArgs);

    auto results = callOp.getResults();
    // Declare vector of SSA Values representing the total result (callee results + two calibration
    // circuit results, or zero-tensors if no calibration is present)
    SmallVector<Value> completeResults;
    // The type (and shape is part of it) of the return value is known, and we know that we have 3
    // times as many Value objects (because of zeros and ones calibration circuits)
    completeResults.reserve(results.size() * 3);

    func::FuncOp zerosCircuitOp = getOrInsertCalibrationCircuit(
        rewriter, loc, calleeOp, tensorTyF64, tensorTyI64, /*applyPauliX=*/false);
    func::FuncOp onesCircuitOp = getOrInsertCalibrationCircuit(rewriter, loc, calleeOp, tensorTyF64,
                                                               tensorTyI64, /*applyPauliX=*/true);
    ValueRange calibratedZeroResult =
        func::CallOp::create(rewriter, loc, zerosCircuitOp, ValueRange{}).getResults();
    ValueRange calibratedOnesResult =
        func::CallOp::create(rewriter, loc, onesCircuitOp, ValueRange{}).getResults();

    // 1) original callee results
    for (Value v : results) {
        completeResults.push_back(v);
    }
    // 2) zeros calibration result
    completeResults.push_back(*calibratedZeroResult.begin());
    // 3) ones calibration result
    completeResults.push_back(*calibratedOnesResult.begin());

    rewriter.replaceOp(op, completeResults);
    return success();
}

void populateRemLoweringPatterns(RewritePatternSet &patterns) {
    patterns.add<RemLowering>(patterns.getContext());
}

} // namespace mitigation
} // namespace catalyst
