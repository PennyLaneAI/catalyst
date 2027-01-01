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

#include "nanobind/nanobind.h"
#include "nanobind/stl/string.h" // for type conversion

#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <string>
#include <utility>

#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/Twine.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/DebugLog.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Types.h"
#include "mlir/Support/DebugStringHelper.h"

#include "Quantum/IR/QuantumAttrDefs.h"
#include "Quantum/Transforms/QPDLoader.h"

#include "PythonDriverUtils.hpp"
#include "StringConstants.h"
#include "longobject.h"
#include "pyerrors.h"
#include "pytypedefs.h"

#define DEBUG_TYPE "[QPD] "

namespace nb = nanobind;

namespace {

// The dicts below are built in operand order (Python dicts keep insertion order), which the
// frontend uses as the operand layout of the rules it compiles. Do not reorder them.
static nb::dict getPyvalFromDynamicShape(const catalyst::quantum::DynamicShape &dynamicShape) {
    nb::dict name_to_shape;
    for (const auto &[name, types] : dynamicShape) {
        nb::list pyTypes;
        for (auto type : types) {
            if (!type) {
                continue;
            }
            std::string typestr;
            llvm::raw_string_ostream ss(typestr);
            type.print(ss);
            pyTypes.append(typestr);
        }
        name_to_shape[nb::str(name.c_str())] = pyTypes;
    }
    return name_to_shape;
}

static nb::dict getPyvalFromWireLens(const catalyst::quantum::WireLens &wireLens) {
    nb::dict dict;
    for (const auto &[name, len] : wireLens) {
        dict[nb::str(name.c_str())] = len;
    }
    return dict;
}

// Read an integer the way MLIR's own printer does, so a value that crosses into the frontend and is
// printed back into a graphOpId keeps the spelling it arrived with: unsigned types zero-extend,
// while signed and signless ones sign-extend (a signless negative prints as `-5:i64`).
static nb::object getPyvalFromAPInt(const llvm::APInt &value, bool isUnsigned) {
    // APInt only surrenders its value 64 bits at a time, so a wider one goes through its decimal
    // spelling. Python integers have no width of their own to overflow.
    if (isUnsigned ? value.getActiveBits() > 64 : value.getSignificantBits() > 64) {
        llvm::SmallString<40> digits;
        value.toString(digits, /*Radix=*/10, /*Signed=*/!isUnsigned);
        PyObject *pyInt = PyLong_FromString(digits.c_str(), /*pend=*/nullptr, /*base=*/10);
        if (!pyInt) {
            throw nb::python_error();
        }
        return nb::steal(pyInt);
    }

    if (isUnsigned) {
        return nb::cast(value.getZExtValue());
    }
    return nb::cast(value.getSExtValue());
}

static nb::object getPyvalFromIntegerAttribute(mlir::IntegerAttr intAttr) {
    // An `index` attribute is an IntegerAttr with no signedness of its own; reading it as signed is
    // what IntegerAttr::getInt does.
    return getPyvalFromAPInt(intAttr.getValue(), intAttr.getType().isUnsignedInteger());
}

// Name the NumPy dtype an element type came from, mirroring the dtypes the frontend lowers to dense
// attributes in `_dense_attribute_from_array`.
static std::string getNumpyDtypeName(mlir::Type elementType) {
    unsigned width = 0;
    llvm::StringRef kind;
    if (auto intType = llvm::dyn_cast<mlir::IntegerType>(elementType)) {
        // NumPy has no 1-bit integer; an `i1` array is how a boolean array lowers.
        if (intType.getWidth() == 1) {
            return "bool";
        }
        width = intType.getWidth();
        kind = intType.isUnsigned() ? "uint" : "int";
    } else if (auto floatType = llvm::dyn_cast<mlir::FloatType>(elementType)) {
        width = floatType.getWidth();
        kind = "float";
    }

    if (width != 8 && width != 16 && width != 32 && width != 64) {
        throw QuantumPythonDecompositions::QPDError(
            "Cannot convert an array of " + mlir::debugString(elementType) +
            " to a Python value for graph decomposition, no matching NumPy dtype.");
    }
    return (kind + llvm::Twine(width)).str();
}

// Convert a dense attribute into an equivalent NumPy array. Elements arrive in row-major order,
// which is the order NumPy fills the requested shape in, and a splat attribute expands back into
// its full set of elements.
static nb::object getPyvalFromDenseAttribute(mlir::DenseIntOrFPElementsAttr denseAttr) {
    mlir::ShapedType shapedType = denseAttr.getType();
    mlir::Type elementType = shapedType.getElementType();
    std::string dtypeName = getNumpyDtypeName(elementType);

    nb::list elements;
    if (llvm::isa<mlir::IntegerType>(elementType)) {
        bool isUnsigned = elementType.isUnsignedInteger();
        for (const llvm::APInt &element : denseAttr.getValues<llvm::APInt>()) {
            elements.append(getPyvalFromAPInt(element, isUnsigned));
        }
    } else {
        for (llvm::APFloat element : denseAttr.getValues<llvm::APFloat>()) {
            // Widen to double regardless of the element type; NumPy narrows it back when it builds
            // the array with the dtype the elements came from.
            bool losesInfo = false;
            element.convert(llvm::APFloat::IEEEdouble(), llvm::APFloat::rmNearestTiesToEven,
                            &losesInfo);
            elements.append(element.convertToDouble());
        }
    }

    nb::list shape;
    for (int64_t dim : shapedType.getShape()) {
        shape.append(dim);
    }

    nb::module_ numpy = nb::module_::import_("numpy");
    nb::object array = numpy.attr("array")(elements, nb::arg("dtype") = dtypeName.c_str());
    return array.attr("reshape")(shape);
}

// Convert an MLIR attribute into an equivalent Python value. Generally should represent the
// inverse of `get_mlir_attribute_from_pyval` from the frontend direction.
static nb::object getPyvalFromMlirAttribute(mlir::Attribute attr) {
    if (auto typeAttr = llvm::dyn_cast<mlir::TypeAttr>(attr);
        typeAttr && llvm::isa<mlir::NoneType>(typeAttr.getValue())) {
        return nb::none();
    }
    return llvm::TypeSwitch<mlir::Attribute, nb::object>(attr)
        .Case<mlir::DictionaryAttr>([](auto dictAttr) {
            nb::dict outDict;
            for (auto namedAttr : dictAttr) {
                outDict[namedAttr.getName().str().c_str()] =
                    getPyvalFromMlirAttribute(namedAttr.getValue());
            }
            return outDict;
        })
        .Case<mlir::ArrayAttr>([](auto arrAttr) {
            // Return tuples rather than lists so sequence-valued static_data stays hashable
            // for Operator2 compilable_argnames (e.g. during on-demand operator reconstruction).
            PyObject *outTuple = PyTuple_New(arrAttr.size());
            if (!outTuple) {
                throw nb::python_error();
            }
            nb::object tupleObj = nb::steal(outTuple);
            for (auto [idx, val] : llvm::enumerate(arrAttr)) {
                if (PyTuple_SetItem(outTuple, idx, getPyvalFromMlirAttribute(val).release().ptr()) <
                    0) {
                    throw nb::python_error();
                }
            }
            return tupleObj;
        })
        .Case<mlir::StringAttr>([](auto strAttr) { return nb::cast(strAttr.getValue().str()); })
        // Needs to be before IntegerAttr, since bools are also integers (i1).
        .Case<mlir::BoolAttr>([](auto boolAttr) { return nb::cast(boolAttr.getValue()); })
        .Case<mlir::IntegerAttr>([](auto intAttr) { return getPyvalFromIntegerAttribute(intAttr); })
        .Case<mlir::FloatAttr>(
            [](auto floatAttr) { return nb::cast(floatAttr.getValueAsDouble()); })
        .Case<mlir::DenseIntOrFPElementsAttr>(
            [](auto denseAttr) { return getPyvalFromDenseAttribute(denseAttr); })
        .Default([](mlir::Attribute attr) -> nb::object {
            throw QuantumPythonDecompositions::QPDError(
                "Cannot convert the MLIR attribute " + mlir::debugString(attr) +
                " to a Python value for graph decomposition, unknown attribute type.");
        });
}

// Add the modifiers of a specialization to its description for the frontend.
static void addModifiers(nb::dict &fields, const catalyst::quantum::OpModifiers &modifiers) {
    fields["adjoint"] = nb::bool_(modifiers.adjoint);
    fields["num_ctrls"] = nb::cast(modifiers.numCtrls);
    fields["num_work_wires"] = nb::cast(modifiers.numWorkWires);
    fields["work_wire_type"] =
        nb::cast(modifiers.borrowedWorkWires ? catalyst::CTRL_WORK_WIRE_TYPE_BORROWED
                                             : catalyst::CTRL_WORK_WIRE_TYPE_ZEROED);
}

// Describe the operator of a specialization to the frontend, which rebuilds it to trace its rules.
// Modifiers, including those inherited from regions and subroutine callers, are given apart from
// the base operator that supplies the rules.
static nb::dict buildRuleRequest(catalyst::quantum::OpSpecializationAttr specialization) {
    catalyst::quantum::OpSpecializationAttr base = specialization.getBase();
    catalyst::quantum::DynamicShape dynamicShape = base.getDynamicShape();

    // Custom gates take their parameters positionally, so they are named by position. Control
    // lowering can promote custom gates to OperatorOp, retaining these names. Without parameters,
    // a custom gate and an operator take the same rule arguments.
    bool positionalParameters =
        !dynamicShape.empty() && llvm::all_of(dynamicShape, [](const auto &parameter) {
            return !parameter.first.empty() && llvm::all_of(parameter.first, llvm::isDigit);
        });

    nb::dict request;
    request["op_name"] = nb::cast(base.getName().str());
    request["dynamic_shape"] = getPyvalFromDynamicShape(dynamicShape);
    request["wire_lens"] = getPyvalFromWireLens(base.getWireLens());
    request["static_data"] = getPyvalFromMlirAttribute(base.getStaticData());
    request["uid"] = base.getUid() ? nb::cast(*base.getUid()) : nb::object(nb::none());
    request["is_custom_op"] = nb::bool_(positionalParameters);
    addModifiers(request, specialization.getModifiers());
    return request;
}

// Describe a specialization field by field, as the frontend's `OpSpecialization` holds it. The
// static data stays in its printed form, which is how the frontend keeps it.
static nb::dict getPyvalFromSpecialization(catalyst::quantum::OpSpecializationAttr specialization) {
    nb::dict fields;
    fields["name"] = nb::cast(specialization.getName().str());
    fields["params"] = getPyvalFromDynamicShape(specialization.getDynamicShape());
    fields["wires"] = getPyvalFromWireLens(specialization.getWireLens());
    mlir::DictionaryAttr staticData = specialization.getStaticData();
    fields["static"] = nb::cast(staticData ? mlir::debugString(staticData) : std::string("{}"));
    fields["uid"] =
        specialization.getUid() ? nb::cast(*specialization.getUid()) : nb::object(nb::none());
    addModifiers(fields, specialization.getModifiers());
    return fields;
}

// Describe the rules the compiler already has: their targets, frontend names and resources. The
// same specializations recur across rules, so each is described once and shared.
static nb::list getPyvalFromAvailableRules(llvm::ArrayRef<catalyst::quantum::AvailableRule> rules) {
    llvm::DenseMap<catalyst::quantum::OpSpecializationAttr, nb::object> descriptions;
    auto describe = [&](catalyst::quantum::OpSpecializationAttr specialization) {
        auto [it, inserted] = descriptions.try_emplace(specialization);
        if (inserted) {
            it->second = getPyvalFromSpecialization(specialization);
        }
        return it->second;
    };

    nb::list entries;
    for (const catalyst::quantum::AvailableRule &rule : rules) {
        nb::list resources;
        for (const auto &[specialization, count] : rule.resources) {
            resources.append(nb::make_tuple(describe(specialization), count));
        }
        nb::dict entry;
        entry["target_gate"] = describe(rule.target);
        entry["frontend_name"] = nb::cast(rule.frontendName.getValue().str());
        entry["resources"] = resources;
        entries.append(entry);
    }
    return entries;
}

} // namespace

bool pythonRuleLowering(llvm::ArrayRef<catalyst::quantum::OpSpecializationAttr> requested,
                        llvm::ArrayRef<catalyst::quantum::AvailableRule> availableRules,
                        std::string &mlirText, std::string &errorMessage) {
    try {
        QuantumPythonDecompositions::PyInterpreterGuard guard;
        mlirText = guard.withGil([&] -> std::string {
            const char *moduleName = "catalyst.decomposition.on_demand_rules";
            const char *functionName = "compile_on_demand_decomposition_rules";
            std::string tracingContext;

            try {
                nb::module_ wrapperModule = nb::module_::import_(moduleName);
                nb::object wrapperFunction = wrapperModule.attr(functionName);

                nb::list requests;
                llvm::SmallVector<std::string> requestedIds;
                for (catalyst::quantum::OpSpecializationAttr specialization : requested) {
                    requestedIds.push_back(specialization.serialize());
                    tracingContext = requestedIds.back();
                    requests.append(buildRuleRequest(specialization));
                }

                tracingContext = llvm::join(requestedIds, ", ");
                nb::list availableEntries = getPyvalFromAvailableRules(availableRules);
                nb::object pythonResult = wrapperFunction(requests, availableEntries);
                return nb::borrow<nb::str>(pythonResult).c_str();
            } catch (const std::exception &error) {
                throw QuantumPythonDecompositions::TracingError(moduleName, functionName,
                                                                tracingContext, error.what());
            }
        });
        return true;
    } catch (const std::exception &error) {
        errorMessage = error.what();
        return false;
    }
}

extern "C" __attribute__((visibility("default"))) void *getPythonRuleLoweringFunction() {
    return reinterpret_cast<void *>(pythonRuleLowering);
}
