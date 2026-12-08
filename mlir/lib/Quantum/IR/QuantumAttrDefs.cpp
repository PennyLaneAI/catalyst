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

#include <cassert>
#include <cstdint>
#include <optional>
#include <string>

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/TypeSwitch.h" // needed for the generated attribute parser
#include "llvm/Support/raw_ostream.h"
#include "mlir/AsmParser/AsmParser.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/Support/LLVM.h"

#include "Quantum/IR/QuantumDialect.h"

#include "StringConstants.h"

using namespace mlir;
using namespace catalyst::quantum;

namespace {

// Field names of the textual form.
constexpr StringLiteral kParams = "params";
constexpr StringLiteral kWires = "wires";
constexpr StringLiteral kStatic = "static";
constexpr StringLiteral kUid = "uid";
constexpr StringLiteral kAdjoint = "adjoint";
constexpr StringLiteral kCtrls = "ctrls";
constexpr StringLiteral kZeroedWorkWires = "zeroed_work_wires";
constexpr StringLiteral kBorrowedWorkWires = "borrowed_work_wires";

// An argument name prints bare when it reads back as the same keyword or integer.
bool isBareName(StringRef name) {
    if (name.empty()) {
        return false;
    }
    if (llvm::all_of(name, llvm::isDigit)) {
        return name == "0" || name.front() != '0';
    }
    return (llvm::isAlpha(name.front()) || name.front() == '_') &&
           llvm::all_of(name, [](char c) { return llvm::isAlnum(c) || c == '_'; });
}

void printName(AsmPrinter &printer, StringRef name) {
    if (isBareName(name)) {
        printer << name;
    } else {
        printer.printString(name);
    }
}

ParseResult parseName(AsmParser &parser, std::string &name) {
    if (succeeded(parser.parseOptionalKeywordOrString(&name))) {
        return success();
    }
    uint64_t index;
    OptionalParseResult integer = parser.parseOptionalInteger(index);
    if (integer.has_value() && succeeded(*integer)) {
        name = std::to_string(index);
        return success();
    }
    return parser.emitError(parser.getCurrentLocation(), "expected an argument name");
}

// One array per parameter: its name followed by its types.
ArrayAttr buildParams(MLIRContext *context, const DynamicShape &params) {
    SmallVector<Attribute> entries;
    for (const auto &[name, types] : params) {
        SmallVector<Attribute> entry{StringAttr::get(context, name)};
        for (Type type : types) {
            assert(type && "a parameter type must not be null");
            entry.push_back(TypeAttr::get(type));
        }
        entries.push_back(ArrayAttr::get(context, entry));
    }
    return ArrayAttr::get(context, entries);
}

void printNumWires(raw_ostream &os, size_t numWires) {
    if (numWires == kDynamicNumWires) {
        os << '?';
    } else {
        os << numWires;
    }
}

DictionaryAttr buildWires(MLIRContext *context, const WireLens &wires) {
    SmallVector<NamedAttribute> entries;
    for (const auto &[name, length] : wires) {
        // A dynamic number of wires is stored as -1.
        int64_t value = length == kDynamicNumWires ? -1 : static_cast<int64_t>(length);
        entries.emplace_back(StringAttr::get(context, name),
                             IntegerAttr::get(IntegerType::get(context, 64), value));
    }
    return DictionaryAttr::get(context, entries);
}

// Wrap a name with its modifiers, adjoint innermost and control outermost, so that a modified
// operator has a single spelling (mirrored by `ModifierState.wrap_name` in the frontend).
std::string wrapModifiers(StringRef name, bool adjoint, unsigned numCtrls) {
    std::string wrapped = name.str();
    if (adjoint) {
        wrapped = "Adjoint(" + wrapped + ")";
    }
    if (numCtrls > 0) {
        wrapped = std::to_string(numCtrls) + "C(" + wrapped + ")";
    }
    return wrapped;
}

// Split `text` at the commas outside brackets, e.g. the types of a parameter in a graph op id.
SmallVector<StringRef> splitTopLevel(StringRef text) {
    SmallVector<StringRef> parts;
    if (text.empty()) {
        return parts;
    }
    int depth = 0;
    size_t start = 0;
    for (size_t i = 0; i < text.size(); ++i) {
        char c = text[i];
        if (c == '<' || c == '(' || c == '[' || c == '{') {
            ++depth;
        } else if (c == '>' || c == ')' || c == ']' || c == '}') {
            --depth;
        } else if (c == ',' && depth == 0) {
            parts.push_back(text.slice(start, i));
            start = i + 1;
        }
    }
    parts.push_back(text.drop_front(start));
    return parts;
}

// Take the contents of the group in braces at the front of `text`, e.g. `{wires:1}`.
std::optional<StringRef> takeGroup(StringRef &text) {
    if (!text.starts_with("{")) {
        return std::nullopt;
    }
    size_t end = text.find('}');
    if (end == StringRef::npos) {
        return std::nullopt;
    }
    StringRef group = text.slice(1, end);
    text = text.drop_front(end + 1);
    return group;
}

} // namespace

#define GET_ATTRDEF_CLASSES
#include "Quantum/IR/QuantumAttributes.cpp.inc"

void QuantumDialect::registerAttributes() {
    addAttributes<
#define GET_ATTRDEF_LIST
#include "Quantum/IR/QuantumAttributes.cpp.inc"
        >();
}

//===----------------------------------------------------------------------===//
// OpSignatureAttr
//===----------------------------------------------------------------------===//

OpSignatureAttr OpSignatureAttr::get(MLIRContext *context, StringRef name,
                                     const DynamicShape &params, const WireLens &wires,
                                     DictionaryAttr staticData, std::optional<uint64_t> uid,
                                     OpModifiers modifiers) {
    return Base::get(context, StringAttr::get(context, name), buildParams(context, params),
                     buildWires(context, wires),
                     staticData ? staticData : DictionaryAttr::get(context), uid, modifiers.adjoint,
                     modifiers.numCtrls, modifiers.numWorkWires,
                     modifiers.numWorkWires > 0 && modifiers.borrowedWorkWires);
}

LogicalResult OpSignatureAttr::verify(function_ref<InFlightDiagnostic()> emitError, StringAttr name,
                                      ArrayAttr params, DictionaryAttr wires,
                                      DictionaryAttr staticData, std::optional<uint64_t> uid,
                                      bool adjoint, unsigned numCtrls, unsigned numWorkWires,
                                      bool borrowedWorkWires) {
    if (!name || name.getValue().empty()) {
        return emitError() << "expected a non-empty operator name";
    }

    if (!params || !wires || !staticData) {
        return emitError() << "expected parameters, wires and static data";
    }

    llvm::StringSet<> paramNames;
    for (Attribute param : params) {
        auto entry = dyn_cast<ArrayAttr>(param);
        if (!entry || entry.empty() || !isa<StringAttr>(entry[0]) ||
            !llvm::all_of(entry.getValue().drop_front(),
                          [](Attribute type) { return isa<TypeAttr>(type); })) {
            return emitError() << "expected each parameter to be a name followed by its types";
        }
        if (!paramNames.insert(cast<StringAttr>(entry[0]).getValue()).second) {
            return emitError() << "parameter '" << cast<StringAttr>(entry[0]).getValue()
                               << "' appears more than once";
        }
    }

    for (NamedAttribute wire : wires) {
        auto length = dyn_cast<IntegerAttr>(wire.getValue());
        if (!length || length.getValue().getSExtValue() < -1) {
            return emitError() << "expected wire argument '" << wire.getName().getValue()
                               << "' to have a non-negative or dynamic number of wires";
        }
    }

    // Control work wires are modifiers, spelled into the graph op id by `getGraphOpId`.
    if (wires.contains(catalyst::CTRL_WORK_WIRES) ||
        staticData.contains(catalyst::CTRL_WORK_WIRE_TYPE)) {
        return emitError() << "control work wires must be given as a modifier";
    }

    if (borrowedWorkWires && numWorkWires == 0) {
        return emitError() << "borrowed work wires require at least one work wire";
    }

    return success();
}

Attribute OpSignatureAttr::parse(AsmParser &parser, Type) {
    MLIRContext *context = parser.getContext();
    std::string name;
    if (parser.parseLess() || parser.parseString(&name)) {
        return {};
    }

    DynamicShape params;
    WireLens wires;
    DictionaryAttr staticData;
    std::optional<uint64_t> uid;
    OpModifiers modifiers;

    llvm::StringSet<> seen;
    while (succeeded(parser.parseOptionalComma())) {
        SMLoc loc = parser.getCurrentLocation();
        StringRef field;
        if (parser.parseKeyword(&field)) {
            return {};
        }
        if (!seen.insert(field).second ||
            (field.ends_with("_work_wires") &&
             seen.contains(field == kZeroedWorkWires ? kBorrowedWorkWires : kZeroedWorkWires))) {
            parser.emitError(loc) << "'" << field << "' appears more than once";
            return {};
        }

        if (field == kParams) {
            auto parseParam = [&]() -> ParseResult {
                std::string paramName;
                SmallVector<Type> types;
                if (parseName(parser, paramName) || parser.parseColon()) {
                    return failure();
                }
                if (succeeded(parser.parseOptionalLParen())) {
                    if (failed(parser.parseOptionalRParen()) &&
                        (parser.parseTypeList(types) || parser.parseRParen())) {
                        return failure();
                    }
                } else if (parser.parseType(types.emplace_back())) {
                    return failure();
                }
                params.emplace_back(std::move(paramName), std::move(types));
                return success();
            };
            if (parser.parseEqual() ||
                parser.parseCommaSeparatedList(AsmParser::Delimiter::Square, parseParam)) {
                return {};
            }
        } else if (field == kWires) {
            auto parseWire = [&]() -> ParseResult {
                std::string wireName;
                uint64_t length = kDynamicNumWires;
                if (parseName(parser, wireName) || parser.parseColon() ||
                    (failed(parser.parseOptionalQuestion()) && parser.parseInteger(length))) {
                    return failure();
                }
                wires.emplace_back(std::move(wireName), length);
                return success();
            };
            if (parser.parseEqual() ||
                parser.parseCommaSeparatedList(AsmParser::Delimiter::Square, parseWire)) {
                return {};
            }
        } else if (field == kStatic) {
            if (parser.parseEqual() || parser.parseAttribute(staticData)) {
                return {};
            }
        } else if (field == kUid) {
            uint64_t value;
            if (parser.parseEqual() || parser.parseInteger(value)) {
                return {};
            }
            uid = value;
        } else if (field == kAdjoint) {
            modifiers.adjoint = true;
        } else if (field == kCtrls) {
            if (parser.parseEqual() || parser.parseInteger(modifiers.numCtrls)) {
                return {};
            }
        } else if (field == kZeroedWorkWires || field == kBorrowedWorkWires) {
            modifiers.borrowedWorkWires = field == kBorrowedWorkWires;
            if (parser.parseEqual() || parser.parseInteger(modifiers.numWorkWires)) {
                return {};
            }
        } else {
            parser.emitError(loc) << "unknown operator signature field '" << field << "'";
            return {};
        }
    }
    if (parser.parseGreater()) {
        return {};
    }

    llvm::StringSet<> wireNames;
    for (const auto &wire : wires) {
        if (!wireNames.insert(wire.first).second) {
            parser.emitError(parser.getNameLoc())
                << "wire argument '" << wire.first << "' appears more than once";
            return {};
        }
    }

    return getChecked([&] { return parser.emitError(parser.getNameLoc()); }, context,
                      StringAttr::get(context, name), buildParams(context, params),
                      buildWires(context, wires),
                      staticData ? staticData : DictionaryAttr::get(context), uid,
                      modifiers.adjoint, modifiers.numCtrls, modifiers.numWorkWires,
                      modifiers.numWorkWires > 0 && modifiers.borrowedWorkWires);
}

void OpSignatureAttr::print(AsmPrinter &printer) const {
    printer << '<';
    printer.printString(getName().getValue());

    if (!getParams().empty()) {
        printer << ", " << kParams << " = [";
        llvm::interleaveComma(getDynamicShape(), printer, [&](const auto &param) {
            printName(printer, param.first);
            printer << ": ";
            if (param.second.size() == 1) {
                printer << param.second.front();
            } else {
                printer << '(';
                llvm::interleaveComma(param.second, printer);
                printer << ')';
            }
        });
        printer << ']';
    }

    if (!getWires().empty()) {
        printer << ", " << kWires << " = [";
        llvm::interleaveComma(getWireLens(), printer, [&](const auto &wire) {
            printName(printer, wire.first);
            printer << ": ";
            printNumWires(printer.getStream(), wire.second);
        });
        printer << ']';
    }

    if (!getStaticData().empty()) {
        printer << ", " << kStatic << " = ";
        printer.printAttribute(getStaticData());
    }
    if (getUid()) {
        printer << ", " << kUid << " = " << *getUid();
    }
    if (getAdjoint()) {
        printer << ", " << kAdjoint;
    }
    if (getNumCtrls() > 0) {
        printer << ", " << kCtrls << " = " << getNumCtrls();
    }
    if (getNumWorkWires() > 0) {
        printer << ", " << (getBorrowedWorkWires() ? kBorrowedWorkWires : kZeroedWorkWires) << " = "
                << getNumWorkWires();
    }
    printer << '>';
}

DynamicShape OpSignatureAttr::getDynamicShape() const {
    DynamicShape params;
    for (Attribute param : getParams()) {
        auto entry = cast<ArrayAttr>(param);
        SmallVector<Type> types;
        for (Attribute type : entry.getValue().drop_front()) {
            types.push_back(cast<TypeAttr>(type).getValue());
        }
        params.emplace_back(cast<StringAttr>(entry[0]).getValue().str(), std::move(types));
    }
    return params;
}

WireLens OpSignatureAttr::getWireLens() const {
    WireLens wires;
    for (NamedAttribute wire : getWires()) {
        int64_t length = cast<IntegerAttr>(wire.getValue()).getValue().getSExtValue();
        wires.emplace_back(wire.getName().getValue().str(),
                           length < 0 ? kDynamicNumWires : static_cast<size_t>(length));
    }
    return wires;
}

size_t OpSignatureAttr::getNumBaseWires() const {
    size_t count = 0;
    for (const auto &wire : getWireLens()) {
        if (wire.second == kDynamicNumWires) {
            return kDynamicNumWires;
        }
        count += wire.second;
    }
    return count;
}

OpModifiers OpSignatureAttr::getModifiers() const {
    return {getAdjoint(), getNumCtrls(), getNumWorkWires(), getBorrowedWorkWires()};
}

OpSignatureAttr OpSignatureAttr::withModifiers(const OpModifiers &modifiers) const {
    return Base::get(getContext(), getName(), getParams(), getWires(), getStaticData(), getUid(),
                     modifiers.adjoint, modifiers.numCtrls, modifiers.numWorkWires,
                     modifiers.numWorkWires > 0 && modifiers.borrowedWorkWires);
}

std::string OpSignatureAttr::getModifiedName() const {
    return wrapModifiers(getName().getValue(), getAdjoint(), getNumCtrls());
}

std::string OpSignatureAttr::getGraphOpId() const {
    std::string out;
    llvm::raw_string_ostream os(out);
    os << getModifiedName();

    DynamicShape params = getDynamicShape();
    llvm::sort(params, [](const auto &lhs, const auto &rhs) { return lhs.first < rhs.first; });
    os << '{';
    llvm::interleave(
        params, os,
        [&](const auto &param) {
            os << param.first << ":[";
            llvm::interleave(param.second, os, ",");
            os << ']';
        },
        ",");
    os << '}';

    // The work wires available to the controls are spelled as a wire argument and a static
    // argument, under names that cannot collide with the operator's own arguments.
    WireLens wires = getWireLens();
    NamedAttrList staticData(getStaticData());
    if (getNumWorkWires() > 0) {
        wires.emplace_back(catalyst::CTRL_WORK_WIRES, getNumWorkWires());
        llvm::sort(wires, [](const auto &lhs, const auto &rhs) { return lhs.first < rhs.first; });
        staticData.set(catalyst::CTRL_WORK_WIRE_TYPE,
                       StringAttr::get(getContext(), getBorrowedWorkWires()
                                                         ? catalyst::CTRL_WORK_WIRE_TYPE_BORROWED
                                                         : catalyst::CTRL_WORK_WIRE_TYPE_ZEROED));
    }
    os << '{';
    llvm::interleave(
        wires, os,
        [&](const auto &wire) {
            os << wire.first << ':';
            printNumWires(os, wire.second);
        },
        ",");
    os << '}';

    staticData.getDictionary(getContext()).print(os);
    if (getUid()) {
        os << '[' << *getUid() << ']';
    }
    return out;
}

OpSignatureAttr OpSignatureAttr::parseGraphOpId(MLIRContext *context, StringRef id) {
    StringRef name = id.take_until([](char c) { return c == '{' || c == '['; });
    StringRef rest = id.drop_front(name.size());

    // The name carries the modifiers, controls outermost, e.g. `2C(Adjoint(RX))`.
    OpModifiers modifiers;
    size_t ctrlPrefix = name.find("C(");
    if (ctrlPrefix != StringRef::npos && ctrlPrefix > 0 && name.ends_with(")") &&
        !name.take_front(ctrlPrefix).getAsInteger(10, modifiers.numCtrls)) {
        name = name.slice(ctrlPrefix + 2, name.size() - 1);
    }
    if (name.starts_with("Adjoint(") && name.ends_with(")")) {
        modifiers.adjoint = true;
        name = name.drop_front(StringRef("Adjoint(").size()).drop_back();
    }
    if (name.empty()) {
        return {};
    }

    // A gate name alone has no arguments.
    DynamicShape params;
    WireLens wires;
    NamedAttrList staticData;
    std::optional<uint64_t> uid;
    if (!rest.empty()) {
        // The parameters with their types, e.g. `{0:[f64],theta:[tensor<2xf64>]}`.
        std::optional<StringRef> paramGroup = takeGroup(rest);
        if (!paramGroup) {
            return {};
        }
        for (StringRef entry : splitTopLevel(*paramGroup)) {
            auto [paramName, typeList] = entry.split(':');
            if (!typeList.consume_front("[") || !typeList.consume_back("]")) {
                return {};
            }
            SmallVector<Type> types;
            for (StringRef typeText : splitTopLevel(typeList)) {
                // MLIR's parser asserts on an error in empty input.
                Type type = typeText.empty() ? Type() : mlir::parseType(typeText, context);
                if (!type) {
                    return {};
                }
                types.push_back(type);
            }
            params.emplace_back(paramName.str(), std::move(types));
        }

        // The wire arguments with their number of wires, e.g. `{wires:2}`.
        std::optional<StringRef> wireGroup = takeGroup(rest);
        if (!wireGroup) {
            return {};
        }
        for (StringRef entry : splitTopLevel(*wireGroup)) {
            auto [wireName, lengthText] = entry.split(':');
            size_t length = kDynamicNumWires;
            if (lengthText != "?" && lengthText.getAsInteger(10, length)) {
                return {};
            }
            wires.emplace_back(wireName.str(), length);
        }

        // The static data, an MLIR dictionary.
        if (!rest.starts_with("{")) {
            return {};
        }
        size_t numRead = 0;
        auto dict =
            dyn_cast_or_null<DictionaryAttr>(mlir::parseAttribute(rest, context, Type(), &numRead));
        if (!dict) {
            return {};
        }
        staticData.assign(dict.getValue());
        rest = rest.drop_front(numRead);

        // The UID, e.g. `[42]`.
        if (rest.consume_front("[")) {
            uint64_t value;
            if (!rest.consume_back("]") || rest.getAsInteger(10, value)) {
                return {};
            }
            uid = value;
            rest = {};
        }
        if (!rest.empty()) {
            return {};
        }
    }

    extractControlWorkWires(wires, staticData, modifiers);
    return get(context, name, params, wires, staticData.getDictionary(context), uid, modifiers);
}

void catalyst::quantum::extractControlWorkWires(WireLens &wires, NamedAttrList &staticData,
                                                OpModifiers &modifiers) {
    for (const auto &[name, length] : wires) {
        if (name == catalyst::CTRL_WORK_WIRES) {
            modifiers.numWorkWires = length;
        }
    }
    llvm::erase_if(wires,
                   [](const auto &entry) { return entry.first == catalyst::CTRL_WORK_WIRES; });
    Attribute workWireType = staticData.erase(catalyst::CTRL_WORK_WIRE_TYPE);
    if (modifiers.numWorkWires > 0) {
        auto type = dyn_cast_or_null<StringAttr>(workWireType);
        modifiers.borrowedWorkWires =
            !type || type.getValue() != catalyst::CTRL_WORK_WIRE_TYPE_ZEROED;
    }
}
