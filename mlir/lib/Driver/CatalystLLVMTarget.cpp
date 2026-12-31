// Copyright 2023 Xanadu Quantum Technologies Inc.

// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at

//     http://www.apache.org/licenses/LICENSE-2.0

// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "Driver/CatalystLLVMTarget.h"

#include "llvm/IR/LegacyPassManager.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/Target/TargetOptions.h"
#include "llvm/TargetParser/Host.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Export.h"
#include "mlir/Target/LLVMIR/LLVMTranslationInterface.h"
#include "mlir/Target/LLVMIR/ModuleTranslation.h"

#include "Gradient/IR/GradientDialect.h"

using namespace mlir;

void catalyst::driver::registerLLVMTranslations(DialectRegistry &registry) {
    registerLLVMDialectTranslation(registry);
    registerBuiltinDialectTranslation(registry);
}

void catalyst::driver::prepareForWindowsDLL(llvm::Module &module) {
    for (llvm::GlobalValue &value : module.global_values()) {
        if (value.isDeclaration()) {
            continue;
        }
        if (auto *function = llvm::dyn_cast<llvm::Function>(&value)) {
            function->setUWTableKind(llvm::UWTableKind::Async);
        }
        // Export what an ELF shared library exports: definitions that are neither local nor hidden.
        if (!value.hasLocalLinkage() && !value.hasHiddenVisibility()) {
            value.setDLLStorageClass(llvm::GlobalValue::DLLExportStorageClass);
        }
    }
}

LogicalResult catalyst::driver::compileObjectFile(const CompilerOptions &options,
                                                  std::shared_ptr<llvm::Module> llvmModule,
                                                  llvm::TargetMachine *targetMachine,
                                                  llvm::raw_fd_ostream &dest) {
    using namespace llvm;

    legacy::PassManager pm;
    if (targetMachine->addPassesToEmitFile(pm, dest, nullptr, CodeGenFileType::ObjectFile)) {
        CO_MSG(options, Verbosity::Urgent, "TargetMachine can't emit an .o file\n");
        return failure();
    }

    pm.run(*llvmModule);
    return success();
}
