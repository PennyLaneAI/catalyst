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

#include "gtest/gtest.h"
#include "llvm/AsmParser/Parser.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"

#include "Driver/CatalystLLVMTarget.h"

namespace {
constexpr const char *moduleText = R"(
@data = global i32 0
@local_data = internal global i32 0

declare void @declared()

define void @entry() {
  ret void
}

define internal void @local() {
  ret void
}

define hidden void @hidden() {
  ret void
}
)";

TEST(CatalystCompilerDriver, PrepareForWindowsDLL) {
    llvm::LLVMContext context;
    llvm::SMDiagnostic error;
    std::unique_ptr<llvm::Module> module = llvm::parseAssemblyString(moduleText, error, context);
    ASSERT_TRUE(module);

    catalyst::driver::prepareForWindowsDLL(*module);

    // Exported: definitions that an ELF shared library would export.
    EXPECT_TRUE(module->getFunction("entry")->hasDLLExportStorageClass());
    EXPECT_TRUE(module->getNamedGlobal("data")->hasDLLExportStorageClass());
    EXPECT_FALSE(module->getFunction("local")->hasDLLExportStorageClass());
    EXPECT_FALSE(module->getFunction("hidden")->hasDLLExportStorageClass());
    EXPECT_FALSE(module->getNamedGlobal("local_data")->hasDLLExportStorageClass());
    EXPECT_FALSE(module->getFunction("declared")->hasDLLExportStorageClass());

    // Every defined function gets an unwind table.
    EXPECT_EQ(module->getFunction("entry")->getUWTableKind(), llvm::UWTableKind::Async);
    EXPECT_EQ(module->getFunction("local")->getUWTableKind(), llvm::UWTableKind::Async);
    EXPECT_EQ(module->getFunction("declared")->getUWTableKind(), llvm::UWTableKind::None);

    EXPECT_FALSE(llvm::verifyModule(*module, &llvm::errs()));
}
} // namespace
