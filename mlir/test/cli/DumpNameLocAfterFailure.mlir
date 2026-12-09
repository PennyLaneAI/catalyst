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

// --use-nameloc-as-prefix applies to the IR saved when a pass fails.

// RUN: rm -rf %t && mkdir -p %t
// RUN: not catalyst --tool=opt %s --catalyst-pipeline="pipe1(llvm-dialect-lowering-stage)" --use-nameloc-as-prefix --save-ir-after-each=pipeline --workspace=%t -o %t/out.mlir
// RUN: FileCheck %s --input-file=%t/1_AfterCatalystConversionPass_FAILED.mlir

func.func @foo(%values: tensor<?xf64> loc("values")) {
    "catalyst.print"(%values) : (tensor<?xf64>) -> ()
    return
}

// CHECK: func.func @foo(%values: tensor<?xf64>)
// CHECK: "catalyst.print"(%values)
