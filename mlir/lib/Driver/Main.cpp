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

#include <memory>

#include "llvm/ADT/STLForwardCompat.h"
#include "llvm/IR/LLVMContext.h" // llvm::LLVMContext
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/LogicalResult.h" // llvm::LogicalResult
#include "llvm/Support/MemoryBuffer.h"  // llvm::MemoryBuffer
#include "llvm/Support/SMLoc.h"         // llvm::SMLoc
#include "llvm/Support/SourceMgr.h"     // llvm::SourceMgr
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/ToolOutputFile.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/Target/TargetOptions.h"
#include "llvm/TargetParser/Host.h"
#include "mlir/Bytecode/BytecodeWriter.h" // mlir::writeBytecodeToFile
#include "mlir/Debug/CLOptionsSetup.h"    // mlir::tracing::InstallDebugHandler
#include "mlir/IR/BuiltinOps.h"           // mlir::ModuleOp
#include "mlir/IR/Diagnostics.h"          // mlir::Diagnostic
#include "mlir/IR/MLIRContext.h"          // mlir::MLIRContext
#include "mlir/IR/OwningOpRef.h"          // mlir::OwningOpRef
#include "mlir/InitAllPasses.h"
#include "mlir/Support/FileUtilities.h"
#include "mlir/Support/Timing.h" // mlir::DefaultTimingManager, mlir::TimingScope
#include "mlir/Target/LLVMIR/ModuleTranslation.h"
#include "stablehlo/integrations/c/StablehloPasses.h"
#include "stablehlo/transforms/optimization/Passes.h"

#include "Catalyst/Transforms/BufferizableOpInterfaceImpl.h"
#include "Catalyst/Utils/BugReport.h"
#include "Driver/CatalystLLVMTarget.h"
#include "Driver/CompilerDriver.h"
#include "Driver/HighResolutionOutputStrategy.h"
#include "Driver/LineUtils.h"
#include "Driver/Support.h"
#include "Driver/Timer.h"
#include "Gradient/Transforms/BufferizableOpInterfaceImpl.h"
#include "PBC/Analysis/PBCDepthAnalysis.h"
#include "QecPhysical/Transforms/BufferizableOpInterfaceImpl.h"
#include "Quantum/Transforms/BufferizableOpInterfaceImpl.h"

#include "RegisterAllPasses.h"

#include "Executor/Transforms/BufferizableOpInterfaceImpl.h"
#include "Transport/Transforms/BufferizableOpInterfaceImpl.h"

using namespace catalyst;
using namespace catalyst::driver;

llvm::LogicalResult QuantumDriverMain(const CompilerOptions &options, CompilerOutput &output,
                                      mlir::DialectRegistry &registry) {
    using timer = catalyst::utils::Timer<>;

    mlir::OpPrintingFlags opPrintingFlags = options.getOpPrintingFlags();

    mlir::MLIRContext ctx(registry);
    ctx.printOpOnDiagnostic(true);
    ctx.printStackTraceOnDiagnostic(options.verbosity >= Verbosity::Debug);
    // TODO: FIXME:
    // Let's try to enable multithreading. Do not forget to protect the printing.
    ctx.disableMultithreading();
    // The transform dialect doesn't appear to load dependent dialects
    // fpr named passes.
    ctx.loadAllAvailableDialects();

    // Apply MLIR's action tracing options (--log-actions-to, --profile-actions-to,
    // --mlir-debug-counter, --mlir-enable-debugger-hook), as mlir-opt does.
    mlir::tracing::InstallDebugHandler installDebugHandler(
        ctx, mlir::tracing::DebugConfig::createFromCLOptions());

    mlir::ScopedDiagnosticHandler scopedHandler(
        &ctx, [&](mlir::Diagnostic &diag) { diag.print(options.diagnosticStream); });

    llvm::LLVMContext llvmContext;
    std::shared_ptr<llvm::Module> llvmModule;

    auto moduleBuffer = llvm::MemoryBuffer::getMemBufferCopy(options.source, options.moduleName);
    auto sourceMgr = std::make_shared<llvm::SourceMgr>();
    sourceMgr->AddNewSourceBuffer(std::move(moduleBuffer), llvm::SMLoc());
    mlir::SourceMgrDiagnosticHandler sourceMgrHandler(*sourceMgr, &ctx, options.diagnosticStream);

    mlir::DefaultTimingManager tm;
    applyDefaultTimingManagerCLOptions(tm);
    if (tm.isEnabled()) {
        auto strategy = std::make_unique<HighResolutionOutputStrategy>(llvm::errs());
        tm.setOutput(std::move(strategy));
    }
    mlir::TimingScope timing = tm.getRootScope();

    mlir::TimingScope parserTiming = timing.nest("Parser");
    mlir::OwningOpRef<mlir::ModuleOp> mlirModule =
        timer::timer(parseMLIRSource, "parseMLIRSource", /* add_endl */ false, &ctx, *sourceMgr);

    enum InputType inType = InputType::OTHER;
    if (mlirModule) {
        inType = InputType::MLIR;
        catalyst::utils::LinesCount::call(*mlirModule);
        output.isCheckpointFound = options.checkpointStage == "mlir";

        if (options.verbosity == Verbosity::All) {
            llvm::errs() << "MLIR parsing successful" << "\n";
        }
    } else {
        llvm::SMDiagnostic err;
        llvmModule = timer::timer(parseLLVMSource, "parseLLVMSource", false, llvmContext,
                                  options.source, options.moduleName, err);

        if (!llvmModule) {
            err.print(options.moduleName.data(), options.diagnosticStream);
            CO_MSG(options, Verbosity::Urgent, "Failed to parse module as LLVM or MLIR source\n");
            return llvm::failure();
        }
        inType = InputType::LLVMIR;
        output.isCheckpointFound = options.checkpointStage == "LLVMIRTranslation";
        catalyst::utils::LinesCount::call(*llvmModule);
        if (options.verbosity == Verbosity::All) {
            llvm::errs() << "LLVMIR parsing successful" << "\n";
        }
    }
    if (failed(verifyInputType(options, inType))) {
        return llvm::failure();
    }
    parserTiming.stop();

    bool runAll = (options.loweringAction == Action::All);
    bool runOptTranslate = options.loweringAction == Action::OptTranslate ||
                           options.loweringAction == Action::OptTranslateLLVM;
    bool runOpt = (options.loweringAction == Action::OPT) || runOptTranslate || runAll;
    bool runTranslate = (options.loweringAction == Action::Translate) || runOptTranslate || runAll;
    bool runLLVMOpt = options.loweringAction == Action::LLVMOpt ||
                      options.loweringAction == Action::OptTranslateLLVM || runAll;
    bool runLLC = (options.loweringAction == Action::LLC) || runAll;

    if (runLLC && output.outputFilename == "-") {
        CO_MSG(options, Verbosity::Urgent,
               "Object code cannot be written to stdout; use -o <filename>.\n");
        return llvm::failure();
    }

    if (runOpt && (inType == InputType::MLIR)) {
        mlir::TimingScope optTiming = timing.nest("Optimization");
        if (failed(runLowering(options, &ctx, *mlirModule, output, optTiming))) {
            CO_MSG(options, Verbosity::Urgent, "Failed to lower MLIR module\n");
            return llvm::failure();
        }
        optTiming.stop();
        if (options.verbosity == Verbosity::All) {
            llvm::errs() << "quantum-opt transformations successful" << "\n";
        }
    }

    if (runTranslate && (inType == InputType::MLIR)) {
        mlir::TimingScope translateTiming = timing.nest("Translate");
        llvmModule =
            timer::timer(mlir::translateModuleToLLVMIR, "translateModuleToLLVMIR",
                         /* add_endl */ false, *mlirModule, llvmContext, "LLVMDialectModule",
                         /* disableVerification */ true);
        if (!llvmModule) {
            CO_MSG(options, Verbosity::Urgent, "Failed to translate LLVM module\n");
            return llvm::failure();
        }

        inType = InputType::LLVMIR;
        catalyst::utils::LinesCount::call(*llvmModule);

        if (options.keepIntermediate) {
            output.setStage("LLVMIRTranslation");
            std::string tmp;
            llvm::raw_string_ostream rawStringOstream{tmp};
            llvmModule->print(rawStringOstream, nullptr);
            auto outFile = output.nextPipelineSummaryFilename("LLVMIRTranslation", ".ll");
            catalyst::driver::dumpToFile(options, outFile, tmp);
        }
        translateTiming.stop();

        if (options.verbosity == Verbosity::All) {
            llvm::errs() << "MLIR->LLVMIR translation successful" << "\n";
        }
    }

    runLLVMOpt = runLLVMOpt && inType == InputType::LLVMIR;
    runLLC = runLLC && inType == InputType::LLVMIR;

    std::unique_ptr<llvm::TargetMachine> targetMachine;
    if (runLLVMOpt || runLLC) {
        // Set the target before LLVM transformations, including for IR-only output.
        llvm::Triple targetTriple{llvm::sys::getDefaultTargetTriple()};

        llvm::InitializeAllTargetInfos();
        llvm::InitializeAllTargets();
        llvm::InitializeAllTargetMCs();
        llvm::InitializeAllAsmParsers();
        llvm::InitializeAllAsmPrinters();

        std::string err;
        auto target = llvm::TargetRegistry::lookupTarget(targetTriple, err);
        if (!target) {
            CO_MSG(options, Verbosity::Urgent, "Failed to look up LLVM target: " << err << "\n");
            return llvm::failure();
        }

        llvm::TargetOptions targetOptions;
        targetMachine.reset(target->createTargetMachine(targetTriple, "generic", "", targetOptions,
                                                        llvm::Reloc::Model::PIC_));
        if (!targetMachine) {
            CO_MSG(options, Verbosity::Urgent, "Failed to create LLVM target machine\n");
            return llvm::failure();
        }
        targetMachine->setOptLevel(llvm::CodeGenOptLevel::None);
        llvmModule->setDataLayout(targetMachine->createDataLayout());
        llvmModule->setTargetTriple(targetTriple);
    }

    if (runLLVMOpt) {
        if (options.asyncQnodes) {
            mlir::TimingScope coroLLVMPassesTiming = timing.nest("LLVM coroutine passes");
            if (failed(timer::timer(runCoroLLVMPasses, "runCoroLLVMPasses", /* add_endl */ false,
                                    options, llvmModule, output))) {
                return llvm::failure();
            }
            coroLLVMPassesTiming.stop();
            catalyst::utils::LinesCount::call(*llvmModule);
        }

        if (containsGradients(*llvmModule)) {
            mlir::TimingScope o2PassesTiming = timing.nest("LLVM O2 passes");
            if (failed(timer::timer(runO2LLVMPasses, "runO2LLVMPasses", /* add_endl */ false,
                                    options, llvmModule, output))) {
                return llvm::failure();
            }
            o2PassesTiming.stop();
            catalyst::utils::LinesCount::call(*llvmModule);

            mlir::TimingScope enzymePassesTiming = timing.nest("Enzyme passes");
            if (failed(timer::timer(runEnzymePasses, "runEnzymePasses", /* add_endl */ false,
                                    options, llvmModule, output))) {
                return llvm::failure();
            }
            enzymePassesTiming.stop();
            catalyst::utils::LinesCount::call(*llvmModule);
        }
    }

    std::string errorMessage;
    auto outfile = mlir::openOutputFile(output.outputFilename, &errorMessage);
    if (!outfile) {
        llvm::errs() << errorMessage << "\n";
        return llvm::failure();
    }

    if (runLLC) {
        mlir::TimingScope outputTiming = timing.nest("compileObject");
        if (failed(timer::timer(catalyst::driver::compileObjectFile, "compileObjFile",
                                /* add_endl */ true, options, llvmModule, targetMachine.get(),
                                outfile->os()))) {
            return llvm::failure();
        }
        outputTiming.stop();

        if (options.verbosity == Verbosity::All) {
            llvm::errs() << "LLC object code generation successful" << "\n";
        }
    } else if (llvmModule) {
        outfile->os() << *llvmModule;
    } else if (mlirModule) {
        if (options.shouldEmitBytecode) {
            if (failed(mlir::writeBytecodeToFile(mlirModule.get(), outfile->os()))) {
                return llvm::failure();
            }
        } else {
            mlirModule->print(outfile->os(), opPrintingFlags);
        }
    }

    outfile->os().flush();
    if (outfile->os().has_error()) {
        llvm::errs() << "Failed to write output: " << outfile->os().error().message() << "\n";
        outfile->os().clear_error();
        return llvm::failure();
    }
    outfile->keep();

    return llvm::success();
}

int QuantumDriverMainFromCL(int argc, char **argv) {
    catalyst::configureBugReportMsg();

    namespace cl = llvm::cl;
    // Command-line options

    // ATTENTION
    // ---------
    // Any modifications made to the command-line interface should be documented in
    // doc/catalyst-cli/catalyst-cli.rst
    cl::OptionCategory CatalystCat("Catalyst CLI Options", "");
    cl::opt<std::string> WorkspaceDir("workspace", cl::desc("Workspace directory"), cl::init("."),
                                      cl::cat(CatalystCat));
    cl::opt<std::string> ModuleName("module-name", cl::desc("Module name"),
                                    cl::init("catalyst_module"), cl::cat(CatalystCat));

    cl::opt<enum SaveTemps> SaveAfterEach(
        "save-ir-after-each", cl::desc("Keep intermediate files after each pass or pipeline"),
        cl::values(clEnumValN(SaveTemps::AfterPassChanged, "changed",
                              "Save IR after each pass (only if changed)")),
        cl::values(clEnumValN(SaveTemps::AfterPass, "pass",
                              "Save IR after each pass (even if unchanged)")),
        cl::values(clEnumValN(SaveTemps::AfterPipeline, "pipeline", "Save IR after each pipeline")),
        cl::init(SaveTemps::None), cl::cat(CatalystCat));
    cl::opt<bool> KeepIntermediate(
        "keep-intermediate", cl::desc("Keep intermediate files"), cl::init(false),
        cl::callback([&](const bool &) { SaveAfterEach.setValue(SaveTemps::AfterPipeline); }),
        cl::cat(CatalystCat));
    cl::opt<bool> UseNameLocAsPrefix("use-nameloc-as-prefix",
                                     cl::desc("Use name location as prefix"), cl::init(false),
                                     cl::cat(CatalystCat));
    cl::opt<bool> AsyncQNodes("async-qnodes", cl::desc("Enable asynchronous QNodes"),
                              cl::init(false), cl::cat(CatalystCat));
    cl::opt<bool> Verbose("verbose", cl::desc("Set verbose"), cl::init(false),
                          cl::cat(CatalystCat));
    cl::list<std::string> CatalystPipeline(
        "catalyst-pipeline", cl::desc("Catalyst Compiler pass pipelines"), cl::ZeroOrMore,
        cl::CommaSeparated, cl::cat(CatalystCat));
    cl::opt<std::string> CheckpointStage("checkpoint-stage", cl::desc("Checkpoint stage"),
                                         cl::init(""), cl::cat(CatalystCat));
    cl::opt<enum Action> LoweringAction(
        "tool", cl::desc("Select the tool to isolate"),
        cl::values(clEnumValN(Action::OPT, "opt", "run quantum-opt on the MLIR input")),
        cl::values(clEnumValN(Action::Translate, "translate",
                              "run mlir-translate on the MLIR LLVM dialect")),
        cl::values(clEnumValN(Action::LLVMOpt, "llvm-opt",
                              "run Catalyst's LLVM transformations on LLVM IR input")),
        cl::values(clEnumValN(Action::LLC, "llc", "run backend code generation on LLVM IR input")),
        cl::values(clEnumValN(Action::OptTranslate, "opt-translate",
                              "run quantum-opt and mlir-translate on MLIR input")),
        cl::values(clEnumValN(Action::OptTranslateLLVM, "opt-translate-llvm",
                              "run quantum-opt, mlir-translate, and LLVM transformations")),
        cl::values(clEnumValN(Action::All, "all",
                              "run quantum-opt, mlir-translate, LLVM transformations, and llc")),
        cl::init(Action::All), cl::cat(CatalystCat));
    cl::opt<bool> DumpPassPipeline("dump-catalyst-pipeline",
                                   cl::desc("Print the pipeline that will be run"), cl::init(false),
                                   cl::cat(CatalystCat));
    cl::opt<bool> DumpModuleScope("dump-module-scope",
                                  cl::desc("Print the whole module in intermediate files"),
                                  cl::init(true), cl::cat(CatalystCat));

    // Create dialect registry
    mlir::DialectRegistry registry;
    mlir::registerAllPasses();
    catalyst::registerAllPasses();
    catalyst::pbc::registerPBCResourceAnalysisExtensions();
    registerAllCatalystPipelines();
    mlirRegisterAllStablehloPasses();
    mlir::stablehlo::registerOptimizationPasses();
    registerAllCatalystDialects(registry);
    registerLLVMTranslations(registry);

    // Register bufferization interfaces
    catalyst::registerBufferizableOpInterfaceExternalModels(registry);
    catalyst::gradient::registerBufferizableOpInterfaceExternalModels(registry);
    catalyst::quantum::registerBufferizableOpInterfaceExternalModels(registry);
    catalyst::qecp::registerBufferizableOpInterfaceExternalModels(registry);
    catalyst::transport::registerBufferizableOpInterfaceExternalModels(registry);
    catalyst::executor::registerBufferizableOpInterfaceExternalModels(registry);

    // Register and parse command line options.
    std::string inputFilename, outputFilename;
    std::string helpStr = "Catalyst Command Line Interface options. \n"
                          "Below, there is a complete list of options for the Catalyst CLI tool"
                          "In the first section, you can find the options that are used to"
                          "configure the Catalyst compiler. Next, you can find the options"
                          "specific to the mlir-opt tool.\n";
    std::tie(inputFilename, outputFilename) =
        registerAndParseCLIOptions(argc, argv, helpStr, registry);
    llvm::InitLLVM y(argc, argv);
    MlirOptMainConfig config = MlirOptMainConfig::createFromCLOptions();

    if (config.shouldShowDialects()) {
        llvm::outs() << "Available Dialects: ";
        interleave(registry.getDialectNames(), llvm::outs(), ",");
        llvm::outs() << "\n";
        return 0;
    }

    if (config.shouldListPasses()) {
        mlir::printRegisteredPasses();
        return 0;
    }

    if ((LoweringAction == Action::All || LoweringAction == Action::LLC) &&
        cl::getRegisteredOptions()["o"]->getNumOccurrences() == 0) {
        outputFilename = ModuleName + ".o";
    }

    std::unique_ptr<CompilerOutput> output(new CompilerOutput());
    assert(output);
    output->outputFilename = outputFilename;
    llvm::raw_string_ostream errStream{output->diagnosticMessages};

    // Read the input IR file
    std::string source = readInputFile(inputFilename);
    if (source.empty()) {
        llvm::errs() << "Error: Unable to read input file: " << inputFilename << "\n";
        return 1;
    }

    CompilerOptions options{.source = source,
                            .workspace = WorkspaceDir,
                            .moduleName = ModuleName,
                            .diagnosticStream = errStream,
                            .keepIntermediate = SaveAfterEach,
                            .dumpModuleScope = DumpModuleScope,
                            .useNameLocAsPrefix = UseNameLocAsPrefix,
                            .asyncQnodes = AsyncQNodes,
                            .verbosity = Verbose ? Verbosity::All : Verbosity::Urgent,
                            .pipelinesCfg = parsePipelines(CatalystPipeline),
                            .checkpointStage = CheckpointStage,
                            .loweringAction = LoweringAction,
                            .dumpPassPipeline = DumpPassPipeline,
                            .shouldEmitBytecode = config.shouldEmitBytecode()};

    mlir::LogicalResult result = QuantumDriverMain(options, *output, registry);

    errStream.flush();

    if (mlir::failed(result)) {
        llvm::errs() << "Compilation failed:\n" << output->diagnosticMessages << "\n";
        return llvm::to_underlying(ErrorCode::Failure);
    }

    if (Verbose) {
        llvm::errs() << "Compilation successful:\n" << output->diagnosticMessages << "\n";
    }
    return llvm::to_underlying(ErrorCode::Success);
}
