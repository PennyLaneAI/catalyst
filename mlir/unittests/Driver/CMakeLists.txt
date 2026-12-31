add_catalyst_unittest(CatalystDriverTests
    PrepareForWindowsDLL.cpp
)

target_link_libraries(CatalystDriverTests PRIVATE
    CatalystCompilerDriver
    LLVMAsmParser
)
