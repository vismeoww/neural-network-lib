add_library(TensorLib
  Tensor.cpp
)
add_library(CPUNNLib
    CPU/CPUGraph.cpp
)
add_library(NNLib 
    MLIR/MLIRGraph.cpp
    MLIR/MLIROp.cpp
)
set_property(TARGET TensorLib PROPERTY POSITION_INDEPENDENT_CODE ON)
set_property(TARGET NNLib PROPERTY POSITION_INDEPENDENT_CODE ON)
set_property(TARGET CPUNNLib PROPERTY POSITION_INDEPENDENT_CODE ON)

if(NOT LLVM_ENABLE_RTTI)
  target_compile_options(NNLib PRIVATE -fno-rtti)
endif()

target_include_directories(TensorLib PUBLIC ${PROJECT_ROOT_DIR}/include)
target_include_directories(NNLib PUBLIC ${PROJECT_ROOT_DIR}/include)
target_include_directories(CPUNNLib PUBLIC ${PROJECT_ROOT_DIR}/include)

target_link_libraries(CPUNNLib PUBLIC TensorLib)
target_link_libraries(NNLib PUBLIC TensorLib)

target_link_libraries(NNLib PRIVATE 
  LLVMSupport
  MLIRIR
  MLIRSupport
  MLIRFuncDialect
  MLIRLinalgDialect
  MLIRTensorDialect
  MLIRArithDialect
  MLIRRegisterAllDialects
  MLIRBuiltinToLLVMIRTranslation
  MLIRLLVMToLLVMIRTranslation
  MLIRExecutionEngine
)
