#include <cuda_runtime.h>
#include <iostream>

int main() {
    int deviceCount;
    cudaGetDeviceCount(&deviceCount);
    
    std::cout << "Number of CUDA devices: " << deviceCount << std::endl;
    
    if (deviceCount == 0) {
        std::cout << "No CUDA devices found!" << std::endl;
        return 1;
    }
    
    for (int i = 0; i < deviceCount; i++) {
        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, i);
        
        std::cout << "\nDevice " << i << ": " << prop.name << std::endl;
        std::cout << "Compute capability: " << prop.major << "." << prop.minor << std::endl;
        std::cout << "SM count: " << prop.multiProcessorCount << std::endl;
        std::cout << "Global memory: " << prop.totalGlobalMem / (1024*1024*1024) << " GB" << std::endl;
        
        // Check if sm_120 (compute capability 12.0) is supported
        if (prop.major == 12 && prop.minor == 0) {
            std::cout << "✓ sm_120 compute capability detected!" << std::endl;
        } else {
            std::cout << "⚠ Compute capability is sm_" << prop.major << prop.minor << std::endl;
        }
    }
    
    return 0;
}