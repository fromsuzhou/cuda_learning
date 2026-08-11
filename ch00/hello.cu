#include <stdio.h>


__global__ void hello()
{
    printf("Hello CUDA from GPU!\n");
}


int main()
{
    hello<<<1,1>>>();

    cudaDeviceSynchronize();

    printf("Hello from CPU!\n");

    return 0;
}