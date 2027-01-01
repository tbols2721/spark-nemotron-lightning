// Independent, scalar CUDA reference for 16 synthetic E2M1 values.
// This is not a checkpoint loader or native FP4 tensor-core kernel.
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <iomanip>
#include <iostream>
#include <locale>

struct Input {
    std::uint64_t packed;
    unsigned scale_code;
    double multiplier;
};

static int hex_digit(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}
static bool digit(char c) { return c >= '0' && c <= '9'; }

static bool parse(const char* payload, const char* scale, const char* multiplier,
                  Input& out) {
    if (std::strlen(payload) != 16 || std::strlen(scale) < 1 ||
        std::strlen(scale) > 3 || std::strlen(multiplier) < 1 ||
        std::strlen(multiplier) > 64) return false;
    std::uint64_t packed = 0;
    for (unsigned i = 0; i < 8; ++i) {
        int hi = hex_digit(payload[2*i]), lo = hex_digit(payload[2*i+1]);
        if (hi < 0 || lo < 0) return false;
        packed |= std::uint64_t((hi << 4) | lo) << (8*i);
    }
    unsigned scale_code = 0;
    for (const char* p = scale; *p; ++p) {
        if (!digit(*p)) return false;
        scale_code = scale_code * 10 + unsigned(*p - '0');
    }
    // E4M3FN scale must be finite and nonnegative, including +0.
    if (scale_code > 126) return false;
    // Require bounded, ASCII decimal syntax; no locale, hex, NaN or whitespace.
    const char* p = multiplier;
    bool have_digit = false;
    while (digit(*p)) { have_digit = true; ++p; }
    if (*p == '.') {
        ++p;
        while (digit(*p)) { have_digit = true; ++p; }
    }
    if (!have_digit) return false;
    if (*p == 'e' || *p == 'E') {
        ++p;
        if (*p == '+' || *p == '-') ++p;
        if (!digit(*p)) return false;
        while (digit(*p)) ++p;
    }
    if (*p) return false;
    char* end = nullptr;
    errno = 0;
    double factor = std::strtod(multiplier, &end);
    if (errno == ERANGE || end != p || !std::isfinite(factor) ||
        !(factor > 0 && factor <= 1e12)) return false;
    out = {packed, scale_code, factor};
    return true;
}

__device__ static double fp4(unsigned nibble) {
    unsigned exponent = (nibble >> 1) & 3;
    unsigned fraction = nibble & 1;
    double magnitude = exponent == 0 ? fraction * 0.5
        : ldexp(1.0 + 0.5 * fraction, int(exponent) - 1);
    return nibble & 8 ? -magnitude : magnitude;
}

__device__ static double e4m3fn(unsigned code) {
    unsigned exponent = (code >> 3) & 15;
    unsigned fraction = code & 7;
    return exponent == 0 ? ldexp(fraction / 8.0, -6)
        : ldexp(1.0 + fraction / 8.0, int(exponent) - 7);
}

__global__ void scalar_block(Input input, double* result) {
    // Exactly 16 threads, one block; serial dot in lane 0 preserves the
    // CPU oracle's operation order. No tensor-core or precision-speed claim.
    __shared__ double values[16];
    unsigned lane = threadIdx.x;
    unsigned nibble = unsigned((input.packed >> (4*lane)) & 15);
    double value = fp4(nibble) * (e4m3fn(input.scale_code) * input.multiplier);
    values[lane] = value;
    result[lane] = value;
    __syncthreads();
    if (lane == 0) {
        double dot = 0;
        for (unsigned i = 0; i < 16; ++i) dot += values[i] * ((i+1) / 16.0);
        result[16] = dot;
    }
}

static bool cuda_ok(cudaError_t err, const char* phase) {
    if (err == cudaSuccess) return true;
    std::fprintf(stderr, "CUDA %s failed: %s\n", phase, cudaGetErrorName(err));
    return false;
}

int main(int argc, char** argv) {
    std::cout.imbue(std::locale::classic());
    bool validate_only = argc == 5 && std::strcmp(argv[1], "--validate-only") == 0;
    bool run = argc == 5 && std::strcmp(argv[1], "--run") == 0;
    Input input{};
    // These checks precede the first CUDA runtime API call.
    if ((!validate_only && !run) || !parse(argv[2], argv[3], argv[4], input)) {
        std::fputs("Invalid arguments: use --validate-only or --run, 16 hex digits, scale 0..126, positive multiplier <= 1e12.\n", stderr);
        return 2;
    }
    if (validate_only) {
        std::cout << "{\"kind\":\"validated-host-input\",\"cuda_called\":false}\n";
        return 0;
    }
    int count = 0;
    if (!cuda_ok(cudaGetDeviceCount(&count), "device count")) return 3;
    if (count != 1) {
        std::fputs("Require one visible SM12.1 compute device.\n", stderr);
        return 3;
    }
    cudaDeviceProp prop{};
    if (!cuda_ok(cudaGetDeviceProperties(&prop, 0), "device properties")) return 3;
    if (prop.major != 12 || prop.minor != 1) {
        std::fputs("Require actual compute capability 12.1.\n", stderr);
        return 3;
    }
    double* device = nullptr;
    if (!cuda_ok(cudaMalloc(reinterpret_cast<void**>(&device), 17 * sizeof(double)), "allocation")) return 3;
    double host[17]{};
    scalar_block<<<1,16>>>(input, device);
    bool ok = cuda_ok(cudaGetLastError(), "launch") &&
              cuda_ok(cudaDeviceSynchronize(), "synchronize") &&
              cuda_ok(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost), "copy");
    bool freed = cuda_ok(cudaFree(device), "free");
    if (!ok || !freed) return 3;
    for (double value : host) if (!std::isfinite(value)) {
        std::fputs("Nonfinite result.\n", stderr);
        return 3;
    }
    std::cout << std::setprecision(17) << std::showpoint
              << "{\"kind\":\"synthetic-cuda-fp4-reference\",\"compute_capability\":\"12.1\",\"decoded\":[";
    for (unsigned i=0; i<16; ++i) {
        if (i) std::cout << ',';
        std::cout << host[i];
    }
    std::cout << "],\"dot\":" << host[16] << "}\n";
    return 0;
}
