#include <cstdint>
#include <cstdio>
#include <vector>

#include "acl/acl.h"
#include "aclnnop/aclnn_adaptive_max_pool3d.h"

namespace {

constexpr int32_t kDeviceId = 0;

#define CHECK_ACL(expr)                                                         \
    do {                                                                        \
        const auto status = (expr);                                             \
        if (status != ACL_SUCCESS) {                                            \
            std::fprintf(stderr, "%s failed: %d\n", #expr, static_cast<int>(status)); \
            return static_cast<int>(status);                                    \
        }                                                                       \
    } while (0)

int64_t Numel(const std::vector<int64_t>& shape)
{
    int64_t result = 1;
    for (const int64_t dim : shape) {
        result *= dim;
    }
    return result;
}

std::vector<int64_t> ContiguousStrides(const std::vector<int64_t>& shape)
{
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    return strides;
}

aclTensor* MakeTensor(const std::vector<int64_t>& shape, aclDataType dtype, void* address)
{
    const auto strides = ContiguousStrides(shape);
    return aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0,
                           ACL_FORMAT_NCHW, shape.data(), shape.size(), address);
}

}  // namespace

int main()
{
    const std::vector<int64_t> inputShape = {17, 782, 8, 7};
    const std::vector<int64_t> outputSizeValues = {1, 1, 1};
    const std::vector<int64_t> outputShape = {17, 1, 1, 1};
    const size_t inputBytes = static_cast<size_t>(Numel(inputShape)) * sizeof(uint16_t);
    const size_t outputBytes = static_cast<size_t>(Numel(outputShape)) * sizeof(uint16_t);
    const size_t indicesBytes = static_cast<size_t>(Numel(outputShape)) * sizeof(int32_t);

    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(kDeviceId));
    aclrtStream stream = nullptr;
    CHECK_ACL(aclrtCreateStream(&stream));

    void* inputAddress = nullptr;
    void* outputAddress = nullptr;
    void* indicesAddress = nullptr;
    CHECK_ACL(aclrtMalloc(&inputAddress, inputBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&outputAddress, outputBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&indicesAddress, indicesBytes, ACL_MEM_MALLOC_HUGE_FIRST));

    std::vector<uint16_t> hostInput(Numel(inputShape));
    for (size_t i = 0; i < hostInput.size(); ++i) {
        hostInput[i] = static_cast<uint16_t>(0x3c00 + (i % 16));  // finite fp16 values near 1.0
    }
    CHECK_ACL(aclrtMemcpy(inputAddress, inputBytes, hostInput.data(), inputBytes,
                          ACL_MEMCPY_HOST_TO_DEVICE));

    aclTensor* input = MakeTensor(inputShape, ACL_FLOAT16, inputAddress);
    aclTensor* output = MakeTensor(outputShape, ACL_FLOAT16, outputAddress);
    aclTensor* indices = MakeTensor(outputShape, ACL_INT32, indicesAddress);
    if (input == nullptr || output == nullptr || indices == nullptr) {
        std::fprintf(stderr, "aclCreateTensor failed\n");
        return 1;
    }
    const aclIntArray* outputSize =
        aclCreateIntArray(outputSizeValues.data(), outputSizeValues.size());
    if (outputSize == nullptr) {
        std::fprintf(stderr, "aclCreateIntArray failed\n");
        return 1;
    }

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    CHECK_ACL(aclnnAdaptiveMaxPool3dGetWorkspaceSize(
        input, outputSize, output, indices, &workspaceSize, &executor));

    void* workspace = nullptr;
    if (workspaceSize != 0) {
        CHECK_ACL(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
    }

    std::printf("op=aclnnAdaptiveMaxPool3d input_shape=[17,782,8,7] "
                "output_size=[1,1,1] output_shape=[17,1,1,1] dtype=float16 "
                "indices_dtype=int32 elements=%zu workspace=%llu\n",
                hostInput.size(), static_cast<unsigned long long>(workspaceSize));
    std::fflush(stdout);

    // Exactly one operator invocation. This binary is intended for msopprof simulator only.
    CHECK_ACL(aclnnAdaptiveMaxPool3d(workspace, workspaceSize, executor, stream));
    CHECK_ACL(aclrtSynchronizeStream(stream));

    aclDestroyTensor(input);
    aclDestroyTensor(output);
    aclDestroyTensor(indices);
    aclDestroyIntArray(outputSize);
    if (workspace != nullptr) {
        aclrtFree(workspace);
    }
    aclrtFree(inputAddress);
    aclrtFree(outputAddress);
    aclrtFree(indicesAddress);
    aclrtDestroyStream(stream);
    aclrtResetDevice(kDeviceId);
    aclFinalize();
    return 0;
}
