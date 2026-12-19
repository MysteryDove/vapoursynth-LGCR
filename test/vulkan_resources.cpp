// Offline RADV probe invoked by vulkan_resources.py under Mesa's amdgpu
// drm-shim. Create a compute pipeline and inspect its executable, never submit.
#include <vulkan/vulkan_core.h>

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

static void check(VkResult result, const char *operation) {
    if (result != VK_SUCCESS)
        throw std::runtime_error(std::string(operation) + " failed with VkResult " + std::to_string(result));
}

int main(int argc, char **argv) try {
    if (argc != 5 || !std::getenv("AMDGPU_GPU_ID") || !std::getenv("LD_PRELOAD"))
        throw std::runtime_error("Run via vulkan_resources.py with the AMD null driver");
    std::ifstream file(argv[1], std::ios::binary | std::ios::ate);
    const auto bytes = static_cast<std::streamsize>(file.tellg());
    if (bytes < 20 || bytes % 4)
        throw std::runtime_error("Invalid SPIR-V size");
    std::vector<uint32_t> code(bytes / 4);
    file.seekg(0);
    if (!file.read(reinterpret_cast<char *>(code.data()), bytes) || code[0] != 0x07230203)
        throw std::runtime_error("Invalid SPIR-V module");

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo instanceInfo{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    instanceInfo.pApplicationInfo = &app;
    VkInstance instance;
    check(vkCreateInstance(&instanceInfo, nullptr, &instance), "vkCreateInstance");
    uint32_t count = 1;
    VkPhysicalDevice gpu;
    check(vkEnumeratePhysicalDevices(instance, &count, &gpu), "vkEnumeratePhysicalDevices");
    if (!count)
        throw std::runtime_error("No AMD device. Match the drm-shim and RADV versions");

    VkPhysicalDeviceShaderCorePropertiesAMD cores{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CORE_PROPERTIES_AMD};
    VkPhysicalDeviceDriverProperties driver{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES, &cores};
    VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &driver};
    vkGetPhysicalDeviceProperties2(gpu, &props);
    if (driver.driverID != VK_DRIVER_ID_MESA_RADV || !cores.wavefrontsPerSimd)
        throw std::runtime_error("Expected RADV with shader core properties");

    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR stats{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR};
    stats.pipelineExecutableInfo = VK_TRUE;
    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, &stats};
    f13.subgroupSizeControl = VK_TRUE;
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f13};
    f12.bufferDeviceAddress = f12.scalarBlockLayout = f12.storageBuffer8BitAccess = f12.shaderInt8 = VK_TRUE;
    f12.shaderSubgroupExtendedTypes = VK_TRUE;
    VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &f12};
    f11.storageBuffer16BitAccess = VK_TRUE;
    VkPhysicalDeviceFeatures features{};
    features.shaderInt16 = features.shaderFloat64 = VK_TRUE;
    float priority = 1.0f;
    VkDeviceQueueCreateInfo queue{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    queue.queueCount = 1;
    queue.pQueuePriorities = &priority;
    const char *extension = VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME;
    VkDeviceCreateInfo deviceInfo{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f11};
    deviceInfo.pEnabledFeatures = &features;
    deviceInfo.queueCreateInfoCount = 1;
    deviceInfo.pQueueCreateInfos = &queue;
    deviceInfo.enabledExtensionCount = 1;
    deviceInfo.ppEnabledExtensionNames = &extension;
    VkDevice device;
    check(vkCreateDevice(gpu, &deviceInfo, nullptr, &device), "vkCreateDevice");

    // LGCR shaders use device addresses in a single push constant block.
    const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, 128};
    VkPipelineLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    layoutInfo.pushConstantRangeCount = 1;
    layoutInfo.pPushConstantRanges = &push;
    VkPipelineLayout layout;
    check(vkCreatePipelineLayout(device, &layoutInfo, nullptr, &layout), "vkCreatePipelineLayout");
    VkShaderModuleCreateInfo shaderInfo{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    shaderInfo.pCode = code.data();
    shaderInfo.codeSize = bytes;
    VkShaderModule shader;
    check(vkCreateShaderModule(device, &shaderInfo, nullptr, &shader), "vkCreateShaderModule");

    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo size{
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
    size.requiredSubgroupSize = std::stoul(argv[2]);
    const int32_t values[] = {std::stoi(argv[3]), std::stoi(argv[4])};
    const VkSpecializationMapEntry entries[] = {{0, 0, 4}, {1, 4, 4}};
    const VkSpecializationInfo spec{values[1] == -1 ? 1u : 2u, entries, sizeof(values), values};
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.flags = VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;
    ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.pNext = size.requiredSubgroupSize ? &size : nullptr;
    ci.stage.module = shader;
    ci.stage.pName = "main";
    if (values[0] || values[1] != -1) ci.stage.pSpecializationInfo = &spec;
    ci.layout = layout;
    VkPipeline pipeline;
    check(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &ci, nullptr, &pipeline), "vkCreateComputePipelines");

    auto getProps = reinterpret_cast<PFN_vkGetPipelineExecutablePropertiesKHR>(
        vkGetDeviceProcAddr(device, "vkGetPipelineExecutablePropertiesKHR"));
    auto getStats = reinterpret_cast<PFN_vkGetPipelineExecutableStatisticsKHR>(
        vkGetDeviceProcAddr(device, "vkGetPipelineExecutableStatisticsKHR"));
    if (!getProps || !getStats)
        throw std::runtime_error("Missing pipeline statistics entry points");
    VkPipelineInfoKHR info{VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR, nullptr, pipeline};
    VkPipelineExecutablePropertiesKHR executable{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR};
    count = 1;
    check(getProps(device, &info, &count, &executable), "vkGetPipelineExecutablePropertiesKHR");
    if (!count || !executable.subgroupSize)
        throw std::runtime_error("No compute executable");
    std::cout << "device=" << props.properties.deviceName << "\ndriver=" << driver.driverInfo
              << "\nwave=" << executable.subgroupSize << "\nslots=" << cores.wavefrontsPerSimd << '\n';
    VkPipelineExecutableInfoKHR query{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR, nullptr, pipeline, 0};
    check(getStats(device, &query, &count, nullptr), "vkGetPipelineExecutableStatisticsKHR");
    std::vector<VkPipelineExecutableStatisticKHR> counters(count, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR});
    check(getStats(device, &query, &count, counters.data()), "vkGetPipelineExecutableStatisticsKHR");
    for (const auto &c : counters)
        if (c.format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR)
            std::cout << c.name << '=' << c.value.u64 << '\n';

    vkDestroyPipeline(device, pipeline, nullptr);
    vkDestroyShaderModule(device, shader, nullptr);
    vkDestroyPipelineLayout(device, layout, nullptr);
    vkDestroyDevice(device, nullptr);
    vkDestroyInstance(instance, nullptr);
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
