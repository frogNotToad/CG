#include "application.hpp"
#include "math.hpp"

#include <cmath>
#include <cstddef>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>

#include <imgui.h>
#include <lodepng.h>

namespace application {

using graphics::internal::context;
using math::Mat4;
using math::Vec3;
using math::Vec4;
using std::vector;
using std::sin;
using std::cos;

namespace {

struct Vertex {
	Vec3 position;
	Vec3 normal;
	float u;
	float v;
};

struct MarkerVertex {
	Vec3 position;
	Vec3 color;	
};

struct alignas(16) SceneUniforms {
	Mat4 view_projection;
	Mat4 shadow_projection;
	Vec4 camera_position;
	Vec4 camera_forward_ortho;
	Vec4 directional_direction;
	Vec4 directional_color_intensity;
	Vec4 ambient;
	uint32_t point_count;
	uint32_t spot_count;
	uint32_t padding[2];
};

struct alignas(16) ModelUniforms {
	Mat4 model;
	Vec4 specular_shininess;
};

struct alignas(16) PointLight {
	Vec4 position_intensity;
	Vec4 color;
};

struct alignas(16) SpotLightData {
	PointLight light;
	Vec4 direction_cos_inner;
	Vec4 cos_outer_pad;
};

struct SpotLight {
	PointLight light;
	float yaw;
	float pitch;
	float inner_angle;
	float outer_angle;
};

struct Buffer {
	VkBuffer buffer;
	VmaAllocation allocation;
	void* data;
};

struct Upload {
	VkCommandPool pool;
	VkCommandBuffer commands;
	vector<Buffer> staging;
};

struct Texture {
	VkImage image;
	VmaAllocation allocation;
	VkImageView view;
};

enum class PipelineKind {
	Scene,
	Marker,
	Shadow,
};

struct Model {
	Vec3 position;
	Vec3 rotation;
	Vec3 scale;

	bool playing;
	float speed;
	float radius;
	float height;
	int turns;
	float time;
	Vec4 specular_shininess = {1.0f, 1.0f, 1.0f, 48.0f};

	Mat4 model_matrix;
};

const int stacks = 8;
const int slices = 10;
const int sphere_count = 3;
const int model_count = sphere_count + 1;
const char* model_names[model_count] = { "Центральная", "Спутник 1", "Спутник 2", "Пол" };

constexpr uint32_t shadow_map_size = 2048;
constexpr VkImageSubresourceRange shadow_map_range = {
	.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT,
	.levelCount = 1,
	.layerCount = 1,
};

Model models[model_count] = {
	{ { 0, 0, 0 }, { 0, 0, 0 }, { 1.5f, 1.5f, 1.5f }, false, 0.5f, 0.0f, 0.0f, 1, 0.0f },
	{ { -3.0f, -0.5f, 0 }, { 0, 0, 0 }, { 0.9f, 0.9f, 0.9f }, false, 0.6f, 0.0f, 0.0f, 5, 0.0f },
	{ { 3.0f, -0.5f, 0 }, { 30, 0, 0 }, { 0.85f, 1.0f, 0.85f }, false, 0.3f, 0.0f, 0.0f, 3, 0.0f },
	{ { 0, -1.52f, 0 }, { 0, 0, 0 }, { 1, 1, 1 }, false, 0, 0, 0, 1, 0 },
};

int selected = 0;
int projection_type = 0;
Vec3 eye = {-1.5f, 3.5f, 12.0f};
float fov = 45.0f;
float camera_yaw = 180.0f;
float camera_pitch = -18.0f;
float camera_roll = 0.0f;
float ortho_height = 10.0f;

float directional_yaw = 45.0f;
float directional_pitch = -40.0f;
Vec4 directional_color_intensity = {1.0f, 1.0f, 1.0f, 0.75f};
Vec4 ambient_color_intensity = {1.0f, 1.0f, 1.0f, 0.12f};
bool show_markers = true;

float shadow_width = 24.0f;
float shadow_depth_bias = 4.0f;
float shadow_slope_bias = 1.5f;

const int max_lights = 32;
const int cone_segments = 32;
const PointLight default_point_light = {{-2.5f, 2.0f, 1.5f, 7.0f}, {1.0f, 0.4f, 0.15f, 0.0f}};
vector<PointLight> point_lights = {default_point_light};
int selected_point = 0;

const SpotLight default_spot_light = {
	{{2.5f, 3.0f, 3.0f, 17.0f}, {0.35f, 0.65f, 1.0f, 0.0f}},
	165.0f, -70.0f, 13.0f, 25.0f,
};
vector<SpotLight> spot_lights = {default_spot_light};
int selected_spot = 0;

double last_time = 0.0;


Buffer vertex_buffer;
Buffer index_buffer;
Buffer marker_buffer = {};
vector<Vec3> sphere_positions;
vector<MarkerVertex> marker_vertices;
uint32_t sphere_index_count;
int32_t sphere_vertex_count;

SceneUniforms scene = {};
Buffer scene_buffer = {};
Buffer model_buffer = {};
VkDeviceSize model_stride = 0;
Buffer point_buffer = {};
Buffer spot_buffer = {};
VkSampler texture_sampler = VK_NULL_HANDLE;
Texture albedo_texture = {};
Texture shadow_map = {};
VkFormat shadow_format = VK_FORMAT_UNDEFINED;
VkSampler shadow_sampler = VK_NULL_HANDLE;
bool shadow_map_ready = false;
VkDescriptorSet scene_set = VK_NULL_HANDLE;
VkDescriptorSet model_set = VK_NULL_HANDLE;
VkDescriptorSetLayout scene_layout = VK_NULL_HANDLE;
VkDescriptorSetLayout model_layout = VK_NULL_HANDLE;
VkPipelineLayout pipeline_layout;
VkPipeline pipeline;
VkPipeline shadow_pipeline;
VkPipeline marker_pipeline;
VkPipeline line_pipeline;
VkDescriptorPool descriptor_pool;

Buffer createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, bool device_local = false) {
	VkBufferCreateInfo create_info = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = size,
		.usage = usage,
	};

	VmaAllocationCreateInfo alloc_info = {
		.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT,
		.usage = VMA_MEMORY_USAGE_AUTO,
		.requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
	};
	if (device_local) {
		alloc_info = {
			.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
			.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
		};
	}

	Buffer buffer = {};
	VmaAllocationInfo info = {};

	if (vmaCreateBuffer(context.allocator, &create_info, &alloc_info, &buffer.buffer, &buffer.allocation, &info) != VK_SUCCESS) {
		return {};
	}

	buffer.data = info.pMappedData;
	return buffer;
}

bool beginUpload(Upload& upload) {
	VkCommandPoolCreateInfo pool_info = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
		.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
		.queueFamilyIndex = context.graphics_queue_index,
	};
	if (vkCreateCommandPool(context.device, &pool_info, nullptr, &upload.pool) != VK_SUCCESS) {
		return false;
	}

	VkCommandBufferAllocateInfo allocate_info = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
		.commandPool = upload.pool,
		.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
		.commandBufferCount = 1,
	};
	if (vkAllocateCommandBuffers(context.device, &allocate_info, &upload.commands) != VK_SUCCESS) {
		return false;
	}

	VkCommandBufferBeginInfo begin_info = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};
	return vkBeginCommandBuffer(upload.commands, &begin_info) == VK_SUCCESS;
}

bool submitUpload(const Upload& upload) {
	if (vkEndCommandBuffer(upload.commands) != VK_SUCCESS) {
		return false;
	}

	VkSubmitInfo submit = {
		.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
		.commandBufferCount = 1,
		.pCommandBuffers = &upload.commands,
	};
	if (vkQueueSubmit(context.graphics_queue, 1, &submit, VK_NULL_HANDLE) != VK_SUCCESS) {
		return false;
	}

	return vkQueueWaitIdle(context.graphics_queue) == VK_SUCCESS;
}

void destroyUpload(const Upload& upload) {
	vkDestroyCommandPool(context.device, upload.pool, nullptr);
	for (const Buffer& buffer : upload.staging) {
		vmaDestroyBuffer(context.allocator, buffer.buffer, buffer.allocation);
	}
}

VkBuffer stageData(Upload& upload, const void* data, size_t size) {
	Buffer staging = createBuffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
	if (!staging.buffer) {
		return VK_NULL_HANDLE;
	}

	std::memcpy(staging.data, data, size);
	upload.staging.push_back(staging);
	return staging.buffer;
}

bool uploadBuffer(Upload& upload, const void* data, size_t size, VkBufferUsageFlags usage, Buffer& buffer) {
	VkBuffer staging = stageData(upload, data, size);
	if (!staging) {
		return false;
	}

	buffer = createBuffer(size, usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);
	if (!buffer.buffer) {
		return false;
	}

	VkBufferCopy copy = {.size = size};
	vkCmdCopyBuffer(upload.commands, staging, buffer.buffer, 1, &copy);
	return true;
}

bool loadTexture(Upload& upload, const char* path, VkFormat format, Texture& texture) {
	vector<unsigned char> pixels;
	unsigned width, height;
	unsigned error = lodepng::decode(pixels, width, height, path);
	if (error != 0) {
		std::cerr << "Error" << path << ": " << lodepng_error_text(error) << '\n';
		return false;
	}
	VkBuffer staging = stageData(upload, pixels.data(), pixels.size());
	if (!staging) {
		return false;
	}

	VkImageCreateInfo image_info = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
		.imageType = VK_IMAGE_TYPE_2D,
		.format = format,
		.extent = {width, height, 1},
		.mipLevels = 1,
		.arrayLayers = 1,
		.samples = VK_SAMPLE_COUNT_1_BIT,
		.tiling = VK_IMAGE_TILING_OPTIMAL,
		.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
		.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
	};
	VmaAllocationCreateInfo alloc_info = {
		.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
		.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
	};
	if (vmaCreateImage(context.allocator, &image_info, &alloc_info, &texture.image,
	                   &texture.allocation, nullptr) != VK_SUCCESS) {
		return false;
	}

	VkImageSubresourceRange range = {
		.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
		.levelCount = 1,
		.layerCount = 1,
	};
	VkImageViewCreateInfo view_info = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
		.image = texture.image,
		.viewType = VK_IMAGE_VIEW_TYPE_2D,
		.format = format,
		.subresourceRange = range,
	};
	if (vkCreateImageView(context.device, &view_info, nullptr, &texture.view) != VK_SUCCESS) {
		return false;
	}

	VkImageMemoryBarrier barrier = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
		.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
		.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.image = texture.image,
		.subresourceRange = range,
	};
	vkCmdPipelineBarrier(upload.commands, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
	                     0, 0, nullptr, 0, nullptr, 1, &barrier);

	VkBufferImageCopy copy = {
		.imageSubresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .layerCount = 1},
		.imageExtent = {width, height, 1},
	};
	vkCmdCopyBufferToImage(upload.commands, staging, texture.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);

	barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
	barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
	barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
	barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	vkCmdPipelineBarrier(upload.commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
	                     0, 0, nullptr, 0, nullptr, 1, &barrier);
	return true;
}

void destroyTexture(const Texture& texture) {
	vkDestroyImageView(context.device, texture.view, nullptr);
	vmaDestroyImage(context.allocator, texture.image, texture.allocation);
}

bool createTextureSampler() {
	VkSamplerCreateInfo sampler_info = {
		.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
		.magFilter = VK_FILTER_LINEAR,
		.minFilter = VK_FILTER_LINEAR,
		.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
		.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
		.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
		.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT,
		.maxLod = 0.0f,
	};
	return vkCreateSampler(context.device, &sampler_info, nullptr, &texture_sampler) == VK_SUCCESS;
}

bool createShadowMap() {
	// Подобрал формат, в который можно писать глубину и из которого можно сэмплировать
	const VkFormat formats[] = {VK_FORMAT_D32_SFLOAT, VK_FORMAT_D16_UNORM};
	const VkFormatFeatureFlags required_features =
		VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
	for (VkFormat format : formats) {
		VkFormatProperties properties = {};
		vkGetPhysicalDeviceFormatProperties(context.physical_device, format, &properties);
		if ((properties.optimalTilingFeatures & required_features) == required_features) {
			shadow_format = format;
			break;
		}
	}
	if (shadow_format == VK_FORMAT_UNDEFINED) {
		std::cerr << "No sampleable depth format for the shadow map\n";
		return false;
	}

	VkImageCreateInfo image_info = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
		.imageType = VK_IMAGE_TYPE_2D,
		.format = shadow_format,
		.extent = {shadow_map_size, shadow_map_size, 1},
		.mipLevels = 1,
		.arrayLayers = 1,
		.samples = VK_SAMPLE_COUNT_1_BIT,
		.tiling = VK_IMAGE_TILING_OPTIMAL,
		.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
	};
	VmaAllocationCreateInfo alloc_info = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
	if (vmaCreateImage(context.allocator, &image_info, &alloc_info, &shadow_map.image,
	                   &shadow_map.allocation, nullptr) != VK_SUCCESS) {
		return false;
	}

	VkImageViewCreateInfo view_info = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
		.image = shadow_map.image,
		.viewType = VK_IMAGE_VIEW_TYPE_2D,
		.format = shadow_format,
		.subresourceRange = shadow_map_range,
	};
	if (vkCreateImageView(context.device, &view_info, nullptr, &shadow_map.view) != VK_SUCCESS) {
		return false;
	}

	// Включил сравнение глубины и поставил глубину 1 за границами карты
	VkSamplerCreateInfo sampler_info = {
		.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
		.magFilter = VK_FILTER_LINEAR,
		.minFilter = VK_FILTER_LINEAR,
		.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
		.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
		.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
		.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
		.compareEnable = VK_TRUE,
		.compareOp = VK_COMPARE_OP_LESS,
		.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE,
	};
	return vkCreateSampler(context.device, &sampler_info, nullptr, &shadow_sampler) == VK_SUCCESS;
}

VkShaderModule loadShader(const char* path) {
	std::ifstream file(path, std::ios::binary);

	vector<char> code((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());

	if (code.empty()) {
		return VK_NULL_HANDLE;
	}

	VkShaderModuleCreateInfo create_info = {
		.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
		.codeSize = code.size(),
		.pCode = reinterpret_cast<const uint32_t*>(code.data())
	};

	VkShaderModule module = VK_NULL_HANDLE;
	vkCreateShaderModule(context.device, &create_info, nullptr, &module);
	return module;
}

bool createSceneMesh(Upload& upload) {
	vector<Vertex> vertices;

	for (int i = 0; i <= stacks; ++i) {
		for (int j = 0; j <= slices; ++j) {
			float theta = math::pi * i / stacks;
			float phi = 2 * math::pi * j / slices;

			Vec3 v = {sin(theta) * cos(phi), cos(theta), sin(theta) * sin(phi)};
			Vec3 normal = v;
			float tex_u = float(j) / slices;
			float tex_v = float(i) / stacks;

			vertices.push_back({v, normal, tex_u, tex_v});
		}
	}

	vector<uint32_t> indices;

	for (int i = 0; i < stacks; ++i) {
		for (int j = 0; j < slices; ++j) {
			uint32_t a = i * (slices + 1) + j;
			uint32_t b = a + slices + 1;

			indices.insert(indices.end(), {a, a + 1, b, a + 1, b + 1, b});
		}
	}

	sphere_index_count = uint32_t(indices.size());
	sphere_vertex_count = int32_t(vertices.size());
	sphere_positions.resize(sphere_vertex_count);
	for (int32_t i = 0; i < sphere_vertex_count; ++i) {
		sphere_positions[i] = vertices[i].position;
	}
	vertices.insert(vertices.end(), {
		{{-7.0f, 0.0f, -5.0f}, {0.0f, 1.0f, 0.0f}, 0.0f, 0.0f},
		{{-7.0f, 0.0f,  5.0f}, {0.0f, 1.0f, 0.0f}, 0.0f, 5.0f},
		{{ 7.0f, 0.0f,  5.0f}, {0.0f, 1.0f, 0.0f}, 7.0f, 5.0f},
		{{ 7.0f, 0.0f, -5.0f}, {0.0f, 1.0f, 0.0f}, 7.0f, 0.0f},
	});
	indices.insert(indices.end(), {0, 1, 2, 0, 2, 3});

	if (!uploadBuffer(upload, vertices.data(), vertices.size() * sizeof(Vertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, vertex_buffer) ||
	    !uploadBuffer(upload, indices.data(), indices.size() * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT, index_buffer)) {
		return false;
	}

	VkMemoryBarrier barrier = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
		.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
		.dstAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_INDEX_READ_BIT,
	};
	vkCmdPipelineBarrier(upload.commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_VERTEX_INPUT_BIT,
	                     0, 1, &barrier, 0, nullptr, 0, nullptr);
	return true;
}

bool allocateSet(VkDescriptorSetLayout layout, VkDescriptorSet& set) {
	VkDescriptorSetAllocateInfo allocate_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorPool = descriptor_pool,
		.descriptorSetCount = 1,
		.pSetLayouts = &layout,
	};
	return vkAllocateDescriptorSets(context.device, &allocate_info, &set) == VK_SUCCESS;
}

bool createUniformSet(VkDescriptorSetLayout layout, VkDeviceSize size, Buffer& buffer, VkDescriptorSet& set) {
	buffer = createBuffer(size, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
	if (!buffer.data || !allocateSet(layout, set)) {
		return false;
	}

	VkDescriptorBufferInfo buffer_info = {
		.buffer = buffer.buffer,
		.offset = 0,
		.range = size,
	};

	VkWriteDescriptorSet write = {
		.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		.dstSet = set,
		.dstBinding = 0,
		.descriptorCount = 1,
		.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		.pBufferInfo = &buffer_info,
	};

	vkUpdateDescriptorSets(context.device, 1, &write, 0, nullptr);
	return true;
}

bool createModelSet() {
	if (!allocateSet(model_layout, model_set)) {
		return false;
	}

	VkDescriptorBufferInfo buffer_info = {
		.buffer = model_buffer.buffer,
		.offset = 0,
		.range = sizeof(ModelUniforms),
	};
	VkDescriptorImageInfo texture_info = {
		.sampler = texture_sampler,
		.imageView = albedo_texture.view,
		.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
	};
	VkWriteDescriptorSet writes[] = {
		{
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = model_set,
			.dstBinding = 0,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
			.pBufferInfo = &buffer_info,
		},
		{
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = model_set,
			.dstBinding = 1,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.pImageInfo = &texture_info,
		},
	};
	vkUpdateDescriptorSets(context.device, 2, writes, 0, nullptr);
	return true;
}

bool createDescriptors() {
	VkDescriptorSetLayoutBinding uniform_binding = {
		.binding = 0,
		.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		.descriptorCount = 1,
		.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
	};
	VkDescriptorSetLayoutBinding scene_bindings[] = {
		uniform_binding,
		{1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
		{2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
		{3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
	};

	VkDescriptorSetLayoutCreateInfo create_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = 4,
		.pBindings = scene_bindings,
	};

	if (vkCreateDescriptorSetLayout(context.device, &create_info, nullptr, &scene_layout) != VK_SUCCESS) {
		return false;
	}
	VkDescriptorSetLayoutBinding model_binding = uniform_binding;
	model_binding.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
	VkDescriptorSetLayoutBinding model_bindings[] = {
		model_binding,
		{1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
	};
	create_info.bindingCount = 2;
	create_info.pBindings = model_bindings;
	if (vkCreateDescriptorSetLayout(context.device, &create_info, nullptr, &model_layout) != VK_SUCCESS) {
		return false;
	}

	VkDescriptorPoolSize pool_sizes[] = {
		{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1},
		{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2},
		{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1},
		{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2},
	};

	VkDescriptorPoolCreateInfo pool_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
		.maxSets = 2,
		.poolSizeCount = 4,
		.pPoolSizes = pool_sizes,
	};

	if (vkCreateDescriptorPool(context.device, &pool_info, nullptr, &descriptor_pool) != VK_SUCCESS ||
	    !createUniformSet(scene_layout, sizeof(SceneUniforms), scene_buffer, scene_set)) {
		return false;
	}

	VkDeviceSize point_size = max_lights * sizeof(PointLight);
	VkDeviceSize spot_size = max_lights * sizeof(SpotLightData);
	point_buffer = createBuffer(point_size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
	spot_buffer = createBuffer(spot_size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
	if (!point_buffer.data || !spot_buffer.data) {
		return false;
	}

	VkDescriptorBufferInfo point_info = {point_buffer.buffer, 0, point_size};
	VkDescriptorBufferInfo spot_info = {spot_buffer.buffer, 0, spot_size};
	VkDescriptorImageInfo shadow_info = {shadow_sampler, shadow_map.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
	VkWriteDescriptorSet writes[] = {
		{
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = scene_set,
			.dstBinding = 1,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
			.pBufferInfo = &point_info,
		},
		{
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = scene_set,
			.dstBinding = 2,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
			.pBufferInfo = &spot_info,
		},
		{
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = scene_set,
			.dstBinding = 3,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.pImageInfo = &shadow_info,
		},
	};
	vkUpdateDescriptorSets(context.device, 3, writes, 0, nullptr);

	VkPhysicalDeviceProperties properties = {};
	vkGetPhysicalDeviceProperties(context.physical_device, &properties);
	VkDeviceSize alignment = properties.limits.minUniformBufferOffsetAlignment;
	model_stride = (sizeof(ModelUniforms) + alignment - 1) / alignment * alignment;

	model_buffer = createBuffer(model_stride * model_count, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
	if (!model_buffer.data) {
		return false;
	}

	return createModelSet();
}

bool createPipelineLayout() {
	VkDescriptorSetLayout layouts[] = {scene_layout, model_layout};
	VkPipelineLayoutCreateInfo layout_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.setLayoutCount = 2,
		.pSetLayouts = layouts,
	};

	return vkCreatePipelineLayout(context.device, &layout_info, nullptr, &pipeline_layout) == VK_SUCCESS;
}

bool createPipeline(VkPrimitiveTopology topology, PipelineKind kind, VkPipeline& result_pipeline) {
	const bool markers = kind == PipelineKind::Marker;
	const bool shadow = kind == PipelineKind::Shadow;
	const char* vertex_path = markers ? SHADER_DIR "marker.vert.spv" : SHADER_DIR "sphere.vert.spv";
	if (shadow) {
		vertex_path = SHADER_DIR "shadow.vert.spv";
	}
	VkShaderModule vertex_shader = loadShader(vertex_path);
	VkShaderModule fragment_shader = VK_NULL_HANDLE;
	if (!shadow) {
		fragment_shader = loadShader(markers ? SHADER_DIR "marker.frag.spv" : SHADER_DIR "sphere.frag.spv");
	}

	if (vertex_shader == VK_NULL_HANDLE || (!shadow && fragment_shader == VK_NULL_HANDLE)) {
		vkDestroyShaderModule(context.device, vertex_shader, nullptr);
		vkDestroyShaderModule(context.device, fragment_shader, nullptr);
		return false;
	}

	VkPipelineShaderStageCreateInfo stages[] = {
		{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_VERTEX_BIT,
			.module = vertex_shader,
			.pName = "main",
		},
		{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_FRAGMENT_BIT,
			.module = fragment_shader,
			.pName = "main",
		},
	};

	VkVertexInputBindingDescription vertex_binding = {
		.binding = 0,
		.stride = uint32_t(markers ? sizeof(MarkerVertex) : sizeof(Vertex)),
		.inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
	};

	uint32_t position_offset = uint32_t(markers ? offsetof(MarkerVertex, position) : offsetof(Vertex, position));
	uint32_t second_offset = uint32_t(markers ? offsetof(MarkerVertex, color) : offsetof(Vertex, normal));
	VkVertexInputAttributeDescription attributes[] = {
		{.location = 0, .binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT, .offset = position_offset},
		{.location = 1, .binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT, .offset = second_offset},
		{.location = 2, .binding = 0, .format = VK_FORMAT_R32G32_SFLOAT, .offset = offsetof(Vertex, u)},
	};

	VkPipelineVertexInputStateCreateInfo vertex_input = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		.vertexBindingDescriptionCount = 1,
		.pVertexBindingDescriptions = &vertex_binding,
		.vertexAttributeDescriptionCount = markers ? 2u : 3u,
		.pVertexAttributeDescriptions = attributes,
	};

	VkPipelineInputAssemblyStateCreateInfo input_assembly = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		.topology = topology,
	};

	VkPipelineViewportStateCreateInfo viewport_state = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
		.viewportCount = 1,
		.scissorCount = 1,
	};

	VkPipelineRasterizationStateCreateInfo rasterization = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		.polygonMode = VK_POLYGON_MODE_FILL,
		.cullMode = VK_CULL_MODE_BACK_BIT,
		.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
		.lineWidth = 1.0f,
	};

	VkPipelineMultisampleStateCreateInfo multisample = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
		.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
	};

	bool lines = topology == VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
	VkPipelineDepthStencilStateCreateInfo depth_stencil = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
		.depthTestEnable = VK_TRUE,
		.depthWriteEnable = lines ? VK_FALSE : VK_TRUE,
		.depthCompareOp = lines ? VK_COMPARE_OP_LESS_OR_EQUAL : VK_COMPARE_OP_LESS,
	};

	VkPipelineColorBlendAttachmentState blend_attachment = {
		.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
	};

	VkPipelineColorBlendStateCreateInfo color_blend = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
		.attachmentCount = 1,
		.pAttachments = &blend_attachment,
	};

	VkDynamicState dynamic_states[] = {
		VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_DEPTH_BIAS,
	};

	VkPipelineDynamicStateCreateInfo dynamic_state = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
		.dynamicStateCount = 2,
		.pDynamicStates = dynamic_states,
	};

	VkGraphicsPipelineCreateInfo pipeline_info = {
		.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
		.stageCount = 2,
		.pStages = stages,
		.pVertexInputState = &vertex_input,
		.pInputAssemblyState = &input_assembly,
		.pViewportState = &viewport_state,
		.pRasterizationState = &rasterization,
		.pMultisampleState = &multisample,
		.pDepthStencilState = &depth_stencil,
		.pColorBlendState = &color_blend,
		.pDynamicState = &dynamic_state,
		.layout = pipeline_layout,
		.renderPass = context.render_pass,
		.subpass = 0,
	};

	VkPipelineRenderingCreateInfo shadow_formats = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
		.depthAttachmentFormat = shadow_format,
	};
	if (shadow) {
		// Для карты глубины оставил только позицию и вершинный шейдер
		vertex_input.vertexAttributeDescriptionCount = 1;
		rasterization.depthBiasEnable = VK_TRUE;
		color_blend.attachmentCount = 0;
		color_blend.pAttachments = nullptr;
		dynamic_state.dynamicStateCount = 3;
		pipeline_info.stageCount = 1;
		pipeline_info.pNext = &shadow_formats;
		pipeline_info.renderPass = VK_NULL_HANDLE;
	}

	VkResult result = vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1, &pipeline_info, nullptr, &result_pipeline);

	vkDestroyShaderModule(context.device, vertex_shader, nullptr);
	vkDestroyShaderModule(context.device, fragment_shader, nullptr);

	return result == VK_SUCCESS;
}

Vec3 trajectory(const Model& s) {
	float t = s.time;
	float k = float(s.turns);
	float r = s.radius + s.height * cos(k * t);

	return {r * cos(t), s.height * sin(k * t), r * sin(t)};
}

Vec3 direction(float yaw, float pitch) {
	float rad_yaw = math::radians(yaw);
	float rad_pitch = math::radians(pitch);

	return Vec3{cos(rad_pitch) * sin(rad_yaw), sin(rad_pitch), cos(rad_pitch) * cos(rad_yaw)};
}

void drawCameraControls() {
	ImGui::SeparatorText("Камера");
	ImGui::DragFloat3("Позиция##camera", &eye.x, 0.05f);
	ImGui::RadioButton("Перспективная", &projection_type, 0);
	ImGui::SameLine();
	ImGui::RadioButton("Ортографическая", &projection_type, 1);
	ImGui::SliderFloat("Азимут", &camera_yaw, -180.0f, 180.0f);
	ImGui::SliderFloat("Возвышение", &camera_pitch, -89.0f, 89.0f, "%.1f", ImGuiSliderFlags_AlwaysClamp);
	ImGui::SliderFloat("Крен", &camera_roll, -180.0f, 180.0f);
	if (projection_type == 0) {
		ImGui::SliderFloat("Угол обзора", &fov, 20.0f, 120.0f);
	} else {
		ImGui::SliderFloat("Высота кадра", &ortho_height, 2.0f, 30.0f);
	}

}

void drawModelControls() {
	ImGui::SeparatorText("Объект");
	for (int i = 0; i < model_count; ++i) {
		ImGui::RadioButton(model_names[i], &selected, i);
		ImGui::SameLine();
	}
	ImGui::NewLine();

	Model& model = models[selected];
	ImGui::DragFloat3("Позиция", &model.position.x, 0.05f);
	ImGui::SliderFloat3("Поворот", &model.rotation.x, -180.0f, 180.0f);
	ImGui::SliderFloat3("Масштаб", &model.scale.x, 0.1f, 3.0f);
	ImGui::ColorEdit3("Цвет блика", &model.specular_shininess.x);
	ImGui::SliderFloat("Блеск", &model.specular_shininess.w, 1.0f, 128.0f, "%.0f", ImGuiSliderFlags_AlwaysClamp);

	if (selected < sphere_count) {
		ImGui::SeparatorText("Анимация");
		ImGui::Checkbox("Воспроизведение", &model.playing);
		ImGui::SliderFloat("Скорость", &model.speed, 0.0f, 3.0f);
		ImGui::SliderFloat("Радиус", &model.radius, 0.0f, 10.0f);
		ImGui::SliderFloat("Амплитуда", &model.height, 0.0f, 3.0f);
		ImGui::SliderInt("Витки", &model.turns, 1, 10);
	}
}

void drawLocalLight(PointLight& light, float max_intensity) {
	ImGui::DragFloat3("Позиция", &light.position_intensity.x, 0.05f);
	ImGui::ColorEdit3("Цвет", &light.color.x);
	ImGui::SliderFloat("Интенсивность", &light.position_intensity.w, 0.0f, max_intensity, "%.2f", ImGuiSliderFlags_AlwaysClamp);
}

void selectLight(int& selected_light, int count) {
	int number = selected_light + 1;
	ImGui::SliderInt("Источник", &number, 1, count, "%d", ImGuiSliderFlags_AlwaysClamp);
	selected_light = number - 1;
}

void drawLightControls() {
	ImGui::Checkbox("Показать маркеры", &show_markers);

	ImGui::PushID("ambient");
	ImGui::SeparatorText("Фоновый свет");
	ImGui::ColorEdit3("Цвет", &ambient_color_intensity.x);
	ImGui::SliderFloat("Интенсивность", &ambient_color_intensity.w, 0.0f, 2.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
	ImGui::PopID();

	ImGui::PushID("directional");
	ImGui::SeparatorText("Направленный свет");
	ImGui::SliderFloat("Азимут", &directional_yaw, -180.0f, 180.0f, "%.1f", ImGuiSliderFlags_AlwaysClamp);
	ImGui::SliderFloat("Возвышение", &directional_pitch, -90.0f, 90.0f, "%.1f", ImGuiSliderFlags_AlwaysClamp);
	ImGui::ColorEdit3("Цвет", &directional_color_intensity.x);
	ImGui::SliderFloat("Интенсивность", &directional_color_intensity.w, 0.0f, 2.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
	ImGui::PopID();

	if (ImGui::CollapsingHeader("Точечные источники", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::PushID("points");
		ImGui::BeginDisabled(point_lights.size() >= max_lights);
		if (ImGui::Button("Добавить")) {
			point_lights.push_back(default_point_light);
			selected_point = int(point_lights.size()) - 1;
		}
		ImGui::EndDisabled();

		ImGui::SameLine();
		ImGui::BeginDisabled(point_lights.empty());
		if (ImGui::Button("Удалить")) {
			point_lights.erase(point_lights.begin() + selected_point);
			if (selected_point > 0 && selected_point == int(point_lights.size())) {
				--selected_point;
			}
		}
		ImGui::EndDisabled();

		if (!point_lights.empty()) {
			selectLight(selected_point, int(point_lights.size()));
			drawLocalLight(point_lights[selected_point], 40.0f);
		}
		ImGui::PopID();
	}

	if (ImGui::CollapsingHeader("Прожекторы", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::PushID("spots");
		ImGui::BeginDisabled(spot_lights.size() >= max_lights);
		if (ImGui::Button("Добавить")) {
			spot_lights.push_back(default_spot_light);
			selected_spot = int(spot_lights.size()) - 1;
		}
		ImGui::EndDisabled();

		ImGui::SameLine();
		ImGui::BeginDisabled(spot_lights.empty());
		if (ImGui::Button("Удалить")) {
			spot_lights.erase(spot_lights.begin() + selected_spot);
			if (selected_spot > 0 && selected_spot == int(spot_lights.size())) {
				--selected_spot;
			}
		}
		ImGui::EndDisabled();

		if (!spot_lights.empty()) {
			selectLight(selected_spot, int(spot_lights.size()));
			SpotLight& spot = spot_lights[selected_spot];
			drawLocalLight(spot.light, 60.0f);
			ImGui::SliderFloat("Азимут", &spot.yaw, -180.0f, 180.0f, "%.1f", ImGuiSliderFlags_AlwaysClamp);
			ImGui::SliderFloat("Возвышение", &spot.pitch, -90.0f, 90.0f, "%.1f", ImGuiSliderFlags_AlwaysClamp);
			ImGui::SliderFloat("Внутренний полуугол", &spot.inner_angle, 1.0f, 65.0f, "%.1f", ImGuiSliderFlags_AlwaysClamp);
			if (spot.inner_angle > spot.outer_angle) {
				spot.outer_angle = spot.inner_angle;
			}
			ImGui::SliderFloat("Внешний полуугол", &spot.outer_angle, 1.0f, 65.0f, "%.1f", ImGuiSliderFlags_AlwaysClamp);
			if (spot.outer_angle < spot.inner_angle) {
				spot.inner_angle = spot.outer_angle;
			}
		}
		ImGui::PopID();
	}
}

void drawShadowControls() {
	ImGui::SliderFloat("Ширина области", &shadow_width, 4.0f, 48.0f, "%.1f", ImGuiSliderFlags_AlwaysClamp);
	ImGui::Text("Площадь %.1f кв. ед.", shadow_width * shadow_width);
	ImGui::SliderFloat("Постоянный сдвиг", &shadow_depth_bias, 0.0f, 8.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
	ImGui::SliderFloat("Сдвиг по наклону", &shadow_slope_bias, 0.0f, 4.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
}

void drawInterface() {
	ImGui::SetNextWindowPos({ 10, 10 }, ImGuiCond_FirstUseEver);
	ImGui::Begin("Управление", nullptr, ImGuiWindowFlags_AlwaysAutoResize);
	ImGui::Text("FPS: %.0f", ImGui::GetIO().Framerate);

	if (ImGui::BeginTabBar("Настройки")) {
		if (ImGui::BeginTabItem("Камера")) {
			drawCameraControls();
			ImGui::EndTabItem();
		}
		if (ImGui::BeginTabItem("Материал")) {
			drawModelControls();
			ImGui::EndTabItem();
		}
		if (ImGui::BeginTabItem("Свет")) {
			drawLightControls();
			ImGui::EndTabItem();
		}
		if (ImGui::BeginTabItem("Тени")) {
			drawShadowControls();
			ImGui::EndTabItem();
		}
		ImGui::EndTabBar();
	}

	ImGui::End();
}

void addMarker(const PointLight& light) {
	Vec3 position = {light.position_intensity.x, light.position_intensity.y, light.position_intensity.z};
	Vec3 color = {light.color.x, light.color.y, light.color.z};
	for (Vec3 vertex : sphere_positions) {
		marker_vertices.push_back({position + 0.15f * vertex, color});
	}
}

void addLine(Vec3 from, Vec3 to) {
	marker_vertices.push_back({from, {1, 1, 1}});
	marker_vertices.push_back({to, {1, 1, 1}});
}

void addCone(const SpotLight& spot) {
	Vec3 position = {spot.light.position_intensity.x, spot.light.position_intensity.y, spot.light.position_intensity.z};
	Vec3 axis = direction(spot.yaw, spot.pitch);
	Vec3 up = {0, 1, 0};
	if (std::abs(axis.y) >= 0.95f) {
		up = {1, 0, 0};
	}
	Vec3 right = math::normalize(math::cross(axis, up));
	Vec3 other = math::cross(axis, right);

	float height = 4.2f;
	Vec3 center = position + height * axis;
	float radius = height * std::tan(math::radians(spot.outer_angle));
	addLine(position, center);

	Vec3 current = center + radius * right;
	for (int i = 0; i < cone_segments; ++i) {
		float angle = 2 * math::pi * ((i + 1) % cone_segments) / cone_segments;
		Vec3 next = center + radius * (cos(angle) * right + sin(angle) * other);
		addLine(current, next);
		if (i % (cone_segments / 4) == 0) {
			addLine(position, current);
		}
		current = next;
	}
}

void drawMarkers(VkCommandBuffer cb) {
	marker_vertices.clear();
	for (const PointLight& light : point_lights) {
		addMarker(light);
	}
	for (const SpotLight& spot : spot_lights) {
		addMarker(spot.light);
	}
	int32_t first_line = int32_t(marker_vertices.size());
	for (const SpotLight& spot : spot_lights) {
		addCone(spot);
	}
	if (marker_vertices.empty()) {
		return;
	}

	std::memcpy(marker_buffer.data, marker_vertices.data(), marker_vertices.size() * sizeof(MarkerVertex));
	vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, marker_pipeline);
	VkDeviceSize offset = 0;
	vkCmdBindVertexBuffers(cb, 0, 1, &marker_buffer.buffer, &offset);

	for (int32_t vertex_offset = 0; vertex_offset < first_line; vertex_offset += sphere_vertex_count) {
		vkCmdDrawIndexed(cb, sphere_index_count, 1, 0, vertex_offset, 0);
	}

	uint32_t line_vertex_count = uint32_t(marker_vertices.size()) - uint32_t(first_line);
	if (line_vertex_count > 0) {
		vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, line_pipeline);
		vkCmdDraw(cb, line_vertex_count, 1, uint32_t(first_line), 0);
	}
}

void uploadUniforms() {
	std::memcpy(scene_buffer.data, &scene, sizeof(SceneUniforms));

	if (!point_lights.empty()) {
		std::memcpy(point_buffer.data, point_lights.data(), point_lights.size() * sizeof(PointLight));
	}
	auto* dst = static_cast<std::byte*>(spot_buffer.data);
	for (const SpotLight& spot : spot_lights) {
		Vec3 axis = direction(spot.yaw, spot.pitch);
		SpotLightData data = {
			.light = spot.light,
			.direction_cos_inner = {
				axis.x, axis.y, axis.z, cos(math::radians(spot.inner_angle)),
			},
			.cos_outer_pad = {cos(math::radians(spot.outer_angle)), 0.0f, 0.0f, 0.0f},
		};
		std::memcpy(dst, &data, sizeof(data));
		dst += sizeof(data);
	}

	auto* model_data = static_cast<std::byte*>(model_buffer.data);
	for (int i = 0; i < model_count; ++i) {
		const Model& model = models[i];
		const ModelUniforms uniforms = {model.model_matrix, model.specular_shininess};
		std::memcpy(model_data + i * model_stride, &uniforms, sizeof(uniforms));
	}
}

void drawScene(VkCommandBuffer cb) {
	VkDeviceSize offset = 0;
	vkCmdBindVertexBuffers(cb, 0, 1, &vertex_buffer.buffer, &offset);
	vkCmdBindIndexBuffer(cb, index_buffer.buffer, 0, VK_INDEX_TYPE_UINT32);

	vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout, 0, 1, &scene_set, 0, nullptr);

	for (int i = 0; i < model_count; ++i) {
		uint32_t dynamic_offset = uint32_t(i * model_stride);
		vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout,
		                        1, 1, &model_set, 1, &dynamic_offset);

		if (i < sphere_count) {
			vkCmdDrawIndexed(cb, sphere_index_count, 1, 0, 0, 0);
		} else {
			vkCmdDrawIndexed(cb, 6, 1, sphere_index_count, sphere_vertex_count, 0);
		}
	}
}

void renderShadowMap(VkCommandBuffer cb) {
	constexpr VkPipelineStageFlags depth_stages =
		VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;

	// Перевёл карту из чтения в запись, а в первом кадре начал с UNDEFINED
	VkImageMemoryBarrier barrier = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		.srcAccessMask = shadow_map_ready ? VK_ACCESS_SHADER_READ_BIT : 0u,
		.dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
		.oldLayout = shadow_map_ready ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
		.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.image = shadow_map.image,
		.subresourceRange = shadow_map_range,
	};
	VkPipelineStageFlags previous_stage =
		shadow_map_ready ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
	vkCmdPipelineBarrier(cb, previous_stage, depth_stages, 0, 0, nullptr, 0, nullptr, 1, &barrier);

	VkRenderingAttachmentInfo depth_attachment = {
		.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
		.imageView = shadow_map.view,
		.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
		.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
		.storeOp = VK_ATTACHMENT_STORE_OP_STORE,
		.clearValue = {.depthStencil = {1.0f, 0}},
	};
	VkRenderingInfo rendering_info = {
		.sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
		.renderArea = {.extent = {shadow_map_size, shadow_map_size}},
		.layerCount = 1,
		.pDepthAttachment = &depth_attachment,
	};

	vkCmdBeginRendering(cb, &rendering_info);
	vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, shadow_pipeline);

	VkViewport viewport = {
		.width = float(shadow_map_size),
		.height = float(shadow_map_size),
		.minDepth = 0.0f,
		.maxDepth = 1.0f,
	};
	vkCmdSetViewport(cb, 0, 1, &viewport);
	vkCmdSetScissor(cb, 0, 1, &rendering_info.renderArea);
	vkCmdSetDepthBias(cb, shadow_depth_bias, 0.0f, shadow_slope_bias);
	drawScene(cb);

	vkCmdEndRendering(cb);

	// Дождался записи глубины, чтобы основной шейдер мог прочитать карту
	barrier.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
	barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
	barrier.oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
	barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	vkCmdPipelineBarrier(cb, depth_stages, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0,
	                     0, nullptr, 0, nullptr, 1, &barrier);
	shadow_map_ready = true;
}


}

bool initialize() {
	ImGui::GetIO().Fonts->AddFontFromFileTTF("C:/Windows/Fonts/segoeui.ttf", 18.0f);

	Upload upload = {};
	bool uploaded = beginUpload(upload) && createSceneMesh(upload) &&
	                loadTexture(upload, TEXTURE_DIR "demix.png", VK_FORMAT_R8G8B8A8_SRGB, albedo_texture) &&
	                submitUpload(upload);
	destroyUpload(upload);
	if (!uploaded || !createTextureSampler() || !createShadowMap()) {
		shutdown();
		return false;
	}

	size_t marker_capacity = max_lights * (2 * sphere_vertex_count + 2 * cone_segments + 10);
	marker_vertices.reserve(marker_capacity);
	marker_buffer = createBuffer(marker_capacity * sizeof(MarkerVertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);

	if (!marker_buffer.data || !createDescriptors() || !createPipelineLayout() ||
	    !createPipeline(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, PipelineKind::Shadow, shadow_pipeline) ||
	    !createPipeline(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, PipelineKind::Scene, pipeline) ||
	    !createPipeline(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, PipelineKind::Marker, marker_pipeline) ||
	    !createPipeline(VK_PRIMITIVE_TOPOLOGY_LINE_LIST, PipelineKind::Marker, line_pipeline)) {
		shutdown();
		return false;
	}

	return true;
}

void shutdown() {
	vkQueueWaitIdle(context.graphics_queue);

	vkDestroyPipeline(context.device, line_pipeline, nullptr);
	vkDestroyPipeline(context.device, marker_pipeline, nullptr);
	vkDestroyPipeline(context.device, pipeline, nullptr);
	vkDestroyPipeline(context.device, shadow_pipeline, nullptr);
	vkDestroyPipelineLayout(context.device, pipeline_layout, nullptr);
	vkDestroyDescriptorPool(context.device, descriptor_pool, nullptr);
	vkDestroyDescriptorSetLayout(context.device, model_layout, nullptr);
	vkDestroyDescriptorSetLayout(context.device, scene_layout, nullptr);

	vkDestroySampler(context.device, texture_sampler, nullptr);
	destroyTexture(albedo_texture);
	vkDestroySampler(context.device, shadow_sampler, nullptr);
	destroyTexture(shadow_map);

	vmaDestroyBuffer(context.allocator, model_buffer.buffer, model_buffer.allocation);
	vmaDestroyBuffer(context.allocator, scene_buffer.buffer, scene_buffer.allocation);
	vmaDestroyBuffer(context.allocator, point_buffer.buffer, point_buffer.allocation);
	vmaDestroyBuffer(context.allocator, spot_buffer.buffer, spot_buffer.allocation);
	vmaDestroyBuffer(context.allocator, marker_buffer.buffer, marker_buffer.allocation);
	vmaDestroyBuffer(context.allocator, vertex_buffer.buffer, vertex_buffer.allocation);
	vmaDestroyBuffer(context.allocator, index_buffer.buffer, index_buffer.allocation);
}

void update(double time) {
	float dt = float(time - last_time);
	last_time = time;
	drawInterface();

	 float rad_roll = math::radians(camera_roll);
	Vec3 forward = direction(camera_yaw, camera_pitch);
	Vec3 right = math::normalize(math::cross(forward, {0, 1, 0}));
	Vec3 up = math::cross(right, forward);
	Vec3 up_rotated = cos(rad_roll) * up + sin(rad_roll) * right;

	Mat4 view = math::lookAt(eye, eye + forward, up_rotated);

	float aspect = float(context.swapchain_extent.width) / float(context.swapchain_extent.height);
	float z_near = 0.1f;
	float z_far = 100.0f;
	Mat4 projection;

	if (projection_type == 0) {
		projection = math::perspective(math::radians(fov), aspect, z_near, z_far);
	} else {
		float h = ortho_height * 0.5f;
		float w = h * aspect;
		projection = math::orthographic(-w, w, -h, h, z_near, z_far);
	}

	scene.view_projection = projection * view;
	scene.camera_position = {eye.x, eye.y, eye.z, 0.0f};
	scene.camera_forward_ortho = {forward.x, forward.y, forward.z, float(projection_type)};

	Vec3 rays = direction(directional_yaw, directional_pitch);
	scene.directional_direction = {rays.x, rays.y, rays.z, 0.0f};
	scene.directional_color_intensity = directional_color_intensity;

	// Поставил камеру света с противоположной стороны от направления лучей
	constexpr float light_distance = 32.0f;
	Vec3 light_up = std::abs(rays.y) > 0.99f ? Vec3{0, 0, 1} : Vec3{0, 1, 0};
	Mat4 light_view = math::lookAt(-light_distance * rays, {0, 0, 0}, light_up);
	float half_width = shadow_width * 0.5f;
	Mat4 light_projection = math::orthographic(-half_width, half_width, -half_width, half_width,
	                                            0.0f, 2 * light_distance);
	scene.shadow_projection = light_projection * light_view;

	float ambient_intensity = ambient_color_intensity.w;
	scene.ambient = {
		ambient_color_intensity.x * ambient_intensity,
		ambient_color_intensity.y * ambient_intensity,
		ambient_color_intensity.z * ambient_intensity,
		0.0f,
	};

	scene.point_count = uint32_t(point_lights.size());
	scene.spot_count = uint32_t(spot_lights.size());
	for (int i = 0; i < model_count; ++i) {
		Model& model = models[i];
		Vec3 position = model.position;
		Vec3 rotation = {
			math::radians(model.rotation.x),
			math::radians(model.rotation.y),
			math::radians(model.rotation.z),
		};
		Mat4 rotation_matrix = math::rotateEuler(rotation);

		if (i < sphere_count) {
			if (model.playing) {
				model.time += dt * model.speed;
			}
			position = position + trajectory(model);
			rotation_matrix = rotation_matrix * math::rotateY(model.time);
		}

		model.model_matrix = math::translate(position) * rotation_matrix * math::scale(model.scale);
	}
}

void render(const graphics::internal::FrameData& fd) {
	if (fd.command_buffer == VK_NULL_HANDLE) {
		return;
	}

	uploadUniforms();

	VkCommandBuffer cb = fd.command_buffer;

	VkCommandBufferBeginInfo begin_info = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};

	vkBeginCommandBuffer(cb, &begin_info);
	renderShadowMap(cb);

	VkClearValue clear_values[2] = {};
	clear_values[0].color = { { 0.01f, 0.01f, 0.02f, 1.0f } };
	clear_values[1].depthStencil = { 1.0f, 0 };

	VkRenderPassBeginInfo render_pass_info = {
		.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
		.renderPass = context.render_pass,
		.framebuffer = fd.framebuffer,
		.renderArea = { .extent = context.swapchain_extent },
		.clearValueCount = 2,
		.pClearValues = clear_values,
	};

	vkCmdBeginRenderPass(cb, &render_pass_info, VK_SUBPASS_CONTENTS_INLINE);

	VkViewport viewport = {
		.width = float(context.swapchain_extent.width),
		.height = float(context.swapchain_extent.height),
		.minDepth = 0.0f,
		.maxDepth = 1.0f,
	};
	VkRect2D scissor = { .extent = context.swapchain_extent };

	vkCmdSetViewport(cb, 0, 1, &viewport);
	vkCmdSetScissor(cb, 0, 1, &scissor);

	vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);

	drawScene(cb);

	if (show_markers) {
		drawMarkers(cb);
	}
	vkCmdEndRenderPass(cb);
	vkEndCommandBuffer(cb);
}

}
