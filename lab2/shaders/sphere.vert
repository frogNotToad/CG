#version 450

layout(location = 0) in vec3 in_position;
// Поменял вход цвета на нормаль
layout(location = 1) in vec3 in_normal;

// Разделил буффер
layout(std140, set = 0, binding = 0) uniform SceneUniforms {
	mat4 view_projection;
} scene;

layout(std140, set = 1, binding = 0) uniform ModelUniforms {
	mat4 model;
	vec4 albedo;
	vec4 specular_shininess;
} object;

layout(location = 0) out vec3 out_position;
layout(location = 1) out vec3 out_normal;

void main() {
	vec4 world_position = object.model * vec4(in_position, 1.0);
	gl_Position = scene.view_projection * world_position;
	// Теперь возращаю мировую позицию
	out_position = world_position.xyz;
	out_normal = transpose(inverse(mat3(object.model))) * in_normal;
}
