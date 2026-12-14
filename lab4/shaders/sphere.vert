#version 450

layout(location = 0) in vec3 in_position;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec2 in_uv;

layout(std140, set = 0, binding = 0) uniform SceneUniforms {
	mat4 view_projection;
	mat4 shadow_projection;
} scene;

layout(std140, set = 1, binding = 0) uniform ModelUniforms {
	mat4 model;
	vec4 specular_shininess;
} object;

layout(location = 0) out vec3 out_position;
layout(location = 1) out vec3 out_normal;
layout(location = 2) out vec2 out_uv;
layout(location = 3) out vec4 out_shadow_position;

void main() {
	vec4 world_position = object.model * vec4(in_position, 1.0);
	gl_Position = scene.view_projection * world_position;
	out_position = world_position.xyz;
	out_normal = transpose(inverse(mat3(object.model))) * in_normal;
	out_uv = in_uv;
	// Спроецировал мировую позицию ещё и от солнца
	out_shadow_position = scene.shadow_projection * world_position;
}
