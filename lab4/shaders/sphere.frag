#version 450


layout(location = 0) in vec3 in_position;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec2 in_uv;
layout(location = 3) in vec4 in_shadow_position;

layout(location = 0) out vec4 out_color;

struct PointLight {
	vec4 position_intensity;
	vec4 color;
};

struct SpotLight {
	PointLight light;
	vec4 direction_cos_inner;
	vec4 cos_outer_pad;
};

layout(std140, set = 0, binding = 0) uniform SceneUniforms {
	mat4 view_projection;
	mat4 shadow_projection;
	vec4 camera_position;
	vec4 camera_forward_ortho;
	vec4 directional_direction;
	vec4 directional_color_intensity;
	vec4 ambient;
	uint point_count;
	uint spot_count;
} scene;

layout(std430, set = 0, binding = 1) readonly buffer PointLights {
	PointLight point_lights[];
};

layout(std430, set = 0, binding = 2) readonly buffer SpotLights {
	SpotLight spot_lights[];
};

layout(set = 0, binding = 3) uniform sampler2DShadow shadow_texture;

layout(std140, set = 1, binding = 0) uniform ModelUniforms {
	mat4 model;
	vec4 specular_shininess;
} object;

layout(set = 1, binding = 1) uniform sampler2D albedo_texture;

vec3 blinnPhong(vec3 n, vec3 l, vec3 v, vec3 albedo, vec3 specular_color) {
	float diffuse = max(dot(n, l), 0.0);
	if (diffuse == 0.0) {
		return vec3(0.0);
	}

	vec3 color = albedo * diffuse;
	vec3 halfway = l + v;
	if (dot(v, v) > 0.0 && length(halfway) > 0.001) {
		vec3 h = normalize(halfway);
		float specular = pow(max(dot(n, h), 0.0), object.specular_shininess.w);
		color += specular_color * specular;
	}
	return color;
}

vec3 localContribution(PointLight light, vec3 n, vec3 v, vec3 albedo, vec3 specular_color,
                       vec4 direction_cos_inner, float cos_outer, bool is_spot) {
	vec3 to_light = light.position_intensity.xyz - in_position;
	float distance_squared = dot(to_light, to_light);
	if (distance_squared < 0.000001) {
		return vec3(0.0);
	}

	vec3 l = to_light / sqrt(distance_squared);
	float cone = 1.0;
	if (is_spot) {
		float cosine = dot(direction_cos_inner.xyz, -l);
		float cos_inner = direction_cos_inner.w;
		if (cos_inner > cos_outer) {
			cone = smoothstep(cos_outer, cos_inner, cosine);
		} else {
			cone = step(cos_outer, cosine);
		}
	}
	float intensity = light.position_intensity.w * cone / distance_squared;
	return blinnPhong(n, l, v, albedo, specular_color) * light.color.rgb * intensity;
}

float sunVisibility() {
	vec3 ndc = in_shadow_position.xyz / in_shadow_position.w;

	vec2 uv = ndc.xy * 0.5 + 0.5;
	float visibility = texture(shadow_texture, vec3(uv, ndc.z));
	return ndc.z >= 0.0 && ndc.z < 1.0 ? visibility : 1.0;
}

void main() {
	vec3 normal = normalize(in_normal);
	vec3 light_direction = -scene.directional_direction.xyz;
	vec3 to_eye = scene.camera_position.xyz - in_position;
	if (scene.camera_forward_ortho.w > 0.0) {
		to_eye = -scene.camera_forward_ortho.xyz;
	}
	float eye_distance = length(to_eye);
	vec3 view_direction = vec3(0.0);
	if (eye_distance > 0.0) {
		view_direction = to_eye / eye_distance;
	}

	vec3 albedo = texture(albedo_texture, in_uv).rgb;
	vec3 specular_color = object.specular_shininess.rgb;
	vec3 color = albedo * scene.ambient.rgb;
	color += blinnPhong(normal, light_direction, view_direction, albedo, specular_color)
		* scene.directional_color_intensity.rgb * scene.directional_color_intensity.w * sunVisibility();
	for (uint i = 0; i < scene.point_count; ++i) {
		color += localContribution(point_lights[i], normal, view_direction, albedo, specular_color,
		                           vec4(0.0), 0.0, false);
	}
	for (uint i = 0; i < scene.spot_count; ++i) {
		SpotLight spot = spot_lights[i];
		color += localContribution(spot.light, normal, view_direction, albedo, specular_color,
		                           spot.direction_cos_inner, spot.cos_outer_pad.x, true);
	}
	out_color = vec4(color, 1.0);
}
