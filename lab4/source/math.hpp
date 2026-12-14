#pragma once

#include <cmath>

namespace math {

constexpr float pi = 3.14159265358979323846f;

inline float radians(float degrees) {
	return degrees * (pi / 180.0f);
}

struct Vec3 {
	float x, y, z;
};

struct Vec4 {
	float x, y, z, w;
};

inline Vec3 operator+(Vec3 a, Vec3 b) { return { a.x + b.x, a.y + b.y, a.z + b.z }; }
inline Vec3 operator-(Vec3 a, Vec3 b) { return { a.x - b.x, a.y - b.y, a.z - b.z }; }
inline Vec3 operator*(Vec3 v, float s) { return { v.x * s, v.y * s, v.z * s }; }
inline Vec3 operator*(float s, Vec3 v) { return v * s; }

inline float dot(Vec3 a, Vec3 b) {
	return a.x * b.x + a.y * b.y + a.z * b.z;
}

inline Vec3 cross(Vec3 a, Vec3 b) {
	return {
		a.y * b.z - a.z * b.y,
		a.z * b.x - a.x * b.z,
		a.x * b.y - a.y * b.x,
	};
}

inline float length(Vec3 v) {
	return std::sqrt(dot(v, v));
}

inline Vec3 normalize(Vec3 v) {
	const float len = length(v);
	return len > 0.0f ? v * (1.0f / len) : v;
}

struct Mat4 {
	float m[4][4];

	static Mat4 identity() {
		Mat4 result = {};
		for (int i = 0; i < 4; ++i) {
			result.m[i][i] = 1.0f;
		}
		return result;
	}

	static Mat4 rows(const float (&r)[4][4]) {
		Mat4 result = {};
		for (int row = 0; row < 4; ++row) {
			for (int col = 0; col < 4; ++col) {
				result.m[col][row] = r[row][col];
			}
		}
		return result;
	}
};

inline Mat4 operator*(const Mat4& a, const Mat4& b) {
	Mat4 result = {};
	for (int c = 0; c < 4; ++c) {
		for (int r = 0; r < 4; ++r) {
			float sum = 0.0f;
			for (int k = 0; k < 4; ++k) {
				sum += a.m[k][r] * b.m[c][k];
			}
			result.m[c][r] = sum;
		}
	}
	return result;
}

inline Vec4 operator*(const Mat4& a, Vec4 v) {
	const float in[4] = { v.x, v.y, v.z, v.w };
	float out[4] = {};
	for (int r = 0; r < 4; ++r) {
		for (int k = 0; k < 4; ++k) {
			out[r] += a.m[k][r] * in[k];
		}
	}
	return { out[0], out[1], out[2], out[3] };
}

inline Mat4 translate(Vec3 t) {
	return Mat4::rows({
		{1, 0, 0, t.x},
		{0, 1, 0, t.y},
		{0, 0, 1, t.z},
		{0, 0, 0, 1},
	});
}

inline Mat4 scale(Vec3 s) {
	return Mat4::rows({
		{s.x, 0, 0, 0},
		{0, s.y, 0, 0},
		{0, 0, s.z, 0},
		{0, 0, 0, 1},
	});
}

inline Mat4 rotateX(float angle) {
	float c = std::cos(angle);
	float s = std::sin(angle);

	return Mat4::rows({
		{1, 0, 0, 0},
		{0, c, -s, 0},
		{0, s, c, 0},
		{0, 0, 0, 1},
	});
}

inline Mat4 rotateY(float angle) {
	float c = std::cos(angle);
	float s = std::sin(angle);

	return Mat4::rows({
		{c, 0, s, 0},
		{0, 1, 0, 0},
		{-s, 0, c, 0},
		{0, 0, 0, 1},
	});
}

inline Mat4 rotateZ(float angle) {
	float c = std::cos(angle);
	float s = std::sin(angle);

	return Mat4::rows({
		{c, -s, 0, 0},
		{s, c, 0, 0},
		{0, 0, 1, 0},
		{0, 0, 0, 1},
	});
}

inline Mat4 rotateEuler(Vec3 angles) {
	return rotateZ(angles.z) * rotateY(angles.y) * rotateX(angles.x);
}

inline Mat4 lookAt(Vec3 eye, Vec3 target, Vec3 up) {
	Vec3 z = normalize(target - eye);
	Vec3 x = normalize(cross(z, up));
	Vec3 y = cross(z, x);

	return Mat4::rows({
		{x.x, x.y, x.z, -dot(x, eye)},
		{y.x, y.y, y.z, -dot(y, eye)},
		{z.x, z.y, z.z, -dot(z, eye)},
		{0, 0, 0, 1},
	});
}

inline Mat4 orthographic(float l, float r, float t, float b, float n, float f) {
	return Mat4::rows({
		{2 / (r - l), 0, 0, -(r + l) / (r - l)},
		{0, 2 / (b - t), 0, -(b + t) / (b - t)},
		{0, 0, 1 / (f - n), -n / (f - n)},
		{0, 0, 0, 1},
	});
}

inline Mat4 frustumToBox(float n, float f) {
	return Mat4::rows({
		{n, 0, 0, 0},
		{0, n, 0, 0},
		{0, 0, f + n, -f * n},
		{0, 0, 1, 0},
	});
}

inline Mat4 perspective(float fov_y, float aspect, float n, float f) {
	float b = n * std::tan(fov_y / 2);
	float r = aspect * b;

	return orthographic(-r, r, -b, b, n, f) * frustumToBox(n, f);
}

}
