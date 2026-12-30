// PRI'MAT Engine — Cross-Backend Single-Source Shader Portability Layer (Metal 3.1 MSL & Vulkan 1.4 GLSL 460)
// Included by all `*_shared.h` headers, `.metal` translation units, and `shaders/glsl/*` entry points.

#ifndef PRIMAT_RENDER3D_SHARED_LANG_H
#define PRIMAT_RENDER3D_SHARED_LANG_H

#ifdef __METAL_VERSION__

#include <metal_stdlib>
using namespace metal;

#define R3D_IS_METAL 1
#define R3D_ALIGN16 alignas(16)
#define R3D_CONST constant
#define R3D_CONSTEXPR constexpr
#define R3D_INLINE inline
#define R3D_CREF(T) constant T&
#define R3D_DEV_CREF(T) device const T&
#define R3D_OUT(T, name) thread T& name
#define R3D_INOUT(T, name) thread T& name
#define R3D_OFFSETOF(T, M) __builtin_offsetof(T, M)

#define R3D_TEX2D_PARAM(name) texture2d<float> name
#define R3D_TEXCUBE_PARAM(name) texturecube<float> name
#define R3D_SHADOW_ARRAY_PARAM(name) depth2d_array<float> name
#define R3D_SAMPLER_PARAM(name) sampler name
#define R3D_SHADOW_SAMPLER_PARAM(name) sampler name

#define R3D_SAMPLE_2D(tex, samp, uv) (tex).sample((samp), (uv))
#define R3D_SAMPLE_2D_LOD(tex, samp, uv, lod) (tex).sample((samp), (uv), level(lod))
#define R3D_SAMPLE_DEPTH_2D(tex, samp, uv) (tex).sample((samp), (uv))
#define R3D_SAMPLE_CUBE_LOD(tex, samp, dir, lod) (tex).sample((samp), (dir), level(lod))
#define R3D_SAMPLE_SHADOW_CMP(tex, samp, uv, slice, z_ref) (tex).sample_compare((samp), (uv), (slice), (z_ref))
#define R3D_SAMPLE_SHADOW_RAW(tex, samp, uv, slice) (tex).sample((samp), (uv), (slice))

#define r3d_rsqrt(x) rsqrt(x)
#define r3d_atan2(y, x) atan2((y), (x))
#define r3d_fmod(x, y) fmod((x), (y))
#define r3d_as_uint(x) as_type<uint>(x)
#define r3d_dfdx(x) dfdx(x)
#define r3d_dfdy(x) dfdy(x)
#define r3d_fwidth(x) fwidth(x)
#define r3d_discard() discard_fragment()

// Compile-time specialization function constants (defaulting to `false` when unspecialized)
constant bool kRawSpecHasVertexDisplacement [[function_constant(0)]];
constant bool kRawSpecHasTubularRelief      [[function_constant(1)]];
constant bool kRawSpecHasMicroRelief        [[function_constant(2)]];
constant bool kRawSpecHasScar               [[function_constant(3)]];
constant bool kRawSpecHasLandmarks          [[function_constant(4)]];
constant bool kRawSpecHasClearcoat          [[function_constant(5)]];
constant bool kRawSpecHasSubsurface         [[function_constant(6)]];
constant bool kRawSpecHasAreaCatchlights    [[function_constant(7)]];
constant bool kRawSpecHasMucosalZone        [[function_constant(8)]];
constant bool kRawSpecHasAlbedoTex          [[function_constant(9)]];
constant bool kRawSpecHasNormalTex          [[function_constant(10)]];
constant bool kRawSpecHasOrmTex             [[function_constant(11)]];
constant bool kRawSpecHasEmissiveTex        [[function_constant(12)]];
constant bool kRawSpecAlphaMasked           [[function_constant(13)]];
constant bool kRawSpecHasLocalizedSpots     [[function_constant(14)]];

constant bool kSpecHasVertexDisplacement = is_function_constant_defined(kRawSpecHasVertexDisplacement) ? kRawSpecHasVertexDisplacement : false;
constant bool kSpecHasTubularRelief      = is_function_constant_defined(kRawSpecHasTubularRelief)      ? kRawSpecHasTubularRelief      : false;
constant bool kSpecHasMicroRelief        = is_function_constant_defined(kRawSpecHasMicroRelief)        ? kRawSpecHasMicroRelief        : false;
constant bool kSpecHasScar               = is_function_constant_defined(kRawSpecHasScar)               ? kRawSpecHasScar               : false;
constant bool kSpecHasLandmarks          = is_function_constant_defined(kRawSpecHasLandmarks)          ? kRawSpecHasLandmarks          : false;
constant bool kSpecHasClearcoat          = is_function_constant_defined(kRawSpecHasClearcoat)          ? kRawSpecHasClearcoat          : false;
constant bool kSpecHasSubsurface         = is_function_constant_defined(kRawSpecHasSubsurface)         ? kRawSpecHasSubsurface         : false;
constant bool kSpecHasAreaCatchlights    = is_function_constant_defined(kRawSpecHasAreaCatchlights)    ? kRawSpecHasAreaCatchlights    : false;
constant bool kSpecHasMucosalZone        = is_function_constant_defined(kRawSpecHasMucosalZone)        ? kRawSpecHasMucosalZone        : false;
constant bool kSpecHasAlbedoTex          = is_function_constant_defined(kRawSpecHasAlbedoTex)          ? kRawSpecHasAlbedoTex          : false;
constant bool kSpecHasNormalTex          = is_function_constant_defined(kRawSpecHasNormalTex)          ? kRawSpecHasNormalTex          : false;
constant bool kSpecHasOrmTex             = is_function_constant_defined(kRawSpecHasOrmTex)             ? kRawSpecHasOrmTex             : false;
constant bool kSpecHasEmissiveTex        = is_function_constant_defined(kRawSpecHasEmissiveTex)        ? kRawSpecHasEmissiveTex        : false;
constant bool kSpecAlphaMasked           = is_function_constant_defined(kRawSpecAlphaMasked)           ? kRawSpecAlphaMasked           : false;
constant bool kSpecHasLocalizedSpots     = is_function_constant_defined(kRawSpecHasLocalizedSpots)     ? kRawSpecHasLocalizedSpots     : false;

#else // Vulkan GLSL 460

#define R3D_IS_GLSL 1
#define R3D_ALIGN16
#define R3D_CONST const
#define R3D_CONSTEXPR const
#define R3D_INLINE
#define R3D_CREF(T) T
#define R3D_DEV_CREF(T) T
#define R3D_OUT(T, name) out T name
#define R3D_INOUT(T, name) inout T name

#define float2 vec2
#define float3 vec3
#define float4 vec4
#define uint2 uvec2
#define uint3 uvec3
#define uint4 uvec4
#define int2 ivec2
#define int3 ivec3
#define int4 ivec4
#define float3x3 mat3
#define float4x4 mat4

#define R3D_TEX2D_PARAM(name) texture2D name
#define R3D_TEXCUBE_PARAM(name) textureCube name
#define R3D_SHADOW_ARRAY_PARAM(name) texture2DArray name
#define R3D_SAMPLER_PARAM(name) sampler name
#define R3D_SHADOW_SAMPLER_PARAM(name) samplerShadow name

#ifdef R3D_STAGE_FRAG
#define R3D_SAMPLE_2D(tex, samp, uv) texture(sampler2D((tex), (samp)), (uv))
#else
#define R3D_SAMPLE_2D(tex, samp, uv) textureLod(sampler2D((tex), (samp)), (uv), 0.0)
#endif
#define R3D_SAMPLE_2D_LOD(tex, samp, uv, lod) textureLod(sampler2D((tex), (samp)), (uv), (lod))
#define R3D_SAMPLE_DEPTH_2D(tex, samp, uv) textureLod(sampler2D((tex), (samp)), (uv), 0.0).r
#define R3D_SAMPLE_CUBE_LOD(tex, samp, dir, lod) textureLod(samplerCube((tex), (samp)), (dir), (lod))
#define R3D_SAMPLE_SHADOW_CMP(tex, samp, uv, slice, z_ref) texture(sampler2DArrayShadow((tex), (samp)), vec4((uv), float(slice), (z_ref)))
#define R3D_SAMPLE_SHADOW_RAW(tex, samp, uv, slice) textureLod(sampler2DArray((tex), (samp)), vec3((uv), float(slice)), 0.0).r

#define r3d_rsqrt(x) inversesqrt(x)
#define r3d_atan2(y, x) atan((y), (x))
#define r3d_fmod(x, y) mod((x), (y))
#define r3d_as_uint(x) floatBitsToUint(x)
#ifdef R3D_STAGE_FRAG
#define r3d_dfdx(x) dFdx(x)
#define r3d_dfdy(x) dFdy(x)
#define r3d_fwidth(x) fwidth(x)
#define r3d_discard() discard
#else
#define r3d_dfdx(x) ((x) * 0.0)
#define r3d_dfdy(x) ((x) * 0.0)
#define r3d_fwidth(x) ((x) * 0.0)
#define r3d_discard()
#endif

// Compile-time SPIR-V specialization constants (`VkSpecializationInfo`, `0..=13`)
layout(constant_id = 0)  const bool kSpecHasVertexDisplacement = false;
layout(constant_id = 1)  const bool kSpecHasTubularRelief      = false;
layout(constant_id = 2)  const bool kSpecHasMicroRelief        = false;
layout(constant_id = 3)  const bool kSpecHasScar               = false;
layout(constant_id = 4)  const bool kSpecHasLandmarks          = false;
layout(constant_id = 5)  const bool kSpecHasClearcoat          = false;
layout(constant_id = 6)  const bool kSpecHasSubsurface         = false;
layout(constant_id = 7)  const bool kSpecHasAreaCatchlights    = false;
layout(constant_id = 8)  const bool kSpecHasMucosalZone        = false;
layout(constant_id = 9)  const bool kSpecHasAlbedoTex          = false;
layout(constant_id = 10) const bool kSpecHasNormalTex          = false;
layout(constant_id = 11) const bool kSpecHasOrmTex             = false;
layout(constant_id = 12) const bool kSpecHasEmissiveTex        = false;
layout(constant_id = 13) const bool kSpecAlphaMasked           = false;
layout(constant_id = 14) const bool kSpecHasLocalizedSpots     = false;

#endif // __METAL_VERSION__

#endif // PRIMAT_RENDER3D_SHARED_LANG_H
