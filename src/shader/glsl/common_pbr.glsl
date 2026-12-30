#ifndef WE_SHIM_COMMON_PBR
#define WE_SHIM_COMMON_PBR

// What a lit effect calls. Only `fluidsimulation` includes this in the library, with its LIGHTING off, so the scene's
// lights are left out: an effect that asks for them is seen by ambient light alone.

vec3 PerformLighting_V1(vec3 place, vec3 color, vec3 normal, vec3 view, vec3 specular, vec3 f0, float roughness, float metallic) {
    return vec3(0.0);
}

vec3 CombineLighting(vec3 light, vec3 ambient) {
    return light + ambient;
}

#endif
