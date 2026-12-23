// Ours: an image layer lit by the scene's spot and point lights, a Cook-Torrance surface seen from straight ahead.
// A light's `radius` only makes it brighter here: nothing ends at it (plan.md §4.43).
uniform sampler2D g_Texture0;
uniform sampler2D g_Texture1; // {"combo":"NORMALMAP"}

uniform float g_Roughness; // {"material":"roughness","default":0.7}
uniform float g_Metallic; // {"material":"metallic","default":0}

// The layer in the scene: its middle, its size, and its roll; y up.
uniform vec3 u_Middle;
uniform vec2 u_Size;
uniform float u_Roll;
uniform vec3 u_Ambient;

const int LIGHTS = 4;
const float PI = 3.14159265;
uniform vec3 u_LightPlace[LIGHTS];
// Its colour times its radius squared.
uniform vec3 u_LightColor[LIGHTS];
uniform float u_LightPower[LIGHTS];
uniform vec3 u_LightAim[LIGHTS];
// The cosines of its outer and inner cone; both -2 for a light that shines all round.
uniform vec2 u_LightCone[LIGHTS];

varying vec2 v_TexCoord;

vec2 turned(vec2 at) {
	return vec2(at.x * cos(u_Roll) - at.y * sin(u_Roll), at.x * sin(u_Roll) + at.y * cos(u_Roll));
}

float shadowing(float facing, float k) {
	return facing / (facing * (1.0 - k) + k);
}

void main() {
	vec4 color = texture2D(g_Texture0, v_TexCoord);
	vec3 normal = vec3(0.0, 0.0, 1.0);
#if NORMALMAP
	vec2 slope = texture2D(g_Texture1, v_TexCoord).xy * 2.0 - 1.0;
	normal = normalize(vec3(turned(slope), sqrt(max(1.0 - dot(slope, slope), 0.0))));
#endif
	vec3 here = u_Middle + vec3(turned((v_TexCoord - 0.5) * vec2(u_Size.x, -u_Size.y)), 0.0);
	vec3 base = mix(vec3(0.04), color.rgb, g_Metallic);
	float ahead = max(normal.z, 0.0);
	float k = (g_Roughness + 1.0) * (g_Roughness + 1.0) / 8.0;
	float spread = pow(g_Roughness, 4.0);

	vec3 light = u_Ambient * color.rgb;
	for (int i = 0; i < LIGHTS; ++i) {
		if (u_LightPower[i] <= 0.0) continue;
		vec3 way = u_LightPlace[i] - here;
		float reach = max(length(way), 0.001);
		way /= reach;
		float cone = u_LightCone[i].y < -1.0 ? 1.0 : smoothstep(u_LightCone[i].x, u_LightCone[i].y, -dot(way, u_LightAim[i]));
		vec3 halfway = normalize(way + vec3(0.0, 0.0, 1.0));
		float facing = max(dot(normal, way), 0.0);
		float peak = max(dot(normal, halfway), 0.0);
		float width = peak * peak * (spread - 1.0) + 1.0;
		vec3 fresnel = base + (1.0 - base) * pow(max(1.0 - halfway.z, 0.001), 5.0);
		vec3 gloss = spread / (PI * width * width) * shadowing(max(ahead, 0.001), k) * shadowing(max(facing, 0.001), k) * fresnel;
		vec3 matte = (1.0 - g_Metallic) * (1.0 - fresnel) * color.rgb / PI;
		light += (matte + gloss / max(4.0 * ahead * facing, 0.001)) * u_LightColor[i] * u_LightPower[i] * cone * facing / (reach * reach);
	}
	gl_FragColor = vec4(light, color.a);
}
