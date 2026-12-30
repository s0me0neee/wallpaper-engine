// Ours: the air lit by a point lamp (`castvolumetrics`), as deep a ball of it as the lamp reaches (plan.md §4.49). Seen from
// straight ahead, whatever stands in it: nothing in a flat scene has a depth.
uniform vec4 g_Color4;
uniform float u_LightPower[1];
uniform float u_Density;
uniform float u_Falloff;
// How many places along the line of sight are looked at. WE's few are seen in the result.
uniform float u_Looks;
// How far past its place each is, in steps.
uniform float u_Past;

varying vec2 v_TexCoord;

void main() {
	vec2 at = v_TexCoord * 2.0 - 1.0;
	float deep = sqrt(max(1.0 - dot(at, at), 0.0));
	float light = 0.0;
	for (float look = 1.0; look <= u_Looks; look += 1.0) {
		float along = ((look + u_Past) / (u_Looks + 1.0) * 2.0 - 1.0) * deep;
		light += pow(max(1.0 - sqrt(dot(at, at) + along * along), 0.0), u_Falloff);
	}
	float scattered = 0.125 * (1.0 - exp(-u_Density * deep));
	vec3 lit = g_Color4.rgb * (scattered * u_LightPower[0] * light / u_Looks);
	float energy = max(lit.r, max(lit.g, lit.b));
	gl_FragColor = vec4(lit / max(energy, 0.0001), 1.0 - exp(-max(energy, 0.0)));
}
