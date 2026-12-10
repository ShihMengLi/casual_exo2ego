#version 330
// Fixed, periodic metric lattice. Camera rays already include FISHEYE624 distortion.
uniform sampler2D camera_rays;
uniform mat3 camera_to_lattice;
uniform vec3 camera_center;
uniform float spacing;
uniform float rod_radius;
uniform float node_radius;
uniform float far_distance;
uniform vec3 edge_color;
uniform vec3 joint_color;
uniform int sphere_warps;
uniform float sphere_weft_degrees;
uniform float sphere_major_width;
uniform bool environment_only;
layout(location = 0) out vec4 color;
const float PI = 3.141592653589793;

vec3 hsv(float h, float s, float v) {
    vec3 p = abs(fract(vec3(h) + vec3(0.0, 2.0/3.0, 1.0/3.0))*6.0-3.0);
    return v * mix(vec3(1.0), clamp(p-1.0, 0.0, 1.0), s);
}

vec3 environment(vec3 d) {
    float longitude = atan(d.x, d.z);
    float latitude = asin(clamp(-d.y, -1.0, 1.0));
    float hue = fract(longitude / (2.0*PI) + 0.48);
    vec3 base = hsv(hue, 0.52 + 0.22*cos(latitude), 0.84 + 0.12*sin(latitude));
    // Warps are longitude meridians; weft lines are parallels at the requested latitude gap.
    vec2 angles = vec2(longitude * float(sphere_warps) / (2.0*PI), latitude / radians(sphere_weft_degrees));
    vec2 distance_to_line = abs(fract(angles + 0.5)-0.5);
    vec2 aa = max(fwidth(angles), vec2(0.0001));
    vec2 grid = 1.0-smoothstep(aa*0.35, aa*1.15, distance_to_line);
    // Three complete great circles: x=0 (longitude 0/180), y=0 (equator),
    // z=0 (longitude 90/270). Plane distances avoid the longitude seam.
    vec3 circle_angles = asin(clamp(d, -1.0, 1.0));
    vec3 circle_pixels = abs(circle_angles) / max(fwidth(circle_angles), vec3(0.00001));
    float half_width = 0.75*sphere_major_width;
    vec3 major = 1.0-smoothstep(vec3(half_width-0.4), vec3(half_width+0.4), circle_pixels);
    float guides = max(max(grid.x,grid.y), max(major.x,max(major.y,major.z)));
    return mix(base, vec3(0.94), 0.30*guides);
}

vec2 scene(vec3 p) {
    // Nodes sit at half-cell offsets, keeping the first camera off a node.
    vec3 q = mod(p, spacing)-0.5*spacing;
    float sphere = length(q)-node_radius;
    float cylinder = min(length(q.xy), min(length(q.xz), length(q.yz)))-rod_radius;
    return sphere < cylinder ? vec2(sphere,1.0) : vec2(cylinder,0.0);
}

void main() {
    // The uploaded texture and raw framebuffer use the same row order:
    // integer framebuffer y=0 corresponds to top image row y=0.
    vec4 ray = texelFetch(camera_rays, ivec2(gl_FragCoord.xy), 0);
    if (ray.w < 0.5) { color=vec4(0.0,0.0,0.0,1.0); return; }
    vec3 d = normalize(camera_to_lattice * ray.xyz);
    vec3 sky = environment(d);
    if (environment_only) { color=vec4(sky,1.0); return; }
    float t = 0.04;
    bool hit = false;
    vec2 sample_value=vec2(0.0);
    // Sphere tracing the exact union distance of periodic cylinders/spheres.
    for (int i=0; i<384; ++i) {
        sample_value=scene(camera_center+t*d);
        if (sample_value.x < 0.0003) { hit=true; break; }
        t += max(sample_value.x*0.92, 0.00012);
        if (t > far_distance) break;
    }
    if (!hit) { color=vec4(sky,1.0); return; }
    vec3 p=camera_center+t*d;
    float e=0.0006;
    vec3 normal=normalize(vec3(
        scene(p+vec3(e,0,0)).x-scene(p-vec3(e,0,0)).x,
        scene(p+vec3(0,e,0)).x-scene(p-vec3(0,e,0)).x,
        scene(p+vec3(0,0,e)).x-scene(p-vec3(0,0,e)).x));
    vec3 light=normalize(vec3(-0.4,-0.7,-0.6));
    bool is_node=sample_value.y>0.5;
    float lighting=max(dot(normal,light),0.0);
    // Keep soft edge shading while using the requested RGB material color.
    float diffuse=is_node ? 0.42+0.58*lighting : 0.72+0.28*lighting;
    vec3 base=is_node ? joint_color : edge_color;
    float spec=pow(max(dot(reflect(-light,normal),-d),0.0),24.0)*0.16;
    // Gentle range fade avoids a hard draw-distance boundary.
    float fog=smoothstep(far_distance*0.55,far_distance,t)*0.88;
    color=vec4(mix(base*diffuse+spec,sky,fog),1.0);
}
