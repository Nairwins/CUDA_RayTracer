#include <iostream>
#include <time.h>
#include <float.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <curand_kernel.h>


// ===============================================================================================
// VEC3 HELPER
// ===============================================================================================
class vec3 {
public:
    __host__ __device__ vec3() {}
    __host__ __device__ vec3(float e0, float e1, float e2) { e[0] = e0; e[1] = e1; e[2] = e2; }
    __host__ __device__ inline float x() const { return e[0]; }
    __host__ __device__ inline float y() const { return e[1]; }
    __host__ __device__ inline float z() const { return e[2]; }
    __host__ __device__ inline float r() const { return e[0]; }
    __host__ __device__ inline float g() const { return e[1]; }
    __host__ __device__ inline float b() const { return e[2]; }

    __host__ __device__ inline const vec3& operator+() const { return *this; }
    __host__ __device__ inline vec3 operator-() const { return vec3(-e[0], -e[1], -e[2]); }
    __host__ __device__ inline float operator[](int i) const { return e[i]; }
    __host__ __device__ inline float& operator[](int i) { return e[i]; }

    __host__ __device__ inline vec3& operator+=(const vec3& v2) {
        e[0] += v2.e[0]; e[1] += v2.e[1]; e[2] += v2.e[2]; return *this;
    }
    __host__ __device__ inline vec3& operator*=(const vec3& v2) {
        e[0] *= v2.e[0]; e[1] *= v2.e[1]; e[2] *= v2.e[2]; return *this;
    }
    __host__ __device__ inline vec3& operator/=(const float t) {
        float k = 1.0f/t; e[0] *= k; e[1] *= k; e[2] *= k; return *this;
    }

    __host__ __device__ inline float length() const { return sqrt(e[0]*e[0] + e[1]*e[1] + e[2]*e[2]); }
    __host__ __device__ inline float squared_length() const { return e[0]*e[0] + e[1]*e[1] + e[2]*e[2]; }
    
    float e[3];
};

__host__ __device__ inline vec3 operator+(const vec3& v1, const vec3& v2) { return vec3(v1.e[0] + v2.e[0], v1.e[1] + v2.e[1], v1.e[2] + v2.e[2]); }
__host__ __device__ inline vec3 operator-(const vec3& v1, const vec3& v2) { return vec3(v1.e[0] - v2.e[0], v1.e[1] - v2.e[1], v1.e[2] - v2.e[2]); }
__host__ __device__ inline vec3 operator*(const vec3& v1, const vec3& v2) { return vec3(v1.e[0] * v2.e[0], v1.e[1] * v2.e[1], v1.e[2] * v2.e[2]); }
__host__ __device__ inline vec3 operator*(float t, const vec3& v) { return vec3(t*v.e[0], t*v.e[1], t*v.e[2]); }
__host__ __device__ inline vec3 operator*(const vec3& v, float t) { return vec3(t*v.e[0], t*v.e[1], t*v.e[2]); }
__host__ __device__ inline vec3 operator/(vec3 v, float t) { return vec3(v.e[0]/t, v.e[1]/t, v.e[2]/t); }
__host__ __device__ inline float dot(const vec3& v1, const vec3& v2) { return v1.e[0] * v2.e[0] + v1.e[1] * v2.e[1] + v1.e[2] * v2.e[2]; }
__host__ __device__ inline vec3 cross(const vec3& v1, const vec3& v2) {
    return vec3( (v1.e[1]*v2.e[2] - v1.e[2]*v2.e[1]),
                 (-(v1.e[0]*v2.e[2] - v1.e[2]*v2.e[0])),
                 (v1.e[0]*v2.e[1] - v1.e[1]*v2.e[0]) );
}
__host__ __device__ inline vec3 unit_vector(vec3 v) { return v / v.length(); }




// ===============================================================================================
// RAY & HITTABLE
// ===============================================================================================
class ray {
public:
    __device__ ray() {}
    __device__ ray(const vec3& a, const vec3& b) { A = a; B = b; }
    __device__ vec3 origin() const { return A; }
    __device__ vec3 direction() const { return B; }
    __device__ vec3 point_at_parameter(float t) const { return A + t*B; }
    vec3 A, B;
};

class material;

struct hit_record {
    float t;
    vec3 p;
    vec3 normal;
    material *mat_ptr;
};

class hitable {
public:
    __device__ virtual bool hit(const ray& r, float t_min, float t_max, hit_record& rec) const = 0;
};




// ===============================================================================================
// MATERIALS
// ===============================================================================================
class material {
public:
    __device__ virtual bool scatter(const ray& r_in, const hit_record& rec, vec3& attenuation, ray& scattered, curandState *local_rand_state) const = 0;
};

#define RANDVEC3 vec3(curand_uniform(local_rand_state), curand_uniform(local_rand_state), curand_uniform(local_rand_state))

__device__ vec3 random_in_unit_sphere(curandState *local_rand_state) {
    vec3 p;
    do {
        p = 2.0f*RANDVEC3 - vec3(1,1,1);
    } while (p.squared_length() >= 1.0f);
    return p;
}

__device__ float schlick(float cosine, float ref_idx) {
    float r0 = (1.0f-ref_idx) / (1.0f+ref_idx);
    r0 = r0*r0;
    return r0 + (1.0f-r0)*pow((1.0f - cosine), 5.0f);
}

__device__ bool refract(const vec3& v, const vec3& n, float ni_over_nt, vec3& refracted) {
    vec3 uv = unit_vector(v);
    float dt = dot(uv, n);
    float discriminant = 1.0f - ni_over_nt*ni_over_nt*(1.0f-dt*dt);
    if (discriminant > 0) {
        refracted = ni_over_nt*(uv - n*dt) - n*sqrt(discriminant);
        return true;
    }
    return false;
}


// LAMBERTIAN
class lambertian : public material {
public:
    __device__ lambertian(const vec3& a) : albedo(a) {}
    __device__ virtual bool scatter(const ray& r_in, const hit_record& rec, vec3& attenuation, ray& scattered, curandState *local_rand_state) const {
        vec3 target = rec.p + rec.normal + random_in_unit_sphere(local_rand_state);
        scattered = ray(rec.p, target-rec.p);
        attenuation = albedo;
        return true;
    }
    vec3 albedo;
};



// METAL
class metal : public material {
public:
    __device__ metal(const vec3& a, float f) : albedo(a) { if (f < 1) fuzz = f; else fuzz = 1; }
    __device__ virtual bool scatter(const ray& r_in, const hit_record& rec, vec3& attenuation, ray& scattered, curandState *local_rand_state) const {
        vec3 reflected = unit_vector(r_in.direction()) - 2.0f*dot(unit_vector(r_in.direction()), rec.normal)*rec.normal;
        scattered = ray(rec.p, reflected + fuzz*random_in_unit_sphere(local_rand_state));
        attenuation = albedo;
        return (dot(scattered.direction(), rec.normal) > 0.0f);
    }
    vec3 albedo;
    float fuzz;
};

// Glass
class dielectric : public material {
public:
    __device__ dielectric(float ri) : ref_idx(ri) {}
    __device__ virtual bool scatter(const ray& r_in, const hit_record& rec, vec3& attenuation, ray& scattered, curandState *local_rand_state) const {
        vec3 outward_normal;
        vec3 reflected = unit_vector(r_in.direction()) - 2.0f*dot(unit_vector(r_in.direction()), rec.normal)*rec.normal;
        float ni_over_nt;
        
        attenuation = vec3(1.0, 1.0, 1.0); // No color attenuation for clear glass
        
        vec3 refracted;
        float reflect_prob;
        float cosine;
        
        if (dot(r_in.direction(), rec.normal) > 0.0f) {
            outward_normal = -rec.normal;
            ni_over_nt = ref_idx;
            cosine = ref_idx * dot(r_in.direction(), rec.normal) / r_in.direction().length();
        }
        else {
            outward_normal = rec.normal;
            ni_over_nt = 1.0f / ref_idx;
            cosine = -dot(r_in.direction(), rec.normal) / r_in.direction().length();
        }
        
        if (refract(r_in.direction(), outward_normal, ni_over_nt, refracted))
            reflect_prob = schlick(cosine, ref_idx);
        else
            reflect_prob = 1.0f;
        
        if (curand_uniform(local_rand_state) < reflect_prob)
            scattered = ray(rec.p, reflected);
        else
            scattered = ray(rec.p, refracted);
            
        return true;
    }
    float ref_idx;
};




// ===============================================================================================
// OBJECTS
// ===============================================================================================

// SPHERE
class sphere : public hitable {
public:
    __device__ sphere() {}
    __device__ sphere(vec3 cen, float r, material *m) : center(cen), radius(r), mat_ptr(m) {};
    __device__ virtual bool hit(const ray& r, float t_min, float t_max, hit_record& rec) const;
    vec3 center;
    float radius;
    material *mat_ptr;
};

__device__ bool sphere::hit(const ray& r, float t_min, float t_max, hit_record& rec) const {
    vec3 oc = r.origin() - center;
    float a = dot(r.direction(), r.direction());
    float b = dot(oc, r.direction());
    float c = dot(oc, oc) - radius*radius;
    float discriminant = b*b - a*c;
    if (discriminant > 0) {
        float temp = (-b - sqrt(discriminant))/a;
        if (temp < t_max && temp > t_min) {
            rec.t = temp;
            rec.p = r.point_at_parameter(rec.t);
            rec.normal = (rec.p - center) / radius;
            rec.mat_ptr = mat_ptr;
            return true;
        }
        temp = (-b + sqrt(discriminant))/a;
        if (temp < t_max && temp > t_min) {
            rec.t = temp;
            rec.p = r.point_at_parameter(rec.t);
            rec.normal = (rec.p - center) / radius;
            rec.mat_ptr = mat_ptr;
            return true;
        }
    }
    return false;
}


// Floor
class plane : public hitable {
public:
    __device__ plane() {}
    __device__ plane(vec3 p0, vec3 n, material *m) : point(p0), normal(unit_vector(n)), mat_ptr(m) {}
    __device__ virtual bool hit(const ray& r, float t_min, float t_max, hit_record& rec) const;
    vec3 point;
    vec3 normal;
    material *mat_ptr;
};

__device__ bool plane::hit(const ray& r, float t_min, float t_max, hit_record& rec) const {
    
    float denominator = dot(r.direction(), normal);
    
    // If denominator is 0, ray is parallel to plane
    if (abs(denominator) > 1e-6) {
        vec3 p0l0 = point - r.origin();
        float t = dot(p0l0, normal) / denominator;
        
        if (t < t_max && t > t_min) {
            rec.t = t;
            rec.p = r.point_at_parameter(t);
            rec.normal = normal;
            // Ensure normal points against ray
            if (dot(rec.normal, r.direction()) > 0) rec.normal = -rec.normal; 
            rec.mat_ptr = mat_ptr;
            return true;
        }
    }
    return false;
}


// HITTABLE LIST
class hitable_list : public hitable {
public:
    __device__ hitable_list() {}
    __device__ hitable_list(hitable **l, int n) { list = l; list_size = n; }
    __device__ virtual bool hit(const ray& r, float t_min, float t_max, hit_record& rec) const;
    hitable **list;
    int list_size;
};

__device__ bool hitable_list::hit(const ray& r, float t_min, float t_max, hit_record& rec) const {
    hit_record temp_rec;
    bool hit_anything = false;
    float closest_so_far = t_max;
    for (int i = 0; i < list_size; i++) {
        if (list[i]->hit(r, t_min, closest_so_far, temp_rec)) {
            hit_anything = true;
            closest_so_far = temp_rec.t;
            rec = temp_rec;
        }
    }
    return hit_anything;
}


// CAMERA
class camera {
public:
    __device__ camera(vec3 lookfrom, vec3 lookat, vec3 vup, float vfov, float aspect, float aperture, float focus_dist) {
        float theta = vfov*3.14159265359f/180.0f;
        float half_height = tan(theta/2.0f);
        float half_width = aspect * half_height;
        origin = lookfrom;
        w = unit_vector(lookfrom - lookat);
        u = unit_vector(cross(vup, w));
        v = cross(w, u);
        lower_left_corner = origin - half_width*focus_dist*u - half_height*focus_dist*v - focus_dist*w;
        horizontal = 2.0f*half_width*focus_dist*u;
        vertical = 2.0f*half_height*focus_dist*v;
        lens_radius = aperture / 2.0f;
    }
    __device__ ray get_ray(float s, float t, curandState *local_rand_state) {
        vec3 rd = lens_radius*random_in_unit_sphere(local_rand_state);
        vec3 offset = u * rd.x() + v * rd.y();
        return ray(origin + offset, lower_left_corner + s*horizontal + t*vertical - origin - offset);
    }

    vec3 origin;
    vec3 lower_left_corner;
    vec3 horizontal;
    vec3 vertical;
    vec3 u, v, w;
    float lens_radius;
};



// ===============================================================================================
// RENDERING KERNELS
// ===============================================================================================

__device__ vec3 color(const ray& r, hitable **world, curandState *local_rand_state) {
    ray cur_ray = r;
    vec3 cur_attenuation = vec3(1.0,1.0,1.0);
    
    for(int i = 0; i < 50; i++) {
        hit_record rec;
        if ((*world)->hit(cur_ray, 0.001f, FLT_MAX, rec)) {
            ray scattered;
            vec3 attenuation;
            if(rec.mat_ptr->scatter(cur_ray, rec, attenuation, scattered, local_rand_state)) {
                cur_attenuation *= attenuation;
                cur_ray = scattered;
            } else {
                return vec3(0.0,0.0,0.0);
            }
        } else {
            // Background (Sky)
            vec3 unit_direction = unit_vector(cur_ray.direction());
            float t = 0.5f*(unit_direction.y() + 1.0f);
            vec3 c = (1.0f-t)*vec3(1.0, 1.0, 1.0) + t*vec3(0.5, 0.7, 1.0);
            return cur_attenuation * c;
        }
    }
    return vec3(0.0,0.0,0.0);
}

__global__ void render_init(int max_x, int max_y, curandState *rand_state) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    int j = threadIdx.y + blockIdx.y * blockDim.y;
    if((i >= max_x) || (j >= max_y)) return;
    int pixel_index = j*max_x + i;
    curand_init(1984, pixel_index, 0, &rand_state[pixel_index]);
}

__global__ void render(vec3 *fb, int max_x, int max_y, int ns, camera **cam, hitable **world, curandState *rand_state) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    int j = threadIdx.y + blockIdx.y * blockDim.y;
    if((i >= max_x) || (j >= max_y)) return;
    int pixel_index = j*max_x + i;
    curandState local_rand_state = rand_state[pixel_index];
    vec3 col(0,0,0);
    for(int s=0; s < ns; s++) {
        float u = float(i + curand_uniform(&local_rand_state)) / float(max_x);
        float v = float(j + curand_uniform(&local_rand_state)) / float(max_y);
        ray r = (*cam)->get_ray(u, v, &local_rand_state);
        col += color(r, world, &local_rand_state);
    }
    rand_state[pixel_index] = local_rand_state;
    col /= float(ns);
    col[0] = sqrt(col[0]);
    col[1] = sqrt(col[1]);
    col[2] = sqrt(col[2]);
    fb[pixel_index] = col;
}

__global__ void create_world(hitable **d_list, hitable **d_world, camera **d_camera, int nx, int ny) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        
        // --- 1. THE FLOOR (Infinite Plane) ---
        d_list[0] = new plane(vec3(0, -0.5, 0), vec3(0, 0.1, 0), new lambertian(vec3(0.35, 0.2, 0.1)));

        // --- 2. CENTER SPHERE (Orange Matte) ---
        d_list[1] = new sphere(vec3(0, 0, -1.5), 0.5, new lambertian(vec3(1, 0.5, 0.1)));

        // --- 3. LEFT SPHERE (Black Metallic) ---
        d_list[2] = new sphere(vec3(-1.2, 0, -2.5), 0.5, new metal(vec3(0.1, 0.1, 0.1), 0.3));

        // --- 4. RIGHT SPHERE (Glass) ---
        d_list[3] = new sphere(vec3(1.2, 0, -2.5), 0.5, new dielectric(1.1));

        *d_world = new hitable_list(d_list, 4);

        // --- CAMERA SETUP ---
        vec3 lookfrom(0, 1.5, 2.0); // Up and back
        vec3 lookat(0, 0, -2.0);    // Looking slightly downwards towards the back
        float dist_to_focus = (lookfrom-lookat).length();
        float aperture = 0.05;
        *d_camera = new camera(lookfrom, lookat, vec3(0,1,0), 40.0, float(nx)/float(ny), aperture, dist_to_focus);
    }
}

__global__ void free_world(hitable **d_list, hitable **d_world, camera **d_camera) {
    for(int i=0; i < 4; i++) {
        if(i==0) delete ((plane *)d_list[i])->mat_ptr;
        else delete ((sphere *)d_list[i])->mat_ptr;
        delete d_list[i];
    }
    delete *d_world;
    delete *d_camera;
}






// ===============================================================================================
// MAIN
// ===============================================================================================
int main() {
    int nx = 1200;
    int ny = 600;
    int ns = 100; // samples for quality
    int tx = 8;
    int ty = 8;

    std::cerr << "Rendering " << nx << "x" << ny << " with " << ns << " samples...\n";

    int num_pixels = nx*ny;
    size_t fb_size = num_pixels*sizeof(vec3);

    vec3 *fb;
    cudaMallocManaged((void **)&fb, fb_size);

    curandState *d_rand_state;
    cudaMalloc((void **)&d_rand_state, num_pixels*sizeof(curandState));

    hitable **d_list;
    cudaMalloc((void **)&d_list, 4*sizeof(hitable *));
    hitable **d_world;
    cudaMalloc((void **)&d_world, sizeof(hitable *));
    camera **d_camera;
    cudaMalloc((void **)&d_camera, sizeof(camera *));

    dim3 blocks(nx/tx+1, ny/ty+1);
    dim3 threads(tx, ty);
    
    render_init<<<blocks, threads>>>(nx, ny, d_rand_state);
    cudaDeviceSynchronize();

    create_world<<<1,1>>>(d_list, d_world, d_camera, nx, ny);
    cudaDeviceSynchronize();

    clock_t start, stop;
    start = clock();
    render<<<blocks, threads>>>(fb, nx, ny, ns, d_camera, d_world, d_rand_state);
    cudaDeviceSynchronize();
    stop = clock();
    double timer_seconds = ((double)(stop - start)) / CLOCKS_PER_SEC;
    std::cerr << "Render took " << timer_seconds << " seconds.\n";

    // Output PPM
    std::cout << "P3\n" << nx << " " << ny << "\n255\n";
    for (int j = ny-1; j >= 0; j--) {
        for (int i = 0; i < nx; i++) {
            size_t pixel_index = j*nx + i;
            int ir = int(255.99*fb[pixel_index].r());
            int ig = int(255.99*fb[pixel_index].g());
            int ib = int(255.99*fb[pixel_index].b());
            std::cout << ir << " " << ig << " " << ib << "\n";
        }
    }

    free_world<<<1,1>>>(d_list, d_world, d_camera);
    cudaDeviceSynchronize();
    cudaFree(d_camera);
    cudaFree(d_world);
    cudaFree(d_list);
    cudaFree(d_rand_state);
    cudaFree(fb);

    return 0;
}
