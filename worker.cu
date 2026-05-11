// ============================================================================
// worker.cu  --  Distributed CUDA Ray Tracer
//
// Usage: ./worker <coordinator_ip> <coordinator_port>
//   e.g. ./worker 127.0.0.1 54000
//
// Lifecycle:
//   1. Bind a UDP socket to an ephemeral port.
//   2. Send PktRegister to the coordinator; wait for PktRegisterAck (SceneDesc).
//   3. Build camera basis vectors from the received scene parameters.
//   4. Upload the hardcoded scene (spheres + lights) to GPU constant memory.
//   5. Loop:
//        a. Receive PktWorkOrder from the coordinator.
//        b. Launch renderTile CUDA kernel.
//        c. cudaMemcpy pixels device -> host.
//        d. Send PktTileResult back to the coordinator.
//      Until PktDone is received.
// ============================================================================
#include <SFML/Network.hpp>
#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <cstring>
#include <cstdint>
#include <cstdio>
#include <cmath>
#include "packets.h"

// ── CUDA error-checking macro ─────────────────────────────────────────────────
#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t _err = (call);                                              \
        if (_err != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA error at %s:%d %s\n",                         \
                    __FILE__, __LINE__, cudaGetErrorString(_err));              \
            exit(EXIT_FAILURE);                                                 \
        }                                                                       \
    } while (0)

// ============================================================================
// Math types
// ============================================================================
struct Vec3 {
    float x, y, z;

    __host__ __device__ Vec3 operator+(const Vec3& b) const { return {x + b.x, y + b.y, z + b.z}; }
    __host__ __device__ Vec3 operator-(const Vec3& b) const { return {x - b.x, y - b.y, z - b.z}; }
    __host__ __device__ Vec3 operator*(float t) const { return {x * t, y * t, z * t}; }
    __host__ __device__ Vec3 operator*(const Vec3& b) const { return {x * b.x, y * b.y, z * b.z}; }
    __host__ __device__ Vec3 operator+(float t) const { return {x + t, y + t, z + t}; }

    __host__ __device__ float dot(const Vec3& b) const { return x * b.x + y * b.y + z * b.z; }
    __host__ __device__ float length() const { return sqrtf(dot(*this)); }
    __host__ __device__ Vec3 normalize() const {
        float l = length();
        return {x / l, y / l, z / l};
    }
    __host__ __device__ Vec3 clamp01() const {
        return {
            fminf(1.f, fmaxf(0.f, x)),
            fminf(1.f, fmaxf(0.f, y)),
            fminf(1.f, fmaxf(0.f, z))
        };
    }
};

static Vec3 cross(const Vec3& a, const Vec3& b) {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    };
}

// ============================================================================
// Scene types
// ============================================================================
struct Sphere {
    Vec3 center;
    float radius;
    Vec3 color;
    float shininess;
    float reflectivity;
};

struct Light {
    Vec3 pos;
    Vec3 color;
};

#define NUM_SPHERES 7
#define NUM_LIGHTS 2

__constant__ Sphere d_spheres[NUM_SPHERES];
__constant__ Light d_lights[NUM_LIGHTS];

// ============================================================================
// Ray-sphere intersection
// ============================================================================
__device__ bool intersect(const Vec3& ro, const Vec3& rd,
                          const Sphere& s, float& t_hit)
{
    Vec3 oc = ro - s.center;
    float b = oc.dot(rd); // half-b
    float c = oc.dot(oc) - s.radius * s.radius;
    float disc = b * b - c;

    if (disc < 0.f)
        return false;

    float sq = sqrtf(disc);
    float t0 = -b - sq;
    float t1 = -b + sq;

    if (t1 < 1e-4f)
        return false;

    t_hit = (t0 >= 1e-4f) ? t0 : t1;
    return true;
}

__device__ bool shadowRay(const Vec3& origin, const Vec3& dir, float max_t)
{
    for (int i = 0; i < NUM_SPHERES; ++i) {
        float t;
        if (intersect(origin, dir, d_spheres[i], t) && t < max_t - 1e-3f)
            return true;
    }
    return false;
}

// ============================================================================
// Phong shading
// ============================================================================
__device__ Vec3 shade(const Vec3& hit_pt, const Vec3& normal,
                      const Vec3& view_dir, const Sphere& s)
{
    Vec3 result = s.color * 0.12f;

    for (int i = 0; i < NUM_LIGHTS; ++i) {
        Vec3 to_light = d_lights[i].pos - hit_pt;
        float dist = to_light.length();
        Vec3 L = to_light * (1.f / dist);

        if (shadowRay(hit_pt, L, dist))
            continue;

        float diff = fmaxf(0.f, normal.dot(L));
        result = result + s.color * d_lights[i].color * diff;

        Vec3 H = (L + view_dir).normalize();
        float spec = powf(fmaxf(0.f, normal.dot(H)), s.shininess);
        result = result + d_lights[i].color * spec * 0.6f;
    }

    return result.clamp01();
}

// ============================================================================
// Sky background gradient
// ============================================================================
__device__ Vec3 skyColor(const Vec3& rd)
{
    float t = 0.5f * (rd.normalize().y + 1.f);
    Vec3 horizon = {0.95f, 0.80f, 0.55f};
    Vec3 zenith = {0.08f, 0.18f, 0.48f};
    return horizon * (1.f - t) + zenith * t;
}

// ============================================================================
// Tile rendering kernel
// ============================================================================
__global__ void renderTile(
    uint8_t* d_pixels,
    uint16_t x_offset,
    uint16_t y_offset,
    uint16_t tile_w,
    uint16_t tile_h,
    uint16_t image_w,
    uint16_t image_h,
    float fov_deg,
    Vec3 cam_origin,
    Vec3 cam_forward,
    Vec3 cam_right,
    Vec3 cam_up
)
{
    const int px = threadIdx.x + blockIdx.x * blockDim.x;
    const int py = threadIdx.y + blockIdx.y * blockDim.y;

    if (px >= tile_w || py >= tile_h)
        return;

    const int img_x = px + x_offset;
    const int img_y = py + y_offset;

    constexpr float PI = 3.14159265358979f;
    const float aspect = static_cast<float>(image_w) / static_cast<float>(image_h);
    const float half_h = tanf(fov_deg * 0.5f * PI / 180.f);
    const float half_w = half_h * aspect;

    const float u = ((static_cast<float>(img_x) + 0.5f) / static_cast<float>(image_w)) * 2.f - 1.f;
    const float v = -((((static_cast<float>(img_y) + 0.5f) / static_cast<float>(image_h)) * 2.f) - 1.f);

    Vec3 rd = (cam_forward + cam_right * (u * half_w) + cam_up * (v * half_h)).normalize();

    float t_min = 1e30f;
    int hit_idx = -1;

    for (int i = 0; i < NUM_SPHERES; ++i) {
        float t_hit;
        if (intersect(cam_origin, rd, d_spheres[i], t_hit) && t_hit < t_min) {
            t_min = t_hit;
            hit_idx = i;
        }
    }

    Vec3 color;
    if (hit_idx >= 0) {
        Vec3 hit_pt = cam_origin + rd * t_min;
        Vec3 normal = (hit_pt - d_spheres[hit_idx].center).normalize();
        Vec3 view = (cam_origin - hit_pt).normalize();
        color = shade(hit_pt, normal, view, d_spheres[hit_idx]);
    } else {
        color = skyColor(rd);
    }

    const int out_idx = (py * tile_w + px) * 4;
    d_pixels[out_idx + 0] = static_cast<uint8_t>(color.x * 255.f);
    d_pixels[out_idx + 1] = static_cast<uint8_t>(color.y * 255.f);
    d_pixels[out_idx + 2] = static_cast<uint8_t>(color.z * 255.f);
    d_pixels[out_idx + 3] = 255u;
}

// ============================================================================
// main
// ============================================================================
int main(int argc, char* argv[])
{
    if (argc < 3) {
        std::cerr << "Usage: ./worker <coordinator_ip> <coordinator_port>\n";
        return 1;
    }

    sf::IpAddress coord_ip(argv[1]);
    unsigned short coord_port = static_cast<unsigned short>(std::stoi(argv[2]));

    // ── Bind UDP socket to an ephemeral port ──────────────────────────────────
    sf::UdpSocket socket;
    if (socket.bind(sf::Socket::AnyPort) != sf::Socket::Done) {
        std::cerr << "[worker] Failed to bind UDP socket\n";
        return 1;
    }
    unsigned short my_port = socket.getLocalPort();

    std::cout << "[worker] Bound to port " << my_port << "\n";

    // ── Send PktRegister to the coordinator ───────────────────────────────────
    PktRegister reg;
    reg.worker_port = my_port;
    socket.send(&reg, sizeof(reg), coord_ip, coord_port);

    std::cout << "[worker] Registration sent to "
              << coord_ip << ":" << coord_port << "\n";

    // ── Receive PktRegisterAck (blocking) ─────────────────────────────────────
    socket.setBlocking(true);

    SceneDesc scene{};
    {
        uint8_t buf[512];
        std::size_t received = 0;
        sf::IpAddress sender;
        unsigned short sport = 0;

        for (;;) {
            if (socket.receive(buf, sizeof(buf), received, sender, sport) == sf::Socket::Done &&
                received >= sizeof(PktRegisterAck) &&
                buf[0] == PKT_REGISTER_ACK)
            {
                PktRegisterAck ack;
                std::memcpy(&ack, buf, sizeof(ack));
                scene = ack.scene;
                break;
            }
        }
    }

    std::cout << "[worker] Scene received: "
              << scene.image_w << "x" << scene.image_h
              << " tiles " << scene.tile_w << "x" << scene.tile_h
              << " fov=" << scene.fov_deg << " deg\n";

    // ── Build camera basis vectors ────────────────────────────────────────────
    Vec3 cam_origin = { scene.cam_origin[0], scene.cam_origin[1], scene.cam_origin[2] };
    Vec3 cam_lookat = { scene.cam_lookat[0], scene.cam_lookat[1], scene.cam_lookat[2] };
    Vec3 world_up   = { 0.f, 1.f, 0.f };

    Vec3 cam_forward = (cam_lookat - cam_origin).normalize();
    Vec3 cam_right   = cross(cam_forward, world_up).normalize();
    Vec3 cam_up_vec  = cross(cam_right, cam_forward).normalize();

    // ── Upload scene geometry to GPU constant memory ──────────────────────────
    Sphere h_spheres[NUM_SPHERES] = {
        {{ 0.f, -100.5f, 0.f}, 100.f, {0.40f, 0.65f, 0.30f},   8.f, 0.f},
        {{ 0.f,    0.0f, 0.f},   0.5f, {0.85f, 0.15f, 0.15f}, 64.f, 0.f},
        {{ 1.2f,   0.0f,-0.5f},  0.5f, {0.15f, 0.40f, 0.90f},128.f, 0.f},
        {{-1.2f,   0.0f,-0.5f},  0.5f, {0.90f, 0.75f, 0.10f}, 32.f, 0.f},
        {{ 0.f,    1.2f,-1.0f},  0.5f, {0.60f, 0.10f, 0.85f},256.f, 0.f},
        {{ 0.6f,  -0.2f, 1.0f},  0.3f, {0.10f, 0.80f, 0.60f}, 64.f, 0.f},
        {{-0.6f,  -0.2f, 1.0f},  0.3f, {0.95f, 0.50f, 0.10f}, 64.f, 0.f},
    };

    Light h_lights[NUM_LIGHTS] = {
        {{ 5.f, 8.f, 5.f}, {1.00f, 0.95f, 0.90f}},
        {{-3.f, 4.f, 2.f}, {0.40f, 0.50f, 0.80f}},
    };

    CUDA_CHECK(cudaMemcpyToSymbol(d_spheres, h_spheres, sizeof(h_spheres)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_lights, h_lights, sizeof(h_lights)));

    const std::size_t nom_pixels = static_cast<std::size_t>(scene.tile_w) * scene.tile_h * 4;
    std::vector<uint8_t> host_pixels(nom_pixels);

    // ── Work loop ─────────────────────────────────────────────────────────────
    for (;;) {
        PktWorkOrder order{};

        uint8_t work_buf[sizeof(PktWorkOrder) + 32];
        std::size_t received = 0;
        sf::IpAddress sender;
        unsigned short sport = 0;

        if (socket.receive(work_buf, sizeof(work_buf), received, sender, sport) != sf::Socket::Done)
            continue;

        if (received > 0 && work_buf[0] == PKT_DONE) {
            std::cout << "[worker] Received PKT_DONE. Exiting.\n";
            break;
        }

        if (received < sizeof(PktWorkOrder) || work_buf[0] != PKT_WORK_ORDER)
            continue;

        std::memcpy(&order, work_buf, sizeof(order));

        std::cout << "[worker] Tile " << order.tile_id
                  << " offset=(" << order.x_offset << "," << order.y_offset << ")"
                  << " size=" << order.tile_w << "x" << order.tile_h << "\n";

        const std::size_t pixel_bytes =
            static_cast<std::size_t>(order.tile_w) * order.tile_h * 4;

        // ── Allocate device pixel buffer ──────────────────────────────────────
        uint8_t* d_pixels = nullptr;
        CUDA_CHECK(cudaMalloc(&d_pixels, pixel_bytes));

        // ── Launch renderTile kernel ──────────────────────────────────────────
        dim3 block(16, 16);
        dim3 grid((order.tile_w + 15u) / 16u,
                  (order.tile_h + 15u) / 16u);

        renderTile<<<grid, block>>>(
            d_pixels,
            order.x_offset, order.y_offset, order.tile_w, order.tile_h,
            scene.image_w, scene.image_h, scene.fov_deg,
            cam_origin, cam_forward, cam_right, cam_up_vec
        );
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        // ── Copy rendered pixels device -> host ───────────────────────────────
        if (host_pixels.size() < pixel_bytes)
            host_pixels.resize(pixel_bytes);

        CUDA_CHECK(cudaMemcpy(host_pixels.data(), d_pixels,
                              pixel_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(d_pixels));

        // ── Send PktTileResult back to the coordinator ────────────────────────
        std::vector<uint8_t> pkt(sizeof(PktTileResult) + pixel_bytes);

        PktTileResult hdr;
        hdr.tile_id = order.tile_id;
        hdr.tile_w = order.tile_w;
        hdr.tile_h = order.tile_h;

        std::memcpy(pkt.data(), &hdr, sizeof(hdr));
        std::memcpy(pkt.data() + sizeof(hdr), host_pixels.data(), pixel_bytes);

        socket.send(pkt.data(), pkt.size(), coord_ip, coord_port);

        std::cout << "[worker] Sent tile " << order.tile_id << "\n";
    }

    return 0;
}
