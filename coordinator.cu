// ============================================================================
// coordinator.cu  --  Distributed CUDA Ray Tracer
//
// Usage:  ./coordinator <image_width> <image_height> <tile_size> [port]
//   e.g.  ./coordinator 1600 1200 64
//
// Lifecycle:
//   1. Bind a non-blocking UDP socket and wait REGISTRATION_WAIT_MS for workers.
//   2. Build the full tile queue (one PktWorkOrder per tile, row-major).
//   3. Open an SFML window sized to the image.
//   4. Main loop (repeat until all tiles are done):
//        a. Poll SFML window events.
//        b. Dispatch pending tiles to idle workers.
//        c. Check for timed-out tiles and re-queue them.
//        d. Receive PktTileResult datagrams; copy pixels into sf::Image.
//        e. Upload the updated sf::Image to the sf::Texture and draw.
//   5. Broadcast PktDone to all workers; keep window open until user closes it.
// ============================================================================
#include <SFML/Graphics.hpp>
#include <SFML/Network.hpp>
#include <iostream>
#include <vector>
#include <queue>
#include <chrono>
#include <string>
#include <algorithm>
#include <cstring>
#include <cstdint>
#include "packets.h"

// ── Tunables ─────────────────────────────────────────────────────────────────
constexpr int  REGISTRATION_WAIT_MS = 15000;   // registration window length
constexpr int  TILE_TIMEOUT_MS      = 3000;    // ms before a tile is re-dispatched
constexpr int  UDP_RECV_BUF         = 65507;   // max UDP payload size

// ── Worker state ─────────────────────────────────────────────────────────────
struct WorkerInfo {
    sf::IpAddress  ip;
    unsigned short port;
    bool           idle        = true;     // true  -> available for a new tile
    uint32_t       current_tid = 0;        // tile currently assigned to this worker
    std::chrono::steady_clock::time_point dispatch_time; // when the tile was sent
};

// ── Tile tracking ─────────────────────────────────────────────────────────────
struct TileInfo {
    PktWorkOrder order{};       // the work order packet for this tile
    bool         done      = false;
    bool         in_flight = false;
};

// ── Timing helpers ────────────────────────────────────────────────────────────
using Clock = std::chrono::steady_clock;
using Ms    = std::chrono::milliseconds;

static long long msElapsed(const Clock::time_point& t)
{
    return std::chrono::duration_cast<Ms>(Clock::now() - t).count();
}

// ============================================================================
// main
// ============================================================================
int main(int argc, char* argv[])
{
    if (argc < 4) {
        std::cerr << "Usage: ./coordinator <image_width> <image_height>"
                     " <tile_size> [port]\n";
        return 1;
    }

    const uint16_t image_w   = static_cast<uint16_t>(std::stoi(argv[1]));
    const uint16_t image_h   = static_cast<uint16_t>(std::stoi(argv[2]));
    const uint16_t tile_size = static_cast<uint16_t>(std::stoi(argv[3]));
    const unsigned short port = (argc >= 5)
                                    ? static_cast<unsigned short>(std::stoi(argv[4]))
                                    : 54000;

    // ── Scene description ─────────────────────────────────────────────────────
    SceneDesc scene;
    scene.image_w        = image_w;
    scene.image_h        = image_h;
    scene.tile_w         = tile_size;
    scene.tile_h         = tile_size;
    scene.cam_origin[0]  =  0.f;  scene.cam_origin[1] = 1.f;  scene.cam_origin[2] = 5.f;
    scene.cam_lookat[0]  =  0.f;  scene.cam_lookat[1] = 0.f;  scene.cam_lookat[2] = 0.f;
    scene.fov_deg        = 60.f;

    // ── Bind coordinator socket (non-blocking) ────────────────────────────────
    sf::UdpSocket socket;
    if (socket.bind(port) != sf::Socket::Done) {
        std::cerr << "[coord] Failed to bind UDP socket on port " << port << "\n";
        return 1;
    }
    socket.setBlocking(false);

    std::cout << "[coord] Listening on port " << port << "\n"
              << "[coord] Waiting " << REGISTRATION_WAIT_MS
              << " ms for worker registrations...\n";

    // ── Registration phase ────────────────────────────────────────────────────
    std::vector<WorkerInfo> workers;
    auto reg_start = Clock::now();

    while (msElapsed(reg_start) < REGISTRATION_WAIT_MS) {
        uint8_t buf[512];
        std::size_t received = 0;
        sf::IpAddress sender;
        unsigned short sport = 0;

        if (socket.receive(buf, sizeof(buf), received, sender, sport) == sf::Socket::Done &&
            received >= sizeof(PktRegister) &&
            buf[0] == PKT_REGISTER)
        {
            PktRegister reg;
            std::memcpy(&reg, buf, sizeof(reg));

            bool known = false;
            for (const auto& w : workers) {
                if (w.ip == sender && w.port == reg.worker_port) {
                    known = true;
                    break;
                }
            }

            if (!known) {
                WorkerInfo wi;
                wi.ip = sender;
                wi.port = reg.worker_port;
                workers.push_back(wi);

                PktRegisterAck ack;
                ack.scene = scene;
                socket.send(&ack, sizeof(ack), sender, reg.worker_port);

                std::cout << "[coord] Worker: " << sender << ":" << reg.worker_port << "\n";
            }
        }

        sf::sleep(sf::milliseconds(10));
    }

    if (workers.empty()) {
        std::cerr << "[coord] No workers registered — exiting.\n";
        return 1;
    }
    std::cout << "[coord] " << workers.size() << " worker(s) registered.\n";

    // ── Build tile list and pending queue ─────────────────────────────────────
    const int tiles_x     = (image_w + tile_size - 1) / tile_size;
    const int tiles_y     = (image_h + tile_size - 1) / tile_size;
    const int total_tiles = tiles_x * tiles_y;

    std::vector<TileInfo> tiles(total_tiles);
    std::queue<uint32_t>  pending;

    for (int ty = 0; ty < tiles_y; ++ty) {
        for (int tx = 0; tx < tiles_x; ++tx) {
            uint32_t  tid = static_cast<uint32_t>(ty * tiles_x + tx);
            TileInfo& ti  = tiles[tid];
            ti.order.type     = PKT_WORK_ORDER;
            ti.order.tile_id  = tid;
            ti.order.x_offset = static_cast<uint16_t>(tx * tile_size);
            ti.order.y_offset = static_cast<uint16_t>(ty * tile_size);
            ti.order.tile_w   = static_cast<uint16_t>(
                std::min((int)tile_size, (int)image_w - tx * (int)tile_size));
            ti.order.tile_h   = static_cast<uint16_t>(
                std::min((int)tile_size, (int)image_h - ty * (int)tile_size));
            pending.push(tid);
        }
    }
    std::cout << "[coord] " << total_tiles << " tiles queued ("
              << tiles_x << " x " << tiles_y << ").\n";

    // ── SFML window + image setup ─────────────────────────────────────────────
    sf::RenderWindow window(
        sf::VideoMode(image_w, image_h),
        "Ray Tracer  —  0 / " + std::to_string(total_tiles) + " tiles complete");
    window.setFramerateLimit(60);

    sf::Image full_image;
    full_image.create(image_w, image_h, sf::Color(18, 18, 18));

    sf::Texture texture;
    texture.create(image_w, image_h);
    texture.update(full_image);

    sf::Sprite sprite(texture);

    std::vector<uint8_t> recv_buf(UDP_RECV_BUF);

    int  tiles_done   = 0;
    auto render_start = Clock::now();

    // ── Main event / dispatch / receive loop ──────────────────────────────────
    while (tiles_done < total_tiles) {

        sf::Event ev;
        while (window.pollEvent(ev))
            if (ev.type == sf::Event::Closed) { window.close(); goto shutdown; }

        // ── Dispatch pending tiles to idle workers ────────────────────────────
        for (auto& w : workers) {
            if (!w.idle)
                continue;

            while (!pending.empty() && tiles[pending.front()].done)
                pending.pop();

            if (pending.empty())
                break;

            uint32_t tid = pending.front();
            pending.pop();

            w.idle = false;
            w.current_tid = tid;
            w.dispatch_time = Clock::now();
            tiles[tid].in_flight = true;

            socket.send(&tiles[tid].order, sizeof(PktWorkOrder), w.ip, w.port);
        }

        // ── Timeout check: re-queue stalled tiles ─────────────────────────────
        for (auto& w : workers) {
            if (w.idle)
                continue;

            if (msElapsed(w.dispatch_time) > TILE_TIMEOUT_MS) {
                uint32_t tid = w.current_tid;
                if (!tiles[tid].done) {
                    std::cout << "[coord] Timeout tile " << tid << " -- re-queuing\n";
                    tiles[tid].in_flight = false;
                    pending.push(tid);
                }
                w.idle = true;
            }
        }

        // ── Receive PktTileResult and assemble image ──────────────────────────
        while (true) {
            std::size_t received = 0;
            sf::IpAddress sender;
            unsigned short sport = 0;

            sf::Socket::Status status =
                socket.receive(recv_buf.data(), recv_buf.size(), received, sender, sport);

            if (status != sf::Socket::Done)
                break;

            if (received == 0)
                continue;

            // Late registration
            if (recv_buf[0] == PKT_REGISTER && received >= sizeof(PktRegister)) {
                PktRegister reg;
                std::memcpy(&reg, recv_buf.data(), sizeof(reg));

                bool known = false;
                for (const auto& w : workers) {
                    if (w.ip == sender && w.port == reg.worker_port) {
                        known = true;
                        break;
                    }
                }

                if (!known) {
                    WorkerInfo wi;
                    wi.ip = sender;
                    wi.port = reg.worker_port;
                    workers.push_back(wi);

                    PktRegisterAck ack;
                    ack.scene = scene;
                    socket.send(&ack, sizeof(ack), sender, reg.worker_port);

                    std::cout << "[coord] Late worker: " << sender << ":" << reg.worker_port << "\n";
                }
                continue;
            }

            if (recv_buf[0] != PKT_TILE_RESULT || received < sizeof(PktTileResult))
                continue;

            PktTileResult hdr;
            std::memcpy(&hdr, recv_buf.data(), sizeof(hdr));

            if (hdr.tile_id >= static_cast<uint32_t>(total_tiles))
                continue;
            if (tiles[hdr.tile_id].done)
                continue;

            const std::size_t pixel_bytes =
                static_cast<std::size_t>(hdr.tile_w) * hdr.tile_h * 4;
            if (received < sizeof(PktTileResult) + pixel_bytes)
                continue;

            TileInfo& ti = tiles[hdr.tile_id];
            const uint8_t* pixels = recv_buf.data() + sizeof(PktTileResult);

            for (uint16_t py = 0; py < hdr.tile_h; ++py) {
                for (uint16_t px = 0; px < hdr.tile_w; ++px) {
                    const std::size_t i = (static_cast<std::size_t>(py) * hdr.tile_w + px) * 4;
                    full_image.setPixel(
                        ti.order.x_offset + px,
                        ti.order.y_offset + py,
                        sf::Color(pixels[i], pixels[i + 1], pixels[i + 2], pixels[i + 3])
                    );
                }
            }

            ti.done = true;
            ti.in_flight = false;
            ++tiles_done;

            for (auto& w : workers) {
                if (w.ip == sender && w.port == sport) {
                    w.idle = true;
                    break;
                }
            }

            texture.update(full_image);
            window.setTitle(
                "Ray Tracer  —  " + std::to_string(tiles_done) +
                " / " + std::to_string(total_tiles) + " tiles complete"
            );
        }

        window.clear(sf::Color(18, 18, 18));
        window.draw(sprite);
        window.display();
    }

    {
        long long ms = msElapsed(render_start);
        std::cout << "[coord] Render complete in "
                  << ms / 1000 << "." << (ms % 1000) / 10 << " s.\n";
    }

shutdown:
    // ── Broadcast PktDone to all workers ─────────────────────────────────────
    PktDone done_pkt;
    for (auto& w : workers)
        socket.send(&done_pkt, sizeof(done_pkt), w.ip, w.port);

    std::cout << "[coord] PKT_DONE broadcast. Close the window to exit.\n";

    while (window.isOpen()) {
        sf::Event ev;
        while (window.pollEvent(ev))
            if (ev.type == sf::Event::Closed) window.close();
        window.clear(sf::Color(18, 18, 18));
        window.draw(sprite);
        window.display();
    }

    return 0;
}
