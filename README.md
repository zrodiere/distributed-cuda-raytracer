# Distributed CUDA Ray Tracer

A distributed ray tracer built with **CUDA**, **C++17**, and **SFML**, where a
coordinator process distributes rendering work to multiple worker processes
over **UDP sockets**. Each worker renders tiles on the GPU and streams results
back to the coordinator for real-time assembly and display.

![Ray Tracer Screenshot](raytracer.png)

---

## Table of Contents

- [Features](#features)
- [Architecture](#architecture)
- [Dependencies](#dependencies)
- [Build](#build)
- [Run](#run)
- [Tile Size Tuning](#tile-size-tuning)
- [License](#license)

---

## Features

- **CUDA parallel rendering** — one thread per pixel, launched per tile
- **Ray-sphere intersection** — analytic quadratic solution
- **Phong shading** — ambient, diffuse (Lambert), specular (Blinn-Phong)
- **Shadow rays** — hard shadows from multiple point lights
- **Sky gradient** — horizon-to-zenith background color
- **Tile-based work distribution** — coordinator dynamically assigns tiles to workers
- **Fault tolerance** — timed-out tiles are automatically re-queued

---

## Architecture

```
┌─────────────────────────────┐          UDP
│        Coordinator          │◄────────────────┐
│  - Binds port 54000         │                 │
│  - Registers workers        │  PktWorkOrder   │
│  - Dispatches tiles ───────►├─────────────────►
│  - Assembles image          │◄─────────────────
│  - Displays via SFML        │  PktTileResult  │
└─────────────────────────────┘                 │
                                     ┌──────────┴────────────┐
                                     │       Worker(s)        │
                                     │  - CUDA GPU rendering  │
                                     │  - One per GPU node    │
                                     └───────────────────────┘
```

**Packet types** (defined in `packets.h`):

| Packet           | Direction              | Purpose                             |
|------------------|------------------------|-------------------------------------|
| `Register`       | Worker → Coordinator   | Announce presence + listening port  |
| `RegisterAck`    | Coordinator → Worker   | Confirm + deliver `SceneDesc`       |
| `WorkOrder`      | Coordinator → Worker   | Assign one tile (offset + size)     |
| `TileResult`     | Worker → Coordinator   | Return RGBA pixel data for a tile   |
| `Done`           | Coordinator → Workers  | Signal rendering complete           |

---

## Dependencies

- **CUDA Toolkit** ≥ 11 (tested on compute capability 8.0 / A100, H100)
- **SFML** 2.5+ — used for networking (`UdpSocket`) and display (`RenderWindow`)
- **CMake** ≥ 3.18
- A C++17 compiler

Install SFML on Ubuntu/Debian:

```bash
sudo apt install libsfml-dev
```

On Fedora/RHEL:

```bash
sudo dnf install SFML-devel
```

On macOS via Homebrew:

```bash
brew install sfml
```

---

## Build

```bash
git clone https://github.com/your-username/distributed-cuda-raytracer
cd distributed-cuda-raytracer
cmake -S . -B build
cmake --build build -j$(nproc)
```

> **Note:** The default CUDA architecture target is `80` (A100/H100). Adjust
> `CMAKE_CUDA_ARCHITECTURES` in `CMakeLists.txt` to match your GPU — e.g. `75`
> for Turing (RTX 20xx), `86` for Ampere (RTX 30xx), `89` for Ada (RTX 40xx).

---

## Run

**Terminal 1 — start the coordinator:**

```bash
./build/coordinator <width> <height> <tile_size> [port]
# e.g.
./build/coordinator 1600 1200 64
```

**Terminal 2 (one or more) — start a worker:**

```bash
./build/worker <coordinator_ip> <coordinator_port>
# e.g.
./build/worker 127.0.0.1 54000
```

The coordinator waits **15 seconds** for workers to register before beginning
dispatch. Workers may be launched on any machine reachable over UDP. The
coordinator window updates in real-time as tiles arrive.

---

## Tile Size Tuning

| Tile size | Effect |
|-----------|--------|
| Small (e.g. 16×16) | Better load balancing; higher UDP packet overhead |
| Large (e.g. 128×128) | Fewer packets; poor load balance with many workers |
| 64×64 | Good default for most configurations |

Very large tiles may exceed the maximum UDP payload size (~65 KB) for
high-resolution renders — keep `tile_w × tile_h × 4 < 65507`.

---

## License

MIT — see [LICENSE](LICENSE).

Author: Zach Rodiere
