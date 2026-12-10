# Hierarchical KV cache offloader

## What it is

A C++ cache spills KV blocks of a fixed size to host RAM and disk. Prefetch restores a block to the hot pool.

## How to run

Use CMake 3.21+ and a C++20 compiler. Build from the repo root and run the CPU demo.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/kv_offloader /tmp
```

## Reference

[Storage, benchmarks, and tests](docs/reference.md)
