#pragma once

/**
 * @file insitu_compress.h
 * @brief In-situ lossy compression of the pressure snapshots (TP3, part 2).
 *
 * pnGlobal is float32 (arrayReal = View<float**>): 4 bytes per node.
 * Every --compress-interval iterations the field is copied to the host and
 * quantized there:
 *   f16 : float32 -> IEEE 754 half precision (2 bytes per node)
 *   q8  : q = round((x - lo) / (hi - lo) * 255)    (1 byte per node)
 *   q16 : q = round((x - lo) / (hi - lo) * 65535)  (2 bytes per node)
 * and x' = lo + q * (hi - lo) / (2^bits - 1) to reconstruct.
 * Bounds [lo, hi] (--compress-bounds):
 *   snapshot : min / max of the snapshot itself
 *   global   : running min / max over all the snapshots seen so far
 *
 * Output, in --compress-folder:
 *   snapshot_<it:05d>.<f16|q8|q16>  raw bytes, little-endian, node order
 *   compress_snapshots.csv          one line per snapshot (bounds, size, times)
 *   compress_meta.json              mode, bits, bounds mode
 * Python reader / inverse: analysis/compress_io.py.
 *
 * Lossless pass (--compress-rle): Run-Length Encoding of the codes. Each run of
 * equal codes becomes (code, length): code on 1 byte (q8) or 2 bytes (f16,
 * q16), length on 2 bytes (uint16, runs longer than 65535 are split). File
 * snapshot_<it:05d>.<mode>.rle. RLE only pays off where equal codes follow each
 * other: in the regions the wave has not reached yet.
 *
 * Combination (--compress-delta time, with --compress-rle): each node stores
 * the difference of its code with the previous snapshot instead of the code.
 * Where nothing moves the difference is 0, which makes longer runs. It needs
 * the same bounds for every snapshot: --compress-bounds global
 * --compress-range R gives the fixed bounds [-R, R] (max|p| of a pilot run).
 * Differences are signed: int16 for q8, int32 for q16 in the RLE stream; the
 * first snapshot is stored against a zero "previous" snapshot.
 */

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <data_type.h>

#ifdef USE_KOKKOS
#include <Kokkos_Core.hpp>
#endif

namespace compress
{

// Copies column col of a (nodes x k) field to dst[0..n) on the host in one
// Kokkos::deep_copy, like saveSnapshot. Reading the field node by node from
// the host instead goes through UVM one page fault at a time: ~20x slower.
template <class Field, class T>
inline void copyColumnToHost(const Field& field, int col, T* dst, size_t n)
{
#ifdef USE_KOKKOS
  Kokkos::fence();
  Kokkos::View<T*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> host(dst, n);
  Kokkos::deep_copy(host, Kokkos::subview(field, Kokkos::ALL, col));
#else
  for (size_t i = 0; i < n; i++) dst[i] = field(i, col);
#endif
}

// float32 -> binary16, round to nearest, ties to even.
// float32  = 1 sign | 8 exponent (bias 127) | 23 mantissa bits
// binary16 = 1 sign | 5 exponent (bias 15)  | 10 mantissa bits
inline uint16_t floatToHalf(float f)
{
  uint32_t x;
  std::memcpy(&x, &f, sizeof x);
  const uint32_t sign = (x >> 16) & 0x8000u;
  const uint32_t a = x & 0x7fffffffu;  // |f|

  if (a >= 0x7f800000u)  // inf or nan
    return static_cast<uint16_t>(sign | 0x7c00u | (a > 0x7f800000u ? 0x200u : 0u));
  if (a >= 0x477ff000u)  // >= 65520: above the largest half (65504): inf
    return static_cast<uint16_t>(sign | 0x7c00u);
  if (a < 0x38800000u)   // < 2^-14: subnormal half (step 2^-24) or zero
  {
    if (a < 0x33000000u) return static_cast<uint16_t>(sign);  // < 2^-25 -> 0
    const uint32_t e = a >> 23;                      // exponent, 102..112
    const uint32_t m = (a & 0x7fffffu) | 0x800000u;  // mantissa + hidden 1
    const uint32_t shift = 126u - e;                 // |f| / 2^-24 = m >> shift
    uint32_t q = m >> shift;
    const uint32_t rem = m & ((1u << shift) - 1u);
    const uint32_t halfway = 1u << (shift - 1u);
    if (rem > halfway || (rem == halfway && (q & 1u))) q++;
    return static_cast<uint16_t>(sign | q);
  }
  // normal number: change the exponent bias (127 - 15 = 112), keep 10 bits
  uint32_t h = (a - 0x38000000u) >> 13;
  const uint32_t rem = a & 0x1fffu;  // the 13 dropped mantissa bits
  if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) h++;
  return static_cast<uint16_t>(sign | h);
}

// binary16 -> float32 (exact: every half is a float)
inline float halfToFloat(uint16_t h)
{
  const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
  const uint32_t e = (h >> 10) & 0x1fu;
  const uint32_t m = h & 0x3ffu;
  if (e == 0)  // zero or subnormal: m * 2^-24
    return (sign ? -1.0f : 1.0f) * static_cast<float>(m) * 5.9604644775390625e-08f;
  const uint32_t x = sign | (e == 31 ? 0x7f800000u : (e + 112u) << 23) | (m << 13);
  float f;
  std::memcpy(&f, &x, sizeof f);
  return f;
}

enum class Mode { None, F16, Q8, Q16 };

inline Mode parseMode(const std::string& s)
{
  if (s == "none") return Mode::None;
  if (s == "f16") return Mode::F16;
  if (s == "q8") return Mode::Q8;
  if (s == "q16") return Mode::Q16;
  throw std::runtime_error("--compress must be none, f16, q8 or q16");
}

inline const char* modeName(Mode m)
{
  return m == Mode::F16 ? "f16" : m == Mode::Q8 ? "q8" : m == Mode::Q16 ? "q16" : "none";
}

inline int modeBits(Mode m) { return m == Mode::Q8 ? 8 : m == Mode::None ? 32 : 16; }

struct Bounds
{
  float lo = 0.0f;
  float hi = 0.0f;
};

struct Options
{
  std::string mode = "none";
  std::string bounds = "snapshot";  // snapshot | global
  std::string folder = "compressed";
  int interval = 10;
  bool rle = false;  // --compress-rle
  float range = 0.0f;  // --compress-range: fixed global bounds [-R, R]
  bool delta = false;  // --compress-delta time
};

class SnapshotCompressor
{
 public:
  SnapshotCompressor(const Options& opt, int nbNodes, double dt)
      : mode_(parseMode(opt.mode)),
        global_(opt.bounds == "global"),
        folder_(opt.folder),
        interval_(opt.interval),
        n_(static_cast<size_t>(nbNodes)),
        dt_(dt),
        rle_(opt.rle),
        range_(opt.range),
        delta_(opt.delta)
  {
    if (delta_ && (!rle_ || mode_ == Mode::F16 || !global_ || range_ <= 0.0f))
      throw std::runtime_error("--compress-delta time needs q8 or q16, --compress-rle, "
                               "--compress-bounds global and --compress-range R");
    if (opt.bounds != "snapshot" && opt.bounds != "global")
      throw std::runtime_error("--compress-bounds must be snapshot or global");
    std::filesystem::create_directories(folder_);
    field_.resize(n_);
    bytes_.resize(n_ * modeBits(mode_) / 8);
    csv_.open(folder_ + "/compress_snapshots.csv");
    if (!csv_) throw std::runtime_error("Cannot write " + folder_ + "/compress_snapshots.csv");
    csv_ << "iteration,time_s,min,max,lo,hi,stored_bytes,t_copy_s,t_quant_s,t_write_s";
    if (rle_) csv_ << ",packed_bytes,runs,t_rle_s";
    csv_ << "\n";
  }

  int interval() const { return interval_; }

  // Compress column `col` of the pressure field (one snapshot)
  void step(const arrayReal& pn, int col, int iteration)
  {
    using clock = std::chrono::steady_clock;
    const auto sec = [](clock::time_point t0) {
      return std::chrono::duration<double>(clock::now() - t0).count();
    };

    // 1. copy the float32 field to the host (wait for the kernels first)
#ifdef USE_KOKKOS
    Kokkos::fence();
#endif
    auto t0 = clock::now();
    copyColumnToHost(pn, col, field_.data(), n_);
    const double tCopy = sec(t0);

    // 2. bounds, then quantization into bytes_
    t0 = clock::now();
    const auto mm = std::minmax_element(field_.begin(), field_.end());
    const Bounds snap{*mm.first, *mm.second};
    Bounds b = snap;
    if (global_ && range_ > 0.0f)  // fixed bounds (pilot run)
      b = Bounds{-range_, range_};
    else if (global_)  // running bounds: they only grow
    {
      if (files_ == 0) running_ = snap;
      running_.lo = std::min(running_.lo, snap.lo);
      running_.hi = std::max(running_.hi, snap.hi);
      b = running_;
    }
    encode(b);
    const double tQuant = sec(t0);

    // 3. optional lossless pass: RLE of the codes
    const std::vector<uint8_t>* out = &bytes_;
    size_t runs = 0;
    double tRle = 0;
    if (rle_)
    {
      t0 = clock::now();
      runs = rleEncode();
      tRle = sec(t0);
      out = &rle_bytes_;
    }

    // 4. write the file
    t0 = clock::now();
    std::ostringstream name;
    name << folder_ << "/snapshot_" << std::setfill('0') << std::setw(5) << iteration
         << "." << modeName(mode_) << (rle_ ? ".rle" : "");
    std::ofstream f(name.str(), std::ios::binary);
    if (!f) throw std::runtime_error("Cannot write " + name.str());
    f.write(reinterpret_cast<const char*>(out->data()),
            static_cast<std::streamsize>(out->size()));
    f.close();
    const double tWrite = sec(t0);

    files_++;
    raw_bytes_ += n_ * sizeof(float);
    stored_bytes_ += out->size();
    t_rle_s_ += tRle;
    t_copy_s_ += tCopy;
    t_quant_s_ += tQuant;
    t_write_s_ += tWrite;
    csv_ << iteration << "," << iteration * dt_ << "," << std::setprecision(9) << snap.lo
         << "," << snap.hi << "," << b.lo << "," << b.hi << "," << out->size() << ","
         << tCopy << "," << tQuant << "," << tWrite;
    if (rle_) csv_ << "," << bytes_.size() << "," << runs << "," << tRle;
    csv_ << "\n";
  }

  // Writes compress_meta.json and prints a summary
  void finish()
  {
    csv_.close();
    std::ofstream f(folder_ + "/compress_meta.json");
    f << "{\n"
      << "  \"mode\": \"" << modeName(mode_) << "\",\n"
      << "  \"bits\": " << modeBits(mode_) << ",\n"
      << "  \"bounds\": \"" << (global_ ? "global" : "snapshot") << "\",\n"
      << "  \"n_nodes\": " << n_ << ",\n"
      << "  \"interval\": " << interval_ << ",\n"
      << "  \"dt\": " << dt_ << ",\n"
      << "  \"files\": " << files_ << ",\n"
      << "  \"rle\": " << (rle_ ? "true" : "false") << ",\n"
      << "  \"range\": " << range_ << ",\n"
      << "  \"delta\": \"" << (delta_ ? "time" : "none") << "\",\n"
      << "  \"pattern\": \"snapshot_{:05d}." << modeName(mode_) << (rle_ ? ".rle" : "")
      << "\",\n"
      << "  \"quantization\": \"q = round((x - lo) / (hi - lo) * (2^bits - 1)); "
         "lo, hi per snapshot in compress_snapshots.csv\"\n"
      << "}\n";
    std::cout << "---- Compression    : " << files_ << " snapshots " << modeName(mode_)
              << ", " << raw_bytes_ << " -> " << stored_bytes_ << " bytes (ratio "
              << ratio() << ") -> " << folder_ << std::endl;
  }

  double ratio() const
  {
    return stored_bytes_ > 0 ? static_cast<double>(raw_bytes_) / stored_bytes_ : 0.0;
  }

  // Totals, read by SEMproxy::writeMetrics()
  Mode mode_;
  int files_ = 0;
  unsigned long long raw_bytes_ = 0, stored_bytes_ = 0;
  double t_copy_s_ = 0, t_quant_s_ = 0, t_write_s_ = 0, t_rle_s_ = 0;

 private:
  bool global_;
  std::string folder_;
  int interval_;
  size_t n_;
  double dt_;
  Bounds running_;
  std::vector<float> field_;    // the snapshot, on the host
  std::vector<uint8_t> bytes_;  // its encoded bytes
  bool rle_;
  float range_;
  bool delta_;
  std::vector<uint8_t> rle_bytes_;  // bytes_ after the RLE
  std::vector<int32_t> values_;     // what the RLE reads: codes or differences
  std::vector<int32_t> prev_;       // codes of the previous snapshot (delta)
  std::ofstream csv_;

  // Code of node i in bytes_: 1 byte (q8) or 2 bytes little-endian
  uint32_t code(size_t i) const
  {
    if (mode_ == Mode::Q8) return bytes_[i];
    return static_cast<uint32_t>(bytes_[2 * i] | (bytes_[2 * i + 1] << 8));
  }

  // bytes_ -> rle_bytes_ as (value, length) runs. Returns the number of runs.
  // value = the code, or with --compress-delta the difference with the
  // previous snapshot (signed: 2 bytes for q8, 4 bytes for q16)
  size_t rleEncode()
  {
    values_.resize(n_);
    for (size_t i = 0; i < n_; i++) values_[i] = static_cast<int32_t>(code(i));
    int width = mode_ == Mode::Q8 ? 1 : 2;
    if (delta_)
    {
      if (prev_.empty()) prev_.assign(n_, 0);
      for (size_t i = 0; i < n_; i++)
      {
        const int32_t c = values_[i];
        values_[i] = c - prev_[i];
        prev_[i] = c;
      }
      width = mode_ == Mode::Q8 ? 2 : 4;
    }
    rle_bytes_.clear();
    size_t runs = 0;
    for (size_t i = 0; i < n_;)
    {
      const uint32_t c = static_cast<uint32_t>(values_[i]);
      size_t len = 1;
      while (i + len < n_ && len < 65535 && values_[i + len] == values_[i]) len++;
      for (int k = 0; k < width; k++) rle_bytes_.push_back(static_cast<uint8_t>(c >> (8 * k)));
      rle_bytes_.push_back(static_cast<uint8_t>(len & 0xffu));
      rle_bytes_.push_back(static_cast<uint8_t>(len >> 8));
      runs++;
      i += len;
    }
    return runs;
  }

  // field_ -> bytes_ (little-endian)
  void encode(Bounds b)
  {
    if (mode_ == Mode::F16)
    {
      for (size_t i = 0; i < n_; i++)
      {
        const uint16_t h = floatToHalf(field_[i]);
        bytes_[2 * i] = static_cast<uint8_t>(h & 0xffu);
        bytes_[2 * i + 1] = static_cast<uint8_t>(h >> 8);
      }
      return;
    }
    const float qmax = mode_ == Mode::Q8 ? 255.0f : 65535.0f;
    const float scale = b.hi > b.lo ? qmax / (b.hi - b.lo) : 0.0f;
    for (size_t i = 0; i < n_; i++)
    {
      // (x - lo) / (hi - lo) * qmax, kept in [0, qmax], rounded
      const float t = std::min(std::max((field_[i] - b.lo) * scale, 0.0f), qmax);
      const uint32_t q = static_cast<uint32_t>(t + 0.5f);
      if (mode_ == Mode::Q8)
        bytes_[i] = static_cast<uint8_t>(q);
      else
      {
        bytes_[2 * i] = static_cast<uint8_t>(q & 0xffu);
        bytes_[2 * i + 1] = static_cast<uint8_t>(q >> 8);
      }
    }
  }
};

}  // namespace compress
