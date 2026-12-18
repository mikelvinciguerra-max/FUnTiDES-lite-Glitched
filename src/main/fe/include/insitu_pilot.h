#pragma once

/**
 * @file insitu_pilot.h
 * @brief Outputs driven by the simulation itself (TP3, part 3).
 *
 * Every --pilot-interval iterations the field is summarized on the device
 * (max |p| and energy sum p^2). The threshold is relative to the running
 * max |p| seen so far: thr = --pilot-threshold * max_t' max|p(t')|.
 *
 *   --pilot-roi      region of interest: only the nodes with |p| > thr are
 *                    written, with their indices (roi_<it:05d>.bin)
 *   --pilot-events   a full snapshot (event_<it:05d>.bin) when the wave
 *                    reaches a receiver, or when max |p| changes by more than
 *                    a factor --pilot-jump since the last event snapshot
 *   --pilot-stop     energy   : stop once the energy has dropped below
 *                               --pilot-stop-rel x its peak
 *                    receivers: stop --pilot-stop-delay iterations after the
 *                               wave has reached every receiver
 *
 * roi_<it:05d>.bin : int64 count, int32 indices[count], float32 values[count]
 *   An index costs 4 bytes more than the value it locates: once more than half
 *   of the nodes are active the sparse form is larger than the field, so the
 *   step is written dense instead: count = -1, then float32 values[n_nodes].
 * Receiver arrival uses its own threshold (--pilot-arrival, relative to the
 * running max |p| too), higher than the ROI one: right after the source starts
 * max |p| is tiny and a low threshold would fire on numerical noise.
 * Reader: analysis/pilot_analysis.py.
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <data_type.h>

#include "insitu_compress.h"

#ifdef USE_KOKKOS
#include <Kokkos_Core.hpp>
#endif
#ifndef KOKKOS_INLINE_FUNCTION
#define KOKKOS_INLINE_FUNCTION inline
#endif

namespace pilot
{

struct Options
{
  bool roi = false;
  bool events = false;
  std::string stop = "none";  // none | energy | receivers
  float threshold = 1e-3f;    // ROI, relative to the running max |p|
  float arrival = 1e-2f;      // receiver arrival, relative to the running max |p|
  float jump = 2.0f;          // max |p| change that triggers an event
  float stop_rel = 1e-3f;     // energy stop: E < stop_rel * E_peak
  int stop_delay = 0;         // receivers stop: iterations after the last arrival
  int interval = 10;
  std::string folder = "pilot";
};

struct Summary
{
  float max_abs;
  double energy;
};

class PilotOutputs
{
 public:
  PilotOutputs(const Options& opt, int nbNodes, int nRcv, double dt)
      : o_(opt), n_(static_cast<size_t>(nbNodes)), arrival_(nRcv, -1), dt_(dt)
  {
    if (o_.stop != "none" && o_.stop != "energy" && o_.stop != "receivers")
      throw std::runtime_error("--pilot-stop must be none, energy or receivers");
    if (o_.stop == "receivers" && nRcv == 0)
      throw std::runtime_error("--pilot-stop receivers needs receivers");
    std::filesystem::create_directories(o_.folder);
    if (o_.roi)
    {
#ifdef USE_KOKKOS
      dev_idx_ = Kokkos::View<int*>("pilot_idx", n_);
      dev_val_ = Kokkos::View<float*>("pilot_val", n_);
#endif
      host_idx_.resize(n_);
      host_val_.resize(n_);
    }
    steps_.open(o_.folder + "/pilot_steps.csv");
    steps_ << "iteration,time_s,max_abs,energy,threshold,active_nodes,roi_bytes,"
              "full_bytes,t_reduce_s,t_select_s,t_copy_s,t_write_s\n";
    events_.open(o_.folder + "/pilot_events.csv");
    events_ << "iteration,time_s,kind,detail\n";
  }

  int interval() const { return o_.interval; }

  // Called after every iteration. Returns true when the simulation should stop.
  bool step(const arrayReal& pn, int col, int it, const arrayReal& rcv)
  {
    const bool pilotStep = it % o_.interval == 0;
    std::vector<std::string> events;

    // receivers: their values are already on the host, so check every step
    if (o_.events || o_.stop == "receivers")
      for (size_t r = 0; r < arrival_.size(); r++)
        if (arrival_[r] < 0 && running_max_ > 0 &&
            std::fabs(rcv(r, it)) > o_.arrival * running_max_)
        {
          arrival_[r] = it;
          last_arrival_ = it;
          events.push_back("arrival,receiver " + std::to_string(r));
        }

    if (!pilotStep && events.empty()) return false;

    const auto t0 = clock::now();
    const Summary s = summarize(pn, col);
    const double tReduce = sec(t0);
    t_reduce_s_ += tReduce;
    running_max_ = std::max(running_max_, s.max_abs);
    const float thr = o_.threshold * running_max_;

    if (pilotStep)
    {
      steps_count_++;
      size_t active = 0;
      double tSelect = 0, tCopy = 0, tWrite = 0;
      unsigned long long roiBytes = 0;
      if (o_.roi)
      {
        active = writeRoi(pn, col, it, thr, tSelect, tCopy, tWrite, roiBytes);
        roi_bytes_ += roiBytes;
        full_bytes_ += n_ * sizeof(float);
      }
      steps_ << it << "," << it * dt_ << "," << std::setprecision(9) << s.max_abs << ","
             << s.energy << "," << thr << "," << active << "," << roiBytes << ","
             << n_ * sizeof(float) << "," << tReduce << "," << tSelect << "," << tCopy
             << "," << tWrite << "\n";

      if (o_.events && last_event_max_ > 0 &&
          (s.max_abs > o_.jump * last_event_max_ || s.max_abs * o_.jump < last_event_max_))
        events.push_back("max_jump,max|p| " + std::to_string(last_event_max_) + " -> " +
                         std::to_string(s.max_abs));
      if (o_.events && last_event_max_ == 0 && s.max_abs > 0) last_event_max_ = s.max_abs;

      if (s.energy > peak_energy_) peak_energy_ = s.energy, peak_it_ = it;
    }

    if (o_.events && !events.empty())
    {
      writeFull(pn, col, it);
      last_event_max_ = s.max_abs;
      for (const auto& e : events) events_ << it << "," << it * dt_ << "," << e << "\n";
      events_count_ += events.size();
    }

    if (o_.stop == "energy" && pilotStep && it > peak_it_ && peak_energy_ > 0 &&
        s.energy < o_.stop_rel * peak_energy_)
      return stopAt(it, "energy below " + std::to_string(o_.stop_rel) + " x peak");
    if (o_.stop == "receivers" && last_arrival_ >= 0 &&
        std::all_of(arrival_.begin(), arrival_.end(), [](int a) { return a >= 0; }) &&
        it >= last_arrival_ + o_.stop_delay)
      return stopAt(it, "wave reached every receiver");
    return false;
  }

  void finish(int lastIteration)
  {
    steps_.close();
    events_.close();
    std::ofstream f(o_.folder + "/pilot_meta.json");
    f << "{\n"
      << "  \"n_nodes\": " << n_ << ",\n"
      << "  \"interval\": " << o_.interval << ",\n"
      << "  \"dt\": " << dt_ << ",\n"
      << "  \"threshold\": " << o_.threshold << ",\n"
      << "  \"roi\": " << (o_.roi ? "true" : "false") << ",\n"
      << "  \"events\": " << (o_.events ? "true" : "false") << ",\n"
      << "  \"jump\": " << o_.jump << ",\n"
      << "  \"stop\": \"" << o_.stop << "\",\n"
      << "  \"stop_iteration\": " << stop_it_ << ",\n"
      << "  \"last_iteration\": " << lastIteration << ",\n"
      << "  \"arrivals\": [";
    for (size_t r = 0; r < arrival_.size(); r++) f << (r ? ", " : "") << arrival_[r];
    f << "],\n"
      << "  \"roi_bytes\": " << roi_bytes_ << ",\n"
      << "  \"full_bytes\": " << full_bytes_ << ",\n"
      << "  \"event_snapshots\": " << event_files_ << ",\n"
      << "  \"dense_steps\": " << dense_steps_ << ",\n"
      << "  \"arrival_threshold\": " << o_.arrival << ",\n"
      << "  \"roi_format\": \"int64 count, int32 indices[count], float32 values[count]; "
         "count = -1: float32 values[n_nodes]\"\n"
      << "}\n";
    std::cout << "---- Pilot outputs  : " << steps_count_ << " steps, ROI " << roi_bytes_
              << " / " << full_bytes_ << " bytes, " << event_files_ << " event snapshots"
              << (stop_it_ >= 0 ? ", stopped at iteration " + std::to_string(stop_it_) : "")
              << " -> " << o_.folder << std::endl;
  }

  // Totals, read by SEMproxy::writeMetrics()
  int steps_count_ = 0, event_files_ = 0, stop_it_ = -1, dense_steps_ = 0;
  size_t events_count_ = 0;
  unsigned long long roi_bytes_ = 0, full_bytes_ = 0, event_bytes_ = 0;
  double t_reduce_s_ = 0, t_select_s_ = 0, t_copy_s_ = 0, t_write_s_ = 0;

 private:
  using clock = std::chrono::steady_clock;
  static double sec(clock::time_point t0)
  {
    return std::chrono::duration<double>(clock::now() - t0).count();
  }

  Options o_;
  size_t n_;
  std::vector<int> arrival_;
  double dt_;
  float running_max_ = 0, last_event_max_ = 0;
  double peak_energy_ = 0;
  int peak_it_ = -1, last_arrival_ = -1;
  std::vector<int32_t> host_idx_;
  std::vector<float> host_val_;
  std::vector<float> full_;
  std::ofstream steps_, events_;
#ifdef USE_KOKKOS
  Kokkos::View<int*> dev_idx_;
  Kokkos::View<float*> dev_val_;
#endif

  struct SummaryReducer
  {
    using value_type = Summary;
    arrayReal field;
    int col;
    KOKKOS_INLINE_FUNCTION void operator()(const int i, Summary& s) const
    {
      const float v = field(i, col);
      const float a = v < 0 ? -v : v;
      if (a > s.max_abs) s.max_abs = a;
      s.energy += static_cast<double>(v) * v;
    }
    KOKKOS_INLINE_FUNCTION void join(Summary& a, const Summary& b) const
    {
      if (b.max_abs > a.max_abs) a.max_abs = b.max_abs;
      a.energy += b.energy;
    }
    KOKKOS_INLINE_FUNCTION void init(Summary& s) const
    {
      s.max_abs = 0.0f;
      s.energy = 0.0;
    }
  };

  Summary summarize(const arrayReal& pn, int col) const
  {
    Summary s{0.0f, 0.0};
#ifdef USE_KOKKOS
    Kokkos::parallel_reduce("pilot_summary", static_cast<int>(n_), SummaryReducer{pn, col}, s);
#else
    for (size_t i = 0; i < n_; i++)
    {
      const float v = pn(i, col);
      s.max_abs = std::max(s.max_abs, std::fabs(v));
      s.energy += static_cast<double>(v) * v;
    }
#endif
    return s;
  }

  // Compacts the nodes with |p| > thr (on the device), copies only them to the
  // host and writes them. Returns their number.
  size_t writeRoi(const arrayReal& pn, int col, int it, float thr, double& tSelect,
                  double& tCopy, double& tWrite, unsigned long long& bytes)
  {
    auto t0 = clock::now();
    size_t count = 0;
#ifdef USE_KOKKOS
    {
      const auto field = pn;
      const auto idx = dev_idx_;
      const auto val = dev_val_;
      int c = 0;
      Kokkos::parallel_scan(
          "pilot_roi", static_cast<int>(n_),
          KOKKOS_LAMBDA(const int i, int& pos, const bool final) {
            const float v = field(i, col);
            if (v > thr || v < -thr)
            {
              if (final)
              {
                idx(pos) = i;
                val(pos) = v;
              }
              pos++;
            }
          },
          c);
      count = static_cast<size_t>(c);
      tSelect = sec(t0);
      t0 = clock::now();
      const auto range = std::make_pair(size_t(0), count);
      Kokkos::View<int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> hi(
          host_idx_.data(), count);
      Kokkos::View<float*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> hv(
          host_val_.data(), count);
      Kokkos::deep_copy(hi, Kokkos::subview(dev_idx_, range));
      Kokkos::deep_copy(hv, Kokkos::subview(dev_val_, range));
      tCopy = sec(t0);
    }
#else
    for (size_t i = 0; i < n_; i++)
    {
      const float v = pn(i, col);
      if (std::fabs(v) > thr)
      {
        host_idx_[count] = static_cast<int32_t>(i);
        host_val_[count] = v;
        count++;
      }
    }
    tSelect = sec(t0);
#endif
    const bool dense = count * (sizeof(int32_t) + sizeof(float)) >= n_ * sizeof(float);
    if (dense)
    {
#ifdef USE_KOKKOS
      Kokkos::fence();
#endif
      t0 = clock::now();
      full_.resize(n_);
      compress::copyColumnToHost(pn, col, full_.data(), n_);
      tCopy += sec(t0);
      dense_steps_++;
    }
    t0 = clock::now();
    std::ofstream f(name("roi", it), std::ios::binary);
    const int64_t c64 = dense ? -1 : static_cast<int64_t>(count);
    f.write(reinterpret_cast<const char*>(&c64), sizeof c64);
    if (dense)
      f.write(reinterpret_cast<const char*>(full_.data()),
              static_cast<std::streamsize>(n_ * sizeof(float)));
    else
    {
      f.write(reinterpret_cast<const char*>(host_idx_.data()),
              static_cast<std::streamsize>(count * sizeof(int32_t)));
      f.write(reinterpret_cast<const char*>(host_val_.data()),
              static_cast<std::streamsize>(count * sizeof(float)));
    }
    bytes = static_cast<unsigned long long>(f.tellp());
    f.close();
    tWrite = sec(t0);
    t_select_s_ += tSelect;
    t_copy_s_ += tCopy;
    t_write_s_ += tWrite;
    return count;
  }

  void writeFull(const arrayReal& pn, int col, int it)
  {
#ifdef USE_KOKKOS
    Kokkos::fence();
#endif
    auto t0 = clock::now();
    full_.resize(n_);
    compress::copyColumnToHost(pn, col, full_.data(), n_);
    t_copy_s_ += sec(t0);
    t0 = clock::now();
    std::ofstream f(name("event", it), std::ios::binary);
    f.write(reinterpret_cast<const char*>(full_.data()),
            static_cast<std::streamsize>(n_ * sizeof(float)));
    f.close();
    t_write_s_ += sec(t0);
    event_files_++;
    event_bytes_ += n_ * sizeof(float);
  }

  std::string name(const char* kind, int it) const
  {
    std::ostringstream s;
    s << o_.folder << "/" << kind << "_" << std::setfill('0') << std::setw(5) << it << ".bin";
    return s.str();
  }

  bool stopAt(int it, const std::string& why)
  {
    stop_it_ = it;
    events_ << it << "," << it * dt_ << ",stop," << why << "\n";
    std::cout << "---- Pilot stop     : iteration " << it << " (" << why << ")" << std::endl;
    return true;
  }
};

}  // namespace pilot
