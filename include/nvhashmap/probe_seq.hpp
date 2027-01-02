/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include "common.hpp"

namespace nvhm {

template <int_t Size>
constexpr std::pair<raw_pos_t, int_t> splice_pos(raw_pos_t pos) noexcept {
  constexpr bitmask_t mask{size_mask_v<Size>};
  return {
    align_pos<~mask>(pos),
    align_pos<mask>(pos)
  };
}

template <typename Self, int_t Alignment, psl_t MaxLength>
class probe_seq : public self_aware<Self> {
 public:
  using base_type = self_aware<Self>;
  using self_type = typename base_type::self_type;

  constexpr static int_t alignment{Alignment};
  constexpr static bitmask_t alignment_mask{size_mask_v<alignment>};

  constexpr static psl_t max_length{MaxLength};
  static_assert(max_length == inf_psl || max_length >= alignment);
  constexpr static bool is_bounded{max_length >= 0};
  constexpr static bool is_unbounded{max_length < 0};

  probe_seq() = delete;
  constexpr probe_seq(raw_pos_t next) : next_{next}, psl_{} {}

  using base_type::self;

  constexpr bool has_next() const noexcept {
    if constexpr (is_bounded) {
      return psl_ < max_length;
    } else {
      return true;
    }
  }

  constexpr raw_pos_t next() const noexcept { return next_; }

  constexpr psl_t psl() const noexcept { return psl_; }

  constexpr self_type& operator+=(int_t n) noexcept {
    NVHM_ASSERT_(n >= 0, "n = ", n);
    psl_ += n;
    NVHM_ASSERT_(psl_ >= 0);
    return *self();
  }

  constexpr friend bool operator==(const probe_seq& lhs, const probe_seq& rhs) noexcept {
    return lhs.next_ == rhs.next_ && lhs.psl_ == rhs.psl_;
  }
  constexpr friend bool operator!=(const probe_seq& lhs, const probe_seq& rhs) noexcept { return !(lhs == rhs); }

  constexpr friend self_type operator+(self_type seq, int_t n) noexcept {
    seq += n;
    return seq;
  }

  constexpr friend void swap(probe_seq& lhs, probe_seq& rhs) noexcept {
    std::swap(lhs.next_, rhs.next_);
    std::swap(lhs.psl_, rhs.psl_);
  }

 protected:
  raw_pos_t next_;
  psl_t psl_;
};

template <int_t Alignment, psl_t MaxLength = inf_psl>
class linear_seq : public probe_seq<linear_seq<Alignment, MaxLength>, Alignment, MaxLength> {
 public:
  using base_type = probe_seq<linear_seq, Alignment, MaxLength>;
  using self_type = typename base_type::self_type;

  using base_type::alignment;
  using base_type::alignment_mask;

  linear_seq() = delete;
  constexpr linear_seq(raw_pos_t next) : base_type(next) {}

  using base_type::self;

  constexpr self_type& operator+=(int_t n) noexcept {
    base_type::operator+=(n);

    const auto [pos, off]{splice_pos<alignment>(next_)};
    next_ = pos + align_pos<alignment_mask>(off + n);
    next_ += align_pos<~alignment_mask>(psl_) - align_pos<~alignment_mask>(psl_ - n);

    return *self();
  }

 protected:
  using base_type::next_;
  using base_type::psl_;
};

template <psl_t MaxLength>
class linear_seq<0, MaxLength> : public probe_seq<linear_seq<0, MaxLength>, 0, MaxLength> {
 public:
  using base_type = probe_seq<linear_seq, 0, MaxLength>;
  using self_type = typename base_type::self_type;

  linear_seq() = delete;
  constexpr linear_seq(raw_pos_t next) : base_type(next) {}

  using base_type::self;

  constexpr self_type& operator+=(int_t n) noexcept {
    base_type::operator+=(n);
    next_ += n;

    return *self();
  }

 protected:
  using base_type::next_;
};

template <int_t Alignment, psl_t MaxLength = inf_psl>
class quadratic_seq : public probe_seq<quadratic_seq<Alignment, MaxLength>, Alignment, MaxLength> {
 public:
  using base_type = probe_seq<quadratic_seq, Alignment, MaxLength>;
  using self_type = typename base_type::self_type;

  using base_type::alignment;
  using base_type::alignment_mask;

  quadratic_seq() = delete;
  constexpr quadratic_seq(raw_pos_t next) : base_type(next) {}

  using base_type::self;

  constexpr self_type& operator+=(int_t n) noexcept {
    base_type::operator+=(n);
    
    const auto [pos, off]{splice_pos<alignment>(next_)};
    next_ = pos + align_pos<alignment_mask>(off + n);
    next_ += align_pos<alignment_mask>(psl_) ? 0 : psl_;

    return *self();
  }

 protected:
  using base_type::next_;
  using base_type::psl_;
};

template <psl_t MaxLength>
class quadratic_seq<0, MaxLength> : public probe_seq<quadratic_seq<0, MaxLength>, 0, MaxLength> {
 public:
  using base_type = probe_seq<quadratic_seq, 0, MaxLength>;
  using self_type = typename base_type::self_type;

  quadratic_seq() = delete;
  constexpr quadratic_seq(raw_pos_t next) : base_type(next) {}

  using base_type::self;

  constexpr self_type& operator+=(int_t n) noexcept {
    base_type::operator+=(n);
    next_ += psl_;

    return *self();
  }

 protected:
  using base_type::next_;
  using base_type::psl_;
};

using default_seq_t = quadratic_seq<cache_line_size, inf_psl>;

}  // namespace nvhm