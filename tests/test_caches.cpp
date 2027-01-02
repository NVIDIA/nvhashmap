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

#include "test_common.hpp"
#include <gtest/gtest.h>
#include <nvhashmap/cache.hpp>
#include <nvhashmap/map.hpp>
#include <algorithm>
#include <cstring>
#include <new>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace nvhm;

using string_t = std::string;

template <typename Key>
Key make_key(int_t i) {
  if constexpr (std::is_same_v<Key, string_t>) {
    return "key " + std::to_string(i);
  } else {
    return static_cast<Key>(i);
  }
}

/**
 * Simple reimplementation of `cache` that we can compare with. Each slot is modelled individually.
 */
template <typename Key, int_t KernelSize>
class cache_model {
 public:
  struct slot {
    bool used{};
    Key key{};
    int_t lru{default_lru};
  };

  cache_model(int_t capacity) : slots_(to_uint(capacity)) {}

  const std::vector<slot>& slots() const { return slots_; }
  int_t capacity() const { return to_int(slots_.size()); }
  int_t size() const {
    return std::count_if(slots_.begin(), slots_.end(), [](const slot& s) { return s.used; });
  }

  int_t bucket_offset(const Key& key) const {
    const bitmask_t bucket_mask{to_uint(capacity() - 1) & ~to_uint(KernelSize - 1)};
    return align_pos(hash_to_pos<KernelSize>(key_to_hash(key)), bucket_mask);
  }

  /**
   * @return Counter of the entry, or -1 if there is no such key.
   */
  int_t find(const Key& key) {
    slot* const bucket{bucket_(key)};
    const int_t idx{index_(bucket, key)};
    return idx < KernelSize ? hit_(bucket, idx) : -1;
  }

  std::pair<int_t, insert_op_t> insert(const Key& key) {
    slot* const bucket{bucket_(key)};
    int_t idx{index_(bucket, key)};
    if (idx < KernelSize) return {hit_(bucket, idx), insert_op_t::found};

    // Use the first free slot, or replace the first entry with the lowest counter.
    insert_op_t op{insert_op_t::insert};
    idx = std::find_if(bucket, bucket + KernelSize, [](const slot& s) { return !s.used; }) - bucket;
    if (idx == KernelSize) {
      op = insert_op_t::replace;
      idx = std::min_element(bucket, bucket + KernelSize, [](const slot& lhs, const slot& rhs) {
        return lhs.lru < rhs.lru;
      }) - bucket;
    }

    // The new entry continues with the counter that is left in the slot.
    bucket[idx].used = true;
    bucket[idx].key = key;
    return {hit_(bucket, idx), op};
  }

  bool erase(const Key& key) {
    slot* const bucket{bucket_(key)};
    const int_t idx{index_(bucket, key)};
    if (idx == KernelSize) return false;

    bucket[idx].used = false;
    return true;
  }

  void grow() {
    const std::vector<slot> old_slots{slots_};
    slots_.assign(old_slots.size() * 2, {});

    // Buckets are filled front to back.
    for (const slot& s : old_slots) {
      if (!s.used) continue;

      slot* const bucket{bucket_(s.key)};
      *std::find_if(bucket, bucket + KernelSize, [](const slot& t) { return !t.used; }) = s;
    }
  }

 private:
  std::vector<slot> slots_;

  slot* bucket_(const Key& key) { return slots_.data() + bucket_offset(key); }

  static int_t index_(const slot* bucket, const Key& key) {
    return std::find_if(bucket, bucket + KernelSize, [&](const slot& s) {
      return s.used && s.key == key;
    }) - bucket;
  }

  static int_t hit_(slot* bucket, int_t idx) {
    if (bucket[idx].lru == max_lru) {
      for (int_t i{}; i < KernelSize; ++i) {
        bucket[i].lru /= 2;
      }
    }
    return ++bucket[idx].lru;
  }
};

/**
 * Compares the order of the entries, the keys, and the counters.
 */
template <typename Cache, typename Model>
void expect_same(const Cache& cache, const Model& model) {
  ASSERT_EQ(cache.capacity(), model.capacity());
  ASSERT_EQ(cache.size(), model.size());

  auto it{model.slots().begin()};
  const auto end{model.slots().end()};
  cache.for_each([&](const auto& pos) {
    it = std::find_if(it, end, [](const auto& s) { return s.used; });
    ASSERT_TRUE(it != end);
    ASSERT_EQ(cache.key_at(pos), it->key);
    ASSERT_EQ(int_t{cache.lru_at(pos)}, it->lru);
    ++it;
  });
}

template <typename Key, typename Kernel>
void test_model() {
  using cache_t = cache_set<Key, flags_t::none, Kernel>;
  using conf_t = typename cache_t::conf_type;
  using model_t = cache_model<Key, Kernel::size>;

  // Keys fit, keys do not fit, and (almost) only new keys.
  for (const int_t key_range : {1, 2, 1000}) {
    std::mt19937_64 gen(1337);

    cache_t cache(conf_t{}.set_capacity(Kernel::size));
    model_t model(cache.capacity());
    const int_t max_capacity{cache.capacity() * 4};

    for (int_t step{}; step < 6000; ++step) {
      SCOPED_TRACE(::testing::Message() << "key_range = " << key_range << ", step = " << step);
      const Key key{make_key<Key>(to_int(gen() % to_uint(cache.capacity() * key_range + 1)))};

      const int_t action{to_int(gen() % 100)};
      if (action < 75) {
        const auto [pos, op]{cache.insert(key)};
        const auto [expected_lru, expected_op]{model.insert(key)};
        ASSERT_EQ(op, expected_op);
        ASSERT_EQ(cache.key_at(pos), key);
        ASSERT_EQ(int_t{cache.lru_at(pos)}, expected_lru);
      } else if (action < 90) {
        const auto pos{cache.find(key)};
        const int_t expected_lru{model.find(key)};
        ASSERT_EQ(pos != npos, expected_lru >= 0);
        if (pos != npos) {
          ASSERT_EQ(int_t{cache.lru_at(pos)}, expected_lru);
        }
      } else {
        ASSERT_EQ(cache.erase(key), model.erase(key));
      }

      if (step % 2000 == 1999 && cache.capacity() < max_capacity) {
        cache.grow();
        model.grow();
        ASSERT_NO_FATAL_FAILURE(expect_same(cache, model));
      }
      if (step % 100 == 0) {
        ASSERT_NO_FATAL_FAILURE(expect_same(cache, model));
      }
    }
    ASSERT_NO_FATAL_FAILURE(expect_same(cache, model));

    EXPECT_EQ(cache.clear(), cache.capacity());
    EXPECT_EQ(cache.size(), 0);
  }
}

template <typename Key, typename Kernel>
void test_evict_old() {
  using cache_t = cache_set<Key, flags_t::none, Kernel>;
  using conf_t = typename cache_t::conf_type;
  using model_t = cache_model<Key, Kernel::size>;

  cache_t cache(conf_t{}.set_capacity(Kernel::size));
  const model_t model(cache.capacity());

  // Use only keys of the first bucket.
  int_t next_key{};
  const auto make_keys{[&]() {
    std::vector<Key> keys;
    while (to_int(keys.size()) < Kernel::size) {
      Key key{make_key<Key>(next_key++)};
      if (model.bucket_offset(key) == 0) {
        keys.push_back(std::move(key));
      }
    }
    return keys;
  }};
  const std::vector<Key> old_keys{make_keys()};
  const std::vector<Key> new_keys{make_keys()};

  for (int_t i{}; i < 3; ++i) {
    for (const Key& key : old_keys) {
      cache.insert(key);
    }
  }

  // The new keys must replace all of the old ones, instead of each other.
  for (const Key& key : new_keys) {
    EXPECT_EQ(cache.insert(key).second, insert_op_t::replace);
  }
  for (const Key& key : old_keys) {
    EXPECT_FALSE(cache.contains(key));
  }
  for (const Key& key : new_keys) {
    EXPECT_TRUE(cache.contains(key));
  }
}

template <typename Key, typename Kernel>
void test_resize() {
  using cache_t = cache<Key, int64_t, flags_t::blobs, Kernel>;
  using conf_t = typename cache_t::conf_type;
  using model_t = cache_model<Key, Kernel::size>;

  constexpr int_t num_buckets{8};
  cache_t cache(conf_t{}.set_capacity(std::max(int_t{64}, num_buckets * Kernel::size)).set_blob(3));
  const int_t capacity{cache.capacity()};

  std::mt19937_64 gen(1337);
  for (int_t i{}; i < capacity * 8; ++i) {
    const int_t value{to_int(gen() % to_uint(capacity * 2))};
    const auto pos{cache.insert(make_key<Key>(value)).first};
    cache.set_value_at(pos, value);
    const char blob[3]{static_cast<char>(value), 'x', static_cast<char>(value >> 8)};
    cache.set_blob_at(pos, blob);
  }

  const auto check_entries{[&]() {
    int_t n{};
    cache.for_each([&](const auto& pos) {
      const int_t value{cache.value_at(pos)};
      const char blob[3]{static_cast<char>(value), 'x', static_cast<char>(value >> 8)};
      EXPECT_EQ(cache.key_at(pos), make_key<Key>(value));
      EXPECT_EQ(std::memcmp(cache.blob_at(pos), blob, 3), 0);
      ++n;
    });
    EXPECT_EQ(n, cache.size());
  }};
  check_entries();

  // No entry must get lost if we grow.
  const int_t size{cache.size()};
  EXPECT_EQ(cache.resize(capacity * 2), capacity * 2);
  EXPECT_EQ(cache.size(), size);
  check_entries();

  // If we shrink, every bucket must retain the entries with the highest counters.
  const int_t new_capacity{capacity / 2};
  const model_t model(new_capacity);
  const auto collect_lrus{[&]() {
    std::vector<std::vector<int_t>> lrus(to_uint(new_capacity / Kernel::size));
    cache.for_each([&](const auto& pos) {
      lrus[to_uint(model.bucket_offset(cache.key_at(pos)) / Kernel::size)].push_back(cache.lru_at(pos));
    });
    for (std::vector<int_t>& l : lrus) {
      std::sort(l.rbegin(), l.rend());
      l.resize(std::min(l.size(), to_uint(Kernel::size)));
    }
    return lrus;
  }};
  const auto expected_lrus{collect_lrus()};
  EXPECT_EQ(cache.resize(new_capacity), new_capacity);
  EXPECT_LE(cache.size(), new_capacity);
  EXPECT_EQ(collect_lrus(), expected_lrus);
  check_entries();
}

template <typename Key, typename Kernel>
void test_duplicates() {
  using cache_t = cache<Key, int_t, flags_t::duplicates, Kernel>;
  using conf_t = typename cache_t::conf_type;

  cache_t cache(conf_t{}.set_capacity(Kernel::size));
  const Key key{make_key<Key>(42)};

  // All copies must be in the same bucket. Hence, there is only room for so many.
  for (int_t i{}; i < Kernel::size + 1; ++i) {
    const auto [pos, op]{cache.insert(key)};
    EXPECT_EQ(op, i < Kernel::size ? insert_op_t::insert : insert_op_t::replace);
    cache.set_value_at(pos, i % Kernel::size);
  }
  EXPECT_EQ(cache.size(), Kernel::size);

  const auto count{[&]() {
    std::vector<bool> seen(to_uint(int_t{Kernel::size}));
    int_t n{};
    auto [pos, seq]{cache.find_first(key)};
    for (; pos != npos && n <= Kernel::size; ++n) {
      EXPECT_EQ(cache.key_at(pos), key);
      EXPECT_FALSE(seen[to_uint(cache.value_at(pos))]);
      seen[to_uint(cache.value_at(pos))] = true;
      std::tie(pos, seq) = cache.find_next(pos, seq, key);
    }
    return n;
  }};
  EXPECT_EQ(count(), Kernel::size);

  // Erase the first two copies one by one, and the remaining ones together.
  auto [success, pos, seq]{cache.erase_first(key)};
  EXPECT_TRUE(success);
  std::tie(success, pos, seq) = cache.erase_next(std::move(pos), seq, key);
  EXPECT_EQ(success, Kernel::size >= 2);

  const int_t num_left{std::max(int_t{Kernel::size} - 2, int_t{})};
  EXPECT_EQ(cache.size(), num_left);
  EXPECT_EQ(count(), num_left);
  EXPECT_EQ(cache.erase_all(key), num_left);
  EXPECT_EQ(cache.size(), 0);
}

/**
 * Key that fails to copy on demand. For example, like a `std::string` if we run out of memory.
 */
struct throwing_key {
  int64_t value{};
  inline static bool fail{};

  throwing_key() = default;
  throwing_key(int64_t v) : value{v} {}
  throwing_key(const throwing_key&) = default;
  throwing_key(throwing_key&&) = default;
  throwing_key& operator=(const throwing_key& other) {
    if (fail) throw std::bad_alloc();
    value = other.value;
    return *this;
  }
  throwing_key& operator=(throwing_key&&) = default;

  friend bool operator==(const throwing_key& lhs, const throwing_key& rhs) { return lhs.value == rhs.value; }
  friend bool operator!=(const throwing_key& lhs, const throwing_key& rhs) { return !(lhs == rhs); }
};

template <>
struct std::hash<throwing_key> {
  std::size_t operator()(const throwing_key& key) const noexcept { return std::hash<int64_t>{}(key.value); }
};

template <typename Container>
void test_throwing_key() {
  using conf_t = typename Container::conf_type;
  constexpr int_t num_keys{100};

  Container container(conf_t{}.set_capacity(1024));
  for (int_t i{}; i < num_keys; ++i) {
    const throwing_key key{i};
    container.insert(key);
  }

  throwing_key::fail = true;
  for (int_t i{}; i < 10; ++i) {
    const throwing_key key{num_keys + i};
    EXPECT_THROW(container.insert(key), std::bad_alloc);
  }
  throwing_key::fail = false;

  // The failed inserts must not leave anything behind.
  int_t n{};
  container.for_each([&](const auto&) { ++n; });
  EXPECT_EQ(n, num_keys);
  EXPECT_EQ(container.size(), num_keys);
  for (int_t i{}; i < num_keys + 10; ++i) {
    EXPECT_EQ(container.contains(throwing_key{i}), i < num_keys);
  }
}

TEST(test_cache, throwing_key) { test_throwing_key<cache_set<throwing_key>>(); }
TEST(test_cache, throwing_key_map) { test_throwing_key<set<throwing_key>>(); }

#define TEST_CACHE_2_(_X_, _Y_) \
  TEST(test_cache_model, _X_##_##_Y_) { test_model<_Y_, _X_>(); }\
  TEST(test_cache_evict_old, _X_##_##_Y_) { test_evict_old<_Y_, _X_>(); }\
  TEST(test_cache_resize, _X_##_##_Y_) { test_resize<_Y_, _X_>(); }\
  TEST(test_cache_duplicates, _X_##_##_Y_) { test_duplicates<_Y_, _X_>(); }

#define TEST_CACHE_(_X_) \
  TEST_CACHE_2_(_X_, int32_t)\
  TEST_CACHE_2_(_X_, int64_t)\
  TEST_CACHE_2_(_X_, string_t)

// clang-format off
NVHM_FOR_EACH_(
  TEST_CACHE_,
  array_kernel1_t,
  array_kernel2_t,
  array_kernel4_t,
  array_kernel8_t,
  array_kernel16_t,
  array_kernel32_t,
  array_kernel64_t,
  array_kernel128_t,
  array_kernel256_t,
  array_kernel512_t
)

NVHM_FOR_EACH_(
  TEST_CACHE_,
  uint_kernel1_t,
  uint_kernel2_t,
  uint_kernel4_t,
  uint_kernel8_t,
  uint_kernel16_t
)

NVHM_FOR_EACH_(
  TEST_CACHE_,
  fast_uint_kernel1_t,
  fast_uint_kernel2_t,
  fast_uint_kernel4_t,
  fast_uint_kernel8_t,
  fast_uint_kernel16_t
)

#if NVHM_WITH_SSE >= 2
NVHM_FOR_EACH_(TEST_CACHE_, sse_kernel_t)
#endif

#if NVHM_WITH_AVX >= 2
NVHM_FOR_EACH_(TEST_CACHE_, avx_kernel_t)
#endif

#if NVHM_WITH_AVX512
NVHM_FOR_EACH_(TEST_CACHE_, avx512_kernel_t)
#endif

#if NVHM_WITH_NEON
NVHM_FOR_EACH_(
  TEST_CACHE_,
  neon_kernel8_t,
  neon_kernel16_t,
  neon_kernel32_t,
  neon_kernel64_t
)
#endif

#if NVHM_WITH_SVE
NVHM_FOR_EACH_(
  TEST_CACHE_
#if NVHM_WITH_SVE_SIZE >= 1
  , sve_kernel1_t
#endif
#if NVHM_WITH_SVE_SIZE >= 2
  , sve_kernel2_t
#endif
#if NVHM_WITH_SVE_SIZE >= 4
  , sve_kernel4_t
#endif
#if NVHM_WITH_SVE_SIZE >= 8
  , sve_kernel8_t
#endif
#if NVHM_WITH_SVE_SIZE >= 16
  , sve_kernel16_t
#endif
#if NVHM_WITH_SVE_SIZE >= 32
  , sve_kernel32_t
#endif
#if NVHM_WITH_SVE_SIZE >= 64
  , sve_kernel64_t
#endif
#if NVHM_WITH_SVE_SIZE >= 128
  , sve_kernel128_t
#endif
#if NVHM_WITH_SVE_SIZE >= 256
  , sve_kernel256_t
#endif
)
#endif
// clang-format on
