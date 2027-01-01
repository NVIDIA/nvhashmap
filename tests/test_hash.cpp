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

#include <nvhashmap/hash.hpp>
#include <gtest/gtest.h>
#include <algorithm>
#include <cstring>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace nvhm;

std::string padded(int_t value, std::size_t size) {
  std::string s{std::to_string(value)};
  return std::string(size - s.size(), '0') + s;
}

/**
 * All keys must have different hashes, and spread about as evenly across buckets as random numbers.
 */
void test_keys(const std::vector<std::string>& keys) {
  constexpr int_t bucket_size{16};
  const int_t num_keys{static_cast<int_t>(keys.size())};
  const int_t capacity{bit_ceil(num_keys)};

  std::set<hash_t> hashes;
  std::vector<int_t> buckets(to_uint(capacity / bucket_size));
  for (const std::string& key : keys) {
    const hash_t hash{key_to_hash(key)};
    EXPECT_TRUE(hashes.insert(hash).second) << "key = " << key;
    ++buckets[(to_uint(hash_to_pos<bucket_size>(hash)) & to_uint(capacity - 1)) / to_uint(bucket_size)];
  }

  int_t num_overflow{};
  for (const int_t n : buckets) {
    num_overflow += std::max(n - bucket_size, {});
  }
  // Random numbers: ~3.1% at 80% load.
  EXPECT_LT(num_overflow * 100, num_keys * 4);
}

// 80% of 2^16.
constexpr static int_t num_keys{52428};

TEST(test_string_hash, reference_values) {
  // Created with the original `wyhash` implementation.
  const std::vector<std::pair<std::string, hash_t>> expected{
    {"", UINT64_C(0x93228a4de0eec5a2)},
    {"a", UINT64_C(0xaced12527fe5bff8)},
    {"abc", UINT64_C(0x989b4a209c1011c9)},
    {"message digest", UINT64_C(0x309ab4c045215e8f)},
    {"abcdefghijklmnopqrstuvwxyz", UINT64_C(0xccaeadc12a061176)},
    {"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789", UINT64_C(0x1fdd130ecb5b4709)}
  };
  for (const auto& [key, hash] : expected) {
    EXPECT_EQ(key_to_hash(key), hash) << "key = " << key;
  }
}

TEST(test_string_hash, counter) {
  for (const std::size_t size : {5, 8, 9, 16, 17, 32, 48, 49, 100}) {
    std::vector<std::string> keys;
    for (int_t i{}; i < num_keys; ++i) {
      keys.push_back(padded(i, size));
    }
    test_keys(keys);
  }
}

TEST(test_string_hash, prefix_and_suffix) {
  std::vector<std::string> prefix, suffix;
  for (int_t i{}; i < num_keys; ++i) {
    prefix.push_back("user_" + std::to_string(i));
    suffix.push_back(padded(i, 8) + "_some_constant_suffix");
  }
  test_keys(prefix);
  test_keys(suffix);
}

TEST(test_string_hash, repeated_blocks) {
  std::vector<std::string> keys;
  for (int_t i{}; i < num_keys; ++i) {
    keys.push_back(padded(i, 8) + padded(i, 8));
  }
  test_keys(keys);
}

TEST(test_string_hash, swapped_blocks) {
  std::vector<std::string> keys;
  for (int_t i{}; i < num_keys / 2; ++i) {
    keys.push_back(padded(i, 8) + padded(i + num_keys, 8));
    keys.push_back(padded(i + num_keys, 8) + padded(i, 8));
  }
  test_keys(keys);
}

TEST(test_string_hash, binary_pairs) {
  // Includes pairs, where all bits are flipped. For example, (0, 0) and (-1, -1).
  std::vector<std::string> keys;
  for (int64_t i{-114}; i < 115; ++i) {
    for (int64_t j{-114}; j < 115; ++j) {
      std::string key(2 * sizeof(int64_t), '\0');
      std::memcpy(key.data(), &i, sizeof(i));
      std::memcpy(key.data() + sizeof(i), &j, sizeof(j));
      keys.push_back(key);
    }
  }
  test_keys(keys);
}

TEST(test_string_hash, sparse_bits) {
  std::set<hash_t> hashes;
  for (std::size_t size{2}; size <= 20; ++size) {
    for (std::size_t i{}; i < size * 8; ++i) {
      for (std::size_t j{}; j < i; ++j) {
        std::string key(size, '\0');
        key[i / 8] = static_cast<char>(key[i / 8] ^ (1 << (i % 8)));
        key[j / 8] = static_cast<char>(key[j / 8] ^ (1 << (j % 8)));
        EXPECT_TRUE(hashes.insert(key_to_hash(key)).second) << "size = " << size << ", i = " << i << ", j = " << j;
      }
    }
  }
}

TEST(test_string_hash, same_character) {
  // Strings that only differ in size, including zero bytes.
  std::set<hash_t> hashes;
  for (const char c : {'\0', 'a', '\xff'}) {
    for (std::size_t size{1}; size <= 200; ++size) {
      EXPECT_TRUE(hashes.insert(key_to_hash(std::string(size, c))).second) << "c = " << static_cast<int>(c) << ", size = " << size;
    }
  }
  EXPECT_TRUE(hashes.insert(key_to_hash(std::string{})).second);
}

TEST(test_string_hash, short_strings) {
  // Includes all characters >= 0x80, which are negative on platforms where `char` is signed (e.g., x86).
  std::set<hash_t> hashes;
  for (int_t i{}; i < 256; ++i) {
    std::string key(1, static_cast<char>(i));
    EXPECT_TRUE(hashes.insert(key_to_hash(key)).second) << "i = " << i;
    for (int_t j{}; j < 256; ++j) {
      key = {static_cast<char>(i), static_cast<char>(j)};
      EXPECT_TRUE(hashes.insert(key_to_hash(key)).second) << "i = " << i << ", j = " << j;
      key = {static_cast<char>(i), static_cast<char>(j), static_cast<char>(i ^ 0xff)};
      EXPECT_TRUE(hashes.insert(key_to_hash(key)).second) << "i = " << i << ", j = " << j;
    }
  }
}

TEST(test_string_hash, string_view) {
  for (std::size_t size{}; size <= 100; ++size) {
    const std::string key(size, '\xe4');
    EXPECT_EQ(key_to_hash(std::string_view{key}), key_to_hash(key)) << "size = " << size;
  }
}

TEST(test_string_hash, every_character_matters) {
  for (std::size_t size{1}; size <= 100; ++size) {
    std::string key(size, 'a');
    const hash_t hash{key_to_hash(key)};
    for (char& c : key) {
      c = 'b';
      EXPECT_NE(key_to_hash(key), hash) << "key = " << key;
      c = 'a';
    }
    EXPECT_EQ(key_to_hash(key), hash);
  }
}
