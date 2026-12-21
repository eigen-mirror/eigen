// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#include "main.h"
#include "tensor_overflow_test_helpers.h"

#include <Eigen/Tensor>

using Eigen::Tensor;

static void test_single_voxel_patch() {
  Tensor<float, 5> tensor(4, 2, 3, 5, 7);
  tensor.setRandom();
  Tensor<float, 5, RowMajor> tensor_row_major = tensor.swap_layout();

  Tensor<float, 6> single_voxel_patch;
  single_voxel_patch = tensor.extract_volume_patches(1, 1, 1);
  VERIFY_IS_EQUAL(single_voxel_patch.dimension(0), 4);
  VERIFY_IS_EQUAL(single_voxel_patch.dimension(1), 1);
  VERIFY_IS_EQUAL(single_voxel_patch.dimension(2), 1);
  VERIFY_IS_EQUAL(single_voxel_patch.dimension(3), 1);
  VERIFY_IS_EQUAL(single_voxel_patch.dimension(4), 2 * 3 * 5);
  VERIFY_IS_EQUAL(single_voxel_patch.dimension(5), 7);

  Tensor<float, 6, RowMajor> single_voxel_patch_row_major;
  single_voxel_patch_row_major = tensor_row_major.extract_volume_patches(1, 1, 1);
  VERIFY_IS_EQUAL(single_voxel_patch_row_major.dimension(0), 7);
  VERIFY_IS_EQUAL(single_voxel_patch_row_major.dimension(1), 2 * 3 * 5);
  VERIFY_IS_EQUAL(single_voxel_patch_row_major.dimension(2), 1);
  VERIFY_IS_EQUAL(single_voxel_patch_row_major.dimension(3), 1);
  VERIFY_IS_EQUAL(single_voxel_patch_row_major.dimension(4), 1);
  VERIFY_IS_EQUAL(single_voxel_patch_row_major.dimension(5), 4);

  for (int i = 0; i < tensor.size(); ++i) {
    VERIFY_IS_EQUAL(tensor.data()[i], single_voxel_patch.data()[i]);
    VERIFY_IS_EQUAL(tensor_row_major.data()[i], single_voxel_patch_row_major.data()[i]);
    VERIFY_IS_EQUAL(tensor.data()[i], tensor_row_major.data()[i]);
  }
}

static void test_entire_volume_patch() {
  const int depth = 4;
  const int patch_z = 2;
  const int patch_y = 3;
  const int patch_x = 5;
  const int batch = 7;

  Tensor<float, 5> tensor(depth, patch_z, patch_y, patch_x, batch);
  tensor.setRandom();
  Tensor<float, 5, RowMajor> tensor_row_major = tensor.swap_layout();

  Tensor<float, 6> entire_volume_patch;
  entire_volume_patch = tensor.extract_volume_patches(patch_z, patch_y, patch_x);
  VERIFY_IS_EQUAL(entire_volume_patch.dimension(0), depth);
  VERIFY_IS_EQUAL(entire_volume_patch.dimension(1), patch_z);
  VERIFY_IS_EQUAL(entire_volume_patch.dimension(2), patch_y);
  VERIFY_IS_EQUAL(entire_volume_patch.dimension(3), patch_x);
  VERIFY_IS_EQUAL(entire_volume_patch.dimension(4), patch_z * patch_y * patch_x);
  VERIFY_IS_EQUAL(entire_volume_patch.dimension(5), batch);

  Tensor<float, 6, RowMajor> entire_volume_patch_row_major;
  entire_volume_patch_row_major = tensor_row_major.extract_volume_patches(patch_z, patch_y, patch_x);
  VERIFY_IS_EQUAL(entire_volume_patch_row_major.dimension(0), batch);
  VERIFY_IS_EQUAL(entire_volume_patch_row_major.dimension(1), patch_z * patch_y * patch_x);
  VERIFY_IS_EQUAL(entire_volume_patch_row_major.dimension(2), patch_x);
  VERIFY_IS_EQUAL(entire_volume_patch_row_major.dimension(3), patch_y);
  VERIFY_IS_EQUAL(entire_volume_patch_row_major.dimension(4), patch_z);
  VERIFY_IS_EQUAL(entire_volume_patch_row_major.dimension(5), depth);

  const int dz = patch_z - 1;
  const int dy = patch_y - 1;
  const int dx = patch_x - 1;

  const int forward_pad_z = dz / 2;
  const int forward_pad_y = dy / 2;
  const int forward_pad_x = dx / 2;

  for (int pz = 0; pz < patch_z; pz++) {
    for (int py = 0; py < patch_y; py++) {
      for (int px = 0; px < patch_x; px++) {
        const int patchId = pz + patch_z * (py + px * patch_y);
        for (int z = 0; z < patch_z; z++) {
          for (int y = 0; y < patch_y; y++) {
            for (int x = 0; x < patch_x; x++) {
              for (int b = 0; b < batch; b++) {
                for (int d = 0; d < depth; d++) {
                  float expected = 0.0f;
                  float expected_row_major = 0.0f;
                  const int eff_z = z - forward_pad_z + pz;
                  const int eff_y = y - forward_pad_y + py;
                  const int eff_x = x - forward_pad_x + px;
                  if (eff_z >= 0 && eff_y >= 0 && eff_x >= 0 && eff_z < patch_z && eff_y < patch_y && eff_x < patch_x) {
                    expected = tensor(d, eff_z, eff_y, eff_x, b);
                    expected_row_major = tensor_row_major(b, eff_x, eff_y, eff_z, d);
                  }
                  VERIFY_IS_EQUAL(entire_volume_patch(d, z, y, x, patchId, b), expected);
                  VERIFY_IS_EQUAL(entire_volume_patch_row_major(b, patchId, x, y, z, d), expected_row_major);
                }
              }
            }
          }
        }
      }
    }
  }
}

// SAME padding computed as negative (here (2 - 1) * 4 + 1 - 7 = -2) is clipped to zero.
static void test_patch_padding_same_negative_padding_clip_to_zero() {
  Tensor<float, 5> tensor(1, 7, 7, 7, 1);
  for (int i = 0; i < tensor.size(); ++i) tensor.data()[i] = static_cast<float>(i);
  Tensor<float, 6> result = tensor.extract_volume_patches(1, 1, 1, 4, 4, 4, PADDING_SAME);
  VERIFY_IS_EQUAL(result.dimension(4), 8);
  VERIFY_IS_EQUAL(result(0, 0, 0, 0, 0, 0), tensor(0, 0, 0, 0, 0));
  VERIFY_IS_EQUAL(result(0, 0, 0, 0, 1, 0), tensor(0, 4, 0, 0, 0));
  VERIFY_IS_EQUAL(result(0, 0, 0, 0, 7, 0), tensor(0, 4, 4, 4, 0));
}

// The number of patches must be exact for sizes that float cannot represent (2^24 + 1).
static void test_patch_count_beyond_float_precision() {
  const Index cols = (Index(1) << 24) + 1;
  float dummy = 0.0f;  // Only the dimensions are queried, nothing is read.
  TensorMap<Tensor<float, 5>> tensor(&dummy, 1, 1, 1, cols, 1);
  const auto patches = tensor.extract_volume_patches(1, 1, 1, 1, 1, 1, PADDING_VALID);
  using Evaluator = TensorEvaluator<const decltype(patches), DefaultDevice>;
  VERIFY_IS_EQUAL(Evaluator(patches, DefaultDevice()).dimensions()[4], cols);
}

// Window counts are exact beyond 2^53, where a double is not.
static void test_patch_count_beyond_double_precision() {
  if (sizeof(Index) < 8) return;
  using Map = TensorMap<Tensor<float, 5, ColMajor>>;
  const Index k = Index(1) << 53;
  float dummy = 0.0f;  // Only the dimensions are queried, nothing is read.
  const auto count = [](const auto& patches) { return evaluator_extent(patches, 4); };
  // Two planes inflated by k are k + 1 planes, which hold two positions of a patch of k planes.
  const Map pair(&dummy, 1, 2, 1, 1, 1);
  VERIFY_IS_EQUAL(count(pair.extract_volume_patches(k, 1, 1, 1, 1, 1, k, 1, 1, 0, 0, 0, 0, 0, 0)), Index(2));
  const Map tall(&dummy, 1, k + 1, 1, 1, 1);
  VERIFY_IS_EQUAL(count(tall.extract_volume_patches(k, 1, 1, 1, 1, 1, PADDING_VALID)), Index(2));
  VERIFY_IS_EQUAL(count(tall.extract_volume_patches(1, 1, 1, 1, 1, 1, PADDING_VALID)), k + 1);
  VERIFY_IS_EQUAL(count(tall.extract_volume_patches(1, 1, 1, 2, 1, 1, PADDING_SAME)), k / 2 + 1);
}

// extract_volume_patches() on int-indexed TensorMaps over a single dummy coefficient: only the evaluator's
// constructor runs, so no memory is needed for the large shapes.
template <int DataLayout>
static void test_patch_extent_overflow() {
#ifdef EIGEN_EXCEPTIONS
  using IntMap = TensorMap<Tensor<float, 5, DataLayout, int>>;
  float dummy = 0.0f;
  constexpr bool col_major = DataLayout == ColMajor;
  // Dimensions are (depth, planes, rows, cols, batch) in column-major order and reversed in row-major order.
  const auto volume = [&](int depth, int planes, int rows, int cols, int batch) {
    return col_major ? IntMap(&dummy, depth, planes, rows, cols, batch)
                     : IntMap(&dummy, batch, cols, rows, planes, depth);
  };
  const int quarter = 1 << 28;

  // The number of patches times the patch size does not fit an int, although every extent does.
  const IntMap input = volume(300, 30, 30, 30, 1);
  VERIFY(!evaluator_rejects_extents(input.extract_volume_patches(2, 2, 2, 1, 1, 1, PADDING_VALID)));
  VERIFY(evaluator_rejects_extents(input.extract_volume_patches(20, 20, 20, 1, 1, 1, PADDING_VALID)));
  // So does the number of patches alone: the output planes, rows and columns fit, their product does not.
  const IntMap tiny = volume(1, 3, 3, 3, 1);
  VERIFY(evaluator_rejects_extents(
      tiny.extract_volume_patches(1, 1, 1, 1, 1, 1, 1, 1, 1, quarter, quarter, quarter, quarter, quarter, quarter)));
  // The number of planes itself does not fit.
  VERIFY(
      evaluator_rejects_extents(tiny.extract_volume_patches(1, 1, 1, 1, 1, 1, 1, 1, 1, 1 << 30, 1 << 30, 0, 0, 0, 0)));

  // The effective size of an inflated input, (planes - 1) * inflate + 1.
  const IntMap thin = volume(1, 3, 1, 1, 1);
  VERIFY(evaluator_rejects_extents(thin.extract_volume_patches(1, 1, 1, 1, 1, 1, 1 << 30, 1, 1, 0, 0, 0, 0, 0, 0)));
  VERIFY(!evaluator_rejects_extents(thin.extract_volume_patches(1, 1, 1, 1, 1, 1, 1 << 29, 1, 1, 0, 0, 0, 0, 0, 0)));
#endif
}

// With an unsigned Index, the patches equal those of a signed one, also where the last window ends inside the input
// and the padding computed from it would be negative.
void test_patch_unsigned_index() {
  using Signed = Tensor<float, 5, ColMajor, std::ptrdiff_t>;
  using Unsigned = Tensor<float, 5, ColMajor, std::size_t>;
  const auto check = [](int extent, int patch, int stride, PaddingType padding_type) {
    Signed input(1, extent, extent + 1, extent + 2, 1);  // (depth, planes, rows, cols, batch)
    for (std::ptrdiff_t i = 0; i < input.size(); ++i) input.data()[i] = float(i + 1);
    Unsigned unsigned_input(1, extent, extent + 1, extent + 2, 1);
    std::copy(input.data(), input.data() + input.size(), unsigned_input.data());
    const Tensor<float, 6, ColMajor, std::ptrdiff_t> expected =
        input.extract_volume_patches(patch, patch, patch, stride, stride, stride, padding_type);
    const Tensor<float, 6, ColMajor, std::size_t> actual =
        unsigned_input.extract_volume_patches(patch, patch, patch, stride, stride, stride, padding_type);
    for (int d = 0; d < 6; ++d) VERIFY_IS_EQUAL(std::ptrdiff_t(actual.dimension(d)), expected.dimension(d));
    for (std::ptrdiff_t i = 0; i < expected.size(); ++i) VERIFY_IS_EQUAL(actual.data()[i], expected.data()[i]);
  };
  check(5, 2, 2, PADDING_VALID);
  check(5, 1, 3, PADDING_SAME);  // (2 - 1) * 3 + 1 - 5 < 0
  check(5, 3, 1, PADDING_SAME);
}

EIGEN_DECLARE_TEST(tensor_volume_patch) {
  CALL_SUBTEST(test_patch_extent_overflow<ColMajor>());
  CALL_SUBTEST(test_patch_extent_overflow<RowMajor>());
  CALL_SUBTEST(test_patch_count_beyond_double_precision());
  CALL_SUBTEST(test_single_voxel_patch());
  CALL_SUBTEST(test_entire_volume_patch());
  CALL_SUBTEST(test_patch_padding_same_negative_padding_clip_to_zero());
  CALL_SUBTEST(test_patch_count_beyond_float_precision());
  CALL_SUBTEST(test_patch_unsigned_index());
}
