#ifndef METALLM_TESTS_SUPPORT_INDEX_CHECK_HPP_
#define METALLM_TESTS_SUPPORT_INDEX_CHECK_HPP_

// Test-only check of the model-index contract, applied wherever a reader
// suite inspects an artifact: describe() returns exactly what inspect()
// produced (the description, or the same typed error), both when it records
// the outcome and when it reads the record back.

#include <gtest/gtest.h>

#include "metallm/models/artifact.hpp"

namespace metallm::testing {

inline void expect_index_matches(const models::ModelStore& store,
                                 const models::ArtifactId& id,
                                 const Result<models::ModelArtifact>& inspected,
                                 const models::ParseLimits& limits) {
  // The first call records the outcome; the second reads the record.
  for (const char* pass : {"recorded", "read back"}) {
    SCOPED_TRACE(pass);
    auto indexed = models::describe(store, id, limits);
    ASSERT_TRUE(indexed) << indexed.error().detail;
    if (inspected) {
      ASSERT_TRUE(indexed->inspection) << indexed->inspection.error().detail;
      EXPECT_TRUE(*indexed->inspection == inspected->description());
    } else {
      ASSERT_FALSE(indexed->inspection);
      EXPECT_EQ(indexed->inspection.error().code, inspected.error().code);
      EXPECT_EQ(indexed->inspection.error().stage, inspected.error().stage);
      EXPECT_EQ(indexed->inspection.error().file, inspected.error().file);
    }
  }
}

}  // namespace metallm::testing

#endif  // METALLM_TESTS_SUPPORT_INDEX_CHECK_HPP_
