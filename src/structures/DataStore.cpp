/*
 * DataStore.cpp
 *
 *  Created on: Sep 10, 2008
 *      Author: Craig Rasmussen
 */

#include <limits> // numeric_limits::infinity()

#include "DataStore.hpp"
#include "utils/PVAssert.hpp"

namespace PV {

DataStore::DataStore(
      int numBuffers, int numLevels, int width, int height, int features, bool sparseFlag) {
   pvAssert(numLevels > 0 && numBuffers > 0);
   mWidth      = width;
   mHeight     = height;
   mFeatures   = features;
   mNumItems   = static_cast<long>(width) * static_cast<long>(height) * static_cast<long>(features);
   mNumLevels  = numLevels;
   mNumBuffers = numBuffers;

   double neginf    = -std::numeric_limits<double>::infinity(); // Initially has never been updated
   mLastUpdateTimes = std::make_shared<RingBuffer<double>>(
         numLevels, 1 /*numBuffers*/, neginf /*initial value*/);
   // All batch elements in a level have the same last-update time

   mSparseFlag = sparseFlag;
   if (mSparseFlag) {
      mActiveIndices = std::make_shared<RingBuffer<SparseList<float>>>(
            numLevels, numBuffers, SparseList<float>(width, height, features));
   }
   else {
      mBuffer = std::make_shared<RingBuffer<std::vector<float>>>(
            numLevels, numBuffers, std::vector<float>(mNumItems));
   }
}

void DataStore::newLevelIndex() {
   mLastUpdateTimes->newLevel();

   if (isSparse()) {
      mActiveIndices->newLevel();
      pvAssert(mActiveIndices->getCurrentLevel() == mLastUpdateTimes->getCurrentLevel());
   }
   else {
      mBuffer->newLevel();
      pvAssert(mBuffer->getCurrentLevel() == mLastUpdateTimes->getCurrentLevel());
   }
}

PVLayerCube DataStore::createCube(PVLayerLoc const &loc, int delay) {
   PVLayerCube cube;
   cube.numItems = mNumItems;
   // All batch elements allocated contiguously, so the numItems and data fields cover all
   // batch elements.
   cube.loc      = loc;
   cube.isSparse = isSparse();
   cube.data.resize(mNumBuffers);
   if (isSparse()) {
      cube.activeIndices.resize(mNumBuffers);
      for (int b = 0; b < mNumBuffers; ++b) {
         cube.activeIndices[b] = &getActiveIndices(b, delay);
      }
   }
   else {
      for (int b = 0; b < mNumBuffers; ++b) {
         cube.data[b] = getBuffer(b, delay).data();
      }
   }
   return cube;
}

} // end namespace PV
