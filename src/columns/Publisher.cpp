/*
 * Publisher.cpp
 *
 *  Created on: Jul 19, 2016
 *      Author: pschultz
 */

#include <algorithm> // std::copy()

#include "Publisher.hpp"
#include "checkpointing/CheckpointEntryDataStore.hpp"
#include "include/pv_common.h"
#include "observerpattern/Response.hpp"
#include "utils/PVAssert.hpp"

namespace PV {

Publisher::Publisher(
      char const *name,
      MPIBlock const &mpiBlock,
      ActivityBuffer *activity,
      int numLevels,
      bool isSparse,
      bool broadcastFlag) {
   PVLayerLoc const *loc = activity->getLayerLoc();

   int const nxExt     = loc->nx + loc->halo.lt + loc->halo.rt;
   int const nyExt     = loc->ny + loc->halo.dn + loc->halo.up;
   long const numItems = (long)nxExt * (long)nyExt * (long)loc->nf;
   // number of items in one batch element.

   FatalIf(
         isSparse && numItems > static_cast<long>(std::numeric_limits<int>::max()),
         "Layer \"%s\" is sparse but layer size requires %dx%dx%d=%ld neurons, "
         "which is too large for the sparse data format.\n",
         name, nxExt, nyExt, loc->nf, numItems);
   mABufferCube.numItems   = numItems; // Number of items in one batch element
   mABufferCube.loc        = *loc;
   mABufferCube.isExtended = true;
   mABufferCube.isSparse   = false; // ActivityBuffer is always dense; only the Publisher is sparse
   // To get the value of isSparse when the Publisher was instantiated, use mStore->isSparse().
   mABufferCube.data = std::vector<float const *>(loc->nbatch);
   for (int b = 0; b < loc->nbatch; ++b) {
      mABufferCube.data[b] = &activity->getBufferData()[b * numItems];
   }

   if (isSparse) {
      mDenseBuffer.resize(loc->nbatch);
   }

   mBroadcastFlag = broadcastFlag;

   int const numBuffers = loc->nbatch; // DataStore buffers correspond to batch elements

   mStore = new DataStore(numBuffers, numLevels, nxExt, nyExt, loc->nf, isSparse);

   mBorderExchanger = new BorderExchange(mpiBlock, *loc);

   mpiRequestsBuffer = new RingBuffer<std::vector<MPI_Request>>(numLevels, 1);
   for (int l = 0; l < numLevels; l++) {
      auto &v = mpiRequestsBuffer->getBuffer(l, 0);
      v.clear();
      v.reserve((NUM_NEIGHBORHOOD - 1) * numBuffers);
   }

   mIncreaseLevelTimer = new Timer(name, "publish", "incrlevel");
   mIncreaseLevelWaitTimer = new Timer(name, "publish", "incrlwait");
}

Publisher::~Publisher() {
   delete mpiRequestsBuffer;
   delete mStore;
   delete mBorderExchanger;
   delete mIncreaseLevelTimer;
   delete mIncreaseLevelWaitTimer;
}

void Publisher::checkpointDataStore(
      Checkpointer *checkpointer,
      char const *objectName,
      char const *bufferName) {
   bool registerSucceeded = checkpointer->registerCheckpointEntry(
         std::make_shared<CheckpointEntryDataStore>(
               objectName, bufferName, mStore, &mABufferCube.loc, mBroadcastFlag),
         false /*not constant*/);
   FatalIf(
         !registerSucceeded,
         "%s failed to register %s for checkpointing.\n",
         objectName,
         bufferName);
}

PVLayerCube Publisher::createCube(int delay) {
   wait(delay);
   return mStore->createCube(mABufferCube.loc, delay);
}

void Publisher::updateActiveIndices(int delay) {
   PVHalo const &halo = mABufferCube.loc.halo;
   if (halo.lt == 0 && halo.rt == 0 && halo.dn == 0 && halo.up == 0) {
      return;
   }
   if (mStore->isSparse()) {
      for (int b = 0; b < mStore->getNumBuffers(); b++) {
          Buffer<float> const &dense = mDenseBuffer[b];
          SparseList<float> &sparse = recvActiveIndicesBuffer(b, delay);
          sparse.fromBuffer(dense, 0.0f);
      }
   }
}

int Publisher::publish(double lastUpdateTime) {
   //
   // Everyone publishes border region to neighbors even if no subscribers.
   // This means that everyone should wait as well.
   //

   int nbatch = mABufferCube.loc.nbatch;

   if (mStore->isSparse()) {
      pvAssert(nbatch == static_cast<int>(mSparseActivity.size()));
      pvAssert(nbatch == static_cast<int>(mABufferCube.data.size()));
      PVLayerLoc const &loc = mABufferCube.loc;
      int width  = loc.nx + loc.halo.lt + loc.halo.rt;
      int height = loc.ny + loc.halo.dn + loc.halo.up;
      int nf     = loc.nf;
      for (int b = 0; b < nbatch; ++b) {
         SparseList<float> &sparseList = recvActiveIndicesBuffer(b);
         float const *denseData = mABufferCube.data.at(b);
         sparseList.clear();
         for (int n = 0; n < mABufferCube.numItems; ++n) {
            float v = denseData[n];
            if (v) { sparseList.addEntry(n, v); }
         }
      }
   }
   else {
      pvAssert(nbatch == static_cast<int>(mABufferCube.data.size()));
      for (int b = 0; b < nbatch; ++b) {
         float const *src = mABufferCube.data[b];
         float *dest      = recvBuffer(b).data();
         std::copy(src, &src[mABufferCube.numItems], dest);
      }
   }
   exchangeBorders(0 /*delay*/);
   mStore->setLastUpdateTime(lastUpdateTime);

   return PV_SUCCESS;
}

void Publisher::copyForward(double lastUpdateTime) {
   if (mStore->getNumLevels() > 1) {
      int nbatch = mStore->getNumBuffers();
      if (mStore->isSparse()) {
         for (int b = 0; b < nbatch; ++b) {
            SparseList<float> &dest = recvActiveIndicesBuffer(b);
            SparseList<float> const &src = recvActiveIndicesBuffer(b, 1 /*delay*/);
            std::vector<SparseEntry<float>> const &srcContents = src.getContents();
            dest.clear();
            for (std::size_t n = 0UL; n < src.getNumEntries(); ++n) {
                dest.addEntry(srcContents[n]);
            }
         }
      }
      else {
         for (int b = 0; b < nbatch; ++b) {
            std::vector<float> &dest = recvBuffer(b);
            std::vector<float> const &src = recvBuffer(b, 1 /*delay*/);
            std::copy(src.begin(), src.end(), dest.begin());
         }
      }
      mStore->setLastUpdateTime(lastUpdateTime);
   }
}

int Publisher::exchangeBorders(int delay) {
   PVHalo const &halo = mABufferCube.loc.halo;
   if (halo.lt == 0 && halo.rt == 0 && halo.dn == 0 && halo.up == 0) {
      return PV_SUCCESS;
   }
   int status = PV_SUCCESS;

#ifdef PV_USE_MPI
   auto &requestsVector = mpiRequestsBuffer->getBuffer(delay, 0);
   pvAssert(requestsVector.empty());
   int nbatch = mABufferCube.loc.nbatch;

// Loop through batch.
// The loop over batch elements probably belongs inside BorderExchange::exchange(), but for this to
// happen, exchange() would need to know how the data is organized with respect to batching.
#ifndef NDEBUG
   int exchangeVectorSize = 2 * (mBorderExchanger->getNumNeighbors() - 1);
#endif // NDEBUG
   for (int b = 0; b < nbatch; b++) {
      // don't send interior
      pvAssert(requestsVector.size() == (std::size_t)(b * exchangeVectorSize));

      float *data = nullptr;
      if (mStore->isSparse()) {
         SparseList<float> const &sparseList = recvActiveIndicesBuffer(b, delay);
         mDenseBuffer[b].resize(
               sparseList.getWidth(), sparseList.getHeight(), sparseList.getFeatures());
         sparseList.toBuffer(mDenseBuffer[b], 0.0f);
         data = mDenseBuffer[b].asVector().data();
      }
      else {
         data = recvBuffer(b, delay).data();
      }
      std::vector<MPI_Request> batchElementMPIRequest{};
      mBorderExchanger->exchange(data, batchElementMPIRequest);
      pvAssert(batchElementMPIRequest.size() == (std::size_t)exchangeVectorSize);
      requestsVector.insert(
            requestsVector.end(), batchElementMPIRequest.begin(), batchElementMPIRequest.end());
      pvAssert(requestsVector.size() == (std::size_t)((b + 1) * exchangeVectorSize));
   }

#endif // PV_USE_MPI

   return status;
}

int Publisher::isExchangeFinished(int delay /* default 0*/) {
   bool isReady;
   auto &requestsVector = mpiRequestsBuffer->getBuffer(delay, 0);
   if (requestsVector.empty()) {
      isReady = true;
   }
   else {
      int test;
      MPI_Testall((int)requestsVector.size(), requestsVector.data(), &test, MPI_STATUSES_IGNORE);
      if (test) {
         requestsVector.clear();
         updateActiveIndices(delay);
      }
      isReady = (bool)test;
   }
   return isReady;
}

/**
 * wait until all outstanding published messages have arrived
 */
int Publisher::wait(int delay /*default 0*/) {
#ifdef DEBUG_OUTPUT
   InfoLog().printf(
         "[%2d]: waiting for data, num_requests==%d\n", mBorderExchanger->getRank(), numRemote);
   InfoLog().flush();
#endif // DEBUG_OUTPUT

   auto &requestsVector = mpiRequestsBuffer->getBuffer(delay, 0);
   if (!requestsVector.empty()) {
      mBorderExchanger->wait(requestsVector);
      pvAssert(requestsVector.empty());
   }
   updateActiveIndices(delay);

   return 0;
}

void Publisher::increaseTimeLevel() {
   mIncreaseLevelWaitTimer->start();
   wait(mpiRequestsBuffer->getNumLevels() - 1);
   mIncreaseLevelWaitTimer->stop();

   mIncreaseLevelTimer->start();
   mpiRequestsBuffer->newLevel();
   mStore->newLevelIndex();
   mIncreaseLevelTimer->stop();
}

Response::Status Publisher::cleanup() {
   for (int l = 0; l < mpiRequestsBuffer->getNumLevels(); l++) {
      int status = wait(l);
      FatalIf(status != 0, "Publisher::cleanup() failed on level %d\n", l);
   }
   return Response::SUCCESS;
}

} /* namespace PV */
