/*
 * PostsynapticPerspectiveConvolveDelivery.cpp
 *
 *  Created on: Aug 24, 2017
 *      Author: Pete Schultz
 */

#include <vector>

#include "PostsynapticPerspectiveConvolveDelivery.hpp"
#include "structures/Weights.hpp"

namespace PV {

PostsynapticPerspectiveConvolveDelivery::PostsynapticPerspectiveConvolveDelivery(
      char const *name,
      PVParams *params,
      Communicator const *comm) {
   initialize(name, params, comm);
}

PostsynapticPerspectiveConvolveDelivery::PostsynapticPerspectiveConvolveDelivery() {}

PostsynapticPerspectiveConvolveDelivery::~PostsynapticPerspectiveConvolveDelivery() {}

void PostsynapticPerspectiveConvolveDelivery::initialize(
      char const *name,
      PVParams *params,
      Communicator const *comm) {
   mReceiveGpu = false; // If it's true, we should be using a different class.
   HyPerDelivery::initialize(name, params, comm);
}

void PostsynapticPerspectiveConvolveDelivery::setObjectType() {
   mObjectType = "PostsynapticPerspectiveConvolveDelivery";
}

Response::Status PostsynapticPerspectiveConvolveDelivery::communicateInitInfo(
      std::shared_ptr<CommunicateInitInfoMessage const> message) {
   auto status = HyPerDelivery::communicateInitInfo(message);
   if (!Response::completed(status)) {
      return status;
   }
   if (getChannelCode() == CHANNEL_NOUPDATE) { return status; }
   // HyPerDelivery::communicateInitInfo() postpones until mWeightsPair communicates.
   pvAssert(mWeightsPair and mWeightsPair->getInitInfoCommunicatedFlag());
   if (!mWeightsPair->getInitInfoCommunicatedFlag()) {
      return Response::POSTPONE;
   }
   mWeightsPair->needPost();
   return Response::SUCCESS;
}

Response::Status PostsynapticPerspectiveConvolveDelivery::allocateDataStructures() {
   auto status = HyPerDelivery::allocateDataStructures();
   return status;
}

void PostsynapticPerspectiveConvolveDelivery::deliver(float *destBuffer) {
   // Check if we need to update based on connection's channel
   if (getChannelCode() == CHANNEL_NOUPDATE) {
      return;
   }
   pvAssert(destBuffer);

   float const *preActivityPtr = nullptr;
   std::vector<float> preActivityVector;
   // If the pre-layer is dense, preActivityPtr will be set to the pre-layer data
   // If the pre-layer is sparse, convert the data to dense format in preActivityVector and use that

   int numAxonalArbors = mArborList->getNumAxonalArbors();
   for (int arbor = 0; arbor < numAxonalArbors; arbor++) {
      int delay                = mArborList->getDelay(arbor);
      PVLayerCube activityCube = mPreData->getPublisher()->createCube(delay);

      // Get number of neurons restricted target
      const long numPostRestricted = mPostGSyn->getBufferSize();

      const PVLayerLoc *sourceLoc = mPreData->getLayerLoc();
      const PVLayerLoc *targetLoc = mPostGSyn->getLayerLoc();

      const int sourceNx = sourceLoc->nx;
      const int sourceNy = sourceLoc->ny;
      const int sourceNf = sourceLoc->nf;
      const int targetNx = targetLoc->nx;
      const int targetNy = targetLoc->ny;
      const int targetNf = targetLoc->nf;
      const int nbatch   = targetLoc->nbatch;

      const PVHalo *sourceHalo = &sourceLoc->halo;
      const PVHalo *targetHalo = &targetLoc->halo;

      // get source layer's extended y stride
      long sy = (long)(sourceNx + sourceHalo->lt + sourceHalo->rt) * (long)sourceNf;

      // The start of the gsyn buffer
      float *gSynPatchHead = destBuffer;

      // Get source layer's patch y stride
      Weights *postWeights  = mWeightsPair->getPostWeights();
      int syp               = postWeights->getPatchStrideY();
      int yPatchSize        = postWeights->getPatchSizeY();
      int numPerStride      = postWeights->getPatchSizeX() * postWeights->getPatchSizeF();
      int neuronIndexStride = targetNf < 4 ? 1 : targetNf / 4;

      if (activityCube.isSparse) {
         preActivityVector.resize(activityCube.numItems);
         preActivityPtr = preActivityVector.data();
      }
      for (int b = 0; b < nbatch; b++) {
         int sourceNxExt       = sourceNx + sourceHalo->rt + sourceHalo->lt;
         int sourceNyExt       = sourceNy + sourceHalo->dn + sourceHalo->up;
         int sourceNumExtended = sourceNxExt * sourceNyExt * sourceNf;

         if (activityCube.isSparse) {
            SparseList<float> const *sparseList = activityCube.activeIndices[b];
            std::size_t numEntries              = sparseList->getNumEntries();
            for (long n = 0L; n < activityCube.numItems; ++n) {
               preActivityVector[n] = 0.0f; 
            }
            for (std::size_t n = 0UL; n < numEntries; ++n) {
               SparseEntry<float> const &entry = sparseList->getContents()[n];
               preActivityVector[entry.index] = entry.value;
            }
         }
         else {
            preActivityPtr = activityCube.data[b];
         }
         float *gSynPatchHeadBatch  = &gSynPatchHead[b * numPostRestricted];

         // Iterate over each line in the y axis, the goal is to keep weights in the cache
         for (int ky = 0; ky < yPatchSize; ky++) {
// Threading over feature was the important change that improved cache performance by
// 5-10x. dynamic scheduling also gave another performance increase over static.
#ifdef PV_USE_OPENMP_THREADS
#pragma omp parallel for schedule(static)
#endif
            for (int feature = 0; feature < neuronIndexStride; feature++) {
               for (long idx = feature; idx < numPostRestricted; idx += neuronIndexStride) {
                  float *gSyn = &gSynPatchHeadBatch[idx];

                  long idxExtended = kIndexExtended(
                        idx,
                        targetNx,
                        targetNy,
                        targetNf,
                        targetHalo->lt,
                        targetHalo->rt,
                        targetHalo->dn,
                        targetHalo->up);
                  long startSourceExt = postWeights->getGeometry()->getUnshrunkenStart(idxExtended);
                  float const *a      = &preActivityPtr[startSourceExt + ky * sy];

                  long kTargetExt = kIndexExtended(
                        idx,
                        targetNx,
                        targetNy,
                        targetNf,
                        targetHalo->lt,
                        targetHalo->rt,
                        targetHalo->dn,
                        targetHalo->up);
                  float *weightBuf    = postWeights->getDataFromPatchIndex(arbor, kTargetExt);
                  float *weightValues = &weightBuf[ky * syp];

                  float dv = 0.0f;
                  for (int k = 0; k < numPerStride; ++k) {
                     dv += a[k] * weightValues[k];
                  }
                  *gSyn += mDeltaTimeFactor * dv;
               }
            }
         }
      }
   }
}

void PostsynapticPerspectiveConvolveDelivery::deliverUnitInput(
      float *recvBuffer) {
   // Check if we need to update based on connection's channel
   if (getChannelCode() == CHANNEL_NOUPDATE) { return; }

   // Get number of neurons restricted target
   const long numPostRestricted = mPostGSyn->getBufferSize();

   const PVLayerLoc *targetLoc = mPostGSyn->getLayerLoc();

   const int targetNx = targetLoc->nx;
   const int targetNy = targetLoc->ny;
   const int targetNf = targetLoc->nf;
   const int nbatch   = targetLoc->nbatch;

   const PVHalo *targetHalo = &targetLoc->halo;

   // Get source layer's patch y stride
   Weights *postWeights  = mWeightsPair->getPostWeights();
   int syp               = postWeights->getPatchStrideY();
   int yPatchSize        = postWeights->getPatchSizeY();
   int numPerStride      = postWeights->getPatchSizeX() * postWeights->getPatchSizeF();
   int neuronIndexStride = targetNf < 4 ? 1 : targetNf / 4;

   int numAxonalArbors = mArborList->getNumAxonalArbors();
   for (int arbor = 0; arbor < numAxonalArbors; arbor++) {
      for (int b = 0; b < nbatch; b++) {
         float *recvBatch = &recvBuffer[b * numPostRestricted];

         // Iterate over each line in the y axis, the goal is to keep weights in the cache
         for (int ky = 0; ky < yPatchSize; ky++) {
// Threading over feature was the important change that improved cache performance by
// 5-10x. dynamic scheduling also gave another performance increase over static.
#ifdef PV_USE_OPENMP_THREADS
#pragma omp parallel for schedule(static)
#endif
            for (int feature = 0; feature < neuronIndexStride; feature++) {
               for (long idx = feature; idx < numPostRestricted; idx += neuronIndexStride) {
                  float *recvLocation = &recvBatch[idx];

                  long kTargetExt = kIndexExtended(
                        idx,
                        targetNx,
                        targetNy,
                        targetNf,
                        targetHalo->lt,
                        targetHalo->rt,
                        targetHalo->dn,
                        targetHalo->up);
                  float *weightBuf    = postWeights->getDataFromPatchIndex(arbor, kTargetExt);
                  float *weightValues = weightBuf + ky * syp;

                  float dv = 0.0f;
                  for (int k = 0; k < numPerStride; ++k) {
                     dv += weightValues[k];
                  }
                  *recvLocation += mDeltaTimeFactor * dv;
               }
            }
         }
      }
   }
}

} // end namespace PV
