#include "CudaRecvPre.hpp"

#define PV_RUN_ON_GPU
#include "utils/conversions.hpp"
#undef PV_RUN_ON_GPU

namespace PVCuda {

// Kernel code
__global__ void HyPerLayer_recv_pre(recvPreParams params, int batchIdx) {
   unsigned int kPreExt;
   float a;
   PV::Patch patch;
   int wIdx;
   int numberShrunkenWeights;

   long tIndex = (blockIdx.x * blockDim.x) + threadIdx.x;

   // Put this on cpu
   int fullPatchSize = params.nfp * params.nxp * params.nyp;

   if (params.isSparse) {
      if (tIndex >= fullPatchSize * params.numActive[batchIdx]) {
         return;
      }
   }
   else {
      if (tIndex >= fullPatchSize * params.numPreExt) {
         return;
      }
   }

   int neuronIndex = tIndex / fullPatchSize;

   if (params.isSparse) {
      long entryIndex =  0L;
      for (int b = 0; b < batchIdx; ++b) {
         entryIndex += params.numActive[b];
      }
      kPreExt = params.activeEntries[entryIndex + neuronIndex].index;
      a       = params.activeEntries[entryIndex + neuronIndex].value;
   }
   else {
      kPreExt            = neuronIndex;
      int preBatchOffset = batchIdx * params.numPreExt;
      a                  = params.preData[preBatchOffset + kPreExt] * params.dt_factor; // Bug? dt_factor also applied later
   }

   if (a == 0) {
      return;
   }

   int kernelIndex;
   if (params.sharedWeights == 1) {
      kernelIndex = params.patch2datalookuptable[kPreExt];
   }
   else {
      kernelIndex = kPreExt;
   }

   // Grab weight patches
   patch                 = params.patches[kPreExt];
   wIdx                  = kernelIndex * fullPatchSize + patch.offset;
   numberShrunkenWeights = params.nfp * patch.nx * patch.ny;

   //__syncthreads();
   // patch may be shrunken, if thread oob, return
   int patchIndex = tIndex % fullPatchSize;
   if (patchIndex >= numberShrunkenWeights) {
      return;
   }

   int channelStart     = params.channelCode * params.nbatch * params.numPostRes;
   int postBatchOffset  = batchIdx * params.numPostRes;
   int patchStartOffset = params.gSynPatchStart[kPreExt];
   float *gSynStart     = params.postGSyn + channelStart + postBatchOffset + patchStartOffset;

   // Calculate what y row patchIndex is in
   int ky = kyPos(patchIndex, patch.nx, patch.ny, params.nfp);
   int kx = kxPos(patchIndex, patch.nx, patch.ny, params.nfp);
   int kf = featureIndex(patchIndex, patch.nx, patch.ny, params.nfp);
   int k  = kx * params.nfp + kf;

   float *gSynPtr  = gSynStart + ky * params.sy + k;
   float weightVal = params.weights[wIdx + ky * params.syw + k];

   // Multiply values
   float outVal = a * weightVal * params.dt_factor;

   // Atomic add into postGSyn
   atomicAdd(gSynPtr, outVal);
}

int CudaRecvPre::do_run() {

   size_t sharedSize = 0;

   checkSharedMemSize(sharedSize);

   for (int b = 0; b < mParams.nbatch; b++) {
      HyPerLayer_recv_pre<<<grid_size, block_size, sharedSize>>>(mParams, b);
   }

   return 0;
}

} // end namespace PVCuda
