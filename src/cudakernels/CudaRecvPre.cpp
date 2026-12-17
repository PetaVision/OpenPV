#include "CudaRecvPre.hpp"
#include "arch/cuda/cuda_util.hpp"
#include "utils/PVLog.hpp"

namespace PVCuda {

CudaRecvPre::CudaRecvPre(CudaDevice *inDevice) : CudaKernel(inDevice) {
   mKernelName = "CudaRecvPre";
}

CudaRecvPre::~CudaRecvPre() {}

void CudaRecvPre::setArgs(
      int nbatch,
      long numPreExt,
      long numPostRes,
      int nxp,
      int nyp,
      int nfp,

      int sy,
      int syw,
      float dt_factor,
      int sharedWeights,
      int channelCode,

      /* Patch* */ CudaBuffer *patches,
      /* size_t* */ CudaBuffer *gSynPatchStart,

      /* float* */ CudaBuffer *weights,
      /* float* */ CudaBuffer *postGSyn,
      /* int* */ CudaBuffer *patch2datalookuptable,

      bool isSparse,
      // preData is used if isSparse is false; numActive, activeEntries are used if isSparse is true
      /* float* */ CudaBuffer *preData,
      /* long* */ CudaBuffer *numActive,
      /* SparseEntry<float>* */ CudaBuffer *activeEntries) {
   mParams.nbatch     = nbatch;
   mParams.numPreExt  = numPreExt;
   mParams.numPostRes = numPostRes;

   mParams.nxp = nxp;
   mParams.nyp = nyp;
   mParams.nfp = nfp;

   mParams.sy            = sy;
   mParams.syw           = syw;
   mParams.dt_factor     = dt_factor;
   mParams.sharedWeights = sharedWeights;
   mParams.channelCode   = channelCode;

   mParams.patches        = (PV::Patch *)patches->getPointer();
   mParams.gSynPatchStart = (size_t *)gSynPatchStart->getPointer();

   mParams.weights               = (float *)weights->getPointer();
   mParams.postGSyn              = (float *)postGSyn->getPointer();
   mParams.patch2datalookuptable = (int *)patch2datalookuptable->getPointer();

   mParams.isSparse = isSparse;
   if (isSparse) {
      mParams.preData       = nullptr;
      mParams.numActive     = (long *)numActive->getPointer();
      mParams.activeEntries = (PV::SparseEntry<float> *)activeEntries->getPointer();
   }
   else {
      mParams.preData       = (float *)preData->getPointer();
      mParams.activeEntries = nullptr;
      mParams.numActive     = nullptr;
   }

   setArgsFlag();
}

void CudaRecvPre::checkSharedMemSize(size_t sharedSize) {
   if (sharedSize > mDevice->get_local_mem()) {
      ErrorLog().printf(
            "run: given shared memory size of %zu is bigger than allowed shared memory size of "
            "%zu\n",
            sharedSize,
            mDevice->get_local_mem());
   }
}

} // end namespace PVCuda
