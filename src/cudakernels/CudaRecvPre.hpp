/*
 * RecvPre.cu
 *
 *  Created on: Aug 5, 2014
 *      Author: Sheng Lundquist
 */

#ifndef CUDARECVPRE_HPP_
#define CUDARECVPRE_HPP_

#include "arch/cuda/CudaBuffer.hpp"
#include "arch/cuda/CudaKernel.hpp"
#include "structures/Patch.hpp"
#include "structures/SparseList.hpp"

namespace PVCuda {

// Parameter structure
struct recvPreParams {
   int nbatch;
   long numPreExt;
   long numPostRes;

   int nxp;
   int nyp;
   int nfp;

   int sy;
   int syw;
   float dt_factor;
   int sharedWeights;
   int channelCode;

   PV::Patch *patches;
   size_t *gSynPatchStart;

   float *weights;
   float *postGSyn;
   int *patch2datalookuptable;

   bool isSparse;
   float *preData;
   long *numActive;
   PV::SparseEntry<float> *activeEntries;
};

class CudaRecvPre : public CudaKernel {
  public:
   CudaRecvPre(CudaDevice *inDevice);

   virtual ~CudaRecvPre();

   void setArgs(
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
         /* float* */ CudaBuffer *preData,
         /* long* */ CudaBuffer *numActive,
         /* SparseEntry<float>* */ CudaBuffer *activeEntries);

   void set_dt_factor(float new_dt_factor) { mParams.dt_factor = new_dt_factor; }

  protected:
   // This is the function that should be overwritten in child classes
   virtual int do_run() override;

  private:
   void checkSharedMemSize(size_t sharedSize);

  private:
   recvPreParams mParams;
}; // end class CudaRecvPre

} // end namespace PVCuda

#endif /* CLKERNEL_HPP_ */
