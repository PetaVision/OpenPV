#ifndef PVLAYERCUBE_HPP_
#define PVLAYERCUBE_HPP_

#include <vector>

#include "structures/PVLayerLoc.hpp"
#include "structures/SparseList.hpp"

namespace PV {

/**
 * PVLayerCube contains pointers to a layer's data, in dense format or sparse format.
 * The width of each vector is the batch width. In the typical use case, one of data or
 * activeIndices has non-null pointers and the other has null pointers. This is not
 * enforced by PVLayerCube, however.
 */
struct PVLayerCube {
   long numItems;
   // number of items in data[b] buffer or width*height*features in activeIndices[b] list

   PVLayerLoc loc;

   bool isSparse;
   // If true, activeIndices field is meaningful and data pointers should be null
   // If false, data field is meaningful and activeIndices pointers should be null

   std::vector<float const *> data; // pointer to dense data
   std::vector<SparseList<float> const *> activeIndices; // pointer to sparse data
};

} // namespace PV

#endif // PVLAYERCUBE_HPP_
