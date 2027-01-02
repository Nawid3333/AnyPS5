# libSceAgcDriver

## add Functional

- [Depth at two addresses of one memory](../../../core/libs/prx/libSceAgcDriver/Graphics/src/DepthSurface.cpp) (libSceAgcDriver) - before a depth plane is used, depth planes and storage images that wait at other addresses of the same direct memory are saved and loaded. Left out: stencil planes (newer stencil is dropped after an older save through the other address), multisampled depth and planes that are not mirrored in units. A sampled depth view that a shader keeps is not loaded again after a storage image store through the other address, and with an image of another format not after one at the same address either. A GPU write through the other address that is already in memory, such as a buffer store or a saved storage image, is not noticed with host memory imports on Windows. Closes when: stencil planes follow the same rule, kept views are checked against storage image stores, and GPU writes are noted at every address of their memory.
