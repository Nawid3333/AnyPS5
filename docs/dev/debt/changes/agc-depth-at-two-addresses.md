# libSceAgcDriver

## add Functional

- [Depth at two addresses of one memory](../../../core/libs/prx/libSceAgcDriver/Graphics/src/DepthSurface.cpp) (libSceAgcDriver) - stencil planes, multisampled depth and planes that are not mirrored in units are not looked up at the other addresses of their direct memory: an older save through another address drops newer stencil. Other depth planes and storage images that wait there are saved and loaded before a depth plane is used. A sampled depth view that a shader keeps is not loaded again after a storage image store through the other address, and with an image of another format not after one at the same address either. A GPU write through the other address that is already in memory, such as a buffer store or a saved storage image, is not noticed with host memory imports on Windows. Closes when: stencil planes follow the same rule, kept views are checked against storage image stores, and GPU writes are noted at every address of their memory.
