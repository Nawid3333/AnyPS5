# libSceAgcDriver

## add Functional

- [DCC clears by a compute shader over pending draws](../../../core/libs/prx/libSceAgcDriver/Graphics/src/Texture.cpp) (`StorageTexture::ClearedByGpu`, libSceAgcDriver) - a sampled read behind the clear still takes the drawn image in three cases: the read covers more mips or layers than the clear; the CPU stored into a page of the keys between the last time they were read from memory with the one value the image was made under and this read; or they were never read that way (their pages are not watched, they held several values, or a GPU write to them was still registered each time). Only keys read from memory count, so that a clear the CPU staged for its next frame is not taken for the GPU's. Closes when: the driver records which queue packet or CPU store wrote each key range.
