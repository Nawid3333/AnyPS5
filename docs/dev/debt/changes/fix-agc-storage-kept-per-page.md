# libSceAgcDriver

## add Functional

- [Storage results in a page the CPU wrote](../../../core/libs/prx/libSceAgcDriver/Graphics/src/Texture.cpp) (libSceAgcDriver): results of a dispatch, fill or copy that are still pending when the CPU writes into the same 4 KiB page of the image are dropped in that whole page, because the write watch says which pages were stored to, not which bytes. The console keeps every byte the CPU did not write. A block outside the write watch, or whose memory left it after a CPU write, is still kept whole. A store that splits a block the CPU wrote goes over the CPU and waits for the GPU, so that a CPU write that arrives meanwhile is not overwritten by a copy the GPU runs later. Such a write is found by comparing bytes: one that stores the value a byte already had is not seen, and the byte gets the result.
