# libSceLibcInternal

## change [Additional imported names](../../../core/libs/prx/libSceLibcInternal/Export.cpp) (libSceLibcInternal) - `_Fac_tidy`

- [Additional imported names](../../../core/libs/prx/libSceLibcInternal/Export.cpp) (libSceLibcInternal) - `_Fac_tidy`

## add Functional

- [_Fail_s](../../../core/libs/prx/libSceLibcInternal/Export.cpp) (libSceLibcInternal) is not measured on a console. It follows the `libc.prx` that titles ship (SDK 2.00 to 9.00, same logic; SDK 4.00 at `0x46a0`): a null message, or one with no terminating null in its first `size + 1` bytes, is replaced by "constraint handler: bad message", the current runtime-constraint handler is called with the message, a null pointer and `ERANGE` (34), and 34 is returned. An unreadable message calls `GuestFault_nid_no_patch`, where the console module faults.
