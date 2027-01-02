if(BUILD_TESTING AND Python3_Interpreter_FOUND)
    add_test(NAME agc_driver_present_gpu_time_report COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/execution/CheckPresentGpuTimeReport.py $<TARGET_FILE:agc_driver_present_upscale_tests>)
    set_tests_properties(agc_driver_present_gpu_time_report PROPERTIES
            ENVIRONMENT "ANYPS5_NO_SHADER_CACHE=1;APS5_REPORT=1;APS5_PROFILE_GPU=1" SKIP_RETURN_CODE 77 TIMEOUT 60 WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
    if(WIN32)
        set_tests_properties(agc_driver_present_gpu_time_report PROPERTIES ENVIRONMENT_MODIFICATION
                "PATH=path_list_prepend:$<TARGET_FILE_DIR:libc>;PATH=path_list_prepend:$<TARGET_FILE_DIR:agc_driver_present_upscale_tests>")
    endif()
endif()
