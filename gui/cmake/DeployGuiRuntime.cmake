cmake_minimum_required(VERSION 3.24)

if(NOT DEFINED TARGET_EXE OR NOT DEFINED DEST_DIR)
    message(FATAL_ERROR "DeployGuiRuntime.cmake requires TARGET_EXE and DEST_DIR")
endif()

file(MAKE_DIRECTORY "${DEST_DIR}")

# 1. Run windeployqt if available alongside Qt6
if(DEFINED WINDEPLOYQT_EXE AND EXISTS "${WINDEPLOYQT_EXE}")
    execute_process(
        COMMAND "${WINDEPLOYQT_EXE}"
            --release
            --no-translations
            --no-compiler-runtime
            --no-system-d3d-compiler
            --no-opengl-sw
            --dir "${DEST_DIR}"
            "${TARGET_EXE}"
        RESULT_VARIABLE wd_res
        OUTPUT_QUIET
        ERROR_VARIABLE wd_err)
    if(NOT wd_res EQUAL 0)
        message(WARNING "windeployqt returned ${wd_res}: ${wd_err}")
    endif()
    # Also deploy qoffscreen.dll so headless CI / --self-test runs cleanly
    get_filename_component(_qt_bin "${WINDEPLOYQT_EXE}" DIRECTORY)
    get_filename_component(_qt_root "${_qt_bin}" DIRECTORY)
    if(EXISTS "${_qt_root}/plugins/platforms/qoffscreen.dll")
        file(MAKE_DIRECTORY "${DEST_DIR}/platforms")
        execute_process(
            COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                "${_qt_root}/plugins/platforms/qoffscreen.dll"
                "${DEST_DIR}/platforms/qoffscreen.dll"
        )
    endif()
endif()

# 2. Resolve and copy runtime DLL dependencies from search dirs (VTK, OSPRay, OIDN, zlib)
set(search_list)
if(DEFINED SEARCH_DIRS)
    string(REPLACE "," ";" search_list "${SEARCH_DIRS}")
endif()

file(GET_RUNTIME_DEPENDENCIES
    EXECUTABLES "${TARGET_EXE}"
    RESOLVED_DEPENDENCIES_VAR resolved_deps
    UNRESOLVED_DEPENDENCIES_VAR unresolved_deps
    CONFLICTING_DEPENDENCIES_PREFIX conflicting_deps
    DIRECTORIES ${search_list}
    PRE_EXCLUDE_REGEXES "^api-ms-" "^ext-ms-" "^KERNEL32" "^USER32" "^GDI32" "^ADVAPI32" "^SHELL32" "^OLE32" "^OLEAUT32" "^WS2_32" "^DWMAPI" "^DBGHELP" "^WINTRUST" "^CRYPT32" "^NTDLL" "^PSAPI" "^OPENGL32" "^COMDLG32" "^COMCTL32" "^IMM32" "^UXTHEME" "^WINMM" "^VERSION" "^BCRYPT" "^SHLWAPI" "^SETUPAPI" "^NETAPI32" "^USERENV" "^SECUR32" "^WLDAP32" "^NORMALIZ" "^RPCRT4" "^MPR" "^DNSAPI" "^IPHLPAPI" "^[Mm][Ss][Vv][Cc][Pp]140" "^[Vv][Cc][Rr][Uu][Nn][Tt][Ii][Mm][Ee]140" "^[Cc][Oo][Nn][Cc][Rr][Tt]140" "^[Uu][Cc][Rr][Tt][Bb][Aa][Ss][Ee]" "^[Vv][Cc][Oo][Mm][Pp]140"
    POST_EXCLUDE_REGEXES ".*system32/.*" ".*System32/.*" ".*SYSTEM32/.*"
)

# Ensure no stale MSVC runtime DLLs (e.g., old VS 2017 msvcp140.dll from OSPRay) remain in DEST_DIR
file(GLOB stale_crt_dlls
    "${DEST_DIR}/msvcp140*.dll"
    "${DEST_DIR}/vcruntime140*.dll"
    "${DEST_DIR}/concrt140*.dll"
    "${DEST_DIR}/vccorlib140*.dll"
)
if(stale_crt_dlls)
    file(REMOVE ${stale_crt_dlls})
endif()

foreach(dep IN LISTS resolved_deps)
    if(EXISTS "${dep}")
        get_filename_component(dep_name "${dep}" NAME)
        get_filename_component(dep_dir "${dep}" DIRECTORY)
        if(NOT "${dep_dir}" STREQUAL "${DEST_DIR}")
            execute_process(
                COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${dep}" "${DEST_DIR}/${dep_name}"
            )
        endif()
    endif()
endforeach()

# For incremental builds where a DLL already exists in DEST_DIR and in SDK SEARCH_DIRS,
# prefer copying from the first SDK directory path if newer.
foreach(fname IN LISTS conflicting_deps_FILENAMES)
    foreach(cand IN LISTS conflicting_deps_${fname})
        get_filename_component(cand_dir "${cand}" DIRECTORY)
        if(NOT "${cand_dir}" STREQUAL "${DEST_DIR}" AND EXISTS "${cand}")
            execute_process(
                COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${cand}" "${DEST_DIR}/${fname}"
            )
            break()
        endif()
    endforeach()
endforeach()

# 3. Copy OSPRay / OIDN dynamic plugin modules (loaded via dlopen/LoadLibrary at runtime)
foreach(dir IN LISTS search_list)
    if(EXISTS "${dir}")
        file(GLOB runtime_plugins
            "${dir}/ospray*.dll"
            "${dir}/embree*.dll"
            "${dir}/rkcommon*.dll"
            "${dir}/ispcrt*.dll"
            "${dir}/openvkl*.dll"
            "${dir}/OpenImageDenoise*.dll"
            "${dir}/tbb*.dll"
        )
        foreach(plug IN LISTS runtime_plugins)
            get_filename_component(plug_name "${plug}" NAME)
            execute_process(
                COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${plug}" "${DEST_DIR}/${plug_name}"
            )
        endforeach()
    endif()
endforeach()
