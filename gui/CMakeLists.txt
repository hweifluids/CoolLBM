cmake_minimum_required(VERSION 3.24)

project(CoolLBM_GUI VERSION 4.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_AUTOMOC ON)
set(CMAKE_AUTORCC ON)

include(CTest)

get_filename_component(COOLLBM_REPO_ROOT "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)

# Find Qt 6 (Widgets + OpenGLWidgets + Network + Concurrent)
find_package(Qt6 6.5 REQUIRED COMPONENTS Core Gui Widgets OpenGL OpenGLWidgets Network Concurrent)

# Find VTK 9.3+ (prefer OSPRay-enabled build when on CMAKE_PREFIX_PATH)
find_package(VTK 9.2 REQUIRED COMPONENTS
    CommonColor
    CommonCore
    CommonDataModel
    CommonExecutionModel
    FiltersCore
    FiltersFlowPaths
    FiltersGeneral
    FiltersGeometry
    FiltersSources
    GUISupportQt
    InteractionStyle
    InteractionWidgets
    IOGeometry
    IOHDF
    IOImage
    IOLegacy
    IOXML
    RenderingAnnotation
    RenderingCore
    RenderingFreeType
    RenderingLICOpenGL2
    RenderingOpenGL2
    RenderingVolume
    RenderingVolumeOpenGL2
    OPTIONAL_COMPONENTS
    RenderingRayTracing
)

set(COOLLBM_GUI_HAS_OSPRAY OFF)
if(TARGET VTK::RenderingRayTracing)
    set(COOLLBM_GUI_HAS_OSPRAY ON)
    message(STATUS "CoolLBM GUI: VTK OSPRay + OIDN ray-tracing enabled")
else()
    message(STATUS "CoolLBM GUI: VTK OpenGL2 rendering enabled (OSPRay optional module not found)")
endif()

find_package(ZLIB REQUIRED)
find_package(Threads REQUIRED)

# ---------------------------------------------------------------------------
# Lightweight CPU-only CoolLBM deck/config library (zero CUDA driver dependency)
# ---------------------------------------------------------------------------
add_library(coollbm_gui_deck STATIC
    "${COOLLBM_REPO_ROOT}/src/box_nesting_plan.cpp"
    "${COOLLBM_REPO_ROOT}/src/generic/toml_parser.cpp"
    "${COOLLBM_REPO_ROOT}/src/generic/deck.cpp"
    "${COOLLBM_REPO_ROOT}/src/surface_ibm_config.cpp"
    "${COOLLBM_REPO_ROOT}/src/particle_advection_config.cpp"
    "${COOLLBM_REPO_ROOT}/src/acoustics_config.cpp"
    "${COOLLBM_REPO_ROOT}/src/solver/lattice_config.cpp"
)
target_compile_features(coollbm_gui_deck PUBLIC cxx_std_20)
target_include_directories(coollbm_gui_deck PUBLIC
    "${COOLLBM_REPO_ROOT}/src"
    "${COOLLBM_REPO_ROOT}/src/solver"
)
target_compile_definitions(coollbm_gui_deck PUBLIC COOLLBM_HAS_VTKHDF=1)
if(MSVC)
    target_compile_options(coollbm_gui_deck PRIVATE /O2 /W3 /utf-8 /wd4267 /wd4996)
    target_compile_definitions(coollbm_gui_deck PUBLIC NOMINMAX WIN32_LEAN_AND_MEAN)
else()
    target_compile_options(coollbm_gui_deck PRIVATE -O3)
endif()

# ---------------------------------------------------------------------------
# Core GUI Application Library (shared by main app and automated tests)
# ---------------------------------------------------------------------------
set(COOLLBM_GUI_CORE_SOURCES
    src/app/CrashAndLog.cpp
    src/app/CrashAndLog.hpp
    src/app/ThemeManager.cpp
    src/app/ThemeManager.hpp
    src/app/VectorIcons.cpp
    src/app/VectorIcons.hpp
    src/app/Preferences.cpp
    src/app/Preferences.hpp
    src/app/CommandRegistry.hpp
    src/app/TransientNotification.cpp
    src/app/TransientNotification.hpp
    src/model/SimulationModel.cpp
    src/model/SimulationModel.hpp
    src/model/UndoCommands.cpp
    src/model/UndoCommands.hpp
    src/model/ProjectArchive.cpp
    src/model/ProjectArchive.hpp
    src/model/RunTransaction.cpp
    src/model/RunTransaction.hpp
    src/model/ResultCatalog.cpp
    src/model/ResultCatalog.hpp
    src/runner/SolverController.cpp
    src/runner/SolverController.hpp
    src/runner/InSituSyncWorker.cpp
    src/runner/InSituSyncWorker.hpp
    src/runner/PluginEcosystem.cpp
    src/runner/PluginEcosystem.hpp
    src/runner/UpdateManager.cpp
    src/runner/UpdateManager.hpp
    src/runner/HpcExporter.cpp
    src/runner/HpcExporter.hpp
    src/runner/ReportAndMacro.cpp
    src/runner/ReportAndMacro.hpp
    src/viz/LegendOptions.hpp
    src/viz/ColorMapCatalog.cpp
    src/viz/ColorMapCatalog.hpp
    src/viz/ColorLegendSystem.cpp
    src/viz/ColorLegendSystem.hpp
    src/viz/FieldFunctionEngine.cpp
    src/viz/FieldFunctionEngine.hpp
    src/viz/ReportEvaluator.cpp
    src/viz/ReportEvaluator.hpp
    src/viz/FieldExporter.cpp
    src/viz/FieldExporter.hpp
    src/viz/VtkSceneWidget.cpp
    src/viz/VtkSceneWidget.hpp
    src/viz/PlotWidget.cpp
    src/viz/PlotWidget.hpp
    src/viz/SpectralAnalyzer.cpp
    src/viz/SpectralAnalyzer.hpp
    src/viz/SpreadsheetWidget.cpp
    src/viz/SpreadsheetWidget.hpp
    src/ui/DesignManagerWidget.cpp
    src/ui/DesignManagerWidget.hpp
    src/ui/FramelessWindowChrome.cpp
    src/ui/FramelessWindowChrome.hpp
    src/ui/SimulationTreeWidget.cpp
    src/ui/SimulationTreeWidget.hpp
    src/ui/PropertyInspectorWidget.cpp
    src/ui/PropertyInspectorWidget.hpp
    src/ui/WorkflowToolbar.cpp
    src/ui/WorkflowToolbar.hpp
    src/ui/RunStatusBar.cpp
    src/ui/RunStatusBar.hpp
    src/ui/StartupSplash.cpp
    src/ui/StartupSplash.hpp
    src/ui/Dialogs.cpp
    src/ui/Dialogs.hpp
    src/ui/MainWindow.cpp
    src/ui/MainWindow.hpp
    resources/resources.qrc
)

add_library(coollbm_gui_lib STATIC ${COOLLBM_GUI_CORE_SOURCES})
target_compile_features(coollbm_gui_lib PUBLIC cxx_std_20)
target_include_directories(coollbm_gui_lib PUBLIC "${CMAKE_CURRENT_LIST_DIR}/src")
target_link_libraries(coollbm_gui_lib PUBLIC
    coollbm_gui_deck
    Qt6::Core
    Qt6::Gui
    Qt6::Widgets
    Qt6::OpenGL
    Qt6::OpenGLWidgets
    Qt6::Network
    Qt6::Concurrent
    ZLIB::ZLIB
    Threads::Threads
    ${VTK_LIBRARIES}
)
if(COOLLBM_GUI_HAS_OSPRAY)
    target_compile_definitions(coollbm_gui_lib PUBLIC COOLLBM_HAS_OSPRAY=1)
else()
    target_compile_definitions(coollbm_gui_lib PUBLIC COOLLBM_HAS_OSPRAY=0)
endif()
target_compile_definitions(coollbm_gui_lib PUBLIC
    COOLLBM_NO_GLOBAL_ULONG=1
    COOLLBM_GUI_VERSION="4.0.0"
    "COOLLBM_REPO_ROOT_STR=\"${COOLLBM_REPO_ROOT}\""
)
if(WIN32)
    target_link_libraries(coollbm_gui_lib PUBLIC dwmapi dbghelp wintrust crypt32 ntdll psapi)
endif()
if(MSVC)
    target_compile_options(coollbm_gui_lib PRIVATE /O2 /W3 /utf-8 /bigobj /wd4267 /wd4996)
endif()

vtk_module_autoinit(TARGETS coollbm_gui_lib MODULES ${VTK_LIBRARIES})

# ---------------------------------------------------------------------------
# Desktop Executable: CoolLBM (gui/bin/CoolLBM.exe)
# ---------------------------------------------------------------------------
add_executable(CoolLBM_Desktop WIN32 src/main.cpp)
target_link_libraries(CoolLBM_Desktop PRIVATE coollbm_gui_lib)
vtk_module_autoinit(TARGETS CoolLBM_Desktop MODULES ${VTK_LIBRARIES})
set_target_properties(CoolLBM_Desktop PROPERTIES
    OUTPUT_NAME "CoolLBM"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_LIST_DIR}/bin"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_CURRENT_LIST_DIR}/bin"
    RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${CMAKE_CURRENT_LIST_DIR}/bin"
)
if(MSVC)
    target_compile_options(CoolLBM_Desktop PRIVATE /O2 /W3 /utf-8 /wd4996)
endif()

if(WIN32)
    get_target_property(_qt_qmake_location Qt6::qmake IMPORTED_LOCATION)
    get_filename_component(_qt_bin_dir "${_qt_qmake_location}" DIRECTORY)
    find_program(COOLLBM_WINDEPLOYQT_EXE windeployqt HINTS "${_qt_bin_dir}")

    set(_deploy_search_dirs "${_qt_bin_dir}")
    if(DEFINED VTK_PREFIX_PATH)
        list(APPEND _deploy_search_dirs "${VTK_PREFIX_PATH}/bin")
    endif()
    foreach(_pfx IN LISTS CMAKE_PREFIX_PATH)
        if(EXISTS "${_pfx}/bin")
            list(APPEND _deploy_search_dirs "${_pfx}/bin")
        endif()
    endforeach()
    if(DEFINED COOLLBM_EXTRA_RUNTIME_DIRS)
        list(APPEND _deploy_search_dirs ${COOLLBM_EXTRA_RUNTIME_DIRS})
    endif()
    set(_deploy_norm_dirs)
    foreach(_d IN LISTS _deploy_search_dirs)
        file(TO_CMAKE_PATH "${_d}" _dn)
        list(APPEND _deploy_norm_dirs "${_dn}")
    endforeach()
    list(REMOVE_DUPLICATES _deploy_norm_dirs)
    string(REPLACE ";" "," _deploy_search_joined "${_deploy_norm_dirs}")

    add_custom_command(TARGET CoolLBM_Desktop POST_BUILD
        COMMAND "${CMAKE_COMMAND}"
            "-DTARGET_EXE=$<TARGET_FILE:CoolLBM_Desktop>"
            "-DDEST_DIR=$<TARGET_FILE_DIR:CoolLBM_Desktop>"
            "-DWINDEPLOYQT_EXE=${COOLLBM_WINDEPLOYQT_EXE}"
            "-DSEARCH_DIRS=${_deploy_search_joined}"
            -P "${CMAKE_CURRENT_LIST_DIR}/cmake/DeployGuiRuntime.cmake"
        COMMENT "Deploying Qt6, VTK, OSPRay/OIDN, and zlib runtime DLLs alongside gui/bin/CoolLBM.exe"
        VERBATIM
    )
endif()

# ---------------------------------------------------------------------------
# Automated GUI Unit & Offscreen Runtime Smoke Tests
# ---------------------------------------------------------------------------
if(BUILD_TESTING)
    add_executable(CoolLBM-gui-model-test tests/test_gui_model_and_archive.cpp)
    target_link_libraries(CoolLBM-gui-model-test PRIVATE coollbm_gui_lib)
    vtk_module_autoinit(TARGETS CoolLBM-gui-model-test MODULES ${VTK_LIBRARIES})
    if(MSVC)
        target_compile_options(CoolLBM-gui-model-test PRIVATE /O2 /W3 /utf-8 /wd4996)
    endif()
    add_test(NAME CoolLBMGui.ModelAndArchive COMMAND CoolLBM-gui-model-test)
    if(WIN32)
        set_tests_properties(CoolLBMGui.ModelAndArchive PROPERTIES
            ENVIRONMENT "QT_PLUGIN_PATH=$<TARGET_FILE_DIR:CoolLBM_Desktop>;QT_QPA_PLATFORM=offscreen"
            ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:$<TARGET_FILE_DIR:CoolLBM_Desktop>"
            TIMEOUT 60)
    endif()

    add_test(NAME CoolLBMGui.RuntimeSmoke
        COMMAND $<TARGET_FILE:CoolLBM_Desktop> -platform offscreen --self-test)
    set_tests_properties(CoolLBMGui.RuntimeSmoke PROPERTIES
        TIMEOUT 120
        LABELS "gui;smoke")
endif()
