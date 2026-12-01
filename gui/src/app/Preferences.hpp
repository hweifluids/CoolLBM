#pragma once

#include "ThemeManager.hpp"

#include <QString>
#include <QStringList>

namespace coollbm::gui {

enum class LiveSyncMode {
    FrontendPull = 0, // Parallel frontend worker pulls on timer with back-pressure (default)
    ManualPull = 1,   // Zero periodic I/O; user pulls on demand or while paused
    BackendStream = 2 // Continuous backend-timed preview streaming
};

struct AppPreferences {
    ThemeMode themeMode = ThemeMode::Siemens;
    FontDensity fontDensity = FontDensity::Normal;
    bool useNativeWindowFrame = false;
    int viewerDataCacheMiB = 1024;
    bool enableOsprayRayTracing = false;
    int ospraySamplesPerPixel = 8;
    bool osprayDenoiser = true;
    int telemetryIntervalMs = 500;
    bool liveSceneUpdates = true;
    LiveSyncMode liveSyncMode = LiveSyncMode::FrontendPull;
    int liveSceneIntervalMs = 2000;
    int liveSceneStride = 0; // 0 = auto, 1 = full, 2 = 1/2, 4 = 1/4
    int performanceRefreshMs = 1500;
    QString solverExecutableOverride;
    QString mpiExecPath;
    QString ffmpegPath;
    QString cacheRootOverride;
    QString updateFeedUrl = QStringLiteral("https://api.github.com/repos/hweifluids/CoolLBM/releases/latest");
    bool checkUpdatesOnStartup = false;
    QStringList pluginSearchPaths;
    QStringList recentFiles;

    static AppPreferences load();
    void save() const;
    void addRecentFile(const QString& path);
    static QStringList defaultPluginSearchPaths();
};

} // namespace coollbm::gui
