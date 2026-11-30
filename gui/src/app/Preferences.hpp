#pragma once

#include "ThemeManager.hpp"

#include <QString>
#include <QStringList>

namespace coollbm::gui {

struct AppPreferences {
    ThemeMode themeMode = ThemeMode::Siemens;
    FontDensity fontDensity = FontDensity::Normal;
    bool useNativeWindowFrame = false;
    int viewerDataCacheMiB = 1024;
    bool enableOsprayRayTracing = false;
    int ospraySamplesPerPixel = 8;
    bool osprayDenoiser = true;
    int telemetryIntervalMs = 500;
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
