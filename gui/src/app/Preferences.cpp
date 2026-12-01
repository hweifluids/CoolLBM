#include "Preferences.hpp"

#include <QCoreApplication>
#include <QDir>
#include <QFileInfo>
#include <QSettings>

namespace coollbm::gui {

QStringList AppPreferences::defaultPluginSearchPaths() {
    QStringList dirs;
    const QString appDir = QCoreApplication::applicationDirPath();
    dirs << appDir;
    dirs << QDir(appDir).filePath("../../bin");
    dirs << QDir(appDir).filePath("../plugins");
    dirs << QDir(appDir).filePath("plugins");
    // Auto-discover local StreamCenter+ ecosystem if installed on workstation
    const QStringList candidates = {
        QStringLiteral("C:/1_Development/Streamcenter+/modules"),
        QStringLiteral("C:/Program Files/StreamCenterPlus/modules"),
        QStringLiteral("C:/Program Files/StreamCenterPlus"),
    };
    for (const QString& c : candidates) {
        if (QFileInfo::exists(c)) dirs << c;
    }
    dirs.removeDuplicates();
    return dirs;
}

AppPreferences AppPreferences::load() {
    QSettings s(QStringLiteral("CoolLBM"), QStringLiteral("CoolLBM"));
    AppPreferences p;
    p.themeMode = ThemeManager::fromStorageKey(s.value("ui/theme", "siemens").toString());
    p.fontDensity = static_cast<FontDensity>(
        std::clamp(s.value("ui/font_density", static_cast<int>(FontDensity::Normal)).toInt(), 0, 3));
    p.useNativeWindowFrame = s.value("ui/native_frame", false).toBool();
    p.viewerDataCacheMiB = std::clamp(s.value("viz/cache_mib", 1024).toInt(), 64, 16384);
    p.enableOsprayRayTracing = s.value("viz/ospray_enabled", false).toBool();
    p.ospraySamplesPerPixel = std::clamp(s.value("viz/ospray_spp", 8).toInt(), 1, 256);
    p.osprayDenoiser = s.value("viz/ospray_denoiser", true).toBool();
    p.telemetryIntervalMs = std::clamp(s.value("solver/telemetry_ms", 500).toInt(), 100, 10000);
    p.liveSceneUpdates = s.value("solver/live_scene_updates", true).toBool();
    p.liveSyncMode = static_cast<LiveSyncMode>(
        std::clamp(s.value("solver/live_sync_mode", static_cast<int>(LiveSyncMode::FrontendPull)).toInt(), 0, 2));
    p.liveSceneIntervalMs = std::clamp(s.value("solver/live_scene_ms", 2000).toInt(), 250, 30000);
    p.liveSceneStride = std::clamp(s.value("solver/live_scene_stride", 0).toInt(), 0, 8);
    p.performanceRefreshMs = std::clamp(s.value("ui/perf_refresh_ms", 1500).toInt(), 500, 10000);
    p.solverExecutableOverride = s.value("solver/exe_override").toString();
    p.mpiExecPath = s.value("solver/mpiexec").toString();
    p.ffmpegPath = s.value("export/ffmpeg").toString();
    p.cacheRootOverride = s.value("project/cache_root").toString();
    p.updateFeedUrl = s.value("updates/feed_url", p.updateFeedUrl).toString();
    p.checkUpdatesOnStartup = s.value("updates/check_on_startup", false).toBool();
    p.pluginSearchPaths = s.value("ecosystem/plugin_paths").toStringList();
    if (p.pluginSearchPaths.isEmpty()) {
        p.pluginSearchPaths = defaultPluginSearchPaths();
    }
    p.recentFiles = s.value("project/recent_files").toStringList();
    return p;
}

void AppPreferences::save() const {
    QSettings s(QStringLiteral("CoolLBM"), QStringLiteral("CoolLBM"));
    s.setValue("ui/theme", ThemeManager::spec(themeMode).storageKey);
    s.setValue("ui/font_density", static_cast<int>(fontDensity));
    s.setValue("ui/native_frame", useNativeWindowFrame);
    s.setValue("viz/cache_mib", viewerDataCacheMiB);
    s.setValue("viz/ospray_enabled", enableOsprayRayTracing);
    s.setValue("viz/ospray_spp", ospraySamplesPerPixel);
    s.setValue("viz/ospray_denoiser", osprayDenoiser);
    s.setValue("solver/telemetry_ms", telemetryIntervalMs);
    s.setValue("solver/live_scene_updates", liveSceneUpdates);
    s.setValue("solver/live_sync_mode", static_cast<int>(liveSyncMode));
    s.setValue("solver/live_scene_ms", liveSceneIntervalMs);
    s.setValue("solver/live_scene_stride", liveSceneStride);
    s.setValue("ui/perf_refresh_ms", performanceRefreshMs);
    s.setValue("solver/exe_override", solverExecutableOverride);
    s.setValue("solver/mpiexec", mpiExecPath);
    s.setValue("export/ffmpeg", ffmpegPath);
    s.setValue("project/cache_root", cacheRootOverride);
    s.setValue("updates/feed_url", updateFeedUrl);
    s.setValue("updates/check_on_startup", checkUpdatesOnStartup);
    s.setValue("ecosystem/plugin_paths", pluginSearchPaths);
    s.setValue("project/recent_files", recentFiles);
}

void AppPreferences::addRecentFile(const QString& path) {
    const QString norm = QFileInfo(path).absoluteFilePath();
    recentFiles.removeAll(norm);
    recentFiles.prepend(norm);
    while (recentFiles.size() > 12) recentFiles.removeLast();
}

} // namespace coollbm::gui
