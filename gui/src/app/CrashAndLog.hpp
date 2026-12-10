#pragma once

#include <QString>

namespace coollbm::gui {

class CrashAndLog {
public:
    static void initialize(const QString& appName);
    static void shutdown();
    static QString logDirectory();
    static QString crashDirectory();
    static QString currentLogFile();
    static void recordPerfEvent(const QString& category, const QString& name, double elapsedMs, const QString& detail = {});
};

} // namespace coollbm::gui
