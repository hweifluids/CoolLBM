#pragma once

#include "model/SimulationModel.hpp"

#include <QLockFile>
#include <QString>
#include <QStringList>

#include <memory>

namespace coollbm::gui {

struct ArchiveLimits {
    int maxEntries = 100000;
    quint64 maxEntryBytes = 64ull * 1024ull * 1024ull * 1024ull;
    quint64 maxTotalBytes = 512ull * 1024ull * 1024ull * 1024ull;
    double maxCompressionRatio = 1000.0;
};

// Native C++/zlib ZIP64 project archive (.clbm) with path-traversal guards,
// zip-bomb bounds, atomic QSaveFile commits, marker-owned cache workspaces,
// and QLockFile multi-instance locking.
class ProjectArchive {
public:
    static bool packDirectory(const QString& sourceDir,
                              const QString& archivePath,
                              const QStringList& excludedRelPrefixes,
                              QString& error);

    static bool unpackArchive(const QString& archivePath,
                              const QString& destinationDir,
                              QString& error,
                              const ArchiveLimits& limits = ArchiveLimits{});

    static bool saveProject(const QString& archivePath,
                            const SimulationModel& model,
                            const QString& workspaceDir,
                            QString& error);

    static bool loadProject(const QString& archivePath,
                            const QString& cacheRootOverride,
                            SimulationModel& modelOut,
                            QString& extractedWorkspaceOut,
                            std::unique_ptr<QLockFile>& lockOut,
                            QString& error);

    static QString createOwnedCacheDirectory(const QString& archivePath,
                                             const QString& cacheRootOverride,
                                             QString& error);
    static bool hasValidOwnershipMarker(const QString& dirPath);
    static bool removeOwnedCacheDirectory(const QString& dirPath);

    static std::unique_ptr<QLockFile> acquireProjectLock(const QString& archivePath, QString& error);
};

} // namespace coollbm::gui
