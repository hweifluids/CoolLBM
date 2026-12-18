#include "ResultCatalog.hpp"

#include <QDir>
#include <QDirIterator>
#include <QFile>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QRegularExpression>

#include <algorithm>
#include <cstring>

namespace coollbm::gui {

void ResultCatalog::clear() {
    rootDir_.clear();
    entries_.clear();
}

bool ResultCatalog::loadFromDirectory(const QString& resultsDir) {
    clear();
    rootDir_ = QDir::cleanPath(resultsDir);
    if (!QDir(rootDir_).exists()) return false;

    QSet<QString> seenPaths;

    // Helper to extract nested level tag (_L0, _L1, _L2, _level0, ...) from filename
    static const QRegularExpression levelRe(QStringLiteral("(?:^|[_-])(?:L|level)(\\d+)(?:$|[_.-])"), QRegularExpression::CaseInsensitiveOption);
    auto detectLevel = [&](const QString& pathOrBase) -> int {
        const QString base = QFileInfo(pathOrBase).completeBaseName();
        const auto m = levelRe.match(base);
        if (m.hasMatch()) return m.captured(1).toInt();
        return -1;
    };

    // 1. Parse output_manifest.json (v2) if present
    const QString manifestPath = QDir(rootDir_).filePath("output_manifest.json");
    if (QFileInfo::exists(manifestPath)) {
        QFile f(manifestPath);
        if (f.open(QIODevice::ReadOnly)) {
            const QJsonObject root = QJsonDocument::fromJson(f.readAll()).object();
            const QJsonArray variants = root["variants"].toArray();
            for (const QJsonValue& vv : variants) {
                const QJsonObject vo = vv.toObject();
                const QString rel = vo["path"].toString();
                if (rel.isEmpty()) continue;
                const QString abs = QDir::cleanPath(QDir(rootDir_).filePath(rel));
                if (!QFileInfo::exists(abs)) continue;
                ResultEntry e;
                e.category = vo["category"].toString("instantaneous");
                e.format = vo["format"].toString(QFileInfo(abs).suffix().toLower());
                e.absolutePath = abs;
                e.level = vo.contains("level") ? vo["level"].toInt(-1) : detectLevel(abs);
                e.step = static_cast<std::uint64_t>(vo["step"].toDouble(0.0));
                e.timeS = vo["time_s"].toDouble(0.0);
                const QJsonArray dims = vo["dimensions"].toArray();
                if (dims.size() == 3) {
                    e.dimensions = {
                        static_cast<std::uint32_t>(dims[0].toInt()),
                        static_cast<std::uint32_t>(dims[1].toInt()),
                        static_cast<std::uint32_t>(dims[2].toInt())
                    };
                }
                for (const QJsonValue& qv : vo["quantities"].toArray()) {
                    const QJsonObject qo = qv.toObject();
                    e.quantities.push_back({
                        qo["name"].toString(),
                        qo["association"].toString("point"),
                        qo["components"].toInt(1),
                        qo["unit"].toString()
                    });
                }
                const QString lvlSuffix = (e.level >= 0) ? QStringLiteral(" [L%1]").arg(e.level) : QString();
                if (e.category == QStringLiteral("time_average")) {
                    e.displayLabel = QStringLiteral("Average (Step %1)%2").arg(e.step).arg(lvlSuffix);
                } else if (e.category == QStringLiteral("snapshot")) {
                    e.displayLabel = QStringLiteral("Snapshot (Step %1)%2").arg(e.step).arg(lvlSuffix);
                } else {
                    e.displayLabel = QStringLiteral("Step %1%2").arg(e.step).arg(lvlSuffix);
                }
                seenPaths.insert(abs.toLower());
                entries_.push_back(std::move(e));
            }
        }
    }

    // 2. Fallback filesystem discovery for any extra solution / probe outputs
    static const QRegularExpression stepRe(QStringLiteral("(\\d{4,})"));
    QDirIterator it(rootDir_, QDir::Files, QDirIterator::Subdirectories);
    while (it.hasNext()) {
        const QString abs = QDir::cleanPath(it.next());
        if (abs.contains(QStringLiteral("/.live/"), Qt::CaseInsensitive)) continue;
        if (seenPaths.contains(abs.toLower())) continue;
        const QFileInfo fi(abs);
        const QString ext = fi.suffix().toLower();
        if (ext != "vtk" && ext != "vtkhdf" && ext != "vti" && ext != "vtu" && ext != "vtp" && ext != "vts" && ext != "csv" && ext != "clbmchk") {
            continue;
        }
        ResultEntry e;
        e.absolutePath = abs;
        e.format = ext;
        e.level = detectLevel(abs);
        const QString lowerName = fi.fileName().toLower();
        bool hasHeaderStep = false;
        if (ext == "clbmchk") {
            e.category = QStringLiteral("checkpoint");
            const CheckpointInfo ci = inspectCheckpoint(abs);
            if (ci.valid) {
                e.step = ci.step;
                e.timeS = ci.timeS;
                e.dimensions = ci.baseGrid;
                hasHeaderStep = true;
            }
        } else if (ext == "vtp" || abs.toLower().contains("/particles/")) {
            e.category = QStringLiteral("particles");
        } else if (ext == "csv") {
            if (lowerName.endsWith(QStringLiteral("_monitors.csv")) || abs.toLower().contains(QStringLiteral("/monitors/"))) {
                e.category = QStringLiteral("monitors_csv");
            } else if (abs.toLower().contains(QStringLiteral("/acoustics/"))) {
                if (lowerName.endsWith(QStringLiteral("_acoustics_summary.csv"))) {
                    e.category = QStringLiteral("acoustics_summary_csv");
                } else if (lowerName.endsWith(QStringLiteral("_spectrum.csv"))) {
                    e.category = QStringLiteral("acoustics_spectrum_csv");
                } else if (lowerName.endsWith(QStringLiteral("_oct3.csv"))) {
                    e.category = QStringLiteral("acoustics_oct3_csv");
                } else if (lowerName.contains(QStringLiteral("_fwh_"))) {
                    e.category = QStringLiteral("acoustics_fwh_csv");
                } else {
                    e.category = QStringLiteral("acoustics_mic_csv");
                }
            } else {
                e.category = lowerName.contains("diag") ? QStringLiteral("diagnostics_csv") : QStringLiteral("probe_csv");
            }
        } else if (abs.toLower().contains(QStringLiteral("/acoustics/")) && ext == "vtk") {
            e.category = lowerName.contains(QStringLiteral("fwh_surface"))
                ? QStringLiteral("acoustics_surface_vtk")
                : QStringLiteral("acoustics_field_vtk");
        } else if (lowerName.contains("_avg")) {
            e.category = QStringLiteral("time_average");
        } else {
            e.category = QStringLiteral("instantaneous");
        }
        if (!hasHeaderStep) {
            auto itMatch = stepRe.globalMatch(fi.completeBaseName());
            QRegularExpressionMatch lastMatch;
            while (itMatch.hasNext()) {
                lastMatch = itMatch.next();
            }
            if (lastMatch.hasMatch()) e.step = lastMatch.captured(1).toULongLong();
        }
        const QString lvlSuffix = (e.level >= 0) ? QStringLiteral(" [L%1]").arg(e.level) : QString();
        if (e.category == QStringLiteral("time_average") && e.step > 0) {
            e.displayLabel = QStringLiteral("Average (Step %1)%2").arg(e.step).arg(lvlSuffix);
        } else if (e.step > 0) {
            e.displayLabel = QStringLiteral("Step %1%2").arg(e.step).arg(lvlSuffix);
        } else {
            e.displayLabel = fi.completeBaseName() + lvlSuffix;
        }
        entries_.push_back(std::move(e));
    }

    std::sort(entries_.begin(), entries_.end(), [](const ResultEntry& a, const ResultEntry& b) {
        if (a.step != b.step) return a.step < b.step;
        if (a.level != b.level) return a.level < b.level;
        return a.displayLabel < b.displayLabel;
    });
    return !entries_.isEmpty();
}

QVector<ResultEntry> ResultCatalog::fieldEntries(const int levelFilter) const {
    QVector<ResultEntry> out;
    for (const auto& e : entries_) {
        if (e.category == "instantaneous" || e.category == "snapshot" ||
            e.category == "time_average" || e.category == "acoustics_field_vtk") {
            if (e.format == "vtk" || e.format == "vtkhdf" || e.format == "vti" || e.format == "vtu" || e.format == "vts") {
                if (levelFilter == -2 || e.level == levelFilter) {
                    out.push_back(e);
                }
            }
        }
    }
    return out;
}

QVector<int> ResultCatalog::availableFieldLevels() const {
    QVector<int> lvls;
    for (const auto& e : fieldEntries(-2)) {
        if (e.level >= 0 && !lvls.contains(e.level)) lvls.push_back(e.level);
    }
    std::sort(lvls.begin(), lvls.end());
    return lvls;
}

QVector<ResultEntry> ResultCatalog::particleEntries() const {
    QVector<ResultEntry> out;
    for (const auto& e : entries_) {
        if (e.category == "particles" && (e.format == "vtp" || e.format == "vtk")) out.push_back(e);
    }
    return out;
}

QVector<ResultEntry> ResultCatalog::probeCsvEntries() const {
    QVector<ResultEntry> out;
    for (const auto& e : entries_) {
        if (e.category == "probe_csv" || e.category == "diagnostics_csv") out.push_back(e);
    }
    return out;
}

QVector<ResultEntry> ResultCatalog::acousticsSignalCsvEntries() const {
    QVector<ResultEntry> out;
    for (const auto& e : entries_) {
        if (e.category == "acoustics_mic_csv" || e.category == "acoustics_fwh_csv") out.push_back(e);
    }
    return out;
}

QVector<ResultEntry> ResultCatalog::acousticsSpectrumCsvEntries() const {
    QVector<ResultEntry> out;
    for (const auto& e : entries_) {
        if (e.category == "acoustics_spectrum_csv" || e.category == "acoustics_oct3_csv") out.push_back(e);
    }
    return out;
}

QString ResultCatalog::acousticsSummaryCsvPath() const {
    for (auto it = entries_.crbegin(); it != entries_.crend(); ++it) {
        if (it->category == QStringLiteral("acoustics_summary_csv") && it->format == QStringLiteral("csv")) {
            return it->absolutePath;
        }
    }
    return {};
}

QString ResultCatalog::latestMonitorCsvPath() const {
    for (auto it = entries_.crbegin(); it != entries_.crend(); ++it) {
        if (it->category == QStringLiteral("monitors_csv") && it->format == QStringLiteral("csv")) {
            return it->absolutePath;
        }
    }
    return {};
}

QString ResultCatalog::latestFieldPath() const {
    const auto fields = fieldEntries();
    if (fields.isEmpty()) return {};
    // Prefer VTKHDF/VTK instantaneous or average at highest step
    for (auto it = fields.crbegin(); it != fields.crend(); ++it) {
        if (it->category == "time_average") return it->absolutePath;
    }
    return fields.last().absolutePath;
}

QString ResultCatalog::latestAveragePath() const {
    const auto fields = fieldEntries();
    for (auto it = fields.crbegin(); it != fields.crend(); ++it) {
        if (it->category == "time_average") return it->absolutePath;
    }
    return {};
}

CheckpointInfo ResultCatalog::inspectCheckpoint(const QString& filePath) {
    CheckpointInfo info;
    if (filePath.trimmed().isEmpty()) return info;
    QFile f(filePath);
    if (!f.open(QIODevice::ReadOnly)) return info;

    struct RawHeader {
        char magic[8];
        std::uint32_t version;
        std::uint32_t num_levels;
        std::uint64_t step;
        double time_s;
        std::uint32_t base_nx;
        std::uint32_t base_ny;
        std::uint32_t base_nz;
        std::uint32_t mpi_rank;
        std::uint32_t mpi_size;
        std::uint32_t reserved;
        std::uint64_t reserved2;
    } hdr{};

    if (f.read(reinterpret_cast<char*>(&hdr), static_cast<qint64>(sizeof(hdr))) != static_cast<qint64>(sizeof(hdr))) {
        return info;
    }
    if (std::memcmp(hdr.magic, "CLBMCHK1", 8) != 0 || hdr.version != 1u) {
        return info;
    }
    info.valid = true;
    info.filePath = QDir::cleanPath(filePath);
    info.step = hdr.step;
    info.timeS = hdr.time_s;
    info.baseGrid = {hdr.base_nx, hdr.base_ny, hdr.base_nz};
    info.numLevels = hdr.num_levels;
    return info;
}

CheckpointInfo ResultCatalog::latestCheckpoint() const {
    CheckpointInfo best;
    for (auto it = entries_.crbegin(); it != entries_.crend(); ++it) {
        if (it->category == QStringLiteral("checkpoint") || it->format == QStringLiteral("clbmchk")) {
            const CheckpointInfo ci = inspectCheckpoint(it->absolutePath);
            if (ci.valid && (!best.valid || ci.step >= best.step)) {
                best = ci;
            }
        }
    }
    if (!best.valid && !rootDir_.isEmpty()) {
        const QString direct = QDir(rootDir_).filePath(QStringLiteral("checkpoints/latest.clbmchk"));
        const CheckpointInfo ci = inspectCheckpoint(direct);
        if (ci.valid) best = ci;
    }
    return best;
}

} // namespace coollbm::gui
