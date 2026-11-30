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
                const QString tag = (e.category == QStringLiteral("time_average"))
                    ? QStringLiteral("Avg")
                    : (e.category == QStringLiteral("snapshot") ? QStringLiteral("Snap") : QStringLiteral("Step"));
                e.displayLabel = QStringLiteral("%1 %2 (%3)")
                    .arg(tag).arg(e.step).arg(e.format.toUpper());
                seenPaths.insert(abs.toLower());
                entries_.push_back(std::move(e));
            }
        }
    }

    // 2. Fallback filesystem discovery for any extra VTK / VTKHDF / VTP / CSV artifacts
    static const QRegularExpression stepRe(QStringLiteral("(\\d{4,})"));
    QDirIterator it(rootDir_, QDir::Files, QDirIterator::Subdirectories);
    while (it.hasNext()) {
        const QString abs = QDir::cleanPath(it.next());
        if (seenPaths.contains(abs.toLower())) continue;
        const QFileInfo fi(abs);
        const QString ext = fi.suffix().toLower();
        if (ext != "vtk" && ext != "vtkhdf" && ext != "vti" && ext != "vtu" && ext != "vtp" && ext != "vts" && ext != "csv") {
            continue;
        }
        ResultEntry e;
        e.absolutePath = abs;
        e.format = ext;
        const QString lowerName = fi.fileName().toLower();
        if (ext == "vtp" || abs.toLower().contains("/particles/")) {
            e.category = QStringLiteral("particles");
        } else if (ext == "csv") {
            e.category = lowerName.contains("diag") ? QStringLiteral("diagnostics_csv") : QStringLiteral("probe_csv");
        } else if (lowerName.contains("_avg")) {
            e.category = QStringLiteral("time_average");
        } else {
            e.category = QStringLiteral("instantaneous");
        }
        const auto m = stepRe.match(fi.baseName());
        if (m.hasMatch()) e.step = m.captured(1).toULongLong();
        e.displayLabel = QStringLiteral("[%1] %2").arg(e.category, fi.fileName());
        entries_.push_back(std::move(e));
    }

    std::sort(entries_.begin(), entries_.end(), [](const ResultEntry& a, const ResultEntry& b) {
        if (a.step != b.step) return a.step < b.step;
        return a.displayLabel < b.displayLabel;
    });
    return !entries_.isEmpty();
}

QVector<ResultEntry> ResultCatalog::fieldEntries() const {
    QVector<ResultEntry> out;
    for (const auto& e : entries_) {
        if (e.category == "instantaneous" || e.category == "snapshot" || e.category == "time_average") {
            if (e.format == "vtk" || e.format == "vtkhdf" || e.format == "vti" || e.format == "vtu" || e.format == "vts") {
                out.push_back(e);
            }
        }
    }
    return out;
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

} // namespace coollbm::gui
