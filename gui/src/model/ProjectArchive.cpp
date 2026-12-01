#include "ProjectArchive.hpp"

#include <QCryptographicHash>
#include <QDataStream>
#include <QDateTime>
#include <QDir>
#include <QDirIterator>
#include <QFile>
#include <QFileInfo>
#include <QJsonDocument>
#include <QSaveFile>
#include <QStandardPaths>

#include <zlib.h>

#include <array>
#include <cstring>
#include <vector>

namespace coollbm::gui {

namespace {

constexpr quint32 kSigLocalHeader = 0x04034b50u;
constexpr quint32 kSigCentralDir  = 0x02014b50u;
constexpr quint32 kSigZip64Eocd   = 0x06064b50u;
constexpr quint32 kSigZip64Loc    = 0x07064b50u;
constexpr quint32 kSigEocd        = 0x06054b50u;
constexpr quint16 kZip64ExtraId   = 0x0001u;
constexpr quint16 kMethodStore    = 0u;
constexpr quint16 kMethodDeflate  = 8u;
constexpr char kOwnerMarkerName[] = ".coollbm_cache_owner";
constexpr char kOwnerMarkerMagic[] = "COOLLBM_CACHE_WORKSPACE_V1\n";

void appendU16(QByteArray& buf, quint16 v) {
    char b[2] = { static_cast<char>(v & 0xFFu), static_cast<char>((v >> 8u) & 0xFFu) };
    buf.append(b, 2);
}
void appendU32(QByteArray& buf, quint32 v) {
    char b[4] = {
        static_cast<char>(v & 0xFFu), static_cast<char>((v >> 8u) & 0xFFu),
        static_cast<char>((v >> 16u) & 0xFFu), static_cast<char>((v >> 24u) & 0xFFu)
    };
    buf.append(b, 4);
}
void appendU64(QByteArray& buf, quint64 v) {
    appendU32(buf, static_cast<quint32>(v & 0xFFFFFFFFull));
    appendU32(buf, static_cast<quint32>((v >> 32u) & 0xFFFFFFFFull));
}

quint16 readU16(const uchar* p) {
    return static_cast<quint16>(p[0]) | (static_cast<quint16>(p[1]) << 8u);
}
quint32 readU32(const uchar* p) {
    return static_cast<quint32>(p[0]) | (static_cast<quint32>(p[1]) << 8u) |
           (static_cast<quint32>(p[2]) << 16u) | (static_cast<quint32>(p[3]) << 24u);
}
quint64 readU64(const uchar* p) {
    return static_cast<quint64>(readU32(p)) | (static_cast<quint64>(readU32(p + 4)) << 32u);
}

bool isSafeArchivePath(const QString& rel) {
    if (rel.isEmpty() || rel.startsWith('/') || rel.startsWith('\\')) return false;
    if (rel.contains(':')) return false;
    const QString norm = QString(rel).replace('\\', '/');
    const QStringList parts = norm.split('/', Qt::SkipEmptyParts);
    if (parts.isEmpty()) return false;
    for (const QString& part : parts) {
        if (part == "." || part == "..") return false;
    }
    return true;
}

bool deflateBuffer(const QByteArray& raw, QByteArray& compressed) {
    z_stream zs{};
    if (deflateInit2(&zs, Z_DEFAULT_COMPRESSION, Z_DEFLATED, -MAX_WBITS, 8, Z_DEFAULT_STRATEGY) != Z_OK) {
        return false;
    }
    zs.next_in = reinterpret_cast<Bytef*>(const_cast<char*>(raw.data()));
    zs.avail_in = static_cast<uInt>(raw.size());
    compressed.clear();
    std::array<char, 65536> outBuf{};
    int ret = Z_OK;
    do {
        zs.next_out = reinterpret_cast<Bytef*>(outBuf.data());
        zs.avail_out = static_cast<uInt>(outBuf.size());
        ret = deflate(&zs, Z_FINISH);
        if (ret == Z_STREAM_ERROR) {
            deflateEnd(&zs);
            return false;
        }
        const std::size_t have = outBuf.size() - zs.avail_out;
        if (have > 0) compressed.append(outBuf.data(), static_cast<qsizetype>(have));
    } while (zs.avail_out == 0);
    deflateEnd(&zs);
    return ret == Z_STREAM_END;
}

bool inflateBuffer(const uchar* src, const quint64 srcLen, const quint64 expectedLen, QByteArray& out) {
    z_stream zs{};
    if (inflateInit2(&zs, -MAX_WBITS) != Z_OK) return false;
    out.clear();
    if (expectedLen < 256ull * 1024ull * 1024ull) {
        out.reserve(static_cast<qsizetype>(expectedLen));
    }
    zs.next_in = const_cast<Bytef*>(reinterpret_cast<const Bytef*>(src));
    zs.avail_in = static_cast<uInt>(srcLen);
    std::array<char, 65536> buf{};
    int ret = Z_OK;
    do {
        zs.next_out = reinterpret_cast<Bytef*>(buf.data());
        zs.avail_out = static_cast<uInt>(buf.size());
        ret = inflate(&zs, Z_NO_FLUSH);
        if (ret != Z_OK && ret != Z_STREAM_END) {
            inflateEnd(&zs);
            return false;
        }
        const std::size_t have = buf.size() - zs.avail_out;
        if (have > 0) out.append(buf.data(), static_cast<qsizetype>(have));
    } while (ret != Z_STREAM_END && zs.avail_out == 0);
    inflateEnd(&zs);
    return ret == Z_STREAM_END && static_cast<quint64>(out.size()) == expectedLen;
}

struct CentralEntryRecord {
    QByteArray nameUtf8;
    quint16 method = kMethodDeflate;
    quint32 crc = 0u;
    quint64 compSize = 0u;
    quint64 uncompSize = 0u;
    quint64 localOffset = 0u;
};

} // namespace

bool ProjectArchive::packDirectory(const QString& sourceDir,
                                   const QString& archivePath,
                                   const QStringList& excludedRelPrefixes,
                                   QString& error) {
    const QDir root(sourceDir);
    if (!root.exists()) {
        error = QStringLiteral("Source directory does not exist: %1").arg(sourceDir);
        return false;
    }

    QFileInfo targetInfo(archivePath);
    QDir().mkpath(targetInfo.absolutePath());

    QSaveFile out(archivePath);
    if (!out.open(QIODevice::WriteOnly)) {
        error = QStringLiteral("Cannot open archive for writing: %1 (%2)").arg(archivePath, out.errorString());
        return false;
    }

    std::vector<CentralEntryRecord> central;
    quint64 offset = 0u;

    QDirIterator it(sourceDir, QDir::Files | QDir::NoSymLinks, QDirIterator::Subdirectories);
    while (it.hasNext()) {
        const QString absFile = it.next();
        const QString rel = QDir::fromNativeSeparators(root.relativeFilePath(absFile));
        if (rel == QLatin1String(kOwnerMarkerName) || rel.endsWith(QStringLiteral("/") + kOwnerMarkerName)) {
            continue;
        }
        bool excluded = false;
        for (const QString& pfx : excludedRelPrefixes) {
            if (!pfx.isEmpty() && (rel == pfx || rel.startsWith(pfx + "/"))) {
                excluded = true;
                break;
            }
        }
        if (excluded) continue;
        if (!isSafeArchivePath(rel)) continue;

        QFile in(absFile);
        if (!in.open(QIODevice::ReadOnly)) {
            error = QStringLiteral("Failed reading project file '%1': %2").arg(rel, in.errorString());
            out.cancelWriting();
            return false;
        }
        const QByteArray raw = in.readAll();
        in.close();

        const quint32 crcVal = static_cast<quint32>(
            crc32(0u, reinterpret_cast<const Bytef*>(raw.constData()), static_cast<uInt>(raw.size())));
        QByteArray payload;
        quint16 method = kMethodDeflate;
        if (raw.isEmpty() || !deflateBuffer(raw, payload) || payload.size() >= raw.size()) {
            payload = raw;
            method = kMethodStore;
        }

        const QByteArray nameUtf8 = rel.toUtf8();
        const quint64 uncompSize = static_cast<quint64>(raw.size());
        const quint64 compSize = static_cast<quint64>(payload.size());
        const bool needZip64Size = (uncompSize >= 0xFFFFFFFFull || compSize >= 0xFFFFFFFFull);

        QByteArray extra;
        if (needZip64Size) {
            appendU16(extra, kZip64ExtraId);
            appendU16(extra, 16u);
            appendU64(extra, uncompSize);
            appendU64(extra, compSize);
        }

        QByteArray lfh;
        appendU32(lfh, kSigLocalHeader);
        appendU16(lfh, needZip64Size ? 45u : 20u);
        appendU16(lfh, 0x0800u); // UTF-8 filename flag
        appendU16(lfh, method);
        appendU16(lfh, 0u);
        appendU16(lfh, 0u);
        appendU32(lfh, crcVal);
        appendU32(lfh, needZip64Size ? 0xFFFFFFFFu : static_cast<quint32>(compSize));
        appendU32(lfh, needZip64Size ? 0xFFFFFFFFu : static_cast<quint32>(uncompSize));
        appendU16(lfh, static_cast<quint16>(nameUtf8.size()));
        appendU16(lfh, static_cast<quint16>(extra.size()));
        lfh.append(nameUtf8);
        lfh.append(extra);

        CentralEntryRecord rec;
        rec.nameUtf8 = nameUtf8;
        rec.method = method;
        rec.crc = crcVal;
        rec.compSize = compSize;
        rec.uncompSize = uncompSize;
        rec.localOffset = offset;
        central.push_back(std::move(rec));

        if (out.write(lfh) != lfh.size() || out.write(payload) != payload.size()) {
            error = QStringLiteral("Failed writing archive payload: %1").arg(out.errorString());
            out.cancelWriting();
            return false;
        }
        offset += static_cast<quint64>(lfh.size()) + compSize;
    }

    const quint64 centralStart = offset;
    quint64 centralBytes = 0u;
    for (const auto& rec : central) {
        const bool needZip64 = (rec.uncompSize >= 0xFFFFFFFFull || rec.compSize >= 0xFFFFFFFFull || rec.localOffset >= 0xFFFFFFFFull);
        QByteArray extra;
        if (needZip64) {
            QByteArray z64;
            if (rec.uncompSize >= 0xFFFFFFFFull) appendU64(z64, rec.uncompSize);
            if (rec.compSize >= 0xFFFFFFFFull) appendU64(z64, rec.compSize);
            if (rec.localOffset >= 0xFFFFFFFFull) appendU64(z64, rec.localOffset);
            appendU16(extra, kZip64ExtraId);
            appendU16(extra, static_cast<quint16>(z64.size()));
            extra.append(z64);
        }
        QByteArray cdh;
        appendU32(cdh, kSigCentralDir);
        appendU16(cdh, needZip64 ? 45u : 20u);
        appendU16(cdh, needZip64 ? 45u : 20u);
        appendU16(cdh, 0x0800u);
        appendU16(cdh, rec.method);
        appendU16(cdh, 0u);
        appendU16(cdh, 0u);
        appendU32(cdh, rec.crc);
        appendU32(cdh, rec.compSize >= 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<quint32>(rec.compSize));
        appendU32(cdh, rec.uncompSize >= 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<quint32>(rec.uncompSize));
        appendU16(cdh, static_cast<quint16>(rec.nameUtf8.size()));
        appendU16(cdh, static_cast<quint16>(extra.size()));
        appendU16(cdh, 0u);
        appendU16(cdh, 0u);
        appendU16(cdh, 0u);
        appendU32(cdh, 0u);
        appendU32(cdh, rec.localOffset >= 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<quint32>(rec.localOffset));
        cdh.append(rec.nameUtf8);
        cdh.append(extra);

        if (out.write(cdh) != cdh.size()) {
            error = QStringLiteral("Failed writing ZIP central directory.");
            out.cancelWriting();
            return false;
        }
        centralBytes += static_cast<quint64>(cdh.size());
    }

    const quint64 zip64EocdOffset = centralStart + centralBytes;
    const quint64 count = static_cast<quint64>(central.size());

    // Always write ZIP64 EOCD + Locator for full large-project readiness
    QByteArray z64Eocd;
    appendU32(z64Eocd, kSigZip64Eocd);
    appendU64(z64Eocd, 44ull);
    appendU16(z64Eocd, 45u);
    appendU16(z64Eocd, 45u);
    appendU32(z64Eocd, 0u);
    appendU32(z64Eocd, 0u);
    appendU64(z64Eocd, count);
    appendU64(z64Eocd, count);
    appendU64(z64Eocd, centralBytes);
    appendU64(z64Eocd, centralStart);

    QByteArray z64Loc;
    appendU32(z64Loc, kSigZip64Loc);
    appendU32(z64Loc, 0u);
    appendU64(z64Loc, zip64EocdOffset);
    appendU32(z64Loc, 1u);

    QByteArray eocd;
    appendU32(eocd, kSigEocd);
    appendU16(eocd, 0u);
    appendU16(eocd, 0u);
    appendU16(eocd, count >= 0xFFFFu ? 0xFFFFu : static_cast<quint16>(count));
    appendU16(eocd, count >= 0xFFFFu ? 0xFFFFu : static_cast<quint16>(count));
    appendU32(eocd, centralBytes >= 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<quint32>(centralBytes));
    appendU32(eocd, centralStart >= 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<quint32>(centralStart));
    const QByteArray comment("CoolLBM CLBM ZIP64 v1");
    appendU16(eocd, static_cast<quint16>(comment.size()));
    eocd.append(comment);

    if (out.write(z64Eocd) != z64Eocd.size() || out.write(z64Loc) != z64Loc.size() || out.write(eocd) != eocd.size()) {
        error = QStringLiteral("Failed writing ZIP64 trailer.");
        out.cancelWriting();
        return false;
    }
    if (!out.commit()) {
        error = QStringLiteral("Failed atomic commit of archive '%1': %2").arg(archivePath, out.errorString());
        return false;
    }
    return true;
}

bool ProjectArchive::unpackArchive(const QString& archivePath,
                                   const QString& destinationDir,
                                   QString& error,
                                   const ArchiveLimits& limits) {
    QFile file(archivePath);
    if (!file.open(QIODevice::ReadOnly)) {
        error = QStringLiteral("Cannot open project archive '%1': %2").arg(archivePath, file.errorString());
        return false;
    }
    const QByteArray data = file.readAll();
    file.close();
    if (data.size() < 22) {
        error = QStringLiteral("Invalid or truncated .clbm archive.");
        return false;
    }

    const uchar* bytes = reinterpret_cast<const uchar*>(data.constData());
    const qint64 totalSize = data.size();

    // Locate EOCD
    qint64 eocdPos = -1;
    const qint64 minSearch = std::max<qint64>(0, totalSize - 65557);
    for (qint64 pos = totalSize - 22; pos >= minSearch; --pos) {
        if (readU32(bytes + pos) == kSigEocd) {
            eocdPos = pos;
            break;
        }
    }
    if (eocdPos < 0) {
        error = QStringLiteral("Corrupted .clbm archive: missing end-of-central-directory record.");
        return false;
    }

    quint64 entryCount = readU16(bytes + eocdPos + 10);
    quint64 cdSize = readU32(bytes + eocdPos + 12);
    quint64 cdOffset = readU32(bytes + eocdPos + 16);

    // Check for ZIP64 locator right before EOCD
    if (eocdPos >= 20 && readU32(bytes + eocdPos - 20) == kSigZip64Loc) {
        const quint64 z64Off = readU64(bytes + eocdPos - 12);
        if (z64Off + 56 <= static_cast<quint64>(totalSize) && readU32(bytes + z64Off) == kSigZip64Eocd) {
            entryCount = readU64(bytes + z64Off + 32);
            cdSize = readU64(bytes + z64Off + 40);
            cdOffset = readU64(bytes + z64Off + 48);
        }
    }

    if (entryCount > static_cast<quint64>(limits.maxEntries)) {
        error = QStringLiteral("Archive exceeds entry limit (%1).").arg(limits.maxEntries);
        return false;
    }
    if (cdOffset + cdSize > static_cast<quint64>(totalSize)) {
        error = QStringLiteral("Archive central directory extends past end of file.");
        return false;
    }

    QDir().mkpath(destinationDir);
    quint64 totalUnpacked = 0u;
    quint64 cursor = cdOffset;
    for (quint64 i = 0; i < entryCount; ++i) {
        if (cursor + 46 > cdOffset + cdSize || readU32(bytes + cursor) != kSigCentralDir) {
            error = QStringLiteral("Corrupted central directory entry #%1.").arg(i);
            return false;
        }
        const quint16 method = readU16(bytes + cursor + 10);
        const quint32 expectedCrc = readU32(bytes + cursor + 16);
        quint64 compSize = readU32(bytes + cursor + 20);
        quint64 uncompSize = readU32(bytes + cursor + 24);
        const quint16 nameLen = readU16(bytes + cursor + 28);
        const quint16 extraLen = readU16(bytes + cursor + 30);
        const quint16 commentLen = readU16(bytes + cursor + 32);
        quint64 localOffset = readU32(bytes + cursor + 42);

        if (cursor + 46 + nameLen + extraLen + commentLen > cdOffset + cdSize) {
            error = QStringLiteral("Truncated central directory metadata.");
            return false;
        }
        const QString relName = QString::fromUtf8(reinterpret_cast<const char*>(bytes + cursor + 46), nameLen);
        const uchar* extra = bytes + cursor + 46 + nameLen;
        quint16 ep = 0u;
        while (ep + 4u <= extraLen) {
            const quint16 eid = readU16(extra + ep);
            const quint16 esz = readU16(extra + ep + 2);
            if (ep + 4u + esz > extraLen) break;
            if (eid == kZip64ExtraId) {
                quint16 zp = 0u;
                if (uncompSize == 0xFFFFFFFFu && zp + 8 <= esz) { uncompSize = readU64(extra + ep + 4 + zp); zp += 8; }
                if (compSize == 0xFFFFFFFFu && zp + 8 <= esz) { compSize = readU64(extra + ep + 4 + zp); zp += 8; }
                if (localOffset == 0xFFFFFFFFu && zp + 8 <= esz) { localOffset = readU64(extra + ep + 4 + zp); zp += 8; }
            }
            ep += static_cast<quint16>(4u + esz);
        }
        cursor += 46ull + nameLen + extraLen + commentLen;

        if (relName.endsWith('/')) continue;
        if (!isSafeArchivePath(relName)) {
            error = QStringLiteral("Blocked unsafe path in archive: '%1'").arg(relName);
            return false;
        }
        if (uncompSize > limits.maxEntryBytes || totalUnpacked + uncompSize > limits.maxTotalBytes) {
            error = QStringLiteral("Archive entry '%1' exceeds size safety limit.").arg(relName);
            return false;
        }
        if (compSize > 0u && uncompSize > 65536u &&
            (static_cast<double>(uncompSize) / static_cast<double>(compSize)) > limits.maxCompressionRatio) {
            error = QStringLiteral("Archive entry '%1' triggered compression-ratio safety guard.").arg(relName);
            return false;
        }

        if (localOffset + 30 > static_cast<quint64>(totalSize) || readU32(bytes + localOffset) != kSigLocalHeader) {
            error = QStringLiteral("Corrupted local header for '%1'.").arg(relName);
            return false;
        }
        const quint16 lNameLen = readU16(bytes + localOffset + 26);
        const quint16 lExtraLen = readU16(bytes + localOffset + 28);
        const quint64 dataOffset = localOffset + 30ull + lNameLen + lExtraLen;
        if (dataOffset + compSize > static_cast<quint64>(totalSize)) {
            error = QStringLiteral("Truncated payload for '%1'.").arg(relName);
            return false;
        }

        QByteArray unpacked;
        if (method == kMethodStore) {
            unpacked = QByteArray(reinterpret_cast<const char*>(bytes + dataOffset), static_cast<qsizetype>(compSize));
        } else if (method == kMethodDeflate) {
            if (!inflateBuffer(bytes + dataOffset, compSize, uncompSize, unpacked)) {
                error = QStringLiteral("Failed to decompress '%1'.").arg(relName);
                return false;
            }
        } else {
            error = QStringLiteral("Unsupported ZIP compression method %1 for '%2'.").arg(method).arg(relName);
            return false;
        }

        const quint32 actualCrc = static_cast<quint32>(
            crc32(0u, reinterpret_cast<const Bytef*>(unpacked.constData()), static_cast<uInt>(unpacked.size())));
        if (actualCrc != expectedCrc) {
            error = QStringLiteral("CRC32 mismatch while unpacking '%1'.").arg(relName);
            return false;
        }

        const QString targetPath = QDir(destinationDir).filePath(relName);
        QDir().mkpath(QFileInfo(targetPath).absolutePath());
        QFile outFile(targetPath);
        if (!outFile.open(QIODevice::WriteOnly | QIODevice::Truncate)) {
            error = QStringLiteral("Failed to write unpacked file '%1': %2").arg(targetPath, outFile.errorString());
            return false;
        }
        if (outFile.write(unpacked) != unpacked.size()) {
            error = QStringLiteral("Incomplete write for '%1'.").arg(targetPath);
            return false;
        }
        totalUnpacked += uncompSize;
    }
    return true;
}

QString ProjectArchive::createOwnedCacheDirectory(const QString& archivePath,
                                                  const QString& cacheRootOverride,
                                                  QString& error) {
    const QString root = !cacheRootOverride.trimmed().isEmpty()
        ? cacheRootOverride
        : QDir(QStandardPaths::writableLocation(QStandardPaths::AppLocalDataLocation)).filePath("workspaces");
    const QByteArray hash = QCryptographicHash::hash(
        (QFileInfo(archivePath).absoluteFilePath() + "|" + QString::number(QDateTime::currentMSecsSinceEpoch())).toUtf8(),
        QCryptographicHash::Sha256).toHex().left(16);
    const QString dirPath = QDir(root).filePath(QStringLiteral("ws_") + QString::fromLatin1(hash));
    if (!QDir().mkpath(dirPath)) {
        error = QStringLiteral("Failed to create working cache directory: %1").arg(dirPath);
        return {};
    }
    QFile marker(QDir(dirPath).filePath(kOwnerMarkerName));
    if (!marker.open(QIODevice::WriteOnly | QIODevice::Truncate)) {
        error = QStringLiteral("Failed to write workspace ownership marker.");
        return {};
    }
    marker.write(kOwnerMarkerMagic);
    marker.close();
    return dirPath;
}

bool ProjectArchive::hasValidOwnershipMarker(const QString& dirPath) {
    QFile marker(QDir(dirPath).filePath(kOwnerMarkerName));
    if (!marker.open(QIODevice::ReadOnly)) return false;
    return marker.read(64) == QByteArray(kOwnerMarkerMagic);
}

bool ProjectArchive::removeOwnedCacheDirectory(const QString& dirPath) {
    if (dirPath.isEmpty() || !hasValidOwnershipMarker(dirPath)) return false;
    return QDir(dirPath).removeRecursively();
}

std::unique_ptr<QLockFile> ProjectArchive::acquireProjectLock(const QString& archivePath, QString& error) {
    const QFileInfo fi(archivePath);
    const QByteArray key = QCryptographicHash::hash(
        fi.absoluteFilePath().toLower().toUtf8(), QCryptographicHash::Sha256).toHex().left(20);
    const QString lockDir = QDir(QStandardPaths::writableLocation(QStandardPaths::AppLocalDataLocation)).filePath("locks");
    QDir().mkpath(lockDir);
    auto lock = std::make_unique<QLockFile>(QDir(lockDir).filePath(QStringLiteral("clbm_") + QString::fromLatin1(key) + ".lock"));
    lock->setStaleLockTime(0);
    if (!lock->tryLock(100)) {
        qint64 pid = 0;
        QString host, app;
        lock->getLockInfo(&pid, &host, &app);
        error = QStringLiteral("Project '%1' is currently locked by another instance (PID %2 on %3).")
            .arg(fi.fileName()).arg(pid).arg(host);
        return nullptr;
    }
    return lock;
}

bool ProjectArchive::saveProject(const QString& archivePath,
                                 const SimulationModel& model,
                                 const QString& workspaceDir,
                                 QString& error) {
    if (workspaceDir.trimmed().isEmpty()) {
        error = QStringLiteral("Workspace directory is empty.");
        return false;
    }
    QDir().mkpath(workspaceDir);

    // Persist project.json + canonical case.coollbm inside workspace before ZIP64 packing
    {
        QSaveFile jf(QDir(workspaceDir).filePath(QStringLiteral("project.json")));
        if (!jf.open(QIODevice::WriteOnly | QIODevice::Text)) {
            error = QStringLiteral("Failed to write project.json in workspace.");
            return false;
        }
        jf.write(QJsonDocument(model.toJson()).toJson(QJsonDocument::Indented));
        if (!jf.commit()) {
            error = QStringLiteral("Failed to commit project.json.");
            return false;
        }
    }
    {
        std::string deckErr;
        if (!coollbm::generic::write_coollbm_deck_toml(
                model.deck,
                QDir(workspaceDir).filePath(QStringLiteral("case.coollbm")).toStdString(),
                deckErr)) {
            error = QString::fromStdString(deckErr);
            return false;
        }
    }

    const QStringList excluded = {
        QStringLiteral(".coollbm_cache_owner"),
        QStringLiteral(".tx_staging"),
        QStringLiteral(".tx_backup"),
        QStringLiteral(".tx_journals"),
        QStringLiteral(".runs"),
        QStringLiteral(".report_tmp"),
        QStringLiteral(".grid_preview")
    };
    return packDirectory(workspaceDir, archivePath, excluded, error);
}

bool ProjectArchive::loadProject(const QString& archivePath,
                                 const QString& cacheRootOverride,
                                 SimulationModel& modelOut,
                                 QString& extractedWorkspaceOut,
                                 std::unique_ptr<QLockFile>& lockOut,
                                 QString& error) {
    auto lock = acquireProjectLock(archivePath, error);
    if (!lock) return false;

    const QString ws = createOwnedCacheDirectory(archivePath, cacheRootOverride, error);
    if (ws.isEmpty()) return false;

    if (!unpackArchive(archivePath, ws, error)) {
        removeOwnedCacheDirectory(ws);
        return false;
    }

    QFile jf(QDir(ws).filePath(QStringLiteral("project.json")));
    if (!jf.open(QIODevice::ReadOnly)) {
        removeOwnedCacheDirectory(ws);
        error = QStringLiteral("Archive does not contain a valid project.json.");
        return false;
    }
    QJsonParseError jerr;
    const QJsonDocument doc = QJsonDocument::fromJson(jf.readAll(), &jerr);
    if (jerr.error != QJsonParseError::NoError || !doc.isObject()) {
        removeOwnedCacheDirectory(ws);
        error = QStringLiteral("Failed to parse project.json: %1").arg(jerr.errorString());
        return false;
    }
    if (!SimulationModel::fromJson(doc.object(), modelOut, error)) {
        removeOwnedCacheDirectory(ws);
        return false;
    }
    extractedWorkspaceOut = ws;
    lockOut = std::move(lock);
    return true;
}

} // namespace coollbm::gui
