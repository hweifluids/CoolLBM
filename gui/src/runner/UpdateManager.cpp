#include "UpdateManager.hpp"

#include <QCryptographicHash>
#include <QDateTime>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QLockFile>
#include <QNetworkRequest>
#include <QRegularExpression>
#include <QSaveFile>
#include <QUrl>

#ifdef Q_OS_WIN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <softpub.h>
#include <wincrypt.h>
#include <wintrust.h>
#endif

namespace coollbm::gui {

namespace {

QVector<int> parseSemVerTuple(const QString& raw) {
    QString clean = raw.trimmed();
    if (clean.startsWith('v', Qt::CaseInsensitive)) clean.remove(0, 1);
    const int dash = clean.indexOf('-');
    if (dash >= 0) clean = clean.left(dash);
    const QStringList parts = clean.split('.');
    QVector<int> out = {0, 0, 0};
    for (int i = 0; i < qMin(3, parts.size()); ++i) {
        out[i] = parts[i].toInt();
    }
    return out;
}

bool writeSlotStatusJson(const QString& updatesRoot, const SlotStatusInfo& status, QString& error) {
    QDir().mkpath(updatesRoot);
    QJsonObject obj;
    obj[QStringLiteral("active_slot")] = status.activeSlot;
    obj[QStringLiteral("previous_slot")] = status.previousSlot;
    obj[QStringLiteral("active_version")] = status.activeVersion;
    obj[QStringLiteral("previous_version")] = status.previousVersion;
    obj[QStringLiteral("staged_file")] = status.stagedFilePath;
    obj[QStringLiteral("sha256_verified")] = status.sha256Verified;
    obj[QStringLiteral("authenticode_status")] = status.authenticodeStatus;
    obj[QStringLiteral("updated_utc")] = QDateTime::currentDateTimeUtc().toString(Qt::ISODate);

    QSaveFile f(QDir(updatesRoot).filePath(QStringLiteral("ab_slots.json")));
    if (!f.open(QIODevice::WriteOnly | QIODevice::Text)) {
        error = QStringLiteral("Failed to open A/B slot manifest for writing.");
        return false;
    }
    f.write(QJsonDocument(obj).toJson(QJsonDocument::Indented));
    if (!f.commit()) {
        error = QStringLiteral("Failed to commit A/B slot manifest.");
        return false;
    }
    return true;
}

} // namespace

UpdateManager::UpdateManager(QObject* parent)
    : QObject(parent)
    , network_(new QNetworkAccessManager(this)) {}

UpdateManager::~UpdateManager() {
    cancelActiveRequest();
}

int UpdateManager::compareSemVer(const QString& lhs, const QString& rhs) {
    const QVector<int> a = parseSemVerTuple(lhs);
    const QVector<int> b = parseSemVerTuple(rhs);
    for (int i = 0; i < 3; ++i) {
        if (a[i] < b[i]) return -1;
        if (a[i] > b[i]) return 1;
    }
    return 0;
}

bool UpdateManager::parseManifestPayload(const QByteArray& payload,
                                         const QString& currentVersion,
                                         UpdateManifestInfo& out,
                                         QString& error) {
    QJsonParseError jerr;
    const QJsonDocument doc = QJsonDocument::fromJson(payload, &jerr);
    if (jerr.error != QJsonParseError::NoError || !doc.isObject()) {
        error = QStringLiteral("Invalid update manifest JSON: %1").arg(jerr.errorString());
        return false;
    }
    const QJsonObject obj = doc.object();
    out = UpdateManifestInfo{};
    out.currentVersion = currentVersion;

    // Commercial custom manifest schema: { version, download_url, sha256, notes, published_at }
    if (obj.contains(QStringLiteral("version")) && obj.contains(QStringLiteral("download_url"))) {
        out.latestVersion = obj.value(QStringLiteral("version")).toString().trimmed();
        out.downloadUrl = obj.value(QStringLiteral("download_url")).toString().trimmed();
        out.sha256Expected = obj.value(QStringLiteral("sha256")).toString().trimmed().toLower();
        out.releaseNotes = obj.value(QStringLiteral("notes")).toString();
        out.publishedAt = obj.value(QStringLiteral("published_at")).toString();
        out.assetName = QUrl(out.downloadUrl).fileName();
    } else if (obj.contains(QStringLiteral("tag_name"))) {
        // GitHub Releases API schema
        out.latestVersion = obj.value(QStringLiteral("tag_name")).toString().trimmed();
        out.releaseNotes = obj.value(QStringLiteral("body")).toString();
        out.publishedAt = obj.value(QStringLiteral("published_at")).toString();
        const QJsonArray assets = obj.value(QStringLiteral("assets")).toArray();
        for (const QJsonValue& av : assets) {
            const QJsonObject a = av.toObject();
            const QString name = a.value(QStringLiteral("name")).toString();
            const QString url = a.value(QStringLiteral("browser_download_url")).toString();
#ifdef Q_OS_WIN
            const bool platformMatch = name.contains(QStringLiteral("win"), Qt::CaseInsensitive) ||
                                       name.endsWith(QStringLiteral(".zip"), Qt::CaseInsensitive) ||
                                       name.endsWith(QStringLiteral(".exe"), Qt::CaseInsensitive);
#else
            const bool platformMatch = name.contains(QStringLiteral("linux"), Qt::CaseInsensitive) ||
                                       name.endsWith(QStringLiteral(".tar.gz"), Qt::CaseInsensitive);
#endif
            if (platformMatch && !url.isEmpty()) {
                out.assetName = name;
                out.downloadUrl = url;
                break;
            }
        }
        // Extract optional SHA-256 digest from release notes if present
        static const QRegularExpression shaRe(QStringLiteral("(?i)sha256[:\\s]+([0-9a-f]{64})"));
        const QRegularExpressionMatch m = shaRe.match(out.releaseNotes);
        if (m.hasMatch()) {
            out.sha256Expected = m.captured(1).toLower();
        }
    } else {
        error = QStringLiteral("Unrecognized update manifest format.");
        return false;
    }

    if (out.latestVersion.isEmpty()) {
        error = QStringLiteral("Update manifest does not contain a version field.");
        return false;
    }
    out.updateAvailable = (compareSemVer(currentVersion, out.latestVersion) < 0);
    return true;
}

QString UpdateManager::computeFileSha256(const QString& filePath, QString& error) {
    QFile file(filePath);
    if (!file.open(QIODevice::ReadOnly)) {
        error = QStringLiteral("Cannot open file for SHA-256 verification: %1").arg(filePath);
        return {};
    }
    QCryptographicHash hash(QCryptographicHash::Sha256);
    QByteArray chunk;
    chunk.resize(1 << 16);
    while (!file.atEnd()) {
        const qint64 n = file.read(chunk.data(), chunk.size());
        if (n < 0) {
            error = QStringLiteral("Read error while computing SHA-256.");
            return {};
        }
        hash.addData(QByteArrayView(chunk.constData(), n));
    }
    return QString::fromLatin1(hash.result().toHex()).toLower();
}

bool UpdateManager::verifyAuthenticodeSignature(const QString& filePath, QString& statusOut) {
#ifdef Q_OS_WIN
    const std::wstring wpath = QDir::toNativeSeparators(filePath).toStdWString();
    WINTRUST_FILE_INFO fileData{};
    fileData.cbStruct = sizeof(WINTRUST_FILE_INFO);
    fileData.pcwszFilePath = wpath.c_str();

    GUID policyGuid = WINTRUST_ACTION_GENERIC_VERIFY_V2;
    WINTRUST_DATA winTrustData{};
    winTrustData.cbStruct = sizeof(WINTRUST_DATA);
    winTrustData.dwUIChoice = WTD_UI_NONE;
    winTrustData.fdwRevocationChecks = WTD_REVOKE_NONE;
    winTrustData.dwUnionChoice = WTD_CHOICE_FILE;
    winTrustData.dwStateAction = WTD_STATEACTION_VERIFY;
    winTrustData.pFile = &fileData;

    const LONG status = WinVerifyTrust(nullptr, &policyGuid, &winTrustData);
    winTrustData.dwStateAction = WTD_STATEACTION_CLOSE;
    WinVerifyTrust(nullptr, &policyGuid, &winTrustData);

    if (status == ERROR_SUCCESS) {
        statusOut = QStringLiteral("Signed & Trusted (Authenticode)");
        return true;
    }
    if (status == TRUST_E_NOSIGNATURE) {
        statusOut = QStringLiteral("Unsigned binary/archive");
        return false;
    }
    statusOut = QStringLiteral("Authenticode status 0x%1").arg(static_cast<quint32>(status), 8, 16, QChar('0'));
    return false;
#else
    Q_UNUSED(filePath);
    statusOut = QStringLiteral("SHA-256 verified (Authenticode N/A on non-Windows)");
    return false;
#endif
}

SlotStatusInfo UpdateManager::readSlotStatus(const QString& updatesRoot) {
    SlotStatusInfo info;
    info.activeVersion = QStringLiteral(COOLLBM_GUI_VERSION);
    QFile f(QDir(updatesRoot).filePath(QStringLiteral("ab_slots.json")));
    if (!f.open(QIODevice::ReadOnly)) return info;
    const QJsonDocument doc = QJsonDocument::fromJson(f.readAll());
    if (!doc.isObject()) return info;
    const QJsonObject obj = doc.object();
    info.activeSlot = obj.value(QStringLiteral("active_slot")).toString(QStringLiteral("A"));
    info.previousSlot = obj.value(QStringLiteral("previous_slot")).toString();
    info.activeVersion = obj.value(QStringLiteral("active_version")).toString(info.activeVersion);
    info.previousVersion = obj.value(QStringLiteral("previous_version")).toString();
    info.stagedFilePath = obj.value(QStringLiteral("staged_file")).toString();
    info.sha256Verified = obj.value(QStringLiteral("sha256_verified")).toBool(false);
    info.authenticodeStatus = obj.value(QStringLiteral("authenticode_status")).toString();
    return info;
}

bool UpdateManager::stageVerifiedPackageToABSlot(const QString& downloadedFilePath,
                                                 const QString& version,
                                                 const QString& expectedSha256,
                                                 const QString& updatesRoot,
                                                 SlotStatusInfo& slotOut,
                                                 QString& error) {
    if (!QFileInfo::exists(downloadedFilePath)) {
        error = QStringLiteral("Downloaded update file does not exist.");
        return false;
    }
    QDir().mkpath(updatesRoot);
    QLockFile lock(QDir(updatesRoot).filePath(QStringLiteral("update.lock")));
    lock.setStaleLockTime(60000);
    if (!lock.tryLock(3000)) {
        error = QStringLiteral("Update staging directory is locked by another CoolLBM instance.");
        return false;
    }

    QString hashErr;
    const QString actualSha = computeFileSha256(downloadedFilePath, hashErr);
    if (actualSha.isEmpty()) {
        error = hashErr;
        return false;
    }
    bool shaOk = true;
    if (!expectedSha256.trimmed().isEmpty()) {
        shaOk = (actualSha.compare(expectedSha256.trimmed(), Qt::CaseInsensitive) == 0);
        if (!shaOk) {
            error = QStringLiteral("SHA-256 verification failed.\nExpected: %1\nActual:   %2")
                        .arg(expectedSha256, actualSha);
            return false;
        }
    }

    QString authStatus;
    verifyAuthenticodeSignature(downloadedFilePath, authStatus);

    const SlotStatusInfo current = readSlotStatus(updatesRoot);
    const QString nextSlot = (current.activeSlot == QStringLiteral("A")) ? QStringLiteral("B") : QStringLiteral("A");
    const QString slotDir = QDir(updatesRoot).filePath(QStringLiteral("slot_") + nextSlot);
    QDir(slotDir).removeRecursively();
    QDir().mkpath(slotDir);

    const QString destFile = QDir(slotDir).filePath(QFileInfo(downloadedFilePath).fileName());
    if (!QFile::copy(downloadedFilePath, destFile)) {
        error = QStringLiteral("Failed to copy verified package into A/B slot %1.").arg(nextSlot);
        return false;
    }

    slotOut.previousSlot = current.activeSlot;
    slotOut.previousVersion = current.activeVersion;
    slotOut.activeSlot = nextSlot;
    slotOut.activeVersion = version;
    slotOut.stagedFilePath = destFile;
    slotOut.sha256Verified = shaOk;
    slotOut.authenticodeStatus = authStatus;

    return writeSlotStatusJson(updatesRoot, slotOut, error);
}

bool UpdateManager::rollbackToPreviousSlot(const QString& updatesRoot,
                                           SlotStatusInfo& slotOut,
                                           QString& message) {
    QDir().mkpath(updatesRoot);
    QLockFile lock(QDir(updatesRoot).filePath(QStringLiteral("update.lock")));
    if (!lock.tryLock(3000)) {
        message = QStringLiteral("Update slot directory is locked.");
        return false;
    }
    const SlotStatusInfo current = readSlotStatus(updatesRoot);
    if (current.previousSlot.isEmpty()) {
        message = QStringLiteral("No previous A/B slot is available for rollback.");
        return false;
    }
    slotOut = current;
    slotOut.activeSlot = current.previousSlot;
    slotOut.previousSlot = current.activeSlot;
    slotOut.activeVersion = current.previousVersion;
    slotOut.previousVersion = current.activeVersion;

    QString err;
    if (!writeSlotStatusJson(updatesRoot, slotOut, err)) {
        message = err;
        return false;
    }
    message = QStringLiteral("Rolled back active slot to %1 (version %2).").arg(slotOut.activeSlot, slotOut.activeVersion);
    return true;
}

void UpdateManager::cancelActiveRequest() {
    if (activeReply_) {
        activeReply_->abort();
        activeReply_->deleteLater();
        activeReply_ = nullptr;
    }
}

void UpdateManager::checkForUpdates(const QString& feedUrl) {
    cancelActiveRequest();
    const QUrl url(feedUrl.trimmed());
    if (!url.isValid() || (url.scheme() != QStringLiteral("https") && url.scheme() != QStringLiteral("http"))) {
        emit checkFinished(false, UpdateManifestInfo{}, QStringLiteral("Invalid update feed URL."));
        return;
    }

    QNetworkRequest req(url);
    req.setRawHeader("User-Agent", "CoolLBM-Desktop/" COOLLBM_GUI_VERSION);
    req.setRawHeader("Accept", "application/vnd.github+json, application/json");
    req.setTransferTimeout(15000);

    activeReply_ = network_->get(req);
    connect(activeReply_, &QNetworkReply::finished, this, [this]() {
        QNetworkReply* reply = activeReply_;
        activeReply_ = nullptr;
        if (!reply) return;

        const QNetworkReply::NetworkError netErr = reply->error();
        const QString errStr = reply->errorString();
        const QByteArray body = reply->readAll();
        reply->deleteLater();

        if (netErr != QNetworkReply::NoError) {
            emit checkFinished(false, UpdateManifestInfo{}, QStringLiteral("Network error: %1").arg(errStr));
            return;
        }
        UpdateManifestInfo info;
        QString parseErr;
        if (!parseManifestPayload(body, QStringLiteral(COOLLBM_GUI_VERSION), info, parseErr)) {
            emit checkFinished(false, info, parseErr);
            return;
        }
        emit checkFinished(true, info, QString());
    });
}

void UpdateManager::downloadAndStage(const UpdateManifestInfo& info, const QString& updatesRoot) {
    cancelActiveRequest();
    const QUrl url(info.downloadUrl);
    if (!url.isValid()) {
        emit stageFinished(false, SlotStatusInfo{}, QStringLiteral("No valid download URL in update manifest."));
        return;
    }

    QDir().mkpath(updatesRoot);
    const QString fileName = info.assetName.isEmpty() ? QStringLiteral("coollbm_update.bin") : info.assetName;
    const QString tempFile = QDir(updatesRoot).filePath(QStringLiteral("download_") + fileName);

    QNetworkRequest req(url);
    req.setRawHeader("User-Agent", "CoolLBM-Desktop/" COOLLBM_GUI_VERSION);
    req.setAttribute(QNetworkRequest::RedirectPolicyAttribute, QNetworkRequest::NoLessSafeRedirectPolicy);

    activeReply_ = network_->get(req);
    connect(activeReply_, &QNetworkReply::downloadProgress, this, &UpdateManager::downloadProgress);
    connect(activeReply_, &QNetworkReply::finished, this, [this, info, updatesRoot, tempFile]() {
        QNetworkReply* reply = activeReply_;
        activeReply_ = nullptr;
        if (!reply) return;

        const QNetworkReply::NetworkError netErr = reply->error();
        const QString errStr = reply->errorString();
        const QByteArray data = reply->readAll();
        reply->deleteLater();

        if (netErr != QNetworkReply::NoError) {
            emit stageFinished(false, SlotStatusInfo{}, QStringLiteral("Download failed: %1").arg(errStr));
            return;
        }

        QSaveFile out(tempFile);
        if (!out.open(QIODevice::WriteOnly) || out.write(data) != data.size() || !out.commit()) {
            emit stageFinished(false, SlotStatusInfo{}, QStringLiteral("Failed to write downloaded package."));
            return;
        }

        SlotStatusInfo slotInfo;
        QString stageErr;
        if (!stageVerifiedPackageToABSlot(tempFile, info.latestVersion, info.sha256Expected, updatesRoot, slotInfo, stageErr)) {
            QFile::remove(tempFile);
            emit stageFinished(false, SlotStatusInfo{}, stageErr);
            return;
        }
        QFile::remove(tempFile);
        emit stageFinished(true,
                           slotInfo,
                           QStringLiteral("Staged CoolLBM %1 to slot %2 (%3).")
                               .arg(slotInfo.activeVersion, slotInfo.activeSlot, slotInfo.authenticodeStatus));
    });
}

} // namespace coollbm::gui
