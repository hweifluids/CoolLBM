#pragma once

#include <QNetworkAccessManager>
#include <QNetworkReply>
#include <QObject>
#include <QString>

namespace coollbm::gui {

struct UpdateManifestInfo {
    QString currentVersion;
    QString latestVersion;
    bool updateAvailable = false;
    QString downloadUrl;
    QString sha256Expected;
    QString assetName;
    QString publishedAt;
    QString releaseNotes;
};

struct SlotStatusInfo {
    QString activeSlot = QStringLiteral("A");
    QString previousSlot;
    QString activeVersion;
    QString previousVersion;
    QString stagedFilePath;
    bool sha256Verified = false;
    QString authenticodeStatus;
};

class UpdateManager : public QObject {
    Q_OBJECT

public:
    explicit UpdateManager(QObject* parent = nullptr);
    ~UpdateManager() override;

    void checkForUpdates(const QString& feedUrl);
    void downloadAndStage(const UpdateManifestInfo& info, const QString& updatesRoot);
    void cancelActiveRequest();

    static int compareSemVer(const QString& lhs, const QString& rhs);
    static bool parseManifestPayload(const QByteArray& payload,
                                     const QString& currentVersion,
                                     UpdateManifestInfo& out,
                                     QString& error);
    static QString computeFileSha256(const QString& filePath, QString& error);
    static bool verifyAuthenticodeSignature(const QString& filePath, QString& statusOut);
    static bool stageVerifiedPackageToABSlot(const QString& downloadedFilePath,
                                             const QString& version,
                                             const QString& expectedSha256,
                                             const QString& updatesRoot,
                                             SlotStatusInfo& slotOut,
                                             QString& error);
    static SlotStatusInfo readSlotStatus(const QString& updatesRoot);
    static bool rollbackToPreviousSlot(const QString& updatesRoot,
                                       SlotStatusInfo& slotOut,
                                       QString& message);

signals:
    void checkFinished(bool success, const UpdateManifestInfo& info, const QString& error);
    void downloadProgress(qint64 bytesReceived, qint64 bytesTotal);
    void stageFinished(bool success, const SlotStatusInfo& slotInfo, const QString& message);

private:
    QNetworkAccessManager* network_ = nullptr;
    QNetworkReply* activeReply_ = nullptr;
};

} // namespace coollbm::gui
