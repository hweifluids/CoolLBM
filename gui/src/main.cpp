#include "app/CrashAndLog.hpp"
#include "app/Preferences.hpp"
#include "app/ThemeManager.hpp"
#include "ui/MainWindow.hpp"
#include "ui/StartupSplash.hpp"

#include <QApplication>
#include <QCommandLineParser>
#include <QFileInfo>
#include <QGuiApplication>
#include <QSurfaceFormat>
#include <QTimer>

#include <QVTKOpenGLNativeWidget.h>
#include <vtkOutputWindow.h>

int main(int argc, char* argv[]) {
    bool isOffscreen = false;
    bool selfTest = false;
    QString dumpUiPath;
    QString exportPreviewDir;
    for (int i = 1; i < argc; ++i) {
        const QString arg = QString::fromLocal8Bit(argv[i]);
        if (arg == QStringLiteral("--self-test")) selfTest = true;
        if (arg == QStringLiteral("--dump-ui") && i + 1 < argc) {
            dumpUiPath = QString::fromLocal8Bit(argv[++i]);
        }
        if (arg == QStringLiteral("--export-preview") && i + 1 < argc) {
            exportPreviewDir = QString::fromLocal8Bit(argv[++i]);
        }
        if (arg.contains(QStringLiteral("offscreen"), Qt::CaseInsensitive)) isOffscreen = true;
    }

    if (isOffscreen) {
#ifdef Q_OS_WIN
        if (qEnvironmentVariableIsEmpty("QT_QPA_FONTDIR")) {
            qputenv("QT_QPA_FONTDIR", QByteArray("C:/Windows/Fonts"));
        }
#endif
    } else {
        QSurfaceFormat fmt = QVTKOpenGLNativeWidget::defaultFormat();
        fmt.setSamples(4);
        QSurfaceFormat::setDefaultFormat(fmt);
    }

    QApplication app(argc, argv);
    app.setOrganizationName(QStringLiteral("CoolLBM"));
    app.setApplicationName(QStringLiteral("CoolLBM"));
    app.setApplicationVersion(QStringLiteral(COOLLBM_GUI_VERSION));

    // Suppress noisy VTK popups in commercial desktop UI
    vtkOutputWindow::SetGlobalWarningDisplay(0);

    coollbm::gui::CrashAndLog::initialize(QStringLiteral("CoolLBM"));
    const coollbm::gui::AppPreferences prefs = coollbm::gui::AppPreferences::load();
    coollbm::gui::ThemeManager::apply(app, prefs.themeMode, prefs.fontDensity);

    coollbm::gui::StartupSplash* splash = nullptr;
    if (!isOffscreen && !selfTest && exportPreviewDir.isEmpty()) {
        splash = new coollbm::gui::StartupSplash(prefs.themeMode);
        splash->show();
        splash->setStatus(QStringLiteral("Loading CoolLBM Simulation Workbench..."), 35);
    }

    coollbm::gui::MainWindow window(prefs);
    if (splash) {
        splash->setStatus(QStringLiteral("Initializing VTK 9.3 & Ecosystem Services..."), 85);
    }

    if (selfTest) {
        const int rc = window.runSelfTest(dumpUiPath);
        coollbm::gui::CrashAndLog::shutdown();
        return rc;
    }

    // Open optional .clbm / .coollbm argument
    const QStringList args = app.arguments();
    for (int i = 1; i < args.size(); ++i) {
        if (args[i] == QStringLiteral("--dump-ui") || args[i] == QStringLiteral("--export-preview")) {
            ++i;
            continue;
        }
        if (!args[i].startsWith('-') && QFileInfo::exists(args[i])) {
            window.openPath(args[i]);
            break;
        }
    }

    if (!exportPreviewDir.isEmpty()) {
        const bool ok = window.exportProjectPreviewImages(exportPreviewDir);
        coollbm::gui::CrashAndLog::shutdown();
        return ok ? 0 : 1;
    }

    window.show();
    if (splash) {
        splash->setStatus(QStringLiteral("Ready"), 100);
        splash->close();
        splash->deleteLater();
    }

    const int rc = app.exec();
    coollbm::gui::CrashAndLog::shutdown();
    return rc;
}
