#include "CrashAndLog.hpp"

#include <QDateTime>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QJsonDocument>
#include <QJsonObject>
#include <QMutex>
#include <QStandardPaths>
#include <QTextStream>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <dbghelp.h>
#endif

namespace coollbm::gui {

namespace {

QMutex g_logMutex;
QString g_logDir;
QString g_crashDir;
QString g_logFile;
QString g_perfFile;
QtMessageHandler g_prevHandler = nullptr;

#ifdef _WIN32
LONG WINAPI unhandledExceptionFilter(EXCEPTION_POINTERS* info) {
    if (!g_crashDir.isEmpty()) {
        QDir().mkpath(g_crashDir);
        const QString dumpPath = QDir(g_crashDir).filePath(
            QStringLiteral("CoolLBM_%1.dmp").arg(QDateTime::currentDateTime().toString("yyyyMMdd_HHmmss")));
        const std::wstring wide = dumpPath.toStdWString();
        HANDLE file = CreateFileW(wide.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file != INVALID_HANDLE_VALUE) {
            MINIDUMP_EXCEPTION_INFORMATION mei{};
            mei.ThreadId = GetCurrentThreadId();
            mei.ExceptionPointers = info;
            mei.ClientPointers = FALSE;
            MiniDumpWriteDump(GetCurrentProcess(), GetCurrentProcessId(), file,
                              MiniDumpNormal, info ? &mei : nullptr, nullptr, nullptr);
            CloseHandle(file);
        }

        // Write human-readable stack trace alongside minidump
        if (info && info->ContextRecord) {
            const QString txtPath = QDir(g_crashDir).filePath(QStringLiteral("last_crash_trace.txt"));
            QFile tf(txtPath);
            if (tf.open(QIODevice::WriteOnly | QIODevice::Truncate | QIODevice::Text)) {
                QTextStream ts(&tf);
                ts << "ExceptionCode: 0x" << QString::number(info->ExceptionRecord->ExceptionCode, 16)
                   << " Address: 0x" << QString::number(reinterpret_cast<quintptr>(info->ExceptionRecord->ExceptionAddress), 16) << "\n";
                HANDLE proc = GetCurrentProcess();
                SymSetOptions(SYMOPT_UNDNAME | SYMOPT_DEFERRED_LOADS);
                SymInitialize(proc, nullptr, TRUE);
                CONTEXT ctx = *info->ContextRecord;
                STACKFRAME64 frame{};
                frame.AddrPC.Offset = ctx.Rip;
                frame.AddrPC.Mode = AddrModeFlat;
                frame.AddrFrame.Offset = ctx.Rbp;
                frame.AddrFrame.Mode = AddrModeFlat;
                frame.AddrStack.Offset = ctx.Rsp;
                frame.AddrStack.Mode = AddrModeFlat;
                char symBuf[sizeof(SYMBOL_INFO) + 512]{};
                auto* sym = reinterpret_cast<SYMBOL_INFO*>(symBuf);
                sym->SizeOfStruct = sizeof(SYMBOL_INFO);
                sym->MaxNameLen = 511;
                for (int depth = 0; depth < 32; ++depth) {
                    if (!StackWalk64(IMAGE_FILE_MACHINE_AMD64, proc, GetCurrentThread(), &frame,
                                     &ctx, nullptr, SymFunctionTableAccess64, SymGetModuleBase64, nullptr)) {
                        break;
                    }
                    if (frame.AddrPC.Offset == 0) break;
                    DWORD64 disp = 0;
                    IMAGEHLP_MODULE64 mod{};
                    mod.SizeOfStruct = sizeof(mod);
                    const char* modName = SymGetModuleInfo64(proc, frame.AddrPC.Offset, &mod) ? mod.ModuleName : "?";
                    if (SymFromAddr(proc, frame.AddrPC.Offset, &disp, sym)) {
                        ts << "#" << depth << " " << modName << "!" << sym->Name << " +0x" << QString::number(disp, 16) << "\n";
                    } else {
                        ts << "#" << depth << " " << modName << "!0x" << QString::number(frame.AddrPC.Offset, 16) << "\n";
                    }
                }
                SymCleanup(proc);
            }
        }
    }
    return EXCEPTION_EXECUTE_HANDLER;
}
#endif

void rotateIfNeeded(const QString& path) {
    constexpr qint64 kMaxBytes = 5ll * 1024ll * 1024ll;
    QFileInfo fi(path);
    if (!fi.exists() || fi.size() < kMaxBytes) return;
    QFile::remove(path + ".2");
    QFile::rename(path + ".1", path + ".2");
    QFile::rename(path, path + ".1");
}

void qtLogSink(const QtMsgType type, const QMessageLogContext& ctx, const QString& msg) {
    const char* lvl = "INFO";
    switch (type) {
    case QtDebugMsg: lvl = "DEBUG"; break;
    case QtInfoMsg: lvl = "INFO"; break;
    case QtWarningMsg: lvl = "WARN"; break;
    case QtCriticalMsg: lvl = "CRIT"; break;
    case QtFatalMsg: lvl = "FATAL"; break;
    }
    {
        QMutexLocker lock(&g_logMutex);
        if (!g_logFile.isEmpty()) {
            rotateIfNeeded(g_logFile);
            QFile f(g_logFile);
            if (f.open(QIODevice::Append | QIODevice::Text)) {
                QTextStream ts(&f);
                ts << QDateTime::currentDateTime().toString("yyyy-MM-dd HH:mm:ss.zzz")
                   << " [" << lvl << "] " << msg;
                if (ctx.file && ctx.line > 0) {
                    ts << " (" << ctx.file << ":" << ctx.line << ")";
                }
                ts << "\n";
            }
        }
    }
    if (g_prevHandler) g_prevHandler(type, ctx, msg);
}

} // namespace

void CrashAndLog::initialize(const QString& appName) {
    const QString root = QStandardPaths::writableLocation(QStandardPaths::AppLocalDataLocation);
    g_logDir = QDir(root).filePath("logs");
    g_crashDir = QDir(root).filePath("crashes");
    QDir().mkpath(g_logDir);
    QDir().mkpath(g_crashDir);
    g_logFile = QDir(g_logDir).filePath(appName.toLower() + "_gui.log");
    g_perfFile = QDir(root).filePath("performance.jsonl");
    g_prevHandler = qInstallMessageHandler(qtLogSink);
#ifdef _WIN32
    SetUnhandledExceptionFilter(unhandledExceptionFilter);
#endif
}

void CrashAndLog::shutdown() {
    qInstallMessageHandler(g_prevHandler);
    g_prevHandler = nullptr;
}

QString CrashAndLog::logDirectory() { return g_logDir; }
QString CrashAndLog::crashDirectory() { return g_crashDir; }
QString CrashAndLog::currentLogFile() { return g_logFile; }

void CrashAndLog::recordPerfEvent(const QString& category, const QString& name,
                                  const double elapsedMs, const QString& detail) {
    QMutexLocker lock(&g_logMutex);
    if (g_perfFile.isEmpty()) return;
    QFile f(g_perfFile);
    if (!f.open(QIODevice::Append | QIODevice::Text)) return;
    QJsonObject obj;
    obj["ts"] = QDateTime::currentDateTimeUtc().toString(Qt::ISODateWithMs);
    obj["category"] = category;
    obj["name"] = name;
    obj["elapsed_ms"] = elapsedMs;
    if (!detail.isEmpty()) obj["detail"] = detail;
    f.write(QJsonDocument(obj).toJson(QJsonDocument::Compact) + "\n");
}

} // namespace coollbm::gui
