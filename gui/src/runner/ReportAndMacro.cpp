#include "ReportAndMacro.hpp"

#include "ui/MainWindow.hpp"

#include <QBuffer>
#include <QDateTime>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QSaveFile>
#include <QTextStream>

namespace coollbm::gui {

namespace {

QString htmlEsc(const QString& s) {
    return s.toHtmlEscaped();
}

QString imageToBase64Png(const QImage& img) {
    if (img.isNull()) return {};
    QByteArray ba;
    QBuffer buf(&ba);
    buf.open(QIODevice::WriteOnly);
    img.save(&buf, "PNG");
    return QString::fromLatin1(ba.toBase64());
}

} // namespace

bool EngineeringReportExporter::exportHtml(const QString& htmlPath,
                                           const SimulationModel& model,
                                           const QVector<ReportImageItem>& images,
                                           const LiveTelemetry* latestTelemetry,
                                           const QString& projectFilePath,
                                           QString& error) {
    if (htmlPath.trimmed().isEmpty()) {
        error = QStringLiteral("Report output path is empty.");
        return false;
    }
    const QFileInfo fi(htmlPath);
    QDir().mkpath(fi.absolutePath());

    QSaveFile file(htmlPath);
    if (!file.open(QIODevice::WriteOnly | QIODevice::Text)) {
        error = QStringLiteral("Cannot open '%1' for writing.").arg(htmlPath);
        return false;
    }

    const SimulationDiagnostics diag = model.computeDiagnostics();
    const bool si = (model.deck.unit_mode == coollbm::generic::UnitMode::SI);
    const QString caseName = QString::fromStdString(model.deck.case_name);
    const QString timestamp = QDateTime::currentDateTime().toString(QStringLiteral("yyyy-MM-dd HH:mm:ss"));

    QTextStream out(&file);
    out << "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
        << "<title>CoolLBM Engineering Summary Report - " << htmlEsc(caseName) << "</title>\n"
        << "<style>\n"
        << "  body { font-family: 'Segoe UI', Arial, sans-serif; color: #1b242c; background: #f5f7fa; margin: 0; padding: 28px; }\n"
        << "  .page { max-width: 1120px; margin: 0 auto; background: #ffffff; border: 1px solid #d5dde5; border-radius: 6px; padding: 28px 34px; }\n"
        << "  header { border-bottom: 2px solid #006487; padding-bottom: 14px; margin-bottom: 20px; display: flex; justify-content: space-between; align-items: flex-end; }\n"
        << "  h1 { margin: 0; font-size: 22px; color: #0b2d3c; }\n"
        << "  .meta { font-size: 12px; color: #546371; text-align: right; }\n"
        << "  h2 { font-size: 15px; color: #006487; border-bottom: 1px solid #e3e9ef; padding-bottom: 4px; margin-top: 24px; }\n"
        << "  .kpi-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 14px 0; }\n"
        << "  .kpi { background: #f8fafc; border: 1px solid #dce4ec; border-radius: 4px; padding: 10px 12px; }\n"
        << "  .kpi .lbl { font-size: 11px; color: #5c6c7b; text-transform: uppercase; letter-spacing: 0.4px; }\n"
        << "  .kpi .val { font-size: 17px; font-weight: 600; color: #102533; margin-top: 3px; }\n"
        << "  table { width: 100%; border-collapse: collapse; margin-top: 8px; font-size: 13px; }\n"
        << "  th, td { border: 1px solid #dce4ec; padding: 7px 10px; text-align: left; }\n"
        << "  th { background: #eef3f7; font-weight: 600; color: #1e3140; }\n"
        << "  tr:nth-child(even) td { background: #fafcfd; }\n"
        << "  .figure { margin: 16px 0; text-align: center; page-break-inside: avoid; }\n"
        << "  .figure img { max-width: 100%; border: 1px solid #cfd8e2; border-radius: 3px; }\n"
        << "  .figure .cap { font-size: 12px; color: #4c5d6c; margin-top: 5px; }\n"
        << "  footer { margin-top: 28px; font-size: 11px; color: #7a8a98; border-top: 1px solid #e3e9ef; padding-top: 10px; }\n"
        << "  @media print { body { background: #fff; padding: 0; } .page { border: none; padding: 0; } }\n"
        << "</style>\n</head>\n<body>\n<div class=\"page\">\n";

    out << "<header>\n<div><h1>CoolLBM Engineering Simulation Report</h1>\n"
        << "<div style=\"color:#465868;font-size:13px;margin-top:4px;\">Case: <b>" << htmlEsc(caseName) << "</b>"
        << (projectFilePath.isEmpty() ? QString() : QStringLiteral(" &middot; ") + htmlEsc(QFileInfo(projectFilePath).fileName()))
        << "</div></div>\n"
        << "<div class=\"meta\">CoolLBM Desktop " << COOLLBM_GUI_VERSION << "<br>Generated: " << htmlEsc(timestamp) << "</div>\n"
        << "</header>\n";

    // Key Performance / Mesh Indicators
    out << "<div class=\"kpi-grid\">\n"
        << "<div class=\"kpi\"><div class=\"lbl\">Grid Resolution</div><div class=\"val\">"
        << diag.grid[0] << " &times; " << diag.grid[1] << " &times; " << diag.grid[2] << "</div></div>\n"
        << "<div class=\"kpi\"><div class=\"lbl\">Total Cells</div><div class=\"val\">"
        << static_cast<qulonglong>(diag.totalNestedCells) << "</div></div>\n"
        << "<div class=\"kpi\"><div class=\"lbl\">Reynolds / Mach</div><div class=\"val\">Re="
        << QString::number(diag.reynolds, 'g', 4) << ", Ma=" << QString::number(diag.mach, 'f', 3) << "</div></div>\n"
        << "<div class=\"kpi\"><div class=\"lbl\">Relaxation / VRAM</div><div class=\"val\">&tau;="
        << QString::number(diag.tau, 'f', 4) << " (" << QString::number(diag.estimatedVramMiBPerGpu, 'f', 0) << " MiB)</div></div>\n"
        << "</div>\n";

    // Setup Summary Table
    out << "<h2>1. Simulation Setup &amp; Physical Continua</h2>\n<table>\n"
        << "<tr><th>Parameter</th><th>Value</th><th>Parameter</th><th>Value</th></tr>\n"
        << "<tr><td>Unit System</td><td>" << (si ? "SI (Physical)" : "Lattice Units") << "</td>"
        << "<td>Cell Spacing (dx)</td><td>" << QString::number(diag.dx, 'g', 6) << (si ? " m" : " lu") << "</td></tr>\n"
        << "<tr><td>Time Step (dt)</td><td>" << QString::number(diag.dt, 'g', 6) << (si ? " s" : " ts") << "</td>"
        << "<td>Target Steps</td><td>" << static_cast<qulonglong>(diag.steps) << "</td></tr>\n"
        << "<tr><td>Reference Velocity</td><td>"
        << QString::number(si ? model.deck.reference_velocity : model.deck.lbm_reference_velocity, 'g', 5)
        << (si ? " m/s" : " lu/ts") << "</td>"
        << "<td>Fluid Density</td><td>" << QString::number(model.deck.density, 'g', 5) << (si ? " kg/m&sup3;" : " lu") << "</td></tr>\n"
        << "<tr><td>Kinematic Viscosity</td><td>" << QString::number(model.deck.kinematic_viscosity, 'g', 5) << (si ? " m&sup2;/s" : " lu&sup2;/ts") << "</td>"
        << "<td>Turbulence / Wall</td><td>" << (model.deck.sgs.enabled ? "Smagorinsky LES" : "DNS / Laminar")
        << (model.deck.wall_model.enabled ? " + Log-Law Wall" : "") << "</td></tr>\n"
        << "<tr><td>Immersed Boundary</td><td>" << (model.deck.surface_ibm.enabled ? "SurfaceIBM Active" : "Bounce-Back Voxels") << "</td>"
        << "<td>Thermal / Particles</td><td>" << (model.deck.thermal_enabled ? "Thermal ON" : "Isothermal")
        << " / " << (model.deck.particles.enabled ? "Particles ON" : "Particles OFF") << "</td></tr>\n"
        << "</table>\n";

    // Geometry Table
    if (!model.deck.geometries.empty()) {
        out << "<h2>2. Solid Geometries</h2>\n<table>\n"
            << "<tr><th>Name</th><th>Type</th><th>Transform / Rotation (deg)</th><th>IBM</th></tr>\n";
        for (const auto& g : model.deck.geometries) {
            const char* kindStr = "Box";
            if (g.kind == coollbm::generic::GeometryKind::Sphere) kindStr = "Sphere";
            else if (g.kind == coollbm::generic::GeometryKind::Cylinder) kindStr = "Cylinder";
            else if (g.kind == coollbm::generic::GeometryKind::Stl) kindStr = "STL Mesh";
            out << "<tr><td>" << htmlEsc(QString::fromStdString(g.name)) << "</td><td>" << kindStr << "</td>"
                << "<td>rot=[" << QString::number(g.rotate_deg[0], 'f', 1) << ", "
                << QString::number(g.rotate_deg[1], 'f', 1) << ", "
                << QString::number(g.rotate_deg[2], 'f', 1) << "]</td>"
                << "<td>" << (g.surface_ibm ? "Yes" : "No") << "</td></tr>\n";
        }
        out << "</table>\n";
    }

    // Latest Telemetry Summary
    if (latestTelemetry && latestTelemetry->step > 0u) {
        out << "<h2>3. Solver Convergence &amp; Global Monitors (Step "
            << static_cast<qulonglong>(latestTelemetry->step) << ")</h2>\n<table>\n"
            << "<tr><th>Monitor</th><th>Value</th><th>Monitor</th><th>Value</th></tr>\n"
            << "<tr><td>Residual |du|</td><td>" << QString::number(latestTelemetry->residualU, 'e', 3) << "</td>"
            << "<td>Max Mach</td><td>" << QString::number(latestTelemetry->maxMach, 'f', 4) << "</td></tr>\n"
            << "<tr><td>Mean / Max Speed</td><td>" << QString::number(latestTelemetry->meanU, 'g', 5)
            << " / " << QString::number(latestTelemetry->maxU, 'g', 5) << (si ? " m/s" : " lu/ts") << "</td>"
            << "<td>Kinetic Energy</td><td>" << QString::number(latestTelemetry->kineticEnergy, 'g', 6) << (si ? " J" : " lu") << "</td></tr>\n"
            << "<tr><td>Fluid Mass</td><td>" << QString::number(latestTelemetry->fluidMass, 'g', 6) << (si ? " kg" : " lu") << "</td>"
            << "<td>Throughput</td><td>" << QString::number(latestTelemetry->mlups, 'f', 1) << " MLUPS</td></tr>\n";
        if (latestTelemetry->hasForces) {
            out << "<tr><td>Aerodynamic Forces</td><td>Fx=" << QString::number(latestTelemetry->forceX, 'g', 5)
                << ", Fy=" << QString::number(latestTelemetry->forceY, 'g', 5)
                << ", Fz=" << QString::number(latestTelemetry->forceZ, 'g', 5) << (si ? " N" : " lu") << "</td>"
                << "<td>Coefficients</td><td>Cd=" << QString::number(latestTelemetry->cd, 'f', 4)
                << ", Cl=" << QString::number(latestTelemetry->cl, 'f', 4)
                << ", Cs=" << QString::number(latestTelemetry->cs, 'f', 4) << "</td></tr>\n";
        }
        out << "</table>\n";
    }

    // Engineering Reports Table
    if (!model.reports.isEmpty()) {
        out << "<h2>4. Engineering Reports</h2>\n<table>\n"
            << "<tr><th>Report</th><th>Type</th><th>Part</th><th>Field</th><th>Value</th><th>Details</th></tr>\n";
        for (const auto& r : model.reports) {
            out << "<tr><td>" << htmlEsc(r.name) << "</td>"
                << "<td>" << htmlEsc(reportKindName(r.kind)) << "</td>"
                << "<td>" << htmlEsc(r.partRef) << "</td>"
                << "<td>" << htmlEsc(r.fieldFunction) << "</td>"
                << "<td><b>" << (r.hasEvaluated ? QStringLiteral("%1 %2").arg(r.lastValue, 0, 'g', 6).arg(htmlEsc(r.lastUnit)) : QStringLiteral("Not evaluated")) << "</b></td>"
                << "<td>" << htmlEsc(r.lastDetail) << "</td></tr>\n";
        }
        out << "</table>\n";
    }

    // Embedded Scene & Plot Snapshots
    if (!images.isEmpty()) {
        out << "<h2>5. Visual Scenes &amp; Monitor Plots</h2>\n";
        for (const auto& item : images) {
            const QString b64 = imageToBase64Png(item.image);
            if (b64.isEmpty()) continue;
            out << "<div class=\"figure\">\n"
                << "<img src=\"data:image/png;base64," << b64 << "\" alt=\"" << htmlEsc(item.title) << "\">\n"
                << "<div class=\"cap\"><b>" << htmlEsc(item.title) << "</b>"
                << (item.caption.isEmpty() ? QString() : QStringLiteral(" &mdash; ") + htmlEsc(item.caption))
                << "</div>\n</div>\n";
        }
    }

    out << "<footer>Generated automatically by CoolLBM Desktop Workbench. Print to PDF directly from any web browser.</footer>\n"
        << "</div>\n</body>\n</html>\n";

    if (!file.commit()) {
        error = QStringLiteral("Failed to commit HTML report file '%1'.").arg(htmlPath);
        return false;
    }
    return true;
}

bool WorkflowMacroRunner::runMacroFile(MainWindow& window,
                                       const QString& macroJsonPath,
                                       QStringList& logOut,
                                       QString& error) {
    QFile file(macroJsonPath);
    if (!file.open(QIODevice::ReadOnly)) {
        error = QStringLiteral("Cannot open macro file: %1").arg(macroJsonPath);
        return false;
    }
    QJsonParseError perr{};
    const QJsonDocument doc = QJsonDocument::fromJson(file.readAll(), &perr);
    if (perr.error != QJsonParseError::NoError || !doc.isObject()) {
        error = QStringLiteral("Invalid JSON macro '%1': %2").arg(macroJsonPath, perr.errorString());
        return false;
    }
    const QJsonArray steps = doc.object().value(QStringLiteral("steps")).toArray();
    if (steps.isEmpty()) {
        error = QStringLiteral("Macro contains no steps.");
        return false;
    }

    const QDir macroDir = QFileInfo(macroJsonPath).absoluteDir();
    auto resolvePath = [&](const QString& raw) -> QString {
        if (raw.trimmed().isEmpty()) return {};
        const QFileInfo fi(raw);
        return fi.isAbsolute() ? fi.absoluteFilePath() : macroDir.absoluteFilePath(raw);
    };

    for (int i = 0; i < steps.size(); ++i) {
        const QJsonObject st = steps[i].toObject();
        const QString action = st.value(QStringLiteral("action")).toString().trimmed().toLower();
        logOut << QStringLiteral("[Macro %1/%2] %3").arg(i + 1).arg(steps.size()).arg(action);
        QString stepErr;
        if (!window.executeMacroStep(action, st, resolvePath, stepErr)) {
            error = QStringLiteral("Macro step %1 (%2) failed: %3").arg(i + 1).arg(action, stepErr);
            return false;
        }
    }
    logOut << QStringLiteral("[Macro] Completed %1 step(s) successfully.").arg(steps.size());
    return true;
}

} // namespace coollbm::gui
