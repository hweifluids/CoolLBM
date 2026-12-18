#include "app/ThemeManager.hpp"
#include "model/ProjectArchive.hpp"
#include "model/ResultCatalog.hpp"
#include "model/RunTransaction.hpp"
#include "model/SimulationModel.hpp"
#include "model/UndoCommands.hpp"
#include "runner/HpcExporter.hpp"
#include "runner/InSituSyncWorker.hpp"
#include "runner/PluginEcosystem.hpp"
#include "runner/ReportAndMacro.hpp"
#include "runner/SolverController.hpp"
#include "runner/UpdateManager.hpp"
#include "ui/DesignManagerWidget.hpp"
#include "ui/PropertyInspectorWidget.hpp"
#include "ui/SimulationTreeWidget.hpp"
#include "viz/ColorLegendSystem.hpp"
#include "viz/ColorMapCatalog.hpp"
#include "viz/FieldExporter.hpp"
#include "viz/FieldFunctionEngine.hpp"
#include "viz/ReportEvaluator.hpp"
#include "viz/SpectralAnalyzer.hpp"
#include "viz/VtkSceneWidget.hpp"

#include <QApplication>
#include <QDir>
#include <QEventLoop>
#include <QFile>
#include <QJsonDocument>
#include <QJsonObject>
#include <QTemporaryDir>
#include <QTimer>
#include <QUndoStack>

#include <vtkDataSetReader.h>
#include <vtkFloatArray.h>
#include <vtkImageData.h>
#include <vtkIntArray.h>
#include <vtkNew.h>
#include <vtkPointData.h>
#include <vtkUnstructuredGrid.h>
#include <vtkXMLImageDataReader.h>

#include <iostream>

using namespace coollbm::gui;

namespace {

int gFailures = 0;

void expect(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << std::endl;
        ++gFailures;
    }
}

} // namespace

int main(int argc, char* argv[]) {
    qputenv("QT_QPA_PLATFORM", QByteArray("offscreen"));
    QApplication app(argc, argv);

    // 1. All 9 StreamCenter+ color themes + 4 font densities
    const auto themes = ThemeManager::allThemes();
    expect(themes.size() == 9, "Expected exactly 9 StreamCenter+ themes");
    for (ThemeMode m : themes) {
        const ThemeSpec s = ThemeManager::spec(m);
        expect(!s.displayName.isEmpty(), "Theme display name non-empty");
        expect(ThemeManager::fromStorageKey(s.storageKey) == m, "Theme storageKey round-trip");
        const QString qss = ThemeManager::buildStyleSheet(m, FontDensity::Normal);
        expect(qss.contains(QStringLiteral("QTreeWidget")), "Theme stylesheet contains tree styling");
    }

    // 2. EmptySimulation + 5 templates, ZERO forced derived parts, Scene/Displayer v2 JSON round-trip
    const QVector<CaseTemplateKind> templates = {
        CaseTemplateKind::EmptySimulation,
        CaseTemplateKind::LidDrivenCavity3D,
        CaseTemplateKind::CylinderWakeNestedIbmParticles,
        CaseTemplateKind::TurbulentChannelWallModel,
        CaseTemplateKind::RayleighBenardThermal,
        CaseTemplateKind::BluffBodyAerodynamics,
        CaseTemplateKind::RotatingRotorHover
    };
    for (CaseTemplateKind k : templates) {
        SimulationModel m = SimulationModel::createTemplate(k);
        expect(m.derivedParts.isEmpty(), "Template creates zero forced derived parts");
        expect(m.scenes.size() == 1, "Template creates clean Geometry Scene 1");
        expect(m.scenes.first().displayers.size() == 2, "Geometry Scene 1 has Outline + Geometry displayers");
        const SimulationDiagnostics d = m.computeDiagnostics();
        expect(d.valid, "Template diagnostics valid");
        expect(d.baseCells > 0u, "Template baseCells > 0");
        expect(d.estimatedVramMiBPerGpu > 0.0, "Template VRAM estimate > 0");

        // Add user-defined DerivedPart + Scalar Scene and test v2 JSON round-trip
        DerivedPartSpec plane;
        plane.id = QStringLiteral("p_test01");
        plane.name = QStringLiteral("Plane Section 1");
        plane.kind = DerivedPartKind::PlaneSection;
        plane.planeOrigin = {0.5, 0.5, 0.5};
        plane.planeNormal = {0.0, 0.0, 1.0};
        m.derivedParts.append(plane);
        m.scenes.append(SceneSpec::createScalarScene(
            QStringLiteral("Scalar Scene 2"), QStringLiteral("Vorticity"), {QStringLiteral("derived:p_test01")}));

        const QJsonObject j = m.toJson();
        expect(j.value(QStringLiteral("schema")).toString() == QStringLiteral("coollbm.project.v2"), "Project schema v2");
        SimulationModel restored;
        QString err;
        expect(SimulationModel::fromJson(j, restored, err), "SimulationModel v2 JSON round-trip");
        expect(restored.deck.case_name == m.deck.case_name, "Restored case_name matches");
        expect(restored.derivedParts.size() == 1, "Restored derivedParts count matches");
        expect(restored.scenes.size() == 2, "Restored scenes count matches");
        expect(restored.scenes[1].displayers.size() == 2, "Restored Scalar Scene displayers match");
    }

    // 2b. On-the-fly derived field functions (Vorticity, Q-Criterion, Divergence)
    {
        vtkNew<vtkImageData> img;
        img->SetDimensions(6, 6, 6);
        img->SetSpacing(0.2, 0.2, 0.2);
        vtkNew<vtkFloatArray> vel;
        vel->SetName("velocity");
        vel->SetNumberOfComponents(3);
        vel->SetNumberOfTuples(6 * 6 * 6);
        vtkIdType idx = 0;
        for (int k = 0; k < 6; ++k) {
            for (int j = 0; j < 6; ++j) {
                for (int i = 0; i < 6; ++i) {
                    // Solid-body rotation around Z: u = (-y, x, 0) => vorticity = (0, 0, 2)
                    vel->SetTuple3(idx++, -0.2 * j, 0.2 * i, 0.0);
                }
            }
        }
        img->GetPointData()->AddArray(vel);
        auto aug = VtkSceneWidget::ensureDerivedFields(img, QStringLiteral("Vorticity"));
        expect(aug != nullptr, "ensureDerivedFields returned valid augmented dataset");
        auto* vort = aug ? aug->GetPointData()->GetArray("Vorticity") : nullptr;
        auto* qcrit = aug ? aug->GetPointData()->GetArray("Q-Criterion") : nullptr;
        auto* div = aug ? aug->GetPointData()->GetArray("Divergence") : nullptr;
        expect(vort != nullptr && vort->GetNumberOfComponents() == 3, "Computed 3-component Vorticity array");
        expect(qcrit != nullptr && qcrit->GetNumberOfComponents() == 1, "Computed scalar Q-Criterion array");
        expect(div != nullptr && div->GetNumberOfComponents() == 1, "Computed scalar Divergence array");
    }

    // 3. Undo / Redo command stack
    {
        SimulationModel state = SimulationModel::createTemplate(CaseTemplateKind::LidDrivenCavity3D);
        const QJsonObject before = state.toJson();
        state.deck.case_name = "cavity_modified";
        const QJsonObject after = state.toJson();
        QUndoStack stack;
        stack.push(new SimulationSnapshotCommand(
            QStringLiteral("Rename"), before, after,
            [&state](const QJsonObject& obj) {
                SimulationModel r;
                QString e;
                if (SimulationModel::fromJson(obj, r, e)) state = r;
            }));
        expect(state.deck.case_name == "cavity_modified", "UndoStack initial applied state");
        stack.undo();
        expect(state.deck.case_name != "cavity_modified", "UndoStack undo reverted");
        stack.redo();
        expect(state.deck.case_name == "cavity_modified", "UndoStack redo re-applied");
    }

    // 4. Native ZIP64 .clbm project archive round-trip & workspace locking
    QTemporaryDir tempDir;
    expect(tempDir.isValid(), "Temporary directory created");
    {
        const QString wsDir = tempDir.filePath(QStringLiteral("ws_save"));
        QDir().mkpath(QDir(wsDir).filePath(QStringLiteral("results")));
        QFile dummy(QDir(wsDir).filePath(QStringLiteral("results/probe.csv")));
        expect(dummy.open(QIODevice::WriteOnly), "Create dummy result CSV");
        dummy.write("step,time_s,ux,uy,uz\n10,0.01,1.0,0.0,0.0\n");
        dummy.close();

        SimulationModel orig = SimulationModel::createTemplate(CaseTemplateKind::CylinderWakeNestedIbmParticles);
        orig.notes = QStringLiteral("Commercial archive test");
        const QString clbmPath = tempDir.filePath(QStringLiteral("test_case.clbm"));
        QString err;
        expect(ProjectArchive::saveProject(clbmPath, orig, wsDir, err), "Save .clbm ZIP64 archive");
        expect(QFile::exists(clbmPath), ".clbm file exists on disk");

        SimulationModel loaded;
        QString extractedWs;
        std::unique_ptr<QLockFile> lock;
        expect(ProjectArchive::loadProject(clbmPath, tempDir.filePath(QStringLiteral("cache_root")), loaded, extractedWs, lock, err),
               "Load .clbm ZIP64 archive");
        expect(lock != nullptr, "Acquired project QLockFile");
        expect(ProjectArchive::hasValidOwnershipMarker(extractedWs), "Workspace has valid ownership marker");
        expect(loaded.deck.case_name == orig.deck.case_name, "Loaded .clbm case_name matches");
        expect(loaded.notes == orig.notes, "Loaded .clbm notes match");
        expect(QFile::exists(QDir(extractedWs).filePath(QStringLiteral("results/probe.csv"))), "Archived result file restored");
        lock.reset();
        expect(ProjectArchive::removeOwnedCacheDirectory(extractedWs), "Removed marker-owned workspace cleanly");
    }

    // 5. RunTransaction staging -> atomic commit & rollback
    {
        const QString txWs = tempDir.filePath(QStringLiteral("tx_ws"));
        const QString finalOut = QDir(txWs).filePath(QStringLiteral("results"));
        RunTransaction tx;
        QString err;
        expect(tx.begin(txWs, finalOut, QStringLiteral("run_001"), err), "RunTransaction begin");
        QDir().mkpath(QDir(tx.stagingDir()).filePath(QStringLiteral("results")));
        QFile marker(QDir(tx.stagingDir()).filePath(QStringLiteral("results/output_manifest.json")));
        expect(marker.open(QIODevice::WriteOnly), "Write staged manifest");
        marker.write(R"({"schema":"coollbm.output_manifest.v2","variants":[{"category":"instantaneous","format":"vtk","path":"frame_001.vtk","step":100,"time_s":0.5}]})");
        marker.close();
        QFile dummyVtk(QDir(tx.stagingDir()).filePath(QStringLiteral("results/frame_001.vtk")));
        dummyVtk.open(QIODevice::WriteOnly);
        dummyVtk.write("# vtk DataFile Version 3.0\n");
        dummyVtk.close();

        expect(tx.publishAndCommit(err), "RunTransaction publishAndCommit");
        const QString committedResults = QDir(finalOut).filePath(QStringLiteral("results"));
        expect(QFile::exists(QDir(committedResults).filePath(QStringLiteral("output_manifest.json"))), "Committed manifest exists");

        // 6. ResultCatalog v2 manifest loading
        ResultCatalog cat;
        expect(cat.loadFromDirectory(committedResults), "ResultCatalog loads v2 manifest");
        expect(cat.fieldEntries().size() == 1, "ResultCatalog indexed 1 field frame");
        expect(cat.fieldEntries().first().step == 100u, "ResultCatalog preserved step=100");
    }

    // 7. Complete StreamCenter+ ColorMapCatalog (199 maps), tolerant import, LegendOptions round-trip, & multi-colorbar VtkSceneWidget
    {
        const QString vizDir = tempDir.filePath(QStringLiteral("test_viz"));
        QString cmErr;
        expect(ColorMapCatalog::instance().activateProjectVisualizationDirectory(vizDir, &cmErr),
               "Initialize project visualization ColorMaps.json");
        const QStringList names = ColorMapCatalog::instance().names();
        expect(names.size() >= 130, "Full 132-map StreamCenter+ RGBPoints ColorMaps.json loaded");
        expect(ColorMapCatalog::instance().contains(QStringLiteral("Cool to Warm")), "Contains Cool to Warm");
        expect(ColorMapCatalog::instance().contains(QStringLiteral("Cool to Warm (Extended)")), "Contains Cool to Warm (Extended)");
        expect(ColorMapCatalog::instance().contains(QStringLiteral("Viridis")), "Contains Viridis");
        expect(ColorMapCatalog::instance().contains(QStringLiteral("Turbo")), "Contains Turbo");
        expect(ColorMapCatalog::instance().contains(QStringLiteral("Blue Orange (divergent)")), "Contains Blue Orange (divergent)");

        auto lut = ColorMapCatalog::instance().buildLut(
            QStringLiteral("Cool to Warm"), 0.0, 10.0, false, QColor(90, 90, 90), true, QColor(10, 20, 30), QColor(240, 230, 220));
        expect(lut != nullptr, "Built VTK discretizable color transfer function with NaN/range colors");
        auto table = ColorMapCatalog::instance().buildLookupTable(QStringLiteral("Viridis"), -2.0, 5.0, 128, false);
        expect(table != nullptr && table->GetNumberOfTableValues() == 128, "Built 128-entry vtkLookupTable");
        auto revTable = reversedLookupTable(table.GetPointer());
        expect(revTable != nullptr && revTable->GetNumberOfTableValues() == 128, "Reversed vtkLookupTable");
        double rgbaFirst[4] = {}, rgbaRevLast[4] = {};
        table->GetTableValue(0, rgbaFirst);
        revTable->GetTableValue(127, rgbaRevLast);
        expect(std::abs(rgbaFirst[0] - rgbaRevLast[0]) < 1e-6 && std::abs(rgbaFirst[2] - rgbaRevLast[2]) < 1e-6,
               "Reversed lookup table swaps endpoints exactly");

        const QPixmap pm = ColorMapCatalog::instance().previewPixmap(QStringLiteral("Viridis"), 80, 14);
        expect(!pm.isNull() && pm.width() == 80, "Rendered VTK transfer-function colormap preview pixmap");

        // Tolerant trailing-comma JSON import + unique naming
        const QString customJsonPath = tempDir.filePath(QStringLiteral("custom_map.json"));
        QFile cf(customJsonPath);
        expect(cf.open(QIODevice::WriteOnly | QIODevice::Text), "Write custom trailing-comma colormap JSON");
        cf.write(R"([
            {
                "Name": "Cool to Warm",
                "ColorSpace": "LabCIEDE2000",
                "NanColor": [0.2, 0.3, 0.4,],
                "RGBPoints": [0.0, 0.1, 0.2, 0.8, 1.0, 0.9, 0.1, 0.1,],
            },
        ])");
        cf.close();
        int importedCnt = 0;
        QStringList importedNames;
        expect(ColorMapCatalog::instance().importJsonFile(customJsonPath, importedCnt, cmErr, &importedNames),
               "Import trailing-comma ColorMaps JSON");
        expect(importedCnt == 1 && importedNames.size() == 1 && importedNames.first() == QStringLiteral("Cool to Warm (2)"),
               "Unique colormap renaming applied on collision");

        // ColorMapComboBox with inline Import... item
        ColorMapComboBox combo;
        combo.populateFromCatalog(QStringLiteral("Turbo"), true);
        expect(combo.count() == ColorMapCatalog::instance().names().size() + 1, "ColorMapComboBox includes Import... row");
        expect(combo.currentText() == QStringLiteral("Turbo"), "ColorMapComboBox selected Turbo");
        expect(combo.isImportActionIndex(combo.count() - 1), "ColorMapComboBox marks last row as Import action");

        // Full 50-field LegendOptions JSON round-trip in DisplayerSpec
        DisplayerSpec dSpec;
        dSpec.id = QStringLiteral("disp_leg_1");
        dSpec.name = QStringLiteral("Scalar 1");
        dSpec.kind = DisplayerKind::Scalar;
        dSpec.fieldFunction = QStringLiteral("velocity");
        dSpec.colorMap = QStringLiteral("Turbo");
        dSpec.legend.autoOrient = false;
        dSpec.legend.orientation = QStringLiteral("Horizontal");
        dSpec.legend.windowLocation = QStringLiteral("Lower Center");
        dSpec.legend.position[0] = 0.25;
        dSpec.legend.position[1] = 0.08;
        dSpec.legend.title = QStringLiteral("Streamwise Velocity");
        dSpec.legend.titleEdited = true;
        dSpec.legend.componentTitle = QStringLiteral("m/s");
        dSpec.legend.componentFormat = QStringLiteral("New line (bracket)");
        dSpec.legend.titleJustification = QStringLiteral("Right");
        dSpec.legend.titleOrientation = QStringLiteral("Horizontal");
        dSpec.legend.titlePosition = QStringLiteral("Top");
        dSpec.legend.titlePadding = 32;
        dSpec.legend.titleFont.family = QStringLiteral("Times");
        dSpec.legend.titleFont.size = 24;
        dSpec.legend.titleFont.color = QColor(18, 34, 56, 230);
        dSpec.legend.titleFont.opacity = 0.9;
        dSpec.legend.titleFont.bold = true;
        dSpec.legend.titleFont.italic = true;
        dSpec.legend.titleFont.shadow = true;
        dSpec.legend.textFont.family = QStringLiteral("Courier");
        dSpec.legend.textFont.size = 15;
        dSpec.legend.labelCount = 7;
        dSpec.legend.colorBarThickness = 22;
        dSpec.legend.colorBarLength = 0.45;
        dSpec.legend.drawBackground = true;
        dSpec.legend.backgroundColor = QColor(240, 244, 248, 200);
        dSpec.legend.backgroundPadding = 6;
        dSpec.legend.drawScalarBarOutline = true;
        dSpec.legend.scalarBarOutlineColor = QColor(40, 50, 60, 255);
        dSpec.legend.scalarBarOutlineThickness = 2.0;
        dSpec.legend.automaticLabelFormat = false;
        dSpec.legend.labelFormat = QStringLiteral("%.2f");
        dSpec.legend.rangeLabelFormat = QStringLiteral("%.3e");
        dSpec.legend.drawTickMarks = true;
        dSpec.legend.drawTickLabels = true;
        dSpec.legend.tickLabelsPadding = 14;
        dSpec.legend.tickDirection = QStringLiteral("Through");
        dSpec.legend.tickColor = QColor(25, 25, 25);
        dSpec.legend.tickLength = 9;
        dSpec.legend.addRangeLabels = true;
        dSpec.legend.addRangeAnnotations = true;
        dSpec.legend.belowRangeColor = QColor(15, 25, 90);
        dSpec.legend.aboveRangeColor = QColor(180, 20, 20);
        dSpec.legend.drawNanAnnotation = true;
        dSpec.legend.nanAnnotation = QStringLiteral("NoData");
        dSpec.legend.nanColor = QColor(100, 110, 120);
        dSpec.legend.tickAnnotationPosition = QStringLiteral("Ticks right/top, annotations left/bottom");
        dSpec.legend.reverseLegend = true;

        const DisplayerSpec restoredDisp = DisplayerSpec::fromJson(dSpec.toJson());
        expect(restoredDisp.legend.orientation == QStringLiteral("Horizontal"), "Legend orientation round-trip");
        expect(restoredDisp.legend.windowLocation == QStringLiteral("Lower Center"), "Legend windowLocation round-trip");
        expect(restoredDisp.legend.title == QStringLiteral("Streamwise Velocity") && restoredDisp.legend.titleEdited, "Legend title round-trip");
        expect(restoredDisp.legend.componentFormat == QStringLiteral("New line (bracket)"), "Legend componentFormat round-trip");
        expect(restoredDisp.legend.titleFont == dSpec.legend.titleFont, "Legend titleFont round-trip");
        expect(restoredDisp.legend.textFont.family == QStringLiteral("Courier") && restoredDisp.legend.textFont.size == 15, "Legend textFont round-trip");
        expect(restoredDisp.legend.tickDirection == QStringLiteral("Through") && restoredDisp.legend.tickLength == 9, "Legend tick format round-trip");
        expect(restoredDisp.legend.drawBackground && restoredDisp.legend.drawScalarBarOutline, "Legend background/outline round-trip");
        expect(restoredDisp.legend.addRangeAnnotations && restoredDisp.legend.drawNanAnnotation && restoredDisp.legend.reverseLegend, "Legend annotations/reverse round-trip");
        expect(formattedLegendTitleText(restoredDisp.legend) == QStringLiteral("Streamwise Velocity\n(m/s)"), "formattedLegendTitleText matches New line (bracket)");

        // Exact scalarArrayPercentile & multi-displayer VtkSceneWidget colorbar attachment
        vtkNew<vtkImageData> fieldImg;
        fieldImg->SetDimensions(5, 5, 5);
        fieldImg->SetSpacing(0.25, 0.25, 0.25);
        vtkNew<vtkFloatArray> velArr;
        velArr->SetName("velocity");
        velArr->SetNumberOfComponents(3);
        velArr->SetNumberOfTuples(125);
        for (vtkIdType i = 0; i < 125; ++i) {
            velArr->SetTuple3(i, static_cast<float>(i) * 0.1f, 0.0f, 0.0f);
        }
        fieldImg->GetPointData()->AddArray(velArr);

        double p50 = 0.0;
        expect(scalarArrayPercentile(velArr, -1, 50.0, &p50, nullptr) && std::abs(p50 - 6.2) < 1e-4,
               "Exact scalarArrayPercentile P50 on vector magnitude");

        SimulationModel multiModel = SimulationModel::createTemplate(CaseTemplateKind::LidDrivenCavity3D);
        SceneSpec sc = SceneSpec::createScalarScene(QStringLiteral("Multi Bar"), QStringLiteral("velocity"));
        sc.displayers.last().legend = dSpec.legend;
        DisplayerSpec vecDisp;
        vecDisp.id = QStringLiteral("disp_vec_2");
        vecDisp.name = QStringLiteral("Vector 2");
        vecDisp.kind = DisplayerKind::Vector;
        vecDisp.fieldFunction = QStringLiteral("velocity");
        vecDisp.colorMap = QStringLiteral("Viridis");
        vecDisp.showColorBar = true;
        sc.displayers.append(vecDisp);

        VtkSceneWidget sceneWidget;
        sceneWidget.setSharedDatasets(fieldImg, QStringLiteral("mem.vti"), nullptr, QString());
        sceneWidget.renderScene(sc, multiModel);
        expect(sceneWidget.scalarBarCount() == 2, "VtkSceneWidget attached 2 independent StreamCenter+ colorbars");
        double pctMin = 0.0, pctMax = 0.0;
        expect(sceneWidget.computeDisplayerPercentileRange(sc.displayers[1], 2.0, 98.0, pctMin, pctMax) && pctMax > pctMin,
               "VtkSceneWidget computeDisplayerPercentileRange P2-P98 succeeded");
    }

    // 8. SolverController parametric TOML patching
    {
        const QString toml = QStringLiteral("[physics]\nkinematic_viscosity = 0.01\n[time]\nsteps = 100\n");
        const QString patched = SolverController::patchTomlParameter(toml, QStringLiteral("physics.kinematic_viscosity"), QStringLiteral("0.0025"));
        expect(patched.contains(QStringLiteral("kinematic_viscosity = 0.0025")), "Patched existing TOML parameter");
    }

    // 9. UpdateManager SemVer, manifest parsing, SHA-256, and A/B slot staging + rollback
    {
        expect(UpdateManager::compareSemVer(QStringLiteral("4.0.0"), QStringLiteral("4.1.0")) < 0, "SemVer 4.0.0 < 4.1.0");
        expect(UpdateManager::compareSemVer(QStringLiteral("v4.0.0"), QStringLiteral("4.0.0")) == 0, "SemVer v4.0.0 == 4.0.0");

        const QByteArray payload = R"({"version":"4.2.0","download_url":"https://example.invalid/coollbm_4.2.0_win64.zip","sha256":"","notes":"Commercial release"})";
        UpdateManifestInfo info;
        QString err;
        expect(UpdateManager::parseManifestPayload(payload, QStringLiteral("4.0.0"), info, err), "Parse custom update manifest");
        expect(info.updateAvailable && info.latestVersion == QStringLiteral("4.2.0"), "Detected newer update 4.2.0");

        const QString fakePkg = tempDir.filePath(QStringLiteral("pkg_4.2.0.zip"));
        QFile f(fakePkg);
        f.open(QIODevice::WriteOnly);
        f.write("CoolLBMUpdatePayloadBytes");
        f.close();

        const QString sha = UpdateManager::computeFileSha256(fakePkg, err);
        expect(sha.size() == 64, "Computed 64-hex SHA-256");

        const QString updRoot = tempDir.filePath(QStringLiteral("updates_ab"));
        SlotStatusInfo slot;
        expect(UpdateManager::stageVerifiedPackageToABSlot(fakePkg, QStringLiteral("4.2.0"), sha, updRoot, slot, err),
               "Stage verified update to A/B slot");
        expect(slot.activeSlot == QStringLiteral("B") && slot.sha256Verified, "Switched active slot to B with SHA-256 verified");

        SlotStatusInfo rolled;
        QString rbMsg;
        expect(UpdateManager::rollbackToPreviousSlot(updRoot, rolled, rbMsg), "Rollback to previous A/B slot");
        expect(rolled.activeSlot == QStringLiteral("A"), "Rolled back to slot A");
    }

    // 10. HpcExporter Slurm/PBS/MPI bundle generation
    {
        SimulationModel m = SimulationModel::createTemplate(CaseTemplateKind::TurbulentChannelWallModel);
        m.deck.gpu_split = {2u, 1u, 1u};
        HpcExportOptions opts;
        opts.targetDir = tempDir.filePath(QStringLiteral("hpc_bundle"));
        opts.jobName = QStringLiteral("channel_2gpu");
        opts.gpusPerNode = 2;
        opts.tasksPerNode = 2;
        QString summary, err;
        expect(HpcExporter::exportBundle(m, opts, summary, err), "Export HPC bundle");
        expect(QFile::exists(QDir(opts.targetDir).filePath(QStringLiteral("case.coollbm"))), "HPC case.coollbm created");
        expect(QFile::exists(QDir(opts.targetDir).filePath(QStringLiteral("run_slurm.sh"))), "HPC run_slurm.sh created");
        expect(QFile::exists(QDir(opts.targetDir).filePath(QStringLiteral("run_pbs.sh"))), "HPC run_pbs.sh created");
        expect(QFile::exists(QDir(opts.targetDir).filePath(QStringLiteral("run_local_mpi.sh"))), "HPC run_local_mpi.sh created");
    }

    // 10. In-situ coupling defaults, 3D output ROI deck round-trip, ResultCatalog .live/ filter & FieldExporter ROI tests
    {
        SimulationModel m = SimulationModel::createTemplate(CaseTemplateKind::BluffBodyAerodynamics);
        expect(m.findPlot(QStringLiteral("plot_forces")) != nullptr, "Default Aerodynamic Forces monitor plot present");
        expect(m.findPlot(QStringLiteral("plot_energy")) != nullptr, "Default Energy & Mass monitor plot present");
        m.deck.output_clip_enabled = true;
        m.deck.output_clip_min = {0.2, 0.3, 0.1};
        m.deck.output_clip_max = {1.8, 1.1, 0.9};
        m.deck.output_stride = 2u;
        const std::string toml = coollbm::generic::format_coollbm_deck_toml(m.deck);
        coollbm::generic::CoolLBMDeck parsed;
        std::string perr;
        expect(coollbm::generic::parse_coollbm_deck_text(toml, m.deck.base_dir, parsed, perr),
               "3D output ROI deck TOML round-trip parses cleanly");
        expect(parsed.output_clip_enabled, "output_clip_enabled preserved");
        expect(parsed.output_stride == 2u, "output_stride preserved");
        expect(std::abs(parsed.output_clip_min[0] - 0.2) < 1e-6 && std::abs(parsed.output_clip_max[2] - 0.9) < 1e-6,
               "output_clip_min/max preserved");

        // ResultCatalog must ignore .live/ scratch files and catalog monitors_csv
        QTemporaryDir catTmp;
        expect(catTmp.isValid(), "ResultCatalog temp dir valid");
        QDir(catTmp.path()).mkpath(QStringLiteral(".live"));
        QDir(catTmp.path()).mkpath(QStringLiteral("monitors"));
        {
            QFile liveF(QDir(catTmp.path()).filePath(QStringLiteral(".live/live_slot_0.vtk")));
            expect(liveF.open(QIODevice::WriteOnly), "Create dummy .live slot file");
            liveF.write("dummy");
        }
        {
            QFile monF(QDir(catTmp.path()).filePath(QStringLiteral("monitors/case_monitors.csv")));
            expect(monF.open(QIODevice::WriteOnly), "Create dummy monitors CSV");
            monF.write("step,time_s,mlups\n10,0.1,500\n");
        }
        ResultCatalog cat;
        expect(cat.loadFromDirectory(catTmp.path()), "ResultCatalog loads monitors directory");
        expect(cat.fieldEntries().isEmpty(), "ResultCatalog ignores .live/ preview files");
        expect(!cat.latestMonitorCsvPath().isEmpty(), "ResultCatalog discovers monitors_csv");

        // FieldExporter 3D bounding-box crop + stride + derived fields (.vti, .vtk, .csv)
        vtkNew<vtkImageData> img;
        img->SetDimensions(11, 9, 7);
        img->SetOrigin(0.0, 0.0, 0.0);
        img->SetSpacing(0.1, 0.1, 0.1);
        const vtkIdType npts = img->GetNumberOfPoints();
        vtkNew<vtkFloatArray> vel;
        vel->SetName("velocity");
        vel->SetNumberOfComponents(3);
        vel->SetNumberOfTuples(npts);
        vtkNew<vtkFloatArray> rho;
        rho->SetName("rho");
        rho->SetNumberOfComponents(1);
        rho->SetNumberOfTuples(npts);
        for (vtkIdType idx = 0; idx < npts; ++idx) {
            double p[3];
            img->GetPoint(idx, p);
            vel->SetTuple3(idx, p[0] + 0.5 * p[1], -0.2 * p[0] + p[2], 0.1 * p[1]);
            rho->SetValue(idx, static_cast<float>(1.225 + 0.01 * p[0]));
        }
        img->GetPointData()->AddArray(vel);
        img->GetPointData()->AddArray(rho);

        FieldExportOptions fopts;
        fopts.format = FieldExportFormat::Vti;
        fopts.outputPath = QDir(catTmp.path()).filePath(QStringLiteral("crop_box.vti"));
        fopts.useBoundingBox = true;
        fopts.bounds = {0.2, 0.8, 0.1, 0.7, 0.1, 0.5};
        fopts.stride = 2;
        fopts.selectedFields = {QStringLiteral("velocity"), QStringLiteral("rho")};
        fopts.computeVorticity = true;
        fopts.computeQCriterion = true;

        const FieldExportEstimate est = FieldExporter::estimate(img, fopts);
        expect(est.valid && est.structured, "FieldExporter::estimate valid for structured ROI");
        // i in [2..8] step 2 -> {2,4,6,8} (4), j in [1..7] step 2 -> {1,3,5,7} (4), k in [1..5] step 2 -> {1,3,5} (3)
        expect(est.dimensions[0] == 4 && est.dimensions[1] == 4 && est.dimensions[2] == 3,
               "FieldExporter::estimate computes exact strided ROI dimensions (4x4x3)");

        QString fsum, ferr;
        expect(FieldExporter::exportDataSet(img, fopts, fsum, ferr), "FieldExporter writes cropped .vti");
        vtkNew<vtkXMLImageDataReader> vtiReader;
        vtiReader->SetFileName(fopts.outputPath.toUtf8().constData());
        vtiReader->Update();
        vtkImageData* croppedVti = vtiReader->GetOutput();
        expect(croppedVti != nullptr && croppedVti->GetNumberOfPoints() == 48, "Cropped .vti has exact 48 points");
        double vtiOrigin[3] = {0, 0, 0};
        double vtiSpacing[3] = {0, 0, 0};
        croppedVti->GetOrigin(vtiOrigin);
        croppedVti->GetSpacing(vtiSpacing);
        expect(std::abs(vtiOrigin[0] - 0.2) < 1e-6 && std::abs(vtiOrigin[1] - 0.1) < 1e-6 && std::abs(vtiOrigin[2] - 0.1) < 1e-6,
               "Cropped .vti preserves exact physical ROI origin");
        expect(std::abs(vtiSpacing[0] - 0.2) < 1e-6, "Cropped .vti scales physical spacing by stride");
        expect(croppedVti->GetPointData()->GetArray("Vorticity") != nullptr &&
                   croppedVti->GetPointData()->GetArray("Q-Criterion") != nullptr,
               "Cropped .vti contains computed derived fields (Vorticity, Q-Criterion)");

        // Also test .vtk legacy binary and .csv exports
        fopts.format = FieldExportFormat::VtkLegacy;
        fopts.outputPath = QDir(catTmp.path()).filePath(QStringLiteral("crop_box.vtk"));
        expect(FieldExporter::exportDataSet(img, fopts, fsum, ferr), "FieldExporter writes cropped .vtk");
        vtkNew<vtkDataSetReader> vtkReader;
        vtkReader->SetFileName(fopts.outputPath.toUtf8().constData());
        vtkReader->Update();
        expect(vtkReader->GetOutput() != nullptr && vtkReader->GetOutput()->GetNumberOfPoints() == 48,
               "Cropped .vtk readable with exact 48 points");

        fopts.format = FieldExportFormat::Csv;
        fopts.outputPath = QDir(catTmp.path()).filePath(QStringLiteral("crop_box.csv"));
        expect(FieldExporter::exportDataSet(img, fopts, fsum, ferr), "FieldExporter writes cropped .csv");
        QFile csvF(fopts.outputPath);
        expect(csvF.open(QIODevice::ReadOnly | QIODevice::Text), "Cropped .csv opens cleanly");
        int csvLines = 0;
        while (!csvF.atEnd()) {
            if (!csvF.readLine().trimmed().isEmpty()) ++csvLines;
        }
        expect(csvLines == 49, "Cropped .csv has 1 header + 48 point rows");
    }

    // 11. Checkpoint header inspection & parallel InSituSyncController pull/parse verification
    {
        QTemporaryDir syncTmp;
        expect(syncTmp.isValid(), "InSituSync temp dir valid");
        QDir(syncTmp.path()).mkpath(QStringLiteral("checkpoints"));
        const QString chkPath = QDir(syncTmp.path()).filePath(QStringLiteral("checkpoints/latest.clbmchk"));
        {
            struct MockHeader {
                char magic[8] = {'C', 'L', 'B', 'M', 'C', 'H', 'K', '1'};
                std::uint32_t version = 1u;
                std::uint32_t num_levels = 2u;
                std::uint64_t step = 320u;
                double time_s = 1.28;
                std::uint32_t base_nx = 64u;
                std::uint32_t base_ny = 32u;
                std::uint32_t base_nz = 32u;
                std::uint32_t mpi_rank = 0u;
                std::uint32_t mpi_size = 1u;
                std::uint32_t reserved = 0u;
                std::uint64_t reserved2 = 0u;
            } hdr;
            QFile cf(chkPath);
            expect(cf.open(QIODevice::WriteOnly), "Create synthetic .clbmchk header");
            cf.write(reinterpret_cast<const char*>(&hdr), static_cast<qint64>(sizeof(hdr)));
        }
        ResultCatalog chkCat;
        expect(chkCat.loadFromDirectory(syncTmp.path()), "ResultCatalog discovers checkpoints directory");
        const CheckpointInfo ci = chkCat.latestCheckpoint();
        expect(ci.valid && ci.step == 320u && ci.numLevels == 2u && ci.baseGrid[0] == 64u,
               "ResultCatalog::latestCheckpoint reads CLBMCHK1 metadata accurately");

        // Write a small .vti and verify InSituSyncController parses it off the UI thread via parallel worker
        vtkNew<vtkImageData> liveImg;
        liveImg->SetDimensions(5, 5, 5);
        liveImg->SetOrigin(0.0, 0.0, 0.0);
        liveImg->SetSpacing(0.1, 0.1, 0.1);
        vtkNew<vtkFloatArray> vel;
        vel->SetName("velocity");
        vel->SetNumberOfComponents(3);
        vel->SetNumberOfTuples(liveImg->GetNumberOfPoints());
        for (vtkIdType i = 0; i < liveImg->GetNumberOfPoints(); ++i) vel->SetTuple3(i, 2.0f, 0.0f, 0.0f);
        liveImg->GetPointData()->AddArray(vel);
        FieldExportOptions liveOpts;
        liveOpts.format = FieldExportFormat::Vti;
        liveOpts.outputPath = QDir(syncTmp.path()).filePath(QStringLiteral("live_slot_0.vti"));
        QString lsum, lerr;
        expect(FieldExporter::exportDataSet(liveImg, liveOpts, lsum, lerr), "Write synthetic live_slot_0.vti");

        InSituSyncController sync;
        sync.configure(LiveSyncMode::FrontendPull, 250, 1);
        sync.setSolverActive(true, false);

        bool gotPullReq = false;
        bool gotParsed = false;
        quint64 parsedStep = 0u;
        int parsedPoints = 0;
        QEventLoop loop;
        QTimer timeout;
        timeout.setSingleShot(true);
        QObject::connect(&timeout, &QTimer::timeout, &loop, &QEventLoop::quit);
        QObject::connect(&sync, &InSituSyncController::pullBackendRequested, &loop, [&](int) {
            gotPullReq = true;
            sync.notifyBackendFieldReady(42u, liveOpts.outputPath);
        });
        QObject::connect(&sync, &InSituSyncController::datasetParsed, &loop,
                         [&](quint64 step, const QString&, vtkSmartPointer<vtkDataSet> ds, const QVector<LoadedFieldInfo>& fields) {
                             gotParsed = (ds != nullptr && !fields.isEmpty());
                             parsedStep = step;
                             parsedPoints = ds ? static_cast<int>(ds->GetNumberOfPoints()) : 0;
                             loop.quit();
                         });
        sync.requestImmediatePull(1);
        timeout.start(5000);
        loop.exec();
        sync.setSolverActive(false, false);
        expect(gotPullReq, "InSituSyncController parallel worker emitted pullBackendRequested");
        expect(gotParsed && parsedStep == 42u && parsedPoints == 125,
               "InSituSyncController parsed live field off UI thread with exact 125 points");
    }

    // 12. Completeness Suite: FieldFunctionEngine, ReportEvaluator, XY Line Profile, FFT/Strouhal,
    //     Difference Field, Design Manager metrics, Directory Attach CSV tailing, HTML Report, and deck extensions
    {
        SimulationModel m = SimulationModel::createTemplate(CaseTemplateKind::BluffBodyAerodynamics);
        m.deck.aero_ref_area = 0.25;
        m.deck.aero_ref_length = 0.5;
        m.deck.aero_flow_dir = {1.0, 0.0, 0.0};
        m.deck.aero_lift_dir = {0.0, 0.0, 1.0};
        m.deck.stop_residual_u = 1.0e-5;
        m.deck.stop_residual_patience = 4u;
        m.deck.stop_max_mach_guard = 0.45;
        m.deck.checkpoint_interval_steps = 500u;
        m.deck.checkpoint_interval_minutes = 15.0;
        m.deck.checkpoint_keep_count = 3u;
        if (!m.deck.geometries.empty()) {
            m.deck.geometries[0].rotate_deg = {5.0, 10.0, 25.0};
        }

        UserFieldFunctionSpec ufn;
        ufn.id = QStringLiteral("fn_norm_u");
        ufn.name = QStringLiteral("NormSpeed");
        ufn.expression = QStringLiteral("sqrt(ux^2 + uy^2 + uz^2) / U_ref");
        ufn.unit = QStringLiteral("-");
        m.fieldFunctions.append(ufn);

        ReportSpec rVol;
        rVol.id = QStringLiteral("rep_vol");
        rVol.name = QStringLiteral("Mean Speed");
        rVol.kind = ReportKind::VolumeAverage;
        rVol.partRef = QStringLiteral("domain_volume");
        rVol.fieldFunction = QStringLiteral("velocity");
        m.reports.append(rVol);

        ReportSpec rFlux;
        rFlux.id = QStringLiteral("rep_flux");
        rFlux.name = QStringLiteral("Outlet Mass Flow");
        rFlux.kind = ReportKind::MassFlowRate;
        rFlux.partRef = QStringLiteral("boundary:east");
        m.reports.append(rFlux);

        // Model JSON + deck TOML round-trip
        const QJsonObject jObj = m.toJson();
        SimulationModel m2;
        QString mErr;
        expect(SimulationModel::fromJson(jObj, m2, mErr), "SimulationModel round-trip with completeness extensions");
        expect(std::abs(m2.deck.aero_ref_area - 0.25) < 1e-6 && m2.deck.stop_residual_u.has_value() &&
                   m2.deck.checkpoint_interval_steps == 500u && m2.deck.checkpoint_keep_count == 3u,
               "Deck [aerodynamics], [stopping], and rolling auto-checkpoint round-tripped");
        expect(!m2.deck.geometries.empty() && std::abs(m2.deck.geometries[0].rotate_deg[2] - 25.0) < 1e-6,
               "Geometry rotate_deg round-tripped cleanly");
        expect(m2.fieldFunctions.size() == 1 && m2.reports.size() == 2,
               "Custom field functions and engineering reports persisted in model JSON");

        // Indexed geometry TOML patching for Design Manager sweeps
        const QString baseToml = QString::fromStdString(coollbm::generic::format_coollbm_deck_toml(m.deck));
        const QString rotPatched = SolverController::patchTomlParameter(
            baseToml, QStringLiteral("geometry[0].rotate_deg"), QStringLiteral("[0.0, 0.0, 45.0]"));
        expect(rotPatched.contains(QStringLiteral("rotate_deg = [0.0, 0.0, 45.0]")),
               "SolverController::patchTomlParameter patches geometry[0].rotate_deg");

        // Synthetic 3D flow field on [0..1]^3 for FieldFunctionEngine, ReportEvaluator, XY Profile & Diff Field
        vtkNew<vtkImageData> dsA;
        dsA->SetDimensions(11, 11, 11);
        dsA->SetOrigin(0.0, 0.0, 0.0);
        dsA->SetSpacing(0.1, 0.1, 0.1);
        const vtkIdType nA = dsA->GetNumberOfPoints();
        vtkNew<vtkFloatArray> velA;
        velA->SetName("velocity");
        velA->SetNumberOfComponents(3);
        velA->SetNumberOfTuples(nA);
        vtkNew<vtkFloatArray> rhoA;
        rhoA->SetName("rho");
        rhoA->SetNumberOfTuples(nA);

        vtkNew<vtkImageData> dsB;
        dsB->SetDimensions(11, 11, 11);
        dsB->SetOrigin(0.0, 0.0, 0.0);
        dsB->SetSpacing(0.1, 0.1, 0.1);
        vtkNew<vtkFloatArray> velB;
        velB->SetName("velocity");
        velB->SetNumberOfComponents(3);
        velB->SetNumberOfTuples(nA);
        vtkNew<vtkFloatArray> rhoB;
        rhoB->SetName("rho");
        rhoB->SetNumberOfTuples(nA);

        for (vtkIdType i = 0; i < nA; ++i) {
            double pt[3];
            dsA->GetPoint(i, pt);
            // Rotating shear vortex + linear ramp along X
            const double ux = 10.0 * (1.0 + pt[0]);
            const double uy = -4.0 * (pt[2] - 0.5);
            const double uz = 4.0 * (pt[1] - 0.5);
            velA->SetTuple3(i, static_cast<float>(ux), static_cast<float>(uy), static_cast<float>(uz));
            rhoA->SetValue(i, static_cast<float>(1.225 + 0.005 * pt[0]));
            velB->SetTuple3(i, 10.0f, 0.0f, 0.0f);
            rhoB->SetValue(i, 1.225f);
        }
        dsA->GetPointData()->AddArray(velA);
        dsA->GetPointData()->AddArray(rhoA);
        dsB->GetPointData()->AddArray(velB);
        dsB->GetPointData()->AddArray(rhoB);

        // Built-in derived fields & custom expression
        QString fnErr;
        expect(FieldFunctionEngine::validateExpression(ufn.expression, fnErr), "Custom field expression validates");
        auto dsP = FieldFunctionEngine::ensureField(dsA, QStringLiteral("Static Pressure"), m.deck, m.fieldFunctions, nullptr, &fnErr);
        expect(dsP && dsP->GetPointData()->GetArray("Static Pressure") != nullptr, "Computed Static Pressure");
        auto dsCp = FieldFunctionEngine::ensureField(dsP, QStringLiteral("Pressure Coefficient"), m.deck, m.fieldFunctions, nullptr, &fnErr);
        expect(dsCp && dsCp->GetPointData()->GetArray("Pressure Coefficient") != nullptr, "Computed Pressure Coefficient (Cp)");
        auto dsLam = FieldFunctionEngine::ensureField(dsCp, QStringLiteral("Lambda2"), m.deck, m.fieldFunctions, nullptr, &fnErr);
        expect(dsLam && dsLam->GetPointData()->GetArray("Lambda2") != nullptr, "Computed Lambda2 vortex criterion");
        auto dsCust = FieldFunctionEngine::ensureField(dsLam, QStringLiteral("NormSpeed"), m.deck, m.fieldFunctions, nullptr, &fnErr);
        vtkDataArray* custArr = dsCust ? dsCust->GetPointData()->GetArray("NormSpeed") : nullptr;
        expect(custArr != nullptr && custArr->GetNumberOfTuples() == nA && custArr->GetComponent(0, 0) > 0.9,
               "Evaluated custom user expression NormSpeed = sqrt(ux^2+uy^2+uz^2)/U_ref");

        // Difference field A - B
        QString diffErr;
        auto dsDiff = FieldFunctionEngine::computeDifferenceDataset(dsA, dsB, m.deck, diffErr);
        expect(dsDiff && dsDiff->GetPointData()->GetArray("delta_velocity") != nullptr &&
                   dsDiff->GetPointData()->GetArray("delta_pressure") != nullptr,
               "Computed two-solution difference field (delta_velocity, delta_pressure)");

        // Engineering ReportEvaluator: VolumeAverage, MassFlowRate & ForceCoefficients
        SimulationModel repModel = m;
        repModel.deck.origin = {0.0, 0.0, 0.0};
        repModel.deck.size = {1.0, 1.0, 1.0};
        repModel.deck.cell_size = 0.1;
        std::string rerr;
        coollbm::generic::resolve_coollbm_deck(repModel.deck, rerr);

        const ReportEvaluationResult volRes = ReportEvaluator::evaluate(rVol, repModel, dsA);
        expect(volRes.ok && volRes.value > 14.0 && volRes.value < 17.0,
               "ReportEvaluator VolumeAverage computes expected fluid mean speed");
        const ReportEvaluationResult fluxRes = ReportEvaluator::evaluate(rFlux, repModel, dsA);
        expect(fluxRes.ok && fluxRes.value > 15.0,
               "ReportEvaluator MassFlowRate integrates positive outflow mass flux");

        LiveTelemetry mockTel;
        mockTel.step = 200u;
        mockTel.hasForces = true;
        mockTel.cd = 0.42;
        mockTel.cl = -0.11;
        ReportSpec rAero;
        rAero.kind = ReportKind::ForceCoefficients;
        const ReportEvaluationResult aeroRes = ReportEvaluator::evaluate(rAero, repModel, dsA, nullptr, &mockTel);
        expect(aeroRes.ok && std::abs(aeroRes.value - 0.42) < 1e-6,
               "ReportEvaluator ForceCoefficients reports exact Cd");

        // Spatial XY Line Profile sampling
        QVector<QPointF> xyPts;
        QString xLbl, yLbl, xyErr;
        expect(VtkSceneWidget::sampleLineProfile(
                   dsA, m.deck, m.fieldFunctions, nullptr,
                   {0.0, 0.5, 0.5}, {1.0, 0.5, 0.5}, 21,
                   QStringLiteral("velocity"), 0, 1, xyPts, xLbl, yLbl, xyErr),
               "VtkSceneWidget::sampleLineProfile succeeded along X centerline");
        expect(xyPts.size() == 21 && std::abs(xyPts.first().y() - 10.0) < 0.05 && std::abs(xyPts.last().y() - 20.0) < 0.05,
               "XY Line Profile captured exact linear ux ramp from 10 to 20");

        // SpectralAnalyzer FFT / PSD / Strouhal accuracy on pure 5.0 Hz sine wave
        QVector<QPointF> wave;
        for (int k = 0; k < 512; ++k) {
            const double t = static_cast<double>(k) * 0.01; // fs = 100 Hz, T = 5.11 s
            const double y = 1.5 + 0.8 * std::sin(2.0 * 3.14159265358979323846 * 5.0 * t);
            wave.append(QPointF(t, y));
        }
        const SpectralResult sp = SpectralAnalyzer::compute(wave, 1.0, 0.0, SpectralWindow::Hann, 0.4, 10.0, true);
        expect(sp.valid && std::abs(sp.peakFrequencyHz - 5.0) < 0.1,
               "SpectralAnalyzer detected exact 5.0 Hz peak frequency");
        expect(std::abs(sp.peakStrouhal - 0.20) < 0.01,
               "SpectralAnalyzer computed exact Strouhal number St = f*D/U = 0.20");

        // Directory Attach CSV tailing + DesignManager metrics extraction + HTML Engineering Report
        QTemporaryDir dirTmp;
        expect(dirTmp.isValid(), "Completeness temp dir valid");
        QDir(dirTmp.path()).mkpath(QStringLiteral("monitors"));
        const QString csvPath = QDir(dirTmp.path()).filePath(QStringLiteral("monitors/case_monitors.csv"));
        {
            QFile mf(csvPath);
            expect(mf.open(QIODevice::WriteOnly | QIODevice::Text), "Write mock monitors CSV");
            mf.write("step,time_s,mlups,bandwidth_gbs,max_u,residual_u,kinetic_energy,cd,cl\n"
                     "100,0.1,520,120,15.2,0.004,88.5,0.38,-0.05\n"
                     "200,0.2,535,124,15.4,0.001,91.2,0.36,-0.04\n");
        }
        ParametricRunItem pItem;
        expect(DesignManagerWidget::extractMetricsFromResultDir(dirTmp.path(), pItem) &&
                   pItem.hasMetrics && pItem.finalStep == 200u && std::abs(pItem.finalCd - 0.36) < 1e-6,
               "DesignManagerWidget extracted exact final metrics from monitors CSV");

        InSituSyncController attachSync;
        int attachedRows = 0;
        QEventLoop attachLoop;
        QTimer attachTimeout;
        attachTimeout.setSingleShot(true);
        QObject::connect(&attachTimeout, &QTimer::timeout, &attachLoop, &QEventLoop::quit);
        QObject::connect(&attachSync, &InSituSyncController::attachedTelemetryBatch, &attachLoop,
                         [&](const QVector<LiveTelemetry>& batch) {
                             attachedRows += batch.size();
                             if (attachedRows >= 2) attachLoop.quit();
                         });
        attachSync.attachDirectory(dirTmp.path(), 300);
        attachTimeout.start(3000);
        attachLoop.exec();
        attachSync.detachDirectory();
        expect(attachedRows == 2, "InSituSyncController::attachDirectory tailed 2 telemetry rows off UI thread");

        const QString htmlPath = QDir(dirTmp.path()).filePath(QStringLiteral("summary_report.html"));
        QImage dummyImg(64, 48, QImage::Format_RGB32);
        dummyImg.fill(QColor("#006487"));
        QString htmlErr;
        expect(EngineeringReportExporter::exportHtml(
                   htmlPath, repModel, {{QStringLiteral("Scene 1"), QStringLiteral("Test"), dummyImg}},
                   &mockTel, QStringLiteral("test.clbm"), htmlErr),
               "EngineeringReportExporter generated self-contained HTML report");
        QFile hf(htmlPath);
        expect(hf.open(QIODevice::ReadOnly | QIODevice::Text), "Open generated HTML report");
        const QString htmlTxt = QString::fromUtf8(hf.readAll());
        expect(htmlTxt.contains(QStringLiteral("data:image/png;base64,")) &&
                   htmlTxt.contains(QStringLiteral("CoolLBM Engineering Simulation Report")),
               "HTML report contains embedded base64 PNG and header");
    }

    // 13. Bug-sweep regression suite (operator precedence, non-mutating exporter, solid masking, TOML patching,
    //     spectral edge cases, ResultCatalog step extraction, and deck round-trip/validation)
    {
        // 13a. FieldFunctionEngine: unary minus vs power precedence, extraKnownFields, SI cLat, and diff mask
        {
            vtkNew<vtkImageData> grid;
            grid->SetDimensions(4, 4, 4);
            grid->SetOrigin(0.0, 0.0, 0.0);
            grid->SetSpacing(0.25, 0.25, 0.25);
            const vtkIdType npts = grid->GetNumberOfPoints();
            vtkNew<vtkFloatArray> vel;
            vel->SetName("velocity");
            vel->SetNumberOfComponents(3);
            vel->SetNumberOfTuples(npts);
            vtkNew<vtkFloatArray> rho;
            rho->SetName("rho");
            rho->SetNumberOfTuples(npts);
            vtkNew<vtkFloatArray> customIn;
            customIn->SetName("custom_sensor");
            customIn->SetNumberOfTuples(npts);
            for (vtkIdType i = 0; i < npts; ++i) {
                vel->SetTuple3(i, 3.0f, 0.0f, 0.0f);
                rho->SetValue(i, 1.325f);
                customIn->SetValue(i, 4.0f);
            }
            grid->GetPointData()->AddArray(vel);
            grid->GetPointData()->AddArray(rho);
            grid->GetPointData()->AddArray(customIn);

            QString valErr;
            expect(!FieldFunctionEngine::validateExpression(QStringLiteral("custom_sensor * 2"), valErr),
                   "validateExpression rejects unknown identifier without extraKnownFields");
            expect(FieldFunctionEngine::validateExpression(
                       QStringLiteral("custom_sensor * 2"), valErr, {QStringLiteral("custom_sensor")}),
                   "validateExpression accepts dataset identifier via extraKnownFields");

            SimulationModel fm = SimulationModel::createTemplate(CaseTemplateKind::BluffBodyAerodynamics);
            fm.deck.unit_mode = coollbm::generic::UnitMode::SI;
            fm.deck.density = 1.225;
            fm.deck.reference_velocity = 10.0;
            fm.deck.lbm_reference_velocity = 0.05;
            fm.deck.resolved_dx = 0.0; // intentionally stale/uninitialized to verify cLat = uRef/uLbm directly
            fm.deck.resolved_dt = 0.0;

            UserFieldFunctionSpec fnNegPow;
            fnNegPow.id = QStringLiteral("fn_neg_pow");
            fnNegPow.name = QStringLiteral("NegPowCheck");
            fnNegPow.expression = QStringLiteral("-ux^2 + 2^-3");
            UserFieldFunctionSpec fnSensor;
            fnSensor.id = QStringLiteral("fn_sensor");
            fnSensor.name = QStringLiteral("DoubleSensor");
            fnSensor.expression = QStringLiteral("custom_sensor * 2.5");
            QVector<UserFieldFunctionSpec> fns = {fnNegPow, fnSensor};

            QString evalErr;
            auto aug1 = FieldFunctionEngine::ensureField(grid, QStringLiteral("NegPowCheck"), fm.deck, fns, nullptr, &evalErr);
            vtkDataArray* negArr = aug1 ? aug1->GetPointData()->GetArray("NegPowCheck") : nullptr;
            expect(negArr != nullptr && std::abs(negArr->GetComponent(0, 0) - (-9.0 + 0.125)) < 1e-4,
                   "FieldFunctionEngine evaluates -ux^2 + 2^-3 with exact mathematical precedence (-8.875)");

            auto aug2 = FieldFunctionEngine::ensureField(aug1, QStringLiteral("DoubleSensor"), fm.deck, fns, nullptr, &evalErr);
            vtkDataArray* sensArr = aug2 ? aug2->GetPointData()->GetArray("DoubleSensor") : nullptr;
            expect(sensArr != nullptr && std::abs(sensArr->GetComponent(0, 0) - 10.0) < 1e-4,
                   "FieldFunctionEngine evaluates arbitrary dataset field custom_sensor");

            auto augP = FieldFunctionEngine::ensureField(grid, QStringLiteral("Static Pressure"), fm.deck, {}, nullptr, &evalErr);
            vtkDataArray* pArr = augP ? augP->GetPointData()->GetArray("Static Pressure") : nullptr;
            // cLat = 10 / 0.05 = 200; cs2_phys = (1/3) * 40000; dP = (1.325 - 1.225) * cs2_phys = 1333.333...
            expect(pArr != nullptr && std::abs(pArr->GetComponent(0, 0) - (0.1 * (200.0 * 200.0) / 3.0)) < 1.0,
                   "Static Pressure computes cLat = uRef/uLbm cleanly even when resolved_dt is 0");

            // Difference dataset: zero common fields error + partial overlap valid-mask zeroing
            vtkNew<vtkImageData> dsOnlyFoo;
            dsOnlyFoo->SetDimensions(4, 4, 4);
            vtkNew<vtkFloatArray> fooArr;
            fooArr->SetName("only_foo");
            fooArr->SetNumberOfTuples(64);
            fooArr->FillValue(1.0f);
            dsOnlyFoo->GetPointData()->AddArray(fooArr);
            QString diffErr;
            auto badDiff = FieldFunctionEngine::computeDifferenceDataset(grid, dsOnlyFoo, fm.deck, diffErr);
            expect(!badDiff && !diffErr.isEmpty(),
                   "computeDifferenceDataset returns explicit error when datasets share no common fields");

            vtkNew<vtkImageData> shiftedB;
            shiftedB->SetDimensions(4, 4, 4);
            shiftedB->SetOrigin(0.5, 0.0, 0.0); // only covers x in [0.5, 1.25], leaving x < 0.5 outside
            shiftedB->SetSpacing(0.25, 0.25, 0.25);
            vtkNew<vtkFloatArray> velB;
            velB->SetName("velocity");
            velB->SetNumberOfComponents(3);
            velB->SetNumberOfTuples(64);
            for (vtkIdType i = 0; i < 64; ++i) velB->SetTuple3(i, 1.0f, 0.0f, 0.0f);
            shiftedB->GetPointData()->AddArray(velB);
            auto partialDiff = FieldFunctionEngine::computeDifferenceDataset(grid, shiftedB, fm.deck, diffErr);
            vtkDataArray* dVel = partialDiff ? partialDiff->GetPointData()->GetArray("delta_velocity") : nullptr;
            // Point 0 is at x=0.0 (outside shiftedB -> masked to 0), Point 3 is at x=0.75 (inside -> 3 - 1 = 2)
            expect(dVel != nullptr && std::abs(dVel->GetComponent(0, 0)) < 1e-5 && std::abs(dVel->GetComponent(3, 0) - 2.0) < 1e-4,
                   "computeDifferenceDataset zeros out-of-bounds points via vtkValidPointMask");
        }

        // 13b. FieldExporter: non-mutation, restrictSelectedFields, .vti rejection on unstructured, fine-grid VOI
        {
            vtkNew<vtkImageData> fineImg;
            fineImg->SetDimensions(5, 5, 5);
            fineImg->SetOrigin(0.0, 0.0, 0.0);
            fineImg->SetSpacing(1.0e-5, 1.0e-5, 1.0e-5);
            const vtkIdType npts = fineImg->GetNumberOfPoints();
            vtkNew<vtkFloatArray> vel;
            vel->SetName("velocity");
            vel->SetNumberOfComponents(3);
            vel->SetNumberOfTuples(npts);
            vtkNew<vtkFloatArray> rho;
            rho->SetName("rho");
            rho->SetNumberOfTuples(npts);
            for (vtkIdType i = 0; i < npts; ++i) {
                double p[3];
                fineImg->GetPoint(i, p);
                vel->SetTuple3(i, static_cast<float>(p[1] * 1e5), static_cast<float>(-p[0] * 1e5), 0.0f);
                rho->SetValue(i, 1.0f);
            }
            fineImg->GetPointData()->AddArray(vel);
            fineImg->GetPointData()->AddArray(rho);

            QTemporaryDir expTmp;
            expect(expTmp.isValid(), "FieldExporter regression temp dir valid");

            FieldExportOptions opts;
            opts.format = FieldExportFormat::Vti;
            opts.outputPath = QDir(expTmp.path()).filePath(QStringLiteral("vort_only.vti"));
            opts.useBoundingBox = false;
            opts.restrictSelectedFields = true;
            opts.selectedFields.clear();
            opts.computeVorticity = true;
            QString sum, err;
            expect(FieldExporter::exportDataSet(fineImg, opts, sum, err),
                   "FieldExporter exports derived-only fields with restrictSelectedFields");
            expect(fineImg->GetPointData()->GetArray("velocity") != nullptr &&
                       fineImg->GetPointData()->GetArray("rho") != nullptr &&
                       fineImg->GetPointData()->GetArray("Vorticity") == nullptr,
                   "FieldExporter does not mutate input dataset arrays");

            vtkNew<vtkXMLImageDataReader> r;
            r->SetFileName(opts.outputPath.toUtf8().constData());
            r->Update();
            vtkImageData* outImg = r->GetOutput();
            expect(outImg != nullptr &&
                       outImg->GetPointData()->GetArray("Vorticity") != nullptr &&
                       outImg->GetPointData()->GetArray("velocity") == nullptr &&
                       outImg->GetPointData()->GetArray("rho") == nullptr,
                   "FieldExporter restrictSelectedFields keeps only requested derived field");

            FieldExportOptions fineBoxOpts;
            fineBoxOpts.useBoundingBox = true;
            fineBoxOpts.bounds = {1.0e-5, 3.0e-5, 1.0e-5, 3.0e-5, 0.0, 2.0e-5};
            const FieldExportEstimate fineEst = FieldExporter::estimate(fineImg, fineBoxOpts);
            expect(fineEst.valid && fineEst.dimensions[0] == 3 && fineEst.dimensions[1] == 3 && fineEst.dimensions[2] == 3,
                   "FieldExporter fine-grid VOI uses dimensionless spacing epsilon accurately");

            vtkNew<vtkUnstructuredGrid> ug;
            FieldExportOptions badVtiOpts;
            badVtiOpts.format = FieldExportFormat::Vti;
            badVtiOpts.outputPath = QDir(expTmp.path()).filePath(QStringLiteral("bad.vti"));
            expect(!FieldExporter::exportDataSet(ug, badVtiOpts, sum, err) && !err.isEmpty(),
                   "FieldExporter rejects VTI format on unstructured datasets instead of writing legacy VTK");
        }

        // 13c. ReportEvaluator: exact boundary area + solid masking on surface & volume reports
        {
            vtkNew<vtkImageData> ds;
            ds->SetDimensions(5, 5, 5);
            ds->SetOrigin(0.05, 0.05, 0.05); // cell-centered inside [0, 1]^3
            ds->SetSpacing(0.225, 0.225, 0.225);
            const vtkIdType npts = ds->GetNumberOfPoints();
            vtkNew<vtkFloatArray> vel;
            vel->SetName("velocity");
            vel->SetNumberOfComponents(3);
            vel->SetNumberOfTuples(npts);
            vtkNew<vtkFloatArray> rho;
            rho->SetName("rho");
            rho->SetNumberOfTuples(npts);
            vtkNew<vtkIntArray> flags;
            flags->SetName("flags");
            flags->SetNumberOfTuples(npts);
            for (vtkIdType i = 0; i < npts; ++i) {
                double p[3];
                ds->GetPoint(i, p);
                const bool isSolid = (p[1] > 0.51);
                flags->SetValue(i, isSolid ? 1 : 0);
                vel->SetTuple3(i, isSolid ? 100.0f : 2.0f, 0.0f, 0.0f);
                rho->SetValue(i, 1.0f);
            }
            ds->GetPointData()->AddArray(vel);
            ds->GetPointData()->AddArray(rho);
            ds->GetPointData()->AddArray(flags);

            SimulationModel rm = SimulationModel::createTemplate(CaseTemplateKind::BluffBodyAerodynamics);
            rm.deck.has_resolution = false;
            rm.deck.has_size = true;
            rm.deck.origin = {0.0, 0.0, 0.0};
            rm.deck.size = {1.0, 1.0, 1.0};
            rm.deck.cell_size = 0.2;
            std::string derr;
            expect(coollbm::generic::resolve_coollbm_deck(rm.deck, derr),
                   "ReportEvaluator regression deck resolves cleanly");

            ReportSpec rVol;
            rVol.kind = ReportKind::VolumeAverage;
            rVol.partRef = QStringLiteral("domain_volume");
            rVol.fieldFunction = QStringLiteral("velocity");
            const ReportEvaluationResult vRes = ReportEvaluator::evaluate(rVol, rm, ds);
            expect(vRes.ok && std::abs(vRes.value - 2.0) < 1e-3 && vRes.areaOrVolume > 0.0,
                   "ReportEvaluator VolumeAverage excludes solid cells (flags&1) and reports non-zero volume");

            ReportSpec rSurf;
            rSurf.kind = ReportKind::SurfaceAverage;
            rSurf.partRef = QStringLiteral("boundary:east");
            rSurf.fieldFunction = QStringLiteral("velocity");
            const ReportEvaluationResult sRes = ReportEvaluator::evaluate(rSurf, rm, ds);
            expect(sRes.ok && std::abs(sRes.value - 2.0) < 0.05 && sRes.areaOrVolume > 0.35 && sRes.areaOrVolume < 0.65,
                   "ReportEvaluator SurfaceAverage masks solid half on full-area east boundary face");
        }

        // 13d. SolverController::patchTomlParameter: section scoping, comment stripping, conflicting keys, OOB
        {
            const QString src = QStringLiteral(
                "[domain]\n"
                "resolution = [32, 32, 32] # base grid\n"
                "[physics]\n"
                "kinematic_viscosity = 0.01\n"
                "[[geometry]]\n"
                "kind = \"box\"\n"
                "name = \"box #1\"\n"
                "rotate_deg = [\n"
                "  0.0,\n"
                "  0.0,\n"
                "  0.0\n"
                "]\n"
                "[time]\n"
                "duration = 2.0\n");

            bool okPatch = false;
            const QString p1 = SolverController::patchTomlParameter(
                src, QStringLiteral("domain.cell_size"), QStringLiteral("0.05"), &okPatch);
            expect(okPatch && p1.contains(QStringLiteral("cell_size = 0.05")) && !p1.contains(QStringLiteral("resolution =")),
                   "patchTomlParameter inserts cell_size and removes conflicting resolution");

            const QString p2 = SolverController::patchTomlParameter(
                p1, QStringLiteral("time.steps"), QStringLiteral("250"), &okPatch);
            expect(okPatch && p2.contains(QStringLiteral("steps = 250")) && !p2.contains(QStringLiteral("duration =")),
                   "patchTomlParameter inserts steps and removes conflicting duration");

            const QString p3 = SolverController::patchTomlParameter(
                p2, QStringLiteral("geometry[0].rotate_deg"), QStringLiteral("[0.0, 0.0, 15.0]"), &okPatch);
            expect(okPatch && p3.contains(QStringLiteral("rotate_deg = [0.0, 0.0, 15.0]")) && !p3.contains(QStringLiteral("  0.0,\n")),
                   "patchTomlParameter cleanly replaces multi-line array value inside [[geometry]]");

            bool oobPatched = true;
            SolverController::patchTomlParameter(
                p3, QStringLiteral("geometry[9].rotate_deg"), QStringLiteral("[0.0, 0.0, 30.0]"), &oobPatched);
            expect(!oobPatched, "patchTomlParameter reports patched=false for out-of-bounds geometry[9]");

            // Ensure new key in [physics] is NOT appended inside [[geometry]]
            const QString p4 = SolverController::patchTomlParameter(
                src, QStringLiteral("physics.density"), QStringLiteral("1.2"), &okPatch);
            const int idxPhys = p4.indexOf(QStringLiteral("[physics]"));
            const int idxDens = p4.indexOf(QStringLiteral("density = 1.2"));
            const int idxGeom = p4.indexOf(QStringLiteral("[[geometry]]"));
            expect(okPatch && idxDens > idxPhys && idxDens < idxGeom,
                   "patchTomlParameter inserts new [physics] key before [[geometry]]");
        }

        // 13e. SpectralAnalyzer: constant signal peakFrequencyHz == 0 & exact duplicate timestamp averaging
        {
            QVector<QPointF> flat;
            for (int k = 0; k < 64; ++k) flat.append(QPointF(k * 0.01, 5.0));
            const SpectralResult flatRes = SpectralAnalyzer::compute(flat, 1.0, 0.0, SpectralWindow::Hann, 1.0, 1.0, true);
            expect(flatRes.valid && flatRes.peakFrequencyHz == 0.0 && flatRes.peakPsd == 0.0,
                   "SpectralAnalyzer reports peakFrequencyHz == 0.0 for constant signal");

            QVector<QPointF> dup;
            dup.append(QPointF(0.0, 1.0));
            dup.append(QPointF(0.0, 2.0));
            dup.append(QPointF(0.0, 6.0)); // exact average = 3.0
            for (int k = 1; k < 64; ++k) dup.append(QPointF(k * 0.01, 3.0));
            const SpectralResult dupRes = SpectralAnalyzer::compute(dup, 1.0, 0.0, SpectralWindow::Rectangular, 1.0, 1.0, true);
            expect(dupRes.valid && std::abs(dupRes.signalMean - 3.0) < 1e-6 && dupRes.peakPsd < 1e-12,
                   "SpectralAnalyzer averages duplicate timestamps with exact sum/count");
        }

        // 13f. ResultCatalog: .clbmchk binary header step preserved & last digit group on field filenames
        {
            QTemporaryDir rcTmp;
            expect(rcTmp.isValid(), "ResultCatalog regression temp dir valid");
            QDir(rcTmp.path()).mkpath(QStringLiteral("vtk"));
            QDir(rcTmp.path()).mkpath(QStringLiteral("checkpoints"));
            {
                QFile vf(QDir(rcTmp.path()).filePath(QStringLiteral("case2_step_000500.vtk")));
                expect(vf.open(QIODevice::WriteOnly), "Create numbered case2_step_000500.vtk");
                vf.write("# vtk DataFile Version 3.0\n");
            }
            {
                struct MockHeader {
                    char magic[8] = {'C', 'L', 'B', 'M', 'C', 'H', 'K', '1'};
                    std::uint32_t version = 1u;
                    std::uint32_t num_levels = 1u;
                    std::uint64_t step = 777u;
                    double time_s = 3.5;
                    std::uint32_t base_nx = 32u, base_ny = 32u, base_nz = 32u;
                    std::uint32_t mpi_rank = 0u, mpi_size = 1u, reserved = 0u;
                    std::uint64_t reserved2 = 0u;
                } hdr;
                QFile cf(QDir(rcTmp.path()).filePath(QStringLiteral("checkpoints/auto_2.clbmchk")));
                expect(cf.open(QIODevice::WriteOnly), "Create auto_2.clbmchk with header step=777");
                cf.write(reinterpret_cast<const char*>(&hdr), static_cast<qint64>(sizeof(hdr)));
            }
            ResultCatalog cat;
            expect(cat.loadFromDirectory(rcTmp.path()), "ResultCatalog loads regression dir");
            expect(cat.fieldEntries().size() == 1 && cat.fieldEntries().first().step == 500u,
                   "ResultCatalog parses last digit group (500) instead of case prefix (2)");
            expect(cat.latestCheckpoint().valid && cat.latestCheckpoint().step == 777u,
                   "ResultCatalog preserves CLBMCHK1 header step (777) over auto_2 filename digit");
        }

        // 13g. Core deck round-trip for newly persisted fields & Lattice gpu_split validation
        {
            coollbm::generic::CoolLBMDeck d = SimulationModel::createTemplate(CaseTemplateKind::LidDrivenCavity3D).deck;
            d.unit_mode = coollbm::generic::UnitMode::Lattice;
            d.resolution = {16u, 16u, 16u};
            d.lbm_reference_velocity = 0.08;
            d.sgs.fixed_eddy_viscosity = 0.0042f;
            d.wall_model.molecular_nu_m2_s = 1.8e-5;
            d.particles.enabled = true;
            d.particles.automatic_min_m = {0.1, 0.2, 0.3};
            d.particles.automatic_max_m = {0.9, 0.8, 0.7};
            d.output_clip_enabled = true;
            d.output_clip_min = {0.123456789, 0.2, 0.3};
            d.output_clip_max = {0.987654321, 0.8, 0.7};

            const std::string txt = coollbm::generic::format_coollbm_deck_toml(d);
            coollbm::generic::CoolLBMDeck parsed;
            std::string perr;
            expect(coollbm::generic::parse_coollbm_deck_text(txt, "", parsed, perr),
                   "Core deck round-trip parses extended Lattice/SGS/wall/particle fields");
            expect(std::abs(parsed.lbm_reference_velocity - 0.08) < 1e-6 &&
                       std::abs(parsed.sgs.fixed_eddy_viscosity - 0.0042f) < 1e-6 &&
                       std::abs(parsed.wall_model.molecular_nu_m2_s - 1.8e-5) < 1e-9 &&
                       parsed.particles.automatic_min_m.has_value() &&
                       std::abs((*parsed.particles.automatic_min_m)[1] - 0.2) < 1e-6 &&
                       parsed.particles.automatic_max_m.has_value() &&
                       std::abs((*parsed.particles.automatic_max_m)[2] - 0.7) < 1e-6 &&
                       std::abs(parsed.output_clip_min[0] - 0.123456789) < 1e-8,
                   "Core deck TOML preserves lbm_reference_velocity, fixed_eddy_viscosity, molecular_nu, particle bounds, and 12-digit clip bounds");

            parsed.gpu_split = {3u, 1u, 1u}; // 16 aligns down to 15 in Lattice mode
            expect(coollbm::generic::resolve_coollbm_deck(parsed, perr) && parsed.resolved_grid[0] == 15u,
                   "Core resolve_coollbm_deck aligns resolved_grid to gpu_split multiple in Lattice mode");
            parsed.gpu_split = {9u, 1u, 1u}; // 16 < 2 * 9 -> must fail in Lattice mode!
            expect(!coollbm::generic::resolve_coollbm_deck(parsed, perr),
                   "Core resolve_coollbm_deck rejects grid < 2*gpu_split in Lattice mode");
            parsed.gpu_split = {0u, 1u, 1u};
            expect(!coollbm::generic::resolve_coollbm_deck(parsed, perr),
                   "Core resolve_coollbm_deck rejects gpu_split == 0 in Lattice mode");
        }

        // 13h. KBC collision operator & all KBC options TOML + project JSON round-trip
        {
            SimulationModel kbcModel = SimulationModel::createTemplate(CaseTemplateKind::LidDrivenCavity3D);
            kbcModel.deck.velocity_set = Momentum_Lattice::Q27;
            kbcModel.deck.collision = Collision_Operator::KBC;
            kbcModel.deck.kbc.variant = KBC_Variant::C2;
            kbcModel.deck.kbc.equilibrium = KBC_Equilibrium::Entropic;
            kbcModel.deck.kbc.fallback = KBC_Fallback_Mode::BGK;
            kbcModel.deck.kbc.omega_h_min = 0.15f;
            kbcModel.deck.kbc.omega_h_max = 1.92f;
            kbcModel.deck.kbc.denom_eps = 1.0e-10f;
            kbcModel.deck.kbc.newton_iters = 2u;
            kbcModel.deck.kbc.positivity_guard = true;

            const QJsonObject kbcJson = kbcModel.toJson();
            SimulationModel kbcRestored;
            QString kerr;
            expect(SimulationModel::fromJson(kbcJson, kbcRestored, kerr),
                   "KBC SimulationModel JSON + TOML round-trip succeeded");
            expect(kbcRestored.deck.collision == Collision_Operator::KBC &&
                       kbcRestored.deck.kbc.variant == KBC_Variant::C2 &&
                       kbcRestored.deck.kbc.equilibrium == KBC_Equilibrium::Entropic &&
                       kbcRestored.deck.kbc.fallback == KBC_Fallback_Mode::BGK &&
                       std::abs(kbcRestored.deck.kbc.omega_h_min - 0.15f) < 1e-5f &&
                       std::abs(kbcRestored.deck.kbc.omega_h_max - 1.92f) < 1e-5f &&
                       std::abs(kbcRestored.deck.kbc.denom_eps - 1.0e-10f) < 1e-14f &&
                       kbcRestored.deck.kbc.newton_iters == 2u &&
                       kbcRestored.deck.kbc.positivity_guard,
                   "KBC SimulationModel preserves all 8 KBC parameters across project archive round-trip");
        }

        // 13i. Fully compressible DDF-KBC (D3Q27) TOML + project JSON + SI Mach-matching diagnostics round-trip
        {
            SimulationModel compModel = SimulationModel::createTemplate(CaseTemplateKind::BluffBodyAerodynamics);
            compModel.deck.unit_mode = coollbm::generic::UnitMode::SI;
            compModel.deck.reference_velocity = 180.0; // Ma ~ 0.52 at 298.15 K
            compModel.deck.reference_temperature = 298.15;
            compModel.deck.velocity_set = Momentum_Lattice::Q27;
            compModel.deck.collision = Collision_Operator::KBC;
            expect(compModel.deck.kbc.variant == KBC_Variant::Auto, "New projects use automatic KBC selection");
            compModel.deck.kbc.compressible = true;
            compModel.deck.kbc.adiabatic_gamma = 1.4f;
            compModel.deck.kbc.prandtl = 0.72f;
            compModel.deck.kbc.reference_temperature = 0.18f;
            compModel.deck.kbc.cubic_correction = true;
            compModel.deck.kbc.energy_ghost = KBC_Energy_Ghost_Mode::Entropic;
            compModel.deck.kbc.viscosity_temp_exponent = 0.67f;
            compModel.deck.kbc.match_physical_mach = true;
            compModel.deck.kbc.specific_gas_constant = 287.1f;

            const QJsonObject compJson = compModel.toJson();
            SimulationModel compRestored;
            QString cerr;
            expect(SimulationModel::fromJson(compJson, compRestored, cerr),
                   "Compressible KBC SimulationModel JSON + TOML round-trip succeeded");
            expect(compRestored.deck.is_kbc_compressible() &&
                       compRestored.deck.kbc.variant == KBC_Variant::Auto &&
                       compRestored.deck.kbc.resolved_variant() == KBC_Variant::N1 &&
                       compRestored.deck.thermal_enabled &&
                       compRestored.deck.thermal_lattice == Temperature_Lattice::Q27 &&
                       std::abs(compRestored.deck.kbc.adiabatic_gamma - 1.4f) < 1e-5f &&
                       std::abs(compRestored.deck.kbc.prandtl - 0.72f) < 1e-5f &&
                       std::abs(compRestored.deck.kbc.reference_temperature - 0.18f) < 1e-5f &&
                       compRestored.deck.kbc.cubic_correction &&
                       compRestored.deck.kbc.energy_ghost == KBC_Energy_Ghost_Mode::Entropic &&
                       std::abs(compRestored.deck.kbc.viscosity_temp_exponent - 0.67f) < 1e-5f &&
                       compRestored.deck.kbc.match_physical_mach &&
                       std::abs(compRestored.deck.kbc.specific_gas_constant - 287.1f) < 1e-3f,
                   "Compressible KBC SimulationModel preserves all 9 compressible parameters across round-trip");
            const SimulationDiagnostics diag = compRestored.computeDiagnostics();
            const double expectedMach = 180.0 / std::sqrt(1.4 * 287.1 * 298.15);
            expect(diag.valid && std::abs(diag.mach - expectedMach) < 1.0e-3,
                   "Compressible KBC SI diagnostics match true physical Mach number");
        }

        // Rotating machinery template + TOML + project JSON round-trip
        {
            SimulationModel rot = SimulationModel::createTemplate(CaseTemplateKind::RotatingRotorHover);
            expect(!rot.deck.geometries.empty() && rot.deck.geometries[0].is_rotating(),
                   "RotatingRotorHover template defines a rotating rotor geometry");
            rot.deck.geometries[0].initial_angle_deg = 37.5;
            rot.deck.geometries[0].ramp_steps = 120u;
            const QJsonObject rotJson = rot.toJson();
            SimulationModel rotRestored;
            QString rerr;
            expect(SimulationModel::fromJson(rotJson, rotRestored, rerr),
                   "RotatingRotorHover model JSON + TOML round-trip succeeded");
            expect(!rotRestored.deck.geometries.empty() &&
                       std::abs(rotRestored.deck.geometries[0].rpm - 1000.0) < 1e-6 &&
                       rotRestored.deck.geometries[0].has_rotation_center &&
                       std::abs(rotRestored.deck.geometries[0].rotation_center[2] - 2.5) < 1e-6 &&
                       std::abs(rotRestored.deck.geometries[0].initial_angle_deg - 37.5) < 1e-6 &&
                       std::abs(rotRestored.deck.geometries[0].ramp_duration - 0.02) < 1e-6 &&
                       rotRestored.deck.geometries[0].ramp_steps == 120u,
                   "Rotating geometry fields (rpm, rotation_center, rotation_axis, initial_angle_deg, ramp_duration, ramp_steps) round-tripped cleanly");
        }

        // 14. 3D Box Nesting + WALE/Vreman + Curved Wall + Multi-GPU/MPI + Multi-Level ResultCatalog + CELL_MASKED Masking
        {
            SimulationModel aero = SimulationModel::createTemplate(CaseTemplateKind::BoxNestedExternalAero);
            aero.deck.gpu_split = {2u, 2u, 1u};
            const SimulationDiagnostics d = aero.computeDiagnostics();
            expect(d.valid, "BoxNestedExternalAero template diagnostics valid under 4-GPU split [2,2,1]");
            expect(d.boxLevels.size() == 3, "BoxNestedExternalAero resolves 3 levels (L0, L1, L2)");
            expect(d.boxLevels[1].res[0] % 2u == 0u && d.boxLevels[1].res[1] % 2u == 0u &&
                       d.boxLevels[2].res[0] % 2u == 0u && d.boxLevels[2].res[1] % 2u == 0u,
                   "3D refinement box child resolutions snap cleanly to gpu_split=[2,2,1] multiples");
            expect(d.totalNestedCells > d.baseCells && d.totalUpdatesPerCoarseStep > static_cast<double>(d.totalNestedCells),
                   "3D box nesting diagnostics report exact total cells and effective updates per coarse step");

            // Round-trip WALE/Vreman + curved_wall + moving_voxels=false + [[nesting.boxes]] via JSON & TOML
            SimulationModel balanced;
            QString balanceError;
            expect(SimulationModel::fromJson(aero.toJson(), balanced, balanceError) &&
                       balanced.deck.curved_wall.pressure_integration == coollbm::solver::Curved_Wall_Pressure_Integration::MomentumBalance,
                   "New aerodynamic models round-trip the default link impulse reaction");
            aero.deck.geometries[0].moving_voxels = false;
            aero.deck.geometries[0].rpm = -1200.0;
            aero.deck.curved_wall.pressure_integration = coollbm::solver::Curved_Wall_Pressure_Integration::StlTangent;
            aero.deck.curved_wall.confined_bounce_back = true;
            aero.deck.curved_wall.friction_length_m = 0.125f;
            aero.deck.curved_wall.transition_re = 400000.0f;
            aero.deck.geometries[0].rotation_axis = {0.0, 1.0, 0.0};
            const QJsonObject aeroJson = aero.toJson();
            SimulationModel aero2;
            QString aerr;
            expect(SimulationModel::fromJson(aeroJson, aero2, aerr), "BoxNestedExternalAero JSON/TOML round-trip succeeded");
            expect(aero2.deck.sgs.model == Subgrid_Model::WALE &&
                       aero2.deck.curved_wall.enabled &&
                       aero2.deck.curved_wall.mode == coollbm::solver::Curved_Wall_Mode::WallModel &&
                       aero2.deck.curved_wall.pressure_integration == coollbm::solver::Curved_Wall_Pressure_Integration::StlTangent &&
                       aero2.deck.curved_wall.confined_bounce_back &&
                       aero2.deck.curved_wall.friction_length_m == 0.125f &&
                       aero2.deck.curved_wall.transition_re == 400000.0f &&
                       aero2.deck.nesting_boxes.size() == 2u &&
                       !aero2.deck.geometries[0].moving_voxels &&
                       aero2.deck.geometries[0].curved_wall.value_or(false),
                   "WALE SGS, Reichardt curved_wall, [[nesting.boxes]], and static tangential moving_voxels=false round-tripped");

            // Dotted array-of-tables patchTomlParameter for nesting.boxes[0].min
            const QString aeroToml = QString::fromStdString(coollbm::generic::format_coollbm_deck_toml(aero.deck));
            bool patchedBox = false;
            const QString patchedAeroToml = SolverController::patchTomlParameter(
                aeroToml, QStringLiteral("nesting.boxes[0].min"), QStringLiteral("[-1.5, -1.5, 0.0]"), &patchedBox);
            expect(patchedBox && patchedAeroToml.contains(QStringLiteral("min = [-1.5, -1.5, 0.0]")),
                   "SolverController::patchTomlParameter patches dotted array-of-tables key nesting.boxes[0].min");

            // HPC exporter emits CUDA-Aware MPI environment flags for multi-GPU jobs
            QTemporaryDir hpcTmp;
            HpcExportOptions hpcOpts;
            hpcOpts.targetDir = hpcTmp.path();
            hpcOpts.nodes = 2;
            hpcOpts.gpusPerNode = 4;
            hpcOpts.tasksPerNode = 4;
            hpcOpts.cpusPerTask = 16;
            hpcOpts.cudaAwareMpi = true;
            QString hpcSum, hpcErr;
            expect(HpcExporter::exportBundle(aero, hpcOpts, hpcSum, hpcErr), "HpcExporter exports multi-node box-nested bundle");
            QFile slurmFile(QDir(hpcTmp.path()).filePath(QStringLiteral("run_slurm.sh")));
            expect(slurmFile.open(QIODevice::ReadOnly), "Read generated run_slurm.sh");
            const QString slurmText = QString::fromUtf8(slurmFile.readAll());
            expect(slurmText.contains(QStringLiteral("MPICH_GPU_SUPPORT_ENABLED=1")) &&
                       slurmText.contains(QStringLiteral("COOLLBM_CUDA_AWARE_MPI=1")) &&
                       slurmText.contains(QStringLiteral("--cpus-per-task=16")),
                   "HpcExporter writes CUDA-aware MPI env vars and custom cpus-per-task");

            // Multi-level ResultCatalog grouping (_L0, _L1, _L2)
            QTemporaryDir mlTmp;
            for (const QString& fn : {QStringLiteral("car_L0_000100.vtk"),
                                      QStringLiteral("car_L1_000100.vtk"),
                                      QStringLiteral("car_L2_000100.vtk")}) {
                QFile f(QDir(mlTmp.path()).filePath(fn));
                expect(f.open(QIODevice::WriteOnly), "Create multi-level VTK stub");
                f.write("# vtk DataFile Version 3.0\n");
            }
            ResultCatalog mlCat;
            expect(mlCat.loadFromDirectory(mlTmp.path()), "ResultCatalog loads multi-level _L0/_L1/_L2 outputs");
            const QVector<int> lvls = mlCat.availableFieldLevels();
            expect(lvls.size() == 3 && lvls[0] == 0 && lvls[1] == 1 && lvls[2] == 2,
                   "ResultCatalog extracts available nested levels [0, 1, 2]");
            expect(mlCat.fieldEntries(1).size() == 1 && mlCat.fieldEntries(1).first().level == 1,
                   "ResultCatalog filters field entries cleanly by level L1");

            // ReportEvaluator excludes CELL_MASKED (0x20) overlap hole points from volume averages
            vtkNew<vtkImageData> gasDs;
            gasDs->SetDimensions(4, 2, 2);
            gasDs->SetOrigin(0.0, 0.0, 0.0);
            gasDs->SetSpacing(1.0, 1.0, 1.0);
            const vtkIdType nGas = gasDs->GetNumberOfPoints();
            vtkNew<vtkFloatArray> gasVel;
            gasVel->SetName("velocity");
            gasVel->SetNumberOfComponents(3);
            gasVel->SetNumberOfTuples(nGas);
            vtkNew<vtkFloatArray> gasFlags;
            gasFlags->SetName("flags");
            gasFlags->SetNumberOfTuples(nGas);
            for (vtkIdType i = 0; i < nGas; ++i) {
                double pt[3];
                gasDs->GetPoint(i, pt);
                const bool isGasHole = (pt[0] >= 2.0);
                gasVel->SetTuple3(i, isGasHole ? 999.0f : 10.0f, 0.0f, 0.0f);
                gasFlags->SetValue(i, isGasHole ? 32.0f : 0.0f); // 0x20 = CELL_MASKED
            }
            gasDs->GetPointData()->AddArray(gasVel);
            gasDs->GetPointData()->AddArray(gasFlags);
            ReportSpec gasRep;
            gasRep.kind = ReportKind::VolumeAverage;
            gasRep.partRef = QStringLiteral("domain_volume");
            gasRep.fieldFunction = QStringLiteral("velocity");
            ReportEvaluationResult gasEval = ReportEvaluator::evaluate(gasRep, aero, gasDs.Get());
            expect(gasEval.ok && std::abs(gasEval.value - 10.0) < 1.0e-3,
                   "ReportEvaluator excludes CELL_MASKED (0x20) coarse-overlap cells from VolumeAverage");

            // FieldFunctionEngine TLS unit
            expect(FieldFunctionEngine::fieldUnit(QStringLiteral("tls"), aero.deck) == QStringLiteral("m"),
                   "FieldFunctionEngine returns 'm' unit for turbulent length scale (tls)");
        }
    }

    // 14. Aeroacoustics GUI model, tree, inspector, archive, and ResultCatalog integration
    {
        SimulationModel acModel = SimulationModel::createTemplate(CaseTemplateKind::LidDrivenCavity3D);
        acModel.deck.acoustics.enabled = true;
        acModel.deck.acoustics.start_step = 50u;
        acModel.deck.acoustics.sample_stride = 2u;
        acModel.deck.acoustics.near_field.enabled = true;
        acModel.deck.acoustics.near_field.field_enabled = true;
        acModel.deck.acoustics.near_field.roi_enabled = true;
        acModel.deck.acoustics.near_field.roi_min = {0.2, 0.2, 0.2};
        acModel.deck.acoustics.near_field.roi_max = {0.8, 0.8, 0.8};
        coollbm::acoustics::ReceiverSpec mic;
        mic.name = "nf_mic_1";
        mic.kind = coollbm::acoustics::ArrayKind::Point;
        mic.position = {0.5, 0.5, 0.5};
        mic.co_rotating = true;
        acModel.deck.acoustics.microphones.push_back(mic);

        acModel.deck.acoustics.fwh.enabled = true;
        acModel.deck.acoustics.fwh.surface_kind = coollbm::acoustics::FwhSurfaceKind::Box;
        acModel.deck.acoustics.fwh.surface_type = coollbm::acoustics::FwhSurfaceType::Permeable;
        acModel.deck.acoustics.fwh.min_corner = {0.25, 0.25, 0.25};
        acModel.deck.acoustics.fwh.max_corner = {0.75, 0.75, 0.75};
        acModel.deck.acoustics.fwh.rotating = true;
        acModel.deck.acoustics.fwh.rotation_center = {0.5, 0.5, 0.5};
        acModel.deck.acoustics.fwh.rotation_axis = {0.0, 0.0, 1.0};
        acModel.deck.acoustics.fwh.rpm = 1200.0;
        coollbm::acoustics::ReceiverSpec obs;
        obs.name = "ff_ring";
        obs.kind = coollbm::acoustics::ArrayKind::Circle;
        obs.center = {0.5, 0.5, 0.5};
        obs.radius = 5.0;
        obs.count = 12u;
        acModel.deck.acoustics.fwh.observers.push_back(obs);

        PlotSpec acPlot;
        acPlot.id = QStringLiteral("plot_ac_spec");
        acPlot.name = QStringLiteral("Acoustic Spectrum");
        acPlot.kind = PlotKind::AcousticSpectrum;
        acModel.plots.push_back(acPlot);

        const QString wsAc = tempDir.filePath(QStringLiteral("ws_ac"));
        QDir().mkpath(QDir(wsAc).filePath(QStringLiteral("results/acoustics")));
        QFile fSum(QDir(wsAc).filePath(QStringLiteral("results/acoustics/case_acoustics_summary.csv")));
        expect(fSum.open(QIODevice::WriteOnly), "Create acoustics summary stub");
        fSum.write("kind,group,label,index,x,y,z,angle_deg,samples,mean_p,rms_p,oaspl_db,peak_freq_hz,peak_spl_db\n");
        fSum.close();
        QFile fSig(QDir(wsAc).filePath(QStringLiteral("results/acoustics/case_fwh_ff_ring.csv")));
        expect(fSig.open(QIODevice::WriteOnly), "Create acoustics FWH CSV stub");
        fSig.write("time,observer_index,x,y,z,angle_deg,valid_coverage,p_total,p_thickness,p_loading\n");
        fSig.close();
        QFile fFld(QDir(wsAc).filePath(QStringLiteral("results/acoustics/case_acoustics_field.vtk")));
        expect(fFld.open(QIODevice::WriteOnly), "Create acoustics field VTK stub");
        fFld.write("# vtk DataFile Version 3.0\n");
        fFld.close();

        const QString clbmAc = tempDir.filePath(QStringLiteral("acoustics_case.clbm"));
        QString acErr;
        expect(ProjectArchive::saveProject(clbmAc, acModel, wsAc, acErr), "Save acoustics .clbm archive");

        SimulationModel loadedAc;
        QString extractedAc;
        std::unique_ptr<QLockFile> lockAc;
        expect(ProjectArchive::loadProject(clbmAc, tempDir.filePath(QStringLiteral("cache_ac")), loadedAc, extractedAc, lockAc, acErr),
               "Load acoustics .clbm archive");
        expect(loadedAc.deck.acoustics.enabled && loadedAc.deck.acoustics.fwh.enabled &&
               loadedAc.deck.acoustics.microphones.size() == 1u &&
               loadedAc.deck.acoustics.microphones[0].co_rotating &&
               loadedAc.deck.acoustics.fwh.rotating &&
               std::abs(loadedAc.deck.acoustics.fwh.rpm - 1200.0) < 1e-6 &&
               loadedAc.deck.acoustics.fwh.observers.size() == 1u,
               "Acoustics + rotating-machinery FWH config round-tripped cleanly through .clbm archive");

        SimulationTreeWidget acTree;
        acTree.rebuildFromModel(loadedAc);
        const QStringList keys = acTree.allNodeKeys();
        expect(keys.contains(QStringLiteral("solver.acoustics")) &&
               keys.contains(QStringLiteral("acoustics.near_field")) &&
               keys.contains(QStringLiteral("acoustics.fwh")) &&
               keys.contains(QStringLiteral("acoustics.mic:0")) &&
               keys.contains(QStringLiteral("acoustics.observer:0")),
               "SimulationTreeWidget exposes full Aeroacoustics hierarchy");

        PropertyInspectorWidget acInsp;
        for (const QString& k : {QStringLiteral("solver.acoustics"),
                                 QStringLiteral("acoustics.near_field"),
                                 QStringLiteral("acoustics.fwh"),
                                 QStringLiteral("acoustics.mic:0"),
                                 QStringLiteral("acoustics.observer:0")}) {
            acInsp.inspectNode(k, loadedAc);
            expect(acInsp.currentNodeKey() == k, ("PropertyInspector inspected " + k).toStdString().c_str());
        }

        ResultCatalog acCat;
        expect(acCat.loadFromDirectory(QDir(extractedAc).filePath(QStringLiteral("results"))),
               "ResultCatalog indexes acoustics/ results directory");
        expect(!acCat.acousticsSignalCsvEntries().isEmpty() && !acCat.acousticsSummaryCsvPath().isEmpty(),
               "ResultCatalog discovers acoustics signal and summary CSVs");
        expect(acCat.fieldEntries().size() >= 1,
               "ResultCatalog exposes acoustics_field.vtk as a loadable 3D field");

        lockAc.reset();
        expect(ProjectArchive::removeOwnedCacheDirectory(extractedAc), "Cleaned up acoustics archive workspace");
    }

    if (gFailures == 0) {
        std::cout << "[PASS] All CoolLBM GUI model, archive, transaction, theme, updater, and HPC tests passed." << std::endl;
        return 0;
    }
    std::cerr << "[FAIL] " << gFailures << " test assertion(s) failed." << std::endl;
    return 1;
}
