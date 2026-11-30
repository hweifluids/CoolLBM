#include "app/ThemeManager.hpp"
#include "model/ProjectArchive.hpp"
#include "model/ResultCatalog.hpp"
#include "model/RunTransaction.hpp"
#include "model/SimulationModel.hpp"
#include "model/UndoCommands.hpp"
#include "runner/HpcExporter.hpp"
#include "runner/PluginEcosystem.hpp"
#include "runner/SolverController.hpp"
#include "runner/UpdateManager.hpp"
#include "viz/ColorMapCatalog.hpp"
#include "viz/VtkSceneWidget.hpp"

#include <QApplication>
#include <QDir>
#include <QFile>
#include <QJsonDocument>
#include <QJsonObject>
#include <QTemporaryDir>
#include <QUndoStack>

#include <vtkFloatArray.h>
#include <vtkImageData.h>
#include <vtkNew.h>
#include <vtkPointData.h>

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
        CaseTemplateKind::BluffBodyAerodynamics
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

    // 7. ColorMapCatalog built-in ParaView colormaps & LUT construction
    {
        const QStringList names = ColorMapCatalog::instance().names();
        expect(names.size() >= 10, "At least 10 built-in ParaView colormaps loaded");
        auto lut = ColorMapCatalog::instance().buildLut(QStringLiteral("Cool to Warm"), 0.0, 10.0);
        expect(lut != nullptr, "Built VTK discretizable color transfer function");
        const QPixmap pm = ColorMapCatalog::instance().previewPixmap(QStringLiteral("Viridis"), 80, 14);
        expect(!pm.isNull() && pm.width() == 80, "Rendered colormap swatch pixmap");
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

    if (gFailures == 0) {
        std::cout << "[PASS] All CoolLBM GUI model, archive, transaction, theme, updater, and HPC tests passed." << std::endl;
        return 0;
    }
    std::cerr << "[FAIL] " << gFailures << " test assertion(s) failed." << std::endl;
    return 1;
}
