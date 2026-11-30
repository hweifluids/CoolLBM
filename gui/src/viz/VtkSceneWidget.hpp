#pragma once

#include "app/ThemeManager.hpp"
#include "model/ResultCatalog.hpp"
#include "model/SimulationModel.hpp"

#include <QFutureWatcher>
#include <QHash>
#include <QList>
#include <QString>
#include <QStringList>
#include <QVector>
#include <QWidget>

#include <vtkActor.h>
#include <vtkDataSet.h>
#include <vtkGenericOpenGLRenderWindow.h>
#include <vtkImplicitPlaneWidget2.h>
#include <vtkOrientationMarkerWidget.h>
#include <vtkPolyData.h>
#include <vtkProp.h>
#include <vtkRenderer.h>
#include <vtkScalarBarActor.h>
#include <vtkSmartPointer.h>

#include <array>
#include <atomic>

class QVTKOpenGLNativeWidget;
class QToolButton;

namespace coollbm::gui {

struct LoadedFieldInfo {
    QString name;
    bool isCellData = false;
    int components = 1;
    std::array<double, 2> range = {0.0, 1.0};
};

// Authentic Simcenter STAR-CCM+ multi-displayer 3D Scene viewport.
// Supports arbitrary independent SceneSpecs sharing loaded VTK datasets,
// on-the-fly derived field functions (Vorticity, Q-Criterion, Divergence),
// banded/continuous color maps, interactive plane gizmos, and OSPRay/OIDN.
class VtkSceneWidget : public QWidget {
    Q_OBJECT

public:
    explicit VtkSceneWidget(QWidget* parent = nullptr);
    ~VtkSceneWidget() override;

    void setSceneId(const QString& sceneId) { sceneId_ = sceneId; }
    QString sceneId() const { return sceneId_; }

    void applyTheme(ThemeMode mode);
    void setDataCacheBudgetMiB(int mib);

    // Render a complete STAR-CCM+ SceneSpec (Displayers + Attributes + View).
    void renderScene(const SceneSpec& scene, const SimulationModel& model);
    void applyVisualSettings(const SceneVisualSettings& visual);

    // Dataset I/O and zero-copy sharing across multiple open Scene tabs.
    void loadFieldFileAsync(const QString& filePath);
    bool loadFieldFileSync(const QString& filePath, QString& error);
    void loadParticleFileAsync(const QString& filePath);
    void setSharedDatasets(vtkSmartPointer<vtkDataSet> fieldDs,
                           const QString& fieldPath,
                           vtkSmartPointer<vtkDataSet> particleDs,
                           const QString& particlePath);
    void clearLoadedResults();

    // On-the-fly derived field function computation (Vorticity, Q-Criterion, Divergence).
    static vtkSmartPointer<vtkDataSet> ensureDerivedFields(vtkDataSet* input, const QString& requestedField);

    vtkSmartPointer<vtkDataSet> activeDataset() const { return activeDataset_; }
    vtkSmartPointer<vtkDataSet> activeParticles() const { return activeParticles_; }
    const QVector<LoadedFieldInfo>& availableFields() const { return availableFields_; }
    QString activeFieldPath() const { return activeFieldPath_; }
    QString activeParticlePath() const { return activeParticlePath_; }
    bool hasLoadedDataset() const { return activeDataset_ != nullptr; }
    int propCount() const { return sceneProps_.size(); }

    void resetCamera();
    void setStandardView(const QString& viewKey); // "+X", "-X", "+Y", "-Y", "+Z", "-Z", "Iso"
    void setParallelProjection(bool parallel);
    bool isParallelProjection() const;
    CameraPreset captureCameraPreset(const QString& name) const;
    void applyCameraPreset(const CameraPreset& preset);

    bool exportScreenshot(const QString& pngPath,
                          int width,
                          int height,
                          bool transparentBackground,
                          QString& error);

    bool exportAnimation(const QVector<ResultEntry>& frames,
                         const SceneSpec& scene,
                         const SimulationModel& model,
                         const QString& outputDirOrVideo,
                         int width,
                         int height,
                         int fps,
                         const QString& ffmpegExe,
                         QString& summaryOut,
                         QString& error);

signals:
    void datasetLoadingStarted(const QString& filePath);
    void datasetLoaded(const QString& filePath, const QVector<LoadedFieldInfo>& fields);
    void datasetLoadFailed(const QString& filePath, const QString& error);
    void particlesLoaded(const QString& filePath);
    void derivedPartPlaneEdited(const QString& partId,
                                const std::array<double, 3>& origin,
                                const std::array<double, 3>& normal);
    void statusBannerText(const QString& text);
    void screenshotRequested();
    void editAttributesRequested(const QString& sceneId);

protected:
    void resizeEvent(QResizeEvent* event) override;

private:
    struct CachedDataset {
        vtkSmartPointer<vtkDataSet> dataset;
        qint64 estimatedBytes = 0;
    };

    struct AsyncLoadResult {
        quint64 generation = 0;
        QString filePath;
        vtkSmartPointer<vtkDataSet> dataset;
        QString error;
    };

    void clearSceneProps();
    void clearInteractivePlaneWidgets();
    void safeRender();
    void extractFieldMetadata(vtkDataSet* ds);
    void trimCache();
    vtkSmartPointer<vtkDataSet> workingDatasetForField(const QString& fieldName);
    vtkSmartPointer<vtkDataSet> readDatasetOnWorker(const QString& filePath, QString& error) const;
    vtkSmartPointer<vtkPolyData> loadStlCached(const QString& path);
    vtkSmartPointer<vtkPolyData> buildGeometryPolyData(const coollbm::generic::GeometrySpec& g,
                                                       const std::filesystem::path& baseDir);
    vtkSmartPointer<vtkPolyData> buildAllGeometriesPolyData(const SimulationModel& model);
    vtkSmartPointer<vtkPolyData> buildBoundaryFacePolyData(const SimulationModel& model,
                                                           const SimulationDiagnostics& diag,
                                                           int faceIndex,
                                                           int resolution = 1) const;
    void configureLighting(const SceneVisualSettings& visual);
    void configureOspray(const SceneVisualSettings& visual);
    void updateScalarBarContrast(const SceneVisualSettings& visual);
    void showViewportContextMenu(const QPoint& globalPos);
    void positionMicroBar();
    void refreshMicroBarIcons();

    QString sceneId_;
    QVTKOpenGLNativeWidget* vtkWidget_ = nullptr;
    QWidget* microBar_ = nullptr;
    QToolButton* btnFit_ = nullptr;
    QToolButton* btnIso_ = nullptr;
    QToolButton* btnOrtho_ = nullptr;
    QToolButton* btnAxes_ = nullptr;
    vtkSmartPointer<vtkGenericOpenGLRenderWindow> renderWindow_;
    vtkSmartPointer<vtkRenderer> renderer_;
    vtkSmartPointer<vtkOrientationMarkerWidget> axesWidget_;
    vtkSmartPointer<vtkProp> axesActorProp_;
    vtkSmartPointer<vtkScalarBarActor> scalarBar_;

    QVector<vtkSmartPointer<vtkProp>> sceneProps_;
    QVector<vtkSmartPointer<vtkImplicitPlaneWidget2>> planeWidgets_;

    vtkSmartPointer<vtkDataSet> activeDataset_;
    vtkSmartPointer<vtkDataSet> augmentedDataset_; // cached with Vorticity/Q-Criterion/Divergence
    vtkSmartPointer<vtkDataSet> activeParticles_;
    QString activeFieldPath_;
    QString activeParticlePath_;
    QVector<LoadedFieldInfo> availableFields_;
    SceneVisualSettings lastVisual_;
    ThemeMode themeMode_ = ThemeMode::Siemens;
    bool isOffscreenPlatform_ = false;
    bool cameraInitialized_ = false;

    // Async loaders & bounded LRU cache
    QFutureWatcher<AsyncLoadResult>* fieldWatcher_ = nullptr;
    QFutureWatcher<AsyncLoadResult>* particleWatcher_ = nullptr;
    std::atomic<quint64> fieldGen_{0};
    std::atomic<quint64> particleGen_{0};
    qint64 cacheBudgetBytes_ = 1024LL * 1024LL * 1024LL;
    QHash<QString, CachedDataset> datasetCache_;
    QList<QString> cacheLru_;
    QHash<QString, vtkSmartPointer<vtkPolyData>> stlCache_;
};

} // namespace coollbm::gui
