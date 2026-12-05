#pragma once

#include "app/ThemeManager.hpp"
#include "model/ResultCatalog.hpp"
#include "model/SimulationModel.hpp"
#include "viz/ColorLegendSystem.hpp"

#include <QFutureWatcher>
#include <QHash>
#include <QList>
#include <QPair>
#include <QPointF>
#include <QString>
#include <QStringList>
#include <QVector>
#include <QWidget>

#include <vtkActor.h>
#include <vtkBoxWidget2.h>
#include <vtkCubeAxesActor.h>
#include <vtkDataSet.h>
#include <vtkGenericOpenGLRenderWindow.h>
#include <vtkImplicitPlaneWidget2.h>
#include <vtkLineWidget2.h>
#include <vtkOrientationMarkerWidget.h>
#include <vtkPolyData.h>
#include <vtkProp.h>
#include <vtkRenderer.h>
#include <vtkSmartPointer.h>

#include <array>
#include <atomic>
#include <memory>

class QVTKOpenGLNativeWidget;

namespace coollbm::gui {

struct LoadedFieldInfo {
    QString name;
    bool isCellData = false;
    int components = 1;
    std::array<double, 2> range = {0.0, 1.0};
};

struct StlMeshQuality {
    bool valid = false;
    int triangles = 0;
    int points = 0;
    int openEdges = 0;
    int nonManifoldEdges = 0;
    std::array<double, 6> bounds = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    QString error;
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
    static vtkSmartPointer<vtkDataSet> readDatasetFromFile(const QString& filePath, QString& error);
    void loadFieldFileAsync(const QString& filePath, bool bypassCache = false);
    bool isFieldLoading() const { return fieldWatcher_ && fieldWatcher_->isRunning(); }
    bool loadFieldFileSync(const QString& filePath, QString& error);
    vtkSmartPointer<vtkDataSet> readFieldDatasetSync(const QString& filePath, QString& error) const {
        return readDatasetFromFile(filePath, error);
    }
    void loadParticleFileAsync(const QString& filePath);
    void setSharedDatasets(vtkSmartPointer<vtkDataSet> fieldDs,
                           const QString& fieldPath,
                           vtkSmartPointer<vtkDataSet> particleDs,
                           const QString& particlePath);
    void clearLoadedResults();
    void setCurrentSimulationStep(std::uint64_t step);
    void clearCurrentSimulationStep();
    void setTimeAverageDataset(vtkSmartPointer<vtkDataSet> avgDs);
    void setExportPreviewBox(bool visible, const double bounds[6]);
    void setInteractiveExportBox(bool enabled, const double bounds[6]);
    void setInteractiveNestingBox(int boxIndex, const double bounds[6]);
    void setSelectedNestingBox(int boxIndex);

    // Interactive 3D point query probe mode
    void setPointProbeMode(bool enabled);
    bool isPointProbeMode() const { return pointProbeMode_; }
    void clearPointProbeMarker();

    // STL mesh diagnostics (triangles, bounds, watertight/open-edge check)
    static StlMeshQuality inspectStlMesh(const QString& path);

    // Spatial XY line profile sampling against any dataset + derived/user field function
    static bool sampleLineProfile(vtkDataSet* ds,
                                  const coollbm::generic::CoolLBMDeck& deck,
                                  const QVector<UserFieldFunctionSpec>& userFns,
                                  vtkDataSet* timeAvgDs,
                                  const std::array<double, 3>& start,
                                  const std::array<double, 3>& end,
                                  int samples,
                                  const QString& field,
                                  int component,
                                  int xAxisMode,
                                  QVector<QPointF>& outPts,
                                  QString& xLabel,
                                  QString& yLabel,
                                  QString& error);

    // On-the-fly derived field function computation (Vorticity, Q-Criterion, Divergence, Pressure, Cp, Lambda2, Custom).
    static vtkSmartPointer<vtkDataSet> ensureDerivedFields(vtkDataSet* input, const QString& requestedField);

    vtkSmartPointer<vtkDataSet> activeDataset() const { return activeDataset_; }
    vtkSmartPointer<vtkDataSet> activeParticles() const { return activeParticles_; }
    const QVector<LoadedFieldInfo>& availableFields() const { return availableFields_; }
    QString activeFieldPath() const { return activeFieldPath_; }
    QString activeParticlePath() const { return activeParticlePath_; }
    bool hasLoadedDataset() const { return activeDataset_ != nullptr; }
    int propCount() const { return sceneProps_.size(); }
    int scalarBarCount() const { return scalarBars_.size(); }

    bool editDisplayerLegend(const QString& displayerId);
    void updateDisplayerLegendSilently(const QString& displayerId, const LegendOptions& options);
    bool computeDisplayerPercentileRange(const DisplayerSpec& displayer,
                                         double lowPercentile,
                                         double highPercentile,
                                         double& outMin,
                                         double& outMax);

    void resetCamera();
    void setStandardView(const QString& viewKey); // "+X", "-X", "+Y", "-Y", "+Z", "-Z", "Iso"
    void setParallelProjection(bool parallel);
    bool isParallelProjection() const;
    void setOrientationAxesVisible(bool visible);
    bool isOrientationAxesVisible() const { return lastVisual_.showOrientationAxes; }
    void setCoordinateGridVisible(bool visible);
    bool isCoordinateGridVisible() const { return lastVisual_.showCoordinateGrid; }
    CameraPreset captureCameraPreset(const QString& name) const;
    void applyCameraPreset(const CameraPreset& preset);
    void applyCameraPresetSilently(const CameraPreset& preset);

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
    void derivedPartBoxEdited(const QString& partId,
                              const std::array<double, 3>& boxMin,
                              const std::array<double, 3>& boxMax);
    void derivedPartLineEdited(const QString& partId,
                               const std::array<double, 3>& start,
                               const std::array<double, 3>& end);
    void exportBoxEdited(double xmin, double xmax, double ymin, double ymax, double zmin, double zmax);
    void nestingBoxEdited(int boxIndex,
                          const std::array<double, 3>& minCorner,
                          const std::array<double, 3>& maxCorner);
    void pointProbed(double x, double y, double z, const QVector<QPair<QString, QString>>& fieldReadouts);
    void createSolverProbeRequested(double x, double y, double z);
    void cameraModified(const CameraPreset& preset);
    void statusBannerText(const QString& text);
    void screenshotRequested();
    void exportFlowFieldRequested();
    void editAttributesRequested(const QString& sceneId);
    void displayerLegendChanged(const QString& sceneId,
                                const QString& displayerId,
                                const LegendOptions& updatedLegend);
    void sceneDisplayOptionsChanged(const QString& sceneId,
                                    bool orientationAxes,
                                    bool coordinateGrid);
    void pointProbeModeChanged(bool enabled);
    void parallelProjectionChanged(bool parallel);

protected:
    void resizeEvent(QResizeEvent* event) override;
    bool eventFilter(QObject* watched, QEvent* event) override;

private:
    struct CachedDataset {
        vtkSmartPointer<vtkDataSet> dataset;
        qint64 estimatedBytes = 0;
        qint64 mtimeMs = 0;
        qint64 fileSize = 0;
    };

    struct AsyncLoadResult {
        quint64 generation = 0;
        QString filePath;
        vtkSmartPointer<vtkDataSet> dataset;
        QString error;
        qint64 mtimeMs = 0;
        qint64 fileSize = 0;
    };

    void clearSceneProps();
    void clearScalarBars();
    void clearInteractivePlaneWidgets();
    void probeAtViewportPos(const QPointF& localPos);
    void resyncScalarBarsForViewport();
    QSize currentViewportPixelSize() const;
    void safeRender();
    void extractFieldMetadata(vtkDataSet* ds);
    void trimCache();
    vtkSmartPointer<vtkDataSet> workingDatasetForField(const QString& fieldName);
    std::uint64_t resolveCurrentStep() const;
    vtkSmartPointer<vtkPolyData> loadStlCached(const QString& path);
    vtkSmartPointer<vtkPolyData> buildGeometryPolyData(const coollbm::generic::GeometrySpec& g,
                                                       const std::filesystem::path& baseDir,
                                                       const coollbm::generic::CoolLBMDeck* deck = nullptr);
    vtkSmartPointer<vtkPolyData> buildAllGeometriesPolyData(const SimulationModel& model);
    vtkSmartPointer<vtkPolyData> buildBoundaryFacePolyData(const SimulationModel& model,
                                                           const SimulationDiagnostics& diag,
                                                           int faceIndex,
                                                           int resolution = 1) const;
    void configureLighting(const SceneVisualSettings& visual);
    void configureOspray(const SceneVisualSettings& visual);
    void updateScalarBarContrast(const SceneVisualSettings& visual);
    void updateCoordinateGridActor(const double bounds[6], const QString& lengthUnit);
    void showViewportContextMenu(const QPoint& localPos, const QPoint& globalPos);

    QString sceneId_;
    QString sceneName_;
    QVTKOpenGLNativeWidget* vtkWidget_ = nullptr;
    vtkSmartPointer<vtkGenericOpenGLRenderWindow> renderWindow_;
    vtkSmartPointer<vtkRenderer> renderer_;
    vtkSmartPointer<vtkOrientationMarkerWidget> axesWidget_;
    vtkSmartPointer<vtkProp> axesActorProp_;
    vtkSmartPointer<vtkCubeAxesActor> cubeAxesActor_;
    vtkSmartPointer<vtkActor> exportBoxWireActor_;
    vtkSmartPointer<vtkActor> exportBoxFaceActor_;

    QHash<QString, std::shared_ptr<ScalarBarOverlayBundle>> scalarBars_;
    QStringList scalarBarOrder_;

    QVector<vtkSmartPointer<vtkProp>> sceneProps_;
    QVector<vtkSmartPointer<vtkImplicitPlaneWidget2>> planeWidgets_;
    QVector<vtkSmartPointer<vtkBoxWidget2>> boxWidgets_;
    QVector<vtkSmartPointer<vtkLineWidget2>> lineWidgets_;
    vtkSmartPointer<vtkBoxWidget2> exportBoxWidget_;
    vtkSmartPointer<vtkBoxWidget2> nestingBoxWidget_;
    int activeNestingBoxIndex_ = -1;
    int selectedNestingBoxIndex_ = -1;
    vtkSmartPointer<vtkActor> probeMarkerActor_;

    vtkSmartPointer<vtkDataSet> activeDataset_;
    vtkSmartPointer<vtkDataSet> augmentedDataset_;
    vtkSmartPointer<vtkDataSet> timeAverageDataset_;
    vtkSmartPointer<vtkDataSet> activeParticles_;
    QString activeFieldPath_;
    QString activeParticlePath_;
    bool hasExplicitStep_ = false;
    std::uint64_t currentStep_ = 0u;
    QVector<LoadedFieldInfo> availableFields_;
    SceneVisualSettings lastVisual_;
    coollbm::generic::CoolLBMDeck lastDeck_;
    QVector<UserFieldFunctionSpec> lastUserFns_;
    ThemeMode themeMode_ = ThemeMode::Siemens;
    bool isOffscreenPlatform_ = false;
    bool cameraInitialized_ = false;
    bool pointProbeMode_ = false;
    bool hasLastProbedPoint_ = false;
    std::array<double, 3> lastProbedPoint_ = {0.0, 0.0, 0.0};
    bool suppressCameraSignal_ = false;
    unsigned long cameraObserverTag_ = 0;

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
