#include "VtkSceneWidget.hpp"

#include "ColorMapCatalog.hpp"

#include <QCoreApplication>
#include <QDir>
#include <QFileInfo>
#include <QGuiApplication>
#include <QProcess>
#include <QVBoxLayout>
#include <QtConcurrent>

#include <QVTKOpenGLNativeWidget.h>
#include <vtkArrowSource.h>
#include <vtkAxesActor.h>
#include <vtkBox.h>
#include <vtkCamera.h>
#include <vtkCellData.h>
#include <vtkClipDataSet.h>
#include <vtkCommand.h>
#include <vtkCompositeDataIterator.h>
#include <vtkCompositeDataSet.h>
#include <vtkContourFilter.h>
#include <vtkCubeSource.h>
#include <vtkCutter.h>
#include <vtkCylinderSource.h>
#include <vtkDataArray.h>
#include <vtkDataSetMapper.h>
#include <vtkDataSetReader.h>
#include <vtkDataSetSurfaceFilter.h>
#include <vtkGPUVolumeRayCastMapper.h>
#include <vtkGlyph3D.h>
#include <vtkHDFReader.h>
#include <vtkImageData.h>
#include <vtkImplicitPlaneRepresentation.h>
#include <vtkInteractorStyleTrackballCamera.h>
#include <vtkLight.h>
#include <vtkLineSource.h>
#include <vtkMaskPoints.h>
#include <vtkNew.h>
#include <vtkOutlineSource.h>
#include <vtkPNGWriter.h>
#include <vtkPiecewiseFunction.h>
#include <vtkPlane.h>
#include <vtkPlaneSource.h>
#include <vtkPointData.h>
#include <vtkPointDataToCellData.h>
#include <vtkPolyDataMapper.h>
#include <vtkProperty.h>
#include <vtkRectilinearGrid.h>
#include <vtkRenderWindowInteractor.h>
#include <vtkResampleToImage.h>
#include <vtkSTLReader.h>
#include <vtkSphereSource.h>
#include <vtkStreamTracer.h>
#include <vtkStructuredGrid.h>
#include <vtkSurfaceLICInterface.h>
#include <vtkSurfaceLICMapper.h>
#include <vtkTextProperty.h>
#include <vtkTransform.h>
#include <vtkTransformPolyDataFilter.h>
#include <vtkTubeFilter.h>
#include <vtkUnstructuredGrid.h>
#include <vtkVolume.h>
#include <vtkVolumeProperty.h>
#include <vtkWindowToImageFilter.h>
#include <vtkXMLImageDataReader.h>
#include <vtkXMLPolyDataReader.h>
#include <vtkXMLRectilinearGridReader.h>
#include <vtkXMLStructuredGridReader.h>
#include <vtkXMLUnstructuredGridReader.h>

#if COOLLBM_HAS_OSPRAY
#include <vtkOSPRayPass.h>
#include <vtkOSPRayRendererNode.h>
#endif

#include <algorithm>
#include <cmath>
#include <filesystem>

namespace coollbm::gui {

namespace {

class PlaneInteractionCallback : public vtkCommand {
public:
    static PlaneInteractionCallback* New() { return new PlaneInteractionCallback; }

    VtkSceneWidget* owner = nullptr;
    QString partId;

    void Execute(vtkObject* caller, unsigned long, void*) override {
        auto* widget = vtkImplicitPlaneWidget2::SafeDownCast(caller);
        if (!widget || !owner) return;
        auto* rep = vtkImplicitPlaneRepresentation::SafeDownCast(widget->GetRepresentation());
        if (!rep) return;
        double o[3] = {0.0, 0.0, 0.0};
        double n[3] = {0.0, 0.0, 1.0};
        rep->GetOrigin(o);
        rep->GetNormal(n);
        emit owner->derivedPartPlaneEdited(partId, {o[0], o[1], o[2]}, {n[0], n[1], n[2]});
    }
};

std::array<double, 3> boundaryFaceColor(coollbm::generic::BoundaryType type) {
    switch (type) {
    case coollbm::generic::BoundaryType::Velocity: return {0.02, 0.46, 0.78};
    case coollbm::generic::BoundaryType::Pressure: return {0.88, 0.48, 0.12};
    case coollbm::generic::BoundaryType::Open:     return {0.92, 0.62, 0.16};
    case coollbm::generic::BoundaryType::Wall:     return {0.36, 0.43, 0.48};
    case coollbm::generic::BoundaryType::FreeSlip: return {0.16, 0.62, 0.44};
    case coollbm::generic::BoundaryType::Periodic: return {0.50, 0.38, 0.74};
    }
    return {0.5, 0.5, 0.5};
}

vtkDataArray* findArray(vtkDataSet* ds, const QString& preferredName, bool& isCellOut) {
    if (!ds) return nullptr;
    const QByteArray pref = preferredName.toUtf8();
    if (!pref.isEmpty()) {
        if (auto* a = ds->GetPointData()->GetArray(pref.constData())) {
            isCellOut = false;
            return a;
        }
        if (auto* a = ds->GetCellData()->GetArray(pref.constData())) {
            isCellOut = true;
            return a;
        }
    }
    // Case-insensitive partial fallback (e.g. "velocity" -> "u" or "U")
    const QString low = preferredName.toLower();
    auto matchData = [&](vtkFieldData* fd) -> vtkDataArray* {
        if (!fd) return nullptr;
        for (int i = 0; i < fd->GetNumberOfArrays(); ++i) {
            auto* a = vtkDataArray::SafeDownCast(fd->GetAbstractArray(i));
            if (!a || !a->GetName()) continue;
            const QString an = QString::fromUtf8(a->GetName()).toLower();
            if (an == low || (low == QStringLiteral("velocity") && (an == QStringLiteral("u") || an.contains(QStringLiteral("vel"))))) {
                return a;
            }
        }
        return nullptr;
    };
    if (auto* a = matchData(ds->GetPointData())) {
        isCellOut = false;
        return a;
    }
    if (auto* a = matchData(ds->GetCellData())) {
        isCellOut = true;
        return a;
    }
    if (ds->GetPointData()->GetNumberOfArrays() > 0) {
        isCellOut = false;
        return ds->GetPointData()->GetArray(0);
    }
    if (ds->GetCellData()->GetNumberOfArrays() > 0) {
        isCellOut = true;
        return ds->GetCellData()->GetArray(0);
    }
    return nullptr;
}

vtkDataArray* findVectorArray(vtkDataSet* ds, const QString& preferredName, bool& isCellOut) {
    if (!ds) return nullptr;
    if (auto* a = findArray(ds, preferredName, isCellOut); a && a->GetNumberOfComponents() >= 3) {
        return a;
    }
    for (int i = 0; i < ds->GetPointData()->GetNumberOfArrays(); ++i) {
        auto* a = ds->GetPointData()->GetArray(i);
        if (a && a->GetNumberOfComponents() >= 3) {
            isCellOut = false;
            return a;
        }
    }
    for (int i = 0; i < ds->GetCellData()->GetNumberOfArrays(); ++i) {
        auto* a = ds->GetCellData()->GetArray(i);
        if (a && a->GetNumberOfComponents() >= 3) {
            isCellOut = true;
            return a;
        }
    }
    return nullptr;
}

double computeArrayQuantile(vtkDataArray* arr, int component, double q) {
    if (!arr || arr->GetNumberOfTuples() == 0) return 0.5;
    const vtkIdType n = arr->GetNumberOfTuples();
    const vtkIdType stride = std::max<vtkIdType>(1, n / 8192);
    std::vector<double> samples;
    samples.reserve(static_cast<std::size_t>(n / stride + 1));
    const int nComp = arr->GetNumberOfComponents();
    for (vtkIdType i = 0; i < n; i += stride) {
        double v = 0.0;
        if (nComp > 1 && component < 0) {
            double s2 = 0.0;
            for (int c = 0; c < nComp; ++c) {
                const double cc = arr->GetComponent(i, c);
                s2 += cc * cc;
            }
            v = std::sqrt(s2);
        } else {
            const int c = std::clamp(component, 0, nComp - 1);
            v = arr->GetComponent(i, c);
        }
        if (std::isfinite(v)) samples.push_back(v);
    }
    if (samples.empty()) return 0.5;
    const std::size_t idx = static_cast<std::size_t>(std::clamp(q, 0.0, 1.0) * static_cast<double>(samples.size() - 1));
    std::nth_element(samples.begin(), samples.begin() + static_cast<std::ptrdiff_t>(idx), samples.end());
    return samples[idx];
}

void computeArrayRange(vtkDataArray* arr, int component, double outRange[2]) {
    outRange[0] = 0.0;
    outRange[1] = 1.0;
    if (!arr || arr->GetNumberOfTuples() == 0) return;
    if (arr->GetNumberOfComponents() > 1 && component < 0) {
        arr->GetRange(outRange, -1); // VTK magnitude range
    } else {
        const int c = std::clamp(component, 0, arr->GetNumberOfComponents() - 1);
        arr->GetRange(outRange, c);
    }
    if (!std::isfinite(outRange[0]) || !std::isfinite(outRange[1]) || outRange[1] <= outRange[0]) {
        outRange[0] = 0.0;
        outRange[1] = 1.0;
    }
}

void configureMapperColoring(vtkMapper* mapper,
                             vtkDataArray* arr,
                             bool isCellData,
                             const DerivedPartSpec& part,
                             vtkDiscretizableColorTransferFunction*& activeLutOut,
                             QString& activeBarTitleOut) {
    if (!mapper) return;
    if (part.solidColorMode || !arr) {
        mapper->ScalarVisibilityOff();
        return;
    }

    double r[2] = {part.rangeMin, part.rangeMax};
    if (part.autoRange) {
        computeArrayRange(arr, part.component, r);
    }
    auto lut = ColorMapCatalog::instance().buildLut(part.colorMap, r[0], r[1], false);
    if (arr->GetNumberOfComponents() > 1) {
        if (part.component < 0) {
            lut->SetVectorModeToMagnitude();
        } else {
            lut->SetVectorModeToComponent();
            lut->SetVectorComponent(std::clamp(part.component, 0, arr->GetNumberOfComponents() - 1));
        }
    }
    mapper->ScalarVisibilityOn();
    mapper->SetScalarMode(isCellData ? VTK_SCALAR_MODE_USE_CELL_FIELD_DATA : VTK_SCALAR_MODE_USE_POINT_FIELD_DATA);
    mapper->SelectColorArray(arr->GetName());
    mapper->SetLookupTable(lut);
    mapper->UseLookupTableScalarRangeOn();

    if (!activeLutOut) {
        activeLutOut = lut;
        const QString compSuffix = (arr->GetNumberOfComponents() > 1)
            ? (part.component < 0 ? QStringLiteral(" |mag|") : QStringLiteral(" [%1]").arg(part.component))
            : QString();
        activeBarTitleOut = QString::fromUtf8(arr->GetName()) + compSuffix;
    }
}

vtkSmartPointer<vtkPolyData> detachPolyData(vtkPolyData* src) {
    auto out = vtkSmartPointer<vtkPolyData>::New();
    if (src) out->ShallowCopy(src);
    return out;
}

vtkSmartPointer<vtkDataSet> extractFirstDataSet(vtkDataObject* obj) {
    if (!obj) return nullptr;
    if (auto* ds = vtkDataSet::SafeDownCast(obj)) {
        return ds;
    }
    if (auto* comp = vtkCompositeDataSet::SafeDownCast(obj)) {
        vtkSmartPointer<vtkCompositeDataIterator> it;
        it.TakeReference(comp->NewIterator());
        for (it->InitTraversal(); !it->IsDoneWithTraversal(); it->GoToNextItem()) {
            if (auto* leaf = vtkDataSet::SafeDownCast(it->GetCurrentDataObject())) {
                if (leaf->GetNumberOfPoints() > 0) return leaf;
            }
        }
    }
    return nullptr;
}

} // namespace

VtkSceneWidget::VtkSceneWidget(QWidget* parent)
    : QWidget(parent)
    , isOffscreenPlatform_(QGuiApplication::platformName().contains(QStringLiteral("offscreen"), Qt::CaseInsensitive))
    , fieldWatcher_(new QFutureWatcher<AsyncLoadResult>(this))
    , particleWatcher_(new QFutureWatcher<AsyncLoadResult>(this)) {
    auto* layout = new QVBoxLayout(this);
    layout->setContentsMargins(0, 0, 0, 0);
    layout->setSpacing(0);

    renderWindow_ = vtkSmartPointer<vtkGenericOpenGLRenderWindow>::New();
    renderWindow_->SetSize(800, 600);
    renderer_ = vtkSmartPointer<vtkRenderer>::New();
    renderer_->GradientBackgroundOn();
    renderer_->SetBackground(0.95, 0.97, 0.99);
    renderer_->SetBackground2(0.84, 0.90, 0.94);
    renderWindow_->AddRenderer(renderer_);

    scalarBar_ = vtkSmartPointer<vtkScalarBarActor>::New();
    scalarBar_->SetNumberOfLabels(5);
    scalarBar_->SetWidth(0.065);
    scalarBar_->SetHeight(0.42);
    scalarBar_->SetPosition(0.915, 0.28);
    scalarBar_->VisibilityOff();
    scalarBar_->GetTitleTextProperty()->SetFontFamilyToArial();
    scalarBar_->GetTitleTextProperty()->SetFontSize(12);
    scalarBar_->GetTitleTextProperty()->BoldOn();
    scalarBar_->GetTitleTextProperty()->ShadowOff();
    scalarBar_->GetLabelTextProperty()->SetFontFamilyToArial();
    scalarBar_->GetLabelTextProperty()->SetFontSize(11);
    scalarBar_->GetLabelTextProperty()->ShadowOff();
    renderer_->AddActor2D(scalarBar_);

    if (!isOffscreenPlatform_) {
        vtkWidget_ = new QVTKOpenGLNativeWidget(this);
        vtkWidget_->setRenderWindow(renderWindow_);
        layout->addWidget(vtkWidget_, 1);

        if (auto* interactor = renderWindow_->GetInteractor()) {
            vtkNew<vtkInteractorStyleTrackballCamera> style;
            interactor->SetInteractorStyle(style);

            vtkNew<vtkAxesActor> axes;
            axes->SetTotalLength(1.2, 1.2, 1.2);
            axesWidget_ = vtkSmartPointer<vtkOrientationMarkerWidget>::New();
            axesWidget_->SetOrientationMarker(axes);
            axesWidget_->SetInteractor(interactor);
            axesWidget_->SetViewport(0.0, 0.0, 0.14, 0.20);
            axesWidget_->EnabledOn();
            axesWidget_->InteractiveOff();
        }
    } else {
        auto* placeholder = new QLabel(QStringLiteral("CoolLBM 3D Scene (Offscreen Test Mode)"), this);
        placeholder->setAlignment(Qt::AlignCenter);
        layout->addWidget(placeholder, 1);
    }

    hudOverlay_ = new QLabel(this);
    hudOverlay_->setAttribute(Qt::WA_TransparentForMouseEvents, true);
    hudOverlay_->setStyleSheet(QStringLiteral(
        "QLabel { background: rgba(16, 24, 32, 155); color: #eef5fa; "
        "border-radius: 4px; padding: 4px 8px; font-size: 11px; }"));
    hudOverlay_->move(10, 10);
    hudOverlay_->hide();

    connect(fieldWatcher_, &QFutureWatcher<AsyncLoadResult>::finished, this, [this]() {
        const AsyncLoadResult res = fieldWatcher_->result();
        if (res.generation != fieldGen_.load()) return;
        if (!res.dataset) {
            emit datasetLoadFailed(res.filePath, res.error);
            return;
        }
        activeDataset_ = res.dataset;
        activeFieldPath_ = res.filePath;
        CachedDataset cd;
        cd.dataset = res.dataset;
        cd.estimatedBytes = static_cast<qint64>(res.dataset->GetActualMemorySize()) * 1024LL;
        datasetCache_.insert(res.filePath, cd);
        cacheLru_.removeAll(res.filePath);
        cacheLru_.append(res.filePath);
        trimCache();
        extractFieldMetadata(activeDataset_);
        updateHudBadge();
        emit datasetLoaded(res.filePath, availableFields_);
    });

    connect(particleWatcher_, &QFutureWatcher<AsyncLoadResult>::finished, this, [this]() {
        const AsyncLoadResult res = particleWatcher_->result();
        if (res.generation != particleGen_.load()) return;
        if (!res.dataset) return;
        activeParticles_ = res.dataset;
        activeParticlePath_ = res.filePath;
        updateHudBadge();
        emit statusBannerText(QStringLiteral("Loaded %1 particles from %2")
                                  .arg(static_cast<qulonglong>(activeParticles_->GetNumberOfPoints()))
                                  .arg(QFileInfo(res.filePath).fileName()));
    });
}

VtkSceneWidget::~VtkSceneWidget() {
    fieldGen_.fetch_add(1);
    particleGen_.fetch_add(1);
    if (fieldWatcher_->isRunning()) fieldWatcher_->waitForFinished();
    if (particleWatcher_->isRunning()) particleWatcher_->waitForFinished();
    clearInteractivePlaneWidgets();
}

void VtkSceneWidget::applyTheme(ThemeMode mode) {
    themeMode_ = mode;
    const ThemeSpec spec = ThemeManager::spec(mode);
    const bool dark = spec.window.lightness() < 128;
    const double txtRgb[3] = {dark ? 0.92 : 0.12, dark ? 0.94 : 0.15, dark ? 0.96 : 0.18};
    scalarBar_->GetTitleTextProperty()->SetColor(txtRgb[0], txtRgb[1], txtRgb[2]);
    scalarBar_->GetLabelTextProperty()->SetColor(txtRgb[0], txtRgb[1], txtRgb[2]);

    // Update default background subtly if using default palette
    if (!lastVisual_.useGradientBackground) {
        renderer_->GradientBackgroundOff();
    } else {
        renderer_->GradientBackgroundOn();
    }
    safeRender();
}

void VtkSceneWidget::setDataCacheBudgetMiB(int mib) {
    cacheBudgetBytes_ = static_cast<qint64>(qBound(128, mib, 16384)) * 1024LL * 1024LL;
    trimCache();
}

void VtkSceneWidget::trimCache() {
    qint64 total = 0;
    for (const auto& entry : datasetCache_) total += entry.estimatedBytes;
    while (total > cacheBudgetBytes_ && cacheLru_.size() > 1) {
        const QString oldest = cacheLru_.takeFirst();
        if (oldest == activeFieldPath_) {
            cacheLru_.append(oldest);
            if (cacheLru_.size() <= 1) break;
            continue;
        }
        if (datasetCache_.contains(oldest)) {
            total -= datasetCache_.value(oldest).estimatedBytes;
            datasetCache_.remove(oldest);
        }
    }
}

void VtkSceneWidget::clearProps(QVector<vtkSmartPointer<vtkProp>>& props) {
    for (const auto& p : props) {
        renderer_->RemoveViewProp(p);
    }
    props.clear();
}

void VtkSceneWidget::clearInteractivePlaneWidgets() {
    for (auto& w : planeWidgets_) {
        if (w) w->Off();
    }
    planeWidgets_.clear();
}

void VtkSceneWidget::safeRender() {
    if (!isOffscreenPlatform_ && vtkWidget_ && renderWindow_) {
        renderWindow_->Render();
    }
}

vtkSmartPointer<vtkPolyData> VtkSceneWidget::loadStlCached(const QString& path) {
    const QFileInfo fi(path);
    if (!fi.exists() || !fi.isFile()) return nullptr;
    const QString key = QStringLiteral("%1|%2").arg(fi.canonicalFilePath()).arg(fi.lastModified().toMSecsSinceEpoch());
    if (stlCache_.contains(key)) {
        return stlCache_.value(key);
    }
    vtkNew<vtkSTLReader> reader;
    reader->SetFileName(fi.canonicalFilePath().toUtf8().constData());
    reader->Update();
    auto pd = vtkSmartPointer<vtkPolyData>::New();
    pd->ShallowCopy(reader->GetOutput());
    if (pd->GetNumberOfPoints() > 0) {
        stlCache_.insert(key, pd);
        return pd;
    }
    return nullptr;
}

void VtkSceneWidget::updateSetupPreview(const SimulationModel& model) {
    clearProps(setupProps_);
    const SimulationDiagnostics diag = model.computeDiagnostics();

    const double ox = model.deck.origin[0];
    const double oy = model.deck.origin[1];
    const double oz = model.deck.origin[2];
    const double lx = (diag.grid[0] > 0u) ? static_cast<double>(diag.grid[0]) * diag.dx : qMax(1.0, model.deck.size[0]);
    const double ly = (diag.grid[1] > 0u) ? static_cast<double>(diag.grid[1]) * diag.dx : qMax(1.0, model.deck.size[1]);
    const double lz = (diag.grid[2] > 0u) ? static_cast<double>(diag.grid[2]) * diag.dx : qMax(1.0, model.deck.size[2]);

    // 1. Domain outline wireframe
    if (model.visual.showDomainOutline) {
        vtkNew<vtkOutlineSource> outline;
        outline->SetBounds(ox, ox + lx, oy, oy + ly, oz, oz + lz);
        outline->Update();
        vtkNew<vtkPolyDataMapper> mapper;
        mapper->SetInputData(detachPolyData(outline->GetOutput()));
        auto actor = vtkSmartPointer<vtkActor>::New();
        actor->SetMapper(mapper);
        actor->GetProperty()->SetColor(0.08, 0.36, 0.50);
        actor->GetProperty()->SetLineWidth(1.8f);
        renderer_->AddActor(actor);
        setupProps_.append(actor);
    }

    // 2. Color-coded translucent boundary faces (only when no active field or explicitly enabled)
    if (model.visual.showBoundaryBadges) {
        const double faceOpacity = activeDataset_ ? 0.05 : 0.14;
        auto addFace = [&](const std::array<double, 3>& o,
                           const std::array<double, 3>& p1,
                           const std::array<double, 3>& p2,
                           coollbm::generic::BoundaryType btype) {
            if (btype == coollbm::generic::BoundaryType::Periodic) return; // keep interior view clean
            vtkNew<vtkPlaneSource> plane;
            plane->SetOrigin(o[0], o[1], o[2]);
            plane->SetPoint1(p1[0], p1[1], p1[2]);
            plane->SetPoint2(p2[0], p2[1], p2[2]);
            plane->Update();
            vtkNew<vtkPolyDataMapper> mapper;
            mapper->SetInputData(detachPolyData(plane->GetOutput()));
            auto actor = vtkSmartPointer<vtkActor>::New();
            actor->SetMapper(mapper);
            const auto rgb = boundaryFaceColor(btype);
            actor->GetProperty()->SetColor(rgb[0], rgb[1], rgb[2]);
            actor->GetProperty()->SetOpacity(faceOpacity);
            renderer_->AddActor(actor);
            setupProps_.append(actor);
        };
        addFace({ox, oy, oz}, {ox, oy + ly, oz}, {ox, oy, oz + lz}, model.deck.faces[0].type);                 // West
        addFace({ox + lx, oy, oz}, {ox + lx, oy + ly, oz}, {ox + lx, oy, oz + lz}, model.deck.faces[1].type); // East
        addFace({ox, oy, oz}, {ox + lx, oy, oz}, {ox, oy, oz + lz}, model.deck.faces[2].type);                 // South
        addFace({ox, oy + ly, oz}, {ox + lx, oy + ly, oz}, {ox, oy + ly, oz + lz}, model.deck.faces[3].type); // North
        addFace({ox, oy, oz}, {ox + lx, oy, oz}, {ox, oy + ly, oz}, model.deck.faces[4].type);                 // Bottom
        addFace({ox, oy, oz + lz}, {ox + lx, oy, oz + lz}, {ox, oy + ly, oz + lz}, model.deck.faces[5].type); // Top
    }

    // 3. Vertical nesting Z-interface planes
    if (model.deck.nesting_enabled && model.visual.showNestingPlanes) {
        for (double zRel : model.deck.nesting_z_interfaces) {
            const double zWorld = oz + zRel;
            vtkNew<vtkPlaneSource> plane;
            plane->SetXResolution(8);
            plane->SetYResolution(8);
            plane->SetOrigin(ox, oy, zWorld);
            plane->SetPoint1(ox + lx, oy, zWorld);
            plane->SetPoint2(ox, oy + ly, zWorld);
            plane->Update();
            vtkNew<vtkPolyDataMapper> mapper;
            mapper->SetInputData(detachPolyData(plane->GetOutput()));
            auto actor = vtkSmartPointer<vtkActor>::New();
            actor->SetMapper(mapper);
            actor->GetProperty()->SetColor(0.0, 0.72, 0.85);
            actor->GetProperty()->SetOpacity(0.18);
            actor->GetProperty()->EdgeVisibilityOn();
            actor->GetProperty()->SetEdgeColor(0.0, 0.65, 0.80);
            renderer_->AddActor(actor);
            setupProps_.append(actor);
        }
    }

    // 4. Geometry parts (Box, Sphere, Cylinder, STL)
    if (model.visual.showGeometryParts) {
        for (const auto& g : model.deck.geometries) {
            vtkSmartPointer<vtkPolyData> poly;
            if (g.kind == coollbm::generic::GeometryKind::Box) {
                vtkNew<vtkCubeSource> cube;
                if (g.has_min_max) {
                    cube->SetBounds(g.min_corner[0], g.max_corner[0],
                                    g.min_corner[1], g.max_corner[1],
                                    g.min_corner[2], g.max_corner[2]);
                } else {
                    cube->SetCenter(g.center[0], g.center[1], g.center[2]);
                    cube->SetXLength(qMax(1.0e-4, g.size[0]));
                    cube->SetYLength(qMax(1.0e-4, g.size[1]));
                    cube->SetZLength(qMax(1.0e-4, g.size[2]));
                }
                cube->Update();
                poly = detachPolyData(cube->GetOutput());
            } else if (g.kind == coollbm::generic::GeometryKind::Sphere) {
                vtkNew<vtkSphereSource> sph;
                sph->SetCenter(g.center[0], g.center[1], g.center[2]);
                sph->SetRadius(qMax(1.0e-4, g.radius));
                sph->SetThetaResolution(qBound(16, g.tessellation, 96));
                sph->SetPhiResolution(qBound(12, g.tessellation / 2, 64));
                sph->Update();
                poly = detachPolyData(sph->GetOutput());
            } else if (g.kind == coollbm::generic::GeometryKind::Cylinder) {
                vtkNew<vtkCylinderSource> cyl;
                cyl->SetRadius(qMax(1.0e-4, g.radius));
                cyl->SetHeight(qMax(1.0e-4, g.height));
                cyl->SetResolution(qBound(16, g.tessellation, 96));
                cyl->Update();
                vtkNew<vtkTransform> tr;
                tr->Translate(g.center[0], g.center[1], g.center[2]);
                if (g.axis == 'z' || g.axis == 'Z') tr->RotateX(90.0);
                else if (g.axis == 'x' || g.axis == 'X') tr->RotateZ(90.0);
                vtkNew<vtkTransformPolyDataFilter> tf;
                tf->SetInputConnection(cyl->GetOutputPort());
                tf->SetTransform(tr);
                tf->Update();
                poly = detachPolyData(tf->GetOutput());
            } else if (g.kind == coollbm::generic::GeometryKind::Stl && !g.file.empty()) {
                std::filesystem::path p(g.file);
                if (!p.is_absolute() && !model.deck.base_dir.empty()) {
                    p = model.deck.base_dir / p;
                }
                auto rawStl = loadStlCached(QString::fromStdString(p.generic_string()));
                if (rawStl) {
                    vtkNew<vtkTransform> tr;
                    tr->Translate(g.translate[0], g.translate[1], g.translate[2]);
                    tr->Scale(g.scale, g.scale, g.scale);
                    vtkNew<vtkTransformPolyDataFilter> tf;
                    tf->SetInputData(rawStl);
                    tf->SetTransform(tr);
                    tf->Update();
                    poly = detachPolyData(tf->GetOutput());
                }
            }

            if (!poly) continue;
            vtkNew<vtkPolyDataMapper> mapper;
            mapper->SetInputData(poly);
            auto actor = vtkSmartPointer<vtkActor>::New();
            actor->SetMapper(mapper);
            if (g.surface_ibm) {
                actor->GetProperty()->SetColor(0.10, 0.52, 0.66); // Distinct SurfaceIBM metallic teal
                actor->GetProperty()->SetMetallic(0.25);
                actor->GetProperty()->SetRoughness(0.35);
            } else if (g.flag == coollbm::generic::GeometryFlag::Equilibrium) {
                actor->GetProperty()->SetColor(0.24, 0.68, 0.42);
                actor->GetProperty()->SetOpacity(0.55);
            } else {
                actor->GetProperty()->SetColor(0.54, 0.59, 0.64);
            }
            if (activeDataset_) {
                actor->GetProperty()->SetOpacity(0.88);
            }
            renderer_->AddActor(actor);
            setupProps_.append(actor);
        }
    }

    // 5. Point & Line Probes
    if (model.visual.showProbes) {
        const double markerR = qMax(diag.dx * 1.1, std::min({lx, ly, lz}) * 0.015);
        for (const auto& pr : model.deck.probes) {
            if (!pr.is_line) {
                vtkNew<vtkSphereSource> sph;
                sph->SetCenter(pr.position[0], pr.position[1], pr.position[2]);
                sph->SetRadius(markerR);
                sph->SetThetaResolution(14);
                sph->SetPhiResolution(14);
                sph->Update();
                vtkNew<vtkPolyDataMapper> mapper;
                mapper->SetInputData(detachPolyData(sph->GetOutput()));
                auto actor = vtkSmartPointer<vtkActor>::New();
                actor->SetMapper(mapper);
                actor->GetProperty()->SetColor(0.86, 0.16, 0.20);
                renderer_->AddActor(actor);
                setupProps_.append(actor);
            } else {
                vtkNew<vtkLineSource> line;
                line->SetPoint1(pr.start[0], pr.start[1], pr.start[2]);
                line->SetPoint2(pr.end[0], pr.end[1], pr.end[2]);
                vtkNew<vtkTubeFilter> tube;
                tube->SetInputConnection(line->GetOutputPort());
                tube->SetRadius(markerR * 0.45);
                tube->SetNumberOfSides(10);
                tube->Update();
                vtkNew<vtkPolyDataMapper> mapper;
                mapper->SetInputData(detachPolyData(tube->GetOutput()));
                auto actor = vtkSmartPointer<vtkActor>::New();
                actor->SetMapper(mapper);
                actor->GetProperty()->SetColor(0.95, 0.68, 0.10);
                renderer_->AddActor(actor);
                setupProps_.append(actor);
            }
        }
    }

    if (!cameraInitialized_) {
        setStandardView(QStringLiteral("Iso"));
        cameraInitialized_ = true;
    } else {
        safeRender();
    }
    updateHudBadge();
}

void VtkSceneWidget::configureLighting(const SceneVisualSettings& visual) {
    renderer_->RemoveAllLights();
    renderer_->AutomaticLightCreationOff();
    if (visual.lightingMode == QStringLiteral("SceneLight")) {
        vtkNew<vtkLight> key;
        key->SetLightTypeToSceneLight();
        key->SetPosition(2.0, 2.0, 3.0);
        key->SetIntensity(0.95);
        renderer_->AddLight(key);

        vtkNew<vtkLight> fill;
        fill->SetLightTypeToSceneLight();
        fill->SetPosition(-2.0, -1.5, 1.0);
        fill->SetIntensity(0.45);
        renderer_->AddLight(fill);
    } else if (visual.lightingMode == QStringLiteral("Directional")) {
        vtkNew<vtkLight> sun;
        sun->SetLightTypeToSceneLight();
        sun->PositionalOff();
        sun->SetPosition(1.5, -1.0, 2.5);
        sun->SetIntensity(1.0);
        renderer_->AddLight(sun);

        vtkNew<vtkLight> rim;
        rim->SetLightTypeToCameraLight();
        rim->SetIntensity(0.35);
        renderer_->AddLight(rim);
    } else {
        // Headlight default
        vtkNew<vtkLight> head;
        head->SetLightTypeToHeadlight();
        head->SetIntensity(0.92);
        renderer_->AddLight(head);
    }
}

void VtkSceneWidget::configureOspray(const SceneVisualSettings& visual) {
#if COOLLBM_HAS_OSPRAY
    if (isOffscreenPlatform_) return;
    if (visual.osprayEnabled) {
        vtkNew<vtkOSPRayPass> osprayPass;
        renderer_->SetPass(osprayPass);
        vtkOSPRayRendererNode::SetRendererType("pathtracer", renderer_);
        vtkOSPRayRendererNode::SetSamplesPerPixel(qBound(1, visual.ospraySamples, 128), renderer_);
        vtkOSPRayRendererNode::SetEnableDenoiser(visual.osprayDenoiser ? 1 : 0, renderer_);
        vtkOSPRayRendererNode::SetDenoiserThreshold(4, renderer_);
    } else {
        renderer_->SetPass(nullptr);
    }
#else
    Q_UNUSED(visual);
#endif
}

void VtkSceneWidget::applyVisualSettings(const SceneVisualSettings& visual) {
    lastVisual_ = visual;
    renderer_->SetBackground(visual.backgroundBottom.redF(),
                             visual.backgroundBottom.greenF(),
                             visual.backgroundBottom.blueF());
    renderer_->SetBackground2(visual.backgroundTop.redF(),
                              visual.backgroundTop.greenF(),
                              visual.backgroundTop.blueF());
    renderer_->SetGradientBackground(visual.useGradientBackground);

    if (axesWidget_) {
        axesWidget_->SetEnabled(visual.showOrientationAxes ? 1 : 0);
    }
    if (scalarBar_) {
        scalarBar_->SetVisibility(visual.showScalarBar && scalarBar_->GetLookupTable() != nullptr ? 1 : 0);
    }
    configureLighting(visual);
    configureOspray(visual);
    updateHudBadge();
    safeRender();
}

vtkSmartPointer<vtkDataSet> VtkSceneWidget::readDatasetOnWorker(const QString& filePath, QString& error) const {
    const QFileInfo fi(filePath);
    if (!fi.exists() || !fi.isFile()) {
        error = QStringLiteral("Result file not found: %1").arg(filePath);
        return nullptr;
    }
    const QString ext = fi.suffix().toLower();
    const QByteArray pathUtf8 = fi.canonicalFilePath().toUtf8();

    if (ext == QStringLiteral("vtk")) {
        vtkNew<vtkDataSetReader> r;
        r->SetFileName(pathUtf8.constData());
        r->ReadAllScalarsOn();
        r->ReadAllVectorsOn();
        r->ReadAllFieldsOn();
        r->Update();
        if (auto* ds = r->GetOutput()) return ds;
    } else if (ext == QStringLiteral("vtkhdf")) {
        vtkNew<vtkHDFReader> r;
        r->SetFileName(pathUtf8.constData());
        r->Update();
        if (auto ds = extractFirstDataSet(r->GetOutputDataObject(0))) return ds;
    } else if (ext == QStringLiteral("vti")) {
        vtkNew<vtkXMLImageDataReader> r;
        r->SetFileName(pathUtf8.constData());
        r->Update();
        return r->GetOutput();
    } else if (ext == QStringLiteral("vtu")) {
        vtkNew<vtkXMLUnstructuredGridReader> r;
        r->SetFileName(pathUtf8.constData());
        r->Update();
        return r->GetOutput();
    } else if (ext == QStringLiteral("vtp")) {
        vtkNew<vtkXMLPolyDataReader> r;
        r->SetFileName(pathUtf8.constData());
        r->Update();
        return r->GetOutput();
    } else if (ext == QStringLiteral("vts")) {
        vtkNew<vtkXMLStructuredGridReader> r;
        r->SetFileName(pathUtf8.constData());
        r->Update();
        return r->GetOutput();
    } else if (ext == QStringLiteral("vtr")) {
        vtkNew<vtkXMLRectilinearGridReader> r;
        r->SetFileName(pathUtf8.constData());
        r->Update();
        return r->GetOutput();
    }

    error = QStringLiteral("Unsupported or unreadable VTK result file: %1").arg(fi.fileName());
    return nullptr;
}

void VtkSceneWidget::extractFieldMetadata(vtkDataSet* ds) {
    availableFields_.clear();
    if (!ds) return;
    auto collect = [&](vtkDataSetAttributes* attr, bool isCell) {
        if (!attr) return;
        for (int i = 0; i < attr->GetNumberOfArrays(); ++i) {
            auto* arr = attr->GetArray(i);
            if (!arr || !arr->GetName()) continue;
            LoadedFieldInfo info;
            info.name = QString::fromUtf8(arr->GetName());
            info.isCellData = isCell;
            info.components = arr->GetNumberOfComponents();
            double r[2] = {0.0, 1.0};
            computeArrayRange(arr, -1, r);
            info.range = {r[0], r[1]};
            availableFields_.append(info);
        }
    };
    collect(ds->GetPointData(), false);
    collect(ds->GetCellData(), true);
}

void VtkSceneWidget::loadFieldFileAsync(const QString& filePath) {
    if (filePath.trimmed().isEmpty()) return;
    if (datasetCache_.contains(filePath)) {
        activeDataset_ = datasetCache_.value(filePath).dataset;
        activeFieldPath_ = filePath;
        cacheLru_.removeAll(filePath);
        cacheLru_.append(filePath);
        extractFieldMetadata(activeDataset_);
        updateHudBadge();
        emit datasetLoaded(filePath, availableFields_);
        return;
    }

    const quint64 gen = fieldGen_.fetch_add(1) + 1;
    emit datasetLoadingStarted(filePath);
    fieldWatcher_->setFuture(QtConcurrent::run([this, filePath, gen]() {
        AsyncLoadResult res;
        res.generation = gen;
        res.filePath = filePath;
        res.dataset = readDatasetOnWorker(filePath, res.error);
        return res;
    }));
}

bool VtkSceneWidget::loadFieldFileSync(const QString& filePath, QString& error) {
    if (datasetCache_.contains(filePath)) {
        activeDataset_ = datasetCache_.value(filePath).dataset;
        activeFieldPath_ = filePath;
        extractFieldMetadata(activeDataset_);
        updateHudBadge();
        return true;
    }
    auto ds = readDatasetOnWorker(filePath, error);
    if (!ds) return false;
    activeDataset_ = ds;
    activeFieldPath_ = filePath;
    CachedDataset cd;
    cd.dataset = ds;
    cd.estimatedBytes = static_cast<qint64>(ds->GetActualMemorySize()) * 1024LL;
    datasetCache_.insert(filePath, cd);
    cacheLru_.removeAll(filePath);
    cacheLru_.append(filePath);
    trimCache();
    extractFieldMetadata(activeDataset_);
    updateHudBadge();
    return true;
}

void VtkSceneWidget::loadParticleFileAsync(const QString& filePath) {
    if (filePath.trimmed().isEmpty()) return;
    const quint64 gen = particleGen_.fetch_add(1) + 1;
    particleWatcher_->setFuture(QtConcurrent::run([this, filePath, gen]() {
        AsyncLoadResult res;
        res.generation = gen;
        res.filePath = filePath;
        res.dataset = readDatasetOnWorker(filePath, res.error);
        return res;
    }));
}

void VtkSceneWidget::clearLoadedResults() {
    fieldGen_.fetch_add(1);
    particleGen_.fetch_add(1);
    activeDataset_ = nullptr;
    activeParticles_ = nullptr;
    activeFieldPath_.clear();
    activeParticlePath_.clear();
    availableFields_.clear();
    clearProps(derivedProps_);
    clearInteractivePlaneWidgets();
    scalarBar_->VisibilityOff();
    updateHudBadge();
    safeRender();
}

void VtkSceneWidget::rebuildDerivedParts(const SimulationModel& model) {
    clearProps(derivedProps_);
    clearInteractivePlaneWidgets();

    vtkDiscretizableColorTransferFunction* primaryLut = nullptr;
    QString primaryBarTitle;

    if (!activeDataset_ && !activeParticles_) {
        scalarBar_->VisibilityOff();
        updateHudBadge();
        safeRender();
        return;
    }

    double bounds[6] = {0.0, 1.0, 0.0, 1.0, 0.0, 1.0};
    if (activeDataset_) activeDataset_->GetBounds(bounds);
    const double diagLen = std::sqrt((bounds[1] - bounds[0]) * (bounds[1] - bounds[0]) +
                                     (bounds[3] - bounds[2]) * (bounds[3] - bounds[2]) +
                                     (bounds[5] - bounds[4]) * (bounds[5] - bounds[4]));

    for (const DerivedPartSpec& part : model.derivedParts) {
        if (!part.visible || !part.applied) continue;

        if (part.kind == DerivedPartKind::ParticleCloud) {
            vtkDataSet* pds = activeParticles_ ? activeParticles_.Get() : activeDataset_.Get();
            if (!pds) continue;
            bool isCell = false;
            vtkDataArray* arr = findArray(pds, part.fieldName, isCell);
            vtkNew<vtkDataSetMapper> mapper;
            mapper->SetInputData(pds);
            configureMapperColoring(mapper, arr, isCell, part, primaryLut, primaryBarTitle);
            auto actor = vtkSmartPointer<vtkActor>::New();
            actor->SetMapper(mapper);
            actor->GetProperty()->SetPointSize(static_cast<float>(qBound(1.0, part.particlePointSize, 24.0)));
            actor->GetProperty()->SetRenderPointsAsSpheres(true);
            actor->GetProperty()->SetOpacity(part.opacity);
            if (part.solidColorMode) {
                actor->GetProperty()->SetColor(part.solidColor.redF(), part.solidColor.greenF(), part.solidColor.blueF());
            }
            renderer_->AddActor(actor);
            derivedProps_.append(actor);
            continue;
        }

        if (!activeDataset_) continue;
        bool isCell = false;
        vtkDataArray* arr = findArray(activeDataset_, part.fieldName, isCell);

        auto applyCommonActorStyle = [&](vtkActor* actor) {
            actor->GetProperty()->SetOpacity(qBound(0.02, part.opacity, 1.0));
            actor->GetProperty()->SetMetallic(qBound(0.0, model.visual.pbrMetallic, 1.0));
            actor->GetProperty()->SetRoughness(qBound(0.05, model.visual.pbrRoughness, 1.0));
            if (part.showWireframe) actor->GetProperty()->SetRepresentationToWireframe();
            if (part.showEdges) actor->GetProperty()->EdgeVisibilityOn();
            if (part.solidColorMode) {
                actor->GetProperty()->SetColor(part.solidColor.redF(), part.solidColor.greenF(), part.solidColor.blueF());
            }
        };

        if (part.kind == DerivedPartKind::DomainSurface) {
            vtkNew<vtkDataSetSurfaceFilter> surf;
            surf->SetInputData(activeDataset_);
            surf->Update();
            vtkNew<vtkPolyDataMapper> mapper;
            mapper->SetInputData(detachPolyData(surf->GetOutput()));
            configureMapperColoring(mapper, arr, isCell, part, primaryLut, primaryBarTitle);
            auto actor = vtkSmartPointer<vtkActor>::New();
            actor->SetMapper(mapper);
            applyCommonActorStyle(actor);
            renderer_->AddActor(actor);
            derivedProps_.append(actor);
        } else if (part.kind == DerivedPartKind::Slice) {
            vtkNew<vtkPlane> plane;
            plane->SetOrigin(part.planeOrigin[0], part.planeOrigin[1], part.planeOrigin[2]);
            plane->SetNormal(part.planeNormal[0], part.planeNormal[1], part.planeNormal[2]);
            vtkNew<vtkCutter> cutter;
            cutter->SetInputData(activeDataset_);
            cutter->SetCutFunction(plane);
            cutter->Update();
            vtkNew<vtkPolyDataMapper> mapper;
            mapper->SetInputData(detachPolyData(cutter->GetOutput()));
            configureMapperColoring(mapper, arr, isCell, part, primaryLut, primaryBarTitle);
            auto actor = vtkSmartPointer<vtkActor>::New();
            actor->SetMapper(mapper);
            applyCommonActorStyle(actor);
            renderer_->AddActor(actor);
            derivedProps_.append(actor);

            if (part.interactiveWidget && !isOffscreenPlatform_ && renderWindow_->GetInteractor()) {
                vtkNew<vtkImplicitPlaneRepresentation> rep;
                rep->SetPlaceFactor(1.05);
                rep->PlaceWidget(bounds);
                rep->SetOrigin(part.planeOrigin[0], part.planeOrigin[1], part.planeOrigin[2]);
                rep->SetNormal(part.planeNormal[0], part.planeNormal[1], part.planeNormal[2]);
                rep->DrawPlaneOff();

                auto pw = vtkSmartPointer<vtkImplicitPlaneWidget2>::New();
                pw->SetInteractor(renderWindow_->GetInteractor());
                pw->SetRepresentation(rep);
                vtkNew<PlaneInteractionCallback> cb;
                cb->owner = this;
                cb->partId = part.id;
                pw->AddObserver(vtkCommand::EndInteractionEvent, cb);
                pw->On();
                planeWidgets_.append(pw);
            }
        } else if (part.kind == DerivedPartKind::Clip) {
            vtkNew<vtkPlane> plane;
            plane->SetOrigin(part.planeOrigin[0], part.planeOrigin[1], part.planeOrigin[2]);
            plane->SetNormal(part.planeNormal[0], part.planeNormal[1], part.planeNormal[2]);
            vtkNew<vtkClipDataSet> clip;
            clip->SetInputData(activeDataset_);
            clip->SetClipFunction(plane);
            vtkNew<vtkDataSetSurfaceFilter> surf;
            surf->SetInputConnection(clip->GetOutputPort());
            surf->Update();
            vtkNew<vtkPolyDataMapper> mapper;
            mapper->SetInputData(detachPolyData(surf->GetOutput()));
            configureMapperColoring(mapper, arr, isCell, part, primaryLut, primaryBarTitle);
            auto actor = vtkSmartPointer<vtkActor>::New();
            actor->SetMapper(mapper);
            applyCommonActorStyle(actor);
            renderer_->AddActor(actor);
            derivedProps_.append(actor);
        } else if (part.kind == DerivedPartKind::BoxCrop) {
            vtkNew<vtkBox> box;
            box->SetBounds(part.boxMin[0], part.boxMax[0],
                           part.boxMin[1], part.boxMax[1],
                           part.boxMin[2], part.boxMax[2]);
            vtkNew<vtkClipDataSet> clip;
            clip->SetInputData(activeDataset_);
            clip->SetClipFunction(box);
            clip->InsideOutOn();
            vtkNew<vtkDataSetSurfaceFilter> surf;
            surf->SetInputConnection(clip->GetOutputPort());
            surf->Update();
            vtkNew<vtkPolyDataMapper> mapper;
            mapper->SetInputData(detachPolyData(surf->GetOutput()));
            configureMapperColoring(mapper, arr, isCell, part, primaryLut, primaryBarTitle);
            auto actor = vtkSmartPointer<vtkActor>::New();
            actor->SetMapper(mapper);
            applyCommonActorStyle(actor);
            renderer_->AddActor(actor);
            derivedProps_.append(actor);
        } else if (part.kind == DerivedPartKind::Isosurface) {
            if (!arr) continue;
            vtkNew<vtkContourFilter> contour;
            contour->SetInputData(activeDataset_);
            contour->SetInputArrayToProcess(0, 0, 0,
                isCell ? vtkDataObject::FIELD_ASSOCIATION_CELLS : vtkDataObject::FIELD_ASSOCIATION_POINTS,
                arr->GetName());
            if (part.isoValues.isEmpty() || part.autoP90Iso) {
                const double p90 = computeArrayQuantile(arr, part.component, 0.90);
                contour->SetValue(0, p90);
            } else {
                for (int k = 0; k < part.isoValues.size(); ++k) {
                    contour->SetValue(k, part.isoValues[k]);
                }
            }
            contour->Update();
            vtkNew<vtkPolyDataMapper> mapper;
            mapper->SetInputData(detachPolyData(contour->GetOutput()));
            configureMapperColoring(mapper, arr, false, part, primaryLut, primaryBarTitle);
            auto actor = vtkSmartPointer<vtkActor>::New();
            actor->SetMapper(mapper);
            applyCommonActorStyle(actor);
            renderer_->AddActor(actor);
            derivedProps_.append(actor);
        } else if (part.kind == DerivedPartKind::Streamline) {
            bool vecCell = false;
            vtkDataArray* vec = findVectorArray(activeDataset_, part.fieldName, vecCell);
            if (!vec) continue;
            vtkNew<vtkLineSource> rake;
            rake->SetPoint1(part.seedStart[0], part.seedStart[1], part.seedStart[2]);
            rake->SetPoint2(part.seedEnd[0], part.seedEnd[1], part.seedEnd[2]);
            rake->SetResolution(qBound(2, part.seedCount, 200));

            vtkNew<vtkStreamTracer> tracer;
            tracer->SetInputData(activeDataset_);
            tracer->SetSourceConnection(rake->GetOutputPort());
            tracer->SetInputArrayToProcess(0, 0, 0,
                vecCell ? vtkDataObject::FIELD_ASSOCIATION_CELLS : vtkDataObject::FIELD_ASSOCIATION_POINTS,
                vec->GetName());
            tracer->SetIntegrationDirectionToBoth();
            tracer->SetIntegratorTypeToRungeKutta45();
            tracer->SetMaximumPropagation(part.maxPropagation > 0.0 ? part.maxPropagation : diagLen * 1.5);
            tracer->SetMaximumNumberOfSteps(1200);
            tracer->Update();

            vtkNew<vtkTubeFilter> tube;
            tube->SetInputConnection(tracer->GetOutputPort());
            tube->SetRadius(part.tubeRadius > 0.0 ? part.tubeRadius : qMax(1.0e-4, diagLen * 0.004));
            tube->SetNumberOfSides(8);
            tube->Update();

            vtkNew<vtkPolyDataMapper> mapper;
            mapper->SetInputData(detachPolyData(tube->GetOutput()));
            configureMapperColoring(mapper, vec, false, part, primaryLut, primaryBarTitle);
            auto actor = vtkSmartPointer<vtkActor>::New();
            actor->SetMapper(mapper);
            applyCommonActorStyle(actor);
            renderer_->AddActor(actor);
            derivedProps_.append(actor);
        } else if (part.kind == DerivedPartKind::VectorGlyph) {
            bool vecCell = false;
            vtkDataArray* vec = findVectorArray(activeDataset_, part.fieldName, vecCell);
            if (!vec) continue;
            vtkNew<vtkMaskPoints> mask;
            mask->SetInputData(activeDataset_);
            mask->SetOnRatio(qBound(1, part.glyphStride, 500));
            mask->RandomModeOn();
            mask->SetMaximumNumberOfPoints(4000);
            mask->GenerateVerticesOn();

            vtkNew<vtkArrowSource> arrow;
            arrow->SetTipResolution(10);
            arrow->SetShaftResolution(10);

            vtkNew<vtkGlyph3D> glyph;
            glyph->SetInputConnection(mask->GetOutputPort());
            glyph->SetSourceConnection(arrow->GetOutputPort());
            glyph->SetInputArrayToProcess(1, 0, 0,
                vecCell ? vtkDataObject::FIELD_ASSOCIATION_CELLS : vtkDataObject::FIELD_ASSOCIATION_POINTS,
                vec->GetName());
            glyph->SetVectorModeToUseVector();
            glyph->SetScaleModeToScaleByVector();
            glyph->SetScaleFactor(qMax(1.0e-4, part.glyphScale * diagLen * 0.025));
            glyph->OrientOn();
            glyph->Update();

            vtkNew<vtkPolyDataMapper> mapper;
            mapper->SetInputData(detachPolyData(glyph->GetOutput()));
            configureMapperColoring(mapper, vec, false, part, primaryLut, primaryBarTitle);
            auto actor = vtkSmartPointer<vtkActor>::New();
            actor->SetMapper(mapper);
            applyCommonActorStyle(actor);
            renderer_->AddActor(actor);
            derivedProps_.append(actor);
        } else if (part.kind == DerivedPartKind::SurfaceLic) {
            vtkNew<vtkPlane> plane;
            plane->SetOrigin(part.planeOrigin[0], part.planeOrigin[1], part.planeOrigin[2]);
            plane->SetNormal(part.planeNormal[0], part.planeNormal[1], part.planeNormal[2]);
            vtkNew<vtkCutter> cutter;
            cutter->SetInputData(activeDataset_);
            cutter->SetCutFunction(plane);
            cutter->Update();
            auto licPoly = detachPolyData(cutter->GetOutput());

            bool vecCell = false;
            vtkDataArray* vec = findVectorArray(activeDataset_, part.fieldName, vecCell);
            auto actor = vtkSmartPointer<vtkActor>::New();
            if (vec && !isOffscreenPlatform_) {
                vtkNew<vtkSurfaceLICMapper> licMapper;
                licMapper->SetInputData(licPoly);
                licMapper->SetInputArrayToProcess(0, 0, 0,
                    vecCell ? vtkDataObject::FIELD_ASSOCIATION_CELLS : vtkDataObject::FIELD_ASSOCIATION_POINTS,
                    vec->GetName());
                if (auto* lic = licMapper->GetLICInterface()) {
                    lic->SetEnable(1);
                    lic->SetNumberOfSteps(qBound(5, part.licSteps, 80));
                    lic->SetStepSize(qBound(0.1, part.licStepSize, 5.0));
                    lic->SetColorMode(vtkSurfaceLICInterface::COLOR_MODE_BLEND);
                    lic->SetLICIntensity(0.75);
                }
                configureMapperColoring(licMapper, vec, vecCell, part, primaryLut, primaryBarTitle);
                actor->SetMapper(licMapper);
            } else {
                vtkNew<vtkPolyDataMapper> fallbackMapper;
                fallbackMapper->SetInputData(licPoly);
                configureMapperColoring(fallbackMapper, arr, isCell, part, primaryLut, primaryBarTitle);
                actor->SetMapper(fallbackMapper);
            }
            applyCommonActorStyle(actor);
            renderer_->AddActor(actor);
            derivedProps_.append(actor);
        } else if (part.kind == DerivedPartKind::Volume) {
            if (!arr) continue;
            vtkSmartPointer<vtkImageData> img = vtkImageData::SafeDownCast(activeDataset_);
            if (!img) {
                vtkNew<vtkResampleToImage> resample;
                resample->SetInputDataObject(activeDataset_);
                resample->SetSamplingDimensions(64, 64, 64);
                resample->Update();
                auto detached = vtkSmartPointer<vtkImageData>::New();
                detached->ShallowCopy(resample->GetOutput());
                img = detached;
            }
            if (!img) continue;
            double r[2] = {part.rangeMin, part.rangeMax};
            if (part.autoRange) computeArrayRange(arr, part.component, r);
            auto lut = ColorMapCatalog::instance().buildLut(part.colorMap, r[0], r[1], false);
            vtkNew<vtkPiecewiseFunction> opacityFn;
            opacityFn->AddPoint(r[0], 0.0);
            opacityFn->AddPoint(r[0] + 0.25 * (r[1] - r[0]), 0.05 * part.volumeOpacityScale);
            opacityFn->AddPoint(r[1], qBound(0.05, part.volumeOpacityScale, 1.0));

            vtkNew<vtkVolumeProperty> volProp;
            volProp->SetColor(lut);
            volProp->SetScalarOpacity(opacityFn);
            volProp->ShadeOn();
            volProp->SetInterpolationTypeToLinear();

            vtkNew<vtkGPUVolumeRayCastMapper> volMapper;
            volMapper->SetInputData(img);
            volMapper->SelectScalarArray(arr->GetName());
            volMapper->SetScalarMode(isCell ? VTK_SCALAR_MODE_USE_CELL_FIELD_DATA : VTK_SCALAR_MODE_USE_POINT_FIELD_DATA);

            auto volume = vtkSmartPointer<vtkVolume>::New();
            volume->SetMapper(volMapper);
            volume->SetProperty(volProp);
            renderer_->AddVolume(volume);
            derivedProps_.append(volume);

            if (!primaryLut) {
                primaryLut = lut;
                primaryBarTitle = QString::fromUtf8(arr->GetName());
            }
        }
    }

    if (primaryLut) {
        scalarBar_->SetLookupTable(primaryLut);
        scalarBar_->SetTitle(primaryBarTitle.toUtf8().constData());
        scalarBar_->SetVisibility(model.visual.showScalarBar ? 1 : 0);
    } else {
        scalarBar_->VisibilityOff();
    }

    updateHudBadge();
    safeRender();
}

void VtkSceneWidget::updateHudBadge() {
    QStringList parts;
    if (activeDataset_) {
        parts << QStringLiteral("Field: %1 (%2 pts)")
                     .arg(QFileInfo(activeFieldPath_).fileName())
                     .arg(static_cast<qulonglong>(activeDataset_->GetNumberOfPoints()));
    } else {
        parts << QStringLiteral("Geometry Setup Preview");
    }
    if (!derivedProps_.isEmpty()) {
        parts << QStringLiteral("Derived: %1").arg(derivedProps_.size());
    }
    if (lastVisual_.osprayEnabled && COOLLBM_HAS_OSPRAY) {
        parts << QStringLiteral("OSPRay Pathtracer (%1 spp%2)")
                     .arg(lastVisual_.ospraySamples)
                     .arg(lastVisual_.osprayDenoiser ? QStringLiteral(" + OIDN") : QString());
    }
    hudOverlay_->setText(parts.join(QStringLiteral("  |  ")));
    hudOverlay_->adjustSize();
    hudOverlay_->show();
}

void VtkSceneWidget::resetCamera() {
    renderer_->ResetCamera();
    renderer_->ResetCameraClippingRange();
    safeRender();
}

void VtkSceneWidget::setStandardView(const QString& viewKey) {
    renderer_->ResetCamera();
    auto* cam = renderer_->GetActiveCamera();
    if (!cam) return;
    double fp[3] = {0.0, 0.0, 0.0};
    cam->GetFocalPoint(fp);
    const double dist = qMax(1.0, cam->GetDistance());

    if (viewKey == QStringLiteral("+X")) {
        cam->SetPosition(fp[0] + dist, fp[1], fp[2]);
        cam->SetViewUp(0.0, 0.0, 1.0);
    } else if (viewKey == QStringLiteral("-X")) {
        cam->SetPosition(fp[0] - dist, fp[1], fp[2]);
        cam->SetViewUp(0.0, 0.0, 1.0);
    } else if (viewKey == QStringLiteral("+Y")) {
        cam->SetPosition(fp[0], fp[1] + dist, fp[2]);
        cam->SetViewUp(0.0, 0.0, 1.0);
    } else if (viewKey == QStringLiteral("-Y")) {
        cam->SetPosition(fp[0], fp[1] - dist, fp[2]);
        cam->SetViewUp(0.0, 0.0, 1.0);
    } else if (viewKey == QStringLiteral("+Z")) {
        cam->SetPosition(fp[0], fp[1], fp[2] + dist);
        cam->SetViewUp(0.0, 1.0, 0.0);
    } else if (viewKey == QStringLiteral("-Z")) {
        cam->SetPosition(fp[0], fp[1], fp[2] - dist);
        cam->SetViewUp(0.0, 1.0, 0.0);
    } else {
        // Isometric
        const double s = dist / std::sqrt(3.0);
        cam->SetPosition(fp[0] + s, fp[1] - s, fp[2] + s * 0.85);
        cam->SetViewUp(0.0, 0.0, 1.0);
    }
    renderer_->ResetCameraClippingRange();
    safeRender();
}

CameraPreset VtkSceneWidget::captureCameraPreset(const QString& name) const {
    CameraPreset p;
    p.name = name;
    if (auto* cam = renderer_->GetActiveCamera()) {
        cam->GetPosition(p.position.data());
        cam->GetFocalPoint(p.focalPoint.data());
        cam->GetViewUp(p.viewUp.data());
        p.viewAngle = cam->GetViewAngle();
        p.parallelProjection = (cam->GetParallelProjection() != 0);
        p.parallelScale = cam->GetParallelScale();
    }
    return p;
}

void VtkSceneWidget::applyCameraPreset(const CameraPreset& preset) {
    if (auto* cam = renderer_->GetActiveCamera()) {
        cam->SetPosition(preset.position[0], preset.position[1], preset.position[2]);
        cam->SetFocalPoint(preset.focalPoint[0], preset.focalPoint[1], preset.focalPoint[2]);
        cam->SetViewUp(preset.viewUp[0], preset.viewUp[1], preset.viewUp[2]);
        cam->SetViewAngle(preset.viewAngle);
        cam->SetParallelProjection(preset.parallelProjection ? 1 : 0);
        cam->SetParallelScale(preset.parallelScale);
        renderer_->ResetCameraClippingRange();
        safeRender();
    }
}

bool VtkSceneWidget::exportScreenshot(const QString& pngPath,
                                      int width,
                                      int height,
                                      bool transparentBackground,
                                      QString& error) {
    if (isOffscreenPlatform_) {
        error = QStringLiteral("Screenshot capture requires a GPU/OpenGL display context.");
        return false;
    }
    if (!renderWindow_) {
        error = QStringLiteral("Render window is not initialized.");
        return false;
    }

    const int* oldSize = renderWindow_->GetSize();
    const int scale = (oldSize[0] > 0 && width > oldSize[0])
        ? qBound(1, static_cast<int>(std::ceil(static_cast<double>(width) / static_cast<double>(oldSize[0]))), 4)
        : 1;
    Q_UNUSED(height);

    const bool oldGrad = renderer_->GetGradientBackground();
    const double oldAlpha = renderer_->GetBackgroundAlpha();
    if (transparentBackground) {
        renderer_->GradientBackgroundOff();
        renderer_->SetBackgroundAlpha(0.0);
    }

    renderWindow_->Render();
    vtkNew<vtkWindowToImageFilter> w2i;
    w2i->SetInput(renderWindow_);
    w2i->SetScale(scale);
    w2i->SetInputBufferType(transparentBackground ? VTK_RGBA : VTK_RGB);
    w2i->ReadFrontBufferOff();
    w2i->Update();

    if (transparentBackground) {
        renderer_->SetGradientBackground(oldGrad);
        renderer_->SetBackgroundAlpha(oldAlpha);
        renderWindow_->Render();
    }

    vtkNew<vtkPNGWriter> writer;
    writer->SetFileName(pngPath.toUtf8().constData());
    writer->SetInputConnection(w2i->GetOutputPort());
    writer->Write();

    if (!QFileInfo::exists(pngPath)) {
        error = QStringLiteral("Failed to write PNG screenshot: %1").arg(pngPath);
        return false;
    }
    return true;
}

bool VtkSceneWidget::exportAnimation(const QVector<ResultEntry>& frames,
                                     const SimulationModel& model,
                                     const QString& outputDirOrVideo,
                                     int width,
                                     int height,
                                     int fps,
                                     const QString& ffmpegExe,
                                     QString& summaryOut,
                                     QString& error) {
    if (frames.isEmpty()) {
        error = QStringLiteral("No field frames available to export.");
        return false;
    }
    const QFileInfo outFi(outputDirOrVideo);
    const bool wantsVideo = outFi.suffix().compare(QStringLiteral("mp4"), Qt::CaseInsensitive) == 0 ||
                            outFi.suffix().compare(QStringLiteral("webm"), Qt::CaseInsensitive) == 0 ||
                            outFi.suffix().compare(QStringLiteral("gif"), Qt::CaseInsensitive) == 0;
    const QString framesDir = wantsVideo
        ? QDir(outFi.absolutePath()).filePath(outFi.completeBaseName() + QStringLiteral("_frames"))
        : outputDirOrVideo;
    QDir().mkpath(framesDir);

    int exported = 0;
    for (int i = 0; i < frames.size(); ++i) {
        QString loadErr;
        if (!loadFieldFileSync(frames[i].absolutePath, loadErr)) continue;
        rebuildDerivedParts(model);
        QCoreApplication::processEvents();
        const QString pngPath = QDir(framesDir).filePath(QStringLiteral("frame_%1.png").arg(i, 5, 10, QChar('0')));
        QString capErr;
        if (!exportScreenshot(pngPath, width, height, false, capErr)) {
            error = capErr;
            return false;
        }
        ++exported;
    }

    if (wantsVideo && !ffmpegExe.trimmed().isEmpty() && QFileInfo::exists(ffmpegExe)) {
        QProcess ff;
        QStringList args = {
            QStringLiteral("-y"),
            QStringLiteral("-framerate"), QString::number(qBound(1, fps, 60)),
            QStringLiteral("-i"), QDir(framesDir).filePath(QStringLiteral("frame_%05d.png")),
            QStringLiteral("-pix_fmt"), QStringLiteral("yuv420p"),
            outputDirOrVideo
        };
        ff.start(ffmpegExe, args);
        if (ff.waitForFinished(120000) && ff.exitCode() == 0) {
            summaryOut = QStringLiteral("Exported %1 frames and encoded video: %2").arg(exported).arg(outputDirOrVideo);
            return true;
        }
        summaryOut = QStringLiteral("Exported %1 PNG frames to %2 (FFmpeg encoding failed; frames preserved).")
                         .arg(exported).arg(framesDir);
        return true;
    }

    summaryOut = QStringLiteral("Exported %1 PNG animation frames to %2.").arg(exported).arg(framesDir);
    return true;
}

} // namespace coollbm::gui
