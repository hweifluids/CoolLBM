#include "VtkSceneWidget.hpp"

#include "ColorMapCatalog.hpp"
#include "app/VectorIcons.hpp"

#include <QCoreApplication>
#include <QDir>
#include <QFileInfo>
#include <QGuiApplication>
#include <QHBoxLayout>
#include <QLabel>
#include <QMenu>
#include <QProcess>
#include <QResizeEvent>
#include <QToolButton>
#include <QVBoxLayout>
#include <QtConcurrent>

#include <QVTKOpenGLNativeWidget.h>
#include <vtkAppendPolyData.h>
#include <vtkArrowSource.h>
#include <vtkAxesActor.h>
#include <vtkBox.h>
#include <vtkCamera.h>
#include <vtkCaptionActor2D.h>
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
#include <vtkFloatArray.h>
#include <vtkGPUVolumeRayCastMapper.h>
#include <vtkGlyph3D.h>
#include <vtkGradientFilter.h>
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
#include <vtkPolyDataMapper.h>
#include <vtkProbeFilter.h>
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
#include <vector>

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
    case coollbm::generic::BoundaryType::Velocity: return {0.08, 0.44, 0.68};
    case coollbm::generic::BoundaryType::Pressure: return {0.78, 0.42, 0.14};
    case coollbm::generic::BoundaryType::Open:     return {0.82, 0.58, 0.18};
    case coollbm::generic::BoundaryType::Wall:     return {0.42, 0.47, 0.52};
    case coollbm::generic::BoundaryType::FreeSlip: return {0.20, 0.56, 0.42};
    case coollbm::generic::BoundaryType::Periodic: return {0.48, 0.40, 0.68};
    }
    return {0.5, 0.5, 0.5};
}

int boundaryIndexFromRef(const QString& ref) {
    if (ref == QStringLiteral("boundary:west")) return 0;
    if (ref == QStringLiteral("boundary:east")) return 1;
    if (ref == QStringLiteral("boundary:south")) return 2;
    if (ref == QStringLiteral("boundary:north")) return 3;
    if (ref == QStringLiteral("boundary:bottom")) return 4;
    if (ref == QStringLiteral("boundary:top")) return 5;
    return -1;
}

bool isDerivedFieldRequest(const QString& fieldName) {
    const QString low = fieldName.trimmed().toLower();
    return low == QStringLiteral("vorticity") ||
           low == QStringLiteral("q-criterion") ||
           low == QStringLiteral("qcriterion") ||
           low == QStringLiteral("q_criterion") ||
           low == QStringLiteral("divergence");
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
    const QString low = preferredName.trimmed().toLower();
    auto matchData = [&](vtkFieldData* fd) -> vtkDataArray* {
        if (!fd) return nullptr;
        for (int i = 0; i < fd->GetNumberOfArrays(); ++i) {
            auto* a = vtkDataArray::SafeDownCast(fd->GetAbstractArray(i));
            if (!a || !a->GetName()) continue;
            const QString an = QString::fromUtf8(a->GetName()).toLower();
            if (an == low ||
                (low == QStringLiteral("velocity") && (an == QStringLiteral("u") || an == QStringLiteral("u_avg") || an.contains(QStringLiteral("vel")))) ||
                ((low == QStringLiteral("q-criterion") || low == QStringLiteral("qcriterion") || low == QStringLiteral("q_criterion")) &&
                 (an == QStringLiteral("q-criterion") || an == QStringLiteral("qcriterion"))) ||
                (low == QStringLiteral("density") && (an == QStringLiteral("rho") || an == QStringLiteral("rho_avg") || an == QStringLiteral("density")))) {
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
    if (auto* a = findArray(ds, QStringLiteral("velocity"), isCellOut); a && a->GetNumberOfComponents() >= 3) {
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
        arr->GetRange(outRange, -1);
    } else {
        const int c = std::clamp(component, 0, arr->GetNumberOfComponents() - 1);
        arr->GetRange(outRange, c);
    }
    if (!std::isfinite(outRange[0]) || !std::isfinite(outRange[1]) || outRange[1] <= outRange[0]) {
        outRange[0] = 0.0;
        outRange[1] = 1.0;
    }
}

vtkSmartPointer<vtkPolyData> detachPolyData(vtkPolyData* src) {
    auto out = vtkSmartPointer<vtkPolyData>::New();
    if (src) out->ShallowCopy(src);
    return out;
}

vtkSmartPointer<vtkDataSet> detachDataSet(vtkDataSet* src) {
    if (!src) return nullptr;
    vtkSmartPointer<vtkDataSet> out;
    out.TakeReference(src->NewInstance());
    out->ShallowCopy(src);
    return out;
}

vtkSmartPointer<vtkDataSet> extractFirstDataSet(vtkDataObject* obj) {
    if (!obj) return nullptr;
    if (auto* ds = vtkDataSet::SafeDownCast(obj)) {
        return detachDataSet(ds);
    }
    if (auto* comp = vtkCompositeDataSet::SafeDownCast(obj)) {
        vtkSmartPointer<vtkCompositeDataIterator> it;
        it.TakeReference(comp->NewIterator());
        for (it->InitTraversal(); !it->IsDoneWithTraversal(); it->GoToNextItem()) {
            if (auto* leaf = vtkDataSet::SafeDownCast(it->GetCurrentDataObject())) {
                if (leaf->GetNumberOfPoints() > 0) return detachDataSet(leaf);
            }
        }
    }
    return nullptr;
}

// Create a scalar copy of a multi-component array so vtkContourFilter contours
// true vector magnitude (or selected component) instead of component 0.
vtkSmartPointer<vtkDataSet> prepareContourDataset(vtkDataSet* ds,
                                                  vtkDataArray* arr,
                                                  bool isCell,
                                                  int component,
                                                  QByteArray& contourArrayNameOut) {
    if (!ds || !arr) return nullptr;
    if (arr->GetNumberOfComponents() == 1) {
        contourArrayNameOut = QByteArray(arr->GetName());
        return ds;
    }
    auto copy = detachDataSet(ds);
    const vtkIdType n = arr->GetNumberOfTuples();
    const int nComp = arr->GetNumberOfComponents();
    auto scalar = vtkSmartPointer<vtkFloatArray>::New();
    scalar->SetName("__coollbm_iso_scalar");
    scalar->SetNumberOfComponents(1);
    scalar->SetNumberOfTuples(n);
    for (vtkIdType i = 0; i < n; ++i) {
        double v = 0.0;
        if (component < 0) {
            double s2 = 0.0;
            for (int c = 0; c < nComp; ++c) {
                const double cc = arr->GetComponent(i, c);
                s2 += cc * cc;
            }
            v = std::sqrt(s2);
        } else {
            v = arr->GetComponent(i, std::clamp(component, 0, nComp - 1));
        }
        scalar->SetValue(i, static_cast<float>(v));
    }
    if (isCell) {
        copy->GetCellData()->AddArray(scalar);
    } else {
        copy->GetPointData()->AddArray(scalar);
    }
    contourArrayNameOut = QByteArray("__coollbm_iso_scalar");
    return copy;
}

void applySurfaceRepresentation(vtkActor* actor,
                                const DisplayerSpec& d,
                                const SceneVisualSettings& visual) {
    if (!actor) return;
    auto* prop = actor->GetProperty();
    prop->SetOpacity(qBound(0.02, d.opacity, 1.0));
    prop->SetMetallic(qBound(0.0, visual.pbrMetallic, 1.0));
    prop->SetRoughness(qBound(0.05, visual.pbrRoughness, 1.0));
    switch (d.representation) {
    case SurfaceRepresentation::Surface:
        prop->SetRepresentationToSurface();
        prop->EdgeVisibilityOff();
        break;
    case SurfaceRepresentation::Wireframe:
        prop->SetRepresentationToWireframe();
        prop->EdgeVisibilityOff();
        break;
    case SurfaceRepresentation::SurfaceWithEdges:
        prop->SetRepresentationToSurface();
        prop->EdgeVisibilityOn();
        prop->SetEdgeColor(0.16, 0.22, 0.28);
        break;
    case SurfaceRepresentation::Points:
        prop->SetRepresentationToPoints();
        prop->SetPointSize(static_cast<float>(qBound(1.0, d.particlePointSize, 16.0)));
        break;
    }
    if (d.solidColorMode) {
        prop->SetColor(d.solidColor.redF(), d.solidColor.greenF(), d.solidColor.blueF());
    }
}

void configureDisplayerColoring(vtkMapper* mapper,
                                vtkDataArray* arr,
                                bool isCellData,
                                const DisplayerSpec& d,
                                vtkSmartPointer<vtkDiscretizableColorTransferFunction>& activeLutOut,
                                QString& activeBarTitleOut) {
    if (!mapper) return;
    if (d.solidColorMode || !arr) {
        mapper->ScalarVisibilityOff();
        return;
    }

    double r[2] = {d.rangeMin, d.rangeMax};
    if (d.autoRange) {
        computeArrayRange(arr, d.component, r);
    }
    auto lut = ColorMapCatalog::instance().buildLut(d.colorMap, r[0], r[1], d.invertColorMap);
    if (d.bandedContour) {
        lut->SetDiscretize(1);
        lut->SetNumberOfValues(qBound(2, d.contourLevels, 64));
        lut->Build();
    } else {
        lut->SetDiscretize(0);
    }

    if (arr->GetNumberOfComponents() > 1) {
        if (d.component < 0) {
            lut->SetVectorModeToMagnitude();
        } else {
            lut->SetVectorModeToComponent();
            lut->SetVectorComponent(std::clamp(d.component, 0, arr->GetNumberOfComponents() - 1));
        }
    }

    mapper->ScalarVisibilityOn();
    mapper->SetScalarMode(isCellData ? VTK_SCALAR_MODE_USE_CELL_FIELD_DATA : VTK_SCALAR_MODE_USE_POINT_FIELD_DATA);
    mapper->SelectColorArray(arr->GetName());
    mapper->SetLookupTable(lut);
    mapper->UseLookupTableScalarRangeOn();

    if (d.showColorBar && !activeLutOut) {
        activeLutOut = lut;
        QString compSuffix;
        if (arr->GetNumberOfComponents() > 1) {
            if (d.component < 0) compSuffix = QStringLiteral(" (Mag)");
            else if (d.component == 0) compSuffix = QStringLiteral(" [X]");
            else if (d.component == 1) compSuffix = QStringLiteral(" [Y]");
            else if (d.component == 2) compSuffix = QStringLiteral(" [Z]");
            else compSuffix = QStringLiteral(" [%1]").arg(d.component);
        }
        activeBarTitleOut = QString::fromUtf8(arr->GetName()) + compSuffix;
    }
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
    if (!isOffscreenPlatform_) {
        renderWindow_->SetMultiSamples(4);
    }
    renderer_ = vtkSmartPointer<vtkRenderer>::New();
    renderer_->GradientBackgroundOn();
    renderer_->SetBackground(0.96, 0.97, 0.98);
    renderer_->SetBackground2(0.81, 0.85, 0.89);
    if (!isOffscreenPlatform_) {
        renderer_->SetUseFXAA(true);
    }
    renderWindow_->AddRenderer(renderer_);

    scalarBar_ = vtkSmartPointer<vtkScalarBarActor>::New();
    scalarBar_->SetNumberOfLabels(5);
    scalarBar_->SetWidth(0.062);
    scalarBar_->SetHeight(0.36);
    scalarBar_->SetPosition(0.916, 0.31);
    scalarBar_->SetBarRatio(0.24);
    scalarBar_->SetTitleRatio(0.11);
    scalarBar_->SetVerticalTitleSeparation(8);
    scalarBar_->SetLabelFormat("%.3g");
    scalarBar_->UnconstrainedFontSizeOn();
    scalarBar_->DrawFrameOff();
    scalarBar_->UseOpacityOff();
    scalarBar_->VisibilityOff();
    scalarBar_->GetTitleTextProperty()->SetFontFamilyToArial();
    scalarBar_->GetTitleTextProperty()->SetFontSize(12);
    scalarBar_->GetTitleTextProperty()->BoldOn();
    scalarBar_->GetTitleTextProperty()->ItalicOff();
    scalarBar_->GetTitleTextProperty()->ShadowOff();
    scalarBar_->GetLabelTextProperty()->SetFontFamilyToArial();
    scalarBar_->GetLabelTextProperty()->SetFontSize(11);
    scalarBar_->GetLabelTextProperty()->ItalicOff();
    scalarBar_->GetLabelTextProperty()->ShadowOff();
    renderer_->AddActor2D(scalarBar_);

    if (!isOffscreenPlatform_) {
        vtkWidget_ = new QVTKOpenGLNativeWidget(this);
        vtkWidget_->setRenderWindow(renderWindow_);
        vtkWidget_->setContextMenuPolicy(Qt::CustomContextMenu);
        connect(vtkWidget_, &QWidget::customContextMenuRequested, this, [this](const QPoint& pt) {
            showViewportContextMenu(vtkWidget_->mapToGlobal(pt));
        });
        layout->addWidget(vtkWidget_, 1);

        if (auto* interactor = renderWindow_->GetInteractor()) {
            vtkNew<vtkInteractorStyleTrackballCamera> style;
            interactor->SetInteractorStyle(style);

            auto axes = vtkSmartPointer<vtkAxesActor>::New();
            axes->SetShaftTypeToCylinder();
            axes->SetCylinderRadius(0.022);
            axes->SetConeRadius(0.12);
            axes->SetTotalLength(1.0, 1.0, 1.0);
            for (auto* cap : {axes->GetXAxisCaptionActor2D(),
                              axes->GetYAxisCaptionActor2D(),
                              axes->GetZAxisCaptionActor2D()}) {
                if (cap && cap->GetCaptionTextProperty()) {
                    cap->GetCaptionTextProperty()->SetFontFamilyToArial();
                    cap->GetCaptionTextProperty()->BoldOn();
                    cap->GetCaptionTextProperty()->ItalicOff();
                    cap->GetCaptionTextProperty()->ShadowOff();
                    cap->GetCaptionTextProperty()->SetColor(0.14, 0.18, 0.22);
                }
            }
            axesActorProp_ = axes;
            axesWidget_ = vtkSmartPointer<vtkOrientationMarkerWidget>::New();
            axesWidget_->SetOrientationMarker(axes);
            axesWidget_->SetInteractor(interactor);
            axesWidget_->SetViewport(0.0, 0.0, 0.12, 0.17);
            axesWidget_->EnabledOn();
            axesWidget_->InteractiveOff();
        }
    } else {
        auto* placeholder = new QLabel(QStringLiteral("CoolLBM 3D Scene (Offscreen Mode)"), this);
        placeholder->setObjectName(QStringLiteral("mutedLabel"));
        placeholder->setAlignment(Qt::AlignCenter);
        layout->addWidget(placeholder, 1);
    }

    // Subtle floating top-right viewport micro-controls (4 crisp 22x22 hairline buttons).
    microBar_ = new QWidget(this);
    microBar_->setAttribute(Qt::WA_StyledBackground, false);
    auto* mLay = new QHBoxLayout(microBar_);
    mLay->setContentsMargins(0, 0, 0, 0);
    mLay->setSpacing(3);
    auto makeMicroBtn = [&](const QString& tip, bool checkable) {
        auto* b = new QToolButton(microBar_);
        b->setObjectName(QStringLiteral("viewport_micro_btn"));
        b->setFixedSize(22, 22);
        b->setIconSize(QSize(13, 13));
        b->setToolTip(tip);
        b->setCheckable(checkable);
        b->setCursor(Qt::PointingHandCursor);
        mLay->addWidget(b);
        return b;
    };
    btnFit_ = makeMicroBtn(QStringLiteral("Reset View to Fit (R)"), false);
    btnIso_ = makeMicroBtn(QStringLiteral("Isometric Orientation"), false);
    btnOrtho_ = makeMicroBtn(QStringLiteral("Toggle Parallel / Perspective Projection"), true);
    btnAxes_ = makeMicroBtn(QStringLiteral("Toggle Orientation Axes"), true);
    btnAxes_->setChecked(true);
    microBar_->adjustSize();
    refreshMicroBarIcons();
    positionMicroBar();

    connect(btnFit_, &QToolButton::clicked, this, &VtkSceneWidget::resetCamera);
    connect(btnIso_, &QToolButton::clicked, this, [this]() { setStandardView(QStringLiteral("Iso")); });
    connect(btnOrtho_, &QToolButton::toggled, this, &VtkSceneWidget::setParallelProjection);
    connect(btnAxes_, &QToolButton::toggled, this, [this](bool on) {
        lastVisual_.showOrientationAxes = on;
        if (axesWidget_) axesWidget_->SetEnabled(on ? 1 : 0);
        safeRender();
    });

    connect(fieldWatcher_, &QFutureWatcher<AsyncLoadResult>::finished, this, [this]() {
        const AsyncLoadResult res = fieldWatcher_->result();
        if (res.generation != fieldGen_.load()) return;
        if (!res.dataset) {
            emit datasetLoadFailed(res.filePath, res.error);
            return;
        }
        activeDataset_ = res.dataset;
        augmentedDataset_ = nullptr;
        activeFieldPath_ = res.filePath;
        CachedDataset cd;
        cd.dataset = res.dataset;
        cd.estimatedBytes = static_cast<qint64>(res.dataset->GetActualMemorySize()) * 1024LL;
        datasetCache_.insert(res.filePath, cd);
        cacheLru_.removeAll(res.filePath);
        cacheLru_.append(res.filePath);
        trimCache();
        extractFieldMetadata(activeDataset_);
        emit datasetLoaded(res.filePath, availableFields_);
    });

    connect(particleWatcher_, &QFutureWatcher<AsyncLoadResult>::finished, this, [this]() {
        const AsyncLoadResult res = particleWatcher_->result();
        if (res.generation != particleGen_.load()) return;
        if (!res.dataset) return;
        activeParticles_ = res.dataset;
        activeParticlePath_ = res.filePath;
        emit particlesLoaded(res.filePath);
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
    refreshMicroBarIcons();
    updateScalarBarContrast(lastVisual_);
    safeRender();
}

void VtkSceneWidget::resizeEvent(QResizeEvent* event) {
    QWidget::resizeEvent(event);
    positionMicroBar();
}

void VtkSceneWidget::positionMicroBar() {
    if (!microBar_) return;
    microBar_->adjustSize();
    microBar_->move(qMax(6, width() - microBar_->width() - 8), 8);
    microBar_->raise();
}

void VtkSceneWidget::refreshMicroBarIcons() {
    const ThemeSpec s = ThemeManager::spec(themeMode_);
    if (btnFit_) btnFit_->setIcon(VectorIcons::icon(GlyphId::Scene, s.buttonText, s.highlight, 13));
    if (btnIso_) btnIso_->setIcon(VectorIcons::icon(GlyphId::Geometry, s.buttonText, s.highlight, 13));
    if (btnOrtho_) btnOrtho_->setIcon(VectorIcons::icon(GlyphId::Mesh, s.buttonText, s.highlight, 13));
    if (btnAxes_) btnAxes_->setIcon(VectorIcons::icon(GlyphId::CameraAxis, s.buttonText, s.highlight, 13));
}

void VtkSceneWidget::setParallelProjection(bool parallel) {
    if (auto* cam = renderer_->GetActiveCamera()) {
        cam->SetParallelProjection(parallel ? 1 : 0);
        renderer_->ResetCameraClippingRange();
        if (btnOrtho_ && btnOrtho_->isChecked() != parallel) {
            QSignalBlocker b(btnOrtho_);
            btnOrtho_->setChecked(parallel);
        }
        safeRender();
    }
}

bool VtkSceneWidget::isParallelProjection() const {
    if (auto* cam = renderer_->GetActiveCamera()) {
        return cam->GetParallelProjection() != 0;
    }
    return false;
}

void VtkSceneWidget::showViewportContextMenu(const QPoint& globalPos) {
    QMenu menu(this);
    menu.addAction(QStringLiteral("Reset View"), this, &VtkSceneWidget::resetCamera);
    auto* actPar = menu.addAction(QStringLiteral("Parallel Projection"));
    actPar->setCheckable(true);
    actPar->setChecked(isParallelProjection());
    connect(actPar, &QAction::toggled, this, &VtkSceneWidget::setParallelProjection);

    auto* viewSub = menu.addMenu(QStringLiteral("Standard Views"));
    for (const QString& v : {QStringLiteral("Iso"), QStringLiteral("+X"), QStringLiteral("-X"),
                             QStringLiteral("+Y"), QStringLiteral("-Y"), QStringLiteral("+Z"), QStringLiteral("-Z")}) {
        viewSub->addAction(v, this, [this, v]() { setStandardView(v); });
    }
    auto* actAxes = menu.addAction(QStringLiteral("Orientation Axes"));
    actAxes->setCheckable(true);
    actAxes->setChecked(lastVisual_.showOrientationAxes);
    connect(actAxes, &QAction::toggled, this, [this](bool on) {
        if (btnAxes_) btnAxes_->setChecked(on);
    });

    menu.addSeparator();
    menu.addAction(QStringLiteral("Save Hardcopy (PNG)..."), this, &VtkSceneWidget::screenshotRequested);
    if (!sceneId_.isEmpty()) {
        menu.addAction(QStringLiteral("Scene Attributes..."), this, [this]() {
            emit editAttributesRequested(sceneId_);
        });
    }
    menu.exec(globalPos);
}

void VtkSceneWidget::updateScalarBarContrast(const SceneVisualSettings& visual) {
    const double luma = 0.2126 * visual.backgroundBottom.redF() +
                        0.7152 * visual.backgroundBottom.greenF() +
                        0.0722 * visual.backgroundBottom.blueF();
    const bool darkBg = (luma < 0.50);
    const double c = darkBg ? 0.93 : 0.14;
    if (scalarBar_) {
        scalarBar_->GetTitleTextProperty()->SetColor(c, c, c);
        scalarBar_->GetLabelTextProperty()->SetColor(c, c, c);
    }
    if (auto* axes = vtkAxesActor::SafeDownCast(axesActorProp_)) {
        for (auto* cap : {axes->GetXAxisCaptionActor2D(),
                          axes->GetYAxisCaptionActor2D(),
                          axes->GetZAxisCaptionActor2D()}) {
            if (cap && cap->GetCaptionTextProperty()) {
                cap->GetCaptionTextProperty()->SetColor(c, c, c);
            }
        }
    }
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

void VtkSceneWidget::clearSceneProps() {
    for (const auto& p : sceneProps_) {
        renderer_->RemoveViewProp(p);
    }
    sceneProps_.clear();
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

vtkSmartPointer<vtkDataSet> VtkSceneWidget::ensureDerivedFields(vtkDataSet* input, const QString& requestedField) {
    if (!input) return nullptr;
    if (!isDerivedFieldRequest(requestedField)) {
        return input;
    }
    bool alreadyCell = false;
    if (auto* existing = findArray(input, requestedField, alreadyCell)) {
        const QString an = QString::fromUtf8(existing->GetName()).toLower();
        if (an == requestedField.trimmed().toLower()) {
            return input;
        }
    }
    bool vecCell = false;
    vtkDataArray* vec = findVectorArray(input, QStringLiteral("velocity"), vecCell);
    if (!vec) {
        return input;
    }
    vtkNew<vtkGradientFilter> grad;
    grad->SetInputData(input);
    grad->SetInputArrayToProcess(0, 0, 0,
        vecCell ? vtkDataObject::FIELD_ASSOCIATION_CELLS : vtkDataObject::FIELD_ASSOCIATION_POINTS,
        vec->GetName());
    grad->ComputeGradientOff();
    grad->ComputeVorticityOn();
    grad->SetVorticityArrayName("Vorticity");
    grad->ComputeQCriterionOn();
    grad->SetQCriterionArrayName("Q-Criterion");
    grad->ComputeDivergenceOn();
    grad->SetDivergenceArrayName("Divergence");
    grad->Update();
    if (auto* outDs = vtkDataSet::SafeDownCast(grad->GetOutput())) {
        return detachDataSet(outDs);
    }
    return input;
}

vtkSmartPointer<vtkDataSet> VtkSceneWidget::workingDatasetForField(const QString& fieldName) {
    if (!activeDataset_) return nullptr;
    if (!isDerivedFieldRequest(fieldName)) {
        return activeDataset_;
    }
    if (!augmentedDataset_) {
        augmentedDataset_ = ensureDerivedFields(activeDataset_, fieldName);
    }
    return augmentedDataset_ ? augmentedDataset_ : activeDataset_;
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
    auto pd = detachPolyData(reader->GetOutput());
    if (pd && pd->GetNumberOfPoints() > 0) {
        stlCache_.insert(key, pd);
        return pd;
    }
    return nullptr;
}

vtkSmartPointer<vtkPolyData> VtkSceneWidget::buildGeometryPolyData(const coollbm::generic::GeometrySpec& g,
                                                                   const std::filesystem::path& baseDir) {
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
        return detachPolyData(cube->GetOutput());
    }
    if (g.kind == coollbm::generic::GeometryKind::Sphere) {
        vtkNew<vtkSphereSource> sph;
        sph->SetCenter(g.center[0], g.center[1], g.center[2]);
        sph->SetRadius(qMax(1.0e-4, g.radius));
        sph->SetThetaResolution(qBound(16, g.tessellation, 96));
        sph->SetPhiResolution(qBound(12, g.tessellation / 2, 64));
        sph->Update();
        return detachPolyData(sph->GetOutput());
    }
    if (g.kind == coollbm::generic::GeometryKind::Cylinder) {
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
        return detachPolyData(tf->GetOutput());
    }
    if (g.kind == coollbm::generic::GeometryKind::Stl && !g.file.empty()) {
        std::filesystem::path p(g.file);
        if (!p.is_absolute() && !baseDir.empty()) {
            p = baseDir / p;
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
            return detachPolyData(tf->GetOutput());
        }
    }
    return nullptr;
}

vtkSmartPointer<vtkPolyData> VtkSceneWidget::buildAllGeometriesPolyData(const SimulationModel& model) {
    if (model.deck.geometries.empty()) return nullptr;
    vtkNew<vtkAppendPolyData> append;
    int count = 0;
    for (const auto& g : model.deck.geometries) {
        auto pd = buildGeometryPolyData(g, model.deck.base_dir);
        if (pd && pd->GetNumberOfPoints() > 0) {
            append->AddInputData(pd);
            ++count;
        }
    }
    if (count == 0) return nullptr;
    append->Update();
    return detachPolyData(append->GetOutput());
}

vtkSmartPointer<vtkPolyData> VtkSceneWidget::buildBoundaryFacePolyData(const SimulationModel& model,
                                                                       const SimulationDiagnostics& diag,
                                                                       int faceIndex,
                                                                       int resolution) const {
    const double ox = model.deck.origin[0];
    const double oy = model.deck.origin[1];
    const double oz = model.deck.origin[2];
    const double lx = (diag.grid[0] > 0u) ? static_cast<double>(diag.grid[0]) * diag.dx : qMax(1.0, model.deck.size[0]);
    const double ly = (diag.grid[1] > 0u) ? static_cast<double>(diag.grid[1]) * diag.dx : qMax(1.0, model.deck.size[1]);
    const double lz = (diag.grid[2] > 0u) ? static_cast<double>(diag.grid[2]) * diag.dx : qMax(1.0, model.deck.size[2]);

    vtkNew<vtkPlaneSource> plane;
    plane->SetXResolution(qMax(1, resolution));
    plane->SetYResolution(qMax(1, resolution));
    switch (faceIndex) {
    case 0: // West
        plane->SetOrigin(ox, oy, oz);
        plane->SetPoint1(ox, oy + ly, oz);
        plane->SetPoint2(ox, oy, oz + lz);
        break;
    case 1: // East
        plane->SetOrigin(ox + lx, oy, oz);
        plane->SetPoint1(ox + lx, oy + ly, oz);
        plane->SetPoint2(ox + lx, oy, oz + lz);
        break;
    case 2: // South
        plane->SetOrigin(ox, oy, oz);
        plane->SetPoint1(ox + lx, oy, oz);
        plane->SetPoint2(ox, oy, oz + lz);
        break;
    case 3: // North
        plane->SetOrigin(ox, oy + ly, oz);
        plane->SetPoint1(ox + lx, oy + ly, oz);
        plane->SetPoint2(ox, oy + ly, oz + lz);
        break;
    case 4: // Bottom
        plane->SetOrigin(ox, oy, oz);
        plane->SetPoint1(ox + lx, oy, oz);
        plane->SetPoint2(ox, oy + ly, oz);
        break;
    case 5: // Top
    default:
        plane->SetOrigin(ox, oy, oz + lz);
        plane->SetPoint1(ox + lx, oy, oz + lz);
        plane->SetPoint2(ox, oy + ly, oz + lz);
        break;
    }
    plane->Update();
    return detachPolyData(plane->GetOutput());
}

void VtkSceneWidget::configureLighting(const SceneVisualSettings& visual) {
    renderer_->RemoveAllLights();
    renderer_->AutomaticLightCreationOff();
    if (visual.lightingMode == QStringLiteral("SceneLight")) {
        // Balanced studio rig: overhead key + soft camera fill so no side is ever black
        vtkNew<vtkLight> key;
        key->SetLightTypeToSceneLight();
        key->PositionalOff();
        key->SetPosition(1.8, -1.6, 2.8);
        key->SetIntensity(0.72);
        renderer_->AddLight(key);

        vtkNew<vtkLight> fill;
        fill->SetLightTypeToHeadlight();
        fill->SetIntensity(0.62);
        renderer_->AddLight(fill);
    } else if (visual.lightingMode == QStringLiteral("Directional")) {
        vtkNew<vtkLight> sun;
        sun->SetLightTypeToSceneLight();
        sun->PositionalOff();
        sun->SetPosition(1.5, -1.0, 2.5);
        sun->SetIntensity(0.85);
        renderer_->AddLight(sun);

        vtkNew<vtkLight> rim;
        rim->SetLightTypeToCameraLight();
        rim->SetIntensity(0.50);
        renderer_->AddLight(rim);
    } else {
        vtkNew<vtkLight> head;
        head->SetLightTypeToHeadlight();
        head->SetIntensity(0.96);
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
    updateScalarBarContrast(visual);
    configureLighting(visual);
    configureOspray(visual);
    safeRender();
}

void VtkSceneWidget::renderScene(const SceneSpec& scene, const SimulationModel& model) {
    clearSceneProps();
    clearInteractivePlaneWidgets();
    applyVisualSettings(scene.attributes);

    const SimulationDiagnostics diag = model.computeDiagnostics();
    const double ox = model.deck.origin[0];
    const double oy = model.deck.origin[1];
    const double oz = model.deck.origin[2];
    const double lx = (diag.grid[0] > 0u) ? static_cast<double>(diag.grid[0]) * diag.dx : qMax(1.0, model.deck.size[0]);
    const double ly = (diag.grid[1] > 0u) ? static_cast<double>(diag.grid[1]) * diag.dx : qMax(1.0, model.deck.size[1]);
    const double lz = (diag.grid[2] > 0u) ? static_cast<double>(diag.grid[2]) * diag.dx : qMax(1.0, model.deck.size[2]);

    double dsBounds[6] = {ox, ox + lx, oy, oy + ly, oz, oz + lz};
    if (activeDataset_) activeDataset_->GetBounds(dsBounds);
    const double diagLen = std::sqrt((dsBounds[1] - dsBounds[0]) * (dsBounds[1] - dsBounds[0]) +
                                     (dsBounds[3] - dsBounds[2]) * (dsBounds[3] - dsBounds[2]) +
                                     (dsBounds[5] - dsBounds[4]) * (dsBounds[5] - dsBounds[4]));

    vtkSmartPointer<vtkDiscretizableColorTransferFunction> primaryLut;
    QString primaryBarTitle;

    // Helper: evaluate a DerivedPartSpec into a vtkPolyData surface (or curve for StreamlinePart).
    auto evaluateDerivedPartSurface = [&](const DerivedPartSpec& part,
                                          vtkDataSet* workingDs,
                                          double tubeRadiusOverride) -> vtkSmartPointer<vtkPolyData> {
        if (!workingDs) return nullptr;
        if (part.kind == DerivedPartKind::PlaneSection) {
            vtkNew<vtkPlane> plane;
            plane->SetOrigin(part.planeOrigin[0], part.planeOrigin[1], part.planeOrigin[2]);
            plane->SetNormal(part.planeNormal[0], part.planeNormal[1], part.planeNormal[2]);
            vtkNew<vtkCutter> cutter;
            cutter->SetInputData(workingDs);
            cutter->SetCutFunction(plane);
            cutter->Update();

            if (part.interactivePlane && !isOffscreenPlatform_ && renderWindow_->GetInteractor()) {
                vtkNew<vtkImplicitPlaneRepresentation> rep;
                rep->SetPlaceFactor(1.04);
                rep->PlaceWidget(dsBounds);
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
            return detachPolyData(cutter->GetOutput());
        }
        if (part.kind == DerivedPartKind::Clip) {
            vtkNew<vtkPlane> plane;
            plane->SetOrigin(part.planeOrigin[0], part.planeOrigin[1], part.planeOrigin[2]);
            plane->SetNormal(part.planeNormal[0], part.planeNormal[1], part.planeNormal[2]);
            vtkNew<vtkClipDataSet> clip;
            clip->SetInputData(workingDs);
            clip->SetClipFunction(plane);
            if (part.clipInvert) clip->InsideOutOn();
            vtkNew<vtkDataSetSurfaceFilter> surf;
            surf->SetInputConnection(clip->GetOutputPort());
            surf->Update();
            return detachPolyData(surf->GetOutput());
        }
        if (part.kind == DerivedPartKind::BoxThreshold) {
            vtkNew<vtkBox> box;
            box->SetBounds(part.boxMin[0], part.boxMax[0],
                           part.boxMin[1], part.boxMax[1],
                           part.boxMin[2], part.boxMax[2]);
            vtkNew<vtkClipDataSet> clip;
            clip->SetInputData(workingDs);
            clip->SetClipFunction(box);
            clip->InsideOutOn();
            vtkNew<vtkDataSetSurfaceFilter> surf;
            surf->SetInputConnection(clip->GetOutputPort());
            surf->Update();
            return detachPolyData(surf->GetOutput());
        }
        if (part.kind == DerivedPartKind::Isosurface) {
            auto isoDs = workingDatasetForField(part.isoField);
            if (!isoDs) isoDs = workingDs;
            bool isoCell = false;
            vtkDataArray* isoArr = findArray(isoDs, part.isoField, isoCell);
            if (!isoArr) return nullptr;

            QByteArray contourArrName;
            auto prepDs = prepareContourDataset(isoDs, isoArr, isoCell, part.isoComponent, contourArrName);
            if (!prepDs) return nullptr;

            vtkNew<vtkContourFilter> contour;
            contour->SetInputData(prepDs);
            contour->SetInputArrayToProcess(0, 0, 0,
                isoCell ? vtkDataObject::FIELD_ASSOCIATION_CELLS : vtkDataObject::FIELD_ASSOCIATION_POINTS,
                contourArrName.constData());
            if (part.isoValues.isEmpty() || part.autoP90Iso) {
                contour->SetValue(0, computeArrayQuantile(isoArr, part.isoComponent, 0.90));
            } else {
                for (int k = 0; k < part.isoValues.size(); ++k) {
                    contour->SetValue(k, part.isoValues[k]);
                }
            }
            contour->Update();
            return detachPolyData(contour->GetOutput());
        }
        if (part.kind == DerivedPartKind::StreamlinePart) {
            auto stDs = workingDatasetForField(part.vectorField);
            if (!stDs) stDs = workingDs;
            bool vecCell = false;
            vtkDataArray* vec = findVectorArray(stDs, part.vectorField, vecCell);
            if (!vec) return nullptr;

            vtkNew<vtkLineSource> rake;
            rake->SetPoint1(part.seedStart[0], part.seedStart[1], part.seedStart[2]);
            rake->SetPoint2(part.seedEnd[0], part.seedEnd[1], part.seedEnd[2]);
            rake->SetResolution(qBound(2, part.seedCount, 200));

            vtkNew<vtkStreamTracer> tracer;
            tracer->SetInputData(stDs);
            tracer->SetSourceConnection(rake->GetOutputPort());
            tracer->SetInputArrayToProcess(0, 0, 0,
                vecCell ? vtkDataObject::FIELD_ASSOCIATION_CELLS : vtkDataObject::FIELD_ASSOCIATION_POINTS,
                vec->GetName());
            if (part.integrationDirection == 1) tracer->SetIntegrationDirectionToForward();
            else if (part.integrationDirection == 2) tracer->SetIntegrationDirectionToBackward();
            else tracer->SetIntegrationDirectionToBoth();
            tracer->SetIntegratorTypeToRungeKutta45();
            tracer->SetMaximumPropagation(part.maxPropagation > 0.0 ? part.maxPropagation : qMax(1.0, diagLen * 1.5));
            tracer->SetMaximumNumberOfSteps(1200);
            tracer->Update();

            vtkNew<vtkTubeFilter> tube;
            tube->SetInputConnection(tracer->GetOutputPort());
            tube->SetRadius(tubeRadiusOverride > 0.0 ? tubeRadiusOverride : qMax(1.0e-4, diagLen * 0.004));
            tube->SetNumberOfSides(8);
            tube->Update();
            return detachPolyData(tube->GetOutput());
        }
        return nullptr;
    };

    // Helper: evaluate a DerivedPartSpec as a general vtkDataSet (for Vector glyph sampling).
    auto evaluateDerivedPartDataSet = [&](const DerivedPartSpec& part,
                                          vtkDataSet* workingDs) -> vtkSmartPointer<vtkDataSet> {
        if (!workingDs) return nullptr;
        if (part.kind == DerivedPartKind::Clip) {
            vtkNew<vtkPlane> plane;
            plane->SetOrigin(part.planeOrigin[0], part.planeOrigin[1], part.planeOrigin[2]);
            plane->SetNormal(part.planeNormal[0], part.planeNormal[1], part.planeNormal[2]);
            vtkNew<vtkClipDataSet> clip;
            clip->SetInputData(workingDs);
            clip->SetClipFunction(plane);
            if (part.clipInvert) clip->InsideOutOn();
            clip->Update();
            return detachDataSet(clip->GetOutput());
        }
        if (part.kind == DerivedPartKind::BoxThreshold) {
            vtkNew<vtkBox> box;
            box->SetBounds(part.boxMin[0], part.boxMax[0],
                           part.boxMin[1], part.boxMax[1],
                           part.boxMin[2], part.boxMax[2]);
            vtkNew<vtkClipDataSet> clip;
            clip->SetInputData(workingDs);
            clip->SetClipFunction(box);
            clip->InsideOutOn();
            clip->Update();
            return detachDataSet(clip->GetOutput());
        }
        return evaluateDerivedPartSurface(part, workingDs, 0.0);
    };

    // Helper: probe a polydata surface against a field dataset.
    auto probeSurfaceWithField = [&](vtkPolyData* surface, vtkDataSet* workingDs) -> vtkSmartPointer<vtkPolyData> {
        if (!surface || !workingDs || surface->GetNumberOfPoints() == 0) return nullptr;
        vtkNew<vtkProbeFilter> probe;
        probe->SetInputData(surface);
        probe->SetSourceData(workingDs);
        probe->Update();
        return detachPolyData(vtkPolyData::SafeDownCast(probe->GetOutput()));
    };

    auto addNestingPlanes = [&]() {
        if (!model.deck.nesting_enabled) return;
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
            actor->GetProperty()->SetColor(0.0, 0.64, 0.78);
            actor->GetProperty()->SetOpacity(0.16);
            actor->GetProperty()->EdgeVisibilityOn();
            actor->GetProperty()->SetEdgeColor(0.0, 0.56, 0.72);
            renderer_->AddActor(actor);
            sceneProps_.append(actor);
        }
    };

    for (const DisplayerSpec& d : scene.displayers) {
        if (!d.visible) continue;

        // -----------------------------------------------------------------
        // 1. OUTLINE DISPLAYER
        // -----------------------------------------------------------------
        if (d.kind == DisplayerKind::Outline) {
            const bool wantBox = d.partRefs.isEmpty() || d.partRefs.contains(QStringLiteral("domain_outline"));
            if (wantBox) {
                vtkNew<vtkOutlineSource> outline;
                outline->SetBounds(ox, ox + lx, oy, oy + ly, oz, oz + lz);
                outline->Update();
                vtkNew<vtkPolyDataMapper> mapper;
                mapper->SetInputData(detachPolyData(outline->GetOutput()));
                auto actor = vtkSmartPointer<vtkActor>::New();
                actor->SetMapper(mapper);
                if (d.solidColorMode) {
                    actor->GetProperty()->SetColor(d.solidColor.redF(), d.solidColor.greenF(), d.solidColor.blueF());
                } else {
                    actor->GetProperty()->SetColor(0.14, 0.36, 0.48);
                }
                actor->GetProperty()->SetLineWidth(1.5f);
                actor->GetProperty()->SetOpacity(qBound(0.05, d.opacity, 1.0));
                renderer_->AddActor(actor);
                sceneProps_.append(actor);
            }
            if (d.partRefs.contains(QStringLiteral("nesting")) || d.showNestingPlanes) {
                addNestingPlanes();
            }
            continue;
        }

        // -----------------------------------------------------------------
        // 2. GEOMETRY DISPLAYER
        // -----------------------------------------------------------------
        if (d.kind == DisplayerKind::Geometry) {
            const bool wantAllBounds = d.partRefs.contains(QStringLiteral("boundaries"));
            const double faceOpacity = activeDataset_ ? qMin(0.06, d.opacity * 0.08) : qMin(0.15, d.opacity * 0.18);

            for (int f = 0; f < 6; ++f) {
                const QString faceRef = QStringLiteral("boundary:%1").arg(
                    f == 0 ? QStringLiteral("west") :
                    f == 1 ? QStringLiteral("east") :
                    f == 2 ? QStringLiteral("south") :
                    f == 3 ? QStringLiteral("north") :
                    f == 4 ? QStringLiteral("bottom") : QStringLiteral("top"));
                const bool explicitFace = d.partRefs.contains(faceRef);
                if (!wantAllBounds && !explicitFace) continue;
                const auto btype = model.deck.faces[f].type;
                if (!explicitFace && btype == coollbm::generic::BoundaryType::Periodic) continue;

                auto pd = buildBoundaryFacePolyData(model, diag, f, 1);
                vtkNew<vtkPolyDataMapper> mapper;
                mapper->SetInputData(pd);
                auto actor = vtkSmartPointer<vtkActor>::New();
                actor->SetMapper(mapper);
                if (d.colorByBoundaryType && !d.solidColorMode) {
                    const auto rgb = boundaryFaceColor(btype);
                    actor->GetProperty()->SetColor(rgb[0], rgb[1], rgb[2]);
                } else {
                    actor->GetProperty()->SetColor(d.solidColor.redF(), d.solidColor.greenF(), d.solidColor.blueF());
                }
                actor->GetProperty()->SetOpacity(explicitFace ? qBound(0.08, d.opacity * 0.45, 0.9) : faceOpacity);
                renderer_->AddActor(actor);
                sceneProps_.append(actor);
            }

            if (d.partRefs.contains(QStringLiteral("geometries"))) {
                for (const auto& g : model.deck.geometries) {
                    auto poly = buildGeometryPolyData(g, model.deck.base_dir);
                    if (!poly) continue;
                    vtkNew<vtkPolyDataMapper> mapper;
                    mapper->SetInputData(poly);
                    auto actor = vtkSmartPointer<vtkActor>::New();
                    actor->SetMapper(mapper);
                    applySurfaceRepresentation(actor, d, scene.attributes);
                    if (!d.solidColorMode) {
                        if (g.surface_ibm) {
                            actor->GetProperty()->SetColor(0.12, 0.50, 0.62);
                            actor->GetProperty()->SetMetallic(0.22);
                            actor->GetProperty()->SetRoughness(0.36);
                        } else if (g.flag == coollbm::generic::GeometryFlag::Equilibrium) {
                            actor->GetProperty()->SetColor(0.24, 0.64, 0.42);
                            actor->GetProperty()->SetOpacity(qMin(0.60, d.opacity));
                        } else {
                            actor->GetProperty()->SetColor(0.56, 0.61, 0.66);
                        }
                    }
                    renderer_->AddActor(actor);
                    sceneProps_.append(actor);
                }
            }

            if (d.partRefs.contains(QStringLiteral("nesting")) && d.showNestingPlanes) {
                addNestingPlanes();
            }

            if (d.partRefs.contains(QStringLiteral("probes")) && d.showProbes) {
                const double markerR = qMax(diag.dx * 1.1, std::min({lx, ly, lz}) * 0.014);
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
                        actor->GetProperty()->SetColor(0.84, 0.18, 0.22);
                        renderer_->AddActor(actor);
                        sceneProps_.append(actor);
                    } else {
                        vtkNew<vtkLineSource> line;
                        line->SetPoint1(pr.start[0], pr.start[1], pr.start[2]);
                        line->SetPoint2(pr.end[0], pr.end[1], pr.end[2]);
                        vtkNew<vtkTubeFilter> tube;
                        tube->SetInputConnection(line->GetOutputPort());
                        tube->SetRadius(markerR * 0.42);
                        tube->SetNumberOfSides(10);
                        tube->Update();
                        vtkNew<vtkPolyDataMapper> mapper;
                        mapper->SetInputData(detachPolyData(tube->GetOutput()));
                        auto actor = vtkSmartPointer<vtkActor>::New();
                        actor->SetMapper(mapper);
                        actor->GetProperty()->SetColor(0.88, 0.62, 0.12);
                        renderer_->AddActor(actor);
                        sceneProps_.append(actor);
                    }
                }
            }

            // Geometry displayer can also render any bound Derived Parts in solid/wireframe mode.
            for (const QString& ref : d.partRefs) {
                if (!ref.startsWith(QStringLiteral("derived:"))) continue;
                const auto* part = model.findDerivedPart(ref.mid(8));
                if (!part) continue;
                if (activeDataset_) {
                    auto poly = evaluateDerivedPartSurface(*part, activeDataset_, d.tubeRadius);
                    if (poly && poly->GetNumberOfPoints() > 0) {
                        vtkNew<vtkPolyDataMapper> mapper;
                        mapper->SetInputData(poly);
                        mapper->ScalarVisibilityOff();
                        auto actor = vtkSmartPointer<vtkActor>::New();
                        actor->SetMapper(mapper);
                        applySurfaceRepresentation(actor, d, scene.attributes);
                        actor->GetProperty()->SetColor(d.solidColor.redF(), d.solidColor.greenF(), d.solidColor.blueF());
                        renderer_->AddActor(actor);
                        sceneProps_.append(actor);
                    }
                }
            }
            continue;
        }

        // -----------------------------------------------------------------
        // 3. PARTICLE DISPLAYER
        // -----------------------------------------------------------------
        if (d.kind == DisplayerKind::Particle) {
            vtkDataSet* pds = activeParticles_ ? activeParticles_.Get() : activeDataset_.Get();
            if (!pds) continue;
            bool isCell = false;
            vtkDataArray* arr = findArray(pds, d.fieldFunction, isCell);
            vtkNew<vtkDataSetMapper> mapper;
            mapper->SetInputData(pds);
            configureDisplayerColoring(mapper, arr, isCell, d, primaryLut, primaryBarTitle);
            auto actor = vtkSmartPointer<vtkActor>::New();
            actor->SetMapper(mapper);
            actor->GetProperty()->SetPointSize(static_cast<float>(qBound(1.0, d.particlePointSize, 24.0)));
            actor->GetProperty()->SetRenderPointsAsSpheres(true);
            actor->GetProperty()->SetOpacity(qBound(0.05, d.opacity, 1.0));
            if (d.solidColorMode) {
                actor->GetProperty()->SetColor(d.solidColor.redF(), d.solidColor.greenF(), d.solidColor.blueF());
            }
            renderer_->AddActor(actor);
            sceneProps_.append(actor);
            continue;
        }

        // All remaining displayers require a loaded volumetric/surface field dataset.
        if (!activeDataset_) continue;
        auto workingDs = workingDatasetForField(d.fieldFunction);
        if (!workingDs) workingDs = activeDataset_;

        // -----------------------------------------------------------------
        // 4. SCALAR DISPLAYER
        // -----------------------------------------------------------------
        if (d.kind == DisplayerKind::Scalar) {
            bool isCell = false;
            vtkDataArray* arr = findArray(workingDs, d.fieldFunction, isCell);

            const QStringList refs = d.partRefs.isEmpty() ? QStringList{QStringLiteral("domain_surface")} : d.partRefs;
            for (const QString& ref : refs) {
                vtkSmartPointer<vtkPolyData> poly;
                bool polyIsCell = isCell;

                bool isFlatSection = false;
                if (ref == QStringLiteral("domain_surface")) {
                    vtkNew<vtkDataSetSurfaceFilter> surf;
                    surf->SetInputData(workingDs);
                    surf->Update();
                    poly = detachPolyData(surf->GetOutput());
                } else if (ref == QStringLiteral("geometries")) {
                    auto geomPoly = buildAllGeometriesPolyData(model);
                    poly = probeSurfaceWithField(geomPoly, workingDs);
                    polyIsCell = false;
                } else if (const int fIdx = boundaryIndexFromRef(ref); fIdx >= 0) {
                    auto facePoly = buildBoundaryFacePolyData(model, diag, fIdx, 32);
                    poly = probeSurfaceWithField(facePoly, workingDs);
                    polyIsCell = false;
                    isFlatSection = true;
                } else if (ref.startsWith(QStringLiteral("derived:"))) {
                    const auto* part = model.findDerivedPart(ref.mid(8));
                    if (!part) continue;
                    poly = evaluateDerivedPartSurface(*part, workingDs, d.tubeRadius);
                    if (part->kind == DerivedPartKind::PlaneSection) {
                        isFlatSection = true;
                    }
                    if (part->kind == DerivedPartKind::Isosurface || part->kind == DerivedPartKind::StreamlinePart) {
                        polyIsCell = false;
                    }
                }

                if (!poly || poly->GetNumberOfPoints() == 0) continue;
                bool polyArrCell = polyIsCell;
                vtkDataArray* polyArr = findArray(poly, d.fieldFunction, polyArrCell);
                if (!polyArr) polyArr = arr;

                vtkNew<vtkPolyDataMapper> mapper;
                mapper->SetInputData(poly);
                configureDisplayerColoring(mapper, polyArr, polyArrCell, d, primaryLut, primaryBarTitle);
                auto actor = vtkSmartPointer<vtkActor>::New();
                actor->SetMapper(mapper);
                applySurfaceRepresentation(actor, d, scene.attributes);
                if (isFlatSection && !d.solidColorMode) {
                    // True unshaded colormap accuracy on flat plane sections (matches STAR-CCM+ & scalar bar 1:1)
                    actor->GetProperty()->LightingOff();
                }
                renderer_->AddActor(actor);
                sceneProps_.append(actor);
            }
            continue;
        }

        // -----------------------------------------------------------------
        // 5. VECTOR DISPLAYER
        // -----------------------------------------------------------------
        if (d.kind == DisplayerKind::Vector) {
            bool vecCell = false;
            vtkDataArray* vec = findVectorArray(workingDs, d.fieldFunction, vecCell);
            if (!vec) continue;

            const QStringList refs = d.partRefs.isEmpty() ? QStringList{QStringLiteral("domain_surface")} : d.partRefs;
            for (const QString& ref : refs) {
                vtkSmartPointer<vtkDataSet> sourceDs;
                if (ref == QStringLiteral("domain_surface")) {
                    sourceDs = workingDs;
                } else if (ref.startsWith(QStringLiteral("derived:"))) {
                    const auto* part = model.findDerivedPart(ref.mid(8));
                    if (!part) continue;
                    sourceDs = evaluateDerivedPartDataSet(*part, workingDs);
                } else if (ref == QStringLiteral("geometries")) {
                    sourceDs = probeSurfaceWithField(buildAllGeometriesPolyData(model), workingDs);
                } else if (const int fIdx = boundaryIndexFromRef(ref); fIdx >= 0) {
                    sourceDs = probeSurfaceWithField(buildBoundaryFacePolyData(model, diag, fIdx, 20), workingDs);
                }
                if (!sourceDs || sourceDs->GetNumberOfPoints() == 0) continue;

                bool srcVecCell = false;
                vtkDataArray* srcVec = findVectorArray(sourceDs, d.fieldFunction, srcVecCell);
                if (!srcVec) continue;

                vtkNew<vtkMaskPoints> mask;
                mask->SetInputData(sourceDs);
                mask->SetOnRatio(qBound(1, d.glyphStride, 500));
                mask->RandomModeOn();
                mask->SetMaximumNumberOfPoints(4500);
                mask->GenerateVerticesOn();

                vtkNew<vtkArrowSource> arrow;
                arrow->SetTipResolution(10);
                arrow->SetShaftResolution(10);

                double vecRange[2] = {0.0, 1.0};
                computeArrayRange(srcVec, -1, vecRange);
                const double vecRefMag = qMax(1.0e-6, vecRange[1]);

                vtkNew<vtkGlyph3D> glyph;
                glyph->SetInputConnection(mask->GetOutputPort());
                glyph->SetSourceConnection(arrow->GetOutputPort());
                glyph->SetInputArrayToProcess(1, 0, 0,
                    srcVecCell ? vtkDataObject::FIELD_ASSOCIATION_CELLS : vtkDataObject::FIELD_ASSOCIATION_POINTS,
                    srcVec->GetName());
                glyph->SetVectorModeToUseVector();
                glyph->SetScaleModeToScaleByVector();
                glyph->SetScaleFactor(qMax(1.0e-5, d.glyphScale * diagLen * 0.032 / vecRefMag));
                glyph->OrientOn();
                glyph->Update();

                auto glyphPoly = detachPolyData(glyph->GetOutput());
                if (!glyphPoly || glyphPoly->GetNumberOfPoints() == 0) continue;
                bool gArrCell = false;
                vtkDataArray* gArr = findArray(glyphPoly, d.fieldFunction, gArrCell);
                if (!gArr) gArr = srcVec;

                vtkNew<vtkPolyDataMapper> mapper;
                mapper->SetInputData(glyphPoly);
                configureDisplayerColoring(mapper, gArr, false, d, primaryLut, primaryBarTitle);
                auto actor = vtkSmartPointer<vtkActor>::New();
                actor->SetMapper(mapper);
                applySurfaceRepresentation(actor, d, scene.attributes);
                renderer_->AddActor(actor);
                sceneProps_.append(actor);
            }
            continue;
        }

        // -----------------------------------------------------------------
        // 6. STREAMLINE DISPLAYER
        // -----------------------------------------------------------------
        if (d.kind == DisplayerKind::Streamline) {
            bool foundExplicitStreamPart = false;
            for (const QString& ref : d.partRefs) {
                if (!ref.startsWith(QStringLiteral("derived:"))) continue;
                const auto* part = model.findDerivedPart(ref.mid(8));
                if (!part || part->kind != DerivedPartKind::StreamlinePart) continue;
                foundExplicitStreamPart = true;

                auto tubePoly = evaluateDerivedPartSurface(*part, workingDs, d.tubeRadius);
                if (!tubePoly || tubePoly->GetNumberOfPoints() == 0) continue;
                bool tCell = false;
                vtkDataArray* colorArr = findArray(tubePoly, d.fieldFunction, tCell);
                vtkNew<vtkPolyDataMapper> mapper;
                mapper->SetInputData(tubePoly);
                configureDisplayerColoring(mapper, colorArr, false, d, primaryLut, primaryBarTitle);
                auto actor = vtkSmartPointer<vtkActor>::New();
                actor->SetMapper(mapper);
                applySurfaceRepresentation(actor, d, scene.attributes);
                renderer_->AddActor(actor);
                sceneProps_.append(actor);
            }

            if (!foundExplicitStreamPart && (d.partRefs.isEmpty() || d.partRefs.contains(QStringLiteral("domain_surface")))) {
                DerivedPartSpec autoRake;
                autoRake.kind = DerivedPartKind::StreamlinePart;
                autoRake.vectorField = QStringLiteral("velocity");
                autoRake.seedStart = {ox + 0.15 * lx, oy + 0.15 * ly, oz + 0.50 * lz};
                autoRake.seedEnd = {ox + 0.15 * lx, oy + 0.85 * ly, oz + 0.50 * lz};
                autoRake.seedCount = 24;
                auto tubePoly = evaluateDerivedPartSurface(autoRake, workingDs, d.tubeRadius);
                if (tubePoly && tubePoly->GetNumberOfPoints() > 0) {
                    bool tCell = false;
                    vtkDataArray* colorArr = findArray(tubePoly, d.fieldFunction, tCell);
                    vtkNew<vtkPolyDataMapper> mapper;
                    mapper->SetInputData(tubePoly);
                    configureDisplayerColoring(mapper, colorArr, false, d, primaryLut, primaryBarTitle);
                    auto actor = vtkSmartPointer<vtkActor>::New();
                    actor->SetMapper(mapper);
                    applySurfaceRepresentation(actor, d, scene.attributes);
                    renderer_->AddActor(actor);
                    sceneProps_.append(actor);
                }
            }
            continue;
        }

        // -----------------------------------------------------------------
        // 7. SURFACE LIC DISPLAYER
        // -----------------------------------------------------------------
        if (d.kind == DisplayerKind::SurfaceLic) {
            const QStringList refs = d.partRefs.isEmpty() ? QStringList{QStringLiteral("domain_surface")} : d.partRefs;
            for (const QString& ref : refs) {
                vtkSmartPointer<vtkPolyData> licPoly;
                if (ref == QStringLiteral("domain_surface")) {
                    vtkNew<vtkDataSetSurfaceFilter> surf;
                    surf->SetInputData(workingDs);
                    surf->Update();
                    licPoly = detachPolyData(surf->GetOutput());
                } else if (ref == QStringLiteral("geometries")) {
                    licPoly = probeSurfaceWithField(buildAllGeometriesPolyData(model), workingDs);
                } else if (const int fIdx = boundaryIndexFromRef(ref); fIdx >= 0) {
                    licPoly = probeSurfaceWithField(buildBoundaryFacePolyData(model, diag, fIdx, 48), workingDs);
                } else if (ref.startsWith(QStringLiteral("derived:"))) {
                    const auto* part = model.findDerivedPart(ref.mid(8));
                    if (!part) continue;
                    licPoly = evaluateDerivedPartSurface(*part, workingDs, d.tubeRadius);
                }
                if (!licPoly || licPoly->GetNumberOfPoints() == 0) continue;

                bool vecCell = false;
                vtkDataArray* vec = findVectorArray(licPoly, d.fieldFunction, vecCell);
                auto actor = vtkSmartPointer<vtkActor>::New();
                if (vec && !isOffscreenPlatform_) {
                    vtkNew<vtkSurfaceLICMapper> licMapper;
                    licMapper->SetInputData(licPoly);
                    licMapper->SetInputArrayToProcess(0, 0, 0,
                        vecCell ? vtkDataObject::FIELD_ASSOCIATION_CELLS : vtkDataObject::FIELD_ASSOCIATION_POINTS,
                        vec->GetName());
                    if (auto* lic = licMapper->GetLICInterface()) {
                        lic->SetEnable(1);
                        lic->SetNumberOfSteps(qBound(5, d.licSteps, 80));
                        lic->SetStepSize(qBound(0.1, d.licStepSize, 5.0));
                        lic->SetColorMode(vtkSurfaceLICInterface::COLOR_MODE_BLEND);
                        lic->SetLICIntensity(0.72);
                    }
                    configureDisplayerColoring(licMapper, vec, vecCell, d, primaryLut, primaryBarTitle);
                    actor->SetMapper(licMapper);
                } else {
                    bool arrCell = false;
                    vtkDataArray* arr = findArray(licPoly, d.fieldFunction, arrCell);
                    vtkNew<vtkPolyDataMapper> fallbackMapper;
                    fallbackMapper->SetInputData(licPoly);
                    configureDisplayerColoring(fallbackMapper, arr, arrCell, d, primaryLut, primaryBarTitle);
                    actor->SetMapper(fallbackMapper);
                }
                applySurfaceRepresentation(actor, d, scene.attributes);
                renderer_->AddActor(actor);
                sceneProps_.append(actor);
            }
            continue;
        }

        // -----------------------------------------------------------------
        // 8. VOLUME DISPLAYER
        // -----------------------------------------------------------------
        if (d.kind == DisplayerKind::Volume) {
            bool isCell = false;
            vtkDataArray* arr = findArray(workingDs, d.fieldFunction, isCell);
            if (!arr) continue;
            vtkSmartPointer<vtkImageData> img = vtkImageData::SafeDownCast(workingDs);
            if (!img) {
                vtkNew<vtkResampleToImage> resample;
                resample->SetInputDataObject(workingDs);
                resample->SetSamplingDimensions(64, 64, 64);
                resample->Update();
                auto detached = vtkSmartPointer<vtkImageData>::New();
                detached->ShallowCopy(resample->GetOutput());
                img = detached;
            }
            if (!img) continue;
            double r[2] = {d.rangeMin, d.rangeMax};
            if (d.autoRange) computeArrayRange(arr, d.component, r);
            auto lut = ColorMapCatalog::instance().buildLut(d.colorMap, r[0], r[1], d.invertColorMap);

            vtkNew<vtkPiecewiseFunction> opacityFn;
            opacityFn->AddPoint(r[0], 0.0);
            opacityFn->AddPoint(r[0] + 0.25 * (r[1] - r[0]), 0.05 * d.volumeOpacityScale);
            opacityFn->AddPoint(r[1], qBound(0.05, d.volumeOpacityScale, 1.0));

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
            sceneProps_.append(volume);

            if (d.showColorBar && !primaryLut) {
                primaryLut = lut;
                primaryBarTitle = QString::fromUtf8(arr->GetName());
            }
        }
    }

    if (primaryLut) {
        scalarBar_->SetLookupTable(primaryLut);
        scalarBar_->SetTitle(primaryBarTitle.toUtf8().constData());
        scalarBar_->VisibilityOn();
    } else {
        scalarBar_->VisibilityOff();
    }

    if (!cameraInitialized_) {
        if (scene.hasSavedView) {
            applyCameraPreset(scene.currentView);
        } else {
            setStandardView(QStringLiteral("Iso"));
        }
        cameraInitialized_ = true;
    } else {
        safeRender();
    }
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
        if (auto* ds = r->GetOutput()) return detachDataSet(ds);
    } else if (ext == QStringLiteral("vtkhdf")) {
        vtkNew<vtkHDFReader> r;
        r->SetFileName(pathUtf8.constData());
        r->Update();
        if (auto ds = extractFirstDataSet(r->GetOutputDataObject(0))) return ds;
    } else if (ext == QStringLiteral("vti")) {
        vtkNew<vtkXMLImageDataReader> r;
        r->SetFileName(pathUtf8.constData());
        r->Update();
        return detachDataSet(r->GetOutput());
    } else if (ext == QStringLiteral("vtu")) {
        vtkNew<vtkXMLUnstructuredGridReader> r;
        r->SetFileName(pathUtf8.constData());
        r->Update();
        return detachDataSet(r->GetOutput());
    } else if (ext == QStringLiteral("vtp")) {
        vtkNew<vtkXMLPolyDataReader> r;
        r->SetFileName(pathUtf8.constData());
        r->Update();
        return detachDataSet(r->GetOutput());
    } else if (ext == QStringLiteral("vts")) {
        vtkNew<vtkXMLStructuredGridReader> r;
        r->SetFileName(pathUtf8.constData());
        r->Update();
        return detachDataSet(r->GetOutput());
    } else if (ext == QStringLiteral("vtr")) {
        vtkNew<vtkXMLRectilinearGridReader> r;
        r->SetFileName(pathUtf8.constData());
        r->Update();
        return detachDataSet(r->GetOutput());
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
        augmentedDataset_ = nullptr;
        activeFieldPath_ = filePath;
        cacheLru_.removeAll(filePath);
        cacheLru_.append(filePath);
        extractFieldMetadata(activeDataset_);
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
        augmentedDataset_ = nullptr;
        activeFieldPath_ = filePath;
        extractFieldMetadata(activeDataset_);
        return true;
    }
    auto ds = readDatasetOnWorker(filePath, error);
    if (!ds) return false;
    activeDataset_ = ds;
    augmentedDataset_ = nullptr;
    activeFieldPath_ = filePath;
    CachedDataset cd;
    cd.dataset = ds;
    cd.estimatedBytes = static_cast<qint64>(ds->GetActualMemorySize()) * 1024LL;
    datasetCache_.insert(filePath, cd);
    cacheLru_.removeAll(filePath);
    cacheLru_.append(filePath);
    trimCache();
    extractFieldMetadata(activeDataset_);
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

void VtkSceneWidget::setSharedDatasets(vtkSmartPointer<vtkDataSet> fieldDs,
                                       const QString& fieldPath,
                                       vtkSmartPointer<vtkDataSet> particleDs,
                                       const QString& particlePath) {
    if (activeDataset_.Get() != fieldDs.Get()) {
        activeDataset_ = fieldDs;
        augmentedDataset_ = nullptr;
    }
    activeFieldPath_ = fieldPath;
    activeParticles_ = particleDs;
    activeParticlePath_ = particlePath;
    extractFieldMetadata(activeDataset_);
}

void VtkSceneWidget::clearLoadedResults() {
    fieldGen_.fetch_add(1);
    particleGen_.fetch_add(1);
    activeDataset_ = nullptr;
    augmentedDataset_ = nullptr;
    activeParticles_ = nullptr;
    activeFieldPath_.clear();
    activeParticlePath_.clear();
    availableFields_.clear();
    scalarBar_->VisibilityOff();
    safeRender();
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
                                     const SceneSpec& scene,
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
        renderScene(scene, model);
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
