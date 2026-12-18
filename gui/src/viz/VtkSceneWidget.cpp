#include "VtkSceneWidget.hpp"

#include "ColorMapCatalog.hpp"
#include "FieldFunctionEngine.hpp"

#include <QCoreApplication>
#include <QCursor>
#include <QDir>
#include <QEvent>
#include <QFileInfo>
#include <QGuiApplication>
#include <QLabel>
#include <QMenu>
#include <QMouseEvent>
#include <QProcess>
#include <QResizeEvent>
#include <QVBoxLayout>
#include <QtConcurrent>

#include <QVTKOpenGLNativeWidget.h>
#include <vtkAppendPolyData.h>
#include <vtkArrowSource.h>
#include <vtkAxesActor.h>
#include <vtkBox.h>
#include <vtkBoxRepresentation.h>
#include <vtkCamera.h>
#include <vtkCaptionActor2D.h>
#include <vtkCellData.h>
#include <vtkCellPicker.h>
#include <vtkClipDataSet.h>
#include <vtkCommand.h>
#include <vtkCompositeDataIterator.h>
#include <vtkCompositeDataSet.h>
#include <vtkContourFilter.h>
#include <vtkCubeAxesActor.h>
#include <vtkCubeSource.h>
#include <vtkCutter.h>
#include <vtkCylinderSource.h>
#include <vtkDataArray.h>
#include <vtkDataSetAttributes.h>
#include <vtkDataSetMapper.h>
#include <vtkDataSetReader.h>
#include <vtkDataSetSurfaceFilter.h>
#include <vtkUnsignedCharArray.h>
#include <vtkFeatureEdges.h>
#include <vtkFloatArray.h>
#include <vtkGPUVolumeRayCastMapper.h>
#include <vtkGlyph3D.h>
#include <vtkGradientFilter.h>
#include <vtkHDFReader.h>
#include <vtkImageData.h>
#include <vtkImplicitPlaneRepresentation.h>
#include <vtkInteractorStyleTrackballCamera.h>
#include <vtkLight.h>
#include <vtkLineRepresentation.h>
#include <vtkLineSource.h>
#include <vtkCellArray.h>
#include <vtkPolyLine.h>
#include <vtkMaskPoints.h>
#include <vtkNew.h>
#include <vtkOutlineSource.h>
#include <vtkPNGWriter.h>
#include <vtkPiecewiseFunction.h>
#include <vtkPlane.h>
#include <vtkPlaneSource.h>
#include <vtkPointData.h>
#include <vtkPoints.h>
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
#include <vtkTextActor.h>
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

#include <QPointer>
#include <QSet>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <mutex>
#include <vector>

namespace coollbm::gui {

namespace {

std::mutex& globalHdfReaderMutex() {
    static std::mutex m;
    return m;
}

class PlaneInteractionCallback : public vtkCommand {
public:
    static PlaneInteractionCallback* New() { return new PlaneInteractionCallback; }

    QPointer<VtkSceneWidget> owner;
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

class BoxInteractionCallback : public vtkCommand {
public:
    static BoxInteractionCallback* New() { return new BoxInteractionCallback; }

    QPointer<VtkSceneWidget> owner;
    QString partId;
    bool isExportRoi = false;
    int nestingBoxIndex = -1;

    void Execute(vtkObject* caller, unsigned long, void*) override {
        auto* widget = vtkBoxWidget2::SafeDownCast(caller);
        if (!widget || !owner) return;
        auto* rep = vtkBoxRepresentation::SafeDownCast(widget->GetRepresentation());
        if (!rep) return;
        vtkNew<vtkPolyData> pd;
        rep->GetPolyData(pd);
        double b[6] = {0.0, 1.0, 0.0, 1.0, 0.0, 1.0};
        pd->GetBounds(b);
        if (isExportRoi) {
            emit owner->exportBoxEdited(b[0], b[1], b[2], b[3], b[4], b[5]);
        } else if (nestingBoxIndex >= 0) {
            emit owner->nestingBoxEdited(nestingBoxIndex, {b[0], b[2], b[4]}, {b[1], b[3], b[5]});
        } else {
            emit owner->derivedPartBoxEdited(partId, {b[0], b[2], b[4]}, {b[1], b[3], b[5]});
        }
    }
};

class LineInteractionCallback : public vtkCommand {
public:
    static LineInteractionCallback* New() { return new LineInteractionCallback; }

    QPointer<VtkSceneWidget> owner;
    QString partId;

    void Execute(vtkObject* caller, unsigned long, void*) override {
        auto* widget = vtkLineWidget2::SafeDownCast(caller);
        if (!widget || !owner) return;
        auto* rep = vtkLineRepresentation::SafeDownCast(widget->GetRepresentation());
        if (!rep) return;
        double p1[3] = {0.0, 0.0, 0.0};
        double p2[3] = {1.0, 0.0, 0.0};
        rep->GetPoint1WorldPosition(p1);
        rep->GetPoint2WorldPosition(p2);
        emit owner->derivedPartLineEdited(partId, {p1[0], p1[1], p1[2]}, {p2[0], p2[1], p2[2]});
    }
};

class CameraSyncCallback : public vtkCommand {
public:
    static CameraSyncCallback* New() { return new CameraSyncCallback; }

    QPointer<VtkSceneWidget> owner;

    void Execute(vtkObject*, unsigned long, void*) override {
        if (!owner) return;
        emit owner->cameraModified(owner->captureCameraPreset(QStringLiteral("Synced")));
    }
};

void applyEulerZyxTransform(vtkTransform* tr, const std::array<double, 3>& rotateDeg) {
    if (!tr) return;
    // Matches solver make_euler_zyx(deg): R = Rz(yaw) * Ry(pitch) * Rx(roll)
    if (std::fabs(rotateDeg[2]) > 1.0e-9) tr->RotateZ(rotateDeg[2]);
    if (std::fabs(rotateDeg[1]) > 1.0e-9) tr->RotateY(rotateDeg[1]);
    if (std::fabs(rotateDeg[0]) > 1.0e-9) tr->RotateX(rotateDeg[0]);
}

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

vtkDataArray* findArray(vtkDataSet* ds, const QString& preferredName, bool& isCellOut, bool allowFallback = true) {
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
    if (!allowFallback) return nullptr;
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

struct DisplayerLegendCollector {
    bool registered = false;
    QString defaultTitle;
    QString defaultComponent;
    int arrayComponents = 1;
    double range[2] = {0.0, 1.0};
    QVector<vtkSmartPointer<vtkDiscretizableColorTransferFunction>> luts;
};

void configureDisplayerColoring(vtkMapper* mapper,
                                vtkDataArray* arr,
                                bool isCellData,
                                const DisplayerSpec& d,
                                DisplayerLegendCollector& legendOut) {
    if (!mapper) return;
    if (d.solidColorMode || !arr) {
        mapper->ScalarVisibilityOff();
        return;
    }

    double r[2] = {d.rangeMin, d.rangeMax};
    if (d.autoRange) {
        computeArrayRange(arr, d.component, r);
    }
    const bool effectiveInverted = d.invertColorMap ^ d.legend.reverseLegend;
    auto lut = ColorMapCatalog::instance().buildLut(
        d.colorMap,
        r[0],
        r[1],
        effectiveInverted,
        d.legend.nanColor,
        d.legend.addRangeAnnotations,
        d.legend.belowRangeColor,
        d.legend.aboveRangeColor);
    if (d.bandedContour) {
        lut->SetDiscretize(1);
        lut->SetNumberOfValues(qBound(2, d.contourLevels, 128));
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

    legendOut.luts.append(lut);
    if (!legendOut.registered) {
        legendOut.registered = true;
        legendOut.defaultTitle = QString::fromUtf8(arr->GetName());
        legendOut.arrayComponents = arr->GetNumberOfComponents();
        legendOut.range[0] = r[0];
        legendOut.range[1] = r[1];
        if (arr->GetNumberOfComponents() > 1) {
            if (d.component < 0) legendOut.defaultComponent = QStringLiteral("Magnitude");
            else if (d.component == 0) legendOut.defaultComponent = QStringLiteral("X");
            else if (d.component == 1) legendOut.defaultComponent = QStringLiteral("Y");
            else if (d.component == 2) legendOut.defaultComponent = QStringLiteral("Z");
            else legendOut.defaultComponent = QString::number(d.component);
        } else {
            legendOut.defaultComponent.clear();
        }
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

    if (!isOffscreenPlatform_) {
        vtkWidget_ = new QVTKOpenGLNativeWidget(this);
        vtkWidget_->setRenderWindow(renderWindow_);
        vtkWidget_->setContextMenuPolicy(Qt::CustomContextMenu);
        vtkWidget_->installEventFilter(this);
        connect(vtkWidget_, &QWidget::customContextMenuRequested, this, [this](const QPoint& pt) {
            showViewportContextMenu(pt, vtkWidget_->mapToGlobal(pt));
        });
        layout->addWidget(vtkWidget_, 1);

        if (auto* interactor = renderWindow_->GetInteractor()) {
            vtkNew<vtkInteractorStyleTrackballCamera> style;
            interactor->SetInteractorStyle(style);
            vtkNew<CameraSyncCallback> camCb;
            camCb->owner = this;
            cameraObserverTag_ = interactor->AddObserver(vtkCommand::EndInteractionEvent, camCb);

            auto axes = vtkSmartPointer<vtkAxesActor>::New();
            axes->SetShaftTypeToCylinder();
            axes->SetTotalLength(0.74, 0.74, 0.74);
            axes->SetNormalizedShaftLength(0.73, 0.73, 0.73);
            axes->SetNormalizedTipLength(0.27, 0.27, 0.27);
            axes->SetNormalizedLabelPosition(1.28, 1.28, 1.28);
            axes->SetCylinderRadius(0.032);
            axes->SetConeRadius(0.15);
            auto configureAxisCaption = [](vtkCaptionActor2D* cap, const char* label) {
                if (!cap) return;
                cap->SetCaption(label);
                cap->BorderOff();
                cap->LeaderOff();
                cap->ThreeDimensionalLeaderOff();
                if (auto* ta = cap->GetTextActor()) {
                    ta->SetTextScaleModeToNone();
                }
                if (auto* tp = cap->GetCaptionTextProperty()) {
                    tp->SetFontFamilyToArial();
                    tp->SetFontSize(14);
                    tp->BoldOff();
                    tp->ItalicOff();
                    tp->ShadowOff();
                    tp->SetColor(0.12, 0.14, 0.16);
                }
            };
            configureAxisCaption(axes->GetXAxisCaptionActor2D(), "X");
            configureAxisCaption(axes->GetYAxisCaptionActor2D(), "Y");
            configureAxisCaption(axes->GetZAxisCaptionActor2D(), "Z");
            axesActorProp_ = axes;
            axesWidget_ = vtkSmartPointer<vtkOrientationMarkerWidget>::New();
            axesWidget_->SetOrientationMarker(axes);
            axesWidget_->SetInteractor(interactor);
            axesWidget_->SetViewport(0.014, 0.014, 0.165, 0.195);
            axesWidget_->EnabledOn();
            axesWidget_->InteractiveOff();
        }
    } else {
        auto* placeholder = new QLabel(QStringLiteral("3D Scene Viewport"), this);
        placeholder->setObjectName(QStringLiteral("mutedLabel"));
        placeholder->setAlignment(Qt::AlignCenter);
        layout->addWidget(placeholder, 1);
    }

    // 3D Domain Coordinate System Axes (optional; single closest triad avoids duplicate axes)
    cubeAxesActor_ = vtkSmartPointer<vtkCubeAxesActor>::New();
    cubeAxesActor_->SetCamera(renderer_->GetActiveCamera());
    cubeAxesActor_->SetFlyModeToClosestTriad();
    cubeAxesActor_->SetTickLocationToOutside();
    cubeAxesActor_->DrawXGridlinesOff();
    cubeAxesActor_->DrawYGridlinesOff();
    cubeAxesActor_->DrawZGridlinesOff();
    cubeAxesActor_->XAxisMinorTickVisibilityOff();
    cubeAxesActor_->YAxisMinorTickVisibilityOff();
    cubeAxesActor_->ZAxisMinorTickVisibilityOff();
    cubeAxesActor_->SetLabelScaling(false, 0, 0, 0);
    cubeAxesActor_->SetScreenSize(11.0);
    cubeAxesActor_->SetXLabelFormat("%.3g");
    cubeAxesActor_->SetYLabelFormat("%.3g");
    cubeAxesActor_->SetZLabelFormat("%.3g");
    cubeAxesActor_->UseBoundsOff();
    cubeAxesActor_->SetVisibility(0);
    renderer_->AddActor(cubeAxesActor_);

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
        cd.mtimeMs = res.mtimeMs;
        cd.fileSize = res.fileSize;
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
        emit statusBannerText(QStringLiteral("Loaded %1 particles")
                                  .arg(static_cast<qulonglong>(activeParticles_->GetNumberOfPoints())));
    });
}

VtkSceneWidget::~VtkSceneWidget() {
    fieldGen_.fetch_add(1);
    particleGen_.fetch_add(1);
    if (fieldWatcher_->isRunning()) fieldWatcher_->waitForFinished();
    if (particleWatcher_->isRunning()) particleWatcher_->waitForFinished();
    if (renderWindow_ && renderWindow_->GetInteractor() && cameraObserverTag_ != 0) {
        renderWindow_->GetInteractor()->RemoveObserver(cameraObserverTag_);
        cameraObserverTag_ = 0;
    }
    if (exportBoxWidget_) {
        exportBoxWidget_->RemoveAllObservers();
        exportBoxWidget_->Off();
        exportBoxWidget_ = nullptr;
    }
    if (nestingBoxWidget_) {
        nestingBoxWidget_->RemoveAllObservers();
        nestingBoxWidget_->Off();
        nestingBoxWidget_ = nullptr;
    }
    clearScalarBars();
    clearInteractivePlaneWidgets();
}

void VtkSceneWidget::applyTheme(ThemeMode mode) {
    themeMode_ = mode;
    updateScalarBarContrast(lastVisual_);
    safeRender();
}

void VtkSceneWidget::resizeEvent(QResizeEvent* event) {
    QWidget::resizeEvent(event);
    resyncScalarBarsForViewport();
}

bool VtkSceneWidget::eventFilter(QObject* watched, QEvent* event) {
    if (watched == vtkWidget_ && event != nullptr) {
        if (event->type() == QEvent::Resize || event->type() == QEvent::Show) {
            resyncScalarBarsForViewport();
        } else if (event->type() == QEvent::MouseButtonPress && pointProbeMode_) {
            auto* mouseEvent = static_cast<QMouseEvent*>(event);
            if (mouseEvent->button() == Qt::LeftButton) {
                probeAtViewportPos(mouseEvent->position());
                return true;
            }
        } else if (event->type() == QEvent::MouseButtonDblClick) {
            auto* mouseEvent = static_cast<QMouseEvent*>(event);
            if (mouseEvent->button() == Qt::LeftButton && vtkWidget_ != nullptr) {
                const QSize sz = vtkWidget_->size();
                const double nx = sz.width() > 0 ? mouseEvent->position().x() / static_cast<double>(sz.width()) : 0.0;
                const double ny = sz.height() > 0 ? 1.0 - mouseEvent->position().y() / static_cast<double>(sz.height()) : 0.0;
                for (int i = scalarBarOrder_.size() - 1; i >= 0; --i) {
                    const QString& did = scalarBarOrder_.at(i);
                    auto it = scalarBars_.find(did);
                    if (it != scalarBars_.end() && it.value() && it.value()->containsNormalizedPoint(nx, ny)) {
                        if (editDisplayerLegend(did)) {
                            return true;
                        }
                    }
                }
            }
        }
    }
    return QWidget::eventFilter(watched, event);
}

void VtkSceneWidget::setParallelProjection(bool parallel) {
    if (auto* cam = renderer_->GetActiveCamera()) {
        cam->SetParallelProjection(parallel ? 1 : 0);
        renderer_->ResetCameraClippingRange();
        safeRender();
        emit parallelProjectionChanged(parallel);
    }
}

bool VtkSceneWidget::isParallelProjection() const {
    if (auto* cam = renderer_->GetActiveCamera()) {
        return cam->GetParallelProjection() != 0;
    }
    return false;
}

void VtkSceneWidget::setOrientationAxesVisible(bool visible) {
    lastVisual_.showOrientationAxes = visible;
    if (axesWidget_) axesWidget_->SetEnabled(visible ? 1 : 0);
    safeRender();
    emit sceneDisplayOptionsChanged(sceneId_, lastVisual_.showOrientationAxes, lastVisual_.showCoordinateGrid);
}

void VtkSceneWidget::setCoordinateGridVisible(bool visible) {
    lastVisual_.showCoordinateGrid = visible;
    if (cubeAxesActor_) cubeAxesActor_->SetVisibility(visible ? 1 : 0);
    safeRender();
    emit sceneDisplayOptionsChanged(sceneId_, lastVisual_.showOrientationAxes, lastVisual_.showCoordinateGrid);
}

void VtkSceneWidget::showViewportContextMenu(const QPoint& localPos, const QPoint& globalPos) {
    QMenu menu(this);
    QString hdrLabel = sceneName_.isEmpty() ? QStringLiteral("Scene") : sceneName_;
    hdrLabel.replace(QLatin1Char('&'), QStringLiteral("&&"));
    if (auto* headerAct = menu.addAction(hdrLabel)) {
        QFont bf = menu.font();
        bf.setBold(true);
        headerAct->setFont(bf);
        headerAct->setEnabled(false);
    }
    menu.addSeparator();

    // If right-clicked directly over a colorbar (or if colorbars are present), expose Legend Properties.
    QString hitDisplayerId;
    if (vtkWidget_ != nullptr && vtkWidget_->width() > 0 && vtkWidget_->height() > 0) {
        const double nx = static_cast<double>(localPos.x()) / static_cast<double>(vtkWidget_->width());
        const double ny = 1.0 - static_cast<double>(localPos.y()) / static_cast<double>(vtkWidget_->height());
        for (int i = scalarBarOrder_.size() - 1; i >= 0; --i) {
            const QString& did = scalarBarOrder_.at(i);
            auto it = scalarBars_.find(did);
            if (it != scalarBars_.end() && it.value() && it.value()->containsNormalizedPoint(nx, ny)) {
                hitDisplayerId = did;
                break;
            }
        }
    }
    if (!hitDisplayerId.isEmpty()) {
        menu.addAction(QStringLiteral("Edit Color Legend..."), this, [this, hitDisplayerId]() {
            editDisplayerLegend(hitDisplayerId);
        });
        menu.addSeparator();
    } else if (scalarBarOrder_.size() == 1) {
        const QString onlyId = scalarBarOrder_.first();
        menu.addAction(QStringLiteral("Edit Color Legend..."), this, [this, onlyId]() {
            editDisplayerLegend(onlyId);
        });
        menu.addSeparator();
    } else if (scalarBarOrder_.size() > 1) {
        auto* legendSub = menu.addMenu(QStringLiteral("Edit Color Legend"));
        for (const QString& did : std::as_const(scalarBarOrder_)) {
            auto it = scalarBars_.find(did);
            if (it == scalarBars_.end() || !it.value()) continue;
            const QString label = it.value()->displayerName.isEmpty() ? did : it.value()->displayerName;
            legendSub->addAction(label, this, [this, did]() { editDisplayerLegend(did); });
        }
        menu.addSeparator();
    }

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
    menu.addSeparator();
    auto* actAxes = menu.addAction(QStringLiteral("Orientation Axes"));
    actAxes->setCheckable(true);
    actAxes->setChecked(lastVisual_.showOrientationAxes);
    connect(actAxes, &QAction::toggled, this, &VtkSceneWidget::setOrientationAxesVisible);

    auto* actGrid = menu.addAction(QStringLiteral("Coordinate Axes"));
    actGrid->setCheckable(true);
    actGrid->setChecked(lastVisual_.showCoordinateGrid);
    connect(actGrid, &QAction::toggled, this, &VtkSceneWidget::setCoordinateGridVisible);

    menu.addSeparator();
    auto* actProbe = menu.addAction(QStringLiteral("Point Query Probe Mode"));
    actProbe->setCheckable(true);
    actProbe->setChecked(pointProbeMode_);
    connect(actProbe, &QAction::toggled, this, &VtkSceneWidget::setPointProbeMode);
    if (hasLastProbedPoint_) {
        const auto pt = lastProbedPoint_;
        menu.addAction(QStringLiteral("Create Solver Point Probe Here (%1, %2, %3)")
                           .arg(pt[0], 0, 'g', 4)
                           .arg(pt[1], 0, 'g', 4)
                           .arg(pt[2], 0, 'g', 4),
                       this, [this, pt]() {
                           emit createSolverProbeRequested(pt[0], pt[1], pt[2]);
                       });
        menu.addAction(QStringLiteral("Clear Point Probe Marker"), this, &VtkSceneWidget::clearPointProbeMarker);
    }

    menu.addSeparator();
    menu.addAction(QStringLiteral("Save Image (PNG)..."), this, &VtkSceneWidget::screenshotRequested);
    menu.addAction(QStringLiteral("Export Flow Field..."), this, &VtkSceneWidget::exportFlowFieldRequested);
    if (!sceneId_.isEmpty()) {
        menu.addAction(QStringLiteral("Scene Attributes..."), this, [this]() {
            emit editAttributesRequested(sceneId_);
        });
    }
    menu.exec(globalPos);
}

void VtkSceneWidget::updateCoordinateGridActor(const double bounds[6], const QString& lengthUnit) {
    if (!cubeAxesActor_) return;
    cubeAxesActor_->SetBounds(bounds);
    const QString unitSuffix = lengthUnit.isEmpty() ? QString() : QStringLiteral(" [%1]").arg(lengthUnit);
    cubeAxesActor_->SetXTitle((QStringLiteral("X") + unitSuffix).toUtf8().constData());
    cubeAxesActor_->SetYTitle((QStringLiteral("Y") + unitSuffix).toUtf8().constData());
    cubeAxesActor_->SetZTitle((QStringLiteral("Z") + unitSuffix).toUtf8().constData());
    cubeAxesActor_->SetVisibility(lastVisual_.showCoordinateGrid ? 1 : 0);
}

void VtkSceneWidget::updateScalarBarContrast(const SceneVisualSettings& visual) {
    const double luma = 0.2126 * visual.backgroundBottom.redF() +
                        0.7152 * visual.backgroundBottom.greenF() +
                        0.0722 * visual.backgroundBottom.blueF();
    const bool darkBg = (luma < 0.50);
    const double c = darkBg ? 0.93 : 0.14;
    if (auto* axes = vtkAxesActor::SafeDownCast(axesActorProp_)) {
        for (auto* cap : {axes->GetXAxisCaptionActor2D(),
                          axes->GetYAxisCaptionActor2D(),
                          axes->GetZAxisCaptionActor2D()}) {
            if (cap && cap->GetCaptionTextProperty()) {
                cap->GetCaptionTextProperty()->SetColor(c, c, c);
            }
        }
    }
    if (cubeAxesActor_) {
        const double axisInk = darkBg ? 0.78 : 0.24;
        const double lineInk = darkBg ? 0.62 : 0.36;
        for (int axis = 0; axis < 3; ++axis) {
            if (auto* tp = cubeAxesActor_->GetTitleTextProperty(axis)) {
                tp->SetFontFamilyToArial();
                tp->BoldOff();
                tp->ItalicOff();
                tp->ShadowOff();
                tp->SetColor(axisInk, axisInk, axisInk);
            }
            if (auto* lp = cubeAxesActor_->GetLabelTextProperty(axis)) {
                lp->SetFontFamilyToArial();
                lp->BoldOff();
                lp->ItalicOff();
                lp->ShadowOff();
                lp->SetColor(axisInk, axisInk, axisInk);
            }
        }
        cubeAxesActor_->GetXAxesLinesProperty()->SetColor(lineInk, lineInk, lineInk);
        cubeAxesActor_->GetYAxesLinesProperty()->SetColor(lineInk, lineInk, lineInk);
        cubeAxesActor_->GetZAxesLinesProperty()->SetColor(lineInk, lineInk, lineInk);
        cubeAxesActor_->GetXAxesLinesProperty()->SetLineWidth(1.0f);
        cubeAxesActor_->GetYAxesLinesProperty()->SetLineWidth(1.0f);
        cubeAxesActor_->GetZAxesLinesProperty()->SetLineWidth(1.0f);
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

void VtkSceneWidget::clearScalarBars() {
    for (auto it = scalarBars_.begin(); it != scalarBars_.end(); ++it) {
        if (it.value()) {
            it.value()->detachFromRenderer(renderer_);
        }
    }
    scalarBars_.clear();
    scalarBarOrder_.clear();
}

QSize VtkSceneWidget::currentViewportPixelSize() const {
    if (renderWindow_ != nullptr) {
        const int* sz = renderWindow_->GetSize();
        if (sz != nullptr && sz[0] > 1 && sz[1] > 1) {
            return QSize(sz[0], sz[1]);
        }
    }
    if (vtkWidget_ != nullptr && vtkWidget_->width() > 0 && vtkWidget_->height() > 0) {
        const qreal dpr = vtkWidget_->devicePixelRatioF();
        return QSize(std::max(1, static_cast<int>(std::round(vtkWidget_->width() * dpr))),
                     std::max(1, static_cast<int>(std::round(vtkWidget_->height() * dpr))));
    }
    return QSize(800, 600);
}

void VtkSceneWidget::resyncScalarBarsForViewport() {
    if (scalarBars_.isEmpty() || !renderer_) {
        return;
    }
    const QSize sz = currentViewportPixelSize();
    for (const QString& did : std::as_const(scalarBarOrder_)) {
        auto it = scalarBars_.find(did);
        if (it != scalarBars_.end() && it.value()) {
            it.value()->applyOptions(renderer_, sz.width(), sz.height(), it.value()->options);
        }
    }
    safeRender();
}

bool VtkSceneWidget::editDisplayerLegend(const QString& displayerId) {
    auto it = scalarBars_.find(displayerId);
    if (it == scalarBars_.end() || !it.value() || it.value()->scalarBar == nullptr) {
        return false;
    }
    ScalarBarOverlayBundle* bundle = it.value().get();
    LegendOptions accepted;
    const bool ok = showLegendPropertiesDialog(
        this,
        bundle->options,
        bundle->defaultTitle,
        bundle->scalarBar->GetLookupTable(),
        [this, displayerId](const LegendOptions& previewOpts, double outAppliedPos[2]) {
            auto liveIt = scalarBars_.find(displayerId);
            if (liveIt == scalarBars_.end() || !liveIt.value()) return;
            const QSize sz = currentViewportPixelSize();
            liveIt.value()->applyOptions(renderer_, sz.width(), sz.height(), previewOpts);
            liveIt.value()->readAppliedPosition(outAppliedPos);
            safeRender();
        },
        &accepted);
    if (ok) {
        emit displayerLegendChanged(sceneId_, displayerId, accepted);
    }
    return true;
}

void VtkSceneWidget::updateDisplayerLegendSilently(const QString& displayerId, const LegendOptions& options) {
    auto it = scalarBars_.find(displayerId);
    if (it == scalarBars_.end() || !it.value()) {
        return;
    }
    const QSize sz = currentViewportPixelSize();
    it.value()->applyOptions(renderer_, sz.width(), sz.height(), options);
    safeRender();
}

bool VtkSceneWidget::computeDisplayerPercentileRange(const DisplayerSpec& displayer,
                                                     double lowPercentile,
                                                     double highPercentile,
                                                     double& outMin,
                                                     double& outMax) {
    vtkSmartPointer<vtkDataSet> ds;
    if (displayer.kind == DisplayerKind::Particle) {
        ds = activeParticles_ ? activeParticles_ : activeDataset_;
    } else {
        ds = workingDatasetForField(displayer.fieldFunction);
    }
    if (!ds) {
        return false;
    }
    bool isCell = false;
    vtkDataArray* arr = (displayer.kind == DisplayerKind::Vector || displayer.kind == DisplayerKind::SurfaceLic)
        ? findVectorArray(ds, displayer.fieldFunction, isCell)
        : findArray(ds, displayer.fieldFunction, isCell);
    if (!arr) {
        return false;
    }
    double lo = 0.0;
    double hi = 1.0;
    if (!scalarArrayPercentile(arr, displayer.component, lowPercentile, &lo, nullptr) ||
        !scalarArrayPercentile(arr, displayer.component, highPercentile, &hi, nullptr)) {
        return false;
    }
    if (!std::isfinite(lo) || !std::isfinite(hi)) {
        return false;
    }
    if (hi <= lo) {
        double fullRange[2] = {lo, hi};
        computeArrayRange(arr, displayer.component, fullRange);
        lo = fullRange[0];
        hi = fullRange[1];
    }
    outMin = lo;
    outMax = hi;
    return true;
}

void VtkSceneWidget::clearInteractivePlaneWidgets() {
    for (auto& w : planeWidgets_) {
        if (w) {
            w->RemoveAllObservers();
            w->Off();
        }
    }
    planeWidgets_.clear();
    for (auto& bw : boxWidgets_) {
        if (bw) {
            bw->RemoveAllObservers();
            bw->Off();
        }
    }
    boxWidgets_.clear();
    for (auto& lw : lineWidgets_) {
        if (lw) {
            lw->RemoveAllObservers();
            lw->Off();
        }
    }
    lineWidgets_.clear();
}

void VtkSceneWidget::safeRender() {
    if (!isOffscreenPlatform_ && vtkWidget_ && renderWindow_) {
        if (vtkWidget_->isVisible() && vtkWidget_->width() > 1 && vtkWidget_->height() > 1) {
            renderWindow_->Render();
        } else {
            vtkWidget_->update();
        }
    }
}

vtkSmartPointer<vtkDataSet> VtkSceneWidget::ensureDerivedFields(vtkDataSet* input, const QString& requestedField) {
    if (!input) return nullptr;
    coollbm::generic::CoolLBMDeck defaultDeck;
    return FieldFunctionEngine::ensureField(input, requestedField, defaultDeck);
}

vtkSmartPointer<vtkDataSet> VtkSceneWidget::workingDatasetForField(const QString& fieldName) {
    if (!activeDataset_) return nullptr;
    vtkDataSet* base = augmentedDataset_ ? augmentedDataset_.Get() : activeDataset_.Get();
    QString fnErr;
    auto updated = FieldFunctionEngine::ensureField(base, fieldName, lastDeck_, lastUserFns_, timeAverageDataset_, &fnErr);
    vtkSmartPointer<vtkDataSet> out = updated ? updated : activeDataset_;
    if (out && out->GetPointData() && !out->GetPointData()->GetArray(vtkDataSetAttributes::GhostArrayName())) {
        if (auto* flagsArr = out->GetPointData()->GetArray("flags")) {
            const vtkIdType n = out->GetNumberOfPoints();
            bool hasGas = false;
            for (vtkIdType i = 0; i < n; ++i) {
                const int fl = static_cast<int>(std::llround(flagsArr->GetComponent(i, 0)));
                if ((fl & 0x20) != 0) { hasGas = true; break; }
            }
            if (hasGas) {
                auto ghosts = vtkSmartPointer<vtkUnsignedCharArray>::New();
                ghosts->SetName(vtkDataSetAttributes::GhostArrayName());
                ghosts->SetNumberOfTuples(n);
                for (vtkIdType i = 0; i < n; ++i) {
                    const int fl = static_cast<int>(std::llround(flagsArr->GetComponent(i, 0)));
                    ghosts->SetValue(i, ((fl & 0x20) != 0)
                        ? static_cast<unsigned char>(vtkDataSetAttributes::HIDDENPOINT)
                        : static_cast<unsigned char>(0u));
                }
                out->GetPointData()->AddArray(ghosts);
            }
        }
    }
    if (out && out.Get() != activeDataset_.Get()) {
        augmentedDataset_ = out;
        return augmentedDataset_;
    }
    return out;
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

namespace {

double computeRotatingAngleDeg(const coollbm::generic::GeometrySpec& g,
                               const coollbm::generic::CoolLBMDeck* deck,
                               const std::uint64_t step,
                               std::array<double, 3>& unitAxisOut) {
    constexpr double kPi = 3.14159265358979323846;
    unitAxisOut = {0.0, 0.0, 1.0};
    double omegaStep = 0.0;
    const bool si = (deck == nullptr) || (deck->unit_mode == coollbm::generic::UnitMode::SI);
    double dt = 1.0;
    if (si && deck != nullptr) {
        if (deck->resolved_dt > 0.0) {
            dt = deck->resolved_dt;
        } else {
            double dx = deck->cell_size;
            if (!(dx > 0.0) && deck->resolution[0] > 0u && deck->size[0] > 0.0) {
                dx = deck->size[0] / static_cast<double>(deck->resolution[0]);
            }
            if (dx > 0.0 && deck->reference_velocity > 0.0 && deck->lbm_reference_velocity > 0.0) {
                dt = (deck->lbm_reference_velocity * dx) / deck->reference_velocity;
            }
        }
    }
    if (std::fabs(g.rpm) > 1.0e-12) {
        const double len = std::sqrt(g.rotation_axis[0] * g.rotation_axis[0] +
                                     g.rotation_axis[1] * g.rotation_axis[1] +
                                     g.rotation_axis[2] * g.rotation_axis[2]);
        if (len > 1.0e-12) {
            unitAxisOut = {g.rotation_axis[0] / len, g.rotation_axis[1] / len, g.rotation_axis[2] / len};
        }
        omegaStep = g.rpm * (2.0 * kPi / 60.0) * dt;
    } else {
        const double mag = std::sqrt(g.angular_velocity[0] * g.angular_velocity[0] +
                                     g.angular_velocity[1] * g.angular_velocity[1] +
                                     g.angular_velocity[2] * g.angular_velocity[2]);
        if (mag > 1.0e-12) {
            unitAxisOut = {g.angular_velocity[0] / mag, g.angular_velocity[1] / mag, g.angular_velocity[2] / mag};
        }
        omegaStep = mag * dt;
    }
    std::uint64_t rampSteps = g.ramp_steps;
    if (rampSteps == 0u && g.ramp_duration > 0.0) {
        rampSteps = static_cast<std::uint64_t>(std::llround(g.ramp_duration / std::max(dt, 1.0e-12)));
    }
    const double theta0 = g.initial_angle_deg * (kPi / 180.0);
    const double s = static_cast<double>(step);
    double theta = theta0;
    if (rampSteps == 0u || step >= rampSteps) {
        theta = theta0 + omegaStep * (s - 0.5 * static_cast<double>(rampSteps));
    } else {
        const double tr = static_cast<double>(rampSteps);
        theta = theta0 + 0.5 * omegaStep * (s - (tr / kPi) * std::sin(kPi * s / tr));
    }
    return theta * (180.0 / kPi);
}

} // namespace

void VtkSceneWidget::setCurrentSimulationStep(std::uint64_t step) {
    hasExplicitStep_ = true;
    currentStep_ = step;
}

void VtkSceneWidget::clearCurrentSimulationStep() {
    hasExplicitStep_ = false;
    currentStep_ = 0u;
}

std::uint64_t VtkSceneWidget::resolveCurrentStep() const {
    if (hasExplicitStep_) return currentStep_;
    if (activeFieldPath_.isEmpty()) return 0u;
    const QString stem = QFileInfo(activeFieldPath_).completeBaseName();
    const int us = stem.lastIndexOf(QLatin1Char('_'));
    if (us >= 0 && us + 1 < stem.size()) {
        bool ok = false;
        const qulonglong val = stem.mid(us + 1).toULongLong(&ok);
        if (ok) return static_cast<std::uint64_t>(val);
    }
    return 0u;
}

vtkSmartPointer<vtkPolyData> VtkSceneWidget::buildGeometryPolyData(const coollbm::generic::GeometrySpec& g,
                                                                   const std::filesystem::path& baseDir,
                                                                   const coollbm::generic::CoolLBMDeck* deck) {
    const bool hasRot = (std::fabs(g.rotate_deg[0]) > 1.0e-6 ||
                         std::fabs(g.rotate_deg[1]) > 1.0e-6 ||
                         std::fabs(g.rotate_deg[2]) > 1.0e-6);
    vtkSmartPointer<vtkPolyData> poly;
    if (g.kind == coollbm::generic::GeometryKind::Box) {
        vtkNew<vtkCubeSource> cube;
        double cx = g.center[0], cy = g.center[1], cz = g.center[2];
        if (g.has_min_max) {
            cx = 0.5 * (g.min_corner[0] + g.max_corner[0]);
            cy = 0.5 * (g.min_corner[1] + g.max_corner[1]);
            cz = 0.5 * (g.min_corner[2] + g.max_corner[2]);
            cube->SetXLength(qMax(1.0e-4, g.max_corner[0] - g.min_corner[0]));
            cube->SetYLength(qMax(1.0e-4, g.max_corner[1] - g.min_corner[1]));
            cube->SetZLength(qMax(1.0e-4, g.max_corner[2] - g.min_corner[2]));
        } else {
            cube->SetXLength(qMax(1.0e-4, g.size[0]));
            cube->SetYLength(qMax(1.0e-4, g.size[1]));
            cube->SetZLength(qMax(1.0e-4, g.size[2]));
        }
        cube->SetCenter(0.0, 0.0, 0.0);
        cube->Update();
        vtkNew<vtkTransform> tr;
        tr->Translate(cx, cy, cz);
        if (hasRot) applyEulerZyxTransform(tr, g.rotate_deg);
        vtkNew<vtkTransformPolyDataFilter> tf;
        tf->SetInputConnection(cube->GetOutputPort());
        tf->SetTransform(tr);
        tf->Update();
        poly = detachPolyData(tf->GetOutput());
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
        if (hasRot) applyEulerZyxTransform(tr, g.rotate_deg);
        if (g.axis == 'z' || g.axis == 'Z') tr->RotateX(90.0);
        else if (g.axis == 'x' || g.axis == 'X') tr->RotateZ(90.0);
        vtkNew<vtkTransformPolyDataFilter> tf;
        tf->SetInputConnection(cyl->GetOutputPort());
        tf->SetTransform(tr);
        tf->Update();
        poly = detachPolyData(tf->GetOutput());
    } else if (g.kind == coollbm::generic::GeometryKind::Stl && !g.file.empty()) {
        std::filesystem::path p(g.file);
        if (!p.is_absolute() && !baseDir.empty()) {
            p = baseDir / p;
        }
        auto rawStl = loadStlCached(QString::fromStdString(p.generic_string()));
        if (rawStl) {
            vtkNew<vtkTransform> tr;
            tr->Translate(g.translate[0], g.translate[1], g.translate[2]);
            if (hasRot) applyEulerZyxTransform(tr, g.rotate_deg);
            tr->Scale(g.scale, g.scale, g.scale);
            vtkNew<vtkTransformPolyDataFilter> tf;
            tf->SetInputData(rawStl);
            tf->SetTransform(tr);
            tf->Update();
            poly = detachPolyData(tf->GetOutput());
        }
    }

    if (poly && g.is_rotating() && g.moving_voxels) {
        std::array<double, 3> axis = {0.0, 0.0, 1.0};
        const double angleDeg = computeRotatingAngleDeg(g, deck, resolveCurrentStep(), axis);
        if (std::fabs(angleDeg) > 1.0e-6) {
            double b[6] = {};
            poly->GetBounds(b);
            const double px = g.has_rotation_center ? g.rotation_center[0] : 0.5 * (b[0] + b[1]);
            const double py = g.has_rotation_center ? g.rotation_center[1] : 0.5 * (b[2] + b[3]);
            const double pz = g.has_rotation_center ? g.rotation_center[2] : 0.5 * (b[4] + b[5]);
            vtkNew<vtkTransform> rtr;
            rtr->Translate(px, py, pz);
            rtr->RotateWXYZ(angleDeg, axis[0], axis[1], axis[2]);
            rtr->Translate(-px, -py, -pz);
            vtkNew<vtkTransformPolyDataFilter> rtf;
            rtf->SetInputData(poly);
            rtf->SetTransform(rtr);
            rtf->Update();
            poly = detachPolyData(rtf->GetOutput());
        }
    }
    return poly;
}

vtkSmartPointer<vtkPolyData> VtkSceneWidget::buildAllGeometriesPolyData(const SimulationModel& model) {
    if (model.deck.geometries.empty()) return nullptr;
    vtkNew<vtkAppendPolyData> append;
    int count = 0;
    for (const auto& g : model.deck.geometries) {
        auto pd = buildGeometryPolyData(g, model.deck.base_dir, &model.deck);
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
    if (cubeAxesActor_) {
        cubeAxesActor_->SetVisibility(visual.showCoordinateGrid ? 1 : 0);
    }
    updateScalarBarContrast(visual);
    configureLighting(visual);
    configureOspray(visual);
    safeRender();
}

void VtkSceneWidget::renderScene(const SceneSpec& scene, const SimulationModel& model) {
    sceneName_ = scene.name;
    const bool refParamsChanged =
        (lastDeck_.unit_mode != model.deck.unit_mode) ||
        (std::fabs(lastDeck_.density - model.deck.density) > 1.0e-12) ||
        (std::fabs(lastDeck_.reference_velocity - model.deck.reference_velocity) > 1.0e-12) ||
        (std::fabs(lastDeck_.lbm_reference_velocity - model.deck.lbm_reference_velocity) > 1.0e-12);
    if (refParamsChanged) {
        augmentedDataset_ = nullptr;
    }
    lastDeck_ = model.deck;
    if (lastUserFns_.size() != model.fieldFunctions.size()) {
        augmentedDataset_ = nullptr;
    } else {
        for (int i = 0; i < lastUserFns_.size(); ++i) {
            if (lastUserFns_[i].name != model.fieldFunctions[i].name ||
                lastUserFns_[i].expression != model.fieldFunctions[i].expression) {
                augmentedDataset_ = nullptr;
                break;
            }
        }
    }
    lastUserFns_ = model.fieldFunctions;
    clearSceneProps();
    clearScalarBars();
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
    const QString lenUnit = (model.deck.unit_mode == coollbm::generic::UnitMode::SI)
        ? QStringLiteral("m")
        : QStringLiteral("lu");
    updateCoordinateGridActor(dsBounds, lenUnit);
    const double diagLen = std::sqrt((dsBounds[1] - dsBounds[0]) * (dsBounds[1] - dsBounds[0]) +
                                     (dsBounds[3] - dsBounds[2]) * (dsBounds[3] - dsBounds[2]) +
                                     (dsBounds[5] - dsBounds[4]) * (dsBounds[5] - dsBounds[4]));

    const QSize viewportSize = currentViewportPixelSize();
    auto attachDisplayerScalarBar = [&](const DisplayerSpec& d, const DisplayerLegendCollector& collector) {
        if (!d.showColorBar || d.solidColorMode || !collector.registered || d.id.isEmpty()) {
            return;
        }
        auto bundle = std::make_shared<ScalarBarOverlayBundle>();
        bundle->displayerId = d.id;
        bundle->displayerName = d.name;
        bundle->defaultTitle = collector.defaultTitle;
        bundle->defaultComponentTitle = collector.defaultComponent;
        bundle->colorMapName = d.colorMap;
        bundle->scalarRange[0] = collector.range[0];
        bundle->scalarRange[1] = collector.range[1];
        bundle->baseInverted = d.invertColorMap;
        bundle->bandedContour = d.bandedContour;
        bundle->contourLevels = d.contourLevels;
        bundle->linkedTransferFunctions = collector.luts;

        const int tableSize = d.bandedContour ? qBound(2, d.contourLevels, 128) : 256;
        bundle->baseLookupTable = ColorMapCatalog::instance().buildLookupTable(
            d.colorMap, collector.range[0], collector.range[1], tableSize, d.invertColorMap);

        LegendOptions opts = d.legend;
        if (!opts.titleEdited || opts.title.trimmed().isEmpty()) {
            opts.title = collector.defaultTitle;
            opts.titleEdited = false;
            if (collector.arrayComponents <= 1 && opts.componentTitle == QStringLiteral("Magnitude")) {
                opts.componentTitle.clear();
            } else if (collector.arrayComponents > 1 && opts.componentTitle == QStringLiteral("Magnitude")) {
                opts.componentTitle = collector.defaultComponent;
            }
        }
        // Smart default stagger when 2+ displayers show colorbars at the exact default position.
        if (!scalarBarOrder_.isEmpty()
            && canonicalLegendWindowLocation(opts.windowLocation) == QStringLiteral("Any Location")
            && std::abs(opts.position[0] - 0.890555) < 1.0e-4
            && std::abs(opts.position[1] - 0.0859649) < 1.0e-4) {
            opts.position[0] = std::max(0.04, opts.position[0] - 0.14 * static_cast<double>(scalarBarOrder_.size()));
        }
        bundle->options = opts;

        const bool enableInteractive = !isOffscreenPlatform_ && renderWindow_ != nullptr && renderWindow_->GetInteractor() != nullptr;
        bundle->attachToRenderer(
            renderer_,
            renderWindow_ ? renderWindow_->GetInteractor() : nullptr,
            enableInteractive,
            viewportSize.width(),
            viewportSize.height(),
            [this](const QString& did, const LegendOptions& updated, bool finished) {
                safeRender();
                if (finished) {
                    emit displayerLegendChanged(sceneId_, did, updated);
                }
            });

        scalarBarOrder_.append(d.id);
        scalarBars_.insert(d.id, std::move(bundle));
    };

    // Helper: evaluate a DerivedPartSpec into a vtkPolyData surface (or curve for StreamlinePart).
    QSet<QString> addedPlaneGizmos;
    QSet<QString> addedBoxGizmos;
    QSet<QString> addedLineGizmos;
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

            if (part.interactivePlane && !isOffscreenPlatform_ && renderWindow_->GetInteractor() &&
                !addedPlaneGizmos.contains(part.id)) {
                addedPlaneGizmos.insert(part.id);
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

            if (part.interactiveBox && !isOffscreenPlatform_ && renderWindow_->GetInteractor() &&
                !addedBoxGizmos.contains(part.id)) {
                addedBoxGizmos.insert(part.id);
                vtkNew<vtkBoxRepresentation> rep;
                double b[6] = {part.boxMin[0], part.boxMax[0],
                               part.boxMin[1], part.boxMax[1],
                               part.boxMin[2], part.boxMax[2]};
                rep->SetPlaceFactor(1.0);
                rep->PlaceWidget(b);
                auto bw = vtkSmartPointer<vtkBoxWidget2>::New();
                bw->SetInteractor(renderWindow_->GetInteractor());
                bw->SetRepresentation(rep);
                bw->RotationEnabledOff();
                vtkNew<BoxInteractionCallback> cb;
                cb->owner = this;
                cb->partId = part.id;
                bw->AddObserver(vtkCommand::EndInteractionEvent, cb);
                bw->On();
                boxWidgets_.append(bw);
            }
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

            if (part.interactiveLine && !isOffscreenPlatform_ && renderWindow_->GetInteractor() &&
                !addedLineGizmos.contains(part.id)) {
                addedLineGizmos.insert(part.id);
                vtkNew<vtkLineRepresentation> rep;
                double p1[3] = {part.seedStart[0], part.seedStart[1], part.seedStart[2]};
                double p2[3] = {part.seedEnd[0], part.seedEnd[1], part.seedEnd[2]};
                rep->SetPoint1WorldPosition(p1);
                rep->SetPoint2WorldPosition(p2);
                auto lw = vtkSmartPointer<vtkLineWidget2>::New();
                lw->SetInteractor(renderWindow_->GetInteractor());
                lw->SetRepresentation(rep);
                vtkNew<LineInteractionCallback> cb;
                cb->owner = this;
                cb->partId = part.id;
                lw->AddObserver(vtkCommand::EndInteractionEvent, cb);
                lw->On();
                lineWidgets_.append(lw);
            }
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
    // When clampToSourceBounds is true (domain boundary faces), query coordinates are
    // clamped into the cell-centered image bounds while keeping the visual face flush.
    auto probeSurfaceWithField = [&](vtkPolyData* surface,
                                     vtkDataSet* workingDs,
                                     bool clampToSourceBounds = false) -> vtkSmartPointer<vtkPolyData> {
        if (!surface || !workingDs || surface->GetNumberOfPoints() == 0) return nullptr;
        if (clampToSourceBounds) {
            double srcBounds[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
            workingDs->GetBounds(srcBounds);
            auto clamped = vtkSmartPointer<vtkPolyData>::New();
            clamped->DeepCopy(surface);
            if (vtkPoints* pts = clamped->GetPoints()) {
                double p[3] = {0.0, 0.0, 0.0};
                for (vtkIdType i = 0; i < pts->GetNumberOfPoints(); ++i) {
                    pts->GetPoint(i, p);
                    for (int a = 0; a < 3; ++a) {
                        const double lo = srcBounds[2 * a];
                        const double hi = srcBounds[2 * a + 1];
                        if (hi >= lo) {
                            const double pad = (hi > lo) ? 1.0e-7 * (hi - lo) : 0.0;
                            p[a] = std::clamp(p[a], lo + pad, hi - pad);
                        }
                    }
                    pts->SetPoint(i, p);
                }
            }
            vtkNew<vtkProbeFilter> probe;
            probe->SetInputData(clamped);
            probe->SetSourceData(workingDs);
            probe->Update();
            auto out = detachPolyData(surface);
            if (auto* probed = vtkPolyData::SafeDownCast(probe->GetOutput())) {
                out->GetPointData()->ShallowCopy(probed->GetPointData());
            }
            return out;
        }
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
        static const std::array<std::array<double, 3>, 4> kBoxPalette = {{
            {0.00, 0.64, 0.78}, // L1 (2x): Teal
            {0.90, 0.54, 0.00}, // L2 (4x): Amber
            {0.54, 0.31, 0.96}, // L3 (8x): Violet
            {0.12, 0.62, 0.39}  // L4+ (16x): Emerald
        }};
        for (int bi = 0; bi < static_cast<int>(model.deck.nesting_boxes.size()); ++bi) {
            const auto& b = model.deck.nesting_boxes[static_cast<std::size_t>(bi)];
            const double x0 = std::min(b.min_corner[0], b.max_corner[0]);
            const double x1 = std::max(b.min_corner[0], b.max_corner[0]);
            const double y0 = std::min(b.min_corner[1], b.max_corner[1]);
            const double y1 = std::max(b.min_corner[1], b.max_corner[1]);
            const double z0 = std::min(b.min_corner[2], b.max_corner[2]);
            const double z1 = std::max(b.min_corner[2], b.max_corner[2]);
            if (x1 <= x0 || y1 <= y0 || z1 <= z0) continue;

            const auto& col = kBoxPalette[static_cast<std::size_t>(bi % 4)];
            const bool selected = (bi == selectedNestingBoxIndex_ || bi == activeNestingBoxIndex_);

            vtkNew<vtkOutlineSource> wire;
            wire->SetBounds(x0, x1, y0, y1, z0, z1);
            wire->Update();
            vtkNew<vtkPolyDataMapper> wireMapper;
            wireMapper->SetInputData(detachPolyData(wire->GetOutput()));
            auto wireActor = vtkSmartPointer<vtkActor>::New();
            wireActor->SetMapper(wireMapper);
            wireActor->GetProperty()->SetColor(col[0], col[1], col[2]);
            wireActor->GetProperty()->SetLineWidth(selected ? 2.8f : 1.8f);
            wireActor->GetProperty()->SetOpacity(selected ? 0.95 : 0.80);
            renderer_->AddActor(wireActor);
            sceneProps_.append(wireActor);

            vtkNew<vtkCubeSource> cube;
            cube->SetBounds(x0, x1, y0, y1, z0, z1);
            cube->Update();
            vtkNew<vtkPolyDataMapper> faceMapper;
            faceMapper->SetInputData(detachPolyData(cube->GetOutput()));
            auto faceActor = vtkSmartPointer<vtkActor>::New();
            faceActor->SetMapper(faceMapper);
            faceActor->GetProperty()->SetColor(col[0], col[1], col[2]);
            faceActor->GetProperty()->SetOpacity(activeDataset_ ? (selected ? 0.08 : 0.03) : (selected ? 0.14 : 0.07));
            faceActor->SetPickable(0);
            renderer_->AddActor(faceActor);
            sceneProps_.append(faceActor);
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
                    auto poly = buildGeometryPolyData(g, model.deck.base_dir, &model.deck);
                    if (!poly) continue;
                    vtkNew<vtkPolyDataMapper> mapper;
                    mapper->SetInputData(poly);
                    auto actor = vtkSmartPointer<vtkActor>::New();
                    actor->SetMapper(mapper);
                    applySurfaceRepresentation(actor, d, scene.attributes);
                    if (!d.solidColorMode) {
                        const bool isCurvedWall = g.curved_wall.has_value() ? *g.curved_wall : model.deck.curved_wall.enabled;
                        if (g.surface_ibm) {
                            actor->GetProperty()->SetColor(0.12, 0.50, 0.62);
                            actor->GetProperty()->SetMetallic(0.22);
                            actor->GetProperty()->SetRoughness(0.36);
                        } else if (g.flag == coollbm::generic::GeometryFlag::Equilibrium) {
                            actor->GetProperty()->SetColor(0.24, 0.64, 0.42);
                            actor->GetProperty()->SetOpacity(qMin(0.60, d.opacity));
                        } else if (isCurvedWall && d.colorByBoundaryType) {
                            actor->GetProperty()->SetColor(0.24, 0.46, 0.72);
                            actor->GetProperty()->SetMetallic(0.20);
                            actor->GetProperty()->SetRoughness(0.38);
                        } else {
                            actor->GetProperty()->SetColor(0.56, 0.61, 0.66);
                        }
                    }
                    renderer_->AddActor(actor);
                    sceneProps_.append(actor);

                    // Subtle rotation axis & swept-radius ring overlay for rotating machinery parts
                    if (g.is_rotating() && !activeDataset_) {
                        double b[6] = {};
                        poly->GetBounds(b);
                        const double px = g.has_rotation_center ? g.rotation_center[0] : 0.5 * (b[0] + b[1]);
                        const double py = g.has_rotation_center ? g.rotation_center[1] : 0.5 * (b[2] + b[3]);
                        const double pz = g.has_rotation_center ? g.rotation_center[2] : 0.5 * (b[4] + b[5]);
                        std::array<double, 3> ax = {0.0, 0.0, 1.0};
                        computeRotatingAngleDeg(g, &model.deck, 0u, ax);
                        const double halfSpan = std::max({b[1] - b[0], b[3] - b[2], b[5] - b[4]}) * 0.5;
                        const double ringR = std::max(halfSpan, diag.dx * 2.0);
                        const double axLen = std::max(ringR * 0.45, diag.dx * 4.0);

                        vtkNew<vtkLineSource> axLine;
                        axLine->SetPoint1(px - ax[0] * axLen, py - ax[1] * axLen, pz - ax[2] * axLen);
                        axLine->SetPoint2(px + ax[0] * axLen, py + ax[1] * axLen, pz + ax[2] * axLen);
                        axLine->Update();
                        vtkNew<vtkPolyDataMapper> axMap;
                        axMap->SetInputData(detachPolyData(axLine->GetOutput()));
                        auto axAct = vtkSmartPointer<vtkActor>::New();
                        axAct->SetMapper(axMap);
                        axAct->GetProperty()->SetColor(0.08, 0.56, 0.78);
                        axAct->GetProperty()->SetLineWidth(2.0f);
                        axAct->GetProperty()->SetOpacity(0.85);
                        renderer_->AddActor(axAct);
                        sceneProps_.append(axAct);

                        // Build orthonormal basis (u, v) perpendicular to ax for swept disk ring
                        std::array<double, 3> ref = (std::fabs(ax[2]) < 0.9)
                            ? std::array<double, 3>{0.0, 0.0, 1.0}
                            : std::array<double, 3>{1.0, 0.0, 0.0};
                        std::array<double, 3> u = {
                            ref[1] * ax[2] - ref[2] * ax[1],
                            ref[2] * ax[0] - ref[0] * ax[2],
                            ref[0] * ax[1] - ref[1] * ax[0]};
                        const double un = std::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
                        if (un > 1.0e-12) { u[0] /= un; u[1] /= un; u[2] /= un; }
                        std::array<double, 3> v = {
                            ax[1] * u[2] - ax[2] * u[1],
                            ax[2] * u[0] - ax[0] * u[2],
                            ax[0] * u[1] - ax[1] * u[0]};
                        constexpr int kSeg = 64;
                        vtkNew<vtkPoints> rPts;
                        vtkNew<vtkPolyLine> rLine;
                        rLine->GetPointIds()->SetNumberOfIds(kSeg + 1);
                        for (int si = 0; si <= kSeg; ++si) {
                            const double ang = 2.0 * 3.14159265358979323846 * static_cast<double>(si) / static_cast<double>(kSeg);
                            const double ca = std::cos(ang), sa = std::sin(ang);
                            rPts->InsertNextPoint(
                                px + ringR * (ca * u[0] + sa * v[0]),
                                py + ringR * (ca * u[1] + sa * v[1]),
                                pz + ringR * (ca * u[2] + sa * v[2]));
                            rLine->GetPointIds()->SetId(si, si);
                        }
                        vtkNew<vtkCellArray> rCells;
                        rCells->InsertNextCell(rLine);
                        vtkNew<vtkPolyData> rPoly;
                        rPoly->SetPoints(rPts);
                        rPoly->SetLines(rCells);
                        vtkNew<vtkPolyDataMapper> rMap;
                        rMap->SetInputData(rPoly);
                        auto rAct = vtkSmartPointer<vtkActor>::New();
                        rAct->SetMapper(rMap);
                        rAct->GetProperty()->SetColor(0.08, 0.56, 0.78);
                        rAct->GetProperty()->SetLineWidth(1.4f);
                        rAct->GetProperty()->SetOpacity(0.55);
                        renderer_->AddActor(rAct);
                        sceneProps_.append(rAct);
                    }
                }
            }

            if (d.partRefs.contains(QStringLiteral("nesting")) && d.showNestingPlanes) {
                addNestingPlanes();
            }

            if (d.partRefs.contains(QStringLiteral("probes")) && d.showProbes) {
                const double markerR = qMax(diag.dx * 0.45, std::min({lx, ly, lz}) * 0.0042);
                for (const auto& pr : model.deck.probes) {
                    if (!pr.is_line) {
                        vtkNew<vtkSphereSource> sph;
                        sph->SetCenter(pr.position[0], pr.position[1], pr.position[2]);
                        sph->SetRadius(markerR);
                        sph->SetThetaResolution(12);
                        sph->SetPhiResolution(12);
                        sph->Update();
                        vtkNew<vtkPolyDataMapper> mapper;
                        mapper->SetInputData(detachPolyData(sph->GetOutput()));
                        auto actor = vtkSmartPointer<vtkActor>::New();
                        actor->SetMapper(mapper);
                        actor->GetProperty()->SetColor(0.08, 0.46, 0.64);
                        actor->GetProperty()->SetOpacity(0.85);
                        renderer_->AddActor(actor);
                        sceneProps_.append(actor);
                    } else {
                        vtkNew<vtkLineSource> line;
                        line->SetPoint1(pr.start[0], pr.start[1], pr.start[2]);
                        line->SetPoint2(pr.end[0], pr.end[1], pr.end[2]);
                        line->Update();
                        vtkNew<vtkPolyDataMapper> mapper;
                        mapper->SetInputData(detachPolyData(line->GetOutput()));
                        auto actor = vtkSmartPointer<vtkActor>::New();
                        actor->SetMapper(mapper);
                        actor->GetProperty()->SetColor(0.18, 0.46, 0.62);
                        actor->GetProperty()->SetLineWidth(1.5f);
                        actor->GetProperty()->SetOpacity(0.75);
                        renderer_->AddActor(actor);
                        sceneProps_.append(actor);
                    }
                }
            }

            if (model.deck.acoustics.enabled && d.showAcoustics) {
                const auto& ac = model.deck.acoustics;
                const double markerR = qMax(diag.dx * 1.15, std::min({lx, ly, lz}) * 0.016);

                auto addReceiverArrayVisual = [&](const std::vector<coollbm::acoustics::ReceiverSpec>& specs,
                                                  const std::string& prefix,
                                                  const double r, const double g, const double b,
                                                  const double minRadius,
                                                  const bool scaleWithArray) {
                    for (std::size_t gi = 0u; gi < specs.size(); ++gi) {
                        const auto& spec = specs[gi];
                        const auto pts = coollbm::acoustics::expand_receivers({spec}, prefix);
                        if (pts.empty()) continue;
                        double sphereR = minRadius;
                        if (scaleWithArray) {
                            double span = 0.0;
                            if (spec.kind == coollbm::acoustics::ArrayKind::Circle) {
                                span = spec.radius;
                            } else if (spec.kind == coollbm::acoustics::ArrayKind::Line) {
                                const double ddx = spec.end[0] - spec.start[0];
                                const double ddy = spec.end[1] - spec.start[1];
                                const double ddz = spec.end[2] - spec.start[2];
                                span = std::sqrt(ddx * ddx + ddy * ddy + ddz * ddz) * 0.5;
                            }
                            sphereR = qMax(minRadius, span * 0.016);
                        }
                        for (const auto& m : pts) {
                            vtkNew<vtkSphereSource> sph;
                            sph->SetCenter(m.position[0], m.position[1], m.position[2]);
                            sph->SetRadius(sphereR);
                            sph->SetThetaResolution(12);
                            sph->SetPhiResolution(12);
                            sph->Update();
                            vtkNew<vtkPolyDataMapper> mapper;
                            mapper->SetInputData(detachPolyData(sph->GetOutput()));
                            auto actor = vtkSmartPointer<vtkActor>::New();
                            actor->SetMapper(mapper);
                            actor->GetProperty()->SetColor(r, g, b);
                            actor->GetProperty()->SetOpacity(0.95);
                            renderer_->AddActor(actor);
                            sceneProps_.append(actor);
                        }
                        if (pts.size() >= 2u && spec.kind != coollbm::acoustics::ArrayKind::Point) {
                            const bool closeLoop = (spec.kind == coollbm::acoustics::ArrayKind::Circle) &&
                                                   (std::abs(spec.end_angle_deg - spec.start_angle_deg) >= 359.0);
                            vtkNew<vtkPoints> vpts;
                            for (const auto& m : pts) {
                                vpts->InsertNextPoint(m.position[0], m.position[1], m.position[2]);
                            }
                            vtkNew<vtkPolyLine> pline;
                            const vtkIdType nIds = static_cast<vtkIdType>(pts.size() + (closeLoop ? 1u : 0u));
                            pline->GetPointIds()->SetNumberOfIds(nIds);
                            for (std::size_t k = 0u; k < pts.size(); ++k) {
                                pline->GetPointIds()->SetId(static_cast<vtkIdType>(k), static_cast<vtkIdType>(k));
                            }
                            if (closeLoop) {
                                pline->GetPointIds()->SetId(static_cast<vtkIdType>(pts.size()), 0);
                            }
                            vtkNew<vtkCellArray> cells;
                            cells->InsertNextCell(pline);
                            vtkNew<vtkPolyData> pd;
                            pd->SetPoints(vpts);
                            pd->SetLines(cells);
                            vtkNew<vtkPolyDataMapper> lmap;
                            lmap->SetInputData(pd);
                            auto lactor = vtkSmartPointer<vtkActor>::New();
                            lactor->SetMapper(lmap);
                            lactor->GetProperty()->SetColor(r, g, b);
                            lactor->GetProperty()->SetOpacity(0.75);
                            lactor->GetProperty()->SetLineWidth(1.8f);
                            renderer_->AddActor(lactor);
                            sceneProps_.append(lactor);
                        }
                    }
                };

                // 1. Near-field acoustic ROI box
                if (ac.near_field.enabled && ac.near_field.field_enabled && ac.near_field.roi_enabled) {
                    vtkNew<vtkOutlineSource> roiBox;
                    roiBox->SetBounds(ac.near_field.roi_min[0], ac.near_field.roi_max[0],
                                      ac.near_field.roi_min[1], ac.near_field.roi_max[1],
                                      ac.near_field.roi_min[2], ac.near_field.roi_max[2]);
                    roiBox->Update();
                    vtkNew<vtkPolyDataMapper> mapper;
                    mapper->SetInputData(detachPolyData(roiBox->GetOutput()));
                    auto actor = vtkSmartPointer<vtkActor>::New();
                    actor->SetMapper(mapper);
                    actor->GetProperty()->SetColor(0.92, 0.58, 0.12);
                    actor->GetProperty()->SetLineWidth(2.0f);
                    renderer_->AddActor(actor);
                    sceneProps_.append(actor);
                }

                // 2. Near-field direct microphones (warm amber spheres + connecting array curves)
                if (ac.near_field.enabled && !ac.microphones.empty()) {
                    addReceiverArrayVisual(ac.microphones, "mic", 0.95, 0.56, 0.08, markerR, false);
                }

                // 3. Far-field FWH permeable / impermeable integration surface (translucent teal/cyan)
                if (ac.fwh.enabled) {
                    const auto& fw = ac.fwh;
                    vtkSmartPointer<vtkPolyData> fwhPoly;
                    if (fw.surface_kind == coollbm::acoustics::FwhSurfaceKind::Box) {
                        if (fw.max_corner[0] > fw.min_corner[0] &&
                            fw.max_corner[1] > fw.min_corner[1] &&
                            fw.max_corner[2] > fw.min_corner[2]) {
                            vtkNew<vtkCubeSource> cube;
                            cube->SetBounds(fw.min_corner[0], fw.max_corner[0],
                                            fw.min_corner[1], fw.max_corner[1],
                                            fw.min_corner[2], fw.max_corner[2]);
                            cube->Update();
                            fwhPoly = detachPolyData(cube->GetOutput());
                        }
                    } else if (fw.surface_kind == coollbm::acoustics::FwhSurfaceKind::Sphere && fw.radius > 0.0) {
                        vtkNew<vtkSphereSource> sph;
                        sph->SetCenter(fw.center[0], fw.center[1], fw.center[2]);
                        sph->SetRadius(fw.radius);
                        sph->SetThetaResolution(28);
                        sph->SetPhiResolution(20);
                        sph->Update();
                        fwhPoly = detachPolyData(sph->GetOutput());
                    } else if (fw.surface_kind == coollbm::acoustics::FwhSurfaceKind::Cylinder &&
                               fw.radius > 0.0 && fw.height > 0.0) {
                        vtkNew<vtkCylinderSource> cyl;
                        cyl->SetRadius(fw.radius);
                        cyl->SetHeight(fw.height);
                        cyl->SetResolution(32);
                        cyl->SetCapping(fw.include_caps ? 1 : 0);
                        cyl->Update();
                        vtkNew<vtkTransform> xf;
                        xf->Translate(fw.center[0], fw.center[1], fw.center[2]);
                        if (fw.axis == 'x') xf->RotateZ(-90.0);
                        else if (fw.axis == 'z') xf->RotateX(90.0);
                        vtkNew<vtkTransformPolyDataFilter> tf;
                        tf->SetInputConnection(cyl->GetOutputPort());
                        tf->SetTransform(xf);
                        tf->Update();
                        fwhPoly = detachPolyData(tf->GetOutput());
                    } else if (fw.surface_kind == coollbm::acoustics::FwhSurfaceKind::Stl && !fw.stl_file.empty()) {
                        QString path = QString::fromStdString(fw.stl_file);
                        if (QFileInfo(path).isRelative() && !model.deck.base_dir.empty()) {
                            path = QDir(QString::fromStdString(model.deck.base_dir.string())).filePath(path);
                        }
                        if (auto stl = loadStlCached(path)) {
                            vtkNew<vtkTransform> xf;
                            xf->Translate(fw.translate[0], fw.translate[1], fw.translate[2]);
                            xf->RotateZ(fw.rotate_deg[2]);
                            xf->RotateY(fw.rotate_deg[1]);
                            xf->RotateX(fw.rotate_deg[0]);
                            xf->Scale(fw.scale, fw.scale, fw.scale);
                            vtkNew<vtkTransformPolyDataFilter> tf;
                            tf->SetInputData(stl);
                            tf->SetTransform(xf);
                            tf->Update();
                            fwhPoly = detachPolyData(tf->GetOutput());
                        }
                    }

                    if (fwhPoly && fwhPoly->GetNumberOfPoints() > 0) {
                        vtkNew<vtkPolyDataMapper> surfMapper;
                        surfMapper->SetInputData(fwhPoly);
                        surfMapper->ScalarVisibilityOff();
                        auto surfActor = vtkSmartPointer<vtkActor>::New();
                        surfActor->SetMapper(surfMapper);
                        const bool isImp = (fw.surface_type == coollbm::acoustics::FwhSurfaceType::Impermeable);
                        surfActor->GetProperty()->SetColor(isImp ? 0.88 : 0.04, isImp ? 0.34 : 0.72, isImp ? 0.52 : 0.80);
                        surfActor->GetProperty()->SetOpacity(0.22);
                        surfActor->GetProperty()->EdgeVisibilityOn();
                        surfActor->GetProperty()->SetEdgeColor(isImp ? 0.90 : 0.05, isImp ? 0.25 : 0.78, isImp ? 0.45 : 0.86);
                        surfActor->GetProperty()->SetLineWidth(1.6f);
                        renderer_->AddActor(surfActor);
                        sceneProps_.append(surfActor);
                    }

                    // 4. Rotating FWH axis indicator (dashed/solid teal-magenta axis line when fwh.rotating = true)
                    if (fw.rotating) {
                        const double axLen = std::sqrt(fw.rotation_axis[0] * fw.rotation_axis[0] +
                                                       fw.rotation_axis[1] * fw.rotation_axis[1] +
                                                       fw.rotation_axis[2] * fw.rotation_axis[2]);
                        const double ux = axLen > 1e-12 ? fw.rotation_axis[0] / axLen : 0.0;
                        const double uy = axLen > 1e-12 ? fw.rotation_axis[1] / axLen : 0.0;
                        const double uz = axLen > 1e-12 ? fw.rotation_axis[2] / axLen : 1.0;
                        const double halfSpan = qMax(0.35 * std::max({lx, ly, lz}), fw.height > 0.0 ? 0.75 * fw.height : 0.5 * fw.radius);
                        vtkNew<vtkLineSource> rotAxisLine;
                        rotAxisLine->SetPoint1(fw.rotation_center[0] - halfSpan * ux,
                                               fw.rotation_center[1] - halfSpan * uy,
                                               fw.rotation_center[2] - halfSpan * uz);
                        rotAxisLine->SetPoint2(fw.rotation_center[0] + halfSpan * ux,
                                               fw.rotation_center[1] + halfSpan * uy,
                                               fw.rotation_center[2] + halfSpan * uz);
                        rotAxisLine->Update();
                        vtkNew<vtkPolyDataMapper> axMap;
                        axMap->SetInputData(detachPolyData(rotAxisLine->GetOutput()));
                        auto axActor = vtkSmartPointer<vtkActor>::New();
                        axActor->SetMapper(axMap);
                        axActor->GetProperty()->SetColor(0.90, 0.22, 0.62);
                        axActor->GetProperty()->SetLineWidth(2.4f);
                        renderer_->AddActor(axActor);
                        sceneProps_.append(axActor);
                    }

                    // 5. Far-field FWH observers (violet spheres + connecting curve for rings/lines)
                    if (!fw.observers.empty()) {
                        addReceiverArrayVisual(fw.observers, "obs", 0.58, 0.22, 0.86, markerR * 1.4, true);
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
            DisplayerLegendCollector legendCollector;
            vtkNew<vtkDataSetMapper> mapper;
            mapper->SetInputData(pds);
            configureDisplayerColoring(mapper, arr, isCell, d, legendCollector);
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
            attachDisplayerScalarBar(d, legendCollector);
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
            DisplayerLegendCollector legendCollector;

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
                    poly = probeSurfaceWithField(facePoly, workingDs, /*clampToSourceBounds=*/true);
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
                configureDisplayerColoring(mapper, polyArr, polyArrCell, d, legendCollector);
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
            attachDisplayerScalarBar(d, legendCollector);
            continue;
        }

        // -----------------------------------------------------------------
        // 5. VECTOR DISPLAYER
        // -----------------------------------------------------------------
        if (d.kind == DisplayerKind::Vector) {
            bool vecCell = false;
            vtkDataArray* vec = findVectorArray(workingDs, d.fieldFunction, vecCell);
            if (!vec) continue;
            DisplayerLegendCollector legendCollector;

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
                    sourceDs = probeSurfaceWithField(buildBoundaryFacePolyData(model, diag, fIdx, 20), workingDs, true);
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
                configureDisplayerColoring(mapper, gArr, false, d, legendCollector);
                auto actor = vtkSmartPointer<vtkActor>::New();
                actor->SetMapper(mapper);
                applySurfaceRepresentation(actor, d, scene.attributes);
                renderer_->AddActor(actor);
                sceneProps_.append(actor);
            }
            attachDisplayerScalarBar(d, legendCollector);
            continue;
        }

        // -----------------------------------------------------------------
        // 6. STREAMLINE DISPLAYER
        // -----------------------------------------------------------------
        if (d.kind == DisplayerKind::Streamline) {
            DisplayerLegendCollector legendCollector;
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
                configureDisplayerColoring(mapper, colorArr, false, d, legendCollector);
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
                    configureDisplayerColoring(mapper, colorArr, false, d, legendCollector);
                    auto actor = vtkSmartPointer<vtkActor>::New();
                    actor->SetMapper(mapper);
                    applySurfaceRepresentation(actor, d, scene.attributes);
                    renderer_->AddActor(actor);
                    sceneProps_.append(actor);
                }
            }
            attachDisplayerScalarBar(d, legendCollector);
            continue;
        }

        // -----------------------------------------------------------------
        // 7. SURFACE LIC DISPLAYER
        // -----------------------------------------------------------------
        if (d.kind == DisplayerKind::SurfaceLic) {
            DisplayerLegendCollector legendCollector;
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
                    licPoly = probeSurfaceWithField(buildBoundaryFacePolyData(model, diag, fIdx, 48), workingDs, true);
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
                    configureDisplayerColoring(licMapper, vec, vecCell, d, legendCollector);
                    actor->SetMapper(licMapper);
                } else {
                    bool arrCell = false;
                    vtkDataArray* arr = findArray(licPoly, d.fieldFunction, arrCell);
                    vtkNew<vtkPolyDataMapper> fallbackMapper;
                    fallbackMapper->SetInputData(licPoly);
                    configureDisplayerColoring(fallbackMapper, arr, arrCell, d, legendCollector);
                    actor->SetMapper(fallbackMapper);
                }
                applySurfaceRepresentation(actor, d, scene.attributes);
                renderer_->AddActor(actor);
                sceneProps_.append(actor);
            }
            attachDisplayerScalarBar(d, legendCollector);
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
            const bool effectiveInverted = d.invertColorMap ^ d.legend.reverseLegend;
            auto lut = ColorMapCatalog::instance().buildLut(
                d.colorMap,
                r[0],
                r[1],
                effectiveInverted,
                d.legend.nanColor,
                d.legend.addRangeAnnotations,
                d.legend.belowRangeColor,
                d.legend.aboveRangeColor);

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

            DisplayerLegendCollector legendCollector;
            legendCollector.registered = true;
            legendCollector.defaultTitle = QString::fromUtf8(arr->GetName());
            legendCollector.arrayComponents = arr->GetNumberOfComponents();
            legendCollector.range[0] = r[0];
            legendCollector.range[1] = r[1];
            legendCollector.luts.append(lut);
            attachDisplayerScalarBar(d, legendCollector);
        }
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

vtkSmartPointer<vtkDataSet> VtkSceneWidget::readDatasetFromFile(const QString& filePath, QString& error) {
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
        if (auto* ds = r->GetOutput()) {
            vtkSmartPointer<vtkDataSet> detached;
            if (auto* img = vtkImageData::SafeDownCast(ds)) {
                auto cleanImg = vtkSmartPointer<vtkImageData>::New();
                cleanImg->ShallowCopy(img);
                detached = cleanImg;
            } else {
                detached = detachDataSet(ds);
            }
            if (detached && detached->GetPointData()) {
                vtkPointData* pd = detached->GetPointData();
                const vtkIdType nPts = detached->GetNumberOfPoints();
                // Sanitize legacy VTK point arrays: remove any mismatched/truncated arrays,
                // clear default vtkLookupTable attachments, and ensure ActiveScalars is 1-component
                // (VTK's vtkCutter / vtkSynchronizedTemplatesCutter3D can crash when ActiveScalars
                // is a 3-component array such as legacy `SCALARS u_avg float 3`).
                QStringList badNames;
                QString firstScalar1;
                QString firstVec3;
                for (int i = 0; i < pd->GetNumberOfArrays(); ++i) {
                    vtkDataArray* a = pd->GetArray(i);
                    if (!a || !a->GetName()) continue;
                    if (a->GetNumberOfTuples() != nPts) {
                        badNames.append(QString::fromUtf8(a->GetName()));
                        continue;
                    }
                    a->SetLookupTable(nullptr);
                    if (a->GetNumberOfComponents() == 1 && firstScalar1.isEmpty()) {
                        firstScalar1 = QString::fromUtf8(a->GetName());
                    } else if (a->GetNumberOfComponents() == 3 && firstVec3.isEmpty()) {
                        firstVec3 = QString::fromUtf8(a->GetName());
                    }
                }
                for (const QString& bn : badNames) {
                    pd->RemoveArray(bn.toUtf8().constData());
                }
                if (vtkDataArray* activeS = pd->GetScalars(); activeS && activeS->GetNumberOfComponents() != 1) {
                    pd->SetActiveScalars(firstScalar1.isEmpty() ? nullptr : firstScalar1.toUtf8().constData());
                }
                if (!pd->GetVectors() && !firstVec3.isEmpty()) {
                    pd->SetActiveVectors(firstVec3.toUtf8().constData());
                }
            }
            return detached;
        }
    } else if (ext == QStringLiteral("vtkhdf")) {
        // libhdf5 is not built with H5_HAVE_THREADSAFE; serialize all HDF5 reads process-wide.
        std::lock_guard<std::mutex> lock(globalHdfReaderMutex());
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

    error = QStringLiteral("Unsupported or unreadable solution file: %1").arg(fi.fileName());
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

void VtkSceneWidget::loadFieldFileAsync(const QString& filePath, bool bypassCache) {
    if (filePath.trimmed().isEmpty()) return;
    const QFileInfo fi(filePath);
    const qint64 curMtime = fi.exists() ? fi.lastModified().toMSecsSinceEpoch() : 0;
    const qint64 curSize = fi.exists() ? fi.size() : 0;

    if (!bypassCache && datasetCache_.contains(filePath)) {
        const CachedDataset& cached = datasetCache_[filePath];
        if (cached.dataset && cached.mtimeMs == curMtime && cached.fileSize == curSize) {
            fieldGen_.fetch_add(1); // Invalidate any older in-flight async load
            activeDataset_ = cached.dataset;
            augmentedDataset_ = nullptr;
            activeFieldPath_ = filePath;
            cacheLru_.removeAll(filePath);
            cacheLru_.append(filePath);
            extractFieldMetadata(activeDataset_);
            emit datasetLoaded(filePath, availableFields_);
            return;
        }
        datasetCache_.remove(filePath);
        cacheLru_.removeAll(filePath);
    }
    if (bypassCache) {
        datasetCache_.remove(filePath);
        cacheLru_.removeAll(filePath);
    }

    const quint64 gen = fieldGen_.fetch_add(1) + 1;
    emit datasetLoadingStarted(filePath);
    fieldWatcher_->setFuture(QtConcurrent::run([filePath, gen]() {
        AsyncLoadResult res;
        res.generation = gen;
        res.filePath = filePath;
        const QFileInfo lfi(filePath);
        res.mtimeMs = lfi.exists() ? lfi.lastModified().toMSecsSinceEpoch() : 0;
        res.fileSize = lfi.exists() ? lfi.size() : 0;
        res.dataset = VtkSceneWidget::readDatasetFromFile(filePath, res.error);
        return res;
    }));
}

void VtkSceneWidget::setExportPreviewBox(bool visible, const double bounds[6]) {
    if (!renderer_) return;
    if (!visible || !bounds || bounds[1] <= bounds[0] || bounds[3] <= bounds[2] || bounds[5] <= bounds[4]) {
        if (exportBoxWireActor_) exportBoxWireActor_->SetVisibility(0);
        if (exportBoxFaceActor_) exportBoxFaceActor_->SetVisibility(0);
        safeRender();
        return;
    }

    vtkNew<vtkOutlineSource> outline;
    outline->SetBounds(bounds[0], bounds[1], bounds[2], bounds[3], bounds[4], bounds[5]);
    outline->Update();
    vtkNew<vtkPolyDataMapper> wireMapper;
    wireMapper->SetInputConnection(outline->GetOutputPort());

    if (!exportBoxWireActor_) {
        exportBoxWireActor_ = vtkSmartPointer<vtkActor>::New();
        exportBoxWireActor_->GetProperty()->SetColor(0.0, 0.392, 0.525); // Siemens teal #006486
        exportBoxWireActor_->GetProperty()->SetLineWidth(2.4f);
        exportBoxWireActor_->GetProperty()->SetLighting(false);
        exportBoxWireActor_->SetPickable(0);
        renderer_->AddActor(exportBoxWireActor_);
    }
    exportBoxWireActor_->SetMapper(wireMapper);
    exportBoxWireActor_->SetVisibility(1);

    vtkNew<vtkCubeSource> cube;
    cube->SetBounds(bounds[0], bounds[1], bounds[2], bounds[3], bounds[4], bounds[5]);
    cube->Update();
    vtkNew<vtkPolyDataMapper> faceMapper;
    faceMapper->SetInputConnection(cube->GetOutputPort());

    if (!exportBoxFaceActor_) {
        exportBoxFaceActor_ = vtkSmartPointer<vtkActor>::New();
        exportBoxFaceActor_->GetProperty()->SetColor(0.0, 0.48, 0.64);
        exportBoxFaceActor_->GetProperty()->SetOpacity(0.10);
        exportBoxFaceActor_->GetProperty()->SetLighting(false);
        exportBoxFaceActor_->SetPickable(0);
        renderer_->AddActor(exportBoxFaceActor_);
    }
    exportBoxFaceActor_->SetMapper(faceMapper);
    exportBoxFaceActor_->SetVisibility(1);
    safeRender();
}

void VtkSceneWidget::setTimeAverageDataset(vtkSmartPointer<vtkDataSet> avgDs) {
    if (timeAverageDataset_.Get() != avgDs.Get()) {
        timeAverageDataset_ = avgDs;
        augmentedDataset_ = nullptr;
    }
}

void VtkSceneWidget::setInteractiveExportBox(bool enabled, const double bounds[6]) {
    if (!enabled || !bounds || isOffscreenPlatform_ || !renderWindow_ || !renderWindow_->GetInteractor()) {
        if (exportBoxWidget_) {
            exportBoxWidget_->RemoveAllObservers();
            exportBoxWidget_->Off();
            exportBoxWidget_ = nullptr;
        }
        safeRender();
        return;
    }
    if (!exportBoxWidget_) {
        vtkNew<vtkBoxRepresentation> rep;
        rep->SetPlaceFactor(1.0);
        rep->PlaceWidget(const_cast<double*>(bounds));
        exportBoxWidget_ = vtkSmartPointer<vtkBoxWidget2>::New();
        exportBoxWidget_->SetInteractor(renderWindow_->GetInteractor());
        exportBoxWidget_->SetRepresentation(rep);
        exportBoxWidget_->RotationEnabledOff();
        vtkNew<BoxInteractionCallback> cb;
        cb->owner = this;
        cb->isExportRoi = true;
        exportBoxWidget_->AddObserver(vtkCommand::EndInteractionEvent, cb);
        exportBoxWidget_->On();
    } else if (auto* rep = vtkBoxRepresentation::SafeDownCast(exportBoxWidget_->GetRepresentation())) {
        rep->PlaceWidget(const_cast<double*>(bounds));
        exportBoxWidget_->On();
    }
    safeRender();
}

void VtkSceneWidget::setSelectedNestingBox(int boxIndex) {
    selectedNestingBoxIndex_ = boxIndex;
}

void VtkSceneWidget::setInteractiveNestingBox(int boxIndex, const double bounds[6]) {
    activeNestingBoxIndex_ = (boxIndex >= 0 && bounds) ? boxIndex : -1;
    if (boxIndex < 0 || !bounds || isOffscreenPlatform_ || !renderWindow_ || !renderWindow_->GetInteractor()) {
        if (nestingBoxWidget_) {
            nestingBoxWidget_->RemoveAllObservers();
            nestingBoxWidget_->Off();
            nestingBoxWidget_ = nullptr;
        }
        safeRender();
        return;
    }
    if (nestingBoxWidget_) {
        nestingBoxWidget_->RemoveAllObservers();
        nestingBoxWidget_->Off();
        nestingBoxWidget_ = nullptr;
    }
    vtkNew<vtkBoxRepresentation> rep;
    rep->SetPlaceFactor(1.0);
    rep->PlaceWidget(const_cast<double*>(bounds));
    nestingBoxWidget_ = vtkSmartPointer<vtkBoxWidget2>::New();
    nestingBoxWidget_->SetInteractor(renderWindow_->GetInteractor());
    nestingBoxWidget_->SetRepresentation(rep);
    nestingBoxWidget_->RotationEnabledOff();
    vtkNew<BoxInteractionCallback> cb;
    cb->owner = this;
    cb->nestingBoxIndex = boxIndex;
    nestingBoxWidget_->AddObserver(vtkCommand::EndInteractionEvent, cb);
    nestingBoxWidget_->On();
    safeRender();
}

void VtkSceneWidget::setPointProbeMode(bool enabled) {
    const bool changed = (pointProbeMode_ != enabled);
    pointProbeMode_ = enabled;
    if (vtkWidget_) {
        vtkWidget_->setCursor(enabled ? Qt::CrossCursor : Qt::ArrowCursor);
    }
    if (changed) {
        emit pointProbeModeChanged(enabled);
    }
    emit statusBannerText(enabled
        ? QStringLiteral("Point Query Probe Mode ON — click any surface or slice in the 3D scene to inspect flow values")
        : QStringLiteral("Point Query Probe Mode OFF"));
}

void VtkSceneWidget::clearPointProbeMarker() {
    hasLastProbedPoint_ = false;
    if (probeMarkerActor_) {
        probeMarkerActor_->SetVisibility(0);
    }
    safeRender();
}

void VtkSceneWidget::probeAtViewportPos(const QPointF& localPos) {
    if (!vtkWidget_ || !renderer_ || !renderWindow_) return;
    const qreal dpr = vtkWidget_->devicePixelRatioF();
    const int* winSize = renderWindow_->GetSize();
    const double winH = (winSize && winSize[1] > 0)
        ? static_cast<double>(winSize[1])
        : (static_cast<double>(vtkWidget_->height()) * dpr);
    const double pickX = localPos.x() * dpr;
    const double pickY = winH - 1.0 - localPos.y() * dpr;

    vtkNew<vtkCellPicker> picker;
    picker->SetTolerance(0.006);
    if (!picker->Pick(pickX, pickY, 0.0, renderer_)) {
        emit statusBannerText(QStringLiteral("No geometry or slice surface under cursor to probe."));
        return;
    }
    double pos[3] = {0.0, 0.0, 0.0};
    picker->GetPickPosition(pos);
    lastProbedPoint_ = {pos[0], pos[1], pos[2]};
    hasLastProbedPoint_ = true;

    // Place crisp teal sphere marker at probed point
    double b[6] = {0, 1, 0, 1, 0, 1};
    renderer_->ComputeVisiblePropBounds(b);
    const double diag = std::sqrt((b[1] - b[0]) * (b[1] - b[0]) +
                                  (b[3] - b[2]) * (b[3] - b[2]) +
                                  (b[5] - b[4]) * (b[5] - b[4]));
    vtkNew<vtkSphereSource> sph;
    sph->SetCenter(pos[0], pos[1], pos[2]);
    sph->SetRadius(std::max(1.0e-4, diag * 0.008));
    sph->SetThetaResolution(18);
    sph->SetPhiResolution(14);
    sph->Update();
    vtkNew<vtkPolyDataMapper> mapper;
    mapper->SetInputConnection(sph->GetOutputPort());
    if (!probeMarkerActor_) {
        probeMarkerActor_ = vtkSmartPointer<vtkActor>::New();
        probeMarkerActor_->GetProperty()->SetColor(0.86, 0.22, 0.12);
        probeMarkerActor_->SetPickable(0);
        renderer_->AddActor(probeMarkerActor_);
    }
    probeMarkerActor_->SetMapper(mapper);
    probeMarkerActor_->SetVisibility(1);
    safeRender();

    QVector<QPair<QString, QString>> readouts;
    bool outsideField = false;
    if (activeDataset_) {
        vtkDataSet* src = augmentedDataset_ ? augmentedDataset_.Get() : activeDataset_.Get();
        vtkNew<vtkPoints> pts;
        pts->InsertNextPoint(pos[0], pos[1], pos[2]);
        vtkNew<vtkPolyData> probeInput;
        probeInput->SetPoints(pts);
        vtkNew<vtkProbeFilter> probe;
        probe->SetInputData(probeInput);
        probe->SetSourceData(src);
        probe->Update();
        if (auto* out = probe->GetOutput(); out && out->GetPointData() && out->GetNumberOfPoints() > 0) {
            vtkPointData* pd = out->GetPointData();
            vtkDataArray* validMask = pd->GetArray("vtkValidPointMask");
            if (validMask && validMask->GetComponent(0, 0) < 0.5) {
                outsideField = true;
            } else {
                for (int i = 0; i < pd->GetNumberOfArrays(); ++i) {
                    vtkDataArray* a = pd->GetArray(i);
                    if (!a || !a->GetName()) continue;
                    const QString nm = QString::fromUtf8(a->GetName());
                    if (nm == QStringLiteral("vtkValidPointMask") || nm.startsWith('_')) continue;
                    const QString unit = FieldFunctionEngine::fieldUnit(nm, lastDeck_, lastUserFns_);
                    const QString uSuf = unit.isEmpty() ? QString() : (QStringLiteral(" ") + unit);
                    if (a->GetNumberOfComponents() == 3) {
                        double v[3] = {0.0, 0.0, 0.0};
                        a->GetTuple(0, v);
                        const double mag = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
                        readouts.append({nm, QStringLiteral("|%1| = %2 (%3, %4, %5)%6")
                                                 .arg(nm)
                                                 .arg(mag, 0, 'g', 5)
                                                 .arg(v[0], 0, 'g', 4)
                                                 .arg(v[1], 0, 'g', 4)
                                                 .arg(v[2], 0, 'g', 4)
                                                 .arg(uSuf)});
                    } else {
                        readouts.append({nm, QStringLiteral("%1%2").arg(a->GetComponent(0, 0), 0, 'g', 5).arg(uSuf)});
                    }
                }
            }
        }
    }

    QString summary = QStringLiteral("Probe (%1, %2, %3)").arg(pos[0], 0, 'g', 4).arg(pos[1], 0, 'g', 4).arg(pos[2], 0, 'g', 4);
    if (outsideField) {
        summary += QStringLiteral("  |  Outside loaded flow-field bounds");
    } else if (!readouts.isEmpty()) {
        summary += QStringLiteral("  |  ") + readouts.first().first + QStringLiteral(": ") + readouts.first().second;
    }
    emit statusBannerText(summary);
    emit pointProbed(pos[0], pos[1], pos[2], readouts);
}

StlMeshQuality VtkSceneWidget::inspectStlMesh(const QString& path) {
    StlMeshQuality q;
    const QFileInfo fi(path);
    if (!fi.exists() || !fi.isFile()) {
        q.error = QStringLiteral("STL file not found: %1").arg(path);
        return q;
    }
    vtkNew<vtkSTLReader> reader;
    reader->SetFileName(fi.canonicalFilePath().toUtf8().constData());
    reader->Update();
    vtkPolyData* pd = reader->GetOutput();
    if (!pd || pd->GetNumberOfCells() == 0) {
        q.error = QStringLiteral("STL file contains zero triangles.");
        return q;
    }
    q.valid = true;
    q.triangles = static_cast<int>(pd->GetNumberOfCells());
    q.points = static_cast<int>(pd->GetNumberOfPoints());
    pd->GetBounds(q.bounds.data());

    vtkNew<vtkFeatureEdges> boundaryCheck;
    boundaryCheck->SetInputData(pd);
    boundaryCheck->BoundaryEdgesOn();
    boundaryCheck->FeatureEdgesOff();
    boundaryCheck->ManifoldEdgesOff();
    boundaryCheck->NonManifoldEdgesOff();
    boundaryCheck->Update();
    q.openEdges = static_cast<int>(boundaryCheck->GetOutput()->GetNumberOfCells());

    vtkNew<vtkFeatureEdges> nmCheck;
    nmCheck->SetInputData(pd);
    nmCheck->BoundaryEdgesOff();
    nmCheck->FeatureEdgesOff();
    nmCheck->ManifoldEdgesOff();
    nmCheck->NonManifoldEdgesOn();
    nmCheck->Update();
    q.nonManifoldEdges = static_cast<int>(nmCheck->GetOutput()->GetNumberOfCells());
    return q;
}

bool VtkSceneWidget::sampleLineProfile(vtkDataSet* ds,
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
                                       QString& error) {
    outPts.clear();
    if (!ds) {
        error = QStringLiteral("No flow-field dataset is loaded.");
        return false;
    }
    QString fnErr;
    vtkSmartPointer<vtkDataSet> work = FieldFunctionEngine::ensureField(ds, field, deck, userFns, timeAvgDs, &fnErr);
    if (!work) work = ds;

    const int nSamp = std::clamp(samples, 4, 2048);
    vtkNew<vtkLineSource> line;
    line->SetPoint1(start[0], start[1], start[2]);
    line->SetPoint2(end[0], end[1], end[2]);
    line->SetResolution(nSamp - 1);
    line->Update();

    vtkNew<vtkProbeFilter> probe;
    probe->SetInputConnection(line->GetOutputPort());
    probe->SetSourceData(work);
    probe->Update();

    vtkPolyData* out = vtkPolyData::SafeDownCast(probe->GetOutput());
    if (!out || out->GetNumberOfPoints() == 0) {
        error = QStringLiteral("Line probe did not intersect the flow field.");
        return false;
    }
    bool isCell = false;
    vtkDataArray* arr = findArray(out, field, isCell, /*allowFallback=*/false);
    if (!arr) {
        error = fnErr.isEmpty() ? QStringLiteral("Field '%1' not found along probe line.").arg(field) : fnErr;
        return false;
    }
    vtkDataArray* validMask = out->GetPointData() ? out->GetPointData()->GetArray("vtkValidPointMask") : nullptr;

    const bool si = (deck.unit_mode == coollbm::generic::UnitMode::SI);
    const QString lenU = si ? QStringLiteral(" (m)") : QStringLiteral(" (lu)");
    if (xAxisMode == 1) xLabel = QStringLiteral("X") + lenU;
    else if (xAxisMode == 2) xLabel = QStringLiteral("Y") + lenU;
    else if (xAxisMode == 3) xLabel = QStringLiteral("Z") + lenU;
    else xLabel = QStringLiteral("Distance Along Line") + lenU;

    const QString unit = FieldFunctionEngine::fieldUnit(field, deck, userFns);
    QString compTag;
    if (arr->GetNumberOfComponents() > 1) {
        if (component < 0) compTag = QStringLiteral(" (Mag)");
        else if (component == 0) compTag = QStringLiteral(" (X)");
        else if (component == 1) compTag = QStringLiteral(" (Y)");
        else if (component == 2) compTag = QStringLiteral(" (Z)");
    }
    yLabel = field + compTag + (unit.isEmpty() ? QString() : QStringLiteral(" (%1)").arg(unit));

    const vtkIdType n = out->GetNumberOfPoints();
    double pt[3] = {0.0, 0.0, 0.0};
    for (vtkIdType i = 0; i < n; ++i) {
        if (validMask && validMask->GetComponent(i, 0) < 0.5) continue;
        out->GetPoint(i, pt);
        double xCoord = 0.0;
        if (xAxisMode == 1) xCoord = pt[0];
        else if (xAxisMode == 2) xCoord = pt[1];
        else if (xAxisMode == 3) xCoord = pt[2];
        else {
            const double dx = pt[0] - start[0];
            const double dy = pt[1] - start[1];
            const double dz = pt[2] - start[2];
            xCoord = std::sqrt(dx * dx + dy * dy + dz * dz);
        }
        double yVal = 0.0;
        const int nComp = arr->GetNumberOfComponents();
        if (nComp > 1 && component < 0) {
            double s2 = 0.0;
            for (int c = 0; c < nComp; ++c) {
                const double cc = arr->GetComponent(i, c);
                s2 += cc * cc;
            }
            yVal = std::sqrt(s2);
        } else {
            yVal = arr->GetComponent(i, std::clamp(component, 0, nComp - 1));
        }
        if (std::isfinite(xCoord) && std::isfinite(yVal)) {
            outPts.append(QPointF(xCoord, yVal));
        }
    }
    if (outPts.isEmpty()) {
        error = QStringLiteral("Line probe lies outside the loaded domain bounds.");
        return false;
    }
    return true;
}

bool VtkSceneWidget::loadFieldFileSync(const QString& filePath, QString& error) {
    const QFileInfo fi(filePath);
    const qint64 curMtime = fi.exists() ? fi.lastModified().toMSecsSinceEpoch() : 0;
    const qint64 curSize = fi.exists() ? fi.size() : 0;
    if (datasetCache_.contains(filePath)) {
        const CachedDataset& cached = datasetCache_[filePath];
        if (cached.dataset && cached.mtimeMs == curMtime && cached.fileSize == curSize) {
            fieldGen_.fetch_add(1);
            activeDataset_ = cached.dataset;
            augmentedDataset_ = nullptr;
            activeFieldPath_ = filePath;
            cacheLru_.removeAll(filePath);
            cacheLru_.append(filePath);
            extractFieldMetadata(activeDataset_);
            return true;
        }
        datasetCache_.remove(filePath);
        cacheLru_.removeAll(filePath);
    }
    auto ds = readDatasetFromFile(filePath, error);
    if (!ds) return false;
    fieldGen_.fetch_add(1);
    activeDataset_ = ds;
    augmentedDataset_ = nullptr;
    activeFieldPath_ = filePath;
    CachedDataset cd;
    cd.dataset = ds;
    cd.estimatedBytes = static_cast<qint64>(ds->GetActualMemorySize()) * 1024LL;
    cd.mtimeMs = curMtime;
    cd.fileSize = curSize;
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
    particleWatcher_->setFuture(QtConcurrent::run([filePath, gen]() {
        AsyncLoadResult res;
        res.generation = gen;
        res.filePath = filePath;
        res.dataset = VtkSceneWidget::readDatasetFromFile(filePath, res.error);
        return res;
    }));
}

void VtkSceneWidget::setSharedDatasets(vtkSmartPointer<vtkDataSet> fieldDs,
                                       const QString& fieldPath,
                                       vtkSmartPointer<vtkDataSet> particleDs,
                                       const QString& particlePath) {
    fieldGen_.fetch_add(1);
    particleGen_.fetch_add(1);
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
    timeAverageDataset_ = nullptr;
    activeParticles_ = nullptr;
    activeFieldPath_.clear();
    activeParticlePath_.clear();
    availableFields_.clear();
    datasetCache_.clear();
    cacheLru_.clear();
    clearScalarBars();
    safeRender();
}

void VtkSceneWidget::resetCamera() {
    renderer_->ResetCamera();
    renderer_->ResetCameraClippingRange();
    safeRender();
    if (!suppressCameraSignal_) {
        emit cameraModified(captureCameraPreset(QStringLiteral("Synced")));
    }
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
    if (!suppressCameraSignal_) {
        emit cameraModified(captureCameraPreset(QStringLiteral("Synced")));
    }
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
    applyCameraPresetSilently(preset);
    if (!suppressCameraSignal_) {
        emit cameraModified(preset);
    }
}

void VtkSceneWidget::applyCameraPresetSilently(const CameraPreset& preset) {
    suppressCameraSignal_ = true;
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
    suppressCameraSignal_ = false;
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
    double oldBg[3] = {0.96, 0.97, 0.98};
    double oldBg2[3] = {0.81, 0.85, 0.89};
    renderer_->GetBackground(oldBg);
    renderer_->GetBackground2(oldBg2);
    if (transparentBackground) {
        renderer_->GradientBackgroundOff();
        renderer_->SetBackgroundAlpha(0.0);
    } else if (scale > 1 && oldGrad) {
        // Avoid VTK tiled gradient restart seam when vtkWindowToImageFilter upscales >1x
        renderer_->GradientBackgroundOff();
        renderer_->SetBackground(0.55 * oldBg[0] + 0.45 * oldBg2[0],
                                 0.55 * oldBg[1] + 0.45 * oldBg2[1],
                                 0.55 * oldBg[2] + 0.45 * oldBg2[2]);
    }

    resyncScalarBarsForViewport();
    if (scale > 1) {
        for (auto it = scalarBars_.begin(); it != scalarBars_.end(); ++it) {
            if (it.value()) it.value()->setExportScaleFactor(scale);
        }
    }
    renderWindow_->Render();
    vtkNew<vtkWindowToImageFilter> w2i;
    w2i->SetInput(renderWindow_);
    w2i->SetScale(scale);
    w2i->SetInputBufferType(transparentBackground ? VTK_RGBA : VTK_RGB);
    w2i->ReadFrontBufferOff();
    w2i->Update();

    if (scale > 1) {
        for (auto it = scalarBars_.begin(); it != scalarBars_.end(); ++it) {
            if (it.value()) it.value()->setExportScaleFactor(1);
        }
    }
    if (transparentBackground || (scale > 1 && oldGrad)) {
        renderer_->SetBackground(oldBg);
        renderer_->SetBackground2(oldBg2);
        renderer_->SetGradientBackground(oldGrad);
        renderer_->SetBackgroundAlpha(oldAlpha);
    }
    renderWindow_->Render();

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
    QPointer<VtkSceneWidget> self(this);
    for (int i = 0; i < frames.size(); ++i) {
        QString loadErr;
        if (!loadFieldFileSync(frames[i].absolutePath, loadErr)) continue;
        setCurrentSimulationStep(frames[i].step);
        renderScene(scene, model);
        QCoreApplication::processEvents();
        if (!self) {
            error = QStringLiteral("Animation export cancelled because the scene was closed.");
            return false;
        }
        const QString pngPath = QDir(framesDir).filePath(QStringLiteral("frame_%1.png").arg(exported, 5, 10, QChar('0')));
        QString capErr;
        if (!exportScreenshot(pngPath, width, height, false, capErr)) {
            error = capErr;
            return false;
        }
        ++exported;
    }
    if (exported == 0) {
        error = QStringLiteral("None of the %1 frames could be loaded for animation export.").arg(frames.size());
        return false;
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
