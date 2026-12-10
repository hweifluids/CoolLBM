#include "ReportEvaluator.hpp"

#include "viz/FieldFunctionEngine.hpp"

#include <vtkBox.h>
#include <vtkCell.h>
#include <vtkCellData.h>
#include <vtkClipDataSet.h>
#include <vtkContourFilter.h>
#include <vtkCutter.h>
#include <vtkDataArray.h>
#include <vtkDataSetSurfaceFilter.h>
#include <vtkFloatArray.h>
#include <vtkImageData.h>
#include <vtkNew.h>
#include <vtkPlane.h>
#include <vtkPlaneSource.h>
#include <vtkPointData.h>
#include <vtkPoints.h>
#include <vtkPolyData.h>
#include <vtkProbeFilter.h>
#include <vtkTriangle.h>
#include <vtkTriangleFilter.h>
#include <vtkUnstructuredGrid.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace coollbm::gui {

namespace {

int boundaryFaceFromRef(const QString& ref) {
    if (ref == QStringLiteral("boundary:west")) return 0;
    if (ref == QStringLiteral("boundary:east")) return 1;
    if (ref == QStringLiteral("boundary:south")) return 2;
    if (ref == QStringLiteral("boundary:north")) return 3;
    if (ref == QStringLiteral("boundary:bottom")) return 4;
    if (ref == QStringLiteral("boundary:top")) return 5;
    return -1;
}

std::array<double, 3> boundaryOutwardNormal(int faceIndex) {
    switch (faceIndex) {
    case 0: return {-1.0, 0.0, 0.0};
    case 1: return {1.0, 0.0, 0.0};
    case 2: return {0.0, -1.0, 0.0};
    case 3: return {0.0, 1.0, 0.0};
    case 4: return {0.0, 0.0, -1.0};
    case 5: return {0.0, 0.0, 1.0};
    default: return {1.0, 0.0, 0.0};
    }
}

vtkSmartPointer<vtkPolyData> buildBoundaryPlane(const SimulationModel& model, int faceIndex, int res) {
    const SimulationDiagnostics diag = model.computeDiagnostics();
    const double ox = model.deck.origin[0];
    const double oy = model.deck.origin[1];
    const double oz = model.deck.origin[2];
    const double lx = (diag.grid[0] > 0u) ? static_cast<double>(diag.grid[0]) * diag.dx : std::max(1.0, model.deck.size[0]);
    const double ly = (diag.grid[1] > 0u) ? static_cast<double>(diag.grid[1]) * diag.dx : std::max(1.0, model.deck.size[1]);
    const double lz = (diag.grid[2] > 0u) ? static_cast<double>(diag.grid[2]) * diag.dx : std::max(1.0, model.deck.size[2]);
    // Span FULL tangential face extent [0, L1] x [0, L2] so surface area and mass-flow
    // integrals match the exact physical face area; inset ONLY along the normal axis.
    const double eps = (diag.dx > 0.0) ? 0.5 * diag.dx : 1.0e-4;

    vtkNew<vtkPlaneSource> plane;
    plane->SetXResolution(std::max(4, res));
    plane->SetYResolution(std::max(4, res));
    switch (faceIndex) {
    case 0:
        plane->SetOrigin(ox + eps, oy, oz);
        plane->SetPoint1(ox + eps, oy + ly, oz);
        plane->SetPoint2(ox + eps, oy, oz + lz);
        break;
    case 1:
        plane->SetOrigin(ox + lx - eps, oy, oz);
        plane->SetPoint1(ox + lx - eps, oy + ly, oz);
        plane->SetPoint2(ox + lx - eps, oy, oz + lz);
        break;
    case 2:
        plane->SetOrigin(ox, oy + eps, oz);
        plane->SetPoint1(ox + lx, oy + eps, oz);
        plane->SetPoint2(ox, oy + eps, oz + lz);
        break;
    case 3:
        plane->SetOrigin(ox, oy + ly - eps, oz);
        plane->SetPoint1(ox + lx, oy + ly - eps, oz);
        plane->SetPoint2(ox, oy + ly - eps, oz + lz);
        break;
    case 4:
        plane->SetOrigin(ox, oy, oz + eps);
        plane->SetPoint1(ox + lx, oy, oz + eps);
        plane->SetPoint2(ox, oy + ly, oz + eps);
        break;
    case 5:
    default:
        plane->SetOrigin(ox, oy, oz + lz - eps);
        plane->SetPoint1(ox + lx, oy, oz + lz - eps);
        plane->SetPoint2(ox, oy + ly, oz + lz - eps);
        break;
    }
    plane->Update();
    auto out = vtkSmartPointer<vtkPolyData>::New();
    out->ShallowCopy(plane->GetOutput());
    return out;
}

bool isPointSolid(vtkDataArray* flagsArr, vtkDataArray* fluidArr, vtkIdType idx) {
    if (flagsArr) {
        const int fl = static_cast<int>(std::llround(flagsArr->GetComponent(idx, 0)));
        // Exclude both CELL_SOLID (0x01) and CELL_MASKED (0x20, nested coarse C_in overlap hole)
        if ((fl & (1 | 0x20)) != 0) return true;
    }
    if (fluidArr) {
        if (fluidArr->GetComponent(idx, 0) < 0.5) return true;
    }
    return false;
}

bool isTriangleFluidAndValid(vtkDataArray* solidMaskArr,
                             vtkDataArray* flagsArr,
                             vtkDataArray* fluidArr,
                             vtkDataArray* validMask,
                             vtkIdType i0, vtkIdType i1, vtkIdType i2) {
    if (validMask) {
        if (validMask->GetComponent(i0, 0) < 0.5 ||
            validMask->GetComponent(i1, 0) < 0.5 ||
            validMask->GetComponent(i2, 0) < 0.5) {
            return false;
        }
    }
    if (solidMaskArr) {
        if (solidMaskArr->GetComponent(i0, 0) > 1.0e-3 ||
            solidMaskArr->GetComponent(i1, 0) > 1.0e-3 ||
            solidMaskArr->GetComponent(i2, 0) > 1.0e-3) {
            return false;
        }
        return true;
    }
    if (isPointSolid(flagsArr, fluidArr, i0) ||
        isPointSolid(flagsArr, fluidArr, i1) ||
        isPointSolid(flagsArr, fluidArr, i2)) {
        return false;
    }
    return true;
}

vtkDataArray* findPointArray(vtkDataSet* ds, const QString& fieldName) {
    if (!ds || !ds->GetPointData()) return nullptr;
    vtkPointData* pd = ds->GetPointData();
    if (auto* a = pd->GetArray(fieldName.toUtf8().constData())) return a;
    for (int i = 0; i < pd->GetNumberOfArrays(); ++i) {
        auto* a = pd->GetArray(i);
        if (a && a->GetName() && QString::fromUtf8(a->GetName()).compare(fieldName, Qt::CaseInsensitive) == 0) {
            return a;
        }
    }
    const QString low = fieldName.trimmed().toLower();
    if (low == QStringLiteral("velocity")) {
        const QString vn = FieldFunctionEngine::findVelocityArrayName(ds);
        if (!vn.isEmpty()) return pd->GetArray(vn.toUtf8().constData());
    }
    if (low == QStringLiteral("rho") || low == QStringLiteral("density")) {
        const QString rn = FieldFunctionEngine::findDensityArrayName(ds);
        if (!rn.isEmpty()) return pd->GetArray(rn.toUtf8().constData());
    }
    return nullptr;
}

double extractScalarAt(vtkDataArray* arr, vtkIdType idx, int component) {
    const int nComp = arr->GetNumberOfComponents();
    if (nComp <= 1) return arr->GetComponent(idx, 0);
    if (component < 0) {
        double s2 = 0.0;
        for (int c = 0; c < nComp; ++c) {
            const double v = arr->GetComponent(idx, c);
            s2 += v * v;
        }
        return std::sqrt(s2);
    }
    return arr->GetComponent(idx, std::clamp(component, 0, nComp - 1));
}

vtkSmartPointer<vtkPolyData> extractSurfaceForPart(const QString& partRef,
                                                   const SimulationModel& model,
                                                   vtkDataSet* workingDs,
                                                   vtkDataSet* timeAverageDataset,
                                                   std::array<double, 3>& fixedNormalOut,
                                                   bool& hasFixedNormalOut,
                                                   QString& errorOut) {
    hasFixedNormalOut = false;
    if (!workingDs) return nullptr;

    if (const int faceIdx = boundaryFaceFromRef(partRef); faceIdx >= 0) {
        fixedNormalOut = boundaryOutwardNormal(faceIdx);
        hasFixedNormalOut = true;
        auto facePlane = buildBoundaryPlane(model, faceIdx, 40);
        // Clamp probe coordinates into workingDs bounds so boundary-edge vertices sample the
        // nearest interior cell-center cleanly while preserving the exact physical face area.
        double dsBounds[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        workingDs->GetBounds(dsBounds);
        auto clampedPlane = vtkSmartPointer<vtkPolyData>::New();
        clampedPlane->DeepCopy(facePlane);
        if (vtkPoints* pts = clampedPlane->GetPoints()) {
            double p[3] = {0.0, 0.0, 0.0};
            for (vtkIdType i = 0; i < pts->GetNumberOfPoints(); ++i) {
                pts->GetPoint(i, p);
                for (int a = 0; a < 3; ++a) {
                    const double lo = dsBounds[2 * a];
                    const double hi = dsBounds[2 * a + 1];
                    if (hi >= lo) {
                        const double pad = (hi > lo) ? 1.0e-7 * (hi - lo) : 0.0;
                        p[a] = std::clamp(p[a], lo + pad, hi - pad);
                    }
                }
                pts->SetPoint(i, p);
            }
        }
        vtkNew<vtkProbeFilter> probe;
        probe->SetInputData(clampedPlane);
        probe->SetSourceData(workingDs);
        probe->Update();
        auto* probed = vtkPolyData::SafeDownCast(probe->GetOutput());
        if (!probed) return nullptr;
        facePlane->GetPointData()->ShallowCopy(probed->GetPointData());
        return facePlane;
    }

    if (partRef.startsWith(QStringLiteral("derived:"))) {
        const auto* part = model.findDerivedPart(partRef.mid(8));
        if (!part) {
            errorOut = QStringLiteral("Derived part '%1' does not exist.").arg(partRef);
            return nullptr;
        }
        if (part->kind == DerivedPartKind::PlaneSection) {
            const double nx = part->planeNormal[0], ny = part->planeNormal[1], nz = part->planeNormal[2];
            const double len = std::sqrt(nx * nx + ny * ny + nz * nz);
            if (len > 1.0e-12) {
                fixedNormalOut = {nx / len, ny / len, nz / len};
                hasFixedNormalOut = true;
            }
            vtkNew<vtkPlane> plane;
            plane->SetOrigin(part->planeOrigin[0], part->planeOrigin[1], part->planeOrigin[2]);
            plane->SetNormal(part->planeNormal[0], part->planeNormal[1], part->planeNormal[2]);
            vtkNew<vtkCutter> cutter;
            cutter->SetInputData(workingDs);
            cutter->SetCutFunction(plane);
            cutter->Update();
            auto out = vtkSmartPointer<vtkPolyData>::New();
            out->ShallowCopy(cutter->GetOutput());
            return out;
        }
        if (part->kind == DerivedPartKind::BoxThreshold) {
            vtkNew<vtkBox> box;
            box->SetBounds(part->boxMin[0], part->boxMax[0],
                           part->boxMin[1], part->boxMax[1],
                           part->boxMin[2], part->boxMax[2]);
            vtkNew<vtkClipDataSet> clip;
            clip->SetInputData(workingDs);
            clip->SetClipFunction(box);
            clip->InsideOutOn();
            vtkNew<vtkDataSetSurfaceFilter> surf;
            surf->SetInputConnection(clip->GetOutputPort());
            surf->Update();
            auto out = vtkSmartPointer<vtkPolyData>::New();
            out->ShallowCopy(surf->GetOutput());
            return out;
        }
        if (part->kind == DerivedPartKind::Clip) {
            vtkNew<vtkPlane> plane;
            plane->SetOrigin(part->planeOrigin[0], part->planeOrigin[1], part->planeOrigin[2]);
            plane->SetNormal(part->planeNormal[0], part->planeNormal[1], part->planeNormal[2]);
            vtkNew<vtkClipDataSet> clip;
            clip->SetInputData(workingDs);
            clip->SetClipFunction(plane);
            if (part->clipInvert) clip->InsideOutOn();
            vtkNew<vtkDataSetSurfaceFilter> surf;
            surf->SetInputConnection(clip->GetOutputPort());
            surf->Update();
            auto out = vtkSmartPointer<vtkPolyData>::New();
            out->ShallowCopy(surf->GetOutput());
            return out;
        }
        if (part->kind == DerivedPartKind::Isosurface) {
            QString isoErr;
            vtkSmartPointer<vtkDataSet> isoDs = FieldFunctionEngine::ensureField(
                workingDs, part->isoField, model.deck, model.fieldFunctions, timeAverageDataset, &isoErr);
            if (!isoDs) isoDs = workingDs;
            vtkDataArray* isoArr = findPointArray(isoDs, part->isoField);
            if (!isoArr) {
                errorOut = isoErr.isEmpty()
                    ? QStringLiteral("Isosurface scalar field '%1' not found.").arg(part->isoField)
                    : isoErr;
                return nullptr;
            }
            auto clone = vtkSmartPointer<vtkDataSet>::Take(isoDs->NewInstance());
            clone->ShallowCopy(isoDs);
            const vtkIdType nPts = clone->GetNumberOfPoints();
            vtkNew<vtkFloatArray> scalarIso;
            scalarIso->SetName("__report_iso_scalar");
            scalarIso->SetNumberOfComponents(1);
            scalarIso->SetNumberOfTuples(nPts);
            std::vector<double> vals;
            vals.reserve(static_cast<std::size_t>(nPts));
            for (vtkIdType i = 0; i < nPts; ++i) {
                const double v = extractScalarAt(isoArr, i, part->isoComponent);
                scalarIso->SetValue(i, static_cast<float>(v));
                if (std::isfinite(v)) vals.push_back(v);
            }
            clone->GetPointData()->AddArray(scalarIso);
            clone->GetPointData()->SetActiveScalars("__report_iso_scalar");

            vtkNew<vtkContourFilter> contour;
            contour->SetInputData(clone);
            if (!part->autoP90Iso && !part->isoValues.empty()) {
                for (int k = 0; k < static_cast<int>(part->isoValues.size()); ++k) {
                    contour->SetValue(k, part->isoValues[static_cast<std::size_t>(k)]);
                }
            } else if (!vals.empty()) {
                std::sort(vals.begin(), vals.end());
                const std::size_t p90Idx = std::min(vals.size() - 1, static_cast<std::size_t>(0.9 * (vals.size() - 1)));
                contour->SetValue(0, vals[p90Idx]);
            } else {
                contour->SetValue(0, 0.0);
            }
            contour->Update();
            auto out = vtkSmartPointer<vtkPolyData>::New();
            out->ShallowCopy(contour->GetOutput());
            return out;
        }
        errorOut = QStringLiteral("Derived part '%1' is not a surface part and cannot be used for surface reports.")
                       .arg(part->name);
        return nullptr;
    }

    vtkNew<vtkDataSetSurfaceFilter> surf;
    surf->SetInputData(workingDs);
    surf->Update();
    auto out = vtkSmartPointer<vtkPolyData>::New();
    out->ShallowCopy(surf->GetOutput());
    return out;
}

} // namespace

ReportEvaluationResult ReportEvaluator::evaluate(const ReportSpec& spec,
                                                 const SimulationModel& model,
                                                 vtkDataSet* dataset,
                                                 vtkDataSet* timeAverageDataset,
                                                 const LiveTelemetry* latestTelemetry) {
    ReportEvaluationResult res;
    const bool isSi = (model.deck.unit_mode == coollbm::generic::UnitMode::SI);

    if (spec.kind == ReportKind::ForceCoefficients) {
        if (!latestTelemetry || !latestTelemetry->hasForces) {
            res.error = QStringLiteral("No aerodynamic force telemetry is available (requires SurfaceIBM run).");
            return res;
        }
        res.ok = true;
        res.value = latestTelemetry->cd;
        res.minVal = latestTelemetry->cl;
        res.maxVal = latestTelemetry->cs;
        res.sampleCount = 1;
        res.unit = QStringLiteral("-");
        res.detail = QStringLiteral("Cd=%1, Cl=%2, Cs=%3, Cm=(%4, %5, %6) | F=(%7, %8, %9) %10")
                         .arg(latestTelemetry->cd, 0, 'f', 4)
                         .arg(latestTelemetry->cl, 0, 'f', 4)
                         .arg(latestTelemetry->cs, 0, 'f', 4)
                         .arg(latestTelemetry->cmX, 0, 'f', 4)
                         .arg(latestTelemetry->cmY, 0, 'f', 4)
                         .arg(latestTelemetry->cmZ, 0, 'f', 4)
                         .arg(latestTelemetry->forceX, 0, 'g', 4)
                         .arg(latestTelemetry->forceY, 0, 'g', 4)
                         .arg(latestTelemetry->forceZ, 0, 'g', 4)
                         .arg(isSi ? QStringLiteral("N") : QStringLiteral("lu"));
        return res;
    }

    if (!dataset) {
        res.error = QStringLiteral("No flow-field dataset is loaded.");
        return res;
    }

    const QString fieldToEnsure = (spec.kind == ReportKind::MassFlowRate)
        ? FieldFunctionEngine::findVelocityArrayName(dataset)
        : spec.fieldFunction;
    QString fnErr;
    vtkSmartPointer<vtkDataSet> workingDs = FieldFunctionEngine::ensureField(
        dataset, fieldToEnsure, model.deck, model.fieldFunctions, timeAverageDataset, &fnErr);
    if (!workingDs) workingDs = dataset;

    // ---------------------------------------------------------------------
    // Surface Reports: SurfaceAverage, SurfaceIntegral, MassFlowRate
    // ---------------------------------------------------------------------
    if (spec.kind == ReportKind::SurfaceAverage ||
        spec.kind == ReportKind::SurfaceIntegral ||
        spec.kind == ReportKind::MassFlowRate) {
        // Pre-compute an exact 0/1 float solid mask on the uninterpolated dataset so that
        // vtkProbeFilter / vtkCutter never corrupt integer bitmask flags (e.g. interpolating
        // TYPE_E=2 with fluid=0 into 1=solid, or blending solid velocity into fluid).
        vtkSmartPointer<vtkDataSet> surfaceSourceDs = workingDs;
        vtkDataArray* srcFlags = findPointArray(workingDs, QStringLiteral("flags"));
        vtkDataArray* srcFluid = findPointArray(workingDs, QStringLiteral("fluid"));
        if (srcFlags || srcFluid) {
            auto masked = vtkSmartPointer<vtkDataSet>::Take(workingDs->NewInstance());
            masked->ShallowCopy(workingDs);
            const vtkIdType nSrcPts = masked->GetNumberOfPoints();
            vtkNew<vtkFloatArray> maskArr;
            maskArr->SetName("__report_solid_mask");
            maskArr->SetNumberOfComponents(1);
            maskArr->SetNumberOfTuples(nSrcPts);
            for (vtkIdType i = 0; i < nSrcPts; ++i) {
                maskArr->SetValue(i, isPointSolid(srcFlags, srcFluid, i) ? 1.0f : 0.0f);
            }
            masked->GetPointData()->AddArray(maskArr);
            surfaceSourceDs = masked;
        }

        std::array<double, 3> fixedNormal = {1.0, 0.0, 0.0};
        bool hasFixedNormal = false;
        QString surfErr;
        auto poly = extractSurfaceForPart(
            spec.partRef, model, surfaceSourceDs, timeAverageDataset, fixedNormal, hasFixedNormal, surfErr);
        if (!poly || poly->GetNumberOfCells() == 0) {
            res.error = surfErr.isEmpty()
                ? QStringLiteral("Part '%1' produced an empty surface.").arg(spec.partRef)
                : surfErr;
            return res;
        }

        vtkNew<vtkTriangleFilter> tri;
        tri->SetInputData(poly);
        tri->Update();
        vtkPolyData* tris = tri->GetOutput();
        if (!tris || tris->GetNumberOfCells() == 0) {
            res.error = QStringLiteral("Surface triangulation produced zero triangles.");
            return res;
        }
        vtkDataArray* solidMaskArr = tris->GetPointData() ? tris->GetPointData()->GetArray("__report_solid_mask") : nullptr;
        vtkDataArray* flagsArr = findPointArray(tris, QStringLiteral("flags"));
        vtkDataArray* fluidArr = findPointArray(tris, QStringLiteral("fluid"));
        vtkDataArray* validMask = tris->GetPointData() ? tris->GetPointData()->GetArray("vtkValidPointMask") : nullptr;

        if (spec.kind == ReportKind::MassFlowRate) {
            vtkDataArray* velArr = findPointArray(tris, FieldFunctionEngine::findVelocityArrayName(tris));
            vtkDataArray* rhoArr = findPointArray(tris, FieldFunctionEngine::findDensityArrayName(tris));
            if (!velArr || velArr->GetNumberOfComponents() < 3) {
                res.error = QStringLiteral("Velocity vector field not available on surface.");
                return res;
            }
            const FieldReferenceParams ref = FieldFunctionEngine::referenceParams(model.deck);
            double totalFlux = 0.0;
            double totalArea = 0.0;
            int validTris = 0;
            double p0[3], p1[3], p2[3];
            double v0[3], v1[3], v2[3];
            for (vtkIdType ci = 0; ci < tris->GetNumberOfCells(); ++ci) {
                vtkCell* cell = tris->GetCell(ci);
                if (!cell || cell->GetNumberOfPoints() != 3) continue;
                const vtkIdType i0 = cell->GetPointId(0);
                const vtkIdType i1 = cell->GetPointId(1);
                const vtkIdType i2 = cell->GetPointId(2);
                if (!isTriangleFluidAndValid(solidMaskArr, flagsArr, fluidArr, validMask, i0, i1, i2)) continue;
                tris->GetPoint(i0, p0);
                tris->GetPoint(i1, p1);
                tris->GetPoint(i2, p2);
                const double e1[3] = {p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
                const double e2[3] = {p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]};
                double cr[3] = {
                    e1[1] * e2[2] - e1[2] * e2[1],
                    e1[2] * e2[0] - e1[0] * e2[2],
                    e1[0] * e2[1] - e1[1] * e2[0]
                };
                const double normLen = std::sqrt(cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]);
                const double area = 0.5 * normLen;
                if (area <= 1.0e-18) continue;
                double n[3] = {cr[0] / normLen, cr[1] / normLen, cr[2] / normLen};
                if (hasFixedNormal) {
                    n[0] = fixedNormal[0];
                    n[1] = fixedNormal[1];
                    n[2] = fixedNormal[2];
                }
                velArr->GetTuple(i0, v0);
                velArr->GetTuple(i1, v1);
                velArr->GetTuple(i2, v2);
                const double ux = (v0[0] + v1[0] + v2[0]) / 3.0;
                const double uy = (v0[1] + v1[1] + v2[1]) / 3.0;
                const double uz = (v0[2] + v1[2] + v2[2]) / 3.0;
                const double rho = rhoArr
                    ? (rhoArr->GetComponent(i0, 0) + rhoArr->GetComponent(i1, 0) + rhoArr->GetComponent(i2, 0)) / 3.0
                    : ref.rhoRef;
                totalFlux += rho * (ux * n[0] + uy * n[1] + uz * n[2]) * area;
                totalArea += area;
                ++validTris;
            }
            if (!(totalArea > 0.0)) {
                res.error = QStringLiteral("Zero fluid surface area on '%1'.").arg(spec.partRef);
                return res;
            }
            res.ok = true;
            res.value = totalFlux;
            res.areaOrVolume = totalArea;
            res.sampleCount = validTris;
            res.unit = isSi ? QStringLiteral("kg/s") : QStringLiteral("lu/ts");
            res.detail = QStringLiteral("Mass Flow = %1 %2 | Surface Area = %3 %4")
                             .arg(totalFlux, 0, 'g', 6)
                             .arg(res.unit)
                             .arg(totalArea, 0, 'g', 5)
                             .arg(isSi ? QStringLiteral("m^2") : QStringLiteral("lu^2"));
            return res;
        }

        vtkDataArray* arr = findPointArray(tris, spec.fieldFunction);
        if (!arr) {
            res.error = fnErr.isEmpty()
                ? QStringLiteral("Field '%1' not found on part '%2'.").arg(spec.fieldFunction, spec.partRef)
                : fnErr;
            return res;
        }

        double sumArea = 0.0;
        double sumIntegral = 0.0;
        double minV = std::numeric_limits<double>::infinity();
        double maxV = -std::numeric_limits<double>::infinity();
        int validTris = 0;
        double p0[3], p1[3], p2[3];
        for (vtkIdType ci = 0; ci < tris->GetNumberOfCells(); ++ci) {
            vtkCell* cell = tris->GetCell(ci);
            if (!cell || cell->GetNumberOfPoints() != 3) continue;
            const vtkIdType i0 = cell->GetPointId(0);
            const vtkIdType i1 = cell->GetPointId(1);
            const vtkIdType i2 = cell->GetPointId(2);
            if (!isTriangleFluidAndValid(solidMaskArr, flagsArr, fluidArr, validMask, i0, i1, i2)) continue;
            tris->GetPoint(i0, p0);
            tris->GetPoint(i1, p1);
            tris->GetPoint(i2, p2);
            const double area = vtkTriangle::TriangleArea(p0, p1, p2);
            if (!(area > 0.0)) continue;
            const double f0 = extractScalarAt(arr, i0, spec.component);
            const double f1 = extractScalarAt(arr, i1, spec.component);
            const double f2 = extractScalarAt(arr, i2, spec.component);
            const double fc = (f0 + f1 + f2) / 3.0;
            if (!std::isfinite(fc)) continue;
            sumArea += area;
            sumIntegral += fc * area;
            minV = std::min({minV, f0, f1, f2});
            maxV = std::max({maxV, f0, f1, f2});
            ++validTris;
        }
        if (!(sumArea > 0.0)) {
            res.error = QStringLiteral("Zero finite fluid surface area on '%1'.").arg(spec.partRef);
            return res;
        }

        const QString baseUnit = FieldFunctionEngine::fieldUnit(spec.fieldFunction, model.deck, model.fieldFunctions);
        res.ok = true;
        res.areaOrVolume = sumArea;
        res.minVal = minV;
        res.maxVal = maxV;
        res.sampleCount = validTris;
        if (spec.kind == ReportKind::SurfaceAverage) {
            res.value = sumIntegral / sumArea;
            res.unit = baseUnit;
            res.detail = QStringLiteral("Area-Weighted Avg = %1 %2 | Min = %3 | Max = %4 | Area = %5 %6")
                             .arg(res.value, 0, 'g', 6)
                             .arg(res.unit)
                             .arg(minV, 0, 'g', 5)
                             .arg(maxV, 0, 'g', 5)
                             .arg(sumArea, 0, 'g', 5)
                             .arg(isSi ? QStringLiteral("m^2") : QStringLiteral("lu^2"));
        } else {
            res.value = sumIntegral;
            res.unit = baseUnit.isEmpty()
                ? (isSi ? QStringLiteral("m^2") : QStringLiteral("lu^2"))
                : QStringLiteral("%1*%2").arg(baseUnit, isSi ? QStringLiteral("m^2") : QStringLiteral("lu^2"));
            res.detail = QStringLiteral("Surface Integral = %1 %2 | Area = %3 %4")
                             .arg(res.value, 0, 'g', 6)
                             .arg(res.unit)
                             .arg(sumArea, 0, 'g', 5)
                             .arg(isSi ? QStringLiteral("m^2") : QStringLiteral("lu^2"));
        }
        return res;
    }

    // ---------------------------------------------------------------------
    // Volume Reports: VolumeAverage, VolumeMinMax
    // Filter original grid points directly (without vtkClipDataSet) so discrete
    // bitmask arrays like `flags` are never interpolated/corrupted at clip edges.
    // ---------------------------------------------------------------------
    const DerivedPartSpec* volFilterPart = nullptr;
    if (spec.partRef.startsWith(QStringLiteral("derived:"))) {
        volFilterPart = model.findDerivedPart(spec.partRef.mid(8));
        if (!volFilterPart) {
            res.error = QStringLiteral("Derived part '%1' does not exist.").arg(spec.partRef);
            return res;
        }
        if (volFilterPart->kind != DerivedPartKind::BoxThreshold &&
            volFilterPart->kind != DerivedPartKind::Clip) {
            res.error = QStringLiteral("Derived part '%1' is not a volumetric region (use Domain, Box Threshold, or Clip).")
                            .arg(volFilterPart->name);
            return res;
        }
    }

    vtkDataArray* arr = findPointArray(workingDs, spec.fieldFunction);
    if (!arr) {
        res.error = fnErr.isEmpty()
            ? QStringLiteral("Field '%1' not found in loaded volume dataset.").arg(spec.fieldFunction)
            : fnErr;
        return res;
    }
    vtkDataArray* flagsArr = findPointArray(workingDs, QStringLiteral("flags"));
    vtkDataArray* fluidArr = findPointArray(workingDs, QStringLiteral("fluid"));

    const vtkIdType nPts = workingDs->GetNumberOfPoints();
    double sum = 0.0;
    double sumSq = 0.0;
    double minV = std::numeric_limits<double>::infinity();
    double maxV = -std::numeric_limits<double>::infinity();
    vtkIdType count = 0;
    double pt[3] = {0.0, 0.0, 0.0};
    for (vtkIdType i = 0; i < nPts; ++i) {
        if (volFilterPart) {
            workingDs->GetPoint(i, pt);
            if (volFilterPart->kind == DerivedPartKind::BoxThreshold) {
                if (pt[0] < volFilterPart->boxMin[0] || pt[0] > volFilterPart->boxMax[0] ||
                    pt[1] < volFilterPart->boxMin[1] || pt[1] > volFilterPart->boxMax[1] ||
                    pt[2] < volFilterPart->boxMin[2] || pt[2] > volFilterPart->boxMax[2]) {
                    continue;
                }
            } else if (volFilterPart->kind == DerivedPartKind::Clip) {
                const double dot =
                    (pt[0] - volFilterPart->planeOrigin[0]) * volFilterPart->planeNormal[0] +
                    (pt[1] - volFilterPart->planeOrigin[1]) * volFilterPart->planeNormal[1] +
                    (pt[2] - volFilterPart->planeOrigin[2]) * volFilterPart->planeNormal[2];
                const bool inside = volFilterPart->clipInvert ? (dot <= 0.0) : (dot >= 0.0);
                if (!inside) continue;
            }
        }
        if (isPointSolid(flagsArr, fluidArr, i)) continue;
        const double v = extractScalarAt(arr, i, spec.component);
        if (!std::isfinite(v)) continue;
        sum += v;
        sumSq += v * v;
        if (v < minV) minV = v;
        if (v > maxV) maxV = v;
        ++count;
    }
    if (count == 0) {
        res.error = QStringLiteral("No fluid samples found in selected volume.");
        return res;
    }

    double cellVol = 1.0;
    if (auto* img = vtkImageData::SafeDownCast(workingDs)) {
        double sp[3] = {1.0, 1.0, 1.0};
        img->GetSpacing(sp);
        cellVol = std::max(0.0, sp[0] * sp[1] * sp[2]);
    } else {
        const SimulationDiagnostics diag = model.computeDiagnostics();
        cellVol = (diag.dx > 0.0) ? (diag.dx * diag.dx * diag.dx) : 1.0;
    }

    const double mean = sum / static_cast<double>(count);
    const double var = std::max(0.0, sumSq / static_cast<double>(count) - mean * mean);
    const double sd = std::sqrt(var);
    const QString unit = FieldFunctionEngine::fieldUnit(spec.fieldFunction, model.deck, model.fieldFunctions);

    res.ok = true;
    res.value = (spec.kind == ReportKind::VolumeMinMax) ? maxV : mean;
    res.areaOrVolume = static_cast<double>(count) * cellVol;
    res.minVal = minV;
    res.maxVal = maxV;
    res.stdDev = sd;
    res.sampleCount = static_cast<int>(count);
    res.unit = unit;
    if (spec.kind == ReportKind::VolumeMinMax) {
        res.detail = QStringLiteral("Min = %1 | Max = %2 | Mean = %3 %4 (%5 fluid pts)")
                         .arg(minV, 0, 'g', 6)
                         .arg(maxV, 0, 'g', 6)
                         .arg(mean, 0, 'g', 6)
                         .arg(unit)
                         .arg(static_cast<qulonglong>(count));
    } else {
        res.detail = QStringLiteral("Volume Avg = %1 +/- %2 %3 | Min = %4 | Max = %5 (%6 fluid pts)")
                         .arg(mean, 0, 'g', 6)
                         .arg(sd, 0, 'g', 4)
                         .arg(unit)
                         .arg(minV, 0, 'g', 5)
                         .arg(maxV, 0, 'g', 5)
                         .arg(static_cast<qulonglong>(count));
    }
    return res;
}

} // namespace coollbm::gui
