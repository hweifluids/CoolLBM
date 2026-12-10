#include "FieldExporter.hpp"

#include "viz/VtkSceneWidget.hpp"

#include <QDir>
#include <QFileInfo>
#include <QSaveFile>
#include <QTextStream>

#include <vtkBox.h>
#include <vtkCellData.h>
#include <vtkClipDataSet.h>
#include <vtkDataArray.h>
#include <vtkDataSetWriter.h>
#include <vtkImageData.h>
#include <vtkNew.h>
#include <vtkPointData.h>
#include <vtkUnstructuredGrid.h>
#include <vtkXMLImageDataWriter.h>
#include <vtkXMLUnstructuredGridWriter.h>

#include <algorithm>
#include <cmath>
#include <cstring>

namespace coollbm::gui {

namespace {

bool computeImageVoi(vtkImageData* img,
                     const FieldExportOptions& opts,
                     int outVoi[6],
                     int outDims[3],
                     QString& error) {
    if (!img) {
        error = QStringLiteral("No structured flow-field dataset is loaded.");
        return false;
    }
    int ext[6] = {0, 0, 0, 0, 0, 0};
    double origin[3] = {0.0, 0.0, 0.0};
    double spacing[3] = {1.0, 1.0, 1.0};
    img->GetExtent(ext);
    img->GetOrigin(origin);
    img->GetSpacing(spacing);

    for (int a = 0; a < 3; ++a) {
        outVoi[2 * a] = ext[2 * a];
        outVoi[2 * a + 1] = ext[2 * a + 1];
    }

    if (opts.useBoundingBox) {
        for (int a = 0; a < 3; ++a) {
            const double lo = opts.bounds[2 * a];
            const double hi = opts.bounds[2 * a + 1];
            const double sp = spacing[a];
            if (!(std::isfinite(lo) && std::isfinite(hi)) || hi < lo || !(sp > 0.0)) {
                error = QStringLiteral("Invalid 3D bounding box bounds on axis %1.").arg(a);
                return false;
            }
            const double eps = 1.0e-5;
            const int i0 = static_cast<int>(std::ceil((lo - origin[a]) / sp - eps));
            const int i1 = static_cast<int>(std::floor((hi - origin[a]) / sp + eps));
            const int c0 = std::max(ext[2 * a], i0);
            const int c1 = std::min(ext[2 * a + 1], i1);
            if (c0 > c1) {
                error = QStringLiteral("The 3D bounding box does not intersect the flow domain.");
                return false;
            }
            outVoi[2 * a] = c0;
            outVoi[2 * a + 1] = c1;
        }
    }

    const int stride = std::max(1, opts.stride);
    for (int a = 0; a < 3; ++a) {
        outDims[a] = (outVoi[2 * a + 1] - outVoi[2 * a]) / stride + 1;
        if (outDims[a] <= 0) {
            error = QStringLiteral("Cropped region contains zero grid points.");
            return false;
        }
    }
    return true;
}

bool wantsArray(const QString& name, const FieldExportOptions& opts) {
    if (!opts.restrictSelectedFields && opts.selectedFields.isEmpty()) return true;
    for (const QString& s : opts.selectedFields) {
        if (s.compare(name, Qt::CaseInsensitive) == 0) return true;
    }
    if (opts.computeVorticity && name.compare(QStringLiteral("Vorticity"), Qt::CaseInsensitive) == 0) return true;
    if (opts.computeQCriterion && name.compare(QStringLiteral("Q-Criterion"), Qt::CaseInsensitive) == 0) return true;
    return false;
}

vtkSmartPointer<vtkImageData> extractImageSubVolume(vtkImageData* src,
                                                    const FieldExportOptions& opts,
                                                    QString& error) {
    int voi[6] = {0, 0, 0, 0, 0, 0};
    int outDims[3] = {0, 0, 0};
    if (!computeImageVoi(src, opts, voi, outDims, error)) {
        return nullptr;
    }

    int srcExt[6] = {0, 0, 0, 0, 0, 0};
    double srcOrigin[3] = {0.0, 0.0, 0.0};
    double srcSpacing[3] = {1.0, 1.0, 1.0};
    src->GetExtent(srcExt);
    src->GetOrigin(srcOrigin);
    src->GetSpacing(srcSpacing);

    const int stride = std::max(1, opts.stride);
    auto out = vtkSmartPointer<vtkImageData>::New();
    out->SetDimensions(outDims[0], outDims[1], outDims[2]);
    out->SetOrigin(srcOrigin[0] + static_cast<double>(voi[0]) * srcSpacing[0],
                   srcOrigin[1] + static_cast<double>(voi[2]) * srcSpacing[1],
                   srcOrigin[2] + static_cast<double>(voi[4]) * srcSpacing[2]);
    out->SetSpacing(srcSpacing[0] * static_cast<double>(stride),
                    srcSpacing[1] * static_cast<double>(stride),
                    srcSpacing[2] * static_cast<double>(stride));

    const vtkIdType srcNx = static_cast<vtkIdType>(srcExt[1] - srcExt[0] + 1);
    const vtkIdType srcNy = static_cast<vtkIdType>(srcExt[3] - srcExt[2] + 1);
    const vtkIdType srcPlane = srcNx * srcNy;
    const vtkIdType outPts = static_cast<vtkIdType>(outDims[0]) *
                             static_cast<vtkIdType>(outDims[1]) *
                             static_cast<vtkIdType>(outDims[2]);

    vtkPointData* srcPd = src->GetPointData();
    vtkPointData* dstPd = out->GetPointData();
    if (!srcPd) return out;

    const bool needVelocityForDerived = opts.computeVorticity || opts.computeQCriterion;
    for (int ai = 0; ai < srcPd->GetNumberOfArrays(); ++ai) {
        vtkDataArray* srcArr = srcPd->GetArray(ai);
        if (!srcArr || !srcArr->GetName()) continue;
        const QString arrName = QString::fromUtf8(srcArr->GetName());
        const bool keep = wantsArray(arrName, opts) ||
                          (needVelocityForDerived &&
                           (arrName.compare(QStringLiteral("velocity"), Qt::CaseInsensitive) == 0 ||
                            arrName.compare(QStringLiteral("u"), Qt::CaseInsensitive) == 0 ||
                            arrName.compare(QStringLiteral("u_avg"), Qt::CaseInsensitive) == 0));
        if (!keep) continue;

        vtkSmartPointer<vtkDataArray> dstArr;
        dstArr.TakeReference(srcArr->NewInstance());
        dstArr->SetName(srcArr->GetName());
        const int nComp = srcArr->GetNumberOfComponents();
        dstArr->SetNumberOfComponents(nComp);
        dstArr->SetNumberOfTuples(outPts);

        const int elemBytes = srcArr->GetDataTypeSize();
        const auto* srcRaw = static_cast<const unsigned char*>(srcArr->GetVoidPointer(0));
        auto* dstRaw = static_cast<unsigned char*>(dstArr->GetVoidPointer(0));
        const std::size_t tupleBytes = static_cast<std::size_t>(nComp) * static_cast<std::size_t>(elemBytes);

        vtkIdType dstIdx = 0;
        for (int oz = 0; oz < outDims[2]; ++oz) {
            const vtkIdType sz = static_cast<vtkIdType>(voi[4] + oz * stride - srcExt[4]);
            const vtkIdType zOff = sz * srcPlane;
            for (int oy = 0; oy < outDims[1]; ++oy) {
                const vtkIdType sy = static_cast<vtkIdType>(voi[2] + oy * stride - srcExt[2]);
                const vtkIdType rowOff = zOff + sy * srcNx;
                if (stride == 1 && srcRaw && dstRaw && tupleBytes > 0) {
                    const vtkIdType sx0 = static_cast<vtkIdType>(voi[0] - srcExt[0]);
                    const std::size_t rowBytes = static_cast<std::size_t>(outDims[0]) * tupleBytes;
                    std::memcpy(dstRaw + static_cast<std::size_t>(dstIdx) * tupleBytes,
                                srcRaw + static_cast<std::size_t>(rowOff + sx0) * tupleBytes,
                                rowBytes);
                    dstIdx += outDims[0];
                } else {
                    for (int ox = 0; ox < outDims[0]; ++ox) {
                        const vtkIdType sx = static_cast<vtkIdType>(voi[0] + ox * stride - srcExt[0]);
                        const vtkIdType sIdx = rowOff + sx;
                        if (srcRaw && dstRaw && tupleBytes > 0) {
                            std::memcpy(dstRaw + static_cast<std::size_t>(dstIdx) * tupleBytes,
                                        srcRaw + static_cast<std::size_t>(sIdx) * tupleBytes,
                                        tupleBytes);
                        } else {
                            dstArr->SetTuple(dstIdx, srcArr->GetTuple(sIdx));
                        }
                        ++dstIdx;
                    }
                }
            }
        }
        dstPd->AddArray(dstArr);
    }

    return out;
}

void pruneUnselectedPointArrays(vtkDataSet* ds, const FieldExportOptions& opts) {
    if (!ds || (!opts.restrictSelectedFields && opts.selectedFields.isEmpty())) return;
    vtkPointData* pd = ds->GetPointData();
    if (!pd) return;
    QStringList toRemove;
    for (int i = 0; i < pd->GetNumberOfArrays(); ++i) {
        vtkDataArray* a = pd->GetArray(i);
        if (!a || !a->GetName()) continue;
        const QString name = QString::fromUtf8(a->GetName());
        if (!wantsArray(name, opts)) {
            toRemove.append(name);
        }
    }
    for (const QString& rm : toRemove) {
        pd->RemoveArray(rm.toUtf8().constData());
    }
}

bool writeCsvDataSet(vtkDataSet* ds, const QString& path, QString& error) {
    if (!ds) {
        error = QStringLiteral("No dataset available for CSV export.");
        return false;
    }
    const vtkIdType nPts = ds->GetNumberOfPoints();
    if (nPts <= 0) {
        error = QStringLiteral("Selected 3D bounding box contains zero points.");
        return false;
    }
    QFileInfo fi(path);
    QDir().mkpath(fi.absolutePath());
    QSaveFile file(path);
    if (!file.open(QIODevice::WriteOnly | QIODevice::Text)) {
        error = QStringLiteral("Cannot open '%1' for writing.").arg(path);
        return false;
    }
    QTextStream out(&file);
    out.setRealNumberNotation(QTextStream::SmartNotation);
    out.setRealNumberPrecision(8);

    vtkPointData* pd = ds->GetPointData();
    QVector<vtkDataArray*> arrays;
    out << "x,y,z";
    if (pd) {
        for (int i = 0; i < pd->GetNumberOfArrays(); ++i) {
            vtkDataArray* a = pd->GetArray(i);
            if (!a || !a->GetName()) continue;
            arrays.append(a);
            const QString name = QString::fromUtf8(a->GetName());
            const int nComp = a->GetNumberOfComponents();
            if (nComp == 1) {
                out << ',' << name;
            } else if (nComp == 3) {
                out << ',' << name << "_x," << name << "_y," << name << "_z";
            } else {
                for (int c = 0; c < nComp; ++c) {
                    out << ',' << name << '_' << c;
                }
            }
        }
    }
    out << '\n';

    double p[3] = {0.0, 0.0, 0.0};
    for (vtkIdType i = 0; i < nPts; ++i) {
        ds->GetPoint(i, p);
        out << p[0] << ',' << p[1] << ',' << p[2];
        for (vtkDataArray* a : arrays) {
            const int nComp = a->GetNumberOfComponents();
            for (int c = 0; c < nComp; ++c) {
                out << ',' << a->GetComponent(i, c);
            }
        }
        out << '\n';
    }
    if (!file.commit()) {
        error = QStringLiteral("Failed to commit CSV file '%1'.").arg(path);
        return false;
    }
    return true;
}

} // namespace

QString FieldExporter::formatExtension(const FieldExportFormat fmt) {
    switch (fmt) {
    case FieldExportFormat::Vti:       return QStringLiteral("vti");
    case FieldExportFormat::VtkLegacy: return QStringLiteral("vtk");
    case FieldExportFormat::Vtu:       return QStringLiteral("vtu");
    case FieldExportFormat::Csv:       return QStringLiteral("csv");
    }
    return QStringLiteral("vti");
}

QString FieldExporter::formatDisplayName(const FieldExportFormat fmt) {
    switch (fmt) {
    case FieldExportFormat::Vti:       return QStringLiteral("Compressed Structured Image (.vti)");
    case FieldExportFormat::VtkLegacy: return QStringLiteral("Standard Binary 3D Field (.vtk)");
    case FieldExportFormat::Vtu:       return QStringLiteral("Unstructured Volume (.vtu)");
    case FieldExportFormat::Csv:       return QStringLiteral("Tabular Data (.csv)");
    }
    return QStringLiteral("Compressed Structured Image (.vti)");
}

FieldExportEstimate FieldExporter::estimate(vtkDataSet* dataset, const FieldExportOptions& opts) {
    FieldExportEstimate est;
    if (!dataset) {
        est.message = QStringLiteral("No flow-field dataset loaded.");
        return est;
    }

    int bytesPerPoint = 0;
    if (auto* pd = dataset->GetPointData()) {
        for (int i = 0; i < pd->GetNumberOfArrays(); ++i) {
            vtkDataArray* a = pd->GetArray(i);
            if (!a || !a->GetName()) continue;
            if (wantsArray(QString::fromUtf8(a->GetName()), opts)) {
                bytesPerPoint += a->GetNumberOfComponents() * a->GetDataTypeSize();
            }
        }
    }
    if (opts.computeVorticity) bytesPerPoint += 12;
    if (opts.computeQCriterion) bytesPerPoint += 4;
    if (bytesPerPoint <= 0) bytesPerPoint = 16;

    if (auto* img = vtkImageData::SafeDownCast(dataset)) {
        int voi[6] = {0, 0, 0, 0, 0, 0};
        int dims[3] = {0, 0, 0};
        QString err;
        if (!computeImageVoi(img, opts, voi, dims, err)) {
            est.message = err;
            return est;
        }
        est.valid = true;
        est.structured = true;
        est.dimensions = {dims[0], dims[1], dims[2]};
        est.pointCount = static_cast<std::uint64_t>(dims[0]) *
                         static_cast<std::uint64_t>(dims[1]) *
                         static_cast<std::uint64_t>(dims[2]);
        const double rawMiB = static_cast<double>(est.pointCount) * static_cast<double>(bytesPerPoint) / (1024.0 * 1024.0);
        est.estimatedMiB = (opts.format == FieldExportFormat::Csv) ? (rawMiB * 3.2) : rawMiB;
        est.message = QStringLiteral("%1 x %2 x %3 (%4 points, ~%5 MiB)")
                          .arg(dims[0])
                          .arg(dims[1])
                          .arg(dims[2])
                          .arg(static_cast<qulonglong>(est.pointCount))
                          .arg(est.estimatedMiB, 0, 'f', est.estimatedMiB < 10.0 ? 2 : 1);
        return est;
    }

    est.valid = true;
    est.structured = false;
    est.pointCount = static_cast<std::uint64_t>(std::max<vtkIdType>(0, dataset->GetNumberOfPoints()));
    est.estimatedMiB = static_cast<double>(est.pointCount) * static_cast<double>(bytesPerPoint) / (1024.0 * 1024.0);
    est.message = QStringLiteral("%1 points (~%2 MiB)")
                      .arg(static_cast<qulonglong>(est.pointCount))
                      .arg(est.estimatedMiB, 0, 'f', est.estimatedMiB < 10.0 ? 2 : 1);
    return est;
}

vtkSmartPointer<vtkDataSet> FieldExporter::extractSubVolume(vtkDataSet* input,
                                                            const FieldExportOptions& opts,
                                                            QString& error) {
    if (!input) {
        error = QStringLiteral("No flow-field dataset loaded.");
        return nullptr;
    }

    vtkSmartPointer<vtkDataSet> sub;
    if (auto* img = vtkImageData::SafeDownCast(input)) {
        sub = extractImageSubVolume(img, opts, error);
        if (!sub) return nullptr;
    } else if (opts.useBoundingBox) {
        vtkNew<vtkBox> box;
        box->SetBounds(opts.bounds[0], opts.bounds[1],
                       opts.bounds[2], opts.bounds[3],
                       opts.bounds[4], opts.bounds[5]);
        vtkNew<vtkClipDataSet> clip;
        clip->SetInputData(input);
        clip->SetClipFunction(box);
        clip->InsideOutOn();
        clip->Update();
        sub = clip->GetOutput();
        if (!sub || sub->GetNumberOfPoints() <= 0) {
            error = QStringLiteral("The 3D bounding box contains zero points.");
            return nullptr;
        }
    } else {
        sub.TakeReference(input->NewInstance());
        sub->ShallowCopy(input);
    }

    if (opts.computeVorticity || opts.computeQCriterion) {
        const QString req = opts.computeQCriterion ? QStringLiteral("Q-Criterion") : QStringLiteral("Vorticity");
        sub = VtkSceneWidget::ensureDerivedFields(sub, req);
    }
    pruneUnselectedPointArrays(sub, opts);
    return sub;
}

bool FieldExporter::exportDataSet(vtkDataSet* input,
                                  const FieldExportOptions& opts,
                                  QString& summaryOut,
                                  QString& error) {
    if (opts.outputPath.trimmed().isEmpty()) {
        error = QStringLiteral("Output path is empty.");
        return false;
    }

    vtkSmartPointer<vtkDataSet> sub = extractSubVolume(input, opts, error);
    if (!sub) return false;

    const QFileInfo fi(opts.outputPath);
    QDir().mkpath(fi.absolutePath());
    const QByteArray pathUtf8 = opts.outputPath.toUtf8();

    if (opts.format == FieldExportFormat::Csv) {
        if (!writeCsvDataSet(sub, opts.outputPath, error)) return false;
    } else if (opts.format == FieldExportFormat::Vti) {
        if (auto* img = vtkImageData::SafeDownCast(sub)) {
            vtkNew<vtkXMLImageDataWriter> writer;
            writer->SetFileName(pathUtf8.constData());
            writer->SetInputData(img);
            writer->SetDataModeToAppended();
            writer->EncodeAppendedDataOff();
            writer->SetCompressorTypeToZLib();
            if (writer->Write() == 0) {
                error = QStringLiteral("Failed to write structured image file '%1'.").arg(opts.outputPath);
                return false;
            }
        } else {
            error = QStringLiteral("Compressed .vti export requires a structured image dataset; choose .vtu or .vtk instead.");
            return false;
        }
    } else if (opts.format == FieldExportFormat::Vtu) {
        vtkSmartPointer<vtkUnstructuredGrid> ug = vtkUnstructuredGrid::SafeDownCast(sub);
        if (!ug) {
            vtkNew<vtkBox> allBox;
            double b[6] = {0, 0, 0, 0, 0, 0};
            sub->GetBounds(b);
            allBox->SetBounds(b[0] - 1.0, b[1] + 1.0, b[2] - 1.0, b[3] + 1.0, b[4] - 1.0, b[5] + 1.0);
            vtkNew<vtkClipDataSet> toUg;
            toUg->SetInputData(sub);
            toUg->SetClipFunction(allBox);
            toUg->InsideOutOn();
            toUg->Update();
            ug = toUg->GetOutput();
        }
        vtkNew<vtkXMLUnstructuredGridWriter> writer;
        writer->SetFileName(pathUtf8.constData());
        writer->SetInputData(ug);
        writer->SetDataModeToAppended();
        writer->EncodeAppendedDataOff();
        writer->SetCompressorTypeToZLib();
        if (writer->Write() == 0) {
            error = QStringLiteral("Failed to write unstructured volume file '%1'.").arg(opts.outputPath);
            return false;
        }
    } else {
        vtkNew<vtkDataSetWriter> writer;
        writer->SetFileName(pathUtf8.constData());
        writer->SetInputData(sub);
        writer->SetFileTypeToBinary();
        if (writer->Write() == 0) {
            error = QStringLiteral("Failed to write binary flow-field file '%1'.").arg(opts.outputPath);
            return false;
        }
    }

    const QFileInfo outFi(opts.outputPath);
    const double mib = static_cast<double>(outFi.size()) / (1024.0 * 1024.0);
    summaryOut = QStringLiteral("Exported %1 (%2 points, %3 MiB)")
                     .arg(outFi.fileName())
                     .arg(static_cast<qulonglong>(sub->GetNumberOfPoints()))
                     .arg(mib, 0, 'f', mib < 10.0 ? 2 : 1);
    return true;
}

} // namespace coollbm::gui
