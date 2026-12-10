#pragma once

#include <QString>
#include <QStringList>

#include <vtkDataSet.h>
#include <vtkSmartPointer.h>

#include <array>
#include <cstdint>

namespace coollbm::gui {

enum class FieldExportFormat {
    Vti,       // Compressed XML VTK ImageData (.vti)
    VtkLegacy, // Classic Binary VTK (.vtk)
    Vtu,       // Compressed XML VTK Unstructured Grid (.vtu)
    Csv        // Delimited coordinate + field table (.csv)
};

struct FieldExportOptions {
    FieldExportFormat format = FieldExportFormat::Vti;
    QString outputPath;          // File path for single frame, or directory for all-frames export
    bool exportAllFrames = false;
    bool useBoundingBox = false;
    std::array<double, 6> bounds = {0.0, 1.0, 0.0, 1.0, 0.0, 1.0}; // xmin, xmax, ymin, ymax, zmin, zmax
    int stride = 1;              // >= 1 uniform sub-sampling on structured grids
    QStringList selectedFields;      // Empty = all point arrays unless restrictSelectedFields is true
    bool restrictSelectedFields = false;
    bool computeVorticity = false;
    bool computeQCriterion = false;
};

struct FieldExportEstimate {
    bool valid = false;
    bool structured = false;
    std::array<int, 3> dimensions = {0, 0, 0};
    std::uint64_t pointCount = 0u;
    double estimatedMiB = 0.0;
    QString message;
};

class FieldExporter {
public:
    static QString formatExtension(FieldExportFormat fmt);
    static QString formatDisplayName(FieldExportFormat fmt);

    static FieldExportEstimate estimate(vtkDataSet* dataset, const FieldExportOptions& opts);

    static vtkSmartPointer<vtkDataSet> extractSubVolume(vtkDataSet* input,
                                                        const FieldExportOptions& opts,
                                                        QString& error);

    static bool exportDataSet(vtkDataSet* input,
                              const FieldExportOptions& opts,
                              QString& summaryOut,
                              QString& error);
};

} // namespace coollbm::gui
