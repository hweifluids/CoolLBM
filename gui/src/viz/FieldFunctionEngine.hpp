#pragma once

#include "generic/deck.hpp"
#include "model/SimulationModel.hpp"

#include <QString>
#include <QStringList>
#include <QVector>

#include <vtkDataSet.h>
#include <vtkSmartPointer.h>

namespace coollbm::gui {

struct FieldReferenceParams {
    bool isSi = true;
    double rhoRef = 1.225;
    double uRef = 1.0;
    double cs = 1.0 / 1.7320508075688772;
    double cs2 = 1.0 / 3.0;
    double qInf = 0.6125;
};

class FieldFunctionEngine {
public:
    static FieldReferenceParams referenceParams(const coollbm::generic::CoolLBMDeck& deck);

    // Canonical built-in derived field names (shown alongside native dataset arrays).
    static QStringList builtinDerivedFieldNames();

    // Return user-facing physical unit string for a field name.
    static QString fieldUnit(const QString& fieldName,
                             const coollbm::generic::CoolLBMDeck& deck,
                             const QVector<UserFieldFunctionSpec>& userFns = {});

    // Validate a user mathematical expression without needing a dataset.
    static bool validateExpression(const QString& expression,
                                   QString& error,
                                   const QStringList& extraKnownFields = {});

    // Ensure `requestedField` exists as a point array on the returned dataset.
    // Handles native arrays, built-in physical derived fields, and custom user expressions.
    static vtkSmartPointer<vtkDataSet> ensureField(vtkDataSet* input,
                                                   const QString& requestedField,
                                                   const coollbm::generic::CoolLBMDeck& deck,
                                                   const QVector<UserFieldFunctionSpec>& userFns = {},
                                                   vtkDataSet* timeAverageDataset = nullptr,
                                                   QString* errorOut = nullptr);

    // Evaluate a custom math expression directly onto a cloned/shallow-copied dataset as `outputName`.
    static vtkSmartPointer<vtkDataSet> evaluateExpression(vtkDataSet* input,
                                                          const QString& expression,
                                                          const QString& outputName,
                                                          const coollbm::generic::CoolLBMDeck& deck,
                                                          QString& error);

    // Compute exact solution difference dataset (A - B) with automatic grid probing if grids differ.
    // Produces delta_velocity, delta_speed, delta_rho, delta_pressure, and delta_temperature (when present).
    static vtkSmartPointer<vtkDataSet> computeDifferenceDataset(vtkDataSet* datasetA,
                                                                vtkDataSet* datasetB,
                                                                const coollbm::generic::CoolLBMDeck& deck,
                                                                QString& error);

    // Helper: find primary 3-component velocity array on a dataset.
    static QString findVelocityArrayName(vtkDataSet* ds);

    // Helper: find density array on a dataset.
    static QString findDensityArrayName(vtkDataSet* ds);

    // Helper: find temperature array on a dataset.
    static QString findTemperatureArrayName(vtkDataSet* ds);
};

} // namespace coollbm::gui
