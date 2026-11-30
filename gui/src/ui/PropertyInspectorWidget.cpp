#include "PropertyInspectorWidget.hpp"

#include "viz/ColorMapCatalog.hpp"

#include <QCheckBox>
#include <QColorDialog>
#include <QComboBox>
#include <QDoubleSpinBox>
#include <QFileDialog>
#include <QFormLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QLineEdit>
#include <QListWidget>
#include <QPlainTextEdit>
#include <QPushButton>
#include <QSpinBox>
#include <QTableWidget>
#include <QUuid>

#include <cmath>

namespace coollbm::gui {

namespace {

QDoubleSpinBox* makeDoubleSpin(double val, double lo, double hi, int decimals, double step, QWidget* parent) {
    auto* s = new QDoubleSpinBox(parent);
    s->setRange(lo, hi);
    s->setDecimals(decimals);
    s->setSingleStep(step);
    s->setValue(val);
    return s;
}

QSpinBox* makeIntSpin(int val, int lo, int hi, QWidget* parent) {
    auto* s = new QSpinBox(parent);
    s->setRange(lo, hi);
    s->setValue(val);
    return s;
}

QWidget* makeVec3Row(const std::array<double, 3>& val,
                     double lo,
                     double hi,
                     int decimals,
                     double step,
                     QWidget* parent,
                     std::function<void(std::array<double, 3>)> onChanged) {
    auto* w = new QWidget(parent);
    auto* h = new QHBoxLayout(w);
    h->setContentsMargins(0, 0, 0, 0);
    h->setSpacing(4);
    auto* sx = makeDoubleSpin(val[0], lo, hi, decimals, step, w);
    auto* sy = makeDoubleSpin(val[1], lo, hi, decimals, step, w);
    auto* sz = makeDoubleSpin(val[2], lo, hi, decimals, step, w);
    h->addWidget(sx);
    h->addWidget(sy);
    h->addWidget(sz);
    auto emitVec = [sx, sy, sz, onChanged]() {
        onChanged({sx->value(), sy->value(), sz->value()});
    };
    QObject::connect(sx, &QDoubleSpinBox::editingFinished, emitVec);
    QObject::connect(sy, &QDoubleSpinBox::editingFinished, emitVec);
    QObject::connect(sz, &QDoubleSpinBox::editingFinished, emitVec);
    return w;
}

QGroupBox* makeGroup(const QString& title, QVBoxLayout* parentLay, QFormLayout*& formOut) {
    auto* box = new QGroupBox(title);
    formOut = new QFormLayout(box);
    formOut->setContentsMargins(8, 12, 8, 8);
    formOut->setSpacing(6);
    formOut->setFieldGrowthPolicy(QFormLayout::ExpandingFieldsGrow);
    parentLay->addWidget(box);
    return box;
}

} // namespace

PropertyInspectorWidget::PropertyInspectorWidget(QWidget* parent)
    : QWidget(parent) {
    auto* root = new QVBoxLayout(this);
    root->setContentsMargins(6, 6, 6, 6);
    root->setSpacing(6);

    headerTitle_ = new QLabel(QStringLiteral("Properties"), this);
    headerTitle_->setStyleSheet(QStringLiteral("font-weight: 700; font-size: 13px;"));
    headerSubtitle_ = new QLabel(QStringLiteral("Select a node in the Simulation Tree"), this);
    headerSubtitle_->setObjectName(QStringLiteral("mutedLabel"));
    headerSubtitle_->setWordWrap(true);
    root->addWidget(headerTitle_);
    root->addWidget(headerSubtitle_);

    scrollArea_ = new QScrollArea(this);
    scrollArea_->setWidgetResizable(true);
    scrollArea_->setFrameShape(QFrame::NoFrame);
    bodyWidget_ = new QWidget(scrollArea_);
    bodyLayout_ = new QVBoxLayout(bodyWidget_);
    bodyLayout_->setContentsMargins(0, 0, 4, 0);
    bodyLayout_->setSpacing(8);
    scrollArea_->setWidget(bodyWidget_);
    root->addWidget(scrollArea_, 1);
}

void PropertyInspectorWidget::setContextData(const QVector<LoadedFieldInfo>& fields,
                                             const QVector<DiscoveredPlugin>& plugins) {
    availableFields_ = fields;
    discoveredPlugins_ = plugins;
}

void PropertyInspectorWidget::clearBody() {
    while (QLayoutItem* item = bodyLayout_->takeAt(0)) {
        if (auto* w = item->widget()) {
            w->deleteLater();
        }
        delete item;
    }
}

void PropertyInspectorWidget::inspectNode(const QString& nodeKey, const SimulationModel& model) {
    currentNodeKey_ = nodeKey;
    model_ = model;
    clearBody();

    auto commit = [this](const SimulationModel& next, const QString& desc, bool preview = true, bool derived = false) {
        model_ = next;
        emit modelEdited(next, desc, preview, derived);
    };

    if (nodeKey == QStringLiteral("sim.root") || nodeKey == QStringLiteral("monitors.diagnostics") ||
        nodeKey == QStringLiteral("monitors.root") || nodeKey.isEmpty()) {
        headerTitle_->setText(QStringLiteral("Simulation Overview & Diagnostics"));
        headerSubtitle_->setText(QStringLiteral("Live CoolLBM grid resolution, dimensionless numbers, VRAM estimate, and validation status."));

        QFormLayout* form = nullptr;
        makeGroup(QStringLiteral("Case Metadata"), bodyLayout_, form);
        auto* caseEdit = new QLineEdit(QString::fromStdString(model_.deck.case_name));
        connect(caseEdit, &QLineEdit::editingFinished, this, [this, caseEdit, commit]() {
            if (caseEdit->text().toStdString() == model_.deck.case_name) return;
            SimulationModel next = model_;
            next.deck.case_name = caseEdit->text().trimmed().toStdString();
            commit(next, QStringLiteral("Rename Case"), false, false);
        });
        form->addRow(QStringLiteral("Case Name"), caseEdit);

        auto* notesEdit = new QPlainTextEdit(model_.notes);
        notesEdit->setMaximumHeight(68);
        connect(notesEdit, &QPlainTextEdit::textChanged, this, [this, notesEdit, commit]() {
            if (notesEdit->toPlainText() == model_.notes) return;
            SimulationModel next = model_;
            next.notes = notesEdit->toPlainText();
            commit(next, QStringLiteral("Edit Case Notes"), false, false);
        });
        form->addRow(QStringLiteral("Engineering Notes"), notesEdit);

        const SimulationDiagnostics d = model_.computeDiagnostics();
        QFormLayout* dform = nullptr;
        makeGroup(QStringLiteral("Resolved Solver Diagnostics"), bodyLayout_, dform);
        auto* statusLbl = new QLabel(d.valid ? QStringLiteral("VALID") : QStringLiteral("INVALID: %1").arg(d.errorMessage));
        statusLbl->setWordWrap(true);
        statusLbl->setStyleSheet(QStringLiteral("font-weight: 700; color: %1;").arg(d.valid ? QStringLiteral("#1f9d63") : QStringLiteral("#d83b3b")));
        dform->addRow(QStringLiteral("Status"), statusLbl);
        dform->addRow(QStringLiteral("Base Grid"), new QLabel(QStringLiteral("%1 x %2 x %3 (%4 cells)")
                                                                 .arg(d.grid[0]).arg(d.grid[1]).arg(d.grid[2])
                                                                 .arg(static_cast<qulonglong>(d.baseCells))));
        dform->addRow(QStringLiteral("Total Nested Cells"), new QLabel(QString::number(static_cast<qulonglong>(d.totalNestedCells))));
        dform->addRow(QStringLiteral("Cell Size / Time Step"), new QLabel(QStringLiteral("dx = %1,  dt = %2").arg(d.dx, 0, 'g', 6).arg(d.dt, 0, 'g', 6)));
        dform->addRow(QStringLiteral("Total Steps"), new QLabel(QString::number(static_cast<qulonglong>(d.steps))));
        dform->addRow(QStringLiteral("Relaxation Time tau"), new QLabel(QString::number(d.tau, 'f', 5)));
        dform->addRow(QStringLiteral("Lattice Mach Number"), new QLabel(QString::number(d.mach, 'f', 4)));
        dform->addRow(QStringLiteral("Reynolds Number"), new QLabel(QString::number(d.reynolds, 'g', 5)));
        dform->addRow(QStringLiteral("Est. VRAM / GPU"), new QLabel(QStringLiteral("~%1 MiB (%2 GPU rank(s))")
                                                                        .arg(d.estimatedVramMiBPerGpu, 0, 'f', 1).arg(d.totalGpus)));
        if (!d.warnings.isEmpty()) {
            auto* warnLbl = new QLabel(d.warnings.join('\n'));
            warnLbl->setWordWrap(true);
            warnLbl->setStyleSheet(QStringLiteral("color: #d98218; font-weight: 600;"));
            dform->addRow(QStringLiteral("Warnings"), warnLbl);
        }
    } else if (nodeKey == QStringLiteral("continua.units")) {
        headerTitle_->setText(QStringLiteral("Units & Reference Scales"));
        headerSubtitle_->setText(QStringLiteral("Configure SI physical scaling or dimensionless lattice units."));
        QFormLayout* form = nullptr;
        makeGroup(QStringLiteral("[units]"), bodyLayout_, form);

        auto* modeCombo = new QComboBox();
        modeCombo->addItems({QStringLiteral("si"), QStringLiteral("lattice")});
        modeCombo->setCurrentIndex(model_.deck.unit_mode == coollbm::generic::UnitMode::SI ? 0 : 1);
        connect(modeCombo, &QComboBox::currentIndexChanged, this, [this, commit](int idx) {
            SimulationModel next = model_;
            next.deck.unit_mode = (idx == 0) ? coollbm::generic::UnitMode::SI : coollbm::generic::UnitMode::Lattice;
            commit(next, QStringLiteral("Change Unit Mode"), true, false);
        });
        form->addRow(QStringLiteral("Unit Mode"), modeCombo);

        auto* refU = makeDoubleSpin(model_.deck.reference_velocity, 1.0e-6, 1.0e5, 5, 0.1, this);
        connect(refU, &QDoubleSpinBox::editingFinished, this, [this, refU, commit]() {
            SimulationModel next = model_;
            next.deck.reference_velocity = refU->value();
            commit(next, QStringLiteral("Change Reference Velocity"), false, false);
        });
        form->addRow(QStringLiteral("Reference Velocity (m/s)"), refU);

        auto* lbmU = makeDoubleSpin(model_.deck.lbm_reference_velocity, 1.0e-4, 0.35, 4, 0.01, this);
        connect(lbmU, &QDoubleSpinBox::editingFinished, this, [this, lbmU, commit]() {
            SimulationModel next = model_;
            next.deck.lbm_reference_velocity = lbmU->value();
            commit(next, QStringLiteral("Change LBM Reference Velocity"), false, false);
        });
        form->addRow(QStringLiteral("LBM Reference Velocity"), lbmU);

        auto* rho = makeDoubleSpin(model_.deck.density, 1.0e-4, 50000.0, 4, 0.1, this);
        connect(rho, &QDoubleSpinBox::editingFinished, this, [this, rho, commit]() {
            SimulationModel next = model_;
            next.deck.density = rho->value();
            commit(next, QStringLiteral("Change Reference Density"), false, false);
        });
        form->addRow(QStringLiteral("Density (kg/m^3)"), rho);

        auto* refT = makeDoubleSpin(model_.deck.reference_temperature, 0.0, 10000.0, 2, 1.0, this);
        connect(refT, &QDoubleSpinBox::editingFinished, this, [this, refT, commit]() {
            SimulationModel next = model_;
            next.deck.reference_temperature = refT->value();
            commit(next, QStringLiteral("Change Reference Temperature"), false, false);
        });
        form->addRow(QStringLiteral("Reference Temperature (K)"), refT);

        auto* tScale = makeDoubleSpin(model_.deck.temperature_scale, 1.0e-4, 1.0e5, 4, 0.1, this);
        connect(tScale, &QDoubleSpinBox::editingFinished, this, [this, tScale, commit]() {
            SimulationModel next = model_;
            next.deck.temperature_scale = tScale->value();
            commit(next, QStringLiteral("Change Temperature Scale"), false, false);
        });
        form->addRow(QStringLiteral("Temperature Scale"), tScale);
    } else if (nodeKey == QStringLiteral("continua.domain")) {
        headerTitle_->setText(QStringLiteral("Domain & Multi-GPU Split"));
        headerSubtitle_->setText(QStringLiteral("Define physical size + cell size or explicit lattice resolution, plus MPI GPU topology."));
        QFormLayout* form = nullptr;
        makeGroup(QStringLiteral("[domain]"), bodyLayout_, form);

        auto* useSizeChk = new QCheckBox(QStringLiteral("Specify Physical Size + Cell Size (dx)"));
        useSizeChk->setChecked(model_.deck.has_size);
        connect(useSizeChk, &QCheckBox::toggled, this, [this, commit](bool on) {
            SimulationModel next = model_;
            next.deck.has_size = on;
            next.deck.has_resolution = !on;
            if (on && next.deck.cell_size <= 0.0) next.deck.cell_size = next.deck.resolved_dx;
            commit(next, QStringLiteral("Toggle Domain Sizing Mode"), true, false);
        });
        form->addRow(useSizeChk);

        form->addRow(QStringLiteral("Origin (x,y,z)"),
                     makeVec3Row(model_.deck.origin, -1e6, 1e6, 4, 0.1, this, [this, commit](auto v) {
                         SimulationModel next = model_;
                         next.deck.origin = v;
                         commit(next, QStringLiteral("Change Domain Origin"), true, false);
                     }));

        form->addRow(QStringLiteral("Physical Size (Lx,Ly,Lz)"),
                     makeVec3Row(model_.deck.size, 1e-4, 1e6, 4, 0.1, this, [this, commit](auto v) {
                         SimulationModel next = model_;
                         next.deck.size = v;
                         next.deck.has_size = true;
                         commit(next, QStringLiteral("Change Domain Size"), true, false);
                     }));

        auto* dxSpin = makeDoubleSpin(model_.deck.cell_size > 0.0 ? model_.deck.cell_size : model_.deck.resolved_dx,
                                      1e-5, 1e4, 5, 0.01, this);
        connect(dxSpin, &QDoubleSpinBox::editingFinished, this, [this, dxSpin, commit]() {
            SimulationModel next = model_;
            next.deck.cell_size = dxSpin->value();
            commit(next, QStringLiteral("Change Cell Size dx"), true, false);
        });
        form->addRow(QStringLiteral("Cell Size dx"), dxSpin);

        auto* resRow = new QWidget(this);
        auto* rh = new QHBoxLayout(resRow);
        rh->setContentsMargins(0, 0, 0, 0);
        auto* nx = makeIntSpin(static_cast<int>(model_.deck.resolution[0] ? model_.deck.resolution[0] : model_.deck.resolved_grid[0]), 4, 4096, resRow);
        auto* ny = makeIntSpin(static_cast<int>(model_.deck.resolution[1] ? model_.deck.resolution[1] : model_.deck.resolved_grid[1]), 4, 4096, resRow);
        auto* nz = makeIntSpin(static_cast<int>(model_.deck.resolution[2] ? model_.deck.resolution[2] : model_.deck.resolved_grid[2]), 4, 4096, resRow);
        rh->addWidget(nx); rh->addWidget(ny); rh->addWidget(nz);
        auto onRes = [this, nx, ny, nz, commit]() {
            SimulationModel next = model_;
            next.deck.has_resolution = true;
            next.deck.has_size = false;
            next.deck.resolution = {static_cast<std::uint32_t>(nx->value()),
                                    static_cast<std::uint32_t>(ny->value()),
                                    static_cast<std::uint32_t>(nz->value())};
            commit(next, QStringLiteral("Change Grid Resolution"), true, false);
        };
        connect(nx, &QSpinBox::editingFinished, onRes);
        connect(ny, &QSpinBox::editingFinished, onRes);
        connect(nz, &QSpinBox::editingFinished, onRes);
        form->addRow(QStringLiteral("Explicit Resolution (Nx,Ny,Nz)"), resRow);

        auto* gpuRow = new QWidget(this);
        auto* gh = new QHBoxLayout(gpuRow);
        gh->setContentsMargins(0, 0, 0, 0);
        auto* gx = makeIntSpin(static_cast<int>(model_.deck.gpu_split[0]), 1, 64, gpuRow);
        auto* gy = makeIntSpin(static_cast<int>(model_.deck.gpu_split[1]), 1, 64, gpuRow);
        auto* gz = makeIntSpin(static_cast<int>(model_.deck.gpu_split[2]), 1, 64, gpuRow);
        gh->addWidget(gx); gh->addWidget(gy); gh->addWidget(gz);
        auto onGpu = [this, gx, gy, gz, commit]() {
            SimulationModel next = model_;
            next.deck.gpu_split = {static_cast<std::uint32_t>(gx->value()),
                                   static_cast<std::uint32_t>(gy->value()),
                                   static_cast<std::uint32_t>(gz->value())};
            commit(next, QStringLiteral("Change GPU Split"), false, false);
        };
        connect(gx, &QSpinBox::editingFinished, onGpu);
        connect(gy, &QSpinBox::editingFinished, onGpu);
        connect(gz, &QSpinBox::editingFinished, onGpu);
        form->addRow(QStringLiteral("Multi-GPU MPI Split (X,Y,Z)"), gpuRow);
    } else if (nodeKey == QStringLiteral("continua.lattice")) {
        headerTitle_->setText(QStringLiteral("Lattice Velocity Set & DDF Precision"));
        headerSubtitle_->setText(QStringLiteral("Select D3Q19 / D3Q27 momentum stencil, FP32 / FP16C storage, and optional thermal D3Q7."));
        QFormLayout* form = nullptr;
        makeGroup(QStringLiteral("[lattice]"), bodyLayout_, form);

        auto* velSet = new QComboBox();
        velSet->addItems({QStringLiteral("D3Q19"), QStringLiteral("D3Q27")});
        velSet->setCurrentIndex(model_.deck.velocity_set == Momentum_Lattice::Q27 ? 1 : 0);
        connect(velSet, &QComboBox::currentIndexChanged, this, [this, commit](int idx) {
            SimulationModel next = model_;
            next.deck.velocity_set = (idx == 1) ? Momentum_Lattice::Q27 : Momentum_Lattice::Q19;
            commit(next, QStringLiteral("Change Velocity Set"), false, false);
        });
        form->addRow(QStringLiteral("Velocity Set"), velSet);

        auto* ddf = new QComboBox();
        ddf->addItems({QStringLiteral("FP32"), QStringLiteral("FP16S"), QStringLiteral("FP16C")});
        ddf->setCurrentIndex(model_.deck.ddf_storage == DDF_Storage::FP32 ? 0
                               : (model_.deck.ddf_storage == DDF_Storage::FP16S ? 1 : 2));
        connect(ddf, &QComboBox::currentIndexChanged, this, [this, commit](int idx) {
            SimulationModel next = model_;
            next.deck.ddf_storage = (idx == 0) ? DDF_Storage::FP32
                                               : (idx == 1 ? DDF_Storage::FP16S : DDF_Storage::FP16C);
            commit(next, QStringLiteral("Change DDF Storage Precision"), false, false);
        });
        form->addRow(QStringLiteral("DDF Storage Precision"), ddf);

        auto* thermalChk = new QCheckBox(QStringLiteral("Enable Thermal Energy Transport (D3Q7)"));
        thermalChk->setChecked(model_.deck.thermal_enabled);
        connect(thermalChk, &QCheckBox::toggled, this, [this, commit](bool on) {
            SimulationModel next = model_;
            next.deck.thermal_enabled = on;
            commit(next, QStringLiteral("Toggle Thermal Transport"), false, false);
        });
        form->addRow(thermalChk);
    } else if (nodeKey == QStringLiteral("continua.nesting")) {
        headerTitle_->setText(QStringLiteral("Vertical Grid Nesting"));
        headerSubtitle_->setText(QStringLiteral("Configure 2:1 multi-level Z refinement interfaces (live cyan planes in 3D Scene)."));
        QFormLayout* form = nullptr;
        makeGroup(QStringLiteral("[nesting]"), bodyLayout_, form);

        auto* en = new QCheckBox(QStringLiteral("Enable Vertical Nesting"));
        en->setChecked(model_.deck.nesting_enabled);
        connect(en, &QCheckBox::toggled, this, [this, commit](bool on) {
            SimulationModel next = model_;
            next.deck.nesting_enabled = on;
            commit(next, QStringLiteral("Toggle Vertical Nesting"), true, false);
        });
        form->addRow(en);

        QStringList zParts;
        for (double z : model_.deck.nesting_z_interfaces) zParts << QString::number(z, 'g', 6);
        auto* zEdit = new QLineEdit(zParts.join(QStringLiteral(", ")));
        zEdit->setPlaceholderText(QStringLiteral("e.g. 0.4, 0.8"));
        connect(zEdit, &QLineEdit::editingFinished, this, [this, zEdit, commit]() {
            SimulationModel next = model_;
            next.deck.nesting_z_interfaces.clear();
            for (const QString& tok : zEdit->text().split(',', Qt::SkipEmptyParts)) {
                bool ok = false;
                const double v = tok.trimmed().toDouble(&ok);
                if (ok && v > 0.0) next.deck.nesting_z_interfaces.push_back(v);
            }
            commit(next, QStringLiteral("Edit Nesting Z Interfaces"), true, false);
        });
        form->addRow(QStringLiteral("Z Interfaces (comma-separated)"), zEdit);
    } else if (nodeKey == QStringLiteral("continua.physics")) {
        headerTitle_->setText(QStringLiteral("Fluid & Thermal Physics"));
        headerSubtitle_->setText(QStringLiteral("Kinematic viscosity, thermal diffusivity, body force, Coriolis rotation, and buoyancy."));
        QFormLayout* form = nullptr;
        makeGroup(QStringLiteral("[physics]"), bodyLayout_, form);

        auto* nu = makeDoubleSpin(model_.deck.kinematic_viscosity, 1e-8, 100.0, 7, 1e-5, this);
        connect(nu, &QDoubleSpinBox::editingFinished, this, [this, nu, commit]() {
            SimulationModel next = model_;
            next.deck.kinematic_viscosity = nu->value();
            commit(next, QStringLiteral("Change Kinematic Viscosity"), false, false);
        });
        form->addRow(QStringLiteral("Kinematic Viscosity nu"), nu);

        auto* alpha = makeDoubleSpin(model_.deck.thermal_diffusivity, 1e-8, 100.0, 7, 1e-5, this);
        connect(alpha, &QDoubleSpinBox::editingFinished, this, [this, alpha, commit]() {
            SimulationModel next = model_;
            next.deck.thermal_diffusivity = alpha->value();
            commit(next, QStringLiteral("Change Thermal Diffusivity"), false, false);
        });
        form->addRow(QStringLiteral("Thermal Diffusivity alpha"), alpha);

        form->addRow(QStringLiteral("Body Force (fx,fy,fz)"),
                     makeVec3Row(model_.deck.body_force, -1e4, 1e4, 6, 0.01, this, [this, commit](auto v) {
                         SimulationModel next = model_;
                         next.deck.body_force = v;
                         commit(next, QStringLiteral("Change Body Force"), false, false);
                     }));

        form->addRow(QStringLiteral("Rotation Omega (rad/s)"),
                     makeVec3Row(model_.deck.rotation, -1e3, 1e3, 6, 1e-4, this, [this, commit](auto v) {
                         SimulationModel next = model_;
                         next.deck.rotation = v;
                         commit(next, QStringLiteral("Change Coriolis Rotation"), false, false);
                     }));

        auto* buoy = new QCheckBox(QStringLiteral("Enable Boussinesq Buoyancy"));
        buoy->setChecked(model_.deck.buoyancy);
        connect(buoy, &QCheckBox::toggled, this, [this, commit](bool on) {
            SimulationModel next = model_;
            next.deck.buoyancy = on;
            commit(next, QStringLiteral("Toggle Buoyancy"), false, false);
        });
        form->addRow(buoy);

        form->addRow(QStringLiteral("Gravity (gx,gy,gz)"),
                     makeVec3Row(model_.deck.gravity, -1e3, 1e3, 4, 0.1, this, [this, commit](auto v) {
                         SimulationModel next = model_;
                         next.deck.gravity = v;
                         commit(next, QStringLiteral("Change Gravity Vector"), false, false);
                     }));

        auto* beta = makeDoubleSpin(model_.deck.thermal_expansion, 0.0, 10.0, 6, 1e-4, this);
        connect(beta, &QDoubleSpinBox::editingFinished, this, [this, beta, commit]() {
            SimulationModel next = model_;
            next.deck.thermal_expansion = beta->value();
            commit(next, QStringLiteral("Change Thermal Expansion"), false, false);
        });
        form->addRow(QStringLiteral("Thermal Expansion beta"), beta);
    } else if (nodeKey == QStringLiteral("continua.sgs")) {
        headerTitle_->setText(QStringLiteral("SGS Turbulence Model (Smagorinsky-Lilly LES)"));
        headerSubtitle_->setText(QStringLiteral("Subgrid eddy-viscosity Smagorinsky-Lilly closure and scalar turbulent Prandtl coupling."));
        QFormLayout* form = nullptr;
        makeGroup(QStringLiteral("[physics.sgs]"), bodyLayout_, form);

        auto* en = new QCheckBox(QStringLiteral("Enable Smagorinsky-Lilly SGS LES"));
        en->setChecked(model_.deck.sgs.enabled);
        connect(en, &QCheckBox::toggled, this, [this, commit](bool on) {
            SimulationModel next = model_;
            next.deck.sgs.enabled = on;
            commit(next, QStringLiteral("Toggle SGS LES"), false, false);
        });
        form->addRow(en);

        auto* cs = makeDoubleSpin(model_.deck.sgs.smagorinsky_constant, 0.0, 1.0, 4, 0.01, this);
        connect(cs, &QDoubleSpinBox::editingFinished, this, [this, cs, commit]() {
            SimulationModel next = model_;
            next.deck.sgs.smagorinsky_constant = static_cast<float>(cs->value());
            commit(next, QStringLiteral("Change Smagorinsky Constant"), false, false);
        });
        form->addRow(QStringLiteral("Smagorinsky Cs"), cs);

        auto* prt = makeDoubleSpin(model_.deck.sgs.turbulent_prandtl, 0.1, 5.0, 3, 0.05, this);
        connect(prt, &QDoubleSpinBox::editingFinished, this, [this, prt, commit]() {
            SimulationModel next = model_;
            next.deck.sgs.turbulent_prandtl = static_cast<float>(prt->value());
            commit(next, QStringLiteral("Change Turbulent Prandtl Number"), false, false);
        });
        form->addRow(QStringLiteral("Turbulent Prandtl Pr_t"), prt);

        auto* scChk = new QCheckBox(QStringLiteral("Couple Eddy Diffusivity to Thermal Scalar"));
        scChk->setChecked(model_.deck.sgs.scalar_coupling);
        connect(scChk, &QCheckBox::toggled, this, [this, commit](bool on) {
            SimulationModel next = model_;
            next.deck.sgs.scalar_coupling = on;
            commit(next, QStringLiteral("Toggle SGS Scalar Coupling"), false, false);
        });
        form->addRow(scChk);
    } else if (nodeKey == QStringLiteral("continua.wall")) {
        headerTitle_->setText(QStringLiteral("Equilibrium Wall Model"));
        headerSubtitle_->setText(QStringLiteral("Log-law wall stress model for ground, obstacle/building, and SurfaceIBM walls."));
        QFormLayout* form = nullptr;
        makeGroup(QStringLiteral("[physics.wall_model]"), bodyLayout_, form);

        auto* en = new QCheckBox(QStringLiteral("Enable Equilibrium Wall Model"));
        en->setChecked(model_.deck.wall_model.enabled);
        connect(en, &QCheckBox::toggled, this, [this, commit](bool on) {
            SimulationModel next = model_;
            next.deck.wall_model.enabled = on;
            commit(next, QStringLiteral("Toggle Wall Model"), false, false);
        });
        form->addRow(en);

        auto* z0g = makeDoubleSpin(model_.deck.wall_model.z0_ground_m, 0.0, 10.0, 5, 0.005, this);
        connect(z0g, &QDoubleSpinBox::editingFinished, this, [this, z0g, commit]() {
            SimulationModel next = model_;
            next.deck.wall_model.z0_ground_m = static_cast<float>(z0g->value());
            commit(next, QStringLiteral("Change Ground Roughness z0"), false, false);
        });
        form->addRow(QStringLiteral("Ground Roughness z0 (m)"), z0g);

        auto* z0b = makeDoubleSpin(model_.deck.wall_model.z0_building_m, 0.0, 10.0, 5, 0.005, this);
        connect(z0b, &QDoubleSpinBox::editingFinished, this, [this, z0b, commit]() {
            SimulationModel next = model_;
            next.deck.wall_model.z0_building_m = static_cast<float>(z0b->value());
            commit(next, QStringLiteral("Change Wall Roughness z0"), false, false);
        });
        form->addRow(QStringLiteral("Vertical Wall Roughness z0 (m)"), z0b);

        auto* kappa = makeDoubleSpin(model_.deck.wall_model.kappa, 0.1, 1.0, 4, 0.01, this);
        connect(kappa, &QDoubleSpinBox::editingFinished, this, [this, kappa, commit]() {
            SimulationModel next = model_;
            next.deck.wall_model.kappa = static_cast<float>(kappa->value());
            commit(next, QStringLiteral("Change von Karman kappa"), false, false);
        });
        form->addRow(QStringLiteral("von Karman kappa"), kappa);

        auto* sgsLay = makeIntSpin(static_cast<int>(model_.deck.wall_model.sgs_layers), 0, 16, this);
        connect(sgsLay, &QSpinBox::editingFinished, this, [this, sgsLay, commit]() {
            SimulationModel next = model_;
            next.deck.wall_model.sgs_layers = static_cast<std::uint32_t>(sgsLay->value());
            commit(next, QStringLiteral("Change Near-Wall SGS Layers"), false, false);
        });
        form->addRow(QStringLiteral("Near-Wall SGS Layers"), sgsLay);

        auto* wmIbm = new QCheckBox(QStringLiteral("Apply Wall Model to SurfaceIBM Bodies"));
        wmIbm->setChecked(model_.deck.wall_model.surface_ibm);
        connect(wmIbm, &QCheckBox::toggled, this, [this, commit](bool on) {
            SimulationModel next = model_;
            next.deck.wall_model.surface_ibm = on;
            commit(next, QStringLiteral("Toggle Wall-Modelled SurfaceIBM"), false, false);
        });
        form->addRow(wmIbm);
    } else if (nodeKey == QStringLiteral("continua.ibm")) {
        headerTitle_->setText(QStringLiteral("SurfaceIBM Immersed Boundary"));
        headerSubtitle_->setText(QStringLiteral("Sharp-interface Roma 3-point multi-direct-forcing immersed boundary for STL/primitives."));
        QFormLayout* form = nullptr;
        makeGroup(QStringLiteral("[physics.surface_ibm]"), bodyLayout_, form);

        auto* en = new QCheckBox(QStringLiteral("Enable SurfaceIBM"));
        en->setChecked(model_.deck.surface_ibm.enabled);
        connect(en, &QCheckBox::toggled, this, [this, commit](bool on) {
            SimulationModel next = model_;
            next.deck.surface_ibm.enabled = on;
            commit(next, QStringLiteral("Toggle SurfaceIBM"), true, false);
        });
        form->addRow(en);

        auto* iters = makeIntSpin(static_cast<int>(model_.deck.surface_ibm.forcing_iterations), 1, 32, this);
        connect(iters, &QSpinBox::editingFinished, this, [this, iters, commit]() {
            SimulationModel next = model_;
            next.deck.surface_ibm.forcing_iterations = static_cast<unsigned>(iters->value());
            commit(next, QStringLiteral("Change IBM Forcing Iterations"), false, false);
        });
        form->addRow(QStringLiteral("Multi-Direct Forcing Iters"), iters);

        auto* spacing = makeDoubleSpin(model_.deck.surface_ibm.marker_spacing_lu, 0.25, 4.0, 3, 0.05, this);
        connect(spacing, &QDoubleSpinBox::editingFinished, this, [this, spacing, commit]() {
            SimulationModel next = model_;
            next.deck.surface_ibm.marker_spacing_lu = static_cast<float>(spacing->value());
            commit(next, QStringLiteral("Change IBM Marker Spacing"), false, false);
        });
        form->addRow(QStringLiteral("Marker Spacing (lu)"), spacing);

        auto* retract = makeDoubleSpin(model_.deck.surface_ibm.retraction_lu, 0.0, 2.0, 3, 0.05, this);
        connect(retract, &QDoubleSpinBox::editingFinished, this, [this, retract, commit]() {
            SimulationModel next = model_;
            next.deck.surface_ibm.retraction_lu = static_cast<float>(retract->value());
            commit(next, QStringLiteral("Change IBM Retraction"), false, false);
        });
        form->addRow(QStringLiteral("Marker Retraction (lu)"), retract);
    } else if (nodeKey == QStringLiteral("continua.initial")) {
        headerTitle_->setText(QStringLiteral("Initial Conditions"));
        headerSubtitle_->setText(QStringLiteral("Uniform initial velocity/density/temperature or external vertical profile CSV."));
        QFormLayout* form = nullptr;
        makeGroup(QStringLiteral("[initial]"), bodyLayout_, form);

        form->addRow(QStringLiteral("Initial Velocity (u,v,w)"),
                     makeVec3Row(model_.deck.initial_velocity, -1e4, 1e4, 4, 0.1, this, [this, commit](auto v) {
                         SimulationModel next = model_;
                         next.deck.initial_velocity = v;
                         commit(next, QStringLiteral("Change Initial Velocity"), false, false);
                     }));

        auto* profEdit = new QLineEdit(QString::fromStdString(model_.deck.initial_profile_file));
        auto* browseBtn = new QPushButton(QStringLiteral("Browse..."));
        auto* row = new QWidget(this);
        auto* rh = new QHBoxLayout(row);
        rh->setContentsMargins(0, 0, 0, 0);
        rh->addWidget(profEdit, 1);
        rh->addWidget(browseBtn);
        connect(browseBtn, &QPushButton::clicked, this, [this, profEdit, commit]() {
            const QString p = QFileDialog::getOpenFileName(this, QStringLiteral("Select Initial Profile CSV"), QString(), QStringLiteral("CSV (*.csv *.txt);;All (*.*)"));
            if (p.isEmpty()) return;
            profEdit->setText(p);
            SimulationModel next = model_;
            next.deck.initial_profile_file = p.toStdString();
            commit(next, QStringLiteral("Set Initial Profile File"), false, false);
        });
        form->addRow(QStringLiteral("Initial Profile File"), row);
    } else if (nodeKey == QStringLiteral("geom.root")) {
        headerTitle_->setText(QStringLiteral("Geometry Parts"));
        headerSubtitle_->setText(QStringLiteral("Add analytical primitives or import STL CAD meshes (live 3D Scene preview)."));
        QFormLayout* form = nullptr;
        makeGroup(QStringLiteral("Create / Import Geometry"), bodyLayout_, form);
        for (const QString& k : {QStringLiteral("Box"), QStringLiteral("Sphere"), QStringLiteral("Cylinder"), QStringLiteral("Stl")}) {
            auto* b = new QPushButton(k == QStringLiteral("Stl") ? QStringLiteral("Import STL Mesh...") : QStringLiteral("Add %1 Primitive").arg(k));
            connect(b, &QPushButton::clicked, this, [this, k]() { emit addGeometryRequested(k); });
            form->addRow(b);
        }
    } else if (nodeKey.startsWith(QStringLiteral("geom.item:"))) {
        const int idx = nodeKey.mid(10).toInt();
        if (idx >= 0 && idx < static_cast<int>(model_.deck.geometries.size())) {
            const auto& g = model_.deck.geometries[static_cast<std::size_t>(idx)];
            headerTitle_->setText(QStringLiteral("Geometry Part: %1").arg(QString::fromStdString(g.name)));
            headerSubtitle_->setText(QStringLiteral("Edit geometry dimensions, STL transform, SurfaceIBM mode, and body velocity."));
            QFormLayout* form = nullptr;
            makeGroup(QStringLiteral("[[geometry]]"), bodyLayout_, form);

            auto* nameEdit = new QLineEdit(QString::fromStdString(g.name));
            connect(nameEdit, &QLineEdit::editingFinished, this, [this, idx, nameEdit, commit]() {
                SimulationModel next = model_;
                next.deck.geometries[static_cast<std::size_t>(idx)].name = nameEdit->text().toStdString();
                commit(next, QStringLiteral("Rename Geometry Part"), true, false);
            });
            form->addRow(QStringLiteral("Part Name"), nameEdit);

            auto* ibmChk = new QCheckBox(QStringLiteral("Use SurfaceIBM Sharp-Interface Boundary"));
            ibmChk->setChecked(g.surface_ibm);
            connect(ibmChk, &QCheckBox::toggled, this, [this, idx, commit](bool on) {
                SimulationModel next = model_;
                next.deck.geometries[static_cast<std::size_t>(idx)].surface_ibm = on;
                if (on) next.deck.surface_ibm.enabled = true;
                commit(next, QStringLiteral("Toggle Part SurfaceIBM"), true, false);
            });
            form->addRow(ibmChk);

            if (g.kind == coollbm::generic::GeometryKind::Box) {
                form->addRow(QStringLiteral("Center (x,y,z)"),
                             makeVec3Row(g.center, -1e5, 1e5, 4, 0.1, this, [this, idx, commit](auto v) {
                                 SimulationModel next = model_;
                                 next.deck.geometries[static_cast<std::size_t>(idx)].has_min_max = false;
                                 next.deck.geometries[static_cast<std::size_t>(idx)].center = v;
                                 commit(next, QStringLiteral("Move Box Center"), true, false);
                             }));
                form->addRow(QStringLiteral("Size (lx,ly,lz)"),
                             makeVec3Row(g.size, 1e-4, 1e5, 4, 0.1, this, [this, idx, commit](auto v) {
                                 SimulationModel next = model_;
                                 next.deck.geometries[static_cast<std::size_t>(idx)].has_min_max = false;
                                 next.deck.geometries[static_cast<std::size_t>(idx)].size = v;
                                 commit(next, QStringLiteral("Resize Box"), true, false);
                             }));
            } else if (g.kind == coollbm::generic::GeometryKind::Sphere || g.kind == coollbm::generic::GeometryKind::Cylinder) {
                form->addRow(QStringLiteral("Center (x,y,z)"),
                             makeVec3Row(g.center, -1e5, 1e5, 4, 0.1, this, [this, idx, commit](auto v) {
                                 SimulationModel next = model_;
                                 next.deck.geometries[static_cast<std::size_t>(idx)].center = v;
                                 commit(next, QStringLiteral("Move Geometry Center"), true, false);
                             }));
                auto* rad = makeDoubleSpin(g.radius, 1e-4, 1e5, 4, 0.05, this);
                connect(rad, &QDoubleSpinBox::editingFinished, this, [this, idx, rad, commit]() {
                    SimulationModel next = model_;
                    next.deck.geometries[static_cast<std::size_t>(idx)].radius = rad->value();
                    commit(next, QStringLiteral("Change Radius"), true, false);
                });
                form->addRow(QStringLiteral("Radius"), rad);
                if (g.kind == coollbm::generic::GeometryKind::Cylinder) {
                    auto* h = makeDoubleSpin(g.height, 1e-4, 1e5, 4, 0.1, this);
                    connect(h, &QDoubleSpinBox::editingFinished, this, [this, idx, h, commit]() {
                        SimulationModel next = model_;
                        next.deck.geometries[static_cast<std::size_t>(idx)].height = h->value();
                        commit(next, QStringLiteral("Change Cylinder Height"), true, false);
                    });
                    form->addRow(QStringLiteral("Height"), h);
                }
            } else if (g.kind == coollbm::generic::GeometryKind::Stl) {
                auto* stlEdit = new QLineEdit(QString::fromStdString(g.file));
                auto* browse = new QPushButton(QStringLiteral("Browse..."));
                auto* row = new QWidget(this);
                auto* rh = new QHBoxLayout(row);
                rh->setContentsMargins(0, 0, 0, 0);
                rh->addWidget(stlEdit, 1);
                rh->addWidget(browse);
                connect(browse, &QPushButton::clicked, this, [this, idx, stlEdit, commit]() {
                    const QString p = QFileDialog::getOpenFileName(this, QStringLiteral("Select STL Geometry"), QString(), QStringLiteral("STL Mesh (*.stl)"));
                    if (p.isEmpty()) return;
                    stlEdit->setText(p);
                    SimulationModel next = model_;
                    next.deck.geometries[static_cast<std::size_t>(idx)].file = p.toStdString();
                    commit(next, QStringLiteral("Change STL File"), true, false);
                });
                form->addRow(QStringLiteral("STL File"), row);

                form->addRow(QStringLiteral("Translate (x,y,z)"),
                             makeVec3Row(g.translate, -1e5, 1e5, 4, 0.1, this, [this, idx, commit](auto v) {
                                 SimulationModel next = model_;
                                 next.deck.geometries[static_cast<std::size_t>(idx)].translate = v;
                                 commit(next, QStringLiteral("Translate STL"), true, false);
                             }));
                auto* sc = makeDoubleSpin(g.scale, 1e-5, 1e4, 5, 0.1, this);
                connect(sc, &QDoubleSpinBox::editingFinished, this, [this, idx, sc, commit]() {
                    SimulationModel next = model_;
                    next.deck.geometries[static_cast<std::size_t>(idx)].scale = sc->value();
                    commit(next, QStringLiteral("Scale STL"), true, false);
                });
                form->addRow(QStringLiteral("Uniform Scale"), sc);
            }

            form->addRow(QStringLiteral("Body Velocity (u,v,w)"),
                         makeVec3Row(g.velocity, -1e4, 1e4, 4, 0.1, this, [this, idx, commit](auto v) {
                             SimulationModel next = model_;
                             next.deck.geometries[static_cast<std::size_t>(idx)].velocity = v;
                             commit(next, QStringLiteral("Change Body Velocity"), false, false);
                         }));

            auto* delBtn = new QPushButton(QStringLiteral("Delete This Geometry Part"));
            connect(delBtn, &QPushButton::clicked, this, [this, idx]() { emit removeGeometryRequested(idx); });
            bodyLayout_->addWidget(delBtn);
        }
    } else if (nodeKey.startsWith(QStringLiteral("bc.face:"))) {
        const int f = nodeKey.mid(8).toInt();
        if (f >= 0 && f < 6) {
            const auto& face = model_.deck.faces[static_cast<std::size_t>(f)];
            const char* names[6] = {"West (-X)", "East (+X)", "South (-Y)", "North (+Y)", "Bottom (-Z)", "Top (+Z)"};
            headerTitle_->setText(QStringLiteral("Boundary: %1").arg(QString::fromLatin1(names[f])));
            headerSubtitle_->setText(QStringLiteral("Boundary type, velocity/pressure prescription, profile table, and temperature."));
            QFormLayout* form = nullptr;
            makeGroup(QStringLiteral("[boundaries.%1]").arg(QString::fromLatin1(coollbm::generic::face_name(static_cast<coollbm::generic::FaceId>(f)))), bodyLayout_, form);

            auto* typeCombo = new QComboBox();
            typeCombo->addItems({QStringLiteral("periodic"), QStringLiteral("wall"), QStringLiteral("free_slip"),
                                 QStringLiteral("velocity"), QStringLiteral("pressure"), QStringLiteral("open")});
            typeCombo->setCurrentIndex(static_cast<int>(face.type));
            connect(typeCombo, &QComboBox::currentIndexChanged, this, [this, f, commit](int idx) {
                SimulationModel next = model_;
                next.deck.faces[static_cast<std::size_t>(f)].type = static_cast<coollbm::generic::BoundaryType>(idx);
                commit(next, QStringLiteral("Change Boundary Type"), true, false);
            });
            form->addRow(QStringLiteral("Boundary Type"), typeCombo);

            form->addRow(QStringLiteral("Velocity (u,v,w)"),
                         makeVec3Row(face.velocity, -1e4, 1e4, 4, 0.1, this, [this, f, commit](auto v) {
                             SimulationModel next = model_;
                             next.deck.faces[static_cast<std::size_t>(f)].velocity = v;
                             commit(next, QStringLiteral("Change Boundary Velocity"), false, false);
                         }));

            auto* profCombo = new QComboBox();
            profCombo->addItems({QStringLiteral("uniform"), QStringLiteral("parabolic"), QStringLiteral("table")});
            profCombo->setCurrentIndex(static_cast<int>(face.profile));
            connect(profCombo, &QComboBox::currentIndexChanged, this, [this, f, commit](int idx) {
                SimulationModel next = model_;
                next.deck.faces[static_cast<std::size_t>(f)].profile = static_cast<coollbm::generic::VelocityProfileKind>(idx);
                commit(next, QStringLiteral("Change Inlet Velocity Profile"), false, false);
            });
            form->addRow(QStringLiteral("Velocity Profile"), profCombo);

            auto* tempChk = new QCheckBox(QStringLiteral("Prescribe Temperature"));
            tempChk->setChecked(face.temperature.has_value());
            auto* tempSpin = makeDoubleSpin(face.temperature.value_or(model_.deck.reference_temperature), -1000.0, 10000.0, 2, 1.0, this);
            tempSpin->setEnabled(face.temperature.has_value());
            connect(tempChk, &QCheckBox::toggled, this, [this, f, tempSpin, commit](bool on) {
                tempSpin->setEnabled(on);
                SimulationModel next = model_;
                if (on) next.deck.faces[static_cast<std::size_t>(f)].temperature = tempSpin->value();
                else next.deck.faces[static_cast<std::size_t>(f)].temperature.reset();
                commit(next, QStringLiteral("Toggle Boundary Temperature"), false, false);
            });
            connect(tempSpin, &QDoubleSpinBox::editingFinished, this, [this, f, tempSpin, commit]() {
                SimulationModel next = model_;
                next.deck.faces[static_cast<std::size_t>(f)].temperature = tempSpin->value();
                commit(next, QStringLiteral("Change Boundary Temperature"), false, false);
            });
            form->addRow(tempChk, tempSpin);
        }
    } else if (nodeKey == QStringLiteral("bc.buffer")) {
        headerTitle_->setText(QStringLiteral("Buffer Nudging Zone"));
        headerSubtitle_->setText(QStringLiteral("Outflow/lateral relaxation buffer zone to suppress acoustic reflections."));
        QFormLayout* form = nullptr;
        makeGroup(QStringLiteral("[boundaries.buffer_nudging]"), bodyLayout_, form);

        auto* en = new QCheckBox(QStringLiteral("Enable Buffer Nudging"));
        en->setChecked(model_.deck.buffer_nudging.enabled);
        connect(en, &QCheckBox::toggled, this, [this, commit](bool on) {
            SimulationModel next = model_;
            next.deck.buffer_nudging.enabled = on;
            commit(next, QStringLiteral("Toggle Buffer Nudging"), false, false);
        });
        form->addRow(en);

        auto* thick = makeDoubleSpin(model_.deck.buffer_nudging.thickness, 0.0, 1e5, 3, 0.5, this);
        connect(thick, &QDoubleSpinBox::editingFinished, this, [this, thick, commit]() {
            SimulationModel next = model_;
            next.deck.buffer_nudging.thickness = thick->value();
            commit(next, QStringLiteral("Change Buffer Thickness"), false, false);
        });
        form->addRow(QStringLiteral("Thickness"), thick);

        auto* tau = makeDoubleSpin(model_.deck.buffer_nudging.tau, 0.0, 1e5, 4, 0.1, this);
        connect(tau, &QDoubleSpinBox::editingFinished, this, [this, tau, commit]() {
            SimulationModel next = model_;
            next.deck.buffer_nudging.tau = tau->value();
            commit(next, QStringLiteral("Change Buffer Relaxation Tau"), false, false);
        });
        form->addRow(QStringLiteral("Relaxation Time tau"), tau);
    } else if (nodeKey == QStringLiteral("bc.sponge")) {
        headerTitle_->setText(QStringLiteral("Top Sponge Damping Layer"));
        headerSubtitle_->setText(QStringLiteral("Upper-domain Rayleigh damping sponge for open/atmospheric domains."));
        QFormLayout* form = nullptr;
        makeGroup(QStringLiteral("[boundaries.top_sponge]"), bodyLayout_, form);
        auto* en = new QCheckBox(QStringLiteral("Enable Top Sponge"));
        en->setChecked(model_.deck.top_sponge.enabled);
        connect(en, &QCheckBox::toggled, this, [this, commit](bool on) {
            SimulationModel next = model_;
            next.deck.top_sponge.enabled = on;
            commit(next, QStringLiteral("Toggle Top Sponge"), false, false);
        });
        form->addRow(en);
        auto* thick = makeDoubleSpin(model_.deck.top_sponge.thickness, 0.0, 1e5, 3, 0.5, this);
        connect(thick, &QDoubleSpinBox::editingFinished, this, [this, thick, commit]() {
            SimulationModel next = model_;
            next.deck.top_sponge.thickness = thick->value();
            commit(next, QStringLiteral("Change Top Sponge Thickness"), false, false);
        });
        form->addRow(QStringLiteral("Thickness"), thick);
    } else if (nodeKey == QStringLiteral("bc.vkinlet")) {
        headerTitle_->setText(QStringLiteral("Von Karman Synthetic Turbulence Inlet"));
        headerSubtitle_->setText(QStringLiteral("Spectral Fourier-mode von Karman synthetic turbulent inflow generator."));
        QFormLayout* form = nullptr;
        makeGroup(QStringLiteral("[boundaries.vk_inlet]"), bodyLayout_, form);
        auto* en = new QCheckBox(QStringLiteral("Enable Von Karman Synthetic Inlet"));
        en->setChecked(model_.deck.vk_inlet.enable);
        connect(en, &QCheckBox::toggled, this, [this, commit](bool on) {
            SimulationModel next = model_;
            next.deck.vk_inlet.enable = on;
            commit(next, QStringLiteral("Toggle VK Synthetic Inlet"), false, false);
        });
        form->addRow(en);
        auto* ti = makeDoubleSpin(model_.deck.vk_inlet.ti, 0.0, 1.0, 3, 0.01, this);
        connect(ti, &QDoubleSpinBox::editingFinished, this, [this, ti, commit]() {
            SimulationModel next = model_;
            next.deck.vk_inlet.ti = static_cast<float>(ti->value());
            commit(next, QStringLiteral("Change VK Turbulence Intensity"), false, false);
        });
        form->addRow(QStringLiteral("Turbulence Intensity (TI)"), ti);

        auto* lenSpin = makeDoubleSpin(model_.deck.vk_inlet.L_si, 0.01, 1e5, 3, 1.0, this);
        connect(lenSpin, &QDoubleSpinBox::editingFinished, this, [this, lenSpin, commit]() {
            SimulationModel next = model_;
            next.deck.vk_inlet.L_si = static_cast<float>(lenSpin->value());
            commit(next, QStringLiteral("Change VK Integral Length Scale"), false, false);
        });
        form->addRow(QStringLiteral("Integral Length Scale L (m)"), lenSpin);

        auto* modesSpin = makeIntSpin(model_.deck.vk_inlet.nmodes, 8, coollbm::bc::k_vk_nmodes_max, this);
        connect(modesSpin, &QSpinBox::editingFinished, this, [this, modesSpin, commit]() {
            SimulationModel next = model_;
            next.deck.vk_inlet.nmodes = modesSpin->value();
            commit(next, QStringLiteral("Change VK Mode Count"), false, false);
        });
        form->addRow(QStringLiteral("Fourier Modes"), modesSpin);
    } else if (nodeKey == QStringLiteral("regions.particles")) {
        headerTitle_->setText(QStringLiteral("Lagrangian Particle Advection"));
        headerSubtitle_->setText(QStringLiteral("GPU tracer particle tracking (Euler/RK2/RK4/RK6) with VTP/VTK export."));
        QFormLayout* form = nullptr;
        makeGroup(QStringLiteral("[particles]"), bodyLayout_, form);
        auto* en = new QCheckBox(QStringLiteral("Enable Particle Advection"));
        en->setChecked(model_.deck.particles.enabled);
        connect(en, &QCheckBox::toggled, this, [this, commit](bool on) {
            SimulationModel next = model_;
            next.deck.particles.enabled = on;
            commit(next, QStringLiteral("Toggle Particle Advection"), false, false);
        });
        form->addRow(en);

        auto* modeCombo = new QComboBox();
        modeCombo->addItems({QStringLiteral("prescribed"), QStringLiteral("automatic")});
        modeCombo->setCurrentIndex(model_.deck.particles.mode == coollbm::particle_advection::Mode::Automatic ? 1 : 0);
        connect(modeCombo, &QComboBox::currentIndexChanged, this, [this, commit](int idx) {
            SimulationModel next = model_;
            next.deck.particles.mode = (idx == 1) ? coollbm::particle_advection::Mode::Automatic
                                                  : coollbm::particle_advection::Mode::Prescribed;
            commit(next, QStringLiteral("Change Particle Seeding Mode"), false, false);
        });
        form->addRow(QStringLiteral("Seeding Mode"), modeCombo);

        auto* intCombo = new QComboBox();
        intCombo->addItems({QStringLiteral("euler"), QStringLiteral("heun_rk2"), QStringLiteral("rk4"), QStringLiteral("rk6")});
        intCombo->setCurrentIndex(static_cast<int>(model_.deck.particles.integrator));
        connect(intCombo, &QComboBox::currentIndexChanged, this, [this, commit](int idx) {
            SimulationModel next = model_;
            next.deck.particles.integrator = static_cast<coollbm::particle_advection::Integrator>(idx);
            commit(next, QStringLiteral("Change Particle Integrator"), false, false);
        });
        form->addRow(QStringLiteral("Time Integrator"), intCombo);

        auto* outIv = makeDoubleSpin(model_.deck.particles.output_interval_s.value_or(0.0), 0.0, 1e6, 4, 0.1, this);
        connect(outIv, &QDoubleSpinBox::editingFinished, this, [this, outIv, commit]() {
            SimulationModel next = model_;
            if (outIv->value() > 0.0) next.deck.particles.output_interval_s = outIv->value();
            else next.deck.particles.output_interval_s.reset();
            commit(next, QStringLiteral("Change Particle Output Interval"), false, false);
        });
        form->addRow(QStringLiteral("Output Interval (s, 0=end only)"), outIv);

        auto* maxP = makeIntSpin(static_cast<int>(qMin<std::uint64_t>(model_.deck.particles.max_particles, 50000000ULL)), 1, 50000000, this);
        connect(maxP, &QSpinBox::editingFinished, this, [this, maxP, commit]() {
            SimulationModel next = model_;
            next.deck.particles.max_particles = static_cast<std::uint64_t>(maxP->value());
            commit(next, QStringLiteral("Change Max Particles"), false, false);
        });
        form->addRow(QStringLiteral("Max Active Particles"), maxP);
    } else if (nodeKey == QStringLiteral("derived.root")) {
        headerTitle_->setText(QStringLiteral("Derived Parts & Post-Processing Filters"));
        headerSubtitle_->setText(QStringLiteral("Create STAR-CCM+-style slices, clips, isosurfaces, streamlines, vector glyphs, surface LIC, or volumes."));
        QFormLayout* form = nullptr;
        makeGroup(QStringLiteral("Create Derived Part"), bodyLayout_, form);
        for (const QString& k : {QStringLiteral("Slice"), QStringLiteral("Clip"), QStringLiteral("BoxCrop"),
                                 QStringLiteral("Isosurface"), QStringLiteral("Streamline"), QStringLiteral("VectorGlyph"),
                                 QStringLiteral("SurfaceLic"), QStringLiteral("Volume"), QStringLiteral("DomainSurface"),
                                 QStringLiteral("ParticleCloud")}) {
            auto* b = new QPushButton(QStringLiteral("+ New %1").arg(k));
            connect(b, &QPushButton::clicked, this, [this, k]() { emit addDerivedPartRequested(k); });
            form->addRow(b);
        }
    } else if (nodeKey.startsWith(QStringLiteral("derived.item:"))) {
        const QString id = nodeKey.mid(13);
        int idx = -1;
        for (int i = 0; i < model_.derivedParts.size(); ++i) {
            if (model_.derivedParts[i].id == id) { idx = i; break; }
        }
        if (idx >= 0) {
            const DerivedPartSpec& part = model_.derivedParts[idx];
            headerTitle_->setText(QStringLiteral("%1 (%2)").arg(part.name, derivedPartKindName(part.kind)));
            headerSubtitle_->setText(QStringLiteral("Configure filter geometry, scalar field mapping, colormap, range, and appearance."));

            QFormLayout* form = nullptr;
            makeGroup(QStringLiteral("Display & Scalar Mapping"), bodyLayout_, form);

            auto* nameEdit = new QLineEdit(part.name);
            connect(nameEdit, &QLineEdit::editingFinished, this, [this, idx, nameEdit, commit]() {
                SimulationModel next = model_;
                next.derivedParts[idx].name = nameEdit->text().trimmed();
                commit(next, QStringLiteral("Rename Derived Part"), false, true);
            });
            form->addRow(QStringLiteral("Name"), nameEdit);

            auto* fieldCombo = new QComboBox();
            fieldCombo->setEditable(true);
            QStringList fieldNames;
            for (const auto& f : availableFields_) fieldNames << f.name;
            if (fieldNames.isEmpty()) fieldNames << QStringLiteral("velocity") << QStringLiteral("u") << QStringLiteral("rho") << QStringLiteral("pressure");
            if (!fieldNames.contains(part.fieldName)) fieldNames.prepend(part.fieldName);
            fieldCombo->addItems(fieldNames);
            fieldCombo->setCurrentText(part.fieldName);
            connect(fieldCombo, &QComboBox::currentTextChanged, this, [this, idx, commit](const QString& txt) {
                SimulationModel next = model_;
                next.derivedParts[idx].fieldName = txt.trimmed();
                commit(next, QStringLiteral("Change Scalar Field"), false, true);
            });
            form->addRow(QStringLiteral("Field Array"), fieldCombo);

            auto* compCombo = new QComboBox();
            compCombo->addItems({QStringLiteral("Magnitude"), QStringLiteral("X (0)"), QStringLiteral("Y (1)"), QStringLiteral("Z (2)")});
            compCombo->setCurrentIndex(qBound(0, part.component + 1, 3));
            connect(compCombo, &QComboBox::currentIndexChanged, this, [this, idx, commit](int cIdx) {
                SimulationModel next = model_;
                next.derivedParts[idx].component = cIdx - 1;
                commit(next, QStringLiteral("Change Field Component"), false, true);
            });
            form->addRow(QStringLiteral("Component"), compCombo);

            auto* cmapCombo = new QComboBox();
            cmapCombo->setItemDelegate(new ColorMapItemDelegate(cmapCombo));
            cmapCombo->addItems(ColorMapCatalog::instance().names());
            cmapCombo->setCurrentText(part.colorMap);
            connect(cmapCombo, &QComboBox::currentTextChanged, this, [this, idx, commit](const QString& cm) {
                SimulationModel next = model_;
                next.derivedParts[idx].colorMap = cm;
                commit(next, QStringLiteral("Change Color Map"), false, true);
            });
            form->addRow(QStringLiteral("Color Map"), cmapCombo);

            auto* autoChk = new QCheckBox(QStringLiteral("Auto Data Range"));
            autoChk->setChecked(part.autoRange);
            connect(autoChk, &QCheckBox::toggled, this, [this, idx, commit](bool on) {
                SimulationModel next = model_;
                next.derivedParts[idx].autoRange = on;
                commit(next, QStringLiteral("Toggle Auto Range"), false, true);
            });
            form->addRow(autoChk);

            auto* rMin = makeDoubleSpin(part.rangeMin, -1e9, 1e9, 4, 0.1, this);
            auto* rMax = makeDoubleSpin(part.rangeMax, -1e9, 1e9, 4, 0.1, this);
            rMin->setEnabled(!part.autoRange);
            rMax->setEnabled(!part.autoRange);
            connect(rMin, &QDoubleSpinBox::editingFinished, this, [this, idx, rMin, commit]() {
                SimulationModel next = model_;
                next.derivedParts[idx].rangeMin = rMin->value();
                commit(next, QStringLiteral("Change Range Min"), false, true);
            });
            connect(rMax, &QDoubleSpinBox::editingFinished, this, [this, idx, rMax, commit]() {
                SimulationModel next = model_;
                next.derivedParts[idx].rangeMax = rMax->value();
                commit(next, QStringLiteral("Change Range Max"), false, true);
            });
            form->addRow(QStringLiteral("Manual Range Min"), rMin);
            form->addRow(QStringLiteral("Manual Range Max"), rMax);

            auto* opac = makeDoubleSpin(part.opacity, 0.05, 1.0, 2, 0.05, this);
            connect(opac, &QDoubleSpinBox::editingFinished, this, [this, idx, opac, commit]() {
                SimulationModel next = model_;
                next.derivedParts[idx].opacity = opac->value();
                commit(next, QStringLiteral("Change Opacity"), false, true);
            });
            form->addRow(QStringLiteral("Opacity"), opac);

            auto* edgesChk = new QCheckBox(QStringLiteral("Show Mesh Edges"));
            edgesChk->setChecked(part.showEdges);
            connect(edgesChk, &QCheckBox::toggled, this, [this, idx, commit](bool on) {
                SimulationModel next = model_;
                next.derivedParts[idx].showEdges = on;
                commit(next, QStringLiteral("Toggle Mesh Edges"), false, true);
            });
            form->addRow(edgesChk);

            // Kind-specific filter controls
            QFormLayout* kform = nullptr;
            makeGroup(QStringLiteral("Filter Geometry"), bodyLayout_, kform);
            if (part.kind == DerivedPartKind::Slice || part.kind == DerivedPartKind::Clip || part.kind == DerivedPartKind::SurfaceLic) {
                kform->addRow(QStringLiteral("Plane Origin"),
                              makeVec3Row(part.planeOrigin, -1e5, 1e5, 4, 0.05, this, [this, idx, commit](auto v) {
                                  SimulationModel next = model_;
                                  next.derivedParts[idx].planeOrigin = v;
                                  commit(next, QStringLiteral("Move Plane Origin"), false, true);
                              }));
                kform->addRow(QStringLiteral("Plane Normal"),
                              makeVec3Row(part.planeNormal, -1.0, 1.0, 3, 0.1, this, [this, idx, commit](auto v) {
                                  SimulationModel next = model_;
                                  next.derivedParts[idx].planeNormal = v;
                                  commit(next, QStringLiteral("Rotate Plane Normal"), false, true);
                              }));
                if (part.kind == DerivedPartKind::Slice) {
                    auto* gizmo = new QCheckBox(QStringLiteral("Show Interactive 3D Plane Widget"));
                    gizmo->setChecked(part.interactiveWidget);
                    connect(gizmo, &QCheckBox::toggled, this, [this, idx, commit](bool on) {
                        SimulationModel next = model_;
                        next.derivedParts[idx].interactiveWidget = on;
                        commit(next, QStringLiteral("Toggle 3D Plane Gizmo"), false, true);
                    });
                    kform->addRow(gizmo);
                }
            } else if (part.kind == DerivedPartKind::BoxCrop) {
                kform->addRow(QStringLiteral("Box Min"),
                              makeVec3Row(part.boxMin, -1e5, 1e5, 4, 0.05, this, [this, idx, commit](auto v) {
                                  SimulationModel next = model_;
                                  next.derivedParts[idx].boxMin = v;
                                  commit(next, QStringLiteral("Edit Crop Box Min"), false, true);
                              }));
                kform->addRow(QStringLiteral("Box Max"),
                              makeVec3Row(part.boxMax, -1e5, 1e5, 4, 0.05, this, [this, idx, commit](auto v) {
                                  SimulationModel next = model_;
                                  next.derivedParts[idx].boxMax = v;
                                  commit(next, QStringLiteral("Edit Crop Box Max"), false, true);
                              }));
            } else if (part.kind == DerivedPartKind::Isosurface) {
                auto* p90 = new QCheckBox(QStringLiteral("Auto P90 Quantile Isovalue"));
                p90->setChecked(part.autoP90Iso);
                connect(p90, &QCheckBox::toggled, this, [this, idx, commit](bool on) {
                    SimulationModel next = model_;
                    next.derivedParts[idx].autoP90Iso = on;
                    commit(next, QStringLiteral("Toggle Auto P90 Isosurface"), false, true);
                });
                kform->addRow(p90);
                QStringList vals;
                for (double v : part.isoValues) vals << QString::number(v, 'g', 5);
                auto* isoEdit = new QLineEdit(vals.join(QStringLiteral(", ")));
                isoEdit->setPlaceholderText(QStringLiteral("e.g. 0.5, 1.0"));
                connect(isoEdit, &QLineEdit::editingFinished, this, [this, idx, isoEdit, commit]() {
                    SimulationModel next = model_;
                    next.derivedParts[idx].isoValues.clear();
                    for (const QString& t : isoEdit->text().split(',', Qt::SkipEmptyParts)) {
                        bool ok = false;
                        const double v = t.trimmed().toDouble(&ok);
                        if (ok) next.derivedParts[idx].isoValues.append(v);
                    }
                    if (!next.derivedParts[idx].isoValues.isEmpty()) next.derivedParts[idx].autoP90Iso = false;
                    commit(next, QStringLiteral("Edit Isosurface Values"), false, true);
                });
                kform->addRow(QStringLiteral("Iso Values"), isoEdit);
            } else if (part.kind == DerivedPartKind::Streamline) {
                kform->addRow(QStringLiteral("Seed Rake Start"),
                              makeVec3Row(part.seedStart, -1e5, 1e5, 4, 0.05, this, [this, idx, commit](auto v) {
                                  SimulationModel next = model_;
                                  next.derivedParts[idx].seedStart = v;
                                  commit(next, QStringLiteral("Move Streamline Rake Start"), false, true);
                              }));
                kform->addRow(QStringLiteral("Seed Rake End"),
                              makeVec3Row(part.seedEnd, -1e5, 1e5, 4, 0.05, this, [this, idx, commit](auto v) {
                                  SimulationModel next = model_;
                                  next.derivedParts[idx].seedEnd = v;
                                  commit(next, QStringLiteral("Move Streamline Rake End"), false, true);
                              }));
                auto* sc = makeIntSpin(part.seedCount, 2, 200, this);
                connect(sc, &QSpinBox::editingFinished, this, [this, idx, sc, commit]() {
                    SimulationModel next = model_;
                    next.derivedParts[idx].seedCount = sc->value();
                    commit(next, QStringLiteral("Change Streamline Seed Count"), false, true);
                });
                kform->addRow(QStringLiteral("Seed Count"), sc);
            } else if (part.kind == DerivedPartKind::VectorGlyph) {
                auto* stride = makeIntSpin(part.glyphStride, 1, 200, this);
                connect(stride, &QSpinBox::editingFinished, this, [this, idx, stride, commit]() {
                    SimulationModel next = model_;
                    next.derivedParts[idx].glyphStride = stride->value();
                    commit(next, QStringLiteral("Change Glyph Stride"), false, true);
                });
                kform->addRow(QStringLiteral("Sampling Stride"), stride);
                auto* scale = makeDoubleSpin(part.glyphScale, 0.05, 20.0, 2, 0.1, this);
                connect(scale, &QDoubleSpinBox::editingFinished, this, [this, idx, scale, commit]() {
                    SimulationModel next = model_;
                    next.derivedParts[idx].glyphScale = scale->value();
                    commit(next, QStringLiteral("Change Glyph Scale"), false, true);
                });
                kform->addRow(QStringLiteral("Arrow Scale"), scale);
            }

            auto* delBtn = new QPushButton(QStringLiteral("Delete Derived Part"));
            connect(delBtn, &QPushButton::clicked, this, [this, id]() { emit removeDerivedPartRequested(id); });
            bodyLayout_->addWidget(delBtn);
        }
    } else if (nodeKey == QStringLiteral("solver.time") || nodeKey == QStringLiteral("solver.root")) {
        headerTitle_->setText(QStringLiteral("Time Stepping Control"));
        headerSubtitle_->setText(QStringLiteral("Configure total lattice steps or physical simulation duration."));
        QFormLayout* form = nullptr;
        makeGroup(QStringLiteral("[time]"), bodyLayout_, form);

        auto* useSteps = new QCheckBox(QStringLiteral("Control by Explicit Step Count"));
        useSteps->setChecked(model_.deck.has_steps);
        connect(useSteps, &QCheckBox::toggled, this, [this, commit](bool on) {
            SimulationModel next = model_;
            next.deck.has_steps = on;
            next.deck.has_duration = !on;
            commit(next, QStringLiteral("Toggle Step/Duration Mode"), false, false);
        });
        form->addRow(useSteps);

        auto* stepsSpin = makeIntSpin(static_cast<int>(qMin<std::uint64_t>(model_.deck.steps ? model_.deck.steps : model_.deck.resolved_steps, 2000000000ULL)), 1, 2000000000, this);
        connect(stepsSpin, &QSpinBox::editingFinished, this, [this, stepsSpin, commit]() {
            SimulationModel next = model_;
            next.deck.has_steps = true;
            next.deck.has_duration = false;
            next.deck.steps = static_cast<std::uint64_t>(stepsSpin->value());
            commit(next, QStringLiteral("Change Total Steps"), false, false);
        });
        form->addRow(QStringLiteral("Steps"), stepsSpin);

        auto* durSpin = makeDoubleSpin(model_.deck.duration, 0.0, 1e8, 4, 1.0, this);
        connect(durSpin, &QDoubleSpinBox::editingFinished, this, [this, durSpin, commit]() {
            SimulationModel next = model_;
            next.deck.has_duration = true;
            next.deck.has_steps = false;
            next.deck.duration = durSpin->value();
            commit(next, QStringLiteral("Change Physical Duration"), false, false);
        });
        form->addRow(QStringLiteral("Physical Duration (s)"), durSpin);
    } else if (nodeKey == QStringLiteral("solver.stats")) {
        headerTitle_->setText(QStringLiteral("Time-Averaged Statistics & Turbulence"));
        headerSubtitle_->setText(QStringLiteral("Mean velocity, TKE, Reynolds stress tensor, and velocity skewness accumulation."));
        QFormLayout* form = nullptr;
        makeGroup(QStringLiteral("[statistics]"), bodyLayout_, form);
        auto* en = new QCheckBox(QStringLiteral("Enable Time-Averaging Statistics"));
        en->setChecked(model_.deck.statistics_enabled);
        connect(en, &QCheckBox::toggled, this, [this, commit](bool on) {
            SimulationModel next = model_;
            next.deck.statistics_enabled = on;
            commit(next, QStringLiteral("Toggle Statistics"), false, false);
        });
        form->addRow(en);
        auto* win = makeIntSpin(static_cast<int>(model_.deck.statistics_window_steps), 0, 100000000, this);
        connect(win, &QSpinBox::editingFinished, this, [this, win, commit]() {
            SimulationModel next = model_;
            next.deck.statistics_window_steps = static_cast<std::uint64_t>(win->value());
            commit(next, QStringLiteral("Change Statistics Window"), false, false);
        });
        form->addRow(QStringLiteral("Averaging Window (steps)"), win);
        auto* tke = new QCheckBox(QStringLiteral("Output TKE"));
        tke->setChecked(model_.deck.statistics_turbulence.tke);
        connect(tke, &QCheckBox::toggled, this, [this, commit](bool on) {
            SimulationModel next = model_;
            next.deck.statistics_turbulence.tke = on;
            commit(next, QStringLiteral("Toggle TKE Output"), false, false);
        });
        form->addRow(tke);
    } else if (nodeKey == QStringLiteral("solver.output")) {
        headerTitle_->setText(QStringLiteral("Output Formats & Cadence"));
        headerSubtitle_->setText(QStringLiteral("Select VTK, VTKHDF, NetCDF, raw VTK, and unsteady field export interval."));
        QFormLayout* form = nullptr;
        makeGroup(QStringLiteral("[output]"), bodyLayout_, form);
        auto addChk = [&](const QString& lbl, bool val, auto setter) {
            auto* c = new QCheckBox(lbl);
            c->setChecked(val);
            connect(c, &QCheckBox::toggled, this, [this, setter, commit, lbl](bool on) {
                SimulationModel next = model_;
                setter(next, on);
                commit(next, QStringLiteral("Toggle %1").arg(lbl), false, false);
            });
            form->addRow(c);
        };
        addChk(QStringLiteral("Write VTK Legacy (.vtk)"), model_.deck.output_vtk, [](SimulationModel& m, bool v) { m.deck.output_vtk = v; });
        addChk(QStringLiteral("Write VTKHDF (.vtkhdf)"), model_.deck.output_vtkhdf, [](SimulationModel& m, bool v) { m.deck.output_vtkhdf = v; });
        addChk(QStringLiteral("Write NetCDF (.nc)"), model_.deck.output_netcdf, [](SimulationModel& m, bool v) { m.deck.output_netcdf = v; });
        addChk(QStringLiteral("Write Raw VTK"), model_.deck.output_raw_vtk, [](SimulationModel& m, bool v) { m.deck.output_raw_vtk = v; });

        auto* iv = makeIntSpin(static_cast<int>(model_.deck.unsteady_interval), 0, 10000000, this);
        connect(iv, &QSpinBox::editingFinished, this, [this, iv, commit]() {
            SimulationModel next = model_;
            next.deck.unsteady_interval = static_cast<std::uint64_t>(iv->value());
            commit(next, QStringLiteral("Change Unsteady Export Interval"), false, false);
        });
        form->addRow(QStringLiteral("Unsteady Interval (steps)"), iv);
    } else if (nodeKey == QStringLiteral("probes.root")) {
        headerTitle_->setText(QStringLiteral("Point & Line Probes"));
        headerSubtitle_->setText(QStringLiteral("Sample live velocity time histories and CSV profiles during solve."));
        QFormLayout* form = nullptr;
        makeGroup(QStringLiteral("Create Probe"), bodyLayout_, form);
        auto* pBtn = new QPushButton(QStringLiteral("+ Add Point Probe"));
        auto* lBtn = new QPushButton(QStringLiteral("+ Add Line Probe"));
        connect(pBtn, &QPushButton::clicked, this, [this]() { emit addProbeRequested(false); });
        connect(lBtn, &QPushButton::clicked, this, [this]() { emit addProbeRequested(true); });
        form->addRow(pBtn);
        form->addRow(lBtn);
    } else if (nodeKey.startsWith(QStringLiteral("probes.item:"))) {
        const int idx = nodeKey.mid(12).toInt();
        if (idx >= 0 && idx < static_cast<int>(model_.deck.probes.size())) {
            const auto& pr = model_.deck.probes[static_cast<std::size_t>(idx)];
            headerTitle_->setText(QStringLiteral("Probe: %1").arg(QString::fromStdString(pr.name)));
            headerSubtitle_->setText(QStringLiteral("Edit probe coordinates and sampling interval (red/gold markers in 3D Scene)."));
            QFormLayout* form = nullptr;
            makeGroup(QStringLiteral("[[probes]]"), bodyLayout_, form);
            auto* nameEdit = new QLineEdit(QString::fromStdString(pr.name));
            connect(nameEdit, &QLineEdit::editingFinished, this, [this, idx, nameEdit, commit]() {
                SimulationModel next = model_;
                next.deck.probes[static_cast<std::size_t>(idx)].name = nameEdit->text().toStdString();
                commit(next, QStringLiteral("Rename Probe"), true, false);
            });
            form->addRow(QStringLiteral("Name"), nameEdit);
            if (!pr.is_line) {
                form->addRow(QStringLiteral("Position (x,y,z)"),
                             makeVec3Row(pr.position, -1e5, 1e5, 4, 0.05, this, [this, idx, commit](auto v) {
                                 SimulationModel next = model_;
                                 next.deck.probes[static_cast<std::size_t>(idx)].position = v;
                                 commit(next, QStringLiteral("Move Point Probe"), true, false);
                             }));
            } else {
                form->addRow(QStringLiteral("Start (x,y,z)"),
                             makeVec3Row(pr.start, -1e5, 1e5, 4, 0.05, this, [this, idx, commit](auto v) {
                                 SimulationModel next = model_;
                                 next.deck.probes[static_cast<std::size_t>(idx)].start = v;
                                 commit(next, QStringLiteral("Move Line Probe Start"), true, false);
                             }));
                form->addRow(QStringLiteral("End (x,y,z)"),
                             makeVec3Row(pr.end, -1e5, 1e5, 4, 0.05, this, [this, idx, commit](auto v) {
                                 SimulationModel next = model_;
                                 next.deck.probes[static_cast<std::size_t>(idx)].end = v;
                                 commit(next, QStringLiteral("Move Line Probe End"), true, false);
                             }));
                auto* cnt = makeIntSpin(static_cast<int>(pr.count), 2, 1000, this);
                connect(cnt, &QSpinBox::editingFinished, this, [this, idx, cnt, commit]() {
                    SimulationModel next = model_;
                    next.deck.probes[static_cast<std::size_t>(idx)].count = static_cast<std::uint32_t>(cnt->value());
                    commit(next, QStringLiteral("Change Probe Point Count"), false, false);
                });
                form->addRow(QStringLiteral("Sample Points"), cnt);
            }
            auto* iv = makeIntSpin(static_cast<int>(pr.interval), 1, 1000000, this);
            connect(iv, &QSpinBox::editingFinished, this, [this, idx, iv, commit]() {
                SimulationModel next = model_;
                next.deck.probes[static_cast<std::size_t>(idx)].interval = static_cast<std::uint64_t>(iv->value());
                commit(next, QStringLiteral("Change Probe Interval"), false, false);
            });
            form->addRow(QStringLiteral("Sampling Interval (steps)"), iv);
            auto* del = new QPushButton(QStringLiteral("Delete Probe"));
            connect(del, &QPushButton::clicked, this, [this, idx]() { emit removeProbeRequested(idx); });
            bodyLayout_->addWidget(del);
        }
    } else if (nodeKey == QStringLiteral("scenes.lighting") || nodeKey == QStringLiteral("scenes.main") || nodeKey == QStringLiteral("scenes.root")) {
        headerTitle_->setText(QStringLiteral("Scene Display, Lighting & OSPRay"));
        headerSubtitle_->setText(QStringLiteral("Control viewport overlays, PBR lighting, and Intel OSPRay + OIDN path-traced rendering."));
        QFormLayout* form = nullptr;
        makeGroup(QStringLiteral("Viewport Overlays"), bodyLayout_, form);
        auto addVis = [&](const QString& lbl, bool val, auto setter) {
            auto* c = new QCheckBox(lbl);
            c->setChecked(val);
            connect(c, &QCheckBox::toggled, this, [this, setter, commit, lbl](bool on) {
                SimulationModel next = model_;
                setter(next.visual, on);
                commit(next, QStringLiteral("Toggle %1").arg(lbl), true, true);
            });
            form->addRow(c);
        };
        addVis(QStringLiteral("Domain Outline"), model_.visual.showDomainOutline, [](SceneVisualSettings& v, bool b) { v.showDomainOutline = b; });
        addVis(QStringLiteral("Color-Coded Boundary Faces"), model_.visual.showBoundaryBadges, [](SceneVisualSettings& v, bool b) { v.showBoundaryBadges = b; });
        addVis(QStringLiteral("Vertical Nesting Planes"), model_.visual.showNestingPlanes, [](SceneVisualSettings& v, bool b) { v.showNestingPlanes = b; });
        addVis(QStringLiteral("Geometry Parts"), model_.visual.showGeometryParts, [](SceneVisualSettings& v, bool b) { v.showGeometryParts = b; });
        addVis(QStringLiteral("Probe Markers"), model_.visual.showProbes, [](SceneVisualSettings& v, bool b) { v.showProbes = b; });
        addVis(QStringLiteral("Scalar Legend Bar"), model_.visual.showScalarBar, [](SceneVisualSettings& v, bool b) { v.showScalarBar = b; });

        QFormLayout* rform = nullptr;
        makeGroup(QStringLiteral("Lighting & Ray Tracing"), bodyLayout_, rform);
        auto* lightCombo = new QComboBox();
        lightCombo->addItems({QStringLiteral("Headlight"), QStringLiteral("SceneLight"), QStringLiteral("Directional")});
        lightCombo->setCurrentText(model_.visual.lightingMode);
        connect(lightCombo, &QComboBox::currentTextChanged, this, [this, commit](const QString& m) {
            SimulationModel next = model_;
            next.visual.lightingMode = m;
            commit(next, QStringLiteral("Change Lighting Mode"), false, true);
        });
        rform->addRow(QStringLiteral("Lighting Rig"), lightCombo);

        auto* osprayChk = new QCheckBox(COOLLBM_HAS_OSPRAY
                                            ? QStringLiteral("Enable Intel OSPRay Pathtracer")
                                            : QStringLiteral("OSPRay Unavailable in This Build"));
        osprayChk->setEnabled(COOLLBM_HAS_OSPRAY != 0);
        osprayChk->setChecked(model_.visual.osprayEnabled);
        connect(osprayChk, &QCheckBox::toggled, this, [this, commit](bool on) {
            SimulationModel next = model_;
            next.visual.osprayEnabled = on;
            commit(next, QStringLiteral("Toggle OSPRay Pathtracer"), false, true);
        });
        rform->addRow(osprayChk);

        auto* spp = makeIntSpin(model_.visual.ospraySamples, 1, 64, this);
        spp->setEnabled(COOLLBM_HAS_OSPRAY != 0);
        connect(spp, &QSpinBox::editingFinished, this, [this, spp, commit]() {
            SimulationModel next = model_;
            next.visual.ospraySamples = spp->value();
            commit(next, QStringLiteral("Change OSPRay SPP"), false, true);
        });
        rform->addRow(QStringLiteral("Samples Per Pixel"), spp);

        auto* oidn = new QCheckBox(QStringLiteral("Enable Intel OIDN AI Denoiser"));
        oidn->setEnabled(COOLLBM_HAS_OSPRAY != 0);
        oidn->setChecked(model_.visual.osprayDenoiser);
        connect(oidn, &QCheckBox::toggled, this, [this, commit](bool on) {
            SimulationModel next = model_;
            next.visual.osprayDenoiser = on;
            commit(next, QStringLiteral("Toggle OIDN Denoiser"), false, true);
        });
        rform->addRow(oidn);
    } else if (nodeKey == QStringLiteral("scenes.cameras")) {
        headerTitle_->setText(QStringLiteral("Saved Camera Views"));
        headerSubtitle_->setText(QStringLiteral("Capture and restore repeatable 3D camera viewpoints (saved inside .clbm)."));
        auto* list = new QListWidget();
        for (const auto& c : model_.cameraPresets) list->addItem(c.name);
        list->setMaximumHeight(160);
        bodyLayout_->addWidget(list);

        auto* nameEdit = new QLineEdit();
        nameEdit->setPlaceholderText(QStringLiteral("New camera view name..."));
        auto* capBtn = new QPushButton(QStringLiteral("Capture Current View"));
        auto* applyBtn = new QPushButton(QStringLiteral("Apply Selected View"));
        auto* delBtn = new QPushButton(QStringLiteral("Delete Selected View"));
        bodyLayout_->addWidget(nameEdit);
        bodyLayout_->addWidget(capBtn);
        bodyLayout_->addWidget(applyBtn);
        bodyLayout_->addWidget(delBtn);

        connect(capBtn, &QPushButton::clicked, this, [this, nameEdit]() {
            const QString n = nameEdit->text().trimmed().isEmpty()
                ? QStringLiteral("View %1").arg(model_.cameraPresets.size() + 1)
                : nameEdit->text().trimmed();
            emit captureCameraPresetRequested(n);
        });
        connect(applyBtn, &QPushButton::clicked, this, [this, list]() {
            if (list->currentRow() >= 0) emit applyCameraPresetRequested(list->currentRow());
        });
        connect(delBtn, &QPushButton::clicked, this, [this, list]() {
            if (list->currentRow() >= 0) emit deleteCameraPresetRequested(list->currentRow());
        });
    } else if (nodeKey == QStringLiteral("tools.colormaps")) {
        headerTitle_->setText(QStringLiteral("Scientific Color Maps"));
        headerSubtitle_->setText(QStringLiteral("Built-in ParaView-compatible color tables plus external ColorMaps.json import."));
        auto* list = new QListWidget();
        list->setItemDelegate(new ColorMapItemDelegate(list));
        list->addItems(ColorMapCatalog::instance().names());
        list->setMinimumHeight(240);
        bodyLayout_->addWidget(list);
        auto* impBtn = new QPushButton(QStringLiteral("Import ParaView ColorMaps.json..."));
        connect(impBtn, &QPushButton::clicked, this, &PropertyInspectorWidget::importColorMapRequested);
        bodyLayout_->addWidget(impBtn);
    } else if (nodeKey == QStringLiteral("tools.plugins")) {
        headerTitle_->setText(QStringLiteral("Plugins & StreamCenter+ Ecosystem"));
        headerSubtitle_->setText(QStringLiteral("Auto-discovered CoolLBM & StreamCenter+ SCP-SolverSDK modules (FTLE, SPOD, DMD, VORT, Liutex, ResamplerIO)."));
        auto* rescanBtn = new QPushButton(QStringLiteral("Scan Plugin Directories Now"));
        connect(rescanBtn, &QPushButton::clicked, this, &PropertyInspectorWidget::discoverPluginsRequested);
        bodyLayout_->addWidget(rescanBtn);

        auto* list = new QListWidget();
        list->setMinimumHeight(200);
        for (const auto& pl : discoveredPlugins_) {
            QString badges;
            if (pl.cudaCapable) badges += QStringLiteral(" [CUDA]");
            if (pl.mpiCapable) badges += QStringLiteral(" [MPI]");
            list->addItem(QStringLiteral("%1 (%2)%3\n  %4").arg(pl.name, pl.category, badges, pl.executablePath));
        }
        if (discoveredPlugins_.isEmpty()) {
            list->addItem(QStringLiteral("No external plugins discovered yet. Click Scan Plugin Directories."));
        }
        bodyLayout_->addWidget(list);

        auto* argsEdit = new QLineEdit(QStringLiteral("--help"));
        argsEdit->setPlaceholderText(QStringLiteral("Arguments ({results_dir}, {latest_field})"));
        auto* runBtn = new QPushButton(QStringLiteral("Run Selected Plugin Tool"));
        bodyLayout_->addWidget(argsEdit);
        bodyLayout_->addWidget(runBtn);
        connect(runBtn, &QPushButton::clicked, this, [this, list, argsEdit]() {
            const int r = list->currentRow();
            if (r < 0 || r >= discoveredPlugins_.size()) return;
            PluginJobSpec job;
            job.id = QUuid::createUuid().toString(QUuid::WithoutBraces);
            job.name = discoveredPlugins_[r].name;
            job.solverName = discoveredPlugins_[r].name;
            job.executablePath = discoveredPlugins_[r].executablePath;
            job.argumentsTemplate = argsEdit->text();
            emit runPluginJobRequested(job);
        });
    } else if (nodeKey == QStringLiteral("tools.batch")) {
        headerTitle_->setText(QStringLiteral("Parametric Study & Batch Queue"));
        headerSubtitle_->setText(QStringLiteral("Sweep any .coollbm parameter sequentially with isolated staging and result folders."));
        auto* list = new QListWidget();
        list->setMaximumHeight(160);
        for (const auto& b : model_.batchCases) {
            list->addItem(QStringLiteral("[%1] %2 : %3 = %4").arg(b.status, b.name, b.parameterKey, b.parameterValue));
        }
        bodyLayout_->addWidget(list);

        QFormLayout* form = nullptr;
        makeGroup(QStringLiteral("Add Sweep Case"), bodyLayout_, form);
        auto* nEdit = new QLineEdit(QStringLiteral("Case_%1").arg(model_.batchCases.size() + 1));
        auto* kEdit = new QLineEdit(QStringLiteral("physics.kinematic_viscosity"));
        auto* vEdit = new QLineEdit(QStringLiteral("0.001"));
        form->addRow(QStringLiteral("Case Name"), nEdit);
        form->addRow(QStringLiteral("TOML Key"), kEdit);
        form->addRow(QStringLiteral("Value"), vEdit);
        auto* addBtn = new QPushButton(QStringLiteral("+ Add to Parametric Queue"));
        connect(addBtn, &QPushButton::clicked, this, [this, nEdit, kEdit, vEdit, commit]() {
            SimulationModel next = model_;
            ParametricRunItem item;
            item.id = QUuid::createUuid().toString(QUuid::WithoutBraces).left(8);
            item.name = nEdit->text().trimmed();
            item.parameterKey = kEdit->text().trimmed();
            item.parameterValue = vEdit->text().trimmed();
            next.batchCases.append(item);
            commit(next, QStringLiteral("Add Parametric Case"), false, false);
        });
        form->addRow(addBtn);

        auto* runBatchBtn = new QPushButton(QStringLiteral("Run Parametric Batch Queue"));
        connect(runBatchBtn, &QPushButton::clicked, this, &PropertyInspectorWidget::runParametricBatchRequested);
        bodyLayout_->addWidget(runBatchBtn);
    } else if (nodeKey.startsWith(QStringLiteral("plots."))) {
        headerTitle_->setText(QStringLiteral("2D Monitor Plots"));
        headerSubtitle_->setText(QStringLiteral("Inspect live residuals, MLUPS throughput, and probe velocity histories in the workspace tabs."));
        auto* b = new QPushButton(QStringLiteral("Focus Selected Plot Tab"));
        connect(b, &QPushButton::clicked, this, [this, nodeKey]() { emit switchWorkspaceTabRequested(nodeKey); });
        bodyLayout_->addWidget(b);
    } else if (nodeKey == QStringLiteral("tools.tables")) {
        headerTitle_->setText(QStringLiteral("CSV Data Tables"));
        headerSubtitle_->setText(QStringLiteral("View, filter, compute statistics on, and edit CSV probe or profile tables."));
        auto* b = new QPushButton(QStringLiteral("Open Data Table Tab"));
        connect(b, &QPushButton::clicked, this, [this]() { emit switchWorkspaceTabRequested(QStringLiteral("tools.tables")); });
        bodyLayout_->addWidget(b);
    } else if (nodeKey == QStringLiteral("tools.toml")) {
        headerTitle_->setText(QStringLiteral("Raw .coollbm Deck Editor"));
        headerSubtitle_->setText(QStringLiteral("Inspect or edit the canonical TOML simulation deck with bidirectional GUI synchronization."));
        auto* b = new QPushButton(QStringLiteral("Focus Raw .coollbm Tab"));
        connect(b, &QPushButton::clicked, this, [this]() { emit switchWorkspaceTabRequested(QStringLiteral("tools.toml")); });
        bodyLayout_->addWidget(b);
    } else {
        headerTitle_->setText(QStringLiteral("Simulation Section"));
        headerSubtitle_->setText(QStringLiteral("Expand child items in the Simulation Tree to configure detailed properties."));
    }

    bodyLayout_->addStretch(1);
}

} // namespace coollbm::gui
