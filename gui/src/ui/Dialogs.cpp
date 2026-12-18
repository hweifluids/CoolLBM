#include "Dialogs.hpp"

#include "app/ThemeManager.hpp"
#include "app/VectorIcons.hpp"
#include "viz/FieldFunctionEngine.hpp"
#include "viz/SpectralAnalyzer.hpp"

#include <QCheckBox>
#include <QComboBox>
#include <QDialogButtonBox>
#include <QDoubleSpinBox>
#include <QFileDialog>
#include <QFormLayout>
#include <QFrame>
#include <QGridLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QMessageBox>
#include <QPainter>
#include <QPlainTextEdit>
#include <QProgressBar>
#include <QPushButton>
#include <QRadioButton>
#include <QSpinBox>
#include <QStyledItemDelegate>
#include <QTabWidget>
#include <QTreeWidget>
#include <QVBoxLayout>

#include <vtkDataArray.h>
#include <vtkPointData.h>

namespace coollbm::gui {

namespace {

constexpr int kRoleTemplateDesc = Qt::UserRole + 2;
constexpr int kRoleTemplateGlyph = Qt::UserRole + 3;

QFrame* makeFooterSeparator(QWidget* parent) {
    auto* sep = new QFrame(parent);
    sep->setObjectName(QStringLiteral("dialog_footer_sep"));
    sep->setFrameShape(QFrame::HLine);
    return sep;
}

void styleDialogButtons(QDialogButtonBox* box, const QString& okText = QString()) {
    if (!box) return;
    if (auto* ok = box->button(QDialogButtonBox::Ok)) {
        if (!okText.isEmpty()) ok->setText(okText);
        ok->setProperty("primary", true);
        ok->style()->unpolish(ok);
        ok->style()->polish(ok);
        ok->setMinimumWidth(92);
        ok->setCursor(Qt::PointingHandCursor);
    }
    if (auto* cancel = box->button(QDialogButtonBox::Cancel)) {
        cancel->setMinimumWidth(80);
        cancel->setCursor(Qt::PointingHandCursor);
    }
}

QIcon makeThemeSwatchIcon(ThemeMode mode) {
    const ThemeSpec s = ThemeManager::spec(mode);
    const QColor bar = ThemeManager::titleBarBase(mode);
    QPixmap pm(32, 24);
    pm.fill(Qt::transparent);
    QPainter p(&pm);
    p.setRenderHint(QPainter::Antialiasing, true);
    p.setPen(QPen(QColor(0, 0, 0, 75), 1.4));
    p.setBrush(s.base);
    p.drawRoundedRect(QRectF(1.0, 2.0, 30.0, 20.0), 3.0, 3.0);
    p.setPen(Qt::NoPen);
    p.setBrush(bar);
    p.drawRoundedRect(QRectF(2.0, 3.0, 28.0, 6.0), 2.0, 2.0);
    p.setBrush(s.highlight);
    p.drawRoundedRect(QRectF(4.0, 12.0, 10.0, 6.0), 1.5, 1.5);
    pm.setDevicePixelRatio(2.0);
    return QIcon(pm);
}

class TemplateItemDelegate final : public QStyledItemDelegate {
public:
    explicit TemplateItemDelegate(QObject* parent = nullptr) : QStyledItemDelegate(parent) {}

    QSize sizeHint(const QStyleOptionViewItem&, const QModelIndex&) const override {
        return QSize(320, 50);
    }

    void paint(QPainter* painter, const QStyleOptionViewItem& option, const QModelIndex& index) const override {
        painter->save();
        painter->setRenderHint(QPainter::Antialiasing, true);

        const QRect r = option.rect;
        const bool selected = (option.state & QStyle::State_Selected);
        const bool hovered = (option.state & QStyle::State_MouseOver);
        const QPalette pal = option.palette;

        QColor bg = pal.color(QPalette::Base);
        if (selected) {
            bg = pal.color(QPalette::Highlight);
            bg.setAlpha(28);
        } else if (hovered) {
            bg = pal.color(QPalette::Highlight);
            bg.setAlpha(14);
        }
        painter->fillRect(r, bg);

        if (selected) {
            painter->fillRect(QRect(r.left(), r.top() + 3, 3, r.height() - 6), pal.color(QPalette::Highlight));
        }

        // Bottom hairline divider
        QColor div = pal.color(QPalette::Mid);
        div.setAlpha(90);
        painter->setPen(div);
        painter->drawLine(r.left() + 8, r.bottom(), r.right() - 8, r.bottom());

        // Hairline CAD glyph
        const auto glyph = static_cast<GlyphId>(index.data(kRoleTemplateGlyph).toInt());
        const QIcon ic = VectorIcons::icon(glyph, pal.color(QPalette::Text), pal.color(QPalette::Highlight), 20);
        const QPixmap pm = ic.pixmap(20, 20);
        painter->drawPixmap(r.left() + 14, r.center().y() - pm.height() / 2, pm);

        // Title + Muted description
        const QString title = index.data(Qt::DisplayRole).toString();
        const QString desc = index.data(kRoleTemplateDesc).toString();

        QFont tf = option.font;
        tf.setWeight(QFont::DemiBold);
        painter->setFont(tf);
        painter->setPen(pal.color(QPalette::Text));
        const QRect titleRect(r.left() + 44, r.top() + 6, r.width() - 56, 18);
        painter->drawText(titleRect, Qt::AlignVCenter | Qt::AlignLeft,
                          painter->fontMetrics().elidedText(title, Qt::ElideRight, titleRect.width()));

        QFont df = option.font;
        if (df.pixelSize() > 1) df.setPixelSize(qMax(10, df.pixelSize() - 2));
        else df.setPointSizeF(qMax(8.0, df.pointSizeF() - 1.0));
        painter->setFont(df);
        QColor muted = pal.color(QPalette::Text);
        muted.setAlpha(165);
        painter->setPen(muted);
        const QRect descRect(r.left() + 44, r.top() + 25, r.width() - 56, 18);
        painter->drawText(descRect, Qt::AlignVCenter | Qt::AlignLeft,
                          painter->fontMetrics().elidedText(desc, Qt::ElideRight, descRect.width()));
        painter->restore();
    }
};

} // namespace

// ---------------------------------------------------------------------------
// CaseTemplateDialog
// ---------------------------------------------------------------------------
CaseTemplateDialog::CaseTemplateDialog(QWidget* parent)
    : QDialog(parent) {
    setWindowTitle(QStringLiteral("New Simulation"));
    resize(640, 415);

    auto* root = new QVBoxLayout(this);
    root->setContentsMargins(12, 10, 12, 10);
    root->setSpacing(8);

    auto* hdr = new QLabel(QStringLiteral("Start from a blank simulation workspace or select a validated reference case:"), this);
    hdr->setObjectName(QStringLiteral("mutedLabel"));
    root->addWidget(hdr);

    auto* list = new QListWidget(this);
    list->setItemDelegate(new TemplateItemDelegate(list));
    list->setMouseTracking(true);
    list->setUniformItemSizes(true);
    list->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);

    struct Entry { CaseTemplateKind kind; GlyphId glyph; QString title; QString desc; };
    const QVector<Entry> entries = {
        {CaseTemplateKind::EmptySimulation, GlyphId::NewProject,
         QStringLiteral("Empty Simulation"),
         QStringLiteral("Clean 1m x 1m x 1m SI fluid domain with Geometry Scene 1 and zero pre-baked derived parts.")},
        {CaseTemplateKind::LidDrivenCavity3D, GlyphId::Mesh,
         QStringLiteral("3D Lid-Driven Cavity"),
         QStringLiteral("64x64x64 lattice benchmark, moving top lid, center velocity monitor probe.")},
        {CaseTemplateKind::CylinderWakeNestedIbmParticles, GlyphId::Geometry,
         QStringLiteral("Cylinder Wake (Vertical Nesting + SurfaceIBM + Particles)"),
         QStringLiteral("SI external flow over a SurfaceIBM cylinder with 2-level vertical nesting and RK4 tracers.")},
        {CaseTemplateKind::TurbulentChannelWallModel, GlyphId::Physics,
         QStringLiteral("Turbulent Channel Flow (Smagorinsky LES + Wall Model)"),
         QStringLiteral("Periodic channel with Smagorinsky-Lilly LES, equilibrium log-law wall model, and TKE stats.")},
        {CaseTemplateKind::RayleighBenardThermal, GlyphId::Solver,
         QStringLiteral("Rayleigh-Benard Thermal Convection (D3Q7)"),
         QStringLiteral("Coupled momentum and D3Q7 thermal energy transport with Boussinesq buoyancy.")},
        {CaseTemplateKind::BluffBodyAerodynamics, GlyphId::Boundary,
         QStringLiteral("Bluff-Body Aerodynamics (LES + Buffer & Top Sponge)"),
         QStringLiteral("External bluff-body flow with far-field nudging, top sponge damping, and wake line probe.")},
        {CaseTemplateKind::RotatingRotorHover, GlyphId::Solver,
         QStringLiteral("Rotating Rotor Hover (Rotating Machinery + SurfaceIBM)"),
         QStringLiteral("Time-accurate rigid-body rotating rotor in hover with CM-MRT, LES, smooth ramp-up, and thrust/torque monitors.")},
        {CaseTemplateKind::BoxNestedExternalAero, GlyphId::Mesh,
         QStringLiteral("External Aerodynamics (3D Box Nesting + WALE + Curved Wall WM)"),
         QStringLiteral("D3Q27 MRT FP16C external aerodynamics with 2 nested 3D refinement boxes (4x), WALE LES, Reichardt curved wall model, and rolling ground.")}
    };

    for (const auto& e : entries) {
        auto* item = new QListWidgetItem(e.title);
        item->setData(Qt::UserRole, static_cast<int>(e.kind));
        item->setData(kRoleTemplateDesc, e.desc);
        item->setData(kRoleTemplateGlyph, static_cast<int>(e.glyph));
        list->addItem(item);
    }
    list->setCurrentRow(0);
    root->addWidget(list, 1);

    root->addWidget(makeFooterSeparator(this));
    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel, this);
    styleDialogButtons(buttons, QStringLiteral("Create"));
    root->addWidget(buttons);

    connect(list, &QListWidget::currentRowChanged, this, [this, list](int row) {
        if (auto* it = list->item(row)) {
            selected_ = static_cast<CaseTemplateKind>(it->data(Qt::UserRole).toInt());
        }
    });
    connect(list, &QListWidget::itemDoubleClicked, this, &QDialog::accept);
    connect(buttons, &QDialogButtonBox::accepted, this, &QDialog::accept);
    connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
}

// ---------------------------------------------------------------------------
// SelectModelsDialog (Authentic STAR-CCM+ Physics Continuum Model Selection)
// ---------------------------------------------------------------------------
SelectModelsDialog::SelectModelsDialog(const coollbm::generic::CoolLBMDeck& deck, QWidget* parent)
    : QDialog(parent)
    , working_(deck) {
    setWindowTitle(QStringLiteral("Physics 1 - Select Models"));
    resize(900, 470);

    auto* root = new QVBoxLayout(this);
    root->setContentsMargins(12, 10, 12, 10);
    root->setSpacing(10);

    auto* cols = new QHBoxLayout();
    cols->setSpacing(10);
    root->addLayout(cols, 1);

    // Column 1: Core Discretization, Units & Viscous Regime
    auto* col1 = new QVBoxLayout();
    col1->setSpacing(8);
    auto* discBox = new QGroupBox(QStringLiteral("Space, Time && Lattice"), this);
    auto* discForm = new QFormLayout(discBox);
    discForm->setFieldGrowthPolicy(QFormLayout::ExpandingFieldsGrow);
    discForm->setLabelAlignment(Qt::AlignLeft | Qt::AlignVCenter);
    discForm->setSpacing(7);

    auto* spaceLbl = new QLabel(QStringLiteral("Three Dimensional"), discBox);
    spaceLbl->setObjectName(QStringLiteral("mutedLabel"));
    auto* timeLbl = new QLabel(QStringLiteral("Explicit Unsteady LBM"), discBox);
    timeLbl->setObjectName(QStringLiteral("mutedLabel"));

    auto* velCombo = new QComboBox(discBox);
    velCombo->addItems({QStringLiteral("D3Q19 Momentum Set"), QStringLiteral("D3Q27 Momentum Set")});
    velCombo->setCurrentIndex(working_.velocity_set == Momentum_Lattice::Q27 ? 1 : 0);

    auto* collCombo = new QComboBox(discBox);
    collCombo->addItems({
        QStringLiteral("SRT (BGK Single-Relaxation)"),
        QStringLiteral("TRT (Two-Relaxation-Time)"),
        QStringLiteral("MRT (Multi-Relaxation-Time)"),
        QStringLiteral("KBC (Entropic Multi-Relaxation)")
    });
    collCombo->setCurrentIndex(
        working_.collision == Collision_Operator::TRT ? 1
        : (working_.collision == Collision_Operator::MRT ? 2
           : (working_.collision == Collision_Operator::KBC ? 3 : 0)));

    auto* kbcVarCombo = new QComboBox(discBox);
    kbcVarCombo->addItems({
        QStringLiteral("KBC-N1 (Natural: Shear)"),
        QStringLiteral("KBC-N2 (Natural: Shear + Trace)"),
        QStringLiteral("KBC-N3 (Natural: Shear + 3rd-Order)"),
        QStringLiteral("KBC-N4 (Natural: Shear + Trace + 3rd-Order)"),
        QStringLiteral("KBC-C1 (Central: Shear)"),
        QStringLiteral("KBC-C2 (Central: Shear + Trace)"),
        QStringLiteral("KBC-C3 (Central: Shear + 3rd-Order)"),
        QStringLiteral("KBC-C4 (Central: Shear + Trace + 3rd-Order)"),
        QStringLiteral("Auto (N1 compressible, N4 weakly compressible)")
    });
    kbcVarCombo->setCurrentIndex(static_cast<int>(working_.kbc.variant));
    kbcVarCombo->setEnabled(working_.collision == Collision_Operator::KBC);

    auto* kbcEqCombo = new QComboBox(discBox);
    kbcEqCombo->addItems({
        QStringLiteral("Product (Exact Tensor-Product)"),
        QStringLiteral("Entropic (Maximum-Entropy)"),
        QStringLiteral("Polynomial (2nd-Order Hermite)")
    });
    kbcEqCombo->setCurrentIndex(static_cast<int>(working_.kbc.equilibrium));
    kbcEqCombo->setEnabled(working_.collision == Collision_Operator::KBC && !working_.kbc.compressible);

    auto* chkKbcComp = new QCheckBox(QStringLiteral("Fully Compressible Ideal-Gas DDF-KBC (D3Q27)"), discBox);
    chkKbcComp->setChecked(working_.kbc.compressible);
    chkKbcComp->setEnabled(working_.collision == Collision_Operator::KBC);

    auto* ddfCombo = new QComboBox(discBox);
    ddfCombo->addItems({QStringLiteral("FP16C (Compressed 16-bit)"), QStringLiteral("FP16S (IEEE Half 16-bit)"), QStringLiteral("FP32 (Single Precision)")});
    ddfCombo->setCurrentIndex(working_.ddf_storage == DDF_Storage::FP16C ? 0
                                : (working_.ddf_storage == DDF_Storage::FP16S ? 1 : 2));

    auto* unitCombo = new QComboBox(discBox);
    unitCombo->addItems({QStringLiteral("Physical Units (SI)"), QStringLiteral("Lattice Units")});
    unitCombo->setCurrentIndex(working_.unit_mode == coollbm::generic::UnitMode::SI ? 0 : 1);

    discForm->addRow(QStringLiteral("Space"), spaceLbl);
    discForm->addRow(QStringLiteral("Time"), timeLbl);
    discForm->addRow(QStringLiteral("Momentum Set"), velCombo);
    discForm->addRow(QStringLiteral("Collision"), collCombo);
    discForm->addRow(QStringLiteral("KBC Variant"), kbcVarCombo);
    discForm->addRow(QStringLiteral("KBC Equilibrium"), kbcEqCombo);
    discForm->addRow(QStringLiteral("KBC Compressible"), chkKbcComp);
    discForm->addRow(QStringLiteral("DDF Storage"), ddfCombo);
    discForm->addRow(QStringLiteral("Unit System"), unitCombo);
    col1->addWidget(discBox);

    auto* turbBox = new QGroupBox(QStringLiteral("Viscous Regime && Wall Treatment"), this);
    auto* turbLay = new QVBoxLayout(turbBox);
    turbLay->setSpacing(6);
    auto* radLam = new QRadioButton(QStringLiteral("Laminar (Direct LBM)"), turbBox);
    auto* radLes = new QRadioButton(QStringLiteral("Subgrid-Scale LES"), turbBox);
    radLam->setChecked(!working_.sgs.enabled);
    radLes->setChecked(working_.sgs.enabled);
    auto* sgsCombo = new QComboBox(turbBox);
    sgsCombo->addItems({QStringLiteral("Smagorinsky-Lilly"), QStringLiteral("WALE (Nicoud & Ducros)"), QStringLiteral("Vreman")});
    sgsCombo->setCurrentIndex(working_.sgs.model == Subgrid_Model::WALE ? 1
                              : (working_.sgs.model == Subgrid_Model::Vreman ? 2 : 0));
    sgsCombo->setEnabled(working_.sgs.enabled);
    auto* chkWall = new QCheckBox(QStringLiteral("Equilibrium Log-Law Wall Model"), turbBox);
    chkWall->setChecked(working_.wall_model.enabled);
    turbLay->addWidget(radLam);
    turbLay->addWidget(radLes);
    turbLay->addWidget(sgsCombo);
    turbLay->addWidget(chkWall);
    col1->addWidget(turbBox);
    col1->addStretch(1);
    cols->addLayout(col1, 4);

    // Column 2: Optional Physical Models
    auto* optBox = new QGroupBox(QStringLiteral("Optional Models"), this);
    auto* optLay = new QVBoxLayout(optBox);
    optLay->setSpacing(7);

    auto* chkCurved = new QCheckBox(QStringLiteral("Curved Wall Boundary (Bouzidi / Reichardt WM)"), optBox);
    chkCurved->setChecked(working_.curved_wall.enabled);
    auto* cwModeCombo = new QComboBox(optBox);
    cwModeCombo->addItems({QStringLiteral("Auto (Bouzidi / Wall Model)"), QStringLiteral("Bouzidi No-Slip"), QStringLiteral("Reichardt Wall Model")});
    cwModeCombo->setCurrentIndex(working_.curved_wall.mode == coollbm::solver::Curved_Wall_Mode::Bouzidi ? 1
                                 : (working_.curved_wall.mode == coollbm::solver::Curved_Wall_Mode::WallModel ? 2 : 0));
    cwModeCombo->setEnabled(working_.curved_wall.enabled);

    auto* chkIbm = new QCheckBox(QStringLiteral("SurfaceIBM (Immersed Boundary)"), optBox);
    chkIbm->setChecked(working_.surface_ibm.enabled);

    auto* chkThermal = new QCheckBox(QStringLiteral("Thermal Energy Transport"), optBox);
    chkThermal->setChecked(working_.thermal_enabled);
    auto* thLatCombo = new QComboBox(optBox);
    thLatCombo->addItems({
        QStringLiteral("D3Q7 Thermal Lattice"),
        QStringLiteral("D3Q19 Thermal Lattice"),
        QStringLiteral("D3Q27 Total-Energy Lattice (Compressible KBC)")
    });
    thLatCombo->setCurrentIndex(working_.thermal_lattice == Temperature_Lattice::Q27 ? 2
                                : (working_.thermal_lattice == Temperature_Lattice::Q19 ? 1 : 0));
    thLatCombo->setEnabled(working_.thermal_enabled);

    auto* chkBuoy = new QCheckBox(QStringLiteral("Boussinesq Buoyancy"), optBox);
    chkBuoy->setChecked(working_.buoyancy);

    auto* chkParticles = new QCheckBox(QStringLiteral("Lagrangian Particle Advection"), optBox);
    chkParticles->setChecked(working_.particles.enabled);

    auto* chkNesting = new QCheckBox(QStringLiteral("Grid Nesting (3D Boxes / Vertical Slabs)"), optBox);
    chkNesting->setChecked(working_.nesting_enabled);

    auto* chkStats = new QCheckBox(QStringLiteral("Welford Mean && Turbulence Stats"), optBox);
    chkStats->setChecked(working_.statistics_enabled);

    auto* chkAcousticsNf = new QCheckBox(QStringLiteral("Aeroacoustics: Near-Field Direct"), optBox);
    chkAcousticsNf->setChecked(working_.acoustics.enabled && working_.acoustics.near_field.enabled);

    auto* chkAcousticsFwh = new QCheckBox(QStringLiteral("Aeroacoustics: Far-Field FWH"), optBox);
    chkAcousticsFwh->setChecked(working_.acoustics.enabled && working_.acoustics.fwh.enabled);

    optLay->addWidget(chkCurved);
    optLay->addWidget(cwModeCombo);
    optLay->addWidget(chkIbm);
    optLay->addWidget(chkThermal);
    optLay->addWidget(thLatCombo);
    optLay->addWidget(chkBuoy);
    optLay->addWidget(chkParticles);
    optLay->addWidget(chkNesting);
    optLay->addWidget(chkStats);
    optLay->addWidget(chkAcousticsNf);
    optLay->addWidget(chkAcousticsFwh);
    optLay->addStretch(1);
    cols->addWidget(optBox, 4);

    // Column 3: Authentic STAR-CCM+ Enabled Models Live Summary
    auto* enabledBox = new QGroupBox(QStringLiteral("Enabled Models"), this);
    auto* enLay = new QVBoxLayout(enabledBox);
    enLay->setSpacing(6);
    auto* enabledList = new QListWidget(enabledBox);
    enabledList->setSelectionMode(QAbstractItemView::NoSelection);
    enabledList->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    enabledList->setTextElideMode(Qt::ElideRight);
    enLay->addWidget(enabledList, 1);
    cols->addWidget(enabledBox, 4);

    auto refreshEnabledSummary = [=]() {
        enabledList->clear();
        QString sgsLabel = QStringLiteral("Laminar");
        if (radLes->isChecked()) {
            sgsLabel = sgsCombo->currentIndex() == 1 ? QStringLiteral("WALE LES")
                       : (sgsCombo->currentIndex() == 2 ? QStringLiteral("Vreman LES") : QStringLiteral("Smagorinsky-Lilly LES"));
        }
        QStringList active = {
            QStringLiteral("Three Dimensional"),
            QStringLiteral("Explicit Unsteady LBM"),
            velCombo->currentIndex() == 1 ? QStringLiteral("Lattice Boltzmann (D3Q27)") : QStringLiteral("Lattice Boltzmann (D3Q19)"),
            collCombo->currentIndex() == 1 ? QStringLiteral("Collision Operator (TRT)")
                : (collCombo->currentIndex() == 2 ? QStringLiteral("Collision Operator (MRT)")
                   : (collCombo->currentIndex() == 3
                          ? (chkKbcComp->isChecked() ? QStringLiteral("Collision Operator (Compressible KBC)")
                                                     : QStringLiteral("Collision Operator (KBC)"))
                          : QStringLiteral("Collision Operator (SRT)"))),
            ddfCombo->currentIndex() == 0 ? QStringLiteral("DDF Storage (FP16C)")
                                          : (ddfCombo->currentIndex() == 1 ? QStringLiteral("DDF Storage (FP16S)") : QStringLiteral("DDF Storage (FP32)")),
            unitCombo->currentIndex() == 0 ? QStringLiteral("Physical Units (SI)") : QStringLiteral("Lattice Units"),
            sgsLabel
        };
        if (chkWall->isChecked()) active << QStringLiteral("Equilibrium Wall Model");
        if (chkCurved->isChecked()) {
            active << (cwModeCombo->currentIndex() == 1 ? QStringLiteral("Curved Wall (Bouzidi)")
                       : (cwModeCombo->currentIndex() == 2 ? QStringLiteral("Curved Wall (Reichardt WM)") : QStringLiteral("Curved Wall (Auto)")));
        }
        if (chkIbm->isChecked()) active << QStringLiteral("SurfaceIBM");
        if (chkThermal->isChecked()) {
            active << (thLatCombo->currentIndex() == 2 ? QStringLiteral("Total Energy (D3Q27 Compressible)")
                       : (thLatCombo->currentIndex() == 1 ? QStringLiteral("Thermal Energy (D3Q19)")
                                                          : QStringLiteral("Thermal Energy (D3Q7)")));
        }
        if (chkBuoy->isChecked()) active << QStringLiteral("Boussinesq Buoyancy");
        if (chkParticles->isChecked()) active << QStringLiteral("Lagrangian Multiphase");
        if (chkNesting->isChecked()) active << QStringLiteral("Grid Nesting & Refinement");
        if (chkStats->isChecked()) active << QStringLiteral("Field Mean & Turbulence");
        if (chkAcousticsNf->isChecked()) active << QStringLiteral("Aeroacoustics (Near-Field Direct)");
        if (chkAcousticsFwh->isChecked()) active << QStringLiteral("Aeroacoustics (Far-Field FWH)");
        enabledList->addItems(active);
    };
    refreshEnabledSummary();

    connect(velCombo, &QComboBox::currentIndexChanged, this, [=](int) { refreshEnabledSummary(); });
    connect(collCombo, &QComboBox::currentIndexChanged, this, [=](int idx) {
        const bool isKbc = (idx == 3);
        kbcVarCombo->setEnabled(isKbc);
        chkKbcComp->setEnabled(isKbc);
        kbcEqCombo->setEnabled(isKbc && !chkKbcComp->isChecked());
        refreshEnabledSummary();
    });
    connect(chkKbcComp, &QCheckBox::toggled, this, [=](bool on) {
        kbcEqCombo->setEnabled(collCombo->currentIndex() == 3 && !on);
        if (on) {
            velCombo->setCurrentIndex(1);
            chkThermal->setChecked(true);
            thLatCombo->setCurrentIndex(2);
        } else if (thLatCombo->currentIndex() == 2) {
            thLatCombo->setCurrentIndex(0);
        }
        refreshEnabledSummary();
    });
    connect(ddfCombo, &QComboBox::currentIndexChanged, this, [=](int) { refreshEnabledSummary(); });
    connect(unitCombo, &QComboBox::currentIndexChanged, this, [=](int) { refreshEnabledSummary(); });
    connect(sgsCombo, &QComboBox::currentIndexChanged, this, [=](int) { refreshEnabledSummary(); });
    connect(cwModeCombo, &QComboBox::currentIndexChanged, this, [=](int) { refreshEnabledSummary(); });
    connect(thLatCombo, &QComboBox::currentIndexChanged, this, [=](int) { refreshEnabledSummary(); });
    connect(radLes, &QRadioButton::toggled, this, [=](bool on) {
        sgsCombo->setEnabled(on);
        refreshEnabledSummary();
    });
    connect(chkWall, &QCheckBox::toggled, this, [=](bool) { refreshEnabledSummary(); });
    connect(chkCurved, &QCheckBox::toggled, this, [=](bool on) {
        cwModeCombo->setEnabled(on);
        if (on) chkIbm->setChecked(false);
        refreshEnabledSummary();
    });
    connect(chkIbm, &QCheckBox::toggled, this, [=](bool on) {
        if (on) chkCurved->setChecked(false);
        refreshEnabledSummary();
    });
    connect(chkThermal, &QCheckBox::toggled, this, [=](bool on) {
        thLatCombo->setEnabled(on);
        if (!on) chkBuoy->setChecked(false);
        refreshEnabledSummary();
    });
    connect(chkBuoy, &QCheckBox::toggled, this, [=](bool on) {
        if (on && !chkThermal->isChecked()) chkThermal->setChecked(true);
        refreshEnabledSummary();
    });
    connect(chkParticles, &QCheckBox::toggled, this, [=](bool) { refreshEnabledSummary(); });
    connect(chkNesting, &QCheckBox::toggled, this, [=](bool) { refreshEnabledSummary(); });
    connect(chkStats, &QCheckBox::toggled, this, [=](bool) { refreshEnabledSummary(); });
    connect(chkAcousticsNf, &QCheckBox::toggled, this, [=](bool) { refreshEnabledSummary(); });
    connect(chkAcousticsFwh, &QCheckBox::toggled, this, [=](bool) { refreshEnabledSummary(); });

    root->addWidget(makeFooterSeparator(this));
    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel, this);
    styleDialogButtons(buttons, QStringLiteral("Apply Models"));
    root->addWidget(buttons);

    connect(buttons, &QDialogButtonBox::accepted, this, [=]() {
        working_.velocity_set = (velCombo->currentIndex() == 1) ? Momentum_Lattice::Q27 : Momentum_Lattice::Q19;
        working_.collision = (collCombo->currentIndex() == 1) ? Collision_Operator::TRT
                             : (collCombo->currentIndex() == 2 ? Collision_Operator::MRT
                                : (collCombo->currentIndex() == 3 ? Collision_Operator::KBC : Collision_Operator::SRT));
        working_.kbc.variant = static_cast<KBC_Variant>(std::clamp(kbcVarCombo->currentIndex(), 0, static_cast<int>(KBC_Variant::Auto)));
        working_.kbc.equilibrium = static_cast<KBC_Equilibrium>(std::clamp(kbcEqCombo->currentIndex(), 0, 2));
        working_.kbc.compressible = (working_.collision == Collision_Operator::KBC) && chkKbcComp->isChecked();
        working_.ddf_storage = (ddfCombo->currentIndex() == 0) ? DDF_Storage::FP16C
                                                               : (ddfCombo->currentIndex() == 1 ? DDF_Storage::FP16S : DDF_Storage::FP32);
        working_.unit_mode = (unitCombo->currentIndex() == 0) ? coollbm::generic::UnitMode::SI : coollbm::generic::UnitMode::Lattice;
        working_.sgs.enabled = radLes->isChecked();
        working_.sgs.model = (sgsCombo->currentIndex() == 1) ? Subgrid_Model::WALE
                             : (sgsCombo->currentIndex() == 2 ? Subgrid_Model::Vreman : Subgrid_Model::Smagorinsky);
        working_.wall_model.enabled = chkWall->isChecked();
        working_.curved_wall.enabled = chkCurved->isChecked();
        working_.curved_wall.mode = (cwModeCombo->currentIndex() == 1) ? coollbm::solver::Curved_Wall_Mode::Bouzidi
                                    : (cwModeCombo->currentIndex() == 2 ? coollbm::solver::Curved_Wall_Mode::WallModel : coollbm::solver::Curved_Wall_Mode::Auto);
        working_.surface_ibm.enabled = chkIbm->isChecked();
        working_.thermal_enabled = working_.kbc.compressible ? true : chkThermal->isChecked();
        working_.thermal_lattice = working_.kbc.compressible
            ? Temperature_Lattice::Q27
            : ((thLatCombo->currentIndex() == 2) ? Temperature_Lattice::Q27
               : ((thLatCombo->currentIndex() == 1) ? Temperature_Lattice::Q19 : Temperature_Lattice::Q7));
        if (working_.kbc.compressible) {
            working_.velocity_set = Momentum_Lattice::Q27;
        }
        working_.buoyancy = chkBuoy->isChecked();
        working_.particles.enabled = chkParticles->isChecked();
        working_.nesting_enabled = chkNesting->isChecked();
        working_.statistics_enabled = chkStats->isChecked();
        working_.acoustics.near_field.enabled = chkAcousticsNf->isChecked();
        working_.acoustics.fwh.enabled = chkAcousticsFwh->isChecked();
        working_.acoustics.enabled = chkAcousticsNf->isChecked() || chkAcousticsFwh->isChecked();
        if (working_.acoustics.fwh.enabled &&
            working_.acoustics.fwh.surface_kind == coollbm::acoustics::FwhSurfaceKind::Box) {
            bool validBox = true;
            for (int c = 0; c < 3; ++c) {
                if (!(working_.acoustics.fwh.max_corner[c] > working_.acoustics.fwh.min_corner[c])) validBox = false;
            }
            if (!validBox) {
                const std::array<double, 3> sz = working_.has_size
                    ? working_.size
                    : std::array<double, 3>{1.0, 1.0, 1.0};
                for (int c = 0; c < 3; ++c) {
                    working_.acoustics.fwh.min_corner[c] = working_.origin[c] + 0.25 * sz[c];
                    working_.acoustics.fwh.max_corner[c] = working_.origin[c] + 0.75 * sz[c];
                }
            }
        }
        accept();
    });
    connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
}

// ---------------------------------------------------------------------------
// PartPickerDialog (Hierarchical STAR-CCM+ Displayer Part Selection)
// ---------------------------------------------------------------------------
PartPickerDialog::PartPickerDialog(const SimulationModel& model,
                                   const QStringList& selectedRefs,
                                   QWidget* parent)
    : QDialog(parent)
    , selected_(selectedRefs) {
    setWindowTitle(QStringLiteral("Select Parts"));
    resize(450, 470);

    auto* root = new QVBoxLayout(this);
    root->setContentsMargins(12, 10, 12, 10);
    root->setSpacing(8);

    auto* topBar = new QHBoxLayout();
    topBar->setSpacing(6);
    auto* filterEdit = new QLineEdit(this);
    filterEdit->setPlaceholderText(QStringLiteral("Filter parts..."));
    filterEdit->setClearButtonEnabled(true);
    auto* btnAll = new QPushButton(QStringLiteral("Select All"), this);
    auto* btnNone = new QPushButton(QStringLiteral("Clear"), this);
    topBar->addWidget(filterEdit, 1);
    topBar->addWidget(btnAll);
    topBar->addWidget(btnNone);
    root->addLayout(topBar);

    auto* tree = new QTreeWidget(this);
    tree->setHeaderHidden(true);
    tree->setIndentation(18);
    tree->setUniformRowHeights(true);

    QVector<QTreeWidgetItem*> leafItems;
    auto addGroup = [&](const QString& title) {
        auto* grp = new QTreeWidgetItem(tree);
        grp->setText(0, title);
        QFont f = grp->font(0);
        f.setBold(true);
        grp->setFont(0, f);
        grp->setFlags(Qt::ItemIsEnabled);
        return grp;
    };
    auto addLeaf = [&](QTreeWidgetItem* parentItem, const QString& label, const QString& refKey) {
        auto* item = new QTreeWidgetItem(parentItem);
        item->setText(0, label);
        item->setData(0, Qt::UserRole, refKey);
        item->setFlags(Qt::ItemIsEnabled | Qt::ItemIsSelectable | Qt::ItemIsUserCheckable);
        item->setCheckState(0, selectedRefs.contains(refKey) ? Qt::Checked : Qt::Unchecked);
        leafItems.append(item);
    };

    auto* regGrp = addGroup(QStringLiteral("Regions / Fluid"));
    addLeaf(regGrp, QStringLiteral("Domain Surface (All Outer Faces)"), QStringLiteral("domain_surface"));
    addLeaf(regGrp, QStringLiteral("Domain Outline"), QStringLiteral("domain_outline"));
    addLeaf(regGrp, QStringLiteral("All Boundaries (Setup Faces)"), QStringLiteral("boundaries"));
    addLeaf(regGrp, QStringLiteral("Boundary: West (-X)"), QStringLiteral("boundary:west"));
    addLeaf(regGrp, QStringLiteral("Boundary: East (+X)"), QStringLiteral("boundary:east"));
    addLeaf(regGrp, QStringLiteral("Boundary: South (-Y)"), QStringLiteral("boundary:south"));
    addLeaf(regGrp, QStringLiteral("Boundary: North (+Y)"), QStringLiteral("boundary:north"));
    addLeaf(regGrp, QStringLiteral("Boundary: Bottom (-Z)"), QStringLiteral("boundary:bottom"));
    addLeaf(regGrp, QStringLiteral("Boundary: Top (+Z)"), QStringLiteral("boundary:top"));
    addLeaf(regGrp, QStringLiteral("Immersed & Solid Geometry Parts"), QStringLiteral("geometries"));

    auto* derGrp = addGroup(QStringLiteral("Derived Parts"));
    if (model.derivedParts.isEmpty()) {
        auto* emptyNote = new QTreeWidgetItem(derGrp);
        emptyNote->setText(0, QStringLiteral("(No derived parts created yet)"));
        emptyNote->setFlags(Qt::NoItemFlags);
    } else {
        for (const auto& p : model.derivedParts) {
            addLeaf(derGrp, QStringLiteral("%1 (%2)").arg(p.name, derivedPartKindName(p.kind)),
                    QStringLiteral("derived:%1").arg(p.id));
        }
    }

    auto* auxGrp = addGroup(QStringLiteral("Operations, Monitors & Multiphase"));
    addLeaf(auxGrp, QStringLiteral("Vertical Nesting Interface Planes"), QStringLiteral("nesting"));
    addLeaf(auxGrp, QStringLiteral("Point & Line Probes"), QStringLiteral("probes"));
    addLeaf(auxGrp, QStringLiteral("Lagrangian Particle Cloud"), QStringLiteral("particles"));

    tree->expandAll();
    root->addWidget(tree, 1);

    auto* countLbl = new QLabel(this);
    countLbl->setObjectName(QStringLiteral("mutedLabel"));
    auto updateCount = [countLbl, leafItems]() {
        int n = 0;
        for (auto* it : leafItems) {
            if (it->checkState(0) == Qt::Checked) ++n;
        }
        countLbl->setText(QStringLiteral("%1 part(s) selected").arg(n));
    };
    updateCount();
    root->addWidget(countLbl);

    connect(tree, &QTreeWidget::itemChanged, this, [updateCount](QTreeWidgetItem*, int) { updateCount(); });
    connect(btnAll, &QPushButton::clicked, this, [leafItems, updateCount]() {
        for (auto* it : leafItems) {
            if (!it->isHidden()) it->setCheckState(0, Qt::Checked);
        }
        updateCount();
    });
    connect(btnNone, &QPushButton::clicked, this, [leafItems, updateCount]() {
        for (auto* it : leafItems) it->setCheckState(0, Qt::Unchecked);
        updateCount();
    });
    connect(filterEdit, &QLineEdit::textChanged, this, [leafItems](const QString& text) {
        const QString needle = text.trimmed().toLower();
        for (auto* it : leafItems) {
            it->setHidden(!needle.isEmpty() && !it->text(0).toLower().contains(needle));
        }
    });

    root->addWidget(makeFooterSeparator(this));
    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel, this);
    styleDialogButtons(buttons);
    root->addWidget(buttons);

    connect(buttons, &QDialogButtonBox::accepted, this, [this, leafItems]() {
        selected_.clear();
        for (auto* it : leafItems) {
            if (it->checkState(0) == Qt::Checked) {
                selected_.append(it->data(0, Qt::UserRole).toString());
            }
        }
        accept();
    });
    connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
}

// ---------------------------------------------------------------------------
// PreferencesDialog (ALL 9 StreamCenter+ palettes with live swatches)
// ---------------------------------------------------------------------------
PreferencesDialog::PreferencesDialog(const AppPreferences& current,
                                     std::function<void(ThemeMode, FontDensity)> livePreviewCallback,
                                     QWidget* parent)
    : QDialog(parent)
    , working_(current) {
    setWindowTitle(QStringLiteral("Preferences"));
    resize(640, 470);

    auto* root = new QVBoxLayout(this);
    root->setContentsMargins(12, 10, 12, 10);
    root->setSpacing(10);

    auto* tabs = new QTabWidget(this);
    root->addWidget(tabs, 1);

    auto* appTab = new QWidget(this);
    auto* appForm = new QFormLayout(appTab);
    appForm->setContentsMargins(12, 12, 12, 12);
    appForm->setSpacing(9);
    appForm->setFieldGrowthPolicy(QFormLayout::ExpandingFieldsGrow);

    auto* themeCombo = new QComboBox(appTab);
    themeCombo->setIconSize(QSize(16, 12));
    const auto allThemes = ThemeManager::allThemes();
    int curThemeIdx = 0;
    for (int i = 0; i < allThemes.size(); ++i) {
        const ThemeSpec s = ThemeManager::spec(allThemes[i]);
        themeCombo->addItem(makeThemeSwatchIcon(allThemes[i]), s.displayName, static_cast<int>(allThemes[i]));
        if (allThemes[i] == working_.themeMode) curThemeIdx = i;
    }
    themeCombo->setCurrentIndex(curThemeIdx);
    appForm->addRow(QStringLiteral("Color Theme"), themeCombo);

    auto* fontCombo = new QComboBox(appTab);
    fontCombo->addItems({ThemeManager::fontDensityName(FontDensity::Compact),
                         ThemeManager::fontDensityName(FontDensity::Small),
                         ThemeManager::fontDensityName(FontDensity::Normal),
                         ThemeManager::fontDensityName(FontDensity::Large)});
    fontCombo->setCurrentIndex(static_cast<int>(working_.fontDensity));
    appForm->addRow(QStringLiteral("Interface Font Size"), fontCombo);

    auto* nativeChk = new QCheckBox(QStringLiteral("Use Native OS Window Frame (restart required)"), appTab);
    nativeChk->setChecked(working_.useNativeWindowFrame);
    appForm->addRow(QStringLiteral("Window Chrome"), nativeChk);

    auto triggerLive = [this, themeCombo, fontCombo, livePreviewCallback]() {
        working_.themeMode = static_cast<ThemeMode>(themeCombo->currentData().toInt());
        working_.fontDensity = static_cast<FontDensity>(fontCombo->currentIndex());
        if (livePreviewCallback) livePreviewCallback(working_.themeMode, working_.fontDensity);
    };
    connect(themeCombo, &QComboBox::currentIndexChanged, this, [triggerLive](int) { triggerLive(); });
    connect(fontCombo, &QComboBox::currentIndexChanged, this, [triggerLive](int) { triggerLive(); });
    connect(nativeChk, &QCheckBox::toggled, this, [this](bool on) { working_.useNativeWindowFrame = on; });
    tabs->addTab(appTab, QStringLiteral("Appearance"));

    auto* perfTab = new QWidget(this);
    auto* perfForm = new QFormLayout(perfTab);
    perfForm->setContentsMargins(12, 12, 12, 12);
    perfForm->setSpacing(9);
    perfForm->setFieldGrowthPolicy(QFormLayout::ExpandingFieldsGrow);

    auto* cacheSpin = new QSpinBox(perfTab);
    cacheSpin->setRange(128, 16384);
    cacheSpin->setSingleStep(128);
    cacheSpin->setSuffix(QStringLiteral(" MiB"));
    cacheSpin->setValue(working_.viewerDataCacheMiB);
    connect(cacheSpin, &QSpinBox::valueChanged, this, [this](int v) { working_.viewerDataCacheMiB = v; });
    perfForm->addRow(QStringLiteral("Result Memory Cache"), cacheSpin);

    auto* osprayChk = new QCheckBox(QStringLiteral("Enable ray-traced rendering by default"), perfTab);
    osprayChk->setEnabled(COOLLBM_HAS_OSPRAY != 0);
    osprayChk->setChecked(working_.enableOsprayRayTracing);
    connect(osprayChk, &QCheckBox::toggled, this, [this](bool on) { working_.enableOsprayRayTracing = on; });
    perfForm->addRow(QStringLiteral("Ray Tracing"), osprayChk);

    auto* sppSpin = new QSpinBox(perfTab);
    sppSpin->setRange(1, 64);
    sppSpin->setValue(working_.ospraySamplesPerPixel);
    connect(sppSpin, &QSpinBox::valueChanged, this, [this](int v) { working_.ospraySamplesPerPixel = v; });
    perfForm->addRow(QStringLiteral("Ray Tracing Samples"), sppSpin);

    auto* telSpin = new QSpinBox(perfTab);
    telSpin->setRange(100, 10000);
    telSpin->setSingleStep(100);
    telSpin->setSuffix(QStringLiteral(" ms"));
    telSpin->setValue(working_.telemetryIntervalMs);
    connect(telSpin, &QSpinBox::valueChanged, this, [this](int v) { working_.telemetryIntervalMs = v; });
    perfForm->addRow(QStringLiteral("Monitor Update Interval"), telSpin);

    auto* liveChk = new QCheckBox(QStringLiteral("Enable live 3D flow-field synchronization while solving"), perfTab);
    liveChk->setChecked(working_.liveSceneUpdates);
    connect(liveChk, &QCheckBox::toggled, this, [this](bool on) { working_.liveSceneUpdates = on; });
    perfForm->addRow(QStringLiteral("Live Scene Updates"), liveChk);

    auto* syncModeCombo = new QComboBox(perfTab);
    syncModeCombo->setMinimumHeight(26);
    syncModeCombo->addItem(QStringLiteral("Frontend Pull (Parallel Worker)"), static_cast<int>(LiveSyncMode::FrontendPull));
    syncModeCombo->addItem(QStringLiteral("Manual Pull Only (Zero Overhead)"), static_cast<int>(LiveSyncMode::ManualPull));
    syncModeCombo->addItem(QStringLiteral("Backend Stream (Continuous)"), static_cast<int>(LiveSyncMode::BackendStream));
    const int modeIdx = syncModeCombo->findData(static_cast<int>(working_.liveSyncMode));
    syncModeCombo->setCurrentIndex(modeIdx >= 0 ? modeIdx : 0);
    syncModeCombo->setEnabled(working_.liveSceneUpdates);
    connect(liveChk, &QCheckBox::toggled, syncModeCombo, &QWidget::setEnabled);
    connect(syncModeCombo, &QComboBox::currentIndexChanged, this, [this, syncModeCombo](int) {
        working_.liveSyncMode = static_cast<LiveSyncMode>(syncModeCombo->currentData().toInt());
    });
    perfForm->addRow(QStringLiteral("In-Situ Sync Mode"), syncModeCombo);

    auto* liveIntervalSpin = new QSpinBox(perfTab);
    liveIntervalSpin->setMinimumHeight(26);
    liveIntervalSpin->setRange(250, 30000);
    liveIntervalSpin->setSingleStep(250);
    liveIntervalSpin->setSuffix(QStringLiteral(" ms"));
    liveIntervalSpin->setValue(working_.liveSceneIntervalMs);
    liveIntervalSpin->setEnabled(working_.liveSceneUpdates);
    connect(liveChk, &QCheckBox::toggled, liveIntervalSpin, &QWidget::setEnabled);
    connect(liveIntervalSpin, &QSpinBox::valueChanged, this, [this](int v) { working_.liveSceneIntervalMs = v; });
    perfForm->addRow(QStringLiteral("Live Pull Interval"), liveIntervalSpin);

    auto* liveStrideCombo = new QComboBox(perfTab);
    liveStrideCombo->setMinimumHeight(26);
    liveStrideCombo->addItem(QStringLiteral("Automatic (Adaptive)"), 0);
    liveStrideCombo->addItem(QStringLiteral("Full Resolution (1x)"), 1);
    liveStrideCombo->addItem(QStringLiteral("Half Resolution (2x stride)"), 2);
    liveStrideCombo->addItem(QStringLiteral("Quarter Resolution (4x stride)"), 4);
    int sIdx = liveStrideCombo->findData(working_.liveSceneStride);
    liveStrideCombo->setCurrentIndex(sIdx >= 0 ? sIdx : 0);
    liveStrideCombo->setEnabled(working_.liveSceneUpdates);
    connect(liveChk, &QCheckBox::toggled, liveStrideCombo, &QWidget::setEnabled);
    connect(liveStrideCombo, &QComboBox::currentIndexChanged, this, [this, liveStrideCombo](int) {
        working_.liveSceneStride = liveStrideCombo->currentData().toInt();
    });
    perfForm->addRow(QStringLiteral("Live Scene Resolution"), liveStrideCombo);

    auto* hwSpin = new QSpinBox(perfTab);
    hwSpin->setRange(500, 10000);
    hwSpin->setSingleStep(250);
    hwSpin->setSuffix(QStringLiteral(" ms"));
    hwSpin->setValue(working_.performanceRefreshMs);
    connect(hwSpin, &QSpinBox::valueChanged, this, [this](int v) { working_.performanceRefreshMs = v; });
    perfForm->addRow(QStringLiteral("Hardware Poll Interval"), hwSpin);
    tabs->addTab(perfTab, QStringLiteral("Rendering && Live Monitoring"));

    auto* ecoTab = new QWidget(this);
    auto* ecoForm = new QFormLayout(ecoTab);
    ecoForm->setContentsMargins(12, 12, 12, 12);
    ecoForm->setSpacing(9);
    ecoForm->setFieldGrowthPolicy(QFormLayout::ExpandingFieldsGrow);

    auto makePathRow = [&](const QString& initVal, bool dirMode, std::function<void(const QString&)> setter) {
        auto* w = new QWidget(ecoTab);
        auto* h = new QHBoxLayout(w);
        h->setContentsMargins(0, 0, 0, 0);
        h->setSpacing(4);
        auto* edit = new QLineEdit(initVal, w);
        auto* btn = new QPushButton(QStringLiteral("..."), w);
        btn->setFixedWidth(30);
        h->addWidget(edit, 1);
        h->addWidget(btn);
        connect(edit, &QLineEdit::textChanged, this, [setter](const QString& t) { setter(t.trimmed()); });
        connect(btn, &QPushButton::clicked, this, [this, edit, dirMode]() {
            const QString p = dirMode
                ? QFileDialog::getExistingDirectory(this, QStringLiteral("Select Directory"), edit->text())
                : QFileDialog::getOpenFileName(this, QStringLiteral("Select Executable"), edit->text());
            if (!p.isEmpty()) edit->setText(p);
        });
        return w;
    };
    ecoForm->addRow(QStringLiteral("CoolLBM Solver"),
                    makePathRow(working_.solverExecutableOverride, false, [this](const QString& s) { working_.solverExecutableOverride = s; }));
    ecoForm->addRow(QStringLiteral("MPI Launcher"),
                    makePathRow(working_.mpiExecPath, false, [this](const QString& s) { working_.mpiExecPath = s; }));
    ecoForm->addRow(QStringLiteral("FFmpeg"),
                    makePathRow(working_.ffmpegPath, false, [this](const QString& s) { working_.ffmpegPath = s; }));

    auto* pluginEdit = new QPlainTextEdit(working_.pluginSearchPaths.join('\n'), ecoTab);
    pluginEdit->setMaximumHeight(88);
    connect(pluginEdit, &QPlainTextEdit::textChanged, this, [this, pluginEdit]() {
        working_.pluginSearchPaths = pluginEdit->toPlainText().split('\n', Qt::SkipEmptyParts);
    });
    ecoForm->addRow(QStringLiteral("Plugin Search Paths"), pluginEdit);

    auto* feedEdit = new QLineEdit(working_.updateFeedUrl, ecoTab);
    connect(feedEdit, &QLineEdit::textChanged, this, [this](const QString& s) { working_.updateFeedUrl = s.trimmed(); });
    ecoForm->addRow(QStringLiteral("Update Feed URL"), feedEdit);
    tabs->addTab(ecoTab, QStringLiteral("Solver && External Tools"));

    root->addWidget(makeFooterSeparator(this));
    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel, this);
    styleDialogButtons(buttons, QStringLiteral("Save"));
    root->addWidget(buttons);
    connect(buttons, &QDialogButtonBox::accepted, this, &QDialog::accept);
    connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
    connect(this, &QDialog::rejected, this, [current, livePreviewCallback]() {
        if (livePreviewCallback) livePreviewCallback(current.themeMode, current.fontDensity);
    });
}

// ---------------------------------------------------------------------------
// UpdateDialog
// ---------------------------------------------------------------------------
UpdateDialog::UpdateDialog(UpdateManager* manager,
                           const QString& feedUrl,
                           const QString& updatesRoot,
                           QWidget* parent)
    : QDialog(parent)
    , manager_(manager)
    , updatesRoot_(updatesRoot) {
    setWindowTitle(QStringLiteral("Software Updates"));
    resize(550, 390);

    auto* root = new QVBoxLayout(this);
    root->setContentsMargins(12, 10, 12, 10);
    root->setSpacing(8);

    const SlotStatusInfo slot = UpdateManager::readSlotStatus(updatesRoot_);
    auto* slotLabel = new QLabel(
        QStringLiteral("Installed Version: %1").arg(QStringLiteral(COOLLBM_GUI_VERSION)),
        this);
    slotLabel->setStyleSheet(QStringLiteral("font-weight: 600;"));
    root->addWidget(slotLabel);

    auto* statusLbl = new QLabel(QStringLiteral("Ready to check for updates."), this);
    statusLbl->setObjectName(QStringLiteral("mutedLabel"));
    statusLbl->setWordWrap(true);
    root->addWidget(statusLbl);

    auto* notesBox = new QPlainTextEdit(this);
    notesBox->setReadOnly(true);
    root->addWidget(notesBox, 1);

    auto* prog = new QProgressBar(this);
    prog->setRange(0, 100);
    prog->setValue(0);
    prog->setFixedHeight(8);
    prog->setTextVisible(false);
    root->addWidget(prog);

    root->addWidget(makeFooterSeparator(this));
    auto* row = new QHBoxLayout();
    auto* checkBtn = new QPushButton(QStringLiteral("Check for Updates"), this);
    checkBtn->setProperty("primary", true);
    checkBtn->style()->unpolish(checkBtn);
    checkBtn->style()->polish(checkBtn);
    auto* dlBtn = new QPushButton(QStringLiteral("Download && Stage"), this);
    auto* rbBtn = new QPushButton(QStringLiteral("Rollback"), this);
    auto* closeBtn = new QPushButton(QStringLiteral("Close"), this);
    dlBtn->setEnabled(false);
    rbBtn->setEnabled(!slot.previousSlot.isEmpty());
    row->addWidget(checkBtn);
    row->addWidget(dlBtn);
    row->addWidget(rbBtn);
    row->addStretch(1);
    row->addWidget(closeBtn);
    root->addLayout(row);

    connect(checkBtn, &QPushButton::clicked, this, [this, feedUrl, statusLbl]() {
        statusLbl->setText(QStringLiteral("Checking %1 ...").arg(feedUrl));
        manager_->checkForUpdates(feedUrl);
    });
    connect(dlBtn, &QPushButton::clicked, this, [this, statusLbl]() {
        statusLbl->setText(QStringLiteral("Downloading and verifying update package..."));
        manager_->downloadAndStage(lastInfo_, updatesRoot_);
    });
    connect(rbBtn, &QPushButton::clicked, this, [this, statusLbl, slotLabel]() {
        SlotStatusInfo rolled;
        QString msg;
        if (UpdateManager::rollbackToPreviousSlot(updatesRoot_, rolled, msg)) {
            statusLbl->setText(msg);
            slotLabel->setText(QStringLiteral("Installed Version: %1 (Restored)").arg(QStringLiteral(COOLLBM_GUI_VERSION)));
        } else {
            statusLbl->setText(msg);
        }
    });
    connect(closeBtn, &QPushButton::clicked, this, &QDialog::accept);

    connect(manager_, &UpdateManager::checkFinished, this, [this, statusLbl, notesBox, dlBtn](bool ok, const UpdateManifestInfo& info, const QString& err) {
        if (!ok) {
            statusLbl->setText(QStringLiteral("Check failed: %1").arg(err));
            return;
        }
        lastInfo_ = info;
        if (info.updateAvailable) {
            statusLbl->setText(QStringLiteral("Update available: %1 (installed %2)").arg(info.latestVersion, info.currentVersion));
            dlBtn->setEnabled(!info.downloadUrl.isEmpty());
        } else {
            statusLbl->setText(QStringLiteral("CoolLBM %1 is up to date.").arg(info.currentVersion));
            dlBtn->setEnabled(false);
        }
        notesBox->setPlainText(info.releaseNotes);
    });
    connect(manager_, &UpdateManager::downloadProgress, this, [prog](qint64 rec, qint64 tot) {
        if (tot > 0) prog->setValue(static_cast<int>(100 * rec / tot));
    });
    connect(manager_, &UpdateManager::stageFinished, this, [statusLbl, slotLabel, rbBtn](bool ok, const SlotStatusInfo& s, const QString& msg) {
        statusLbl->setText(msg);
        if (ok) {
            slotLabel->setText(QStringLiteral("Installed Version: %1 (Update staged)").arg(QStringLiteral(COOLLBM_GUI_VERSION)));
            rbBtn->setEnabled(!s.previousSlot.isEmpty());
        }
    });
}

// ---------------------------------------------------------------------------
// HpcExportDialog
// ---------------------------------------------------------------------------
HpcExportDialog::HpcExportDialog(const SimulationModel& model, QWidget* parent)
    : QDialog(parent) {
    setWindowTitle(QStringLiteral("Export HPC Cluster Bundle"));
    resize(540, 385);

    opts_.jobName = QString::fromStdString(model.deck.case_name);
    const int ranks = static_cast<int>(qMax<std::uint32_t>(1u, model.deck.gpu_split[0] * model.deck.gpu_split[1] * model.deck.gpu_split[2]));
    opts_.gpusPerNode = qMin(4, ranks);
    opts_.nodes = qMax(1, (ranks + opts_.gpusPerNode - 1) / opts_.gpusPerNode);
    opts_.tasksPerNode = opts_.gpusPerNode;
    opts_.cpusPerTask = 8;

    auto* root = new QVBoxLayout(this);
    root->setContentsMargins(12, 10, 12, 10);
    root->setSpacing(10);

    auto* form = new QFormLayout();
    form->setSpacing(8);
    form->setFieldGrowthPolicy(QFormLayout::ExpandingFieldsGrow);
    root->addLayout(form, 1);

    auto* dirRow = new QWidget(this);
    auto* dh = new QHBoxLayout(dirRow);
    dh->setContentsMargins(0, 0, 0, 0);
    dh->setSpacing(4);
    auto* dirEdit = new QLineEdit(dirRow);
    auto* browseBtn = new QPushButton(QStringLiteral("..."), dirRow);
    browseBtn->setFixedWidth(30);
    dh->addWidget(dirEdit, 1);
    dh->addWidget(browseBtn);
    connect(browseBtn, &QPushButton::clicked, this, [this, dirEdit]() {
        const QString d = QFileDialog::getExistingDirectory(this, QStringLiteral("Select Output Directory"));
        if (!d.isEmpty()) dirEdit->setText(d);
    });
    form->addRow(QStringLiteral("Target Directory"), dirRow);

    auto* jobEdit = new QLineEdit(opts_.jobName, this);
    auto* partEdit = new QLineEdit(opts_.partition, this);
    auto* acctEdit = new QLineEdit(opts_.account, this);
    auto* wallEdit = new QLineEdit(opts_.walltime, this);
    auto* nodesSpin = new QSpinBox(this); nodesSpin->setRange(1, 256); nodesSpin->setValue(opts_.nodes);
    auto* gpuSpin = new QSpinBox(this); gpuSpin->setRange(1, 16); gpuSpin->setValue(opts_.gpusPerNode);
    auto* cpuSpin = new QSpinBox(this); cpuSpin->setRange(1, 128); cpuSpin->setValue(opts_.cpusPerTask);
    auto* splitInfoLbl = new QLabel(this);
    splitInfoLbl->setObjectName(QStringLiteral("mutedLabel"));
    auto refreshSplitInfo = [=]() {
        const int tot = nodesSpin->value() * gpuSpin->value();
        splitInfoLbl->setText(QStringLiteral("%1 total rank(s) (deck gpu_split = [%2, %3, %4] = %5)")
                                  .arg(tot)
                                  .arg(model.deck.gpu_split[0])
                                  .arg(model.deck.gpu_split[1])
                                  .arg(model.deck.gpu_split[2])
                                  .arg(ranks));
    };
    refreshSplitInfo();
    connect(nodesSpin, qOverload<int>(&QSpinBox::valueChanged), this, [=](int) { refreshSplitInfo(); });
    connect(gpuSpin, qOverload<int>(&QSpinBox::valueChanged), this, [=](int) { refreshSplitInfo(); });

    auto* binEdit = new QLineEdit(opts_.remoteBinary, this);
    auto* modEdit = new QLineEdit(opts_.moduleCommands, this);
    auto* cudaMpiChk = new QCheckBox(QStringLiteral("Enable CUDA-Aware MPI (MPICH_GPU_SUPPORT_ENABLED=1 / COOLLBM_CUDA_AWARE_MPI=1)"), this);
    cudaMpiChk->setChecked(opts_.cudaAwareMpi);
    auto* copyChk = new QCheckBox(QStringLiteral("Bundle external STL, profile, and particle seed files"), this);
    copyChk->setChecked(true);

    form->addRow(QStringLiteral("Job Name"), jobEdit);
    form->addRow(QStringLiteral("Partition / Queue"), partEdit);
    form->addRow(QStringLiteral("Account"), acctEdit);
    form->addRow(QStringLiteral("Walltime"), wallEdit);
    form->addRow(QStringLiteral("Nodes"), nodesSpin);
    form->addRow(QStringLiteral("GPUs / Ranks per Node"), gpuSpin);
    form->addRow(QStringLiteral("CPUs per Task"), cpuSpin);
    form->addRow(QStringLiteral("Decomposition"), splitInfoLbl);
    form->addRow(QStringLiteral("Remote Binary"), binEdit);
    form->addRow(QStringLiteral("Module Commands"), modEdit);
    form->addRow(QStringLiteral("MPI Transport"), cudaMpiChk);
    form->addRow(QStringLiteral("Assets"), copyChk);

    root->addWidget(makeFooterSeparator(this));
    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel, this);
    styleDialogButtons(buttons, QStringLiteral("Export"));
    root->addWidget(buttons);

    connect(buttons, &QDialogButtonBox::accepted, this, [this, dirEdit, jobEdit, partEdit, acctEdit, wallEdit, nodesSpin, gpuSpin, cpuSpin, binEdit, modEdit, cudaMpiChk, copyChk]() {
        opts_.targetDir = dirEdit->text().trimmed();
        if (opts_.targetDir.isEmpty()) {
            QMessageBox::warning(this, QStringLiteral("Export"), QStringLiteral("Specify a target directory."));
            return;
        }
        opts_.jobName = jobEdit->text().trimmed();
        opts_.partition = partEdit->text().trimmed();
        opts_.account = acctEdit->text().trimmed();
        opts_.walltime = wallEdit->text().trimmed();
        opts_.nodes = nodesSpin->value();
        opts_.gpusPerNode = gpuSpin->value();
        opts_.tasksPerNode = gpuSpin->value();
        opts_.cpusPerTask = cpuSpin->value();
        opts_.remoteBinary = binEdit->text().trimmed();
        opts_.moduleCommands = modEdit->text().trimmed();
        opts_.cudaAwareMpi = cudaMpiChk->isChecked();
        opts_.copyExternalAssets = copyChk->isChecked();
        accept();
    });
    connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
}

// ---------------------------------------------------------------------------
// FlowFieldExportDialog (3D Bounding-Box ROI Flow-Field Export)
// ---------------------------------------------------------------------------
FlowFieldExportDialog::FlowFieldExportDialog(vtkDataSet* dataset,
                                             const QString& defaultBaseName,
                                             int totalLoadedFrames,
                                             const QString& defaultDirectory,
                                             std::function<void(bool, const double[6])> previewBoxCallback,
                                             QWidget* parent)
    : QDialog(parent)
    , previewBoxCallback_(std::move(previewBoxCallback)) {
    setWindowTitle(QStringLiteral("Export Flow Field"));
    resize(600, 560);

    double dsBounds[6] = {0.0, 1.0, 0.0, 1.0, 0.0, 1.0};
    if (dataset) {
        dataset->GetBounds(dsBounds);
        for (int i = 0; i < 6; ++i) opts_.bounds[i] = dsBounds[i];
    }

    const QString cleanBase = defaultBaseName.trimmed().isEmpty() ? QStringLiteral("flow_field") : defaultBaseName.trimmed();
    const QString initDir = defaultDirectory.trimmed().isEmpty() ? QDir::homePath() : defaultDirectory;
    opts_.outputPath = QDir(initDir).filePath(cleanBase + QStringLiteral(".") + FieldExporter::formatExtension(opts_.format));

    auto* root = new QVBoxLayout(this);
    root->setContentsMargins(12, 10, 12, 10);
    root->setSpacing(10);

    // 1. Format & Destination
    auto* destGrp = new QGroupBox(QStringLiteral("Destination && Format"), this);
    auto* destForm = new QFormLayout(destGrp);
    destForm->setContentsMargins(10, 10, 10, 10);
    destForm->setSpacing(8);
    destForm->setFieldGrowthPolicy(QFormLayout::ExpandingFieldsGrow);

    auto* fmtCombo = new QComboBox(destGrp);
    fmtCombo->setMinimumHeight(26);
    for (const FieldExportFormat f : {FieldExportFormat::Vti, FieldExportFormat::VtkLegacy,
                                      FieldExportFormat::Vtu, FieldExportFormat::Csv}) {
        fmtCombo->addItem(FieldExporter::formatDisplayName(f), static_cast<int>(f));
    }
    destForm->addRow(QStringLiteral("Format"), fmtCombo);

    auto* scopeCombo = new QComboBox(destGrp);
    scopeCombo->setMinimumHeight(26);
    scopeCombo->addItem(QStringLiteral("Current Frame"), false);
    if (totalLoadedFrames > 1) {
        scopeCombo->addItem(QStringLiteral("All Loaded Frames (%1)").arg(totalLoadedFrames), true);
    }
    destForm->addRow(QStringLiteral("Time Scope"), scopeCombo);

    auto* pathRow = new QWidget(destGrp);
    auto* pathLay = new QHBoxLayout(pathRow);
    pathLay->setContentsMargins(0, 0, 0, 0);
    pathLay->setSpacing(4);
    auto* pathEdit = new QLineEdit(opts_.outputPath, pathRow);
    pathEdit->setMinimumHeight(26);
    auto* browseBtn = new QPushButton(QStringLiteral("..."), pathRow);
    browseBtn->setFixedSize(30, 26);
    pathLay->addWidget(pathEdit, 1);
    pathLay->addWidget(browseBtn);
    destForm->addRow(QStringLiteral("Output Path"), pathRow);

    auto* strideSpin = new QSpinBox(destGrp);
    strideSpin->setMinimumHeight(26);
    strideSpin->setRange(1, 16);
    strideSpin->setValue(1);
    strideSpin->setToolTip(QStringLiteral("Uniform cell sampling stride (1 = full resolution)"));
    destForm->addRow(QStringLiteral("Sampling Stride"), strideSpin);
    root->addWidget(destGrp);

    // 2. Optional 3D Bounding Box (ROI)
    auto* boxGrp = new QGroupBox(QStringLiteral("3D Bounding Box (Region of Interest)"), this);
    auto* boxLay = new QVBoxLayout(boxGrp);
    boxLay->setContentsMargins(10, 10, 10, 10);
    boxLay->setSpacing(8);

    auto* topBoxRow = new QHBoxLayout();
    auto* useBoxChk = new QCheckBox(QStringLiteral("Restrict export to 3D bounding box"), boxGrp);
    useBoxChk->setChecked(false);
    auto* resetBoxBtn = new QPushButton(QStringLiteral("Reset to Full Domain"), boxGrp);
    resetBoxBtn->setEnabled(false);
    topBoxRow->addWidget(useBoxChk, 1);
    topBoxRow->addWidget(resetBoxBtn);
    boxLay->addLayout(topBoxRow);

    auto* grid = new QGridLayout();
    grid->setHorizontalSpacing(8);
    grid->setVerticalSpacing(6);
    std::array<QDoubleSpinBox*, 6> boundSpins{};
    const char* axisNames[3] = {"X", "Y", "Z"};
    for (int a = 0; a < 3; ++a) {
        grid->addWidget(new QLabel(QStringLiteral("%1 Min").arg(QLatin1String(axisNames[a])), boxGrp), a, 0);
        auto* spMin = new QDoubleSpinBox(boxGrp);
        spMin->setMinimumHeight(26);
        spMin->setDecimals(4);
        spMin->setRange(-1.0e9, 1.0e9);
        spMin->setSingleStep(qMax(1.0e-3, (dsBounds[2 * a + 1] - dsBounds[2 * a]) * 0.05));
        spMin->setValue(dsBounds[2 * a]);
        spMin->setEnabled(false);
        grid->addWidget(spMin, a, 1);
        boundSpins[2 * a] = spMin;

        grid->addWidget(new QLabel(QStringLiteral("%1 Max").arg(QLatin1String(axisNames[a])), boxGrp), a, 2);
        auto* spMax = new QDoubleSpinBox(boxGrp);
        spMax->setMinimumHeight(26);
        spMax->setDecimals(4);
        spMax->setRange(-1.0e9, 1.0e9);
        spMax->setSingleStep(qMax(1.0e-3, (dsBounds[2 * a + 1] - dsBounds[2 * a]) * 0.05));
        spMax->setValue(dsBounds[2 * a + 1]);
        spMax->setEnabled(false);
        grid->addWidget(spMax, a, 3);
        boundSpins[2 * a + 1] = spMax;
    }
    boxLay->addLayout(grid);
    root->addWidget(boxGrp);

    // 3. Field Selection
    auto* fieldGrp = new QGroupBox(QStringLiteral("Fields to Export"), this);
    auto* fieldLay = new QVBoxLayout(fieldGrp);
    fieldLay->setContentsMargins(10, 10, 10, 10);
    fieldLay->setSpacing(6);

    auto* fieldList = new QListWidget(fieldGrp);
    fieldList->setMaximumHeight(112);
    fieldList->setSpacing(2);
    fieldList->setStyleSheet(QStringLiteral("QListWidget::item { padding: 3px 6px; }"));
    if (dataset && dataset->GetPointData()) {
        vtkPointData* pd = dataset->GetPointData();
        for (int i = 0; i < pd->GetNumberOfArrays(); ++i) {
            vtkDataArray* a = pd->GetArray(i);
            if (!a || !a->GetName()) continue;
            const QString nm = QString::fromUtf8(a->GetName());
            auto* it = new QListWidgetItem(
                QStringLiteral("  %1 (%2)").arg(nm, a->GetNumberOfComponents() == 3 ? QStringLiteral("Vector") : QStringLiteral("Scalar")),
                fieldList);
            it->setData(Qt::UserRole, nm);
            it->setFlags(it->flags() | Qt::ItemIsUserCheckable);
            it->setCheckState(Qt::Checked);
        }
    }
    fieldLay->addWidget(fieldList);

    auto* derivedRow = new QHBoxLayout();
    auto* vortChk = new QCheckBox(QStringLiteral("Compute Vorticity"), fieldGrp);
    auto* qcritChk = new QCheckBox(QStringLiteral("Compute Q-Criterion"), fieldGrp);
    derivedRow->addWidget(vortChk);
    derivedRow->addWidget(qcritChk);
    derivedRow->addStretch(1);
    fieldLay->addLayout(derivedRow);
    root->addWidget(fieldGrp, 1);

    // Live estimate summary
    auto* estLabel = new QLabel(this);
    estLabel->setObjectName(QStringLiteral("mutedLabel"));
    root->addWidget(estLabel);

    root->addWidget(makeFooterSeparator(this));
    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel, this);
    styleDialogButtons(buttons, QStringLiteral("Export"));
    root->addWidget(buttons);
    QPushButton* exportBtn = buttons->button(QDialogButtonBox::Ok);

    auto syncOptionsAndEstimate = [this, dataset, fmtCombo, scopeCombo, pathEdit, strideSpin,
                                   useBoxChk, boundSpins, fieldList, vortChk, qcritChk, estLabel, exportBtn]() {
        opts_.format = static_cast<FieldExportFormat>(fmtCombo->currentData().toInt());
        opts_.exportAllFrames = scopeCombo->currentData().toBool();
        opts_.outputPath = pathEdit->text().trimmed();
        opts_.stride = strideSpin->value();
        opts_.useBoundingBox = useBoxChk->isChecked();
        for (int i = 0; i < 6; ++i) opts_.bounds[i] = boundSpins[i]->value();
        opts_.selectedFields.clear();
        opts_.restrictSelectedFields = true;
        for (int i = 0; i < fieldList->count(); ++i) {
            auto* it = fieldList->item(i);
            if (it->checkState() == Qt::Checked) {
                opts_.selectedFields.append(it->data(Qt::UserRole).toString());
            }
        }
        opts_.computeVorticity = vortChk->isChecked();
        opts_.computeQCriterion = qcritChk->isChecked();

        const bool anyFieldSelected = !opts_.selectedFields.isEmpty() || opts_.computeVorticity || opts_.computeQCriterion;
        const FieldExportEstimate est = FieldExporter::estimate(dataset, opts_);
        if (!anyFieldSelected) {
            estLabel->setText(QStringLiteral("Select at least one native or derived field to export."));
        } else {
            estLabel->setText(est.valid
                                  ? QStringLiteral("Estimated output: %1").arg(est.message)
                                  : est.message);
        }
        if (exportBtn) {
            exportBtn->setEnabled(est.valid && anyFieldSelected && !opts_.outputPath.isEmpty());
        }
        if (previewBoxCallback_) {
            previewBoxCallback_(opts_.useBoundingBox && est.valid, opts_.bounds.data());
        }
    };

    connect(fmtCombo, &QComboBox::currentIndexChanged, this, [pathEdit, fmtCombo, scopeCombo, syncOptionsAndEstimate](int) {
        if (!scopeCombo->currentData().toBool()) {
            const QString ext = FieldExporter::formatExtension(static_cast<FieldExportFormat>(fmtCombo->currentData().toInt()));
            QFileInfo fi(pathEdit->text().trimmed());
            if (!fi.completeBaseName().isEmpty()) {
                pathEdit->setText(QDir(fi.absolutePath()).filePath(fi.completeBaseName() + QStringLiteral(".") + ext));
            }
        }
        syncOptionsAndEstimate();
    });
    connect(scopeCombo, &QComboBox::currentIndexChanged, this, [pathEdit, fmtCombo, scopeCombo, cleanBase, initDir, syncOptionsAndEstimate](int) {
        if (scopeCombo->currentData().toBool()) {
            QFileInfo fi(pathEdit->text().trimmed());
            pathEdit->setText(fi.isDir() ? fi.absoluteFilePath() : fi.absolutePath());
        } else {
            const QString ext = FieldExporter::formatExtension(static_cast<FieldExportFormat>(fmtCombo->currentData().toInt()));
            const QString dir = QFileInfo(pathEdit->text().trimmed()).isDir() ? pathEdit->text().trimmed() : initDir;
            pathEdit->setText(QDir(dir).filePath(cleanBase + QStringLiteral(".") + ext));
        }
        syncOptionsAndEstimate();
    });
    connect(browseBtn, &QPushButton::clicked, this, [this, pathEdit, fmtCombo, scopeCombo, syncOptionsAndEstimate]() {
        if (scopeCombo->currentData().toBool()) {
            const QString dir = QFileDialog::getExistingDirectory(this, QStringLiteral("Select Export Directory"), pathEdit->text());
            if (!dir.isEmpty()) pathEdit->setText(dir);
        } else {
            const auto fmt = static_cast<FieldExportFormat>(fmtCombo->currentData().toInt());
            const QString ext = FieldExporter::formatExtension(fmt);
            const QString filter = QStringLiteral("%1 (*.%2)").arg(FieldExporter::formatDisplayName(fmt), ext);
            const QString p = QFileDialog::getSaveFileName(this, QStringLiteral("Export Flow Field"), pathEdit->text(), filter);
            if (!p.isEmpty()) pathEdit->setText(p);
        }
        syncOptionsAndEstimate();
    });
    connect(pathEdit, &QLineEdit::textChanged, this, [syncOptionsAndEstimate](const QString&) { syncOptionsAndEstimate(); });
    connect(strideSpin, &QSpinBox::valueChanged, this, [syncOptionsAndEstimate](int) { syncOptionsAndEstimate(); });
    connect(useBoxChk, &QCheckBox::toggled, this, [boundSpins, resetBoxBtn, syncOptionsAndEstimate](bool on) {
        for (auto* sp : boundSpins) sp->setEnabled(on);
        resetBoxBtn->setEnabled(on);
        syncOptionsAndEstimate();
    });
    connect(resetBoxBtn, &QPushButton::clicked, this, [boundSpins, dsBounds, syncOptionsAndEstimate]() {
        for (int i = 0; i < 6; ++i) boundSpins[i]->setValue(dsBounds[i]);
        syncOptionsAndEstimate();
    });
    for (auto* sp : boundSpins) {
        connect(sp, qOverload<double>(&QDoubleSpinBox::valueChanged), this, [syncOptionsAndEstimate](double) {
            syncOptionsAndEstimate();
        });
    }
    connect(fieldList, &QListWidget::itemChanged, this, [syncOptionsAndEstimate](QListWidgetItem*) { syncOptionsAndEstimate(); });
    connect(vortChk, &QCheckBox::toggled, this, [syncOptionsAndEstimate](bool) { syncOptionsAndEstimate(); });
    connect(qcritChk, &QCheckBox::toggled, this, [syncOptionsAndEstimate](bool) { syncOptionsAndEstimate(); });

    connect(buttons, &QDialogButtonBox::accepted, this, [this, syncOptionsAndEstimate]() {
        syncOptionsAndEstimate();
        accept();
    });
    connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);

    applyPresetFn_ = [useBoxChk, boundSpins, vortChk, qcritChk, syncOptionsAndEstimate](
                         const std::array<double, 6>& bounds, bool compVort, bool compQ) {
        useBoxChk->setChecked(true);
        for (int i = 0; i < 6; ++i) {
            boundSpins[i]->setValue(bounds[i]);
        }
        vortChk->setChecked(compVort);
        qcritChk->setChecked(compQ);
        syncOptionsAndEstimate();
    };

    syncOptionsAndEstimate();
}

void FlowFieldExportDialog::applyBoundingBoxPreset(const std::array<double, 6>& bounds,
                                                   bool computeVorticity,
                                                   bool computeQCriterion) {
    if (applyPresetFn_) applyPresetFn_(bounds, computeVorticity, computeQCriterion);
}

FlowFieldExportDialog::~FlowFieldExportDialog() {
    if (previewBoxCallback_) {
        const double empty[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        previewBoxCallback_(false, empty);
    }
}

// ---------------------------------------------------------------------------
// ClearSolutionDialog
// ---------------------------------------------------------------------------
ClearSolutionDialog::ClearSolutionDialog(bool hasCheckpoint,
                                         std::uint64_t checkpointStep,
                                         bool externalResultsDir,
                                         QWidget* parent)
    : QDialog(parent) {
    setWindowTitle(QStringLiteral("Clear Solution"));
    resize(440, 260);

    auto* root = new QVBoxLayout(this);
    root->setContentsMargins(12, 10, 12, 10);
    root->setSpacing(10);

    auto* desc = new QLabel(
        QStringLiteral("Select which generated solution data to clear. Geometry, physics models, "
                       "derived parts, scenes, and color maps will be preserved."),
        this);
    desc->setWordWrap(true);
    root->addWidget(desc);

    auto* grp = new QGroupBox(QStringLiteral("Solution Data to Clear"), this);
    auto* lay = new QVBoxLayout(grp);
    lay->setContentsMargins(10, 10, 10, 10);
    lay->setSpacing(7);

    auto* fieldsChk = new QCheckBox(QStringLiteral("Flow-field snapshots and active 3D solution data"), grp);
    fieldsChk->setChecked(opts_.clearFields);
    auto* chkptChk = new QCheckBox(
        hasCheckpoint
            ? QStringLiteral("Saved restart checkpoint (Step %1)").arg(static_cast<qulonglong>(checkpointStep))
            : QStringLiteral("Saved restart checkpoints"),
        grp);
    chkptChk->setChecked(opts_.clearCheckpoints);
    auto* monChk = new QCheckBox(QStringLiteral("Monitor history, residuals, forces, energy, and probe plots"), grp);
    monChk->setChecked(opts_.clearMonitors);
    auto* conChk = new QCheckBox(QStringLiteral("Clear Output console log"), grp);
    conChk->setChecked(opts_.clearConsole);

    lay->addWidget(fieldsChk);
    lay->addWidget(chkptChk);
    lay->addWidget(monChk);
    lay->addWidget(conChk);
    root->addWidget(grp);

    if (externalResultsDir) {
        auto* note = new QLabel(
            QStringLiteral("Note: The currently loaded external results folder will be unloaded from the workspace without deleting external files on disk."),
            this);
        note->setObjectName(QStringLiteral("mutedLabel"));
        note->setWordWrap(true);
        root->addWidget(note);
    }

    root->addStretch(1);
    root->addWidget(makeFooterSeparator(this));
    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel, this);
    styleDialogButtons(buttons, QStringLiteral("Clear Solution"));
    root->addWidget(buttons);

    connect(fieldsChk, &QCheckBox::toggled, this, [this](bool v) { opts_.clearFields = v; });
    connect(chkptChk, &QCheckBox::toggled, this, [this](bool v) { opts_.clearCheckpoints = v; });
    connect(monChk, &QCheckBox::toggled, this, [this](bool v) { opts_.clearMonitors = v; });
    connect(conChk, &QCheckBox::toggled, this, [this](bool v) { opts_.clearConsole = v; });
    connect(buttons, &QDialogButtonBox::accepted, this, &QDialog::accept);
    connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
}

// ---------------------------------------------------------------------------
// AboutCoolLbmDialog
// ---------------------------------------------------------------------------
AboutCoolLbmDialog::AboutCoolLbmDialog(ThemeMode mode, const QString& solverInfoText, QWidget* parent)
    : QDialog(parent) {
    setWindowTitle(QStringLiteral("About CoolLBM"));
    resize(540, 360);

    const ThemeSpec spec = ThemeManager::spec(mode);
    const bool dark = spec.window.lightness() < 128;

    auto* root = new QVBoxLayout(this);
    root->setContentsMargins(14, 12, 14, 12);
    root->setSpacing(10);

    auto* banner = new QLabel(this);
    banner->setPixmap(VectorIcons::appLogoBanner(500, 92, dark ? QColor("#eef5fa") : QColor("#122634"), spec.highlight));
    root->addWidget(banner);

    auto* info = new QLabel(
        QStringLiteral("<b>CoolLBM Desktop %1</b><br>"
                       "GPU Lattice Boltzmann Computational Fluid Dynamics Workbench.<br>"
                       "Immersed boundary flow, multi-level vertical nesting, large-eddy turbulence modeling, "
                       "thermal transport, and Lagrangian particle tracking.")
            .arg(QStringLiteral(COOLLBM_GUI_VERSION)),
        this);
    info->setWordWrap(true);
    root->addWidget(info);

    auto* solverBox = new QPlainTextEdit(this);
    solverBox->setReadOnly(true);
    solverBox->setMaximumHeight(115);
    solverBox->setPlainText(solverInfoText.isEmpty() ? QStringLiteral("Solver binary not detected.") : solverInfoText);
    root->addWidget(solverBox, 1);

    root->addWidget(makeFooterSeparator(this));
    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Ok, this);
    styleDialogButtons(buttons);
    root->addWidget(buttons);
    connect(buttons, &QDialogButtonBox::accepted, this, &QDialog::accept);
}

// ---------------------------------------------------------------------------
// SpectralAnalysisDialog (FFT / PSD / Strouhal Number Analyzer)
// ---------------------------------------------------------------------------
SpectralAnalysisDialog::SpectralAnalysisDialog(const QVector<PlotSeries>& availableSeries,
                                               double defaultDtScale,
                                               double defaultRefLength,
                                               double defaultRefVelocity,
                                               ThemeMode themeMode,
                                               QWidget* parent)
    : QDialog(parent) {
    setWindowTitle(QStringLiteral("Spectral Analysis (FFT / Strouhal)"));
    resize(780, 560);

    auto* root = new QVBoxLayout(this);
    root->setContentsMargins(12, 10, 12, 10);
    root->setSpacing(10);

    auto* ctrlGrp = new QGroupBox(QStringLiteral("Signal && Spectral Settings"), this);
    auto* grid = new QGridLayout(ctrlGrp);
    grid->setContentsMargins(10, 10, 10, 10);
    grid->setHorizontalSpacing(10);
    grid->setVerticalSpacing(6);

    auto* seriesCombo = new QComboBox(ctrlGrp);
    seriesCombo->setMinimumHeight(26);
    for (const auto& s : availableSeries) {
        if (!s.points.isEmpty()) {
            seriesCombo->addItem(QStringLiteral("%1 (%2 pts)").arg(s.name).arg(s.points.size()), s.name);
        }
    }

    auto* winCombo = new QComboBox(ctrlGrp);
    winCombo->setMinimumHeight(26);
    winCombo->addItem(QStringLiteral("Hann"), static_cast<int>(SpectralWindow::Hann));
    winCombo->addItem(QStringLiteral("Hamming"), static_cast<int>(SpectralWindow::Hamming));
    winCombo->addItem(QStringLiteral("Rectangular"), static_cast<int>(SpectralWindow::Rectangular));

    auto* xAxisCombo = new QComboBox(ctrlGrp);
    xAxisCombo->setMinimumHeight(26);
    xAxisCombo->addItem(QStringLiteral("Frequency f (Hz)"), 0);
    xAxisCombo->addItem(QStringLiteral("Strouhal Number St = f*D/U"), 1);

    auto* dtScaleSpin = new QDoubleSpinBox(ctrlGrp);
    dtScaleSpin->setMinimumHeight(26);
    dtScaleSpin->setDecimals(8);
    dtScaleSpin->setRange(1.0e-9, 1.0e6);
    dtScaleSpin->setValue(defaultDtScale > 0.0 ? defaultDtScale : 1.0);
    dtScaleSpin->setToolTip(QStringLiteral("Multiplier converting X-axis units to seconds (set to dt if X is Step)"));

    auto* trimSpin = new QSpinBox(ctrlGrp);
    trimSpin->setMinimumHeight(26);
    trimSpin->setRange(0, 80);
    trimSpin->setValue(10);
    trimSpin->setSuffix(QStringLiteral(" %"));

    auto* refLenSpin = new QDoubleSpinBox(ctrlGrp);
    refLenSpin->setMinimumHeight(26);
    refLenSpin->setDecimals(5);
    refLenSpin->setRange(1.0e-5, 1.0e6);
    refLenSpin->setValue(defaultRefLength > 0.0 ? defaultRefLength : 1.0);

    auto* refVelSpin = new QDoubleSpinBox(ctrlGrp);
    refVelSpin->setMinimumHeight(26);
    refVelSpin->setDecimals(4);
    refVelSpin->setRange(1.0e-5, 1.0e6);
    refVelSpin->setValue(defaultRefVelocity > 0.0 ? defaultRefVelocity : 1.0);

    auto* logChk = new QCheckBox(QStringLiteral("Logarithmic PSD axis"), ctrlGrp);
    logChk->setChecked(true);

    grid->addWidget(new QLabel(QStringLiteral("Signal Series"), ctrlGrp), 0, 0);
    grid->addWidget(seriesCombo, 0, 1);
    grid->addWidget(new QLabel(QStringLiteral("Window Function"), ctrlGrp), 0, 2);
    grid->addWidget(winCombo, 0, 3);
    grid->addWidget(new QLabel(QStringLiteral("X-Axis Scale to s"), ctrlGrp), 1, 0);
    grid->addWidget(dtScaleSpin, 1, 1);
    grid->addWidget(new QLabel(QStringLiteral("Trim Initial Transient"), ctrlGrp), 1, 2);
    grid->addWidget(trimSpin, 1, 3);
    grid->addWidget(new QLabel(QStringLiteral("Ref Length D"), ctrlGrp), 2, 0);
    grid->addWidget(refLenSpin, 2, 1);
    grid->addWidget(new QLabel(QStringLiteral("Ref Velocity U"), ctrlGrp), 2, 2);
    grid->addWidget(refVelSpin, 2, 3);
    grid->addWidget(new QLabel(QStringLiteral("Spectrum Axis"), ctrlGrp), 3, 0);
    grid->addWidget(xAxisCombo, 3, 1);
    grid->addWidget(logChk, 3, 2, 1, 2);
    root->addWidget(ctrlGrp);

    auto* summaryLabel = new QLabel(QStringLiteral("Select a monitor series with at least 8 samples."), this);
    summaryLabel->setObjectName(QStringLiteral("mutedLabel"));
    root->addWidget(summaryLabel);

    auto* plot = new PlotWidget(QStringLiteral("Power Spectral Density"), QStringLiteral("Frequency (Hz)"), QStringLiteral("PSD"), this);
    plot->applyTheme(themeMode);
    plot->setLogScaleY(true);
    root->addWidget(plot, 1);

    auto recompute = [availableSeries, seriesCombo, winCombo, xAxisCombo, dtScaleSpin, trimSpin, refLenSpin, refVelSpin, logChk, summaryLabel, plot]() {
        const QString targetName = seriesCombo->currentData().toString();
        const PlotSeries* chosen = nullptr;
        for (const auto& s : availableSeries) {
            if (s.name == targetName) { chosen = &s; break; }
        }
        if (!chosen) {
            plot->clearSeries();
            summaryLabel->setText(QStringLiteral("No signal series available."));
            return;
        }
        const auto win = static_cast<SpectralWindow>(winCombo->currentData().toInt());
        const SpectralResult r = SpectralAnalyzer::compute(
            chosen->points,
            dtScaleSpin->value(),
            static_cast<double>(trimSpin->value()) / 100.0,
            win,
            refLenSpin->value(),
            refVelSpin->value(),
            true);
        if (!r.valid) {
            plot->clearSeries();
            summaryLabel->setText(r.error);
            return;
        }
        const bool useSt = (xAxisCombo->currentData().toInt() == 1);
        plot->setTitle(QStringLiteral("Power Spectral Density - %1").arg(chosen->name));
        plot->setAxisLabels(useSt ? QStringLiteral("Strouhal Number St = f*D/U") : QStringLiteral("Frequency f (Hz)"),
                            QStringLiteral("Power Spectral Density"));
        plot->setLogScaleY(logChk->isChecked());
        PlotSeries ps;
        ps.name = useSt ? QStringLiteral("PSD(St)") : QStringLiteral("PSD(f)");
        ps.color = QColor("#006487");
        ps.points = useSt ? r.strouhalCurve : r.psdCurve;
        plot->setSeries({ps});
        summaryLabel->setText(
            QStringLiteral("Peak Frequency f = %1 Hz  |  Strouhal St = %2  |  Peak Amp = %3  |  Mean = %4  |  RMS = %5  |  N_fft = %6 (fs = %7 Hz)")
                .arg(r.peakFrequencyHz, 0, 'g', 5)
                .arg(r.peakStrouhal, 0, 'f', 4)
                .arg(r.peakAmplitude, 0, 'g', 4)
                .arg(r.signalMean, 0, 'g', 4)
                .arg(r.signalRms, 0, 'g', 4)
                .arg(r.fftSize)
                .arg(r.sampleRateHz, 0, 'g', 4));
    };

    connect(seriesCombo, &QComboBox::currentIndexChanged, this, [recompute](int) { recompute(); });
    connect(winCombo, &QComboBox::currentIndexChanged, this, [recompute](int) { recompute(); });
    connect(xAxisCombo, &QComboBox::currentIndexChanged, this, [recompute](int) { recompute(); });
    connect(dtScaleSpin, qOverload<double>(&QDoubleSpinBox::valueChanged), this, [recompute](double) { recompute(); });
    connect(trimSpin, &QSpinBox::valueChanged, this, [recompute](int) { recompute(); });
    connect(refLenSpin, qOverload<double>(&QDoubleSpinBox::valueChanged), this, [recompute](double) { recompute(); });
    connect(refVelSpin, qOverload<double>(&QDoubleSpinBox::valueChanged), this, [recompute](double) { recompute(); });
    connect(logChk, &QCheckBox::toggled, this, [recompute](bool) { recompute(); });

    root->addWidget(makeFooterSeparator(this));
    auto* footRow = new QHBoxLayout();
    auto* btnCsv = new QPushButton(QStringLiteral("Export Spectrum CSV..."), this);
    auto* btnPng = new QPushButton(QStringLiteral("Save Spectrum PNG..."), this);
    connect(btnCsv, &QPushButton::clicked, plot, &PlotWidget::promptExportCsv);
    connect(btnPng, &QPushButton::clicked, plot, &PlotWidget::promptExportPng);
    footRow->addWidget(btnCsv);
    footRow->addWidget(btnPng);
    footRow->addStretch(1);
    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Close, this);
    styleDialogButtons(buttons);
    connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::accept);
    footRow->addWidget(buttons);
    root->addLayout(footRow);

    recompute();
}

// ---------------------------------------------------------------------------
// CustomFieldFunctionDialog
// ---------------------------------------------------------------------------
CustomFieldFunctionDialog::CustomFieldFunctionDialog(const UserFieldFunctionSpec& initial,
                                                     const QStringList& knownDatasetFields,
                                                     QWidget* parent)
    : QDialog(parent)
    , spec_(initial) {
    setWindowTitle(QStringLiteral("Custom Field Function"));
    resize(560, 360);

    auto* root = new QVBoxLayout(this);
    root->setContentsMargins(12, 10, 12, 10);
    root->setSpacing(10);

    auto* form = new QFormLayout();
    form->setSpacing(8);
    auto* nameEdit = new QLineEdit(spec_.name.isEmpty() ? QStringLiteral("Normalized Speed") : spec_.name, this);
    nameEdit->setMinimumHeight(26);
    auto* unitEdit = new QLineEdit(spec_.unit, this);
    unitEdit->setMinimumHeight(26);
    unitEdit->setPlaceholderText(QStringLiteral("e.g. -, Pa, m/s, 1/s"));
    auto* exprEdit = new QPlainTextEdit(spec_.expression.isEmpty() ? QStringLiteral("u_mag / U_ref") : spec_.expression, this);
    exprEdit->setMaximumHeight(92);

    form->addRow(QStringLiteral("Function Name"), nameEdit);
    form->addRow(QStringLiteral("Physical Unit"), unitEdit);
    form->addRow(QStringLiteral("Expression"), exprEdit);
    root->addLayout(form);

    auto* refGrp = new QGroupBox(QStringLiteral("Available Variables && Functions"), this);
    auto* refLay = new QVBoxLayout(refGrp);
    refLay->setContentsMargins(10, 8, 10, 8);
    auto* refTxt = new QLabel(
        QStringLiteral("<b>Flow Variables:</b> ux, uy, uz, u_mag, rho, p, cp, p_total, mach, T, x, y, z, "
                       "vort_x, vort_y, vort_z, vort_mag, q_crit, strain_rate, lambda2, U_ref, rho_ref, cs, q_inf<br>"
                       "<b>Math Functions:</b> sqrt, abs, sin, cos, tan, exp, log, log10, min(a,b), max(a,b), pow(a,b), clamp(x,lo,hi), pi, e"),
        refGrp);
    refTxt->setWordWrap(true);
    refTxt->setObjectName(QStringLiteral("mutedLabel"));
    refLay->addWidget(refTxt);
    root->addWidget(refGrp);

    auto* statusLbl = new QLabel(this);
    statusLbl->setWordWrap(true);
    root->addWidget(statusLbl);

    root->addWidget(makeFooterSeparator(this));
    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel, this);
    styleDialogButtons(buttons, QStringLiteral("Save Function"));
    root->addWidget(buttons);
    QPushButton* okBtn = buttons->button(QDialogButtonBox::Ok);

    auto validateNow = [nameEdit, exprEdit, statusLbl, okBtn, knownDatasetFields]() {
        const QString nm = nameEdit->text().trimmed();
        const QString ex = exprEdit->toPlainText().trimmed();
        QString err;
        const bool ok = !nm.isEmpty() && FieldFunctionEngine::validateExpression(ex, err, knownDatasetFields);
        if (nm.isEmpty()) err = QStringLiteral("Function name cannot be empty.");
        statusLbl->setText(ok ? QStringLiteral("Expression syntax valid.") : err);
        statusLbl->setStyleSheet(ok ? QStringLiteral("color: #1b7f4b;") : QStringLiteral("color: #b42318;"));
        if (okBtn) okBtn->setEnabled(ok);
    };

    connect(nameEdit, &QLineEdit::textChanged, this, [validateNow](const QString&) { validateNow(); });
    connect(exprEdit, &QPlainTextEdit::textChanged, this, [validateNow]() { validateNow(); });
    connect(buttons, &QDialogButtonBox::accepted, this, [this, nameEdit, unitEdit, exprEdit]() {
        spec_.name = nameEdit->text().trimmed();
        spec_.unit = unitEdit->text().trimmed();
        spec_.expression = exprEdit->toPlainText().trimmed();
        accept();
    });
    connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
    validateNow();
}

// ---------------------------------------------------------------------------
// CompareSolutionsDialog (Two-Solution Difference Field A - B)
// ---------------------------------------------------------------------------
CompareSolutionsDialog::CompareSolutionsDialog(const QString& currentFieldPath,
                                               const QString& timeAveragePath,
                                               QWidget* parent)
    : QDialog(parent)
    , pathA_(currentFieldPath)
    , pathB_(timeAveragePath) {
    setWindowTitle(QStringLiteral("Compare Two Solutions (Difference Field A - B)"));
    resize(580, 260);

    auto* root = new QVBoxLayout(this);
    root->setContentsMargins(12, 10, 12, 10);
    root->setSpacing(10);

    auto* desc = new QLabel(
        QStringLiteral("Compute exact flow-field difference (A - B), producing delta_velocity, delta_speed, "
                       "delta_rho, and delta_pressure. Selecting the time-averaged field as B yields instantaneous "
                       "turbulent fluctuations u' = u - u_avg."),
        this);
    desc->setWordWrap(true);
    root->addWidget(desc);

    auto* form = new QFormLayout();
    form->setSpacing(8);

    auto makeBrowseRow = [&](QLineEdit*& editOut, const QString& init) {
        auto* row = new QWidget(this);
        auto* lay = new QHBoxLayout(row);
        lay->setContentsMargins(0, 0, 0, 0);
        lay->setSpacing(4);
        editOut = new QLineEdit(init, row);
        editOut->setMinimumHeight(26);
        auto* btn = new QPushButton(QStringLiteral("..."), row);
        btn->setFixedSize(30, 26);
        lay->addWidget(editOut, 1);
        lay->addWidget(btn);
        connect(btn, &QPushButton::clicked, this, [this, editOut]() {
            const QString p = QFileDialog::getOpenFileName(
                this,
                QStringLiteral("Select Flow-Field Solution File"),
                editOut->text(),
                QStringLiteral("Flow Fields (*.vtk *.vtkhdf *.vti *.vtu *.vts *.vtr);;All Files (*.*)"));
            if (!p.isEmpty()) editOut->setText(p);
        });
        return row;
    };

    QLineEdit* editA = nullptr;
    QLineEdit* editB = nullptr;
    form->addRow(QStringLiteral("Solution A (Primary)"), makeBrowseRow(editA, pathA_));
    form->addRow(QStringLiteral("Solution B (Baseline)"), makeBrowseRow(editB, pathB_));
    root->addLayout(form);

    root->addStretch(1);
    root->addWidget(makeFooterSeparator(this));
    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel, this);
    styleDialogButtons(buttons, QStringLiteral("Compute Difference"));
    root->addWidget(buttons);

    connect(buttons, &QDialogButtonBox::accepted, this, [this, editA, editB]() {
        pathA_ = editA->text().trimmed();
        pathB_ = editB->text().trimmed();
        if (pathA_.isEmpty() || pathB_.isEmpty()) {
            QMessageBox::warning(this, QStringLiteral("Compare Solutions"),
                                 QStringLiteral("Please select both Solution A and Solution B files."));
            return;
        }
        accept();
    });
    connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
}

} // namespace coollbm::gui
