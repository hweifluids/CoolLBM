#include "Dialogs.hpp"

#include "app/ThemeManager.hpp"
#include "app/VectorIcons.hpp"

#include <QCheckBox>
#include <QComboBox>
#include <QDialogButtonBox>
#include <QFileDialog>
#include <QFormLayout>
#include <QFrame>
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

    auto* hdr = new QLabel(QStringLiteral("Start from a blank STAR-CCM+-style workspace or select a validated reference case:"), this);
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
         QStringLiteral("External bluff-body flow with far-field nudging, top sponge damping, and wake line probe.")}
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
        QStringLiteral("MRT (Multi-Relaxation-Time)")
    });
    collCombo->setCurrentIndex(working_.collision == Collision_Operator::TRT ? 1
                                 : (working_.collision == Collision_Operator::MRT ? 2 : 0));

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
    discForm->addRow(QStringLiteral("DDF Storage"), ddfCombo);
    discForm->addRow(QStringLiteral("Unit System"), unitCombo);
    col1->addWidget(discBox);

    auto* turbBox = new QGroupBox(QStringLiteral("Viscous Regime && Wall Treatment"), this);
    auto* turbLay = new QVBoxLayout(turbBox);
    turbLay->setSpacing(7);
    auto* radLam = new QRadioButton(QStringLiteral("Laminar (Direct LBM)"), turbBox);
    auto* radLes = new QRadioButton(QStringLiteral("Smagorinsky-Lilly LES"), turbBox);
    radLam->setChecked(!working_.sgs.enabled);
    radLes->setChecked(working_.sgs.enabled);
    auto* chkWall = new QCheckBox(QStringLiteral("Equilibrium Log-Law Wall Model"), turbBox);
    chkWall->setChecked(working_.wall_model.enabled);
    turbLay->addWidget(radLam);
    turbLay->addWidget(radLes);
    turbLay->addWidget(chkWall);
    col1->addWidget(turbBox);
    col1->addStretch(1);
    cols->addLayout(col1, 4);

    // Column 2: Optional Physical Models
    auto* optBox = new QGroupBox(QStringLiteral("Optional Models"), this);
    auto* optLay = new QVBoxLayout(optBox);
    optLay->setSpacing(8);

    auto* chkIbm = new QCheckBox(QStringLiteral("SurfaceIBM (Immersed Boundary)"), optBox);
    chkIbm->setChecked(working_.surface_ibm.enabled);

    auto* chkThermal = new QCheckBox(QStringLiteral("Thermal Energy Transport"), optBox);
    chkThermal->setChecked(working_.thermal_enabled);
    auto* thLatCombo = new QComboBox(optBox);
    thLatCombo->addItems({QStringLiteral("D3Q7 Thermal Lattice"), QStringLiteral("D3Q19 Thermal Lattice")});
    thLatCombo->setCurrentIndex(working_.thermal_lattice == Temperature_Lattice::Q19 ? 1 : 0);
    thLatCombo->setEnabled(working_.thermal_enabled);

    auto* chkBuoy = new QCheckBox(QStringLiteral("Boussinesq Buoyancy"), optBox);
    chkBuoy->setChecked(working_.buoyancy);

    auto* chkParticles = new QCheckBox(QStringLiteral("Lagrangian Particle Advection"), optBox);
    chkParticles->setChecked(working_.particles.enabled);

    auto* chkNesting = new QCheckBox(QStringLiteral("Conservative Vertical Nesting (2:1)"), optBox);
    chkNesting->setChecked(working_.nesting_enabled);

    auto* chkStats = new QCheckBox(QStringLiteral("Welford Mean && Turbulence Stats"), optBox);
    chkStats->setChecked(working_.statistics_enabled);

    optLay->addWidget(chkIbm);
    optLay->addWidget(chkThermal);
    optLay->addWidget(thLatCombo);
    optLay->addWidget(chkBuoy);
    optLay->addWidget(chkParticles);
    optLay->addWidget(chkNesting);
    optLay->addWidget(chkStats);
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
        QStringList active = {
            QStringLiteral("Three Dimensional"),
            QStringLiteral("Explicit Unsteady LBM"),
            velCombo->currentIndex() == 1 ? QStringLiteral("Lattice Boltzmann (D3Q27)") : QStringLiteral("Lattice Boltzmann (D3Q19)"),
            collCombo->currentIndex() == 1 ? QStringLiteral("Collision Operator (TRT)")
                                           : (collCombo->currentIndex() == 2 ? QStringLiteral("Collision Operator (MRT)") : QStringLiteral("Collision Operator (SRT)")),
            ddfCombo->currentIndex() == 0 ? QStringLiteral("DDF Storage (FP16C)")
                                          : (ddfCombo->currentIndex() == 1 ? QStringLiteral("DDF Storage (FP16S)") : QStringLiteral("DDF Storage (FP32)")),
            unitCombo->currentIndex() == 0 ? QStringLiteral("Physical Units (SI)") : QStringLiteral("Lattice Units"),
            radLes->isChecked() ? QStringLiteral("Smagorinsky-Lilly LES") : QStringLiteral("Laminar")
        };
        if (chkWall->isChecked()) active << QStringLiteral("Equilibrium Wall Model");
        if (chkIbm->isChecked()) active << QStringLiteral("SurfaceIBM");
        if (chkThermal->isChecked()) {
            active << (thLatCombo->currentIndex() == 1 ? QStringLiteral("Thermal Energy (D3Q19)") : QStringLiteral("Thermal Energy (D3Q7)"));
        }
        if (chkBuoy->isChecked()) active << QStringLiteral("Boussinesq Buoyancy");
        if (chkParticles->isChecked()) active << QStringLiteral("Lagrangian Multiphase");
        if (chkNesting->isChecked()) active << QStringLiteral("Vertical Grid Nesting");
        if (chkStats->isChecked()) active << QStringLiteral("Field Mean & Turbulence");
        enabledList->addItems(active);
    };
    refreshEnabledSummary();

    connect(velCombo, &QComboBox::currentIndexChanged, this, [=](int) { refreshEnabledSummary(); });
    connect(collCombo, &QComboBox::currentIndexChanged, this, [=](int) { refreshEnabledSummary(); });
    connect(ddfCombo, &QComboBox::currentIndexChanged, this, [=](int) { refreshEnabledSummary(); });
    connect(unitCombo, &QComboBox::currentIndexChanged, this, [=](int) { refreshEnabledSummary(); });
    connect(thLatCombo, &QComboBox::currentIndexChanged, this, [=](int) { refreshEnabledSummary(); });
    connect(radLes, &QRadioButton::toggled, this, [=](bool) { refreshEnabledSummary(); });
    connect(chkWall, &QCheckBox::toggled, this, [=](bool) { refreshEnabledSummary(); });
    connect(chkIbm, &QCheckBox::toggled, this, [=](bool) { refreshEnabledSummary(); });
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

    root->addWidget(makeFooterSeparator(this));
    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel, this);
    styleDialogButtons(buttons, QStringLiteral("Apply Models"));
    root->addWidget(buttons);

    connect(buttons, &QDialogButtonBox::accepted, this, [=]() {
        working_.velocity_set = (velCombo->currentIndex() == 1) ? Momentum_Lattice::Q27 : Momentum_Lattice::Q19;
        working_.collision = (collCombo->currentIndex() == 1) ? Collision_Operator::TRT
                                                              : (collCombo->currentIndex() == 2 ? Collision_Operator::MRT : Collision_Operator::SRT);
        working_.ddf_storage = (ddfCombo->currentIndex() == 0) ? DDF_Storage::FP16C
                                                               : (ddfCombo->currentIndex() == 1 ? DDF_Storage::FP16S : DDF_Storage::FP32);
        working_.unit_mode = (unitCombo->currentIndex() == 0) ? coollbm::generic::UnitMode::SI : coollbm::generic::UnitMode::Lattice;
        working_.sgs.enabled = radLes->isChecked();
        working_.wall_model.enabled = chkWall->isChecked();
        working_.surface_ibm.enabled = chkIbm->isChecked();
        working_.thermal_enabled = chkThermal->isChecked();
        working_.thermal_lattice = (thLatCombo->currentIndex() == 1) ? Temperature_Lattice::Q19 : Temperature_Lattice::Q7;
        working_.buoyancy = chkBuoy->isChecked();
        working_.particles.enabled = chkParticles->isChecked();
        working_.nesting_enabled = chkNesting->isChecked();
        working_.statistics_enabled = chkStats->isChecked();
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
    perfForm->addRow(QStringLiteral("Dataset LRU Cache"), cacheSpin);

    auto* osprayChk = new QCheckBox(QStringLiteral("Enable Intel OSPRay Pathtracer by default"), perfTab);
    osprayChk->setEnabled(COOLLBM_HAS_OSPRAY != 0);
    osprayChk->setChecked(working_.enableOsprayRayTracing);
    connect(osprayChk, &QCheckBox::toggled, this, [this](bool on) { working_.enableOsprayRayTracing = on; });
    perfForm->addRow(QStringLiteral("Ray Tracing"), osprayChk);

    auto* sppSpin = new QSpinBox(perfTab);
    sppSpin->setRange(1, 64);
    sppSpin->setValue(working_.ospraySamplesPerPixel);
    connect(sppSpin, &QSpinBox::valueChanged, this, [this](int v) { working_.ospraySamplesPerPixel = v; });
    perfForm->addRow(QStringLiteral("Default OSPRay SPP"), sppSpin);

    auto* telSpin = new QSpinBox(perfTab);
    telSpin->setRange(100, 10000);
    telSpin->setSingleStep(100);
    telSpin->setSuffix(QStringLiteral(" ms"));
    telSpin->setValue(working_.telemetryIntervalMs);
    connect(telSpin, &QSpinBox::valueChanged, this, [this](int v) { working_.telemetryIntervalMs = v; });
    perfForm->addRow(QStringLiteral("Telemetry Interval"), telSpin);

    auto* hwSpin = new QSpinBox(perfTab);
    hwSpin->setRange(500, 10000);
    hwSpin->setSingleStep(250);
    hwSpin->setSuffix(QStringLiteral(" ms"));
    hwSpin->setValue(working_.performanceRefreshMs);
    connect(hwSpin, &QSpinBox::valueChanged, this, [this](int v) { working_.performanceRefreshMs = v; });
    perfForm->addRow(QStringLiteral("Hardware Poll Interval"), hwSpin);
    tabs->addTab(perfTab, QStringLiteral("Rendering & Telemetry"));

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
    tabs->addTab(ecoTab, QStringLiteral("Solver & Ecosystem"));

    root->addWidget(makeFooterSeparator(this));
    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel, this);
    styleDialogButtons(buttons, QStringLiteral("Save"));
    root->addWidget(buttons);
    connect(buttons, &QDialogButtonBox::accepted, this, &QDialog::accept);
    connect(buttons, &QDialogButtonBox::rejected, this, [this, current, livePreviewCallback]() {
        if (livePreviewCallback) livePreviewCallback(current.themeMode, current.fontDensity);
        reject();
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
        QStringLiteral("Version: %1  |  Active Slot: %2  |  Previous Slot: %3")
            .arg(QStringLiteral(COOLLBM_GUI_VERSION),
                 slot.activeSlot,
                 slot.previousSlot.isEmpty() ? QStringLiteral("None") : slot.previousSlot),
        this);
    slotLabel->setStyleSheet(QStringLiteral("font-weight: 600;"));
    root->addWidget(slotLabel);

    auto* statusLbl = new QLabel(QStringLiteral("Ready to check release feed."), this);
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
        statusLbl->setText(QStringLiteral("Downloading and verifying SHA-256 / Authenticode..."));
        manager_->downloadAndStage(lastInfo_, updatesRoot_);
    });
    connect(rbBtn, &QPushButton::clicked, this, [this, statusLbl, slotLabel]() {
        SlotStatusInfo rolled;
        QString msg;
        if (UpdateManager::rollbackToPreviousSlot(updatesRoot_, rolled, msg)) {
            statusLbl->setText(msg);
            slotLabel->setText(QStringLiteral("Version: %1  |  Active Slot: %2  |  Previous Slot: %3")
                                   .arg(QStringLiteral(COOLLBM_GUI_VERSION), rolled.activeSlot, rolled.previousSlot));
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
            slotLabel->setText(QStringLiteral("Version: %1  |  Active Slot: %2  |  Previous Slot: %3")
                                   .arg(QStringLiteral(COOLLBM_GUI_VERSION), s.activeSlot, s.previousSlot));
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
    const int ranks = static_cast<int>(model.deck.gpu_split[0] * model.deck.gpu_split[1] * model.deck.gpu_split[2]);
    opts_.gpusPerNode = qMax(1, ranks);
    opts_.tasksPerNode = qMax(1, ranks);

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
    auto* binEdit = new QLineEdit(opts_.remoteBinary, this);
    auto* modEdit = new QLineEdit(opts_.moduleCommands, this);
    auto* copyChk = new QCheckBox(QStringLiteral("Bundle external STL, profile, and particle seed files"), this);
    copyChk->setChecked(true);

    form->addRow(QStringLiteral("Job Name"), jobEdit);
    form->addRow(QStringLiteral("Partition / Queue"), partEdit);
    form->addRow(QStringLiteral("Account"), acctEdit);
    form->addRow(QStringLiteral("Walltime"), wallEdit);
    form->addRow(QStringLiteral("Nodes"), nodesSpin);
    form->addRow(QStringLiteral("GPUs / Ranks per Node"), gpuSpin);
    form->addRow(QStringLiteral("Remote Binary"), binEdit);
    form->addRow(QStringLiteral("Module Commands"), modEdit);
    form->addRow(QStringLiteral("Assets"), copyChk);

    root->addWidget(makeFooterSeparator(this));
    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel, this);
    styleDialogButtons(buttons, QStringLiteral("Export"));
    root->addWidget(buttons);

    connect(buttons, &QDialogButtonBox::accepted, this, [this, dirEdit, jobEdit, partEdit, acctEdit, wallEdit, nodesSpin, gpuSpin, binEdit, modEdit, copyChk]() {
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
        opts_.remoteBinary = binEdit->text().trimmed();
        opts_.moduleCommands = modEdit->text().trimmed();
        opts_.copyExternalAssets = copyChk->isChecked();
        accept();
    });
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
                       "C++20 / Qt 6 / VTK 9.3 Lattice Boltzmann CFD Workbench.<br>"
                       "SurfaceIBM | Vertical Nesting | Smagorinsky-Lilly LES | Equilibrium Wall Model | "
                       "Lagrangian Particles | Rendering: %2.")
            .arg(QStringLiteral(COOLLBM_GUI_VERSION),
                 COOLLBM_HAS_OSPRAY ? QStringLiteral("OpenGL2 + Intel OSPRay / OIDN") : QStringLiteral("OpenGL2")),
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

} // namespace coollbm::gui
