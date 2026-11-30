#include "SimulationTreeWidget.hpp"

#include "app/VectorIcons.hpp"

#include <QHBoxLayout>
#include <QLabel>
#include <QMenu>
#include <QPainter>
#include <QPainterPath>
#include <QSet>
#include <QVBoxLayout>

namespace coollbm::gui {

namespace {
constexpr int kRoleNodeKey = Qt::UserRole + 1;
constexpr int kRoleSceneId = Qt::UserRole + 2;
constexpr int kRoleDisplayerId = Qt::UserRole + 3;
} // namespace

OutlineTreeWidget::OutlineTreeWidget(QWidget* parent)
    : QTreeWidget(parent) {
    setObjectName(QStringLiteral("simulation_tree"));
    setHeaderHidden(true);
    setIndentation(20);
    setAnimated(false);
    setUniformRowHeights(true);
    setRootIsDecorated(true);
    setIconSize(QSize(14, 14));
    setSelectionMode(QAbstractItemView::SingleSelection);
    setContextMenuPolicy(Qt::CustomContextMenu);
    setItemDelegate(new ContentSelectionTreeDelegate(this));
}

void OutlineTreeWidget::setGuideColors(const QColor& guideColor, const QColor& arrowColor) {
    guideColor_ = guideColor;
    arrowColor_ = arrowColor;
    viewport()->update();
}

void OutlineTreeWidget::drawRow(QPainter* painter, const QStyleOptionViewItem& option, const QModelIndex& index) const {
    QStyleOptionViewItem rowOpt(option);
    rowOpt.state &= ~QStyle::State_Selected;
    rowOpt.state &= ~QStyle::State_HasFocus;
    rowOpt.state &= ~QStyle::State_MouseOver;
    QTreeWidget::drawRow(painter, rowOpt, index);
}

void OutlineTreeWidget::drawBranches(QPainter* painter, const QRect& rect, const QModelIndex& index) const {
    if (!index.isValid()) return;
    painter->save();
    painter->fillRect(rect, palette().color(QPalette::Base));
    painter->setRenderHint(QPainter::Antialiasing, false);
    painter->setPen(QPen(guideColor_, 1.0));

    QVector<bool> ancestorHasSibling;
    for (QModelIndex anc = index.parent(); anc.isValid(); anc = anc.parent()) {
        ancestorHasSibling.prepend(anc.model()->rowCount(anc.parent()) > (anc.row() + 1));
    }

    const int lineOffset = indentation() / 2;
    const int centerY = rect.top() + rect.height() / 2;
    for (int level = 0; level < ancestorHasSibling.size(); ++level) {
        if (!ancestorHasSibling[level]) continue;
        const int x = level * indentation() + lineOffset;
        painter->drawLine(x, rect.top(), x, rect.bottom());
    }
    if (index.parent().isValid()) {
        const int branchX = ancestorHasSibling.size() * indentation() + lineOffset;
        const bool hasNext = index.model()->rowCount(index.parent()) > (index.row() + 1);
        painter->drawLine(branchX, rect.top(), branchX, hasNext ? rect.bottom() : centerY);
        painter->drawLine(branchX, centerY, branchX + indentation() / 2, centerY);
    }

    if (model() && model()->rowCount(index) > 0) {
        painter->setRenderHint(QPainter::Antialiasing, true);
        painter->setPen(Qt::NoPen);
        painter->setBrush(arrowColor_);
        const qreal cx = rect.right() - indentation() / 2.0;
        QPainterPath arrow;
        if (isExpanded(index)) {
            arrow.moveTo(cx - 3.6, centerY - 1.8);
            arrow.lineTo(cx + 3.6, centerY - 1.8);
            arrow.lineTo(cx, centerY + 2.8);
        } else {
            arrow.moveTo(cx - 1.8, centerY - 3.6);
            arrow.lineTo(cx - 1.8, centerY + 3.6);
            arrow.lineTo(cx + 2.8, centerY);
        }
        arrow.closeSubpath();
        painter->drawPath(arrow);
    }
    painter->restore();
}

ContentSelectionTreeDelegate::ContentSelectionTreeDelegate(QObject* parent)
    : QStyledItemDelegate(parent) {}

void ContentSelectionTreeDelegate::setSelectionStyle(const QColor& bg, const QColor& border, const QColor& text) {
    selBg_ = bg;
    selBorder_ = border;
    selText_ = text;
}

void ContentSelectionTreeDelegate::paint(QPainter* painter, const QStyleOptionViewItem& option, const QModelIndex& index) const {
    QStyleOptionViewItem opt = option;
    initStyleOption(&opt, index);

    painter->save();
    painter->setRenderHint(QPainter::Antialiasing, true);

    const bool selected = (opt.state & QStyle::State_Selected);
    const bool hovered = (opt.state & QStyle::State_MouseOver);
    const QRect r = opt.rect;
    int x = r.left() + 3;

    const QVariant checkVar = index.data(Qt::CheckStateRole);
    if (checkVar.isValid()) {
        const QRect cr(x, r.center().y() - 6, 12, 12);
        const bool checked = (static_cast<Qt::CheckState>(checkVar.toInt()) == Qt::Checked);
        painter->setPen(QPen(checked ? selBorder_ : opt.palette.mid().color(), 1.1));
        painter->setBrush(checked ? selBorder_ : opt.palette.base().color());
        painter->drawRoundedRect(cr, 2.0, 2.0);
        if (checked) {
            painter->setPen(QPen(Qt::white, 1.4));
            painter->drawLine(cr.left() + 2, cr.center().y(), cr.left() + 5, cr.bottom() - 2);
            painter->drawLine(cr.left() + 5, cr.bottom() - 2, cr.right() - 2, cr.top() + 3);
        }
        x += 16;
    }

    const int iconW = opt.icon.isNull() ? 0 : 17;
    const int textW = opt.fontMetrics.horizontalAdvance(opt.text);
    const int pillW = qMin(r.right() - x - 2, iconW + textW + 10);
    const QRectF pillRect(x - 3, r.top() + 1.0, qMax(20, pillW), r.height() - 2.0);

    if (selected) {
        painter->setPen(QPen(selBorder_, 1.0));
        painter->setBrush(selBg_);
        painter->drawRoundedRect(pillRect, 2.0, 2.0);
    } else if (hovered) {
        QColor h = selBg_;
        h.setAlpha(120);
        painter->setPen(Qt::NoPen);
        painter->setBrush(h);
        painter->drawRoundedRect(pillRect, 2.0, 2.0);
    }

    if (!opt.icon.isNull()) {
        const QPixmap pm = opt.icon.pixmap(14, 14, QIcon::Normal);
        painter->drawPixmap(x + 1, r.center().y() - pm.height() / 2, pm);
        x += 17;
    }

    painter->setPen(selected ? selText_ : opt.palette.text().color());
    painter->setFont(opt.font);
    painter->drawText(QRect(x + 2, r.top(), r.right() - x - 4, r.height()),
                      Qt::AlignVCenter | Qt::AlignLeft,
                      opt.text);
    painter->restore();
}

SimulationTreeWidget::SimulationTreeWidget(QWidget* parent)
    : QWidget(parent) {
    auto* lay = new QVBoxLayout(this);
    lay->setContentsMargins(0, 0, 0, 0);
    lay->setSpacing(0);

    auto* hdr = new QWidget(this);
    hdr->setObjectName(QStringLiteral("panel_header"));
    auto* hl = new QHBoxLayout(hdr);
    hl->setContentsMargins(6, 0, 6, 0);
    auto* titleLbl = new QLabel(QStringLiteral("Simulation"), hdr);
    titleLbl->setObjectName(QStringLiteral("panel_title"));
    hl->addWidget(titleLbl, 1);
    lay->addWidget(hdr);

    tree_ = new OutlineTreeWidget(this);
    lay->addWidget(tree_, 1);

    connect(tree_, &QTreeWidget::currentItemChanged, this, &SimulationTreeWidget::onCurrentItemChanged);
    connect(tree_, &QTreeWidget::itemDoubleClicked, this, &SimulationTreeWidget::onItemDoubleClicked);
    connect(tree_, &QTreeWidget::itemChanged, this, &SimulationTreeWidget::onItemChanged);
    connect(tree_, &QTreeWidget::customContextMenuRequested, this, &SimulationTreeWidget::onContextMenu);
}

void SimulationTreeWidget::applyTheme(ThemeMode mode) {
    themeMode_ = mode;
    const ThemeSpec s = ThemeManager::spec(mode);
    const bool dark = s.base.lightnessF() < 0.45;
    tree_->setGuideColors(dark ? QColor("#3e4c56") : QColor("#b3c5cd"),
                          dark ? QColor("#9cb0bc") : QColor("#6e7b83"));
    if (auto* del = qobject_cast<ContentSelectionTreeDelegate*>(tree_->itemDelegate())) {
        del->setSelectionStyle(s.menuHover, s.focusBorder, s.text);
    }
}

QTreeWidgetItem* SimulationTreeWidget::makeNode(QTreeWidgetItem* parent,
                                                const QString& label,
                                                const QString& nodeKey,
                                                const QIcon& icon) {
    auto* item = parent ? new QTreeWidgetItem(parent) : new QTreeWidgetItem(tree_);
    item->setText(0, label);
    item->setIcon(0, icon);
    item->setData(0, kRoleNodeKey, nodeKey);
    return item;
}

void SimulationTreeWidget::saveExpandedKeys(QTreeWidgetItem* item, QSet<QString>& keys) const {
    if (!item) return;
    if (item->isExpanded()) {
        keys.insert(item->data(0, kRoleNodeKey).toString());
    }
    for (int i = 0; i < item->childCount(); ++i) saveExpandedKeys(item->child(i), keys);
}

void SimulationTreeWidget::restoreExpandedKeys(QTreeWidgetItem* item, const QSet<QString>& keys) {
    if (!item) return;
    if (keys.contains(item->data(0, kRoleNodeKey).toString())) {
        item->setExpanded(true);
    }
    for (int i = 0; i < item->childCount(); ++i) restoreExpandedKeys(item->child(i), keys);
}

void SimulationTreeWidget::rebuildFromModel(const SimulationModel& model, const QString& preserveNodeKey) {
    const QString keyToKeep = preserveNodeKey.isEmpty() ? selectedNodeKey() : preserveNodeKey;
    QSet<QString> expandedKeys;
    if (initializedExpansion_) {
        for (int i = 0; i < tree_->topLevelItemCount(); ++i) saveExpandedKeys(tree_->topLevelItem(i), expandedKeys);
    }

    rebuilding_ = true;
    tree_->clear();

    const ThemeSpec spec = ThemeManager::spec(themeMode_);
    const QColor fg = spec.text;
    const QColor acc = spec.highlight;
    auto ic = [&](GlyphId g) { return VectorIcons::icon(g, fg, acc, 16); };

    const QString caseTitle = QString::fromStdString(model.deck.case_name);
    auto* simRoot = makeNode(nullptr, caseTitle.isEmpty() ? QStringLiteral("Simulation") : caseTitle,
                             QStringLiteral("sim.root"), ic(GlyphId::AppLogo));

    // 1. Geometry
    auto* geomRoot = makeNode(simRoot, QStringLiteral("Geometry"), QStringLiteral("geom.root"), ic(GlyphId::Geometry));
    auto* partsNode = makeNode(geomRoot, QStringLiteral("Parts"), QStringLiteral("geom.parts"), ic(GlyphId::Geometry));
    makeNode(partsNode, QStringLiteral("Fluid Domain"), QStringLiteral("continua.domain"), ic(GlyphId::Mesh));
    for (int i = 0; i < static_cast<int>(model.deck.geometries.size()); ++i) {
        const auto& g = model.deck.geometries[static_cast<std::size_t>(i)];
        const QString name = g.name.empty() ? QStringLiteral("Part %1").arg(i + 1) : QString::fromStdString(g.name);
        makeNode(partsNode, name, QStringLiteral("geom.item:%1").arg(i), ic(GlyphId::Geometry));
    }
    auto* opsNode = makeNode(geomRoot, QStringLiteral("Operations"), QStringLiteral("geom.ops"), ic(GlyphId::Solver));
    makeNode(opsNode, QStringLiteral("Vertical Grid Nesting"), QStringLiteral("continua.nesting"), ic(GlyphId::Mesh));

    // 2. Continua (exact STAR-CCM+ Physics 1 + Mesh 1)
    auto* contRoot = makeNode(simRoot, QStringLiteral("Continua"), QStringLiteral("continua.root"), ic(GlyphId::Continua));
    auto* physRoot = makeNode(contRoot, QStringLiteral("Physics 1"), QStringLiteral("continua.physics_root"), ic(GlyphId::Physics));
    auto* modelsNode = makeNode(physRoot, QStringLiteral("Models"), QStringLiteral("continua.models"), ic(GlyphId::Continua));
    makeNode(modelsNode, QStringLiteral("Three Dimensional"), QStringLiteral("continua.models"), ic(GlyphId::Physics));
    const QString collLabel = (model.deck.collision == Collision_Operator::TRT)
                                  ? QStringLiteral("TRT")
                                  : (model.deck.collision == Collision_Operator::MRT ? QStringLiteral("MRT") : QStringLiteral("SRT"));
    makeNode(modelsNode,
             QStringLiteral("Lattice Boltzmann (%1, %2)")
                 .arg(model.deck.velocity_set == Momentum_Lattice::Q27 ? QStringLiteral("D3Q27") : QStringLiteral("D3Q19"), collLabel),
             QStringLiteral("continua.lattice"), ic(GlyphId::Mesh));
    makeNode(modelsNode,
             model.deck.unit_mode == coollbm::generic::UnitMode::SI ? QStringLiteral("Physical Units (SI)") : QStringLiteral("Lattice Units"),
             QStringLiteral("continua.units"), ic(GlyphId::Physics));
    makeNode(modelsNode, QStringLiteral("Fluid Properties"), QStringLiteral("continua.physics"), ic(GlyphId::Physics));
    if (model.deck.sgs.enabled) {
        makeNode(modelsNode, QStringLiteral("Smagorinsky-Lilly LES"), QStringLiteral("continua.sgs"), ic(GlyphId::Physics));
    }
    if (model.deck.wall_model.enabled) {
        makeNode(modelsNode, QStringLiteral("Equilibrium Wall Model"), QStringLiteral("continua.wall"), ic(GlyphId::Boundary));
    }
    if (model.deck.surface_ibm.enabled) {
        makeNode(modelsNode, QStringLiteral("SurfaceIBM"), QStringLiteral("continua.ibm"), ic(GlyphId::Geometry));
    }
    if (model.deck.thermal_enabled) {
        makeNode(modelsNode,
                 model.deck.thermal_lattice == Temperature_Lattice::Q19
                     ? QStringLiteral("Thermal Energy (D3Q19)")
                     : QStringLiteral("Thermal Energy (D3Q7)"),
                 QStringLiteral("continua.thermal"), ic(GlyphId::Physics));
    }
    if (model.deck.particles.enabled) {
        makeNode(modelsNode, QStringLiteral("Lagrangian Multiphase"), QStringLiteral("solver.particles"), ic(GlyphId::Particles));
    }
    makeNode(physRoot, QStringLiteral("Reference Values"), QStringLiteral("continua.units"), ic(GlyphId::Settings));
    makeNode(physRoot, QStringLiteral("Initial Conditions"), QStringLiteral("continua.initial"), ic(GlyphId::Physics));

    auto* meshRoot = makeNode(contRoot, QStringLiteral("Mesh 1"), QStringLiteral("continua.mesh_root"), ic(GlyphId::Mesh));
    makeNode(meshRoot, QStringLiteral("Grid Sizing"), QStringLiteral("continua.domain"), ic(GlyphId::Mesh));
    makeNode(meshRoot, QStringLiteral("Domain Decomposition"), QStringLiteral("continua.gpu_split"), ic(GlyphId::HpcExport));
    makeNode(meshRoot, QStringLiteral("Vertical Nesting"), QStringLiteral("continua.nesting"), ic(GlyphId::Mesh));

    // 3. Regions
    auto* regRoot = makeNode(simRoot, QStringLiteral("Regions"), QStringLiteral("regions.root"), ic(GlyphId::Region));
    auto* fluidReg = makeNode(regRoot, QStringLiteral("Fluid"), QStringLiteral("regions.fluid"), ic(GlyphId::Region));
    auto* bcRoot = makeNode(fluidReg, QStringLiteral("Boundaries"), QStringLiteral("bc.root"), ic(GlyphId::Boundary));
    const char* faceLabels[6] = {"West", "East", "South", "North", "Bottom", "Top"};
    for (int f = 0; f < 6; ++f) {
        makeNode(bcRoot, QString::fromLatin1(faceLabels[f]), QStringLiteral("bc.face:%1").arg(f), ic(GlyphId::Boundary));
    }
    auto* ffNode = makeNode(fluidReg, QStringLiteral("Far-Field & Inflow"), QStringLiteral("bc.farfield"), ic(GlyphId::Boundary));
    makeNode(ffNode, QStringLiteral("Buffer Nudging"), QStringLiteral("bc.buffer"), ic(GlyphId::Boundary));
    makeNode(ffNode, QStringLiteral("Top Sponge Layer"), QStringLiteral("bc.sponge"), ic(GlyphId::Boundary));
    makeNode(ffNode, QStringLiteral("Von Karman Synthetic Inlet"), QStringLiteral("bc.vkinlet"), ic(GlyphId::Boundary));

    // 4. Derived Parts (STARTS EMPTY unless user creates parts or probes!)
    auto* derRoot = makeNode(simRoot, QStringLiteral("Derived Parts"), QStringLiteral("derived.root"), ic(GlyphId::Slice));
    for (const auto& part : model.derivedParts) {
        GlyphId g = GlyphId::Slice;
        switch (part.kind) {
        case DerivedPartKind::PlaneSection:   g = GlyphId::Slice; break;
        case DerivedPartKind::Clip:
        case DerivedPartKind::BoxThreshold:   g = GlyphId::Clip; break;
        case DerivedPartKind::Isosurface:     g = GlyphId::Isosurface; break;
        case DerivedPartKind::StreamlinePart: g = GlyphId::Streamline; break;
        }
        makeNode(derRoot, part.name, QStringLiteral("derived.item:%1").arg(part.id), ic(g));
    }
    for (int i = 0; i < static_cast<int>(model.deck.probes.size()); ++i) {
        const auto& pr = model.deck.probes[static_cast<std::size_t>(i)];
        makeNode(derRoot, QString::fromStdString(pr.name), QStringLiteral("probes.item:%1").arg(i), ic(GlyphId::Probe));
    }

    // 5. Solvers
    auto* solvRoot = makeNode(simRoot, QStringLiteral("Solvers"), QStringLiteral("solver.root"), ic(GlyphId::Solver));
    makeNode(solvRoot, QStringLiteral("LBM Time-Marching"), QStringLiteral("solver.time"), ic(GlyphId::Solver));
    makeNode(solvRoot, QStringLiteral("Field Mean & Turbulence"), QStringLiteral("solver.stats"), ic(GlyphId::Monitor));
    makeNode(solvRoot, QStringLiteral("Lagrangian Particles"), QStringLiteral("solver.particles"), ic(GlyphId::Particles));
    makeNode(solvRoot, QStringLiteral("Auto-Save & Export"), QStringLiteral("solver.output"), ic(GlyphId::SaveProject));

    // 6. Stopping Criteria
    auto* stopRoot = makeNode(simRoot, QStringLiteral("Stopping Criteria"), QStringLiteral("stopping.root"), ic(GlyphId::Stop));
    makeNode(stopRoot, QStringLiteral("Maximum Steps"), QStringLiteral("solver.time"), ic(GlyphId::Solver));
    makeNode(stopRoot, QStringLiteral("Maximum Physical Time"), QStringLiteral("solver.time"), ic(GlyphId::TimeSlider));

    // 7. Reports
    auto* repRoot = makeNode(simRoot, QStringLiteral("Reports"), QStringLiteral("reports.root"), ic(GlyphId::Validate));
    makeNode(repRoot, QStringLiteral("Simulation Diagnostics"), QStringLiteral("reports.diagnostics"), ic(GlyphId::Validate));

    // 8. Monitors
    auto* monRoot = makeNode(simRoot, QStringLiteral("Monitors"), QStringLiteral("monitors.root"), ic(GlyphId::Monitor));
    makeNode(monRoot, QStringLiteral("Residuals"), QStringLiteral("plot.item:plot_residuals"), ic(GlyphId::Monitor));
    makeNode(monRoot, QStringLiteral("Solver Performance"), QStringLiteral("plot.item:plot_performance"), ic(GlyphId::Monitor));
    for (int i = 0; i < static_cast<int>(model.deck.probes.size()); ++i) {
        const auto& pr = model.deck.probes[static_cast<std::size_t>(i)];
        makeNode(monRoot, QString::fromStdString(pr.name), QStringLiteral("probes.item:%1").arg(i), ic(GlyphId::Probe));
    }

    // 9. Plots
    auto* plotRoot = makeNode(simRoot, QStringLiteral("Plots"), QStringLiteral("plots.root"), ic(GlyphId::Plot));
    for (const auto& pl : model.plots) {
        makeNode(plotRoot, pl.name, QStringLiteral("plot.item:%1").arg(pl.id), ic(GlyphId::Plot));
    }

    // 10. Scenes (STAR-CCM+ Scene -> Displayers / Attributes / Current View)
    auto* sceneRoot = makeNode(simRoot, QStringLiteral("Scenes"), QStringLiteral("scenes.root"), ic(GlyphId::Scene));
    for (const auto& sc : model.scenes) {
        auto* scNode = makeNode(sceneRoot, sc.name, QStringLiteral("scene.item:%1").arg(sc.id), ic(GlyphId::Scene));
        auto* dispRoot = makeNode(scNode, QStringLiteral("Displayers"), QStringLiteral("scene.displayers:%1").arg(sc.id), ic(GlyphId::Scene));
        for (const auto& d : sc.displayers) {
            GlyphId g = GlyphId::Scene;
            switch (d.kind) {
            case DisplayerKind::Outline:    g = GlyphId::Mesh; break;
            case DisplayerKind::Geometry:   g = GlyphId::Geometry; break;
            case DisplayerKind::Scalar:     g = GlyphId::Slice; break;
            case DisplayerKind::Vector:     g = GlyphId::VectorGlyph; break;
            case DisplayerKind::Streamline: g = GlyphId::Streamline; break;
            case DisplayerKind::SurfaceLic: g = GlyphId::SurfaceLic; break;
            case DisplayerKind::Volume:     g = GlyphId::Volume; break;
            case DisplayerKind::Particle:   g = GlyphId::Particles; break;
            }
            auto* dNode = makeNode(dispRoot, d.name,
                                   QStringLiteral("displayer.item:%1:%2").arg(sc.id, d.id), ic(g));
            dNode->setFlags(dNode->flags() | Qt::ItemIsUserCheckable);
            dNode->setCheckState(0, d.visible ? Qt::Checked : Qt::Unchecked);
            dNode->setData(0, kRoleSceneId, sc.id);
            dNode->setData(0, kRoleDisplayerId, d.id);
        }
        makeNode(scNode, QStringLiteral("Attributes"), QStringLiteral("scene.attrs:%1").arg(sc.id), ic(GlyphId::Settings));
        makeNode(scNode, QStringLiteral("Current View"), QStringLiteral("scene.view:%1").arg(sc.id), ic(GlyphId::CameraAxis));
    }

    // 11. Tools
    auto* toolsRoot = makeNode(simRoot, QStringLiteral("Tools"), QStringLiteral("tools.root"), ic(GlyphId::Settings));
    makeNode(toolsRoot, QStringLiteral("Color Maps"), QStringLiteral("tools.colormaps"), ic(GlyphId::Scene));
    makeNode(toolsRoot, QStringLiteral("Field Functions"), QStringLiteral("tools.fieldfunctions"), ic(GlyphId::Physics));
    makeNode(toolsRoot, QStringLiteral("Tables"), QStringLiteral("tools.tables"), ic(GlyphId::Spreadsheet));
    makeNode(toolsRoot, QStringLiteral("Views"), QStringLiteral("tools.views"), ic(GlyphId::CameraAxis));
    makeNode(toolsRoot, QStringLiteral("Design Manager"), QStringLiteral("tools.batch"), ic(GlyphId::BatchQueue));
    makeNode(toolsRoot, QStringLiteral("Plugins & StreamCenter+"), QStringLiteral("tools.plugins"), ic(GlyphId::Plugin));
    makeNode(toolsRoot, QStringLiteral("HPC Export"), QStringLiteral("tools.hpc"), ic(GlyphId::HpcExport));
    makeNode(toolsRoot, QStringLiteral("Deck Source (.coollbm)"), QStringLiteral("tools.toml"), ic(GlyphId::Settings));

    if (!initializedExpansion_) {
        simRoot->setExpanded(true);
        geomRoot->setExpanded(true);
        partsNode->setExpanded(true);
        contRoot->setExpanded(true);
        physRoot->setExpanded(true);
        modelsNode->setExpanded(true);
        regRoot->setExpanded(true);
        fluidReg->setExpanded(true);
        bcRoot->setExpanded(true);
        sceneRoot->setExpanded(true);
        if (sceneRoot->childCount() > 0) {
            sceneRoot->child(0)->setExpanded(true);
            if (sceneRoot->child(0)->childCount() > 0) sceneRoot->child(0)->child(0)->setExpanded(true);
        }
        initializedExpansion_ = true;
    } else {
        for (int i = 0; i < tree_->topLevelItemCount(); ++i) restoreExpandedKeys(tree_->topLevelItem(i), expandedKeys);
        simRoot->setExpanded(true);
    }

    rebuilding_ = false;
    selectNodeByKey(keyToKeep.isEmpty() ? QStringLiteral("reports.diagnostics") : keyToKeep);
}

QString SimulationTreeWidget::selectedNodeKey() const {
    auto* cur = tree_->currentItem();
    return cur ? cur->data(0, kRoleNodeKey).toString() : QString();
}

QTreeWidgetItem* SimulationTreeWidget::findItemByKey(QTreeWidgetItem* root, const QString& key) const {
    if (!root) return nullptr;
    if (root->data(0, kRoleNodeKey).toString() == key) return root;
    for (int i = 0; i < root->childCount(); ++i) {
        if (auto* f = findItemByKey(root->child(i), key)) return f;
    }
    return nullptr;
}

void SimulationTreeWidget::selectNodeByKey(const QString& nodeKey) {
    for (int i = 0; i < tree_->topLevelItemCount(); ++i) {
        if (auto* f = findItemByKey(tree_->topLevelItem(i), nodeKey)) {
            tree_->setCurrentItem(f);
            tree_->scrollToItem(f);
            return;
        }
    }
}

void SimulationTreeWidget::collectKeysRecursive(QTreeWidgetItem* item, QStringList& out) const {
    if (!item) return;
    const QString k = item->data(0, kRoleNodeKey).toString();
    if (!k.isEmpty()) out.append(k);
    for (int i = 0; i < item->childCount(); ++i) collectKeysRecursive(item->child(i), out);
}

QStringList SimulationTreeWidget::allNodeKeys() const {
    QStringList out;
    for (int i = 0; i < tree_->topLevelItemCount(); ++i) collectKeysRecursive(tree_->topLevelItem(i), out);
    return out;
}

void SimulationTreeWidget::onCurrentItemChanged(QTreeWidgetItem* current, QTreeWidgetItem*) {
    if (rebuilding_ || !current) return;
    emit nodeSelected(current->data(0, kRoleNodeKey).toString());
}

void SimulationTreeWidget::onItemDoubleClicked(QTreeWidgetItem* item, int) {
    if (rebuilding_ || !item) return;
    const QString key = item->data(0, kRoleNodeKey).toString();
    if (key == QStringLiteral("continua.models")) {
        emit selectModelsRequested();
    } else if (key.startsWith(QStringLiteral("scene.item:"))) {
        emit openSceneRequested(key.mid(11));
    } else if (key.startsWith(QStringLiteral("plot.item:"))) {
        emit openPlotRequested(key.mid(10));
    } else {
        emit nodeActivated(key);
    }
}

void SimulationTreeWidget::onItemChanged(QTreeWidgetItem* item, int column) {
    if (rebuilding_ || !item || column != 0) return;
    const QString scId = item->data(0, kRoleSceneId).toString();
    const QString dId = item->data(0, kRoleDisplayerId).toString();
    if (!scId.isEmpty() && !dId.isEmpty()) {
        emit toggleDisplayerVisibilityRequested(scId, dId, item->checkState(0) == Qt::Checked);
    }
}

void SimulationTreeWidget::onContextMenu(const QPoint& pos) {
    auto* item = tree_->itemAt(pos);
    if (!item) return;
    const QString key = item->data(0, kRoleNodeKey).toString();
    QMenu menu(this);

    if (key == QStringLiteral("continua.models") || key == QStringLiteral("continua.physics_root")) {
        menu.addAction(QStringLiteral("Select Models..."), this, &SimulationTreeWidget::selectModelsRequested);
    } else if (key == QStringLiteral("geom.root") || key == QStringLiteral("geom.parts") || key.startsWith(QStringLiteral("geom.item:"))) {
        auto* newSub = menu.addMenu(QStringLiteral("New Shape Part"));
        newSub->addAction(QStringLiteral("Block (Box)"), this, [this]() { emit addGeometryRequested(QStringLiteral("Box")); });
        newSub->addAction(QStringLiteral("Sphere"), this, [this]() { emit addGeometryRequested(QStringLiteral("Sphere")); });
        newSub->addAction(QStringLiteral("Cylinder"), this, [this]() { emit addGeometryRequested(QStringLiteral("Cylinder")); });
        menu.addAction(QStringLiteral("Import Surface Mesh (STL)..."), this, [this]() { emit addGeometryRequested(QStringLiteral("Stl")); });
        if (key.startsWith(QStringLiteral("geom.item:"))) {
            menu.addSeparator();
            const int idx = key.mid(10).toInt();
            menu.addAction(QStringLiteral("Delete"), this, [this, idx]() { emit removeGeometryRequested(idx); });
        }
    } else if (key == QStringLiteral("derived.root") || key.startsWith(QStringLiteral("derived.item:")) || key.startsWith(QStringLiteral("probes.item:"))) {
        auto* newPart = menu.addMenu(QStringLiteral("New Part"));
        auto* secSub = newPart->addMenu(QStringLiteral("Section"));
        secSub->addAction(QStringLiteral("Plane"), this, [this]() { emit addDerivedPartRequested(QStringLiteral("Plane Section")); });
        secSub->addAction(QStringLiteral("Clip"), this, [this]() { emit addDerivedPartRequested(QStringLiteral("Clip")); });
        newPart->addAction(QStringLiteral("Threshold (Box)"), this, [this]() { emit addDerivedPartRequested(QStringLiteral("Box Threshold")); });
        newPart->addAction(QStringLiteral("Isosurface"), this, [this]() { emit addDerivedPartRequested(QStringLiteral("Isosurface")); });
        newPart->addAction(QStringLiteral("Streamline"), this, [this]() { emit addDerivedPartRequested(QStringLiteral("Streamline")); });
        auto* prSub = newPart->addMenu(QStringLiteral("Probe"));
        prSub->addAction(QStringLiteral("Point"), this, [this]() { emit addProbeRequested(false); });
        prSub->addAction(QStringLiteral("Line"), this, [this]() { emit addProbeRequested(true); });
        if (key.startsWith(QStringLiteral("derived.item:"))) {
            menu.addSeparator();
            const QString id = key.mid(13);
            menu.addAction(QStringLiteral("Delete"), this, [this, id]() { emit removeDerivedPartRequested(id); });
        } else if (key.startsWith(QStringLiteral("probes.item:"))) {
            menu.addSeparator();
            const int idx = key.mid(12).toInt();
            menu.addAction(QStringLiteral("Delete Probe"), this, [this, idx]() { emit removeProbeRequested(idx); });
        }
    } else if (key == QStringLiteral("scenes.root") || key.startsWith(QStringLiteral("scene.item:")) ||
               key.startsWith(QStringLiteral("scene.displayers:")) || key.startsWith(QStringLiteral("displayer.item:"))) {
        if (key == QStringLiteral("scenes.root")) {
            auto* ns = menu.addMenu(QStringLiteral("New Scene"));
            ns->addAction(QStringLiteral("Geometry"), this, [this]() { emit newSceneRequested(QStringLiteral("Geometry")); });
            ns->addAction(QStringLiteral("Scalar"), this, [this]() { emit newSceneRequested(QStringLiteral("Scalar")); });
            ns->addAction(QStringLiteral("Vector"), this, [this]() { emit newSceneRequested(QStringLiteral("Vector")); });
            ns->addAction(QStringLiteral("Empty"), this, [this]() { emit newSceneRequested(QStringLiteral("Empty")); });
        } else if (key.startsWith(QStringLiteral("scene.item:"))) {
            const QString scId = key.mid(11);
            menu.addAction(QStringLiteral("Open"), this, [this, scId]() { emit openSceneRequested(scId); });
            auto* nd = menu.addMenu(QStringLiteral("New Displayer"));
            for (const QString& dk : {QStringLiteral("Outline"), QStringLiteral("Geometry"), QStringLiteral("Scalar"),
                                      QStringLiteral("Vector"), QStringLiteral("Streamline"), QStringLiteral("Surface LIC"),
                                      QStringLiteral("Volume"), QStringLiteral("Particle")}) {
                nd->addAction(dk, this, [this, scId, dk]() { emit addDisplayerRequested(scId, dk); });
            }
            menu.addSeparator();
            menu.addAction(QStringLiteral("Delete Scene"), this, [this, scId]() { emit deleteSceneRequested(scId); });
        } else if (key.startsWith(QStringLiteral("scene.displayers:"))) {
            const QString scId = key.mid(17);
            auto* nd = menu.addMenu(QStringLiteral("New Displayer"));
            for (const QString& dk : {QStringLiteral("Outline"), QStringLiteral("Geometry"), QStringLiteral("Scalar"),
                                      QStringLiteral("Vector"), QStringLiteral("Streamline"), QStringLiteral("Surface LIC"),
                                      QStringLiteral("Volume"), QStringLiteral("Particle")}) {
                nd->addAction(dk, this, [this, scId, dk]() { emit addDisplayerRequested(scId, dk); });
            }
        } else if (key.startsWith(QStringLiteral("displayer.item:"))) {
            const QString scId = item->data(0, kRoleSceneId).toString();
            const QString dId = item->data(0, kRoleDisplayerId).toString();
            menu.addAction(QStringLiteral("Delete Displayer"), this, [this, scId, dId]() {
                emit removeDisplayerRequested(scId, dId);
            });
        }
    } else if (key == QStringLiteral("plots.root") || key.startsWith(QStringLiteral("plot.item:"))) {
        auto* np = menu.addMenu(QStringLiteral("New Plot"));
        np->addAction(QStringLiteral("Monitor Plot"), this, [this]() { emit newPlotRequested(QStringLiteral("Monitor Plot")); });
        np->addAction(QStringLiteral("XY Plot (Line Profile)"), this, [this]() { emit newPlotRequested(QStringLiteral("XY Plot")); });
        if (key.startsWith(QStringLiteral("plot.item:"))) {
            const QString pid = key.mid(10);
            menu.addAction(QStringLiteral("Open"), this, [this, pid]() { emit openPlotRequested(pid); });
            if (pid != QStringLiteral("plot_residuals") && pid != QStringLiteral("plot_performance") && pid != QStringLiteral("plot_probes")) {
                menu.addSeparator();
                menu.addAction(QStringLiteral("Delete Plot"), this, [this, pid]() { emit deletePlotRequested(pid); });
            }
        }
    }

    if (!menu.isEmpty()) {
        menu.exec(tree_->viewport()->mapToGlobal(pos));
    }
}

} // namespace coollbm::gui
