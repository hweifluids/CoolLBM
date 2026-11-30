#include "SimulationTreeWidget.hpp"

#include "app/VectorIcons.hpp"

#include <QMenu>
#include <QPainter>
#include <QPainterPath>
#include <QPolygonF>
#include <QVBoxLayout>

namespace coollbm::gui {

namespace {
constexpr int kRoleNodeKey = Qt::UserRole + 1;
constexpr int kRoleDerivedId = Qt::UserRole + 2;
} // namespace

OutlineTreeWidget::OutlineTreeWidget(QWidget* parent)
    : QTreeWidget(parent) {
    setHeaderHidden(true);
    setIndentation(16);
    setAnimated(false);
    setUniformRowHeights(true);
    setRootIsDecorated(true);
    setIconSize(QSize(15, 15));
    setSelectionMode(QAbstractItemView::SingleSelection);
    setContextMenuPolicy(Qt::CustomContextMenu);
    setItemDelegate(new ContentSelectionTreeDelegate(this));
}

void OutlineTreeWidget::setGuideColors(const QColor& guideColor, const QColor& arrowColor) {
    guideColor_ = guideColor;
    arrowColor_ = arrowColor;
    viewport()->update();
}

void OutlineTreeWidget::drawBranches(QPainter* painter, const QRect& rect, const QModelIndex& index) const {
    painter->save();
    painter->setRenderHint(QPainter::Antialiasing, true);

    const int indent = indentation();
    int depth = 0;
    QModelIndex anc = index.parent();
    while (anc.isValid()) {
        ++depth;
        anc = anc.parent();
    }

    // Subtle StreamCenter+-style vertical hierarchy guide lines
    if (depth > 0) {
        QPen guidePen(guideColor_, 1.0);
        painter->setPen(guidePen);
        QModelIndex cur = index.parent();
        int level = depth - 1;
        while (cur.isValid()) {
            const int x = rect.left() + level * indent + indent / 2;
            const bool hasNext = cur.sibling(cur.row() + 1, 0).isValid();
            if (hasNext || level == depth - 1) {
                const int yEnd = (level == depth - 1 && !index.sibling(index.row() + 1, 0).isValid())
                    ? rect.center().y()
                    : rect.bottom();
                painter->drawLine(x, rect.top(), x, yEnd);
            }
            cur = cur.parent();
            --level;
        }
        const int gx = rect.left() + (depth - 1) * indent + indent / 2;
        painter->drawLine(gx, rect.center().y(), rect.right() - 2, rect.center().y());
    }

    // Crisp triangle branch disclosure indicator
    if (model() && model()->hasChildren(index)) {
        const bool expanded = isExpanded(index);
        const double cx = rect.right() - indent * 0.45;
        const double cy = rect.center().y() + 0.5;
        QPolygonF tri;
        if (expanded) {
            tri << QPointF(cx - 3.5, cy - 2.0) << QPointF(cx + 3.5, cy - 2.0) << QPointF(cx, cy + 3.0);
        } else {
            tri << QPointF(cx - 2.0, cy - 3.8) << QPointF(cx + 3.2, cy) << QPointF(cx - 2.0, cy + 3.8);
        }
        painter->setPen(Qt::NoPen);
        painter->setBrush(arrowColor_);
        painter->drawPolygon(tri);
    }
    painter->restore();
}

ContentSelectionTreeDelegate::ContentSelectionTreeDelegate(QObject* parent)
    : QStyledItemDelegate(parent) {}

void ContentSelectionTreeDelegate::paint(QPainter* painter, const QStyleOptionViewItem& option, const QModelIndex& index) const {
    QStyleOptionViewItem opt = option;
    initStyleOption(&opt, index);

    painter->save();
    painter->setRenderHint(QPainter::Antialiasing, true);

    const bool selected = (opt.state & QStyle::State_Selected);
    const bool hovered = (opt.state & QStyle::State_MouseOver);

    const QRect r = opt.rect;
    int x = r.left() + 3;

    // Optional checkbox for Derived Parts
    const QVariant checkVar = index.data(Qt::CheckStateRole);
    QRect checkRect;
    if (checkVar.isValid()) {
        checkRect = QRect(x, r.center().y() - 6, 13, 13);
        const bool checked = (static_cast<Qt::CheckState>(checkVar.toInt()) == Qt::Checked);
        painter->setPen(QPen(checked ? opt.palette.highlight().color() : opt.palette.mid().color(), 1.2));
        painter->setBrush(checked ? opt.palette.highlight().color() : opt.palette.base().color());
        painter->drawRoundedRect(checkRect, 2.5, 2.5);
        if (checked) {
            painter->setPen(QPen(opt.palette.highlightedText().color(), 1.6));
            painter->drawLine(checkRect.left() + 3, checkRect.center().y(),
                              checkRect.left() + 5, checkRect.bottom() - 3);
            painter->drawLine(checkRect.left() + 5, checkRect.bottom() - 3,
                              checkRect.right() - 2, checkRect.top() + 3);
        }
        x += 18;
    }

    // Compute tight content-width pill rectangle (StreamCenter+ signature craft)
    const int iconW = opt.icon.isNull() ? 0 : 18;
    const int textW = opt.fontMetrics.horizontalAdvance(opt.text);
    const int pillW = qMin(r.right() - x - 2, iconW + textW + 14);
    const QRectF pillRect(x - 3, r.top() + 1.5, qMax(24, pillW), r.height() - 3.0);

    if (selected) {
        painter->setPen(Qt::NoPen);
        painter->setBrush(opt.palette.highlight());
        painter->drawRoundedRect(pillRect, 4.0, 4.0);
    } else if (hovered) {
        QColor hoverBg = opt.palette.highlight().color();
        hoverBg.setAlpha(28);
        painter->setPen(Qt::NoPen);
        painter->setBrush(hoverBg);
        painter->drawRoundedRect(pillRect, 4.0, 4.0);
    }

    if (!opt.icon.isNull()) {
        const QPixmap pm = opt.icon.pixmap(15, 15, selected ? QIcon::Selected : QIcon::Normal);
        painter->drawPixmap(x + 1, r.center().y() - pm.height() / 2, pm);
        x += 19;
    }

    painter->setPen(selected ? opt.palette.highlightedText().color() : opt.palette.text().color());
    painter->setFont(opt.font);
    painter->drawText(QRect(x + 2, r.top(), r.right() - x - 4, r.height()),
                      Qt::AlignVCenter | Qt::AlignLeft,
                      opt.text);
    painter->restore();
}

SimulationTreeWidget::SimulationTreeWidget(QWidget* parent)
    : QWidget(parent) {
    auto* lay = new QVBoxLayout(this);
    lay->setContentsMargins(6, 6, 6, 6);
    lay->setSpacing(6);

    filterEdit_ = new QLineEdit(this);
    filterEdit_->setPlaceholderText(QStringLiteral("Filter simulation tree..."));
    filterEdit_->setClearButtonEnabled(true);
    lay->addWidget(filterEdit_);

    tree_ = new OutlineTreeWidget(this);
    tree_->setObjectName(QStringLiteral("simulation_tree"));
    lay->addWidget(tree_, 1);

    connect(filterEdit_, &QLineEdit::textChanged, this, &SimulationTreeWidget::onFilterTextChanged);
    connect(tree_, &QTreeWidget::currentItemChanged, this, &SimulationTreeWidget::onCurrentItemChanged);
    connect(tree_, &QTreeWidget::itemChanged, this, &SimulationTreeWidget::onItemChanged);
    connect(tree_, &QTreeWidget::customContextMenuRequested, this, &SimulationTreeWidget::onContextMenu);
}

void SimulationTreeWidget::applyTheme(ThemeMode mode) {
    themeMode_ = mode;
    const ThemeSpec spec = ThemeManager::spec(mode);
    const bool dark = spec.window.lightness() < 128;
    tree_->setGuideColors(dark ? QColor("#3e4c56") : QColor("#b3c5cd"),
                          dark ? QColor("#9cb0bc") : QColor("#6e7b83"));
}

QTreeWidgetItem* SimulationTreeWidget::makeNode(QTreeWidgetItem* parent,
                                                const QString& label,
                                                const QString& nodeKey,
                                                const QIcon& icon,
                                                const QString& badge) {
    auto* item = parent ? new QTreeWidgetItem(parent) : new QTreeWidgetItem(tree_);
    item->setText(0, badge.isEmpty() ? label : QStringLiteral("%1  [%2]").arg(label, badge));
    item->setIcon(0, icon);
    item->setData(0, kRoleNodeKey, nodeKey);
    return item;
}

void SimulationTreeWidget::rebuildFromModel(const SimulationModel& model, const QString& preserveNodeKey) {
    const QString keyToKeep = preserveNodeKey.isEmpty() ? selectedNodeKey() : preserveNodeKey;
    rebuilding_ = true;
    tree_->clear();

    const ThemeSpec spec = ThemeManager::spec(themeMode_);
    const QColor fg = spec.text;
    const QColor acc = spec.highlight;
    auto ic = [&](GlyphId g) { return VectorIcons::icon(g, fg, acc, 16); };

    const QString caseTitle = QString::fromStdString(model.deck.case_name);
    auto* simRoot = makeNode(nullptr, QStringLiteral("Simulation (%1)").arg(caseTitle), QStringLiteral("sim.root"), ic(GlyphId::AppLogo));

    // 1. Geometry
    auto* geomRoot = makeNode(simRoot,
                              QStringLiteral("Geometry"),
                              QStringLiteral("geom.root"),
                              ic(GlyphId::Geometry),
                              QString::number(model.deck.geometries.size()));
    for (int i = 0; i < static_cast<int>(model.deck.geometries.size()); ++i) {
        const auto& g = model.deck.geometries[static_cast<std::size_t>(i)];
        QString kindStr = QStringLiteral("Box");
        if (g.kind == coollbm::generic::GeometryKind::Sphere) kindStr = QStringLiteral("Sphere");
        else if (g.kind == coollbm::generic::GeometryKind::Cylinder) kindStr = QStringLiteral("Cylinder");
        else if (g.kind == coollbm::generic::GeometryKind::Stl) kindStr = QStringLiteral("STL");
        const QString name = g.name.empty() ? QStringLiteral("%1_%2").arg(kindStr).arg(i + 1) : QString::fromStdString(g.name);
        const QString tag = g.surface_ibm ? (kindStr + QStringLiteral(" / IBM")) : kindStr;
        makeNode(geomRoot, name, QStringLiteral("geom.item:%1").arg(i), ic(GlyphId::Geometry), tag);
    }

    // 2. Continua
    auto* contRoot = makeNode(simRoot, QStringLiteral("Continua"), QStringLiteral("continua.root"), ic(GlyphId::Continua));
    makeNode(contRoot, QStringLiteral("Units & Reference Scales"), QStringLiteral("continua.units"), ic(GlyphId::Physics),
             QString::fromLatin1(coollbm::generic::unit_mode_name(model.deck.unit_mode)));
    makeNode(contRoot, QStringLiteral("Domain & GPU Split"), QStringLiteral("continua.domain"), ic(GlyphId::Mesh),
             QStringLiteral("%1x%2x%3").arg(model.deck.gpu_split[0]).arg(model.deck.gpu_split[1]).arg(model.deck.gpu_split[2]));
    makeNode(contRoot, QStringLiteral("Lattice & Precision"), QStringLiteral("continua.lattice"), ic(GlyphId::Mesh),
             model.deck.thermal_enabled ? QStringLiteral("Thermal ON") : QStringLiteral("Isothermal"));
    makeNode(contRoot, QStringLiteral("Vertical Nesting"), QStringLiteral("continua.nesting"), ic(GlyphId::Mesh),
             model.deck.nesting_enabled
                 ? QStringLiteral("%1 levels").arg(model.deck.nesting_z_interfaces.size() + 1)
                 : QStringLiteral("Uniform"));
    makeNode(contRoot, QStringLiteral("Fluid & Thermal Physics"), QStringLiteral("continua.physics"), ic(GlyphId::Physics));
    makeNode(contRoot, QStringLiteral("SGS Turbulence (LES)"), QStringLiteral("continua.sgs"), ic(GlyphId::Physics),
             model.deck.sgs.enabled ? QStringLiteral("ON") : QStringLiteral("OFF"));
    makeNode(contRoot, QStringLiteral("Wall Model"), QStringLiteral("continua.wall"), ic(GlyphId::Boundary),
             model.deck.wall_model.enabled ? QStringLiteral("ON") : QStringLiteral("OFF"));
    makeNode(contRoot, QStringLiteral("SurfaceIBM"), QStringLiteral("continua.ibm"), ic(GlyphId::Geometry),
             model.deck.surface_ibm.enabled ? QStringLiteral("ON") : QStringLiteral("OFF"));
    makeNode(contRoot, QStringLiteral("Initial Conditions"), QStringLiteral("continua.initial"), ic(GlyphId::Physics));

    // 3. Regions
    auto* regRoot = makeNode(simRoot, QStringLiteral("Regions"), QStringLiteral("regions.root"), ic(GlyphId::Region));
    auto* bcRoot = makeNode(regRoot, QStringLiteral("Fluid Boundaries"), QStringLiteral("bc.root"), ic(GlyphId::Boundary));
    const char* faceLabels[6] = {"West (-X)", "East (+X)", "South (-Y)", "North (+Y)", "Bottom (-Z)", "Top (+Z)"};
    for (int f = 0; f < 6; ++f) {
        makeNode(bcRoot,
                 QString::fromLatin1(faceLabels[f]),
                 QStringLiteral("bc.face:%1").arg(f),
                 ic(GlyphId::Boundary),
                 QString::fromLatin1(coollbm::generic::boundary_type_name(model.deck.faces[static_cast<std::size_t>(f)].type)));
    }
    makeNode(bcRoot, QStringLiteral("Buffer Nudging"), QStringLiteral("bc.buffer"), ic(GlyphId::Boundary),
             model.deck.buffer_nudging.enabled ? QStringLiteral("ON") : QStringLiteral("OFF"));
    makeNode(bcRoot, QStringLiteral("Top Sponge Layer"), QStringLiteral("bc.sponge"), ic(GlyphId::Boundary),
             model.deck.top_sponge.enabled ? QStringLiteral("ON") : QStringLiteral("OFF"));
    makeNode(bcRoot, QStringLiteral("Von Karman Synthetic Inlet"), QStringLiteral("bc.vkinlet"), ic(GlyphId::Boundary),
             model.deck.vk_inlet.enable ? QStringLiteral("ON") : QStringLiteral("OFF"));
    makeNode(regRoot, QStringLiteral("Lagrangian Particles"), QStringLiteral("regions.particles"), ic(GlyphId::Particles),
             model.deck.particles.enabled ? QStringLiteral("ON") : QStringLiteral("OFF"));

    // 4. Derived Parts (checkable visibility)
    auto* derRoot = makeNode(simRoot,
                             QStringLiteral("Derived Parts"),
                             QStringLiteral("derived.root"),
                             ic(GlyphId::Slice),
                             QString::number(model.derivedParts.size()));
    for (const auto& part : model.derivedParts) {
        GlyphId g = GlyphId::Slice;
        switch (part.kind) {
        case DerivedPartKind::Clip:
        case DerivedPartKind::BoxCrop:       g = GlyphId::Clip; break;
        case DerivedPartKind::Isosurface:    g = GlyphId::Isosurface; break;
        case DerivedPartKind::Streamline:    g = GlyphId::Streamline; break;
        case DerivedPartKind::VectorGlyph:   g = GlyphId::VectorGlyph; break;
        case DerivedPartKind::SurfaceLic:    g = GlyphId::SurfaceLic; break;
        case DerivedPartKind::Volume:        g = GlyphId::Volume; break;
        case DerivedPartKind::ParticleCloud: g = GlyphId::Particles; break;
        default:                             g = GlyphId::Slice; break;
        }
        auto* item = makeNode(derRoot,
                              part.name,
                              QStringLiteral("derived.item:%1").arg(part.id),
                              ic(g),
                              derivedPartKindName(part.kind));
        item->setFlags(item->flags() | Qt::ItemIsUserCheckable);
        item->setCheckState(0, part.visible ? Qt::Checked : Qt::Unchecked);
        item->setData(0, kRoleDerivedId, part.id);
    }

    // 5. Solvers
    auto* solvRoot = makeNode(simRoot, QStringLiteral("Solvers"), QStringLiteral("solver.root"), ic(GlyphId::Solver));
    makeNode(solvRoot, QStringLiteral("Time Stepping"), QStringLiteral("solver.time"), ic(GlyphId::Solver));
    makeNode(solvRoot, QStringLiteral("Time-Averaged Statistics"), QStringLiteral("solver.stats"), ic(GlyphId::Monitor),
             model.deck.statistics_enabled ? QStringLiteral("ON") : QStringLiteral("OFF"));
    makeNode(solvRoot, QStringLiteral("Output Formats & Schedule"), QStringLiteral("solver.output"), ic(GlyphId::SaveProject));

    // 6. Reports & Monitors
    auto* monRoot = makeNode(simRoot, QStringLiteral("Reports & Monitors"), QStringLiteral("monitors.root"), ic(GlyphId::Monitor));
    makeNode(monRoot, QStringLiteral("Mesh & Stability Diagnostics"), QStringLiteral("monitors.diagnostics"), ic(GlyphId::Validate));
    auto* probeRoot = makeNode(monRoot,
                               QStringLiteral("Probes"),
                               QStringLiteral("probes.root"),
                               ic(GlyphId::Probe),
                               QString::number(model.deck.probes.size()));
    for (int i = 0; i < static_cast<int>(model.deck.probes.size()); ++i) {
        const auto& pr = model.deck.probes[static_cast<std::size_t>(i)];
        makeNode(probeRoot,
                 QString::fromStdString(pr.name),
                 QStringLiteral("probes.item:%1").arg(i),
                 ic(GlyphId::Probe),
                 pr.is_line ? QStringLiteral("Line") : QStringLiteral("Point"));
    }

    // 7. Plots
    auto* plotRoot = makeNode(simRoot, QStringLiteral("Plots"), QStringLiteral("plots.root"), ic(GlyphId::Plot));
    makeNode(plotRoot, QStringLiteral("Live Residuals"), QStringLiteral("plots.residuals"), ic(GlyphId::Plot));
    makeNode(plotRoot, QStringLiteral("Solver Throughput (MLUPS)"), QStringLiteral("plots.throughput"), ic(GlyphId::Plot));
    makeNode(plotRoot, QStringLiteral("Probe Monitor History"), QStringLiteral("plots.probes"), ic(GlyphId::Plot));

    // 8. Scenes
    auto* sceneRoot = makeNode(simRoot, QStringLiteral("Scenes"), QStringLiteral("scenes.root"), ic(GlyphId::Scene));
    makeNode(sceneRoot, QStringLiteral("3D Geometry & Field Scene"), QStringLiteral("scenes.main"), ic(GlyphId::Scene));
    makeNode(sceneRoot, QStringLiteral("Lighting & OSPRay Ray Tracing"), QStringLiteral("scenes.lighting"), ic(GlyphId::Scene));
    makeNode(sceneRoot, QStringLiteral("Saved Camera Views"), QStringLiteral("scenes.cameras"), ic(GlyphId::CameraIso),
             QString::number(model.cameraPresets.size()));

    // 9. Tools & Ecosystem
    auto* toolsRoot = makeNode(simRoot, QStringLiteral("Tools & Ecosystem"), QStringLiteral("tools.root"), ic(GlyphId::Plugin));
    makeNode(toolsRoot, QStringLiteral("Color Maps"), QStringLiteral("tools.colormaps"), ic(GlyphId::Scene));
    makeNode(toolsRoot, QStringLiteral("Data Tables (CSV)"), QStringLiteral("tools.tables"), ic(GlyphId::Spreadsheet));
    makeNode(toolsRoot, QStringLiteral("Plugins & StreamCenter+"), QStringLiteral("tools.plugins"), ic(GlyphId::Plugin));
    makeNode(toolsRoot, QStringLiteral("Parametric Batch Study"), QStringLiteral("tools.batch"), ic(GlyphId::BatchQueue),
             QString::number(model.batchCases.size()));
    makeNode(toolsRoot, QStringLiteral("Raw .coollbm Deck"), QStringLiteral("tools.toml"), ic(GlyphId::Settings));

    simRoot->setExpanded(true);
    geomRoot->setExpanded(true);
    contRoot->setExpanded(true);
    regRoot->setExpanded(true);
    derRoot->setExpanded(true);
    solvRoot->setExpanded(true);
    monRoot->setExpanded(true);
    sceneRoot->setExpanded(true);
    toolsRoot->setExpanded(true);

    rebuilding_ = false;
    selectNodeByKey(keyToKeep.isEmpty() ? QStringLiteral("monitors.diagnostics") : keyToKeep);
    if (!filterEdit_->text().trimmed().isEmpty()) {
        onFilterTextChanged(filterEdit_->text());
    }
}

QString SimulationTreeWidget::selectedNodeKey() const {
    auto* cur = tree_->currentItem();
    return cur ? cur->data(0, kRoleNodeKey).toString() : QString();
}

QTreeWidgetItem* SimulationTreeWidget::findItemByKey(QTreeWidgetItem* root, const QString& key) const {
    if (!root) return nullptr;
    if (root->data(0, kRoleNodeKey).toString() == key) return root;
    for (int i = 0; i < root->childCount(); ++i) {
        if (auto* found = findItemByKey(root->child(i), key)) return found;
    }
    return nullptr;
}

void SimulationTreeWidget::selectNodeByKey(const QString& nodeKey) {
    for (int i = 0; i < tree_->topLevelItemCount(); ++i) {
        if (auto* found = findItemByKey(tree_->topLevelItem(i), nodeKey)) {
            tree_->setCurrentItem(found);
            tree_->scrollToItem(found);
            return;
        }
    }
}

void SimulationTreeWidget::collectKeysRecursive(QTreeWidgetItem* item, QStringList& out) const {
    if (!item) return;
    const QString k = item->data(0, kRoleNodeKey).toString();
    if (!k.isEmpty()) out.append(k);
    for (int i = 0; i < item->childCount(); ++i) {
        collectKeysRecursive(item->child(i), out);
    }
}

QStringList SimulationTreeWidget::allNodeKeys() const {
    QStringList out;
    for (int i = 0; i < tree_->topLevelItemCount(); ++i) {
        collectKeysRecursive(tree_->topLevelItem(i), out);
    }
    return out;
}

bool SimulationTreeWidget::filterRecursive(QTreeWidgetItem* item, const QString& needle) {
    bool childMatched = false;
    for (int i = 0; i < item->childCount(); ++i) {
        if (filterRecursive(item->child(i), needle)) childMatched = true;
    }
    const bool selfMatch = needle.isEmpty() || item->text(0).contains(needle, Qt::CaseInsensitive);
    const bool visible = selfMatch || childMatched;
    item->setHidden(!visible);
    if (childMatched && !needle.isEmpty()) item->setExpanded(true);
    return visible;
}

void SimulationTreeWidget::onFilterTextChanged(const QString& text) {
    const QString needle = text.trimmed();
    for (int i = 0; i < tree_->topLevelItemCount(); ++i) {
        filterRecursive(tree_->topLevelItem(i), needle);
    }
}

void SimulationTreeWidget::onCurrentItemChanged(QTreeWidgetItem* current, QTreeWidgetItem* previous) {
    Q_UNUSED(previous);
    if (rebuilding_ || !current) return;
    emit nodeSelected(current->data(0, kRoleNodeKey).toString());
}

void SimulationTreeWidget::onItemChanged(QTreeWidgetItem* item, int column) {
    if (rebuilding_ || !item || column != 0) return;
    const QString derivedId = item->data(0, kRoleDerivedId).toString();
    if (!derivedId.isEmpty()) {
        emit toggleDerivedPartVisibilityRequested(derivedId, item->checkState(0) == Qt::Checked);
    }
}

void SimulationTreeWidget::onContextMenu(const QPoint& pos) {
    auto* item = tree_->itemAt(pos);
    if (!item) return;
    const QString key = item->data(0, kRoleNodeKey).toString();
    QMenu menu(this);

    if (key == QStringLiteral("geom.root") || key.startsWith(QStringLiteral("geom.item:"))) {
        menu.addAction(QStringLiteral("Add Box Primitive"), [this]() { emit addGeometryRequested(QStringLiteral("Box")); });
        menu.addAction(QStringLiteral("Add Sphere Primitive"), [this]() { emit addGeometryRequested(QStringLiteral("Sphere")); });
        menu.addAction(QStringLiteral("Add Cylinder Primitive"), [this]() { emit addGeometryRequested(QStringLiteral("Cylinder")); });
        menu.addAction(QStringLiteral("Import STL Mesh..."), [this]() { emit addGeometryRequested(QStringLiteral("Stl")); });
        if (key.startsWith(QStringLiteral("geom.item:"))) {
            menu.addSeparator();
            const int idx = key.mid(10).toInt();
            menu.addAction(QStringLiteral("Delete Geometry Part"), [this, idx]() { emit removeGeometryRequested(idx); });
        }
    } else if (key == QStringLiteral("derived.root") || key.startsWith(QStringLiteral("derived.item:"))) {
        for (const QString& kind : {QStringLiteral("Slice"), QStringLiteral("Clip"), QStringLiteral("BoxCrop"),
                                    QStringLiteral("Isosurface"), QStringLiteral("Streamline"), QStringLiteral("VectorGlyph"),
                                    QStringLiteral("SurfaceLic"), QStringLiteral("Volume"), QStringLiteral("DomainSurface"),
                                    QStringLiteral("ParticleCloud")}) {
            menu.addAction(QStringLiteral("New %1").arg(kind), [this, kind]() { emit addDerivedPartRequested(kind); });
        }
        if (key.startsWith(QStringLiteral("derived.item:"))) {
            menu.addSeparator();
            const QString id = key.mid(13);
            menu.addAction(QStringLiteral("Delete Derived Part"), [this, id]() { emit removeDerivedPartRequested(id); });
        }
    } else if (key == QStringLiteral("probes.root") || key.startsWith(QStringLiteral("probes.item:"))) {
        menu.addAction(QStringLiteral("Add Point Probe"), [this]() { emit addProbeRequested(false); });
        menu.addAction(QStringLiteral("Add Line Probe"), [this]() { emit addProbeRequested(true); });
        if (key.startsWith(QStringLiteral("probes.item:"))) {
            menu.addSeparator();
            const int idx = key.mid(12).toInt();
            menu.addAction(QStringLiteral("Delete Probe"), [this, idx]() { emit removeProbeRequested(idx); });
        }
    }

    if (!menu.isEmpty()) {
        menu.exec(tree_->viewport()->mapToGlobal(pos));
    }
}

} // namespace coollbm::gui
