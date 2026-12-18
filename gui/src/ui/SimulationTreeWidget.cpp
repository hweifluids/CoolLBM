#include "SimulationTreeWidget.hpp"

#include "app/VectorIcons.hpp"

#include <QEvent>
#include <QFileInfo>
#include <QHBoxLayout>
#include <QInputDialog>
#include <QKeyEvent>
#include <QLabel>
#include <QMenu>
#include <QPainter>
#include <QPainterPath>
#include <QSet>
#include <QToolButton>
#include <QVBoxLayout>

namespace coollbm::gui {

namespace {
constexpr int kRoleNodeKey = Qt::UserRole + 1;
constexpr int kRoleSceneId = Qt::UserRole + 2;
constexpr int kRoleDisplayerId = Qt::UserRole + 3;
constexpr int kRoleDisplayerHasLegend = Qt::UserRole + 4;
} // namespace

OutlineTreeWidget::OutlineTreeWidget(QWidget* parent)
    : QTreeWidget(parent) {
    setObjectName(QStringLiteral("simulation_tree"));
    setHeaderHidden(true);
    setIndentation(18);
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
    QColor softGuide = guideColor_;
    softGuide.setAlpha(135);
    painter->setPen(QPen(softGuide, 1.0));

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
            arrow.moveTo(cx - 3.2, centerY - 1.5);
            arrow.lineTo(cx + 3.2, centerY - 1.5);
            arrow.lineTo(cx, centerY + 2.5);
        } else {
            arrow.moveTo(cx - 1.5, centerY - 3.2);
            arrow.lineTo(cx - 1.5, centerY + 3.2);
            arrow.lineTo(cx + 2.5, centerY);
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

QSize ContentSelectionTreeDelegate::sizeHint(const QStyleOptionViewItem& option, const QModelIndex& index) const {
    QSize s = QStyledItemDelegate::sizeHint(option, index);
    s.setHeight(20);
    return s;
}

void ContentSelectionTreeDelegate::paint(QPainter* painter, const QStyleOptionViewItem& option, const QModelIndex& index) const {
    QStyleOptionViewItem opt = option;
    initStyleOption(&opt, index);

    painter->save();
    painter->setRenderHint(QPainter::Antialiasing, true);

    const bool selected = (opt.state & QStyle::State_Selected);
    const bool hovered = (opt.state & QStyle::State_MouseOver);
    const QRect r = opt.rect;
    int x = r.left() + 2;

    const QVariant checkVar = index.data(Qt::CheckStateRole);
    const bool hasCheck = checkVar.isValid();
    if (hasCheck) {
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

    const int contentStart = x;
    int iconAdvance = 0;
    if (!opt.icon.isNull()) {
        iconAdvance = 18;
    } else {
        iconAdvance = 2;
    }
    const int availTextW = qMax(10, r.right() - (contentStart + iconAdvance + 6));
    const QString elided = opt.fontMetrics.elidedText(opt.text, Qt::ElideRight, availTextW);
    const int textW = opt.fontMetrics.horizontalAdvance(elided);

    // Authentic STAR-CCM+ 2602 content-hugging soft highlight (leaves trailing whitespace clean)
    const int pillRight = qMin(r.right() - 2, contentStart + iconAdvance + textW + 8);
    const QRectF pillRect(contentStart - 1, r.top() + 1.0, qMax(20, pillRight - (contentStart - 1)), r.height() - 2.0);
    if (selected) {
        painter->setPen(Qt::NoPen);
        painter->setBrush(selBg_);
        painter->drawRoundedRect(pillRect, 2.0, 2.0);
    } else if (hovered) {
        QColor h = selBg_;
        h.setAlpha(110);
        painter->setPen(Qt::NoPen);
        painter->setBrush(h);
        painter->drawRoundedRect(pillRect, 2.0, 2.0);
    }

    if (!opt.icon.isNull()) {
        const QPixmap pm = opt.icon.pixmap(14, 14, QIcon::Normal);
        painter->drawPixmap(contentStart + 2, r.center().y() - pm.height() / 2, pm);
    }

    painter->setPen(selected ? selText_ : opt.palette.text().color());
    painter->setFont(opt.font);
    const QRect textRect(contentStart + iconAdvance + 1, r.top(), availTextW, r.height());
    painter->drawText(textRect, Qt::AlignVCenter | Qt::AlignLeft, elided);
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
    hl->setContentsMargins(6, 0, 4, 0);
    auto* titleLbl = new QLabel(QStringLiteral("Simulation"), hdr);
    titleLbl->setObjectName(QStringLiteral("panel_title"));
    hl->addWidget(titleLbl, 1);
    auto* findBtn = new QToolButton(hdr);
    findBtn->setText(QStringLiteral("Filter"));
    findBtn->setToolTip(QStringLiteral("Filter simulation tree (Ctrl+F)"));
    findBtn->setAutoRaise(true);
    findBtn->setFixedHeight(18);
    hl->addWidget(findBtn);
    lay->addWidget(hdr);

    searchBar_ = new QWidget(this);
    auto* sbLay = new QHBoxLayout(searchBar_);
    sbLay->setContentsMargins(4, 3, 4, 3);
    sbLay->setSpacing(4);
    searchEdit_ = new QLineEdit(searchBar_);
    searchEdit_->setPlaceholderText(QStringLiteral("Filter tree nodes... (Esc to close)"));
    searchEdit_->setClearButtonEnabled(true);
    searchEdit_->setMinimumHeight(24);
    searchEdit_->installEventFilter(this);
    sbLay->addWidget(searchEdit_, 1);
    searchBar_->setVisible(false);
    lay->addWidget(searchBar_);

    tree_ = new OutlineTreeWidget(this);
    tree_->installEventFilter(this);
    lay->addWidget(tree_, 1);

    connect(findBtn, &QToolButton::clicked, this, &SimulationTreeWidget::showSearchFilter);
    connect(searchEdit_, &QLineEdit::textChanged, this, &SimulationTreeWidget::applyFilterText);
    connect(tree_, &QTreeWidget::currentItemChanged, this, &SimulationTreeWidget::onCurrentItemChanged);
    connect(tree_, &QTreeWidget::itemDoubleClicked, this, &SimulationTreeWidget::onItemDoubleClicked);
    connect(tree_, &QTreeWidget::itemChanged, this, &SimulationTreeWidget::onItemChanged);
    connect(tree_, &QTreeWidget::customContextMenuRequested, this, &SimulationTreeWidget::onContextMenu);
}

void SimulationTreeWidget::showSearchFilter() {
    if (!searchBar_ || !searchEdit_) return;
    if (searchBar_->isVisible() && searchEdit_->hasFocus()) {
        searchEdit_->clear();
        searchBar_->setVisible(false);
        tree_->setFocus();
        return;
    }
    searchBar_->setVisible(true);
    searchEdit_->setFocus();
    searchEdit_->selectAll();
}

bool SimulationTreeWidget::filterRecursive(QTreeWidgetItem* item, const QString& needle) {
    if (!item) return false;
    bool childMatched = false;
    for (int i = 0; i < item->childCount(); ++i) {
        if (filterRecursive(item->child(i), needle)) childMatched = true;
    }
    const bool selfMatched = needle.isEmpty() || item->text(0).contains(needle, Qt::CaseInsensitive);
    const bool show = selfMatched || childMatched;
    item->setHidden(!show);
    if (!needle.isEmpty() && childMatched) {
        item->setExpanded(true);
    }
    return show;
}

void SimulationTreeWidget::applyFilterText(const QString& text) {
    const QString needle = text.trimmed();
    for (int i = 0; i < tree_->topLevelItemCount(); ++i) {
        filterRecursive(tree_->topLevelItem(i), needle);
    }
}

void SimulationTreeWidget::promptRenameSelected() {
    auto* cur = tree_->currentItem();
    if (!cur) return;
    const QString key = cur->data(0, kRoleNodeKey).toString();
    const bool renamable = key.startsWith(QStringLiteral("scene.item:")) ||
                           key.startsWith(QStringLiteral("displayer.item:")) ||
                           key.startsWith(QStringLiteral("derived.item:")) ||
                           key.startsWith(QStringLiteral("plot.item:")) ||
                           key.startsWith(QStringLiteral("geom.item:")) ||
                           key.startsWith(QStringLiteral("nesting.box:")) ||
                           key.startsWith(QStringLiteral("probes.item:")) ||
                           key.startsWith(QStringLiteral("report.item:")) ||
                           key.startsWith(QStringLiteral("fieldfn.item:"));
    if (!renamable) return;
    bool ok = false;
    QString baseLabel = cur->text(0).section(QStringLiteral(" ["), 0, 0).section(QStringLiteral(" = "), 0, 0);
    if (key.startsWith(QStringLiteral("nesting.box:"))) {
        const int colon = baseLabel.indexOf(QStringLiteral(": "));
        if (colon >= 0) baseLabel = baseLabel.mid(colon + 2);
        baseLabel = baseLabel.section(QStringLiteral(" ("), 0, 0);
    }
    const QString next = QInputDialog::getText(
        this, QStringLiteral("Rename Item"), QStringLiteral("New Name:"), QLineEdit::Normal, baseLabel, &ok).trimmed();
    if (ok && !next.isEmpty()) {
        emit nodeRenamed(key, next);
    }
}

bool SimulationTreeWidget::eventFilter(QObject* watched, QEvent* event) {
    if (watched == searchEdit_ && event->type() == QEvent::KeyPress) {
        auto* ke = static_cast<QKeyEvent*>(event);
        if (ke->key() == Qt::Key_Escape) {
            searchEdit_->clear();
            searchBar_->setVisible(false);
            tree_->setFocus();
            return true;
        }
    }
    if (watched == tree_ && event->type() == QEvent::KeyPress) {
        auto* ke = static_cast<QKeyEvent*>(event);
        if ((ke->modifiers() & Qt::ControlModifier) && ke->key() == Qt::Key_F) {
            showSearchFilter();
            return true;
        }
        if (ke->key() == Qt::Key_F2) {
            promptRenameSelected();
            return true;
        }
        if (ke->key() == Qt::Key_Delete) {
            const QString key = selectedNodeKey();
            if (key.startsWith(QStringLiteral("geom.item:"))) {
                emit removeGeometryRequested(key.mid(10).toInt());
                return true;
            }
            if (key.startsWith(QStringLiteral("nesting.box:"))) {
                emit removeNestingBoxRequested(key.mid(12).toInt());
                return true;
            }
            if (key.startsWith(QStringLiteral("derived.item:"))) {
                emit removeDerivedPartRequested(key.mid(13));
                return true;
            }
            if (key.startsWith(QStringLiteral("probes.item:"))) {
                emit removeProbeRequested(key.mid(12).toInt());
                return true;
            }
            if (key.startsWith(QStringLiteral("report.item:"))) {
                emit removeReportRequested(key.mid(12));
                return true;
            }
            if (key.startsWith(QStringLiteral("fieldfn.item:"))) {
                emit removeFieldFunctionRequested(key.mid(13));
                return true;
            }
            if (key.startsWith(QStringLiteral("displayer.item:"))) {
                if (auto* cur = tree_->currentItem()) {
                    emit removeDisplayerRequested(cur->data(0, kRoleSceneId).toString(),
                                                  cur->data(0, kRoleDisplayerId).toString());
                    return true;
                }
            }
            if (key.startsWith(QStringLiteral("scene.item:"))) {
                emit deleteSceneRequested(key.mid(11));
                return true;
            }
            if (key.startsWith(QStringLiteral("plot.item:"))) {
                const QString pid = key.mid(10);
                if (pid != QStringLiteral("plot_residuals") &&
                    pid != QStringLiteral("plot_forces") &&
                    pid != QStringLiteral("plot_energy") &&
                    pid != QStringLiteral("plot_performance") &&
                    pid != QStringLiteral("plot_probes")) {
                    emit deletePlotRequested(pid);
                    return true;
                }
            }
        }
    }
    return QWidget::eventFilter(watched, event);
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
        QString name = g.name.empty() ? QStringLiteral("Part %1").arg(i + 1) : QString::fromStdString(g.name);
        bool stlMissing = false;
        if (g.kind == coollbm::generic::GeometryKind::Stl) {
            std::filesystem::path p(g.file);
            if (!p.is_absolute() && !model.deck.base_dir.empty()) p = model.deck.base_dir / p;
            if (g.file.empty() || !QFileInfo::exists(QString::fromStdString(p.generic_string()))) {
                stlMissing = true;
                name += QStringLiteral(" [Missing STL]");
            }
        }
        if (g.is_rotating()) {
            if (std::fabs(g.rpm) > 1.0e-12) {
                name += QStringLiteral(" [Rotating %1 RPM]").arg(g.rpm, 0, 'f', 0);
            } else {
                name += QStringLiteral(" [Rotating]");
            }
            if (!g.moving_voxels) {
                name += QStringLiteral(" [Static Tangential]");
            }
        }
        if (g.curved_wall.has_value() && *g.curved_wall) {
            name += QStringLiteral(" [Curved Wall]");
        }
        auto* gItem = makeNode(partsNode, name, QStringLiteral("geom.item:%1").arg(i), ic(GlyphId::Geometry));
        if (stlMissing) {
            gItem->setToolTip(0, QStringLiteral("Warning: STL mesh file could not be found on disk."));
        }
    }
    auto* opsNode = makeNode(geomRoot, QStringLiteral("Operations"), QStringLiteral("geom.ops"), ic(GlyphId::Solver));
    makeNode(opsNode, QStringLiteral("Grid Nesting & Refinement"), QStringLiteral("continua.nesting"), ic(GlyphId::Mesh));

    // 2. Continua (exact STAR-CCM+ Physics 1 + Mesh 1)
    auto* contRoot = makeNode(simRoot, QStringLiteral("Continua"), QStringLiteral("continua.root"), ic(GlyphId::Continua));
    auto* physRoot = makeNode(contRoot, QStringLiteral("Physics 1"), QStringLiteral("continua.physics_root"), ic(GlyphId::Physics));
    auto* modelsNode = makeNode(physRoot, QStringLiteral("Models"), QStringLiteral("continua.models"), ic(GlyphId::Continua));
    makeNode(modelsNode, QStringLiteral("Three Dimensional"), QStringLiteral("continua.models"), ic(GlyphId::Physics));
    const QString collLabel = (model.deck.collision == Collision_Operator::TRT)
                                  ? QStringLiteral("TRT")
                                  : (model.deck.collision == Collision_Operator::MRT
                                         ? QStringLiteral("MRT")
                                         : (model.deck.collision == Collision_Operator::KBC
                                                ? QStringLiteral("%1KBC-%2")
                                                      .arg(model.deck.kbc.compressible ? QStringLiteral("Comp. ") : QString(),
                                                           QString::fromLatin1(get_kbc_variant_name(model.deck.kbc.resolved_variant())))
                                                : QStringLiteral("SRT")));
    makeNode(modelsNode,
             QStringLiteral("Lattice Boltzmann (%1, %2)")
                 .arg(model.deck.velocity_set == Momentum_Lattice::Q27 ? QStringLiteral("D3Q27") : QStringLiteral("D3Q19"), collLabel),
             QStringLiteral("continua.lattice"), ic(GlyphId::Mesh));
    makeNode(modelsNode,
             model.deck.unit_mode == coollbm::generic::UnitMode::SI ? QStringLiteral("Physical Units (SI)") : QStringLiteral("Lattice Units"),
             QStringLiteral("continua.units"), ic(GlyphId::Physics));
    makeNode(modelsNode, QStringLiteral("Fluid Properties"), QStringLiteral("continua.physics"), ic(GlyphId::Physics));
    if (model.deck.sgs.enabled) {
        QString sgsLabel = QStringLiteral("Smagorinsky-Lilly LES");
        if (model.deck.sgs.model == Subgrid_Model::WALE) sgsLabel = QStringLiteral("WALE LES");
        else if (model.deck.sgs.model == Subgrid_Model::Vreman) sgsLabel = QStringLiteral("Vreman LES");
        makeNode(modelsNode, sgsLabel, QStringLiteral("continua.sgs"), ic(GlyphId::Physics));
    }
    if (model.deck.wall_model.enabled) {
        makeNode(modelsNode, QStringLiteral("Equilibrium Wall Model"), QStringLiteral("continua.wall"), ic(GlyphId::Boundary));
    }
    bool anyPartCurvedWall = false;
    for (const auto& g : model.deck.geometries) {
        if (g.curved_wall.has_value() && *g.curved_wall) { anyPartCurvedWall = true; break; }
    }
    if (model.deck.curved_wall.enabled || anyPartCurvedWall) {
        QString cwModeLabel = QStringLiteral("Auto");
        if (model.deck.curved_wall.mode == coollbm::solver::Curved_Wall_Mode::Bouzidi) cwModeLabel = QStringLiteral("Bouzidi");
        else if (model.deck.curved_wall.mode == coollbm::solver::Curved_Wall_Mode::WallModel) cwModeLabel = QStringLiteral("Reichardt WM");
        makeNode(modelsNode,
                 QStringLiteral("Curved Wall Boundary (%1)").arg(cwModeLabel),
                 QStringLiteral("continua.curved_wall"), ic(GlyphId::Boundary));
    }
    if (model.deck.surface_ibm.enabled) {
        makeNode(modelsNode, QStringLiteral("SurfaceIBM"), QStringLiteral("continua.ibm"), ic(GlyphId::Geometry));
    }
    if (model.deck.thermal_enabled) {
        makeNode(modelsNode,
                 model.deck.thermal_lattice == Temperature_Lattice::Q27
                     ? QStringLiteral("Total Energy (D3Q27)")
                     : (model.deck.thermal_lattice == Temperature_Lattice::Q19
                            ? QStringLiteral("Thermal Energy (D3Q19)")
                            : QStringLiteral("Thermal Energy (D3Q7)")),
                 QStringLiteral("continua.thermal"), ic(GlyphId::Physics));
    }
    if (model.deck.particles.enabled) {
        makeNode(modelsNode, QStringLiteral("Lagrangian Multiphase"), QStringLiteral("solver.particles"), ic(GlyphId::Particles));
    }
    if (model.deck.acoustics.enabled) {
        QString acLabel = QStringLiteral("Aeroacoustics");
        if (model.deck.acoustics.near_field.enabled && model.deck.acoustics.fwh.enabled) {
            acLabel = QStringLiteral("Aeroacoustics (Near-Field + FWH)");
        } else if (model.deck.acoustics.fwh.enabled) {
            acLabel = QStringLiteral("Aeroacoustics (Far-Field FWH)");
        } else if (model.deck.acoustics.near_field.enabled) {
            acLabel = QStringLiteral("Aeroacoustics (Near-Field Direct)");
        }
        makeNode(modelsNode, acLabel, QStringLiteral("solver.acoustics"), ic(GlyphId::Monitor));
    }
    makeNode(physRoot, QStringLiteral("Reference Values"), QStringLiteral("continua.units"), ic(GlyphId::Settings));
    makeNode(physRoot, QStringLiteral("Initial Conditions"), QStringLiteral("continua.initial"), ic(GlyphId::Physics));

    auto* meshRoot = makeNode(contRoot, QStringLiteral("Mesh 1"), QStringLiteral("continua.mesh_root"), ic(GlyphId::Mesh));
    makeNode(meshRoot, QStringLiteral("Grid Sizing"), QStringLiteral("continua.domain"), ic(GlyphId::Mesh));
    makeNode(meshRoot, QStringLiteral("Domain Decomposition"), QStringLiteral("continua.gpu_split"), ic(GlyphId::HpcExport));
    auto* nestNode = makeNode(meshRoot, QStringLiteral("Grid Nesting & Refinement"), QStringLiteral("continua.nesting"), ic(GlyphId::Mesh));
    for (int i = 0; i < static_cast<int>(model.deck.nesting_boxes.size()); ++i) {
        const auto& b = model.deck.nesting_boxes[static_cast<std::size_t>(i)];
        const int ratio = 1 << (i + 1);
        const QString bName = b.name.empty() ? QStringLiteral("Box_%1").arg(i + 1) : QString::fromStdString(b.name);
        makeNode(nestNode,
                 QStringLiteral("L%1: %2 (%3x)").arg(i + 1).arg(bName).arg(ratio),
                 QStringLiteral("nesting.box:%1").arg(i),
                 ic(GlyphId::Clip));
    }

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
    auto* acNode = makeNode(solvRoot, QStringLiteral("Aeroacoustics"), QStringLiteral("solver.acoustics"), ic(GlyphId::Monitor));
    auto* nfNode = makeNode(acNode, QStringLiteral("Near-Field Direct Resolution"), QStringLiteral("acoustics.near_field"), ic(GlyphId::Probe));
    for (int i = 0; i < static_cast<int>(model.deck.acoustics.microphones.size()); ++i) {
        const auto& m = model.deck.acoustics.microphones[static_cast<std::size_t>(i)];
        const QString mLabel = m.name.empty() ? QStringLiteral("Mic %1").arg(i + 1) : QString::fromStdString(m.name);
        makeNode(nfNode,
                 QStringLiteral("%1 (%2)").arg(mLabel, QString::fromLatin1(coollbm::acoustics::array_kind_name(m.kind))),
                 QStringLiteral("acoustics.mic:%1").arg(i), ic(GlyphId::Probe));
    }
    auto* fwhNode = makeNode(acNode, QStringLiteral("Far-Field FWH Analogy"), QStringLiteral("acoustics.fwh"), ic(GlyphId::Isosurface));
    for (int i = 0; i < static_cast<int>(model.deck.acoustics.fwh.observers.size()); ++i) {
        const auto& o = model.deck.acoustics.fwh.observers[static_cast<std::size_t>(i)];
        const QString oLabel = o.name.empty() ? QStringLiteral("Observer %1").arg(i + 1) : QString::fromStdString(o.name);
        makeNode(fwhNode,
                 QStringLiteral("%1 (%2)").arg(oLabel, QString::fromLatin1(coollbm::acoustics::array_kind_name(o.kind))),
                 QStringLiteral("acoustics.observer:%1").arg(i), ic(GlyphId::Monitor));
    }
    makeNode(solvRoot, QStringLiteral("Auto-Save & Export"), QStringLiteral("solver.output"), ic(GlyphId::SaveProject));

    // 6. Stopping Criteria
    auto* stopRoot = makeNode(simRoot, QStringLiteral("Stopping Criteria"), QStringLiteral("stopping.root"), ic(GlyphId::Stop));
    makeNode(stopRoot, QStringLiteral("Maximum Steps"), QStringLiteral("solver.time"), ic(GlyphId::Solver));
    makeNode(stopRoot, QStringLiteral("Maximum Physical Time"), QStringLiteral("solver.time"), ic(GlyphId::TimeSlider));
    makeNode(stopRoot, QStringLiteral("Convergence & Divergence Guard"), QStringLiteral("stopping.criteria"), ic(GlyphId::Stop));

    // 7. Reports
    const SimulationDiagnostics diag = model.computeDiagnostics();
    auto* repRoot = makeNode(simRoot, QStringLiteral("Reports"), QStringLiteral("reports.root"), ic(GlyphId::Validate));
    QString diagLabel = QStringLiteral("Simulation Diagnostics");
    if (!diag.valid) {
        diagLabel += QStringLiteral(" [Error]");
    } else if (!diag.warnings.isEmpty()) {
        diagLabel += QStringLiteral(" [%1 Warning%2]").arg(diag.warnings.size()).arg(diag.warnings.size() > 1 ? QStringLiteral("s") : QString());
    }
    auto* diagItem = makeNode(repRoot, diagLabel, QStringLiteral("reports.diagnostics"), ic(GlyphId::Validate));
    if (!diag.valid) {
        diagItem->setToolTip(0, diag.errorMessage);
    } else if (!diag.warnings.isEmpty()) {
        diagItem->setToolTip(0, diag.warnings.join('\n'));
    }
    makeNode(repRoot, QStringLiteral("Aerodynamic Reference"), QStringLiteral("reports.aero"), ic(GlyphId::Monitor));
    for (const auto& rpt : model.reports) {
        const QString lbl = rpt.hasEvaluated
            ? QStringLiteral("%1 = %2 %3").arg(rpt.name).arg(rpt.lastValue, 0, 'g', 5).arg(rpt.lastUnit).trimmed()
            : rpt.name;
        auto* rItem = makeNode(repRoot, lbl, QStringLiteral("report.item:%1").arg(rpt.id), ic(GlyphId::Validate));
        if (!rpt.lastDetail.isEmpty()) rItem->setToolTip(0, rpt.lastDetail);
    }

    // 8. Monitors
    auto* monRoot = makeNode(simRoot, QStringLiteral("Monitors"), QStringLiteral("monitors.root"), ic(GlyphId::Monitor));
    auto plotTitleOr = [&](const QString& pid, const QString& fallback) {
        if (const auto* pl = model.findPlot(pid); pl && !pl->name.trimmed().isEmpty()) {
            return pl->name;
        }
        return fallback;
    };
    makeNode(monRoot, plotTitleOr(QStringLiteral("plot_residuals"), QStringLiteral("Residuals")),
             QStringLiteral("plot.item:plot_residuals"), ic(GlyphId::Monitor));
    makeNode(monRoot, plotTitleOr(QStringLiteral("plot_forces"), QStringLiteral("Aerodynamic Forces")),
             QStringLiteral("plot.item:plot_forces"), ic(GlyphId::Monitor));
    makeNode(monRoot, plotTitleOr(QStringLiteral("plot_energy"), QStringLiteral("Energy & Mass")),
             QStringLiteral("plot.item:plot_energy"), ic(GlyphId::Monitor));
    makeNode(monRoot, plotTitleOr(QStringLiteral("plot_performance"), QStringLiteral("Solver Performance")),
             QStringLiteral("plot.item:plot_performance"), ic(GlyphId::Monitor));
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
            dNode->setData(0, kRoleDisplayerHasLegend,
                           d.kind != DisplayerKind::Outline && d.kind != DisplayerKind::Geometry);
        }
        makeNode(scNode, QStringLiteral("Attributes"), QStringLiteral("scene.attrs:%1").arg(sc.id), ic(GlyphId::Settings));
        makeNode(scNode, QStringLiteral("Current View"), QStringLiteral("scene.view:%1").arg(sc.id), ic(GlyphId::CameraAxis));
    }

    // 11. Tools (authentic STAR-CCM+ Tools hierarchy — zero internal file/plugin leaks)
    auto* toolsRoot = makeNode(simRoot, QStringLiteral("Tools"), QStringLiteral("tools.root"), ic(GlyphId::Settings));
    auto* coordsNode = makeNode(toolsRoot, QStringLiteral("Coordinate Systems"), QStringLiteral("tools.coords"), ic(GlyphId::CameraAxis));
    makeNode(coordsNode, QStringLiteral("Laboratory"), QStringLiteral("tools.coords.lab"), ic(GlyphId::CameraAxis));
    makeNode(toolsRoot, QStringLiteral("Color Maps"), QStringLiteral("tools.colormaps"), ic(GlyphId::Scene));
    auto* ffToolsNode = makeNode(toolsRoot, QStringLiteral("Field Functions"), QStringLiteral("tools.fieldfunctions"), ic(GlyphId::Physics));
    for (const auto& fn : model.fieldFunctions) {
        auto* fnItem = makeNode(ffToolsNode, fn.name, QStringLiteral("fieldfn.item:%1").arg(fn.id), ic(GlyphId::Physics));
        fnItem->setToolTip(0, QStringLiteral("%1 = %2").arg(fn.name, fn.expression));
    }
    makeNode(toolsRoot, QStringLiteral("Tables"), QStringLiteral("tools.tables"), ic(GlyphId::Spreadsheet));
    makeNode(toolsRoot, QStringLiteral("Views"), QStringLiteral("tools.views"), ic(GlyphId::CameraAxis));
    makeNode(toolsRoot, QStringLiteral("Design Manager"), QStringLiteral("tools.batch"), ic(GlyphId::BatchQueue));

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

    if (searchEdit_ && !searchEdit_->text().trimmed().isEmpty()) {
        applyFilterText(searchEdit_->text());
    }
    selectNodeByKey(keyToKeep.isEmpty() ? QStringLiteral("reports.diagnostics") : keyToKeep);
    rebuilding_ = false;
}

QString SimulationTreeWidget::selectedNodeKey() const {
    auto* cur = tree_->currentItem();
    return cur ? cur->data(0, kRoleNodeKey).toString() : QString();
}

QTreeWidgetItem* SimulationTreeWidget::findItemByKey(QTreeWidgetItem* root, const QString& key) const {
    if (!root) return nullptr;
    if (!root->isHidden() && root->data(0, kRoleNodeKey).toString() == key) return root;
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

    if (key == QStringLiteral("sim.root") || key == QStringLiteral("reports.diagnostics")) {
        menu.addAction(QStringLiteral("Check Simulation Setup"), this, &SimulationTreeWidget::validateSimulationRequested);
        menu.addAction(QStringLiteral("Initialize && Preview Grid (Voxel Check)"), this, &SimulationTreeWidget::previewGridRequested);
        menu.addSeparator();
        menu.addAction(QStringLiteral("Restart from Step 0..."), this, &SimulationTreeWidget::restartFromZeroRequested);
        menu.addAction(QStringLiteral("Clear Solution..."), this, &SimulationTreeWidget::clearSolutionRequested);
    } else if (key == QStringLiteral("solver.root") || key == QStringLiteral("solver.time")) {
        menu.addAction(QStringLiteral("Initialize && Preview Grid (Voxel Check)"), this, &SimulationTreeWidget::previewGridRequested);
        menu.addSeparator();
        menu.addAction(QStringLiteral("Restart from Step 0..."), this, &SimulationTreeWidget::restartFromZeroRequested);
        menu.addAction(QStringLiteral("Clear Solution..."), this, &SimulationTreeWidget::clearSolutionRequested);
    } else if (key == QStringLiteral("reports.root") || key.startsWith(QStringLiteral("report.item:"))) {
        auto* nr = menu.addMenu(QStringLiteral("New Report"));
        for (const QString& rk : {QStringLiteral("Surface Average"),
                                  QStringLiteral("Surface Integral"),
                                  QStringLiteral("Mass Flow Rate"),
                                  QStringLiteral("Volume Average"),
                                  QStringLiteral("Volume Min/Max"),
                                  QStringLiteral("Force Coefficients")}) {
            nr->addAction(rk, this, [this, rk]() { emit addReportRequested(rk); });
        }
        menu.addAction(QStringLiteral("Evaluate All Reports"), this, &SimulationTreeWidget::evaluateAllReportsRequested);
        if (key.startsWith(QStringLiteral("report.item:"))) {
            const QString rid = key.mid(12);
            menu.addSeparator();
            menu.addAction(QStringLiteral("Evaluate Now"), this, [this, rid]() { emit evaluateReportRequested(rid); });
            menu.addAction(QStringLiteral("Rename..."), this, &SimulationTreeWidget::promptRenameSelected);
            menu.addAction(QStringLiteral("Delete"), this, [this, rid]() { emit removeReportRequested(rid); });
        }
    } else if (key == QStringLiteral("tools.fieldfunctions") || key.startsWith(QStringLiteral("fieldfn.item:"))) {
        menu.addAction(QStringLiteral("New Custom Field Function..."), this, &SimulationTreeWidget::addFieldFunctionRequested);
        if (key.startsWith(QStringLiteral("fieldfn.item:"))) {
            const QString fid = key.mid(13);
            menu.addAction(QStringLiteral("Edit Expression..."), this, [this, fid]() { emit editFieldFunctionRequested(fid); });
            menu.addAction(QStringLiteral("Delete"), this, [this, fid]() { emit removeFieldFunctionRequested(fid); });
        }
    } else if (key == QStringLiteral("tools.batch")) {
        menu.addAction(QStringLiteral("Open Design Manager"), this, [this]() { emit openToolTabRequested(QStringLiteral("tools.batch")); });
    } else if (key == QStringLiteral("continua.root") || key == QStringLiteral("continua.models") || key == QStringLiteral("continua.physics_root")) {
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
            menu.addAction(QStringLiteral("Create 3D Refinement Box Around Part"), this, [this, idx]() { emit fitNestingBoxToGeometryRequested(idx); });
            menu.addAction(QStringLiteral("Rename..."), this, &SimulationTreeWidget::promptRenameSelected);
            menu.addAction(QStringLiteral("Delete"), this, [this, idx]() { emit removeGeometryRequested(idx); });
        }
    } else if (key == QStringLiteral("continua.nesting") || key.startsWith(QStringLiteral("nesting.box:"))) {
        menu.addAction(QStringLiteral("Add 3D Refinement Box"), this, &SimulationTreeWidget::addNestingBoxRequested);
        if (key.startsWith(QStringLiteral("nesting.box:"))) {
            const int idx = key.mid(12).toInt();
            menu.addSeparator();
            menu.addAction(QStringLiteral("Move Up (Coarser Level)"), this, [this, idx]() { emit moveNestingBoxRequested(idx, -1); });
            menu.addAction(QStringLiteral("Move Down (Finer Level)"), this, [this, idx]() { emit moveNestingBoxRequested(idx, +1); });
            menu.addAction(QStringLiteral("Rename..."), this, &SimulationTreeWidget::promptRenameSelected);
            menu.addAction(QStringLiteral("Delete Box"), this, [this, idx]() { emit removeNestingBoxRequested(idx); });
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
            menu.addAction(QStringLiteral("Delete"), this, [this, idx]() { emit removeProbeRequested(idx); });
        }
    } else if (key == QStringLiteral("scenes.root") || key.startsWith(QStringLiteral("scene.item:")) ||
               key.startsWith(QStringLiteral("scene.displayers:")) || key.startsWith(QStringLiteral("displayer.item:")) ||
               key.startsWith(QStringLiteral("scene.view:"))) {
        if (key == QStringLiteral("scenes.root")) {
            auto* ns = menu.addMenu(QStringLiteral("New Scene"));
            ns->addAction(QStringLiteral("Geometry"), this, [this]() { emit newSceneRequested(QStringLiteral("Geometry")); });
            ns->addAction(QStringLiteral("Scalar"), this, [this]() { emit newSceneRequested(QStringLiteral("Scalar")); });
            ns->addAction(QStringLiteral("Vector"), this, [this]() { emit newSceneRequested(QStringLiteral("Vector")); });
            ns->addAction(QStringLiteral("Empty"), this, [this]() { emit newSceneRequested(QStringLiteral("Empty")); });
            menu.addSeparator();
            menu.addAction(QStringLiteral("Export Flow Field..."), this, &SimulationTreeWidget::exportFlowFieldRequested);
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
            menu.addAction(QStringLiteral("Reset View"), this, [this, scId]() { emit resetSceneCameraRequested(scId); });
            menu.addAction(QStringLiteral("Save Image (PNG)..."), this, [this, scId]() { emit saveSceneImageRequested(scId); });
            menu.addAction(QStringLiteral("Export Flow Field..."), this, &SimulationTreeWidget::exportFlowFieldRequested);
            menu.addSeparator();
            menu.addAction(QStringLiteral("Delete"), this, [this, scId]() { emit deleteSceneRequested(scId); });
        } else if (key.startsWith(QStringLiteral("scene.displayers:"))) {
            const QString scId = key.mid(17);
            auto* nd = menu.addMenu(QStringLiteral("New Displayer"));
            for (const QString& dk : {QStringLiteral("Outline"), QStringLiteral("Geometry"), QStringLiteral("Scalar"),
                                      QStringLiteral("Vector"), QStringLiteral("Streamline"), QStringLiteral("Surface LIC"),
                                      QStringLiteral("Volume"), QStringLiteral("Particle")}) {
                nd->addAction(dk, this, [this, scId, dk]() { emit addDisplayerRequested(scId, dk); });
            }
        } else if (key.startsWith(QStringLiteral("scene.view:"))) {
            menu.addAction(QStringLiteral("Save Current View"), this, &SimulationTreeWidget::captureCameraPresetRequested);
        } else if (key.startsWith(QStringLiteral("displayer.item:"))) {
            const QString scId = item->data(0, kRoleSceneId).toString();
            const QString dId = item->data(0, kRoleDisplayerId).toString();
            const bool isVis = (item->checkState(0) == Qt::Checked);
            const bool hasLegend = item->data(0, kRoleDisplayerHasLegend).toBool();
            menu.addAction(isVis ? QStringLiteral("Hide") : QStringLiteral("Show"), this, [this, scId, dId, isVis]() {
                emit toggleDisplayerVisibilityRequested(scId, dId, !isVis);
            });
            menu.addAction(QStringLiteral("Select Parts..."), this, [this, scId, dId]() {
                emit selectDisplayerPartsRequested(scId, dId);
            });
            if (hasLegend) {
                menu.addAction(QStringLiteral("Edit Color Legend..."), this, [this, scId, dId]() {
                    emit editDisplayerLegendRequested(scId, dId);
                });
            }
            menu.addSeparator();
            menu.addAction(QStringLiteral("Duplicate"), this, [this, scId, dId]() {
                emit duplicateDisplayerRequested(scId, dId);
            });
            menu.addAction(QStringLiteral("Delete"), this, [this, scId, dId]() {
                emit removeDisplayerRequested(scId, dId);
            });
        }
    } else if (key == QStringLiteral("plots.root") || key == QStringLiteral("monitors.root") || key.startsWith(QStringLiteral("plot.item:"))) {
        if (key.startsWith(QStringLiteral("plot.item:"))) {
            const QString pid = key.mid(10);
            menu.addAction(QStringLiteral("Open"), this, [this, pid]() { emit openPlotRequested(pid); });
            menu.addSeparator();
        }
        auto* np = menu.addMenu(QStringLiteral("New Plot"));
        np->addAction(QStringLiteral("Monitor Plot"), this, [this]() { emit newPlotRequested(QStringLiteral("Monitor Plot")); });
        np->addAction(QStringLiteral("Aerodynamic Forces"), this, [this]() { emit newPlotRequested(QStringLiteral("Aerodynamic Forces")); });
        np->addAction(QStringLiteral("Energy && Mass"), this, [this]() { emit newPlotRequested(QStringLiteral("Energy & Mass")); });
        np->addAction(QStringLiteral("XY Plot (Line Profile)"), this, [this]() { emit newPlotRequested(QStringLiteral("XY Plot")); });
        np->addSeparator();
        np->addAction(QStringLiteral("Acoustic Signal p'(t)"), this, [this]() { emit newPlotRequested(QStringLiteral("Acoustic Signal")); });
        np->addAction(QStringLiteral("Acoustic Spectrum SPL (dB)"), this, [this]() { emit newPlotRequested(QStringLiteral("Acoustic Spectrum")); });
        np->addAction(QStringLiteral("Acoustic Directivity OASPL"), this, [this]() { emit newPlotRequested(QStringLiteral("Acoustic Directivity")); });
        if (key == QStringLiteral("monitors.root")) {
            auto* prSub = menu.addMenu(QStringLiteral("New Probe"));
            prSub->addAction(QStringLiteral("Point Probe"), this, [this]() { emit addProbeRequested(false); });
            prSub->addAction(QStringLiteral("Line Probe"), this, [this]() { emit addProbeRequested(true); });
        }
        if (key.startsWith(QStringLiteral("plot.item:"))) {
            const QString pid = key.mid(10);
            if (pid != QStringLiteral("plot_residuals") &&
                pid != QStringLiteral("plot_forces") &&
                pid != QStringLiteral("plot_energy") &&
                pid != QStringLiteral("plot_performance") &&
                pid != QStringLiteral("plot_probes")) {
                menu.addSeparator();
                menu.addAction(QStringLiteral("Delete"), this, [this, pid]() { emit deletePlotRequested(pid); });
            }
        }
    } else if (key == QStringLiteral("solver.acoustics") || key == QStringLiteral("acoustics.near_field") ||
               key == QStringLiteral("acoustics.fwh") || key.startsWith(QStringLiteral("acoustics.mic:")) ||
               key.startsWith(QStringLiteral("acoustics.observer:"))) {
        auto* micMenu = menu.addMenu(QStringLiteral("Add Near-Field Microphone"));
        micMenu->addAction(QStringLiteral("Point Microphone"), this, [this]() { emit addAcousticMicrophoneRequested(QStringLiteral("Point")); });
        micMenu->addAction(QStringLiteral("Linear Mic Array"), this, [this]() { emit addAcousticMicrophoneRequested(QStringLiteral("Line")); });
        micMenu->addAction(QStringLiteral("Circular / Polar Mic Array"), this, [this]() { emit addAcousticMicrophoneRequested(QStringLiteral("Circle")); });
        auto* obsMenu = menu.addMenu(QStringLiteral("Add Far-Field FWH Observer"));
        obsMenu->addAction(QStringLiteral("Point Observer"), this, [this]() { emit addAcousticObserverRequested(QStringLiteral("Point")); });
        obsMenu->addAction(QStringLiteral("Linear Observer Array"), this, [this]() { emit addAcousticObserverRequested(QStringLiteral("Line")); });
        obsMenu->addAction(QStringLiteral("Circular Directivity Ring"), this, [this]() { emit addAcousticObserverRequested(QStringLiteral("Circle")); });
        menu.addSeparator();
        auto* plotMenu = menu.addMenu(QStringLiteral("New Acoustic Plot"));
        plotMenu->addAction(QStringLiteral("Acoustic Signal p'(t)"), this, [this]() { emit newPlotRequested(QStringLiteral("Acoustic Signal")); });
        plotMenu->addAction(QStringLiteral("Acoustic Spectrum SPL (dB)"), this, [this]() { emit newPlotRequested(QStringLiteral("Acoustic Spectrum")); });
        plotMenu->addAction(QStringLiteral("Acoustic Directivity OASPL"), this, [this]() { emit newPlotRequested(QStringLiteral("Acoustic Directivity")); });
        if (key.startsWith(QStringLiteral("acoustics.mic:"))) {
            menu.addSeparator();
            const int idx = key.mid(14).toInt();
            menu.addAction(QStringLiteral("Delete Microphone"), this, [this, idx]() { emit removeAcousticMicrophoneRequested(idx); });
        } else if (key.startsWith(QStringLiteral("acoustics.observer:"))) {
            menu.addSeparator();
            const int idx = key.mid(19).toInt();
            menu.addAction(QStringLiteral("Delete Observer"), this, [this, idx]() { emit removeAcousticObserverRequested(idx); });
        }
    } else if (key == QStringLiteral("tools.colormaps")) {
        menu.addAction(QStringLiteral("Edit Color Maps..."), this, &SimulationTreeWidget::editColorMapsRequested);
        menu.addAction(QStringLiteral("Import Color Maps..."), this, &SimulationTreeWidget::importColorMapRequested);
    } else if (key == QStringLiteral("tools.tables")) {
        menu.addAction(QStringLiteral("Open Data Tables"), this, [this]() { emit openToolTabRequested(QStringLiteral("tools.tables")); });
    } else if (key == QStringLiteral("tools.views")) {
        menu.addAction(QStringLiteral("Save Current View"), this, &SimulationTreeWidget::captureCameraPresetRequested);
    }

    if (!menu.isEmpty()) {
        menu.exec(tree_->viewport()->mapToGlobal(pos));
    }
}

} // namespace coollbm::gui
