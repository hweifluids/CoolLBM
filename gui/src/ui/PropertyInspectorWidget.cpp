#include "PropertyInspectorWidget.hpp"

#include "ui/Dialogs.hpp"
#include "viz/ColorMapCatalog.hpp"

#include <QCheckBox>
#include <QColorDialog>
#include <QComboBox>
#include <QDoubleSpinBox>
#include <QEvent>
#include <QFileDialog>
#include <QFocusEvent>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QLineEdit>
#include <QPainter>
#include <QPushButton>
#include <QRegularExpression>
#include <QSpinBox>
#include <QStyleOptionComboBox>
#include <QStylePainter>
#include <QUuid>
#include <QVBoxLayout>

#include <algorithm>
#include <cmath>

namespace coollbm::gui {

namespace {

// Prevents accidental value changes when scrolling the property sheet with the mouse wheel.
class NoWheelGuard final : public QObject {
public:
    explicit NoWheelGuard(QObject* parent = nullptr) : QObject(parent) {}

protected:
    bool eventFilter(QObject* watched, QEvent* event) override {
        if (event->type() == QEvent::Wheel) {
            if (auto* w = qobject_cast<QWidget*>(watched); w && !w->hasFocus()) {
                event->ignore();
                return true;
            }
        }
        return QObject::eventFilter(watched, event);
    }
};

// Crisp STAR-CCM+ / StreamCenter+ section band inside the 2-column property grid.
class PropertySectionBanner final : public QWidget {
public:
    explicit PropertySectionBanner(const QString& title, QWidget* parent = nullptr)
        : QWidget(parent), title_(title) {
        setMinimumHeight(23);
    }

protected:
    void paintEvent(QPaintEvent*) override {
        QPainter p(this);
        const QPalette pal = palette();
        const QColor base = pal.color(QPalette::Base);
        const QColor hi = pal.color(QPalette::Highlight);
        const bool dark = base.lightnessF() < 0.45;
        QColor bg = QColor::fromRgbF(
            base.redF() * (dark ? 0.86 : 0.94) + hi.redF() * (dark ? 0.14 : 0.06),
            base.greenF() * (dark ? 0.86 : 0.94) + hi.greenF() * (dark ? 0.14 : 0.06),
            base.blueF() * (dark ? 0.86 : 0.94) + hi.blueF() * (dark ? 0.14 : 0.06));
        p.fillRect(rect(), bg);
        // Subtle 2px vertical accent mark on the left edge
        p.fillRect(QRect(0, 3, 2, height() - 6), hi);
        QFont f = font();
        f.setBold(true);
        if (f.pixelSize() > 1) f.setPixelSize(qMax(10, f.pixelSize() - 1));
        else f.setPointSizeF(qMax(8.5, f.pointSizeF() - 0.5));
        p.setFont(f);
        p.setPen(pal.color(QPalette::Text));
        p.drawText(rect().adjusted(8, 0, -6, 0), Qt::AlignVCenter | Qt::AlignLeft, title_);
    }

private:
    QString title_;
};

// Scientific-notation-capable precision numeric editor (like StreamCenter+'s PrecisionNumericLineEdit).
class PrecisionNumberEdit final : public QLineEdit {
public:
    PrecisionNumberEdit(double initialValue, double lo, double hi, int sigDigits, QWidget* parent = nullptr)
        : QLineEdit(parent), lo_(lo), hi_(hi), sigDigits_(qBound(3, sigDigits, 12)) {
        setValue(initialValue);
        connect(this, &QLineEdit::textChanged, this, [this](const QString& t) {
            double v = 0.0;
            const bool ok = parse(t, v);
            setInvalidState(!ok);
            setToolTip(t);
        });
    }

    void setValue(double v) {
        lastValid_ = std::clamp(v, lo_, hi_);
        setText(formatValue(lastValid_));
        setToolTip(text());
        setInvalidState(false);
    }

    double value() const { return lastValid_; }

    bool commitIfValid(double& outVal) {
        double parsed = 0.0;
        if (parse(text(), parsed)) {
            const bool changed = std::abs(parsed - lastValid_) > 1e-15 * std::max(1.0, std::abs(lastValid_));
            lastValid_ = parsed;
            setText(formatValue(lastValid_));
            setInvalidState(false);
            outVal = lastValid_;
            return changed;
        }
        setText(formatValue(lastValid_));
        setInvalidState(false);
        return false;
    }

protected:
    void focusInEvent(QFocusEvent* e) override {
        QLineEdit::focusInEvent(e);
        selectAll();
    }

private:
    bool parse(const QString& raw, double& out) const {
        bool ok = false;
        const double v = raw.trimmed().toDouble(&ok);
        if (!ok || !std::isfinite(v)) return false;
        if (v < lo_ || v > hi_) return false;
        out = v;
        return true;
    }

    QString formatValue(double v) const {
        if (std::abs(v) < 1.0e-15) return QStringLiteral("0");
        const double av = std::abs(v);
        if (av < 1.0e-3 || av >= 1.0e5) {
            QString s = QString::number(v, 'e', qBound(2, sigDigits_ - 1, 6));
            const int eIdx = s.indexOf('e');
            if (eIdx > 0) {
                QString mant = s.left(eIdx);
                QString exp = s.mid(eIdx + 1);
                if (mant.contains('.')) {
                    while (mant.endsWith('0')) mant.chop(1);
                    if (mant.endsWith('.')) mant.chop(1);
                }
                const int expVal = exp.toInt();
                return mant + QStringLiteral("e") + QString::number(expVal);
            }
            return s;
        }
        return QString::number(v, 'g', sigDigits_);
    }

    void setInvalidState(bool invalid) {
        if (property("invalidInput").toBool() == invalid) return;
        setProperty("invalidInput", invalid);
        style()->unpolish(this);
        style()->polish(this);
    }

    double lo_ = -1e12;
    double hi_ = 1e12;
    int sigDigits_ = 6;
    double lastValid_ = 0.0;
};

// StreamCenter+-style ColorMapComboBox that paints the live gradient bar in its closed state too.
class ColorMapComboBox final : public QComboBox {
public:
    explicit ColorMapComboBox(QWidget* parent = nullptr) : QComboBox(parent) {
        setItemDelegate(new ColorMapItemDelegate(this));
    }

protected:
    void paintEvent(QPaintEvent*) override {
        QStylePainter painter(this);
        QStyleOptionComboBox opt;
        initStyleOption(&opt);
        opt.currentText.clear();
        opt.currentIcon = QIcon();
        painter.drawComplexControl(QStyle::CC_ComboBox, opt);

        const QRect field = style()->subControlRect(QStyle::CC_ComboBox, &opt, QStyle::SC_ComboBoxEditField, this);
        const int barW = qMin(42, qMax(24, field.width() / 3));
        const int barH = qMin(10, qMax(6, field.height() - 8));
        const QRect barRect(field.right() - barW - 2, field.center().y() - barH / 2, barW, barH);
        const QRect textRect = field.adjusted(2, 0, -(barW + 8), 0);

        const QString name = currentText();
        painter.setPen(palette().color(isEnabled() ? QPalette::Active : QPalette::Disabled, QPalette::Text));
        painter.drawText(textRect, Qt::AlignVCenter | Qt::AlignLeft,
                         fontMetrics().elidedText(name, Qt::ElideRight, textRect.width()));

        const QPixmap swatch = ColorMapCatalog::instance().previewPixmap(name, barW, barH);
        painter.drawPixmap(barRect.topLeft(), swatch);
    }
};

// StreamCenter+-style 13px circular color swatch icon with subtle rim.
QIcon makeCircularColorIcon(const QColor& c) {
    QPixmap pm(26, 26);
    pm.fill(Qt::transparent);
    QPainter p(&pm);
    p.setRenderHint(QPainter::Antialiasing, true);
    p.setPen(QPen(QColor(0, 0, 0, 92), 1.8));
    p.setBrush(c.isValid() ? c : QColor(Qt::white));
    p.drawEllipse(QRectF(2.0, 2.0, 22.0, 22.0));
    pm.setDevicePixelRatio(2.0);
    return QIcon(pm);
}

bool parseVec3Text(const QString& raw, std::array<double, 3>& out) {
    QString cleaned = raw;
    cleaned.remove('[').remove(']').remove('(').remove(')');
    const QStringList parts = cleaned.split(QRegularExpression(QStringLiteral("[,;\\s]+")), Qt::SkipEmptyParts);
    if (parts.size() != 3) return false;
    bool ok0 = false, ok1 = false, ok2 = false;
    const double x = parts[0].toDouble(&ok0);
    const double y = parts[1].toDouble(&ok1);
    const double z = parts[2].toDouble(&ok2);
    if (!ok0 || !ok1 || !ok2 || !std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) return false;
    out = {x, y, z};
    return true;
}

QString formatVec3(const std::array<double, 3>& v, int decimals) {
    return QStringLiteral("[%1, %2, %3]")
        .arg(v[0], 0, 'g', decimals)
        .arg(v[1], 0, 'g', decimals)
        .arg(v[2], 0, 'g', decimals);
}

bool parseUint3Text(const QString& raw, int lo, int hi, std::array<std::uint32_t, 3>& out) {
    QString cleaned = raw;
    cleaned.remove('[').remove(']').remove('(').remove(')');
    const QStringList parts = cleaned.split(QRegularExpression(QStringLiteral("[,;\\s]+")), Qt::SkipEmptyParts);
    if (parts.size() != 3) return false;
    bool ok0 = false, ok1 = false, ok2 = false;
    const int x = parts[0].toInt(&ok0);
    const int y = parts[1].toInt(&ok1);
    const int z = parts[2].toInt(&ok2);
    if (!ok0 || !ok1 || !ok2) return false;
    out = {static_cast<std::uint32_t>(std::clamp(x, lo, hi)),
           static_cast<std::uint32_t>(std::clamp(y, lo, hi)),
           static_cast<std::uint32_t>(std::clamp(z, lo, hi))};
    return true;
}

} // namespace

PropertyInspectorWidget::PropertyInspectorWidget(QWidget* parent)
    : QWidget(parent) {
    auto* root = new QVBoxLayout(this);
    root->setContentsMargins(0, 0, 0, 0);
    root->setSpacing(0);

    auto* hdr = new QWidget(this);
    hdr->setObjectName(QStringLiteral("panel_header"));
    auto* hl = new QHBoxLayout(hdr);
    hl->setContentsMargins(6, 0, 6, 0);
    titleLabel_ = new QLabel(QStringLiteral("Properties"), hdr);
    titleLabel_->setObjectName(QStringLiteral("panel_title"));
    hl->addWidget(titleLabel_, 1);
    root->addWidget(hdr);

    grid_ = new QTableWidget(0, 2, this);
    grid_->setObjectName(QStringLiteral("property_grid"));
    grid_->setHorizontalHeaderLabels({QStringLiteral("Property"), QStringLiteral("Value")});
    grid_->verticalHeader()->setVisible(false);
    grid_->verticalHeader()->setDefaultSectionSize(24);
    grid_->horizontalHeader()->setDefaultAlignment(Qt::AlignLeft | Qt::AlignVCenter);
    grid_->horizontalHeader()->setStretchLastSection(true);
    grid_->horizontalHeader()->setSectionResizeMode(0, QHeaderView::Interactive);
    grid_->horizontalHeader()->setFixedHeight(23);
    grid_->setColumnWidth(0, 152);
    grid_->setAlternatingRowColors(true);
    grid_->setSelectionMode(QAbstractItemView::NoSelection);
    grid_->setVerticalScrollMode(QAbstractItemView::ScrollPerPixel);
    grid_->setHorizontalScrollMode(QAbstractItemView::ScrollPerPixel);
    grid_->setTextElideMode(Qt::ElideRight);
    grid_->setShowGrid(true);
    root->addWidget(grid_, 1);
}

void PropertyInspectorWidget::setContextData(const QVector<LoadedFieldInfo>& fields,
                                             const QVector<DiscoveredPlugin>& plugins) {
    availableFields_ = fields;
    discoveredPlugins_ = plugins;
}

void PropertyInspectorWidget::resetGrid(const QString& title) {
    titleLabel_->setText(title + QStringLiteral(" - Properties"));
    grid_->clearContents();
    grid_->setRowCount(0);
}

int PropertyInspectorWidget::appendRow(const QString& label, QWidget* editor) {
    const int row = grid_->rowCount();
    grid_->insertRow(row);
    grid_->setRowHeight(row, 24);
    auto* item = new QTableWidgetItem(label);
    item->setFlags(Qt::ItemIsEnabled);
    item->setToolTip(label);
    grid_->setItem(row, 0, item);
    if (editor) {
        grid_->setCellWidget(row, 1, editor);
    }
    return row;
}

void PropertyInspectorWidget::addSection(const QString& sectionTitle) {
    const int row = grid_->rowCount();
    grid_->insertRow(row);
    grid_->setRowHeight(row, 23);
    grid_->setSpan(row, 0, 1, 2);
    grid_->setCellWidget(row, 0, new PropertySectionBanner(sectionTitle, grid_));
}

void PropertyInspectorWidget::addReadOnly(const QString& label, const QString& value, const QColor& textColor) {
    const int row = appendRow(label, nullptr);
    auto* valItem = new QTableWidgetItem(value);
    valItem->setFlags(Qt::ItemIsEnabled | Qt::ItemIsSelectable);
    valItem->setToolTip(value);
    if (textColor.isValid()) valItem->setForeground(QBrush(textColor));
    grid_->setItem(row, 1, valItem);
}

void PropertyInspectorWidget::addText(const QString& label, const QString& value, std::function<void(const QString&)> onChanged) {
    auto* edit = new QLineEdit(value);
    edit->setToolTip(value);
    connect(edit, &QLineEdit::textChanged, edit, [edit](const QString& t) { edit->setToolTip(t); });
    connect(edit, &QLineEdit::editingFinished, this, [edit, value, onChanged]() {
        if (edit->text() != value) onChanged(edit->text());
    });
    appendRow(label, edit);
}

void PropertyInspectorWidget::addBool(const QString& label, bool value, std::function<void(bool)> onChanged) {
    auto* host = new QWidget();
    auto* h = new QHBoxLayout(host);
    h->setContentsMargins(6, 0, 4, 0);
    h->setSpacing(6);
    auto* chk = new QCheckBox(value ? QStringLiteral("Enabled") : QStringLiteral("Disabled"), host);
    chk->setChecked(value);
    chk->setCursor(Qt::PointingHandCursor);
    h->addWidget(chk);
    h->addStretch(1);
    connect(chk, &QCheckBox::toggled, this, [chk, onChanged](bool on) {
        chk->setText(on ? QStringLiteral("Enabled") : QStringLiteral("Disabled"));
        onChanged(on);
    });
    appendRow(label, host);
}

void PropertyInspectorWidget::addCombo(const QString& label, const QStringList& items, int currentIndex, std::function<void(int)> onChanged) {
    auto* cb = new QComboBox();
    cb->setFocusPolicy(Qt::StrongFocus);
    cb->installEventFilter(new NoWheelGuard(cb));
    cb->addItems(items);
    if (currentIndex >= 0 && currentIndex < items.size()) cb->setCurrentIndex(currentIndex);
    cb->setToolTip(cb->currentText());
    connect(cb, &QComboBox::currentTextChanged, cb, [cb](const QString& t) { cb->setToolTip(t); });
    connect(cb, &QComboBox::currentIndexChanged, this, [onChanged](int idx) { onChanged(idx); });
    appendRow(label, cb);
}

void PropertyInspectorWidget::addEditableCombo(const QString& label, const QStringList& items, const QString& currentText, std::function<void(const QString&)> onChanged) {
    auto* cb = new QComboBox();
    cb->setEditable(true);
    cb->setFocusPolicy(Qt::StrongFocus);
    cb->installEventFilter(new NoWheelGuard(cb));
    cb->addItems(items);
    cb->setCurrentText(currentText);
    cb->setToolTip(currentText);
    connect(cb, &QComboBox::currentTextChanged, this, [cb, onChanged](const QString& t) {
        cb->setToolTip(t);
        onChanged(t.trimmed());
    });
    appendRow(label, cb);
}

void PropertyInspectorWidget::addDouble(const QString& label, double value, double lo, double hi, int decimals, double step, const QString& suffix, std::function<void(double)> onChanged) {
    Q_UNUSED(step);
    auto* edit = new PrecisionNumberEdit(value, lo, hi, qMax(5, decimals));
    connect(edit, &QLineEdit::editingFinished, this, [edit, onChanged]() {
        double v = 0.0;
        if (edit->commitIfValid(v)) onChanged(v);
    });
    if (suffix.isEmpty()) {
        appendRow(label, edit);
        return;
    }
    auto* host = new QWidget();
    auto* h = new QHBoxLayout(host);
    h->setContentsMargins(0, 0, 5, 0);
    h->setSpacing(4);
    edit->setParent(host);
    auto* unitLbl = new QLabel(suffix, host);
    unitLbl->setObjectName(QStringLiteral("mutedLabel"));
    unitLbl->setAlignment(Qt::AlignRight | Qt::AlignVCenter);
    h->addWidget(edit, 1);
    h->addWidget(unitLbl, 0);
    appendRow(label, host);
}

void PropertyInspectorWidget::addInt(const QString& label, int value, int lo, int hi, const QString& suffix, std::function<void(int)> onChanged) {
    auto* sp = new QSpinBox();
    sp->setFocusPolicy(Qt::StrongFocus);
    sp->installEventFilter(new NoWheelGuard(sp));
    sp->setRange(lo, hi);
    if (!suffix.isEmpty()) sp->setSuffix(QStringLiteral(" ") + suffix);
    sp->setValue(value);
    connect(sp, &QSpinBox::editingFinished, this, [sp, value, onChanged]() {
        if (sp->value() != value) onChanged(sp->value());
    });
    appendRow(label, sp);
}

void PropertyInspectorWidget::addOptionalDouble(const QString& label,
                                                const std::optional<double>& optVal,
                                                double defaultVal,
                                                double lo,
                                                double hi,
                                                int decimals,
                                                const QString& suffix,
                                                std::function<void(std::optional<double>)> onChanged) {
    auto* host = new QWidget();
    auto* h = new QHBoxLayout(host);
    h->setContentsMargins(6, 0, 5, 0);
    h->setSpacing(5);
    auto* chk = new QCheckBox(host);
    chk->setChecked(optVal.has_value());
    chk->setCursor(Qt::PointingHandCursor);
    auto* edit = new PrecisionNumberEdit(optVal.value_or(defaultVal), lo, hi, qMax(5, decimals), host);
    edit->setEnabled(optVal.has_value());
    h->addWidget(chk, 0);
    h->addWidget(edit, 1);
    if (!suffix.isEmpty()) {
        auto* unitLbl = new QLabel(suffix, host);
        unitLbl->setObjectName(QStringLiteral("mutedLabel"));
        h->addWidget(unitLbl, 0);
    }
    connect(chk, &QCheckBox::toggled, this, [edit, onChanged](bool on) {
        edit->setEnabled(on);
        if (on) onChanged(edit->value());
        else onChanged(std::nullopt);
    });
    connect(edit, &QLineEdit::editingFinished, this, [chk, edit, onChanged]() {
        double v = 0.0;
        if (chk->isChecked() && edit->commitIfValid(v)) onChanged(v);
    });
    appendRow(label, host);
}

void PropertyInspectorWidget::addVec3(const QString& label, const std::array<double, 3>& value, int decimals, std::function<void(std::array<double, 3>)> onChanged) {
    auto* edit = new QLineEdit(formatVec3(value, decimals));
    edit->setToolTip(QStringLiteral("3D Vector [x, y, z]"));
    connect(edit, &QLineEdit::textChanged, edit, [edit](const QString& t) {
        std::array<double, 3> tmp{};
        const bool bad = !parseVec3Text(t, tmp);
        if (edit->property("invalidInput").toBool() != bad) {
            edit->setProperty("invalidInput", bad);
            edit->style()->unpolish(edit);
            edit->style()->polish(edit);
        }
        edit->setToolTip(t);
    });
    connect(edit, &QLineEdit::editingFinished, this, [edit, value, decimals, onChanged]() {
        std::array<double, 3> parsed{};
        if (parseVec3Text(edit->text(), parsed)) {
            edit->setText(formatVec3(parsed, decimals));
            if (parsed != value) onChanged(parsed);
        } else {
            edit->setText(formatVec3(value, decimals));
        }
    });
    appendRow(label, edit);
}

void PropertyInspectorWidget::addUint3(const QString& label, const std::array<std::uint32_t, 3>& value, int lo, int hi, std::function<void(std::array<std::uint32_t, 3>)> onChanged) {
    const QString init = QStringLiteral("[%1, %2, %3]").arg(value[0]).arg(value[1]).arg(value[2]);
    auto* edit = new QLineEdit(init);
    edit->setToolTip(init);
    connect(edit, &QLineEdit::textChanged, edit, [edit, lo, hi](const QString& t) {
        std::array<std::uint32_t, 3> tmp{};
        const bool bad = !parseUint3Text(t, lo, hi, tmp);
        if (edit->property("invalidInput").toBool() != bad) {
            edit->setProperty("invalidInput", bad);
            edit->style()->unpolish(edit);
            edit->style()->polish(edit);
        }
    });
    connect(edit, &QLineEdit::editingFinished, this, [edit, value, lo, hi, init, onChanged]() {
        std::array<std::uint32_t, 3> parsed{};
        if (parseUint3Text(edit->text(), lo, hi, parsed)) {
            edit->setText(QStringLiteral("[%1, %2, %3]").arg(parsed[0]).arg(parsed[1]).arg(parsed[2]));
            if (parsed != value) onChanged(parsed);
        } else {
            edit->setText(init);
        }
    });
    appendRow(label, edit);
}

void PropertyInspectorWidget::addFile(const QString& label, const QString& path, const QString& filter, std::function<void(const QString&)> onChanged) {
    auto* host = new QWidget();
    auto* h = new QHBoxLayout(host);
    h->setContentsMargins(0, 1, 3, 1);
    h->setSpacing(3);
    auto* edit = new QLineEdit(path, host);
    edit->setToolTip(path);
    auto* btn = new QPushButton(QStringLiteral("..."), host);
    btn->setObjectName(QStringLiteral("property_action_btn"));
    btn->setFixedSize(24, 19);
    btn->setCursor(Qt::PointingHandCursor);
    h->addWidget(edit, 1);
    h->addWidget(btn);
    connect(edit, &QLineEdit::editingFinished, this, [edit, path, onChanged]() {
        if (edit->text().trimmed() != path) onChanged(edit->text().trimmed());
    });
    connect(btn, &QPushButton::clicked, this, [this, edit, filter, onChanged]() {
        const QString p = QFileDialog::getOpenFileName(this, QStringLiteral("Select File"), edit->text(), filter);
        if (!p.isEmpty()) {
            edit->setText(p);
            onChanged(p);
        }
    });
    appendRow(label, host);
}

void PropertyInspectorWidget::addColor(const QString& label, const QColor& color, std::function<void(const QColor&)> onChanged) {
    auto* btn = new QPushButton(color.name(QColor::HexRgb));
    btn->setObjectName(QStringLiteral("property_color_btn"));
    btn->setIcon(makeCircularColorIcon(color));
    btn->setIconSize(QSize(13, 13));
    btn->setCursor(Qt::PointingHandCursor);
    btn->setToolTip(QStringLiteral("Click to select color (%1)").arg(color.name(QColor::HexRgb)));
    connect(btn, &QPushButton::clicked, this, [this, color, onChanged]() {
        const QColor chosen = QColorDialog::getColor(color, this, QStringLiteral("Select Color"));
        if (chosen.isValid()) onChanged(chosen);
    });
    appendRow(label, btn);
}

void PropertyInspectorWidget::addColorMap(const QString& label, const QString& currentMap, std::function<void(const QString&)> onChanged) {
    auto* cb = new ColorMapComboBox();
    cb->setFocusPolicy(Qt::StrongFocus);
    cb->installEventFilter(new NoWheelGuard(cb));
    cb->addItems(ColorMapCatalog::instance().names());
    cb->setCurrentText(currentMap);
    cb->setToolTip(currentMap);
    connect(cb, &QComboBox::currentTextChanged, this, [cb, onChanged](const QString& cm) {
        cb->setToolTip(cm);
        onChanged(cm);
    });
    appendRow(label, cb);
}

void PropertyInspectorWidget::addAction(const QString& label, const QString& buttonText, std::function<void()> onClick) {
    auto* host = new QWidget();
    auto* h = new QHBoxLayout(host);
    h->setContentsMargins(4, 2, 4, 2);
    h->setSpacing(0);
    QString safeText = buttonText;
    safeText.replace(QStringLiteral("&"), QStringLiteral("&&"));
    auto* btn = new QPushButton(safeText, host);
    btn->setObjectName(QStringLiteral("property_action_btn"));
    btn->setCursor(Qt::PointingHandCursor);
    h->addWidget(btn, 1);
    connect(btn, &QPushButton::clicked, this, [onClick]() { onClick(); });
    appendRow(label, host);
}

QStringList PropertyInspectorWidget::allFieldFunctionNames() const {
    QStringList out;
    for (const auto& f : availableFields_) out << f.name;
    for (const QString& builtin : {QStringLiteral("velocity"),
                                   QStringLiteral("Vorticity"),
                                   QStringLiteral("Q-Criterion"),
                                   QStringLiteral("Divergence"),
                                   QStringLiteral("rho"),
                                   QStringLiteral("temperature")}) {
        if (!out.contains(builtin, Qt::CaseInsensitive)) out << builtin;
    }
    return out;
}

QString PropertyInspectorWidget::formatPartRefsSummary(const QStringList& refs) const {
    if (refs.isEmpty()) return QStringLiteral("(None)");
    QStringList labels;
    for (const QString& r : refs) {
        if (r == QStringLiteral("domain_surface")) labels << QStringLiteral("Domain Surface");
        else if (r == QStringLiteral("domain_outline")) labels << QStringLiteral("Domain Outline");
        else if (r == QStringLiteral("boundaries")) labels << QStringLiteral("Boundaries");
        else if (r == QStringLiteral("geometries")) labels << QStringLiteral("Geometries");
        else if (r == QStringLiteral("nesting")) labels << QStringLiteral("Nesting");
        else if (r == QStringLiteral("probes")) labels << QStringLiteral("Probes");
        else if (r == QStringLiteral("particles")) labels << QStringLiteral("Particles");
        else if (r.startsWith(QStringLiteral("derived:"))) {
            const auto* dp = model_.findDerivedPart(r.mid(8));
            labels << (dp ? dp->name : r);
        } else {
            labels << r;
        }
    }
    return labels.join(QStringLiteral(", "));
}

void PropertyInspectorWidget::inspectNode(const QString& nodeKey, const SimulationModel& model) {
    currentNodeKey_ = nodeKey;
    model_ = model;

    auto commit = [this](const SimulationModel& next, const QString& desc, bool rebuildScenes = true) {
        model_ = next;
        emit modelEdited(next, desc, rebuildScenes);
    };

    const bool si = (model_.deck.unit_mode == coollbm::generic::UnitMode::SI);
    const QString lenUnit = si ? QStringLiteral("m") : QStringLiteral("lu");
    const QString velUnit = si ? QStringLiteral("m/s") : QStringLiteral("lu/ts");
    const QString timeUnit = si ? QStringLiteral("s") : QStringLiteral("ts");

    if (nodeKey == QStringLiteral("sim.root") || nodeKey == QStringLiteral("reports.diagnostics") ||
        nodeKey == QStringLiteral("reports.root") || nodeKey.isEmpty()) {
        resetGrid(QStringLiteral("Simulation Diagnostics"));
        addSection(QStringLiteral("Case"));
        addText(QStringLiteral("Case Name"), QString::fromStdString(model_.deck.case_name), [this, commit](const QString& v) {
            SimulationModel next = model_;
            next.deck.case_name = v.trimmed().toStdString();
            commit(next, QStringLiteral("Rename Case"), false);
        });
        addText(QStringLiteral("Notes"), model_.notes, [this, commit](const QString& v) {
            SimulationModel next = model_;
            next.notes = v;
            commit(next, QStringLiteral("Edit Notes"), false);
        });

        const SimulationDiagnostics d = model_.computeDiagnostics();
        addSection(QStringLiteral("Resolved Grid & Stability"));
        addReadOnly(QStringLiteral("Validation"),
                    d.valid ? QStringLiteral("Valid") : d.errorMessage,
                    d.valid ? QColor("#1f8b4c") : QColor("#c43d3d"));
        addReadOnly(QStringLiteral("Base Grid (Nx, Ny, Nz)"), QStringLiteral("%1 x %2 x %3").arg(d.grid[0]).arg(d.grid[1]).arg(d.grid[2]));
        addReadOnly(QStringLiteral("Base Cells"), QString::number(static_cast<qulonglong>(d.baseCells)));
        addReadOnly(QStringLiteral("Total Nested Cells"), QString::number(static_cast<qulonglong>(d.totalNestedCells)));
        addReadOnly(QStringLiteral("Cell Size dx"), QStringLiteral("%1 %2").arg(d.dx, 0, 'g', 6).arg(lenUnit));
        addReadOnly(QStringLiteral("Time Step dt"), QStringLiteral("%1 %2").arg(d.dt, 0, 'g', 6).arg(timeUnit));
        addReadOnly(QStringLiteral("Total Steps"), QString::number(static_cast<qulonglong>(d.steps)));
        addReadOnly(QStringLiteral("Relaxation Time tau"), QString::number(d.tau, 'f', 5));
        addReadOnly(QStringLiteral("Lattice Mach Number"), QString::number(d.mach, 'f', 4));
        addReadOnly(QStringLiteral("Reynolds Number"), QString::number(d.reynolds, 'g', 5));
        addReadOnly(QStringLiteral("Est. VRAM / GPU"), QStringLiteral("%1 MiB (%2 GPU rank(s))").arg(d.estimatedVramMiBPerGpu, 0, 'f', 1).arg(d.totalGpus));
        if (!d.warnings.isEmpty()) {
            addSection(QStringLiteral("Warnings"));
            for (int i = 0; i < d.warnings.size(); ++i) {
                addReadOnly(QStringLiteral("Warning %1").arg(i + 1), d.warnings[i], QColor("#b86b00"));
            }
        }
        return;
    }

    if (nodeKey == QStringLiteral("continua.models") || nodeKey == QStringLiteral("continua.physics_root")) {
        resetGrid(QStringLiteral("Physics 1 - Models"));
        addSection(QStringLiteral("Model Selection"));
        addAction(QStringLiteral("Physics Models"), QStringLiteral("Select Models..."), [this]() { emit selectModelsRequested(); });
        addSection(QStringLiteral("Active Models"));
        addReadOnly(QStringLiteral("Space"), QStringLiteral("Three Dimensional"));
        addReadOnly(QStringLiteral("Time"), QStringLiteral("Explicit Unsteady LBM"));
        addReadOnly(QStringLiteral("Momentum Lattice"), model_.deck.velocity_set == Momentum_Lattice::Q27 ? QStringLiteral("D3Q27") : QStringLiteral("D3Q19"));
        addReadOnly(QStringLiteral("Collision Operator"),
                    model_.deck.collision == Collision_Operator::TRT ? QStringLiteral("TRT")
                    : (model_.deck.collision == Collision_Operator::MRT ? QStringLiteral("MRT") : QStringLiteral("SRT")));
        addReadOnly(QStringLiteral("DDF Storage"), model_.deck.ddf_storage == DDF_Storage::FP32 ? QStringLiteral("FP32") : (model_.deck.ddf_storage == DDF_Storage::FP16S ? QStringLiteral("FP16S") : QStringLiteral("FP16C")));
        addReadOnly(QStringLiteral("Unit System"), si ? QStringLiteral("Physical (SI)") : QStringLiteral("Lattice"));
        addReadOnly(QStringLiteral("Viscous Regime"), model_.deck.sgs.enabled ? QStringLiteral("Smagorinsky-Lilly LES") : QStringLiteral("Laminar"));
        addReadOnly(QStringLiteral("Wall Treatment"), model_.deck.wall_model.enabled ? QStringLiteral("Equilibrium Wall Model") : QStringLiteral("No-Slip"));
        addReadOnly(QStringLiteral("Immersed Boundary"), model_.deck.surface_ibm.enabled ? QStringLiteral("SurfaceIBM") : QStringLiteral("Voxelized"));
        addReadOnly(QStringLiteral("Thermal Energy"), model_.deck.thermal_enabled ? (model_.deck.thermal_lattice == Temperature_Lattice::Q19 ? QStringLiteral("D3Q19") : QStringLiteral("D3Q7")) : QStringLiteral("Disabled"));
        addReadOnly(QStringLiteral("Lagrangian Particles"), model_.deck.particles.enabled ? QStringLiteral("Enabled") : QStringLiteral("Disabled"));
        return;
    }

    if (nodeKey == QStringLiteral("continua.units")) {
        resetGrid(QStringLiteral("Reference Values & Units"));
        addSection(QStringLiteral("Unit System & Reference Scales"));
        addCombo(QStringLiteral("Unit Mode"), {QStringLiteral("si"), QStringLiteral("lattice")}, si ? 0 : 1, [this, commit](int idx) {
            SimulationModel next = model_;
            next.deck.unit_mode = (idx == 0) ? coollbm::generic::UnitMode::SI : coollbm::generic::UnitMode::Lattice;
            commit(next, QStringLiteral("Change Unit Mode"), true);
        });
        addDouble(QStringLiteral("Reference Velocity"), model_.deck.reference_velocity, 1e-6, 1e6, 5, 0.1, QStringLiteral("m/s"), [this, commit](double v) {
            SimulationModel next = model_; next.deck.reference_velocity = v; commit(next, QStringLiteral("Edit Reference Velocity"), false);
        });
        addDouble(QStringLiteral("LBM Reference Velocity"), model_.deck.lbm_reference_velocity, 1e-4, 0.35, 5, 0.01, QStringLiteral("lu/ts"), [this, commit](double v) {
            SimulationModel next = model_; next.deck.lbm_reference_velocity = v; commit(next, QStringLiteral("Edit LBM Reference Velocity"), false);
        });
        addDouble(QStringLiteral("Reference Density"), model_.deck.density, 1e-5, 1e5, 5, 0.1, si ? QStringLiteral("kg/m^3") : QStringLiteral("lbm"), [this, commit](double v) {
            SimulationModel next = model_; next.deck.density = v; commit(next, QStringLiteral("Edit Density"), false);
        });
        addDouble(QStringLiteral("Reference Temperature"), model_.deck.reference_temperature, 0.0, 1e5, 2, 1.0, QStringLiteral("K"), [this, commit](double v) {
            SimulationModel next = model_; next.deck.reference_temperature = v; commit(next, QStringLiteral("Edit Ref Temperature"), false);
        });
        addDouble(QStringLiteral("Temperature Scale"), model_.deck.temperature_scale, 1e-5, 1e5, 4, 0.5, QStringLiteral("K"), [this, commit](double v) {
            SimulationModel next = model_; next.deck.temperature_scale = v; commit(next, QStringLiteral("Edit Temperature Scale"), false);
        });
        return;
    }

    if (nodeKey == QStringLiteral("continua.lattice")) {
        resetGrid(QStringLiteral("Lattice & Precision"));
        addSection(QStringLiteral("Lattice Discretization"));
        addCombo(QStringLiteral("Momentum Velocity Set"), {QStringLiteral("D3Q19"), QStringLiteral("D3Q27")},
                 model_.deck.velocity_set == Momentum_Lattice::Q27 ? 1 : 0, [this, commit](int idx) {
                     SimulationModel next = model_;
                     next.deck.velocity_set = (idx == 1) ? Momentum_Lattice::Q27 : Momentum_Lattice::Q19;
                     commit(next, QStringLiteral("Change Velocity Set"), false);
                 });
        addCombo(QStringLiteral("Collision Operator"), {QStringLiteral("SRT"), QStringLiteral("TRT"), QStringLiteral("MRT")},
                 model_.deck.collision == Collision_Operator::TRT ? 1 : (model_.deck.collision == Collision_Operator::MRT ? 2 : 0),
                 [this, commit](int idx) {
                     SimulationModel next = model_;
                     next.deck.collision = (idx == 1) ? Collision_Operator::TRT
                                                      : (idx == 2 ? Collision_Operator::MRT : Collision_Operator::SRT);
                     commit(next, QStringLiteral("Change Collision Operator"), true);
                 });
        if (model_.deck.collision == Collision_Operator::TRT) {
            addDouble(QStringLiteral("TRT Magic Lambda"), model_.deck.trt_magic, 1e-4, 4.0, 6, 0.01, QString(), [this, commit](double v) {
                SimulationModel next = model_; next.deck.trt_magic = v; commit(next, QStringLiteral("Edit TRT Magic Parameter"), false);
            });
        } else if (model_.deck.collision == Collision_Operator::MRT) {
            addSection(QStringLiteral("MRT Non-Shear Relaxation Rates"));
            addDouble(QStringLiteral("Bulk Energy (s_e)"), model_.deck.mrt_rates.s_e, 0.05, 1.99, 4, 0.05, QString(), [this, commit](double v) {
                SimulationModel next = model_; next.deck.mrt_rates.s_e = static_cast<float>(v); commit(next, QStringLiteral("Edit MRT s_e"), false);
            });
            addDouble(QStringLiteral("Energy Squared (s_eps)"), model_.deck.mrt_rates.s_eps, 0.05, 1.99, 4, 0.05, QString(), [this, commit](double v) {
                SimulationModel next = model_; next.deck.mrt_rates.s_eps = static_cast<float>(v); commit(next, QStringLiteral("Edit MRT s_eps"), false);
            });
            addDouble(QStringLiteral("Energy Flux (s_q)"), model_.deck.mrt_rates.s_q, 0.05, 1.99, 4, 0.05, QString(), [this, commit](double v) {
                SimulationModel next = model_; next.deck.mrt_rates.s_q = static_cast<float>(v); commit(next, QStringLiteral("Edit MRT s_q"), false);
            });
            addDouble(QStringLiteral("4th-Order Stress (s_pi)"), model_.deck.mrt_rates.s_pi, 0.05, 1.99, 4, 0.05, QString(), [this, commit](double v) {
                SimulationModel next = model_; next.deck.mrt_rates.s_pi = static_cast<float>(v); commit(next, QStringLiteral("Edit MRT s_pi"), false);
            });
            addDouble(QStringLiteral("High-Order Ghost (s_m)"), model_.deck.mrt_rates.s_m, 0.05, 1.99, 4, 0.05, QString(), [this, commit](double v) {
                SimulationModel next = model_; next.deck.mrt_rates.s_m = static_cast<float>(v); commit(next, QStringLiteral("Edit MRT s_m"), false);
            });
        }
        addCombo(QStringLiteral("DDF Storage"), {QStringLiteral("FP16C"), QStringLiteral("FP16S"), QStringLiteral("FP32")},
                 model_.deck.ddf_storage == DDF_Storage::FP16C ? 0 : (model_.deck.ddf_storage == DDF_Storage::FP16S ? 1 : 2),
                 [this, commit](int idx) {
                     SimulationModel next = model_;
                     next.deck.ddf_storage = (idx == 0) ? DDF_Storage::FP16C : (idx == 1 ? DDF_Storage::FP16S : DDF_Storage::FP32);
                     commit(next, QStringLiteral("Change DDF Storage"), false);
                 });
        addBool(QStringLiteral("Thermal Transport"), model_.deck.thermal_enabled, [this, commit](bool on) {
            SimulationModel next = model_; next.deck.thermal_enabled = on; commit(next, QStringLiteral("Toggle Thermal"), false);
        });
        addCombo(QStringLiteral("Thermal Lattice"), {QStringLiteral("D3Q7"), QStringLiteral("D3Q19")},
                 model_.deck.thermal_lattice == Temperature_Lattice::Q19 ? 1 : 0, [this, commit](int idx) {
                     SimulationModel next = model_;
                     next.deck.thermal_lattice = (idx == 1) ? Temperature_Lattice::Q19 : Temperature_Lattice::Q7;
                     commit(next, QStringLiteral("Change Thermal Lattice"), false);
                 });
        return;
    }

    if (nodeKey == QStringLiteral("continua.domain") || nodeKey == QStringLiteral("continua.mesh_root") || nodeKey == QStringLiteral("continua.gpu_split")) {
        resetGrid(QStringLiteral("Mesh 1 - Domain & Decomposition"));
        addSection(QStringLiteral("Fluid Domain Sizing"));
        addCombo(QStringLiteral("Sizing Method"), {QStringLiteral("Physical Size + Cell Size (dx)"), QStringLiteral("Explicit Resolution (Nx, Ny, Nz)")},
                 model_.deck.has_size ? 0 : 1, [this, commit](int idx) {
                     SimulationModel next = model_;
                     next.deck.has_size = (idx == 0);
                     next.deck.has_resolution = (idx == 1);
                     if (next.deck.has_size && next.deck.cell_size <= 0.0) next.deck.cell_size = next.deck.resolved_dx;
                     commit(next, QStringLiteral("Change Sizing Method"), true);
                 });
        addVec3(QStringLiteral("Origin (x, y, z)"), model_.deck.origin, 5, [this, commit](auto v) {
            SimulationModel next = model_; next.deck.origin = v; commit(next, QStringLiteral("Edit Domain Origin"), true);
        });
        addVec3(QStringLiteral("Size (Lx, Ly, Lz)"), model_.deck.size, 5, [this, commit](auto v) {
            SimulationModel next = model_; next.deck.size = v; next.deck.has_size = true; next.deck.has_resolution = false;
            commit(next, QStringLiteral("Edit Domain Size"), true);
        });
        addDouble(QStringLiteral("Cell Size dx"), model_.deck.cell_size > 0.0 ? model_.deck.cell_size : model_.deck.resolved_dx,
                  1e-6, 1e5, 6, 0.01, lenUnit, [this, commit](double v) {
                      SimulationModel next = model_; next.deck.cell_size = v; next.deck.has_size = true; next.deck.has_resolution = false;
                      commit(next, QStringLiteral("Edit Cell Size"), true);
                  });
        const std::array<std::uint32_t, 3> curRes = {
            model_.deck.resolution[0] ? model_.deck.resolution[0] : model_.deck.resolved_grid[0],
            model_.deck.resolution[1] ? model_.deck.resolution[1] : model_.deck.resolved_grid[1],
            model_.deck.resolution[2] ? model_.deck.resolution[2] : model_.deck.resolved_grid[2]};
        addUint3(QStringLiteral("Resolution (Nx, Ny, Nz)"), curRes, 4, 8192, [this, commit](auto v) {
            SimulationModel next = model_; next.deck.resolution = v; next.deck.has_resolution = true; next.deck.has_size = false;
            commit(next, QStringLiteral("Edit Resolution"), true);
        });
        addSection(QStringLiteral("Domain Decomposition"));
        addUint3(QStringLiteral("GPU Split (Dx, Dy, Dz)"), model_.deck.gpu_split, 1, 64, [this, commit](auto v) {
            SimulationModel next = model_; next.deck.gpu_split = v; commit(next, QStringLiteral("Edit GPU Split"), false);
        });
        const SimulationDiagnostics d = model_.computeDiagnostics();
        addReadOnly(QStringLiteral("Total GPU Ranks"), QString::number(d.totalGpus));
        addReadOnly(QStringLiteral("Est. VRAM / GPU"), QStringLiteral("%1 MiB").arg(d.estimatedVramMiBPerGpu, 0, 'f', 1));
        return;
    }

    if (nodeKey == QStringLiteral("continua.nesting")) {
        resetGrid(QStringLiteral("Vertical Grid Nesting"));
        addSection(QStringLiteral("Conservative Vertical Nesting"));
        addBool(QStringLiteral("Enabled"), model_.deck.nesting_enabled, [this, commit](bool on) {
            SimulationModel next = model_; next.deck.nesting_enabled = on; commit(next, QStringLiteral("Toggle Nesting"), true);
        });
        QStringList zList;
        for (double z : model_.deck.nesting_z_interfaces) zList << QString::number(z, 'g', 6);
        addText(QStringLiteral("Z Interfaces"), zList.join(QStringLiteral(", ")), [this, commit](const QString& txt) {
            SimulationModel next = model_;
            next.deck.nesting_z_interfaces.clear();
            for (const QString& tok : txt.split(',', Qt::SkipEmptyParts)) {
                bool ok = false;
                const double v = tok.trimmed().toDouble(&ok);
                if (ok && v > 0.0) next.deck.nesting_z_interfaces.push_back(v);
            }
            commit(next, QStringLiteral("Edit Nesting Z Interfaces"), true);
        });
        const SimulationDiagnostics d = model_.computeDiagnostics();
        addReadOnly(QStringLiteral("Nesting Levels"), QString::number(model_.deck.nesting_enabled ? (model_.deck.nesting_z_interfaces.size() + 1) : 1));
        addReadOnly(QStringLiteral("Total Nested Cells"), QString::number(static_cast<qulonglong>(d.totalNestedCells)));
        return;
    }

    if (nodeKey == QStringLiteral("continua.physics") || nodeKey == QStringLiteral("continua.thermal")) {
        resetGrid(QStringLiteral("Fluid & Thermal Properties"));
        addSection(QStringLiteral("Fluid Properties"));
        addDouble(QStringLiteral("Kinematic Viscosity nu"), model_.deck.kinematic_viscosity, 1e-9, 100.0, 7, 1e-5, si ? QStringLiteral("m^2/s") : QStringLiteral("lu^2/ts"), [this, commit](double v) {
            SimulationModel next = model_; next.deck.kinematic_viscosity = v; commit(next, QStringLiteral("Edit Viscosity"), false);
        });
        addDouble(QStringLiteral("Thermal Diffusivity alpha"), model_.deck.thermal_diffusivity, 1e-9, 100.0, 7, 1e-5, si ? QStringLiteral("m^2/s") : QStringLiteral("lu^2/ts"), [this, commit](double v) {
            SimulationModel next = model_; next.deck.thermal_diffusivity = v; commit(next, QStringLiteral("Edit Diffusivity"), false);
        });
        addVec3(QStringLiteral("Body Force (fx, fy, fz)"), model_.deck.body_force, 6, [this, commit](auto v) {
            SimulationModel next = model_; next.deck.body_force = v; commit(next, QStringLiteral("Edit Body Force"), false);
        });
        addVec3(QStringLiteral("Coriolis Rotation (wx, wy, wz)"), model_.deck.rotation, 6, [this, commit](auto v) {
            SimulationModel next = model_; next.deck.rotation = v; commit(next, QStringLiteral("Edit Coriolis Rotation"), false);
        });
        addSection(QStringLiteral("Buoyancy & Thermal"));
        addBool(QStringLiteral("Thermal Energy Enabled"), model_.deck.thermal_enabled, [this, commit](bool on) {
            SimulationModel next = model_; next.deck.thermal_enabled = on; commit(next, QStringLiteral("Toggle Thermal"), false);
        });
        addBool(QStringLiteral("Boussinesq Buoyancy"), model_.deck.buoyancy, [this, commit](bool on) {
            SimulationModel next = model_; next.deck.buoyancy = on; if (on) next.deck.thermal_enabled = true; commit(next, QStringLiteral("Toggle Buoyancy"), false);
        });
        addVec3(QStringLiteral("Gravity (gx, gy, gz)"), model_.deck.gravity, 5, [this, commit](auto v) {
            SimulationModel next = model_; next.deck.gravity = v; commit(next, QStringLiteral("Edit Gravity"), false);
        });
        addDouble(QStringLiteral("Thermal Expansion beta"), model_.deck.thermal_expansion, 0.0, 10.0, 6, 1e-4, QStringLiteral("1/K"), [this, commit](double v) {
            SimulationModel next = model_; next.deck.thermal_expansion = v; commit(next, QStringLiteral("Edit Thermal Expansion"), false);
        });
        return;
    }

    if (nodeKey == QStringLiteral("continua.sgs")) {
        resetGrid(QStringLiteral("Smagorinsky-Lilly LES"));
        addSection(QStringLiteral("Smagorinsky-Lilly LES"));
        addBool(QStringLiteral("Enabled"), model_.deck.sgs.enabled, [this, commit](bool on) {
            SimulationModel next = model_; next.deck.sgs.enabled = on; commit(next, QStringLiteral("Toggle SGS LES"), false);
        });
        addDouble(QStringLiteral("Smagorinsky Constant Cs"), model_.deck.sgs.smagorinsky_constant, 0.0, 1.0, 5, 0.01, QString(), [this, commit](double v) {
            SimulationModel next = model_; next.deck.sgs.smagorinsky_constant = static_cast<float>(v); commit(next, QStringLiteral("Edit Cs"), false);
        });
        addBool(QStringLiteral("Scalar Coupling"), model_.deck.sgs.scalar_coupling, [this, commit](bool on) {
            SimulationModel next = model_; next.deck.sgs.scalar_coupling = on; commit(next, QStringLiteral("Toggle SGS Scalar Coupling"), false);
        });
        addDouble(QStringLiteral("Turbulent Prandtl Pr_t"), model_.deck.sgs.turbulent_prandtl, 0.1, 10.0, 3, 0.05, QString(), [this, commit](double v) {
            SimulationModel next = model_; next.deck.sgs.turbulent_prandtl = static_cast<float>(v); commit(next, QStringLiteral("Edit Pr_t"), false);
        });
        addDouble(QStringLiteral("Fixed Eddy Viscosity (-1=Auto)"), model_.deck.sgs.fixed_eddy_viscosity, -1.0, 10.0, 5, 0.01, QString(), [this, commit](double v) {
            SimulationModel next = model_; next.deck.sgs.fixed_eddy_viscosity = static_cast<float>(v); commit(next, QStringLiteral("Edit Fixed nu_t"), false);
        });
        addInt(QStringLiteral("Diagnostics Interval"), static_cast<int>(model_.deck.sgs_diagnostics_interval), 0, 10000000, QStringLiteral("steps"), [this, commit](int v) {
            SimulationModel next = model_; next.deck.sgs_diagnostics_interval = static_cast<std::uint64_t>(v); commit(next, QStringLiteral("Edit SGS Diagnostics Interval"), false);
        });
        return;
    }

    if (nodeKey == QStringLiteral("continua.wall")) {
        resetGrid(QStringLiteral("Equilibrium Wall Model"));
        addSection(QStringLiteral("Equilibrium Log-Law Wall Model"));
        addBool(QStringLiteral("Enabled"), model_.deck.wall_model.enabled, [this, commit](bool on) {
            SimulationModel next = model_; next.deck.wall_model.enabled = on; commit(next, QStringLiteral("Toggle Wall Model"), false);
        });
        addDouble(QStringLiteral("von Karman kappa"), model_.deck.wall_model.kappa, 0.1, 1.0, 4, 0.01, QString(), [this, commit](double v) {
            SimulationModel next = model_; next.deck.wall_model.kappa = static_cast<float>(v); commit(next, QStringLiteral("Edit kappa"), false);
        });
        addDouble(QStringLiteral("Smooth Wall Intercept B"), model_.deck.wall_model.smooth_wall_B, 0.0, 20.0, 3, 0.1, QString(), [this, commit](double v) {
            SimulationModel next = model_; next.deck.wall_model.smooth_wall_B = static_cast<float>(v); commit(next, QStringLiteral("Edit Smooth Wall B"), false);
        });
        addDouble(QStringLiteral("Ground Roughness z0"), model_.deck.wall_model.z0_ground_m, 0.0, 10.0, 5, 0.005, QStringLiteral("m"), [this, commit](double v) {
            SimulationModel next = model_; next.deck.wall_model.z0_ground_m = static_cast<float>(v); commit(next, QStringLiteral("Edit Ground z0"), false);
        });
        addDouble(QStringLiteral("Vertical Wall Roughness z0"), model_.deck.wall_model.z0_building_m, 0.0, 10.0, 5, 0.005, QStringLiteral("m"), [this, commit](double v) {
            SimulationModel next = model_; next.deck.wall_model.z0_building_m = static_cast<float>(v); commit(next, QStringLiteral("Edit Wall z0"), false);
        });
        addDouble(QStringLiteral("Molecular Viscosity"), model_.deck.wall_model.molecular_nu_m2_s, 1e-8, 1.0, 7, 1e-6, QStringLiteral("m^2/s"), [this, commit](double v) {
            SimulationModel next = model_; next.deck.wall_model.molecular_nu_m2_s = static_cast<float>(v); commit(next, QStringLiteral("Edit Wall nu"), false);
        });
        addInt(QStringLiteral("Near-Wall SGS Layers"), static_cast<int>(model_.deck.wall_model.sgs_layers), 0, 32, QStringLiteral("cells"), [this, commit](int v) {
            SimulationModel next = model_; next.deck.wall_model.sgs_layers = static_cast<std::uint32_t>(v); commit(next, QStringLiteral("Edit Wall SGS Layers"), false);
        });
        addBool(QStringLiteral("Apply to SurfaceIBM"), model_.deck.wall_model.surface_ibm, [this, commit](bool on) {
            SimulationModel next = model_; next.deck.wall_model.surface_ibm = on; commit(next, QStringLiteral("Toggle Wall-Modelled IBM"), false);
        });
        return;
    }

    if (nodeKey == QStringLiteral("continua.ibm")) {
        resetGrid(QStringLiteral("SurfaceIBM"));
        addSection(QStringLiteral("SurfaceIBM Immersed Boundary"));
        addBool(QStringLiteral("Enabled"), model_.deck.surface_ibm.enabled, [this, commit](bool on) {
            SimulationModel next = model_; next.deck.surface_ibm.enabled = on; commit(next, QStringLiteral("Toggle SurfaceIBM"), true);
        });
        addCombo(QStringLiteral("Delta Kernel"), {QStringLiteral("Roma3Point")}, 0, [](int) {});
        addCombo(QStringLiteral("Geometry Policy"), {QStringLiteral("ExteriorUnion"), QStringLiteral("AllTriangles")},
                 model_.deck.surface_ibm.geometry_policy == coollbm::surface_ibm::GeometryPolicy::AllTriangles ? 1 : 0,
                 [this, commit](int idx) {
                     SimulationModel next = model_;
                     next.deck.surface_ibm.geometry_policy = (idx == 1)
                         ? coollbm::surface_ibm::GeometryPolicy::AllTriangles
                         : coollbm::surface_ibm::GeometryPolicy::ExteriorUnion;
                     commit(next, QStringLiteral("Change IBM Geometry Policy"), false);
                 });
        addDouble(QStringLiteral("Marker Spacing"), model_.deck.surface_ibm.marker_spacing_lu, 0.2, 4.0, 3, 0.05, QStringLiteral("lu"), [this, commit](double v) {
            SimulationModel next = model_; next.deck.surface_ibm.marker_spacing_lu = static_cast<float>(v); commit(next, QStringLiteral("Edit IBM Marker Spacing"), false);
        });
        addInt(QStringLiteral("Forcing Iterations"), static_cast<int>(model_.deck.surface_ibm.forcing_iterations), 1, 64, QString(), [this, commit](int v) {
            SimulationModel next = model_; next.deck.surface_ibm.forcing_iterations = static_cast<unsigned>(v); commit(next, QStringLiteral("Edit IBM Forcing Iters"), false);
        });
        addDouble(QStringLiteral("Relaxation"), model_.deck.surface_ibm.relaxation, 0.05, 2.0, 3, 0.05, QString(), [this, commit](double v) {
            SimulationModel next = model_; next.deck.surface_ibm.relaxation = static_cast<float>(v); commit(next, QStringLiteral("Edit IBM Relaxation"), false);
        });
        addDouble(QStringLiteral("Residual Tolerance"), model_.deck.surface_ibm.residual_tolerance, 1e-7, 1.0, 6, 1e-4, QString(), [this, commit](double v) {
            SimulationModel next = model_; next.deck.surface_ibm.residual_tolerance = static_cast<float>(v); commit(next, QStringLiteral("Edit IBM Tolerance"), false);
        });
        addDouble(QStringLiteral("Retraction"), model_.deck.surface_ibm.retraction_lu, 0.0, 2.0, 3, 0.05, QStringLiteral("lu"), [this, commit](double v) {
            SimulationModel next = model_; next.deck.surface_ibm.retraction_lu = static_cast<float>(v); commit(next, QStringLiteral("Edit IBM Retraction"), false);
        });
        addDouble(QStringLiteral("Support Thickness"), model_.deck.surface_ibm.support_thickness_lu, 0.1, 4.0, 3, 0.05, QStringLiteral("lu"), [this, commit](double v) {
            SimulationModel next = model_; next.deck.surface_ibm.support_thickness_lu = static_cast<float>(v); commit(next, QStringLiteral("Edit IBM Support Thickness"), false);
        });
        addInt(QStringLiteral("Max Markers"), static_cast<int>(qMin<std::uint64_t>(model_.deck.surface_ibm.max_markers, 100000000ULL)), 1000, 100000000, QString(), [this, commit](int v) {
            SimulationModel next = model_; next.deck.surface_ibm.max_markers = static_cast<std::uint64_t>(v); commit(next, QStringLiteral("Edit IBM Max Markers"), false);
        });
        addBool(QStringLiteral("Strict Geometry"), model_.deck.surface_ibm.strict_geometry, [this, commit](bool on) {
            SimulationModel next = model_; next.deck.surface_ibm.strict_geometry = on; commit(next, QStringLiteral("Toggle Strict IBM Geometry"), false);
        });
        addInt(QStringLiteral("Diagnostics Interval"), static_cast<int>(model_.deck.surface_ibm.diagnostics_interval), 0, 10000000, QStringLiteral("steps"), [this, commit](int v) {
            SimulationModel next = model_; next.deck.surface_ibm.diagnostics_interval = static_cast<unsigned>(v); commit(next, QStringLiteral("Edit IBM Diag Interval"), false);
        });
        return;
    }

    if (nodeKey == QStringLiteral("continua.initial")) {
        resetGrid(QStringLiteral("Initial Conditions"));
        addSection(QStringLiteral("Initial Conditions"));
        addVec3(QStringLiteral("Velocity (u, v, w)"), model_.deck.initial_velocity, 5, [this, commit](auto v) {
            SimulationModel next = model_; next.deck.initial_velocity = v; commit(next, QStringLiteral("Edit Initial Velocity"), false);
        });
        addOptionalDouble(QStringLiteral("Density"), model_.deck.initial_density, model_.deck.density, 1e-4, 1e5, 4, si ? QStringLiteral("kg/m^3") : QStringLiteral("lbm"), [this, commit](auto opt) {
            SimulationModel next = model_; next.deck.initial_density = opt; commit(next, QStringLiteral("Edit Initial Density"), false);
        });
        addOptionalDouble(QStringLiteral("Temperature"), model_.deck.initial_temperature, model_.deck.reference_temperature, 0.0, 1e5, 2, QStringLiteral("K"), [this, commit](auto opt) {
            SimulationModel next = model_; next.deck.initial_temperature = opt; commit(next, QStringLiteral("Edit Initial Temperature"), false);
        });
        addFile(QStringLiteral("1D Profile File"), QString::fromStdString(model_.deck.initial_profile_file),
                QStringLiteral("Profile Data (*.csv *.txt);;All Files (*.*)"), [this, commit](const QString& p) {
                    SimulationModel next = model_; next.deck.initial_profile_file = p.toStdString(); commit(next, QStringLiteral("Set Initial Profile File"), false);
                });
        return;
    }

    if (nodeKey == QStringLiteral("geom.root") || nodeKey == QStringLiteral("geom.parts")) {
        resetGrid(QStringLiteral("Geometry Parts"));
        addSection(QStringLiteral("Create / Import"));
        addAction(QStringLiteral("New Block"), QStringLiteral("Add Box..."), [this]() { emit addGeometryRequested(QStringLiteral("Box")); });
        addAction(QStringLiteral("New Sphere"), QStringLiteral("Add Sphere..."), [this]() { emit addGeometryRequested(QStringLiteral("Sphere")); });
        addAction(QStringLiteral("New Cylinder"), QStringLiteral("Add Cylinder..."), [this]() { emit addGeometryRequested(QStringLiteral("Cylinder")); });
        addAction(QStringLiteral("Surface Mesh"), QStringLiteral("Import STL..."), [this]() { emit addGeometryRequested(QStringLiteral("Stl")); });
        addReadOnly(QStringLiteral("Part Count"), QString::number(model_.deck.geometries.size()));
        return;
    }

    if (nodeKey.startsWith(QStringLiteral("geom.item:"))) {
        const int idx = nodeKey.mid(10).toInt();
        if (idx >= 0 && idx < static_cast<int>(model_.deck.geometries.size())) {
            const auto& g = model_.deck.geometries[static_cast<std::size_t>(idx)];
            resetGrid(QString::fromStdString(g.name));
            addSection(QStringLiteral("Geometry Part"));
            addText(QStringLiteral("Name"), QString::fromStdString(g.name), [this, idx, commit](const QString& v) {
                SimulationModel next = model_; next.deck.geometries[static_cast<std::size_t>(idx)].name = v.trimmed().toStdString();
                commit(next, QStringLiteral("Rename Part"), true);
            });
            addBool(QStringLiteral("SurfaceIBM"), g.surface_ibm, [this, idx, commit](bool on) {
                SimulationModel next = model_;
                next.deck.geometries[static_cast<std::size_t>(idx)].surface_ibm = on;
                if (on) next.deck.surface_ibm.enabled = true;
                commit(next, QStringLiteral("Toggle Part SurfaceIBM"), true);
            });
            addCombo(QStringLiteral("Cell Flag"), {QStringLiteral("Solid"), QStringLiteral("Equilibrium")},
                     g.flag == coollbm::generic::GeometryFlag::Equilibrium ? 1 : 0, [this, idx, commit](int c) {
                         SimulationModel next = model_;
                         next.deck.geometries[static_cast<std::size_t>(idx)].flag = (c == 1)
                             ? coollbm::generic::GeometryFlag::Equilibrium
                             : coollbm::generic::GeometryFlag::Solid;
                         commit(next, QStringLiteral("Change Geometry Flag"), true);
                     });

            addSection(QStringLiteral("Shape & Transform"));
            if (g.kind == coollbm::generic::GeometryKind::Box) {
                addBool(QStringLiteral("Use Min/Max Corners"), g.has_min_max, [this, idx, commit](bool on) {
                    SimulationModel next = model_; next.deck.geometries[static_cast<std::size_t>(idx)].has_min_max = on;
                    commit(next, QStringLiteral("Toggle Box Corner Mode"), true);
                });
                if (g.has_min_max) {
                    addVec3(QStringLiteral("Min Corner"), g.min_corner, 5, [this, idx, commit](auto v) {
                        SimulationModel next = model_; next.deck.geometries[static_cast<std::size_t>(idx)].min_corner = v; commit(next, QStringLiteral("Edit Box Min"), true);
                    });
                    addVec3(QStringLiteral("Max Corner"), g.max_corner, 5, [this, idx, commit](auto v) {
                        SimulationModel next = model_; next.deck.geometries[static_cast<std::size_t>(idx)].max_corner = v; commit(next, QStringLiteral("Edit Box Max"), true);
                    });
                } else {
                    addVec3(QStringLiteral("Center"), g.center, 5, [this, idx, commit](auto v) {
                        SimulationModel next = model_; next.deck.geometries[static_cast<std::size_t>(idx)].center = v; commit(next, QStringLiteral("Edit Box Center"), true);
                    });
                    addVec3(QStringLiteral("Size"), g.size, 5, [this, idx, commit](auto v) {
                        SimulationModel next = model_; next.deck.geometries[static_cast<std::size_t>(idx)].size = v; commit(next, QStringLiteral("Edit Box Size"), true);
                    });
                }
            } else if (g.kind == coollbm::generic::GeometryKind::Sphere || g.kind == coollbm::generic::GeometryKind::Cylinder) {
                addVec3(QStringLiteral("Center"), g.center, 5, [this, idx, commit](auto v) {
                    SimulationModel next = model_; next.deck.geometries[static_cast<std::size_t>(idx)].center = v; commit(next, QStringLiteral("Edit Center"), true);
                });
                addDouble(QStringLiteral("Radius"), g.radius, 1e-5, 1e5, 5, 0.05, lenUnit, [this, idx, commit](double v) {
                    SimulationModel next = model_; next.deck.geometries[static_cast<std::size_t>(idx)].radius = v; commit(next, QStringLiteral("Edit Radius"), true);
                });
                if (g.kind == coollbm::generic::GeometryKind::Cylinder) {
                    addDouble(QStringLiteral("Height"), g.height, 1e-5, 1e5, 5, 0.1, lenUnit, [this, idx, commit](double v) {
                        SimulationModel next = model_; next.deck.geometries[static_cast<std::size_t>(idx)].height = v; commit(next, QStringLiteral("Edit Height"), true);
                    });
                    const int axIdx = (g.axis == 'x' || g.axis == 'X') ? 0 : ((g.axis == 'y' || g.axis == 'Y') ? 1 : 2);
                    addCombo(QStringLiteral("Axis"), {QStringLiteral("X"), QStringLiteral("Y"), QStringLiteral("Z")}, axIdx, [this, idx, commit](int c) {
                        SimulationModel next = model_;
                        next.deck.geometries[static_cast<std::size_t>(idx)].axis = (c == 0) ? 'x' : (c == 1 ? 'y' : 'z');
                        commit(next, QStringLiteral("Change Cylinder Axis"), true);
                    });
                }
                addInt(QStringLiteral("Tessellation"), g.tessellation, 12, 256, QString(), [this, idx, commit](int v) {
                    SimulationModel next = model_; next.deck.geometries[static_cast<std::size_t>(idx)].tessellation = v; commit(next, QStringLiteral("Edit Tessellation"), true);
                });
            } else if (g.kind == coollbm::generic::GeometryKind::Stl) {
                addFile(QStringLiteral("STL Mesh"), QString::fromStdString(g.file), QStringLiteral("STL Mesh (*.stl)"), [this, idx, commit](const QString& p) {
                    SimulationModel next = model_; next.deck.geometries[static_cast<std::size_t>(idx)].file = p.toStdString(); commit(next, QStringLiteral("Set STL Path"), true);
                });
                addVec3(QStringLiteral("Translate"), g.translate, 5, [this, idx, commit](auto v) {
                    SimulationModel next = model_; next.deck.geometries[static_cast<std::size_t>(idx)].translate = v; commit(next, QStringLiteral("Translate STL"), true);
                });
                addDouble(QStringLiteral("Scale"), g.scale, 1e-6, 1e5, 5, 0.1, QString(), [this, idx, commit](double v) {
                    SimulationModel next = model_; next.deck.geometries[static_cast<std::size_t>(idx)].scale = v; commit(next, QStringLiteral("Scale STL"), true);
                });
            }

            addSection(QStringLiteral("Motion & Thermal"));
            addVec3(QStringLiteral("Velocity (u, v, w)"), g.velocity, 5, [this, idx, commit](auto v) {
                SimulationModel next = model_; next.deck.geometries[static_cast<std::size_t>(idx)].velocity = v; commit(next, QStringLiteral("Edit Body Velocity"), false);
            });
            addVec3(QStringLiteral("Angular Velocity"), g.angular_velocity, 5, [this, idx, commit](auto v) {
                SimulationModel next = model_; next.deck.geometries[static_cast<std::size_t>(idx)].angular_velocity = v; commit(next, QStringLiteral("Edit Angular Velocity"), false);
            });
            addOptionalDouble(QStringLiteral("Surface Temperature"), g.temperature, model_.deck.reference_temperature, 0.0, 1e5, 2, QStringLiteral("K"), [this, idx, commit](auto opt) {
                SimulationModel next = model_; next.deck.geometries[static_cast<std::size_t>(idx)].temperature = opt; commit(next, QStringLiteral("Edit Part Temperature"), false);
            });
            addAction(QStringLiteral("Remove Part"), QStringLiteral("Delete"), [this, idx]() { emit removeGeometryRequested(idx); });
        }
        return;
    }

    if (nodeKey.startsWith(QStringLiteral("bc.face:"))) {
        const int f = nodeKey.mid(8).toInt();
        if (f >= 0 && f < 6) {
            const auto& face = model_.deck.faces[static_cast<std::size_t>(f)];
            const char* names[6] = {"West (-X)", "East (+X)", "South (-Y)", "North (+Y)", "Bottom (-Z)", "Top (+Z)"};
            resetGrid(QStringLiteral("Boundary: %1").arg(QString::fromLatin1(names[f])));
            addSection(QStringLiteral("Boundary Specification"));
            addCombo(QStringLiteral("Type"), {QStringLiteral("Periodic"), QStringLiteral("Wall"), QStringLiteral("Free Slip"),
                                              QStringLiteral("Velocity Inlet"), QStringLiteral("Pressure Outlet"), QStringLiteral("Open")},
                     static_cast<int>(face.type), [this, f, commit](int idx) {
                         SimulationModel next = model_;
                         next.deck.faces[static_cast<std::size_t>(f)].type = static_cast<coollbm::generic::BoundaryType>(idx);
                         commit(next, QStringLiteral("Change Boundary Type"), true);
                     });
            addVec3(QStringLiteral("Velocity (u, v, w)"), face.velocity, 5, [this, f, commit](auto v) {
                SimulationModel next = model_; next.deck.faces[static_cast<std::size_t>(f)].velocity = v; commit(next, QStringLiteral("Edit Boundary Velocity"), false);
            });
            addCombo(QStringLiteral("Velocity Profile"), {QStringLiteral("Uniform"), QStringLiteral("Parabolic"), QStringLiteral("Table")},
                     static_cast<int>(face.profile), [this, f, commit](int idx) {
                         SimulationModel next = model_;
                         next.deck.faces[static_cast<std::size_t>(f)].profile = static_cast<coollbm::generic::VelocityProfileKind>(idx);
                         commit(next, QStringLiteral("Change Velocity Profile"), false);
                     });
            addFile(QStringLiteral("Profile Table File"), QString::fromStdString(face.profile_file),
                    QStringLiteral("CSV / Data (*.csv *.txt);;All (*.*)"), [this, f, commit](const QString& p) {
                        SimulationModel next = model_; next.deck.faces[static_cast<std::size_t>(f)].profile_file = p.toStdString();
                        commit(next, QStringLiteral("Set Boundary Profile File"), false);
                    });
            addOptionalDouble(QStringLiteral("Density"), face.density, model_.deck.density, 1e-4, 1e5, 4, si ? QStringLiteral("kg/m^3") : QStringLiteral("lbm"), [this, f, commit](auto opt) {
                SimulationModel next = model_; next.deck.faces[static_cast<std::size_t>(f)].density = opt; commit(next, QStringLiteral("Edit Boundary Density"), false);
            });
            addOptionalDouble(QStringLiteral("Temperature"), face.temperature, model_.deck.reference_temperature, 0.0, 1e5, 2, QStringLiteral("K"), [this, f, commit](auto opt) {
                SimulationModel next = model_; next.deck.faces[static_cast<std::size_t>(f)].temperature = opt; commit(next, QStringLiteral("Edit Boundary Temperature"), false);
            });
        }
        return;
    }

    if (nodeKey == QStringLiteral("bc.buffer")) {
        resetGrid(QStringLiteral("Buffer Nudging"));
        addSection(QStringLiteral("Buffer Nudging Zone"));
        addBool(QStringLiteral("Enabled"), model_.deck.buffer_nudging.enabled, [this, commit](bool on) {
            SimulationModel next = model_; next.deck.buffer_nudging.enabled = on; commit(next, QStringLiteral("Toggle Buffer Nudging"), false);
        });
        addDouble(QStringLiteral("Thickness"), model_.deck.buffer_nudging.thickness, 0.0, 1e5, 4, 0.5, lenUnit, [this, commit](double v) {
            SimulationModel next = model_; next.deck.buffer_nudging.thickness = v; commit(next, QStringLiteral("Edit Buffer Thickness"), false);
        });
        addInt(QStringLiteral("Explicit Cells (0=Auto)"), model_.deck.buffer_nudging.cells, 0, 2048, QStringLiteral("cells"), [this, commit](int v) {
            SimulationModel next = model_; next.deck.buffer_nudging.cells = v; commit(next, QStringLiteral("Edit Buffer Cells"), false);
        });
        addDouble(QStringLiteral("Relaxation tau"), model_.deck.buffer_nudging.tau, 0.0, 1e5, 4, 0.1, timeUnit, [this, commit](double v) {
            SimulationModel next = model_; next.deck.buffer_nudging.tau = v; commit(next, QStringLiteral("Edit Buffer tau"), false);
        });
        addBool(QStringLiteral("Nudge Vertical Velocity"), model_.deck.buffer_nudging.nudge_vertical, [this, commit](bool on) {
            SimulationModel next = model_; next.deck.buffer_nudging.nudge_vertical = on; commit(next, QStringLiteral("Toggle Buffer Vertical Nudging"), false);
        });
        const QStringList faces = {QStringLiteral("none"), QStringLiteral("west"), QStringLiteral("east"), QStringLiteral("south"), QStringLiteral("north")};
        addCombo(QStringLiteral("Downstream Face"), faces, qMax(0, faces.indexOf(QString::fromStdString(model_.deck.buffer_nudging.downstream_face))), [this, faces, commit](int idx) {
            SimulationModel next = model_; next.deck.buffer_nudging.downstream_face = faces[idx].toStdString(); commit(next, QStringLiteral("Change Buffer Downstream Face"), false);
        });
        return;
    }

    if (nodeKey == QStringLiteral("bc.sponge")) {
        resetGrid(QStringLiteral("Top Sponge Layer"));
        addSection(QStringLiteral("Top Sponge Damping"));
        addBool(QStringLiteral("Enabled"), model_.deck.top_sponge.enabled, [this, commit](bool on) {
            SimulationModel next = model_; next.deck.top_sponge.enabled = on; commit(next, QStringLiteral("Toggle Top Sponge"), false);
        });
        addDouble(QStringLiteral("Thickness"), model_.deck.top_sponge.thickness, 0.0, 1e5, 4, 0.5, lenUnit, [this, commit](double v) {
            SimulationModel next = model_; next.deck.top_sponge.thickness = v; commit(next, QStringLiteral("Edit Sponge Thickness"), false);
        });
        addInt(QStringLiteral("Explicit Cells (0=Auto)"), model_.deck.top_sponge.cells, 0, 2048, QStringLiteral("cells"), [this, commit](int v) {
            SimulationModel next = model_; next.deck.top_sponge.cells = v; commit(next, QStringLiteral("Edit Sponge Cells"), false);
        });
        addDouble(QStringLiteral("Relaxation tau"), model_.deck.top_sponge.tau, 0.0, 1e5, 4, 0.1, timeUnit, [this, commit](double v) {
            SimulationModel next = model_; next.deck.top_sponge.tau = v; commit(next, QStringLiteral("Edit Sponge tau"), false);
        });
        return;
    }

    if (nodeKey == QStringLiteral("bc.vkinlet")) {
        resetGrid(QStringLiteral("Von Karman Synthetic Inlet"));
        addSection(QStringLiteral("Von Karman Synthetic Inlet"));
        addBool(QStringLiteral("Enabled"), model_.deck.vk_inlet.enable, [this, commit](bool on) {
            SimulationModel next = model_; next.deck.vk_inlet.enable = on; commit(next, QStringLiteral("Toggle VK Inlet"), false);
        });
        addDouble(QStringLiteral("Turbulence Intensity (TI)"), model_.deck.vk_inlet.ti, 0.0, 1.0, 4, 0.01, QString(), [this, commit](double v) {
            SimulationModel next = model_; next.deck.vk_inlet.ti = static_cast<float>(v); commit(next, QStringLiteral("Edit VK TI"), false);
        });
        addDouble(QStringLiteral("Velocity RMS sigma"), model_.deck.vk_inlet.sigma_si, 0.0, 1000.0, 4, 0.1, velUnit, [this, commit](double v) {
            SimulationModel next = model_; next.deck.vk_inlet.sigma_si = static_cast<float>(v); commit(next, QStringLiteral("Edit VK Sigma"), false);
        });
        addDouble(QStringLiteral("Integral Length Scale L"), model_.deck.vk_inlet.L_si, 1e-4, 1e5, 4, 1.0, lenUnit, [this, commit](double v) {
            SimulationModel next = model_; next.deck.vk_inlet.L_si = static_cast<float>(v); commit(next, QStringLiteral("Edit VK Length Scale"), false);
        });
        addInt(QStringLiteral("Fourier Modes"), model_.deck.vk_inlet.nmodes, 8, coollbm::bc::k_vk_nmodes_max, QString(), [this, commit](int v) {
            SimulationModel next = model_; next.deck.vk_inlet.nmodes = v; commit(next, QStringLiteral("Edit VK Modes"), false);
        });
        addInt(QStringLiteral("Random Seed"), static_cast<int>(model_.deck.vk_inlet.seed), 0, 2147483647, QString(), [this, commit](int v) {
            SimulationModel next = model_; next.deck.vk_inlet.seed = static_cast<coollbm::core::ulong>(v); commit(next, QStringLiteral("Edit VK Seed"), false);
        });
        addInt(QStringLiteral("Update Stride"), model_.deck.vk_inlet.update_stride, 1, 1000, QStringLiteral("steps"), [this, commit](int v) {
            SimulationModel next = model_; next.deck.vk_inlet.update_stride = v; commit(next, QStringLiteral("Edit VK Stride"), false);
        });
        addCombo(QStringLiteral("Convective Velocity Mode"), {QStringLiteral("Norm Mean"), QStringLiteral("Normal Component")},
                 static_cast<int>(model_.deck.vk_inlet.uc_mode), [this, commit](int idx) {
                     SimulationModel next = model_;
                     next.deck.vk_inlet.uc_mode = static_cast<coollbm::bc::VkInletUcMode>(idx);
                     commit(next, QStringLiteral("Change VK Uc Mode"), false);
                 });
        addCombo(QStringLiteral("Face Selection Mode"),
                 {QStringLiteral("Auto Sides"), QStringLiteral("Target Inflow"), QStringLiteral("Exclude Downstream"),
                  QStringLiteral("Exclude Downstream Sides"), QStringLiteral("All Sides"), QStringLiteral("All Selected")},
                 static_cast<int>(model_.deck.vk_inlet.face_mode), [this, commit](int idx) {
                     SimulationModel next = model_;
                     next.deck.vk_inlet.face_mode = static_cast<coollbm::bc::VkInletFaceMode>(idx);
                     commit(next, QStringLiteral("Change VK Face Mode"), false);
                 });
        addBool(QStringLiteral("Inflow Only"), model_.deck.vk_inlet.inflow_only, [this, commit](bool on) {
            SimulationModel next = model_; next.deck.vk_inlet.inflow_only = on; commit(next, QStringLiteral("Toggle VK Inflow Only"), false);
        });
        addBool(QStringLiteral("Same Realization All Faces"), model_.deck.vk_inlet.same_realization_all_faces, [this, commit](bool on) {
            SimulationModel next = model_; next.deck.vk_inlet.same_realization_all_faces = on; commit(next, QStringLiteral("Toggle VK Same Realization"), false);
        });
        addBool(QStringLiteral("Stride Interpolation"), model_.deck.vk_inlet.stride_interpolation, [this, commit](bool on) {
            SimulationModel next = model_; next.deck.vk_inlet.stride_interpolation = on; commit(next, QStringLiteral("Toggle VK Stride Interp"), false);
        });
        addVec3(QStringLiteral("Anisotropy Scale (ax, ay, az)"),
                {model_.deck.vk_inlet.anisotropy_scale.x, model_.deck.vk_inlet.anisotropy_scale.y, model_.deck.vk_inlet.anisotropy_scale.z}, 3,
                [this, commit](auto v) {
                    SimulationModel next = model_;
                    next.deck.vk_inlet.anisotropy_scale = float3(static_cast<float>(v[0]), static_cast<float>(v[1]), static_cast<float>(v[2]));
                    commit(next, QStringLiteral("Edit VK Anisotropy"), false);
                });
        return;
    }

    if (nodeKey == QStringLiteral("solver.time") || nodeKey == QStringLiteral("solver.root") || nodeKey == QStringLiteral("stopping.root")) {
        resetGrid(QStringLiteral("Time Marching & Stopping Criteria"));
        addSection(QStringLiteral("Time Marching & Stopping Criteria"));
        addCombo(QStringLiteral("Stopping Mode"), {QStringLiteral("Maximum Steps"), QStringLiteral("Maximum Physical Time")},
                 model_.deck.has_steps ? 0 : 1, [this, commit](int idx) {
                     SimulationModel next = model_;
                     next.deck.has_steps = (idx == 0);
                     next.deck.has_duration = (idx == 1);
                     commit(next, QStringLiteral("Change Stopping Criterion"), false);
                 });
        addInt(QStringLiteral("Maximum Steps"),
               static_cast<int>(qMin<std::uint64_t>(model_.deck.steps ? model_.deck.steps : model_.deck.resolved_steps, 2000000000ULL)),
               1, 2000000000, QStringLiteral("steps"), [this, commit](int v) {
                   SimulationModel next = model_; next.deck.steps = static_cast<std::uint64_t>(v); next.deck.has_steps = true; next.deck.has_duration = false;
                   commit(next, QStringLiteral("Edit Maximum Steps"), false);
               });
        addDouble(QStringLiteral("Maximum Physical Time"), model_.deck.duration, 0.0, 1e9, 5, 1.0, QStringLiteral("s"), [this, commit](double v) {
            SimulationModel next = model_; next.deck.duration = v; next.deck.has_duration = true; next.deck.has_steps = false;
            commit(next, QStringLiteral("Edit Physical Duration"), false);
        });
        return;
    }

    if (nodeKey == QStringLiteral("solver.stats")) {
        resetGrid(QStringLiteral("Field Mean & Turbulence Statistics"));
        addSection(QStringLiteral("Field Mean & Turbulence Statistics"));
        addBool(QStringLiteral("Enabled"), model_.deck.statistics_enabled, [this, commit](bool on) {
            SimulationModel next = model_; next.deck.statistics_enabled = on; commit(next, QStringLiteral("Toggle Statistics"), false);
        });
        addInt(QStringLiteral("Start Step"), static_cast<int>(model_.deck.statistics_start_step), 0, 2000000000, QStringLiteral("steps"), [this, commit](int v) {
            SimulationModel next = model_; next.deck.statistics_start_step = static_cast<std::uint64_t>(v); next.deck.has_statistics_start_step = (v > 0);
            commit(next, QStringLiteral("Edit Statistics Start Step"), false);
        });
        addInt(QStringLiteral("Window Steps"), static_cast<int>(model_.deck.statistics_window_steps), 0, 2000000000, QStringLiteral("steps"), [this, commit](int v) {
            SimulationModel next = model_; next.deck.statistics_window_steps = static_cast<std::uint64_t>(v); commit(next, QStringLiteral("Edit Statistics Window"), false);
        });
        addInt(QStringLiteral("Sampling Stride"), static_cast<int>(model_.deck.statistics_stride), 1, 100000, QStringLiteral("steps"), [this, commit](int v) {
            SimulationModel next = model_; next.deck.statistics_stride = static_cast<std::uint64_t>(v); commit(next, QStringLiteral("Edit Statistics Stride"), false);
        });
        addBool(QStringLiteral("Turbulent Kinetic Energy (TKE)"), model_.deck.statistics_turbulence.tke, [this, commit](bool on) {
            SimulationModel next = model_; next.deck.statistics_turbulence.tke = on; commit(next, QStringLiteral("Toggle TKE"), false);
        });
        addBool(QStringLiteral("Turbulence Intensity (TI)"), model_.deck.statistics_turbulence.ti, [this, commit](bool on) {
            SimulationModel next = model_; next.deck.statistics_turbulence.ti = on; commit(next, QStringLiteral("Toggle TI"), false);
        });
        addBool(QStringLiteral("Turbulent Length Scale (TLS)"), model_.deck.statistics_turbulence.tls, [this, commit](bool on) {
            SimulationModel next = model_; next.deck.statistics_turbulence.tls = on; commit(next, QStringLiteral("Toggle TLS"), false);
        });
        return;
    }

    if (nodeKey == QStringLiteral("solver.particles")) {
        resetGrid(QStringLiteral("Lagrangian Particle Advection"));
        addSection(QStringLiteral("Lagrangian Particle Tracking"));
        addBool(QStringLiteral("Enabled"), model_.deck.particles.enabled, [this, commit](bool on) {
            SimulationModel next = model_; next.deck.particles.enabled = on; commit(next, QStringLiteral("Toggle Particles"), false);
        });
        addCombo(QStringLiteral("Injection Mode"), {QStringLiteral("Prescribed (Seed File)"), QStringLiteral("Automatic (Box Array)")},
                 model_.deck.particles.mode == coollbm::particle_advection::Mode::Automatic ? 1 : 0, [this, commit](int idx) {
                     SimulationModel next = model_;
                     next.deck.particles.mode = (idx == 1) ? coollbm::particle_advection::Mode::Automatic : coollbm::particle_advection::Mode::Prescribed;
                     commit(next, QStringLiteral("Change Particle Mode"), false);
                 });
        addCombo(QStringLiteral("Time Integrator"), {QStringLiteral("Euler"), QStringLiteral("Heun RK2"), QStringLiteral("RK4"), QStringLiteral("RK6")},
                 static_cast<int>(model_.deck.particles.integrator), [this, commit](int idx) {
                     SimulationModel next = model_;
                     next.deck.particles.integrator = static_cast<coollbm::particle_advection::Integrator>(idx);
                     commit(next, QStringLiteral("Change Particle Integrator"), false);
                 });
        addFile(QStringLiteral("Seed File"), QString::fromStdString(model_.deck.particles.particle_file.generic_string()),
                QStringLiteral("Seed Files (*.txt *.csv);;All (*.*)"), [this, commit](const QString& p) {
                    SimulationModel next = model_; next.deck.particles.particle_file = p.toStdString(); commit(next, QStringLiteral("Set Particle Seed File"), false);
                });
        addOptionalDouble(QStringLiteral("Release Time"), model_.deck.particles.release_time_s, 0.0, 0.0, 1e7, 4, QStringLiteral("s"), [this, commit](auto opt) {
            SimulationModel next = model_; next.deck.particles.release_time_s = opt; commit(next, QStringLiteral("Edit Particle Release Time"), false);
        });
        addOptionalDouble(QStringLiteral("Release Interval"), model_.deck.particles.release_interval_s, 0.25, 1e-6, 1e7, 4, QStringLiteral("s"), [this, commit](auto opt) {
            SimulationModel next = model_; next.deck.particles.release_interval_s = opt; commit(next, QStringLiteral("Edit Particle Release Interval"), false);
        });
        addOptionalDouble(QStringLiteral("Particle Lifetime"), model_.deck.particles.lifetime_s, 10.0, 1e-6, 1e7, 4, QStringLiteral("s"), [this, commit](auto opt) {
            SimulationModel next = model_; next.deck.particles.lifetime_s = opt; commit(next, QStringLiteral("Edit Particle Lifetime"), false);
        });
        addOptionalDouble(QStringLiteral("Output Interval"), model_.deck.particles.output_interval_s, 0.5, 1e-6, 1e7, 4, QStringLiteral("s"), [this, commit](auto opt) {
            SimulationModel next = model_; next.deck.particles.output_interval_s = opt; commit(next, QStringLiteral("Edit Particle Output Interval"), false);
        });
        addInt(QStringLiteral("Max Active Particles"), static_cast<int>(qMin<std::uint64_t>(model_.deck.particles.max_particles, 50000000ULL)), 1, 50000000, QString(), [this, commit](int v) {
            SimulationModel next = model_; next.deck.particles.max_particles = static_cast<std::uint64_t>(v); commit(next, QStringLiteral("Edit Max Particles"), false);
        });
        addSection(QStringLiteral("Automatic Injector Bounds"));
        addVec3(QStringLiteral("Box Min"), model_.deck.particles.automatic_min_m.value_or(std::array<double, 3>{0.0, 0.0, 0.0}), 4, [this, commit](auto v) {
            SimulationModel next = model_; next.deck.particles.automatic_min_m = v; commit(next, QStringLiteral("Edit Auto Particle Min"), false);
        });
        addVec3(QStringLiteral("Box Max"), model_.deck.particles.automatic_max_m.value_or(std::array<double, 3>{1.0, 1.0, 1.0}), 4, [this, commit](auto v) {
            SimulationModel next = model_; next.deck.particles.automatic_max_m = v; commit(next, QStringLiteral("Edit Auto Particle Max"), false);
        });
        addVec3(QStringLiteral("Spacing"), model_.deck.particles.automatic_spacing_m.value_or(std::array<double, 3>{0.1, 0.1, 0.1}), 4, [this, commit](auto v) {
            SimulationModel next = model_; next.deck.particles.automatic_spacing_m = v; commit(next, QStringLiteral("Edit Auto Particle Spacing"), false);
        });
        return;
    }

    if (nodeKey == QStringLiteral("solver.output")) {
        resetGrid(QStringLiteral("Auto-Save & Export"));
        addSection(QStringLiteral("Auto-Save & Result Export"));
        addText(QStringLiteral("Directory"), QString::fromStdString(model_.deck.output_dir), [this, commit](const QString& v) {
            SimulationModel next = model_; next.deck.output_dir = v.trimmed().toStdString(); commit(next, QStringLiteral("Edit Output Dir"), false);
        });
        addText(QStringLiteral("Filename Prefix"), QString::fromStdString(model_.deck.output_prefix), [this, commit](const QString& v) {
            SimulationModel next = model_; next.deck.output_prefix = v.trimmed().toStdString(); commit(next, QStringLiteral("Edit Output Prefix"), false);
        });
        addBool(QStringLiteral("Legacy VTK (.vtk)"), model_.deck.output_vtk, [this, commit](bool on) {
            SimulationModel next = model_; next.deck.output_vtk = on; commit(next, QStringLiteral("Toggle VTK Output"), false);
        });
        addBool(QStringLiteral("VTKHDF (.vtkhdf)"), model_.deck.output_vtkhdf, [this, commit](bool on) {
            SimulationModel next = model_; next.deck.output_vtkhdf = on; commit(next, QStringLiteral("Toggle VTKHDF Output"), false);
        });
        addBool(QStringLiteral("NetCDF (.nc)"), model_.deck.output_netcdf, [this, commit](bool on) {
            SimulationModel next = model_; next.deck.output_netcdf = on; commit(next, QStringLiteral("Toggle NetCDF Output"), false);
        });
        addBool(QStringLiteral("Raw VTK"), model_.deck.output_raw_vtk, [this, commit](bool on) {
            SimulationModel next = model_; next.deck.output_raw_vtk = on; commit(next, QStringLiteral("Toggle Raw VTK"), false);
        });
        addInt(QStringLiteral("Unsteady Interval"), static_cast<int>(model_.deck.unsteady_interval), 0, 100000000, QStringLiteral("steps"), [this, commit](int v) {
            SimulationModel next = model_; next.deck.unsteady_interval = static_cast<std::uint64_t>(v); commit(next, QStringLiteral("Edit Unsteady Interval"), false);
        });
        addInt(QStringLiteral("Unsteady Start Step"), static_cast<int>(model_.deck.unsteady_start_step), 0, 100000000, QStringLiteral("steps"), [this, commit](int v) {
            SimulationModel next = model_; next.deck.unsteady_start_step = static_cast<std::uint64_t>(v); commit(next, QStringLiteral("Edit Unsteady Start"), false);
        });
        return;
    }

    if (nodeKey == QStringLiteral("derived.root")) {
        resetGrid(QStringLiteral("Derived Parts"));
        addSection(QStringLiteral("Create Derived Part"));
        addAction(QStringLiteral("Section"), QStringLiteral("New Plane Section"), [this]() { emit addDerivedPartRequested(QStringLiteral("Plane Section")); });
        addAction(QStringLiteral("Clip"), QStringLiteral("New Clip"), [this]() { emit addDerivedPartRequested(QStringLiteral("Clip")); });
        addAction(QStringLiteral("Threshold"), QStringLiteral("New Box Threshold"), [this]() { emit addDerivedPartRequested(QStringLiteral("Box Threshold")); });
        addAction(QStringLiteral("Isosurface"), QStringLiteral("New Isosurface"), [this]() { emit addDerivedPartRequested(QStringLiteral("Isosurface")); });
        addAction(QStringLiteral("Streamline"), QStringLiteral("New Streamline"), [this]() { emit addDerivedPartRequested(QStringLiteral("Streamline")); });
        addAction(QStringLiteral("Point Probe"), QStringLiteral("New Point Probe"), [this]() { emit addProbeRequested(false); });
        addAction(QStringLiteral("Line Probe"), QStringLiteral("New Line Probe"), [this]() { emit addProbeRequested(true); });
        return;
    }

    if (nodeKey.startsWith(QStringLiteral("derived.item:"))) {
        const QString id = nodeKey.mid(13);
        const auto* dp = model_.findDerivedPart(id);
        if (dp) {
            resetGrid(dp->name);
            addSection(derivedPartKindName(dp->kind));
            addText(QStringLiteral("Name"), dp->name, [this, id, commit](const QString& v) {
                SimulationModel next = model_;
                if (auto* p = next.findDerivedPart(id)) p->name = v.trimmed();
                commit(next, QStringLiteral("Rename Derived Part"), true);
            });
            if (dp->kind == DerivedPartKind::PlaneSection || dp->kind == DerivedPartKind::Clip) {
                addVec3(QStringLiteral("Origin (x, y, z)"), dp->planeOrigin, 5, [this, id, commit](auto v) {
                    SimulationModel next = model_; if (auto* p = next.findDerivedPart(id)) p->planeOrigin = v; commit(next, QStringLiteral("Move Plane Origin"), true);
                });
                addVec3(QStringLiteral("Normal (nx, ny, nz)"), dp->planeNormal, 4, [this, id, commit](auto v) {
                    SimulationModel next = model_; if (auto* p = next.findDerivedPart(id)) p->planeNormal = v; commit(next, QStringLiteral("Rotate Plane Normal"), true);
                });
                if (dp->kind == DerivedPartKind::PlaneSection) {
                    addBool(QStringLiteral("Interactive Plane Gizmo"), dp->interactivePlane, [this, id, commit](bool on) {
                        SimulationModel next = model_; if (auto* p = next.findDerivedPart(id)) p->interactivePlane = on; commit(next, QStringLiteral("Toggle Plane Gizmo"), true);
                    });
                } else {
                    addBool(QStringLiteral("Invert Clip Side"), dp->clipInvert, [this, id, commit](bool on) {
                        SimulationModel next = model_; if (auto* p = next.findDerivedPart(id)) p->clipInvert = on; commit(next, QStringLiteral("Invert Clip"), true);
                    });
                }
            } else if (dp->kind == DerivedPartKind::BoxThreshold) {
                addVec3(QStringLiteral("Box Min"), dp->boxMin, 5, [this, id, commit](auto v) {
                    SimulationModel next = model_; if (auto* p = next.findDerivedPart(id)) p->boxMin = v; commit(next, QStringLiteral("Edit Box Min"), true);
                });
                addVec3(QStringLiteral("Box Max"), dp->boxMax, 5, [this, id, commit](auto v) {
                    SimulationModel next = model_; if (auto* p = next.findDerivedPart(id)) p->boxMax = v; commit(next, QStringLiteral("Edit Box Max"), true);
                });
            } else if (dp->kind == DerivedPartKind::Isosurface) {
                addEditableCombo(QStringLiteral("Scalar Field Function"), allFieldFunctionNames(), dp->isoField, [this, id, commit](const QString& f) {
                    SimulationModel next = model_; if (auto* p = next.findDerivedPart(id)) p->isoField = f; commit(next, QStringLiteral("Change Isosurface Field"), true);
                });
                addCombo(QStringLiteral("Component"), {QStringLiteral("Magnitude"), QStringLiteral("X"), QStringLiteral("Y"), QStringLiteral("Z")},
                         qBound(0, dp->isoComponent + 1, 3), [this, id, commit](int idx) {
                             SimulationModel next = model_; if (auto* p = next.findDerivedPart(id)) p->isoComponent = idx - 1; commit(next, QStringLiteral("Change Iso Component"), true);
                         });
                addBool(QStringLiteral("Auto P90 Value"), dp->autoP90Iso, [this, id, commit](bool on) {
                    SimulationModel next = model_; if (auto* p = next.findDerivedPart(id)) p->autoP90Iso = on; commit(next, QStringLiteral("Toggle Auto Iso"), true);
                });
                QStringList vals;
                for (double v : dp->isoValues) vals << QString::number(v, 'g', 5);
                addText(QStringLiteral("Iso Values"), vals.join(QStringLiteral(", ")), [this, id, commit](const QString& txt) {
                    SimulationModel next = model_;
                    if (auto* p = next.findDerivedPart(id)) {
                        p->isoValues.clear();
                        for (const QString& tok : txt.split(',', Qt::SkipEmptyParts)) {
                            bool ok = false; const double v = tok.trimmed().toDouble(&ok);
                            if (ok) p->isoValues.append(v);
                        }
                        if (!p->isoValues.isEmpty()) p->autoP90Iso = false;
                    }
                    commit(next, QStringLiteral("Edit Iso Values"), true);
                });
            } else if (dp->kind == DerivedPartKind::StreamlinePart) {
                addEditableCombo(QStringLiteral("Vector Field"), allFieldFunctionNames(), dp->vectorField, [this, id, commit](const QString& f) {
                    SimulationModel next = model_; if (auto* p = next.findDerivedPart(id)) p->vectorField = f; commit(next, QStringLiteral("Change Streamline Vector"), true);
                });
                addVec3(QStringLiteral("Seed Line Start"), dp->seedStart, 5, [this, id, commit](auto v) {
                    SimulationModel next = model_; if (auto* p = next.findDerivedPart(id)) p->seedStart = v; commit(next, QStringLiteral("Edit Seed Start"), true);
                });
                addVec3(QStringLiteral("Seed Line End"), dp->seedEnd, 5, [this, id, commit](auto v) {
                    SimulationModel next = model_; if (auto* p = next.findDerivedPart(id)) p->seedEnd = v; commit(next, QStringLiteral("Edit Seed End"), true);
                });
                addInt(QStringLiteral("Seed Resolution"), dp->seedCount, 2, 512, QString(), [this, id, commit](int v) {
                    SimulationModel next = model_; if (auto* p = next.findDerivedPart(id)) p->seedCount = v; commit(next, QStringLiteral("Edit Seed Count"), true);
                });
                addCombo(QStringLiteral("Integration Direction"), {QStringLiteral("Both"), QStringLiteral("Forward"), QStringLiteral("Backward")},
                         dp->integrationDirection, [this, id, commit](int idx) {
                             SimulationModel next = model_; if (auto* p = next.findDerivedPart(id)) p->integrationDirection = idx; commit(next, QStringLiteral("Change Streamline Direction"), true);
                         });
                addDouble(QStringLiteral("Max Propagation (0=Auto)"), dp->maxPropagation, 0.0, 1e6, 4, 0.5, lenUnit, [this, id, commit](double v) {
                    SimulationModel next = model_; if (auto* p = next.findDerivedPart(id)) p->maxPropagation = v; commit(next, QStringLiteral("Edit Max Propagation"), true);
                });
            }
            addAction(QStringLiteral("Delete Part"), QStringLiteral("Delete"), [this, id]() { emit removeDerivedPartRequested(id); });
        }
        return;
    }

    if (nodeKey.startsWith(QStringLiteral("probes.item:"))) {
        const int idx = nodeKey.mid(12).toInt();
        if (idx >= 0 && idx < static_cast<int>(model_.deck.probes.size())) {
            const auto& pr = model_.deck.probes[static_cast<std::size_t>(idx)];
            resetGrid(QString::fromStdString(pr.name));
            addSection(pr.is_line ? QStringLiteral("Line Probe") : QStringLiteral("Point Probe"));
            addText(QStringLiteral("Name"), QString::fromStdString(pr.name), [this, idx, commit](const QString& v) {
                SimulationModel next = model_; next.deck.probes[static_cast<std::size_t>(idx)].name = v.trimmed().toStdString(); commit(next, QStringLiteral("Rename Probe"), true);
            });
            if (!pr.is_line) {
                addVec3(QStringLiteral("Position"), pr.position, 5, [this, idx, commit](auto v) {
                    SimulationModel next = model_; next.deck.probes[static_cast<std::size_t>(idx)].position = v; commit(next, QStringLiteral("Move Point Probe"), true);
                });
            } else {
                addVec3(QStringLiteral("Start"), pr.start, 5, [this, idx, commit](auto v) {
                    SimulationModel next = model_; next.deck.probes[static_cast<std::size_t>(idx)].start = v; commit(next, QStringLiteral("Move Line Probe Start"), true);
                });
                addVec3(QStringLiteral("End"), pr.end, 5, [this, idx, commit](auto v) {
                    SimulationModel next = model_; next.deck.probes[static_cast<std::size_t>(idx)].end = v; commit(next, QStringLiteral("Move Line Probe End"), true);
                });
                addInt(QStringLiteral("Sample Points"), static_cast<int>(pr.count), 2, 4096, QString(), [this, idx, commit](int v) {
                    SimulationModel next = model_; next.deck.probes[static_cast<std::size_t>(idx)].count = static_cast<std::uint32_t>(v); commit(next, QStringLiteral("Edit Probe Count"), false);
                });
            }
            addInt(QStringLiteral("Sampling Interval"), static_cast<int>(pr.interval), 1, 10000000, QStringLiteral("steps"), [this, idx, commit](int v) {
                SimulationModel next = model_; next.deck.probes[static_cast<std::size_t>(idx)].interval = static_cast<std::uint64_t>(v); commit(next, QStringLiteral("Edit Probe Interval"), false);
            });
            addAction(QStringLiteral("Remove Probe"), QStringLiteral("Delete"), [this, idx]() { emit removeProbeRequested(idx); });
        }
        return;
    }

    if (nodeKey == QStringLiteral("scenes.root")) {
        resetGrid(QStringLiteral("Scenes"));
        addSection(QStringLiteral("Create Scene"));
        addAction(QStringLiteral("Geometry"), QStringLiteral("New Geometry Scene"), [this]() { emit newSceneRequested(QStringLiteral("Geometry")); });
        addAction(QStringLiteral("Scalar"), QStringLiteral("New Scalar Scene"), [this]() { emit newSceneRequested(QStringLiteral("Scalar")); });
        addAction(QStringLiteral("Vector"), QStringLiteral("New Vector Scene"), [this]() { emit newSceneRequested(QStringLiteral("Vector")); });
        addAction(QStringLiteral("Empty"), QStringLiteral("New Empty Scene"), [this]() { emit newSceneRequested(QStringLiteral("Empty")); });
        return;
    }

    if (nodeKey.startsWith(QStringLiteral("scene.item:")) || nodeKey.startsWith(QStringLiteral("scene.displayers:"))) {
        const QString scId = nodeKey.section(':', 1, 1);
        const auto* sc = model_.findScene(scId);
        if (sc) {
            resetGrid(sc->name);
            addSection(QStringLiteral("Scene"));
            addText(QStringLiteral("Name"), sc->name, [this, scId, commit](const QString& v) {
                SimulationModel next = model_; if (auto* s = next.findScene(scId)) s->name = v.trimmed(); commit(next, QStringLiteral("Rename Scene"), false);
            });
            addAction(QStringLiteral("Viewport"), QStringLiteral("Open / Focus Scene Tab"), [this, scId]() { emit openSceneRequested(scId); });
            addSection(QStringLiteral("Add Displayer"));
            for (const QString& dk : {QStringLiteral("Outline"), QStringLiteral("Geometry"), QStringLiteral("Scalar"),
                                      QStringLiteral("Vector"), QStringLiteral("Streamline"), QStringLiteral("Surface LIC"),
                                      QStringLiteral("Volume"), QStringLiteral("Particle")}) {
                addAction(dk, QStringLiteral("Add %1 Displayer").arg(dk), [this, scId, dk]() { emit addDisplayerRequested(scId, dk); });
            }
            addAction(QStringLiteral("Remove Scene"), QStringLiteral("Delete Scene"), [this, scId]() { emit deleteSceneRequested(scId); });
        }
        return;
    }

    if (nodeKey.startsWith(QStringLiteral("scene.attrs:"))) {
        const QString scId = nodeKey.mid(12);
        const auto* sc = model_.findScene(scId);
        if (sc) {
            resetGrid(sc->name + QStringLiteral(" / Attributes"));
            addSection(QStringLiteral("Background & Viewport"));
            addBool(QStringLiteral("Gradient Background"), sc->attributes.useGradientBackground, [this, scId, commit](bool on) {
                SimulationModel next = model_; if (auto* s = next.findScene(scId)) s->attributes.useGradientBackground = on; commit(next, QStringLiteral("Toggle Gradient Background"), true);
            });
            addColor(QStringLiteral("Background Top"), sc->attributes.backgroundTop, [this, scId, commit](const QColor& c) {
                SimulationModel next = model_; if (auto* s = next.findScene(scId)) s->attributes.backgroundTop = c; commit(next, QStringLiteral("Edit Background Top"), true);
            });
            addColor(QStringLiteral("Background Bottom"), sc->attributes.backgroundBottom, [this, scId, commit](const QColor& c) {
                SimulationModel next = model_; if (auto* s = next.findScene(scId)) s->attributes.backgroundBottom = c; commit(next, QStringLiteral("Edit Background Bottom"), true);
            });
            addBool(QStringLiteral("Orientation Axes"), sc->attributes.showOrientationAxes, [this, scId, commit](bool on) {
                SimulationModel next = model_; if (auto* s = next.findScene(scId)) s->attributes.showOrientationAxes = on; commit(next, QStringLiteral("Toggle Axes"), true);
            });
            addSection(QStringLiteral("Lighting & PBR"));
            const QStringList rigs = {QStringLiteral("Headlight"), QStringLiteral("SceneLight"), QStringLiteral("Directional")};
            addCombo(QStringLiteral("Lighting Rig"), rigs, qMax(0, rigs.indexOf(sc->attributes.lightingMode)), [this, scId, rigs, commit](int idx) {
                SimulationModel next = model_; if (auto* s = next.findScene(scId)) s->attributes.lightingMode = rigs[idx]; commit(next, QStringLiteral("Change Lighting Rig"), true);
            });
            addDouble(QStringLiteral("PBR Metallic"), sc->attributes.pbrMetallic, 0.0, 1.0, 2, 0.05, QString(), [this, scId, commit](double v) {
                SimulationModel next = model_; if (auto* s = next.findScene(scId)) s->attributes.pbrMetallic = v; commit(next, QStringLiteral("Edit Metallic"), true);
            });
            addDouble(QStringLiteral("PBR Roughness"), sc->attributes.pbrRoughness, 0.05, 1.0, 2, 0.05, QString(), [this, scId, commit](double v) {
                SimulationModel next = model_; if (auto* s = next.findScene(scId)) s->attributes.pbrRoughness = v; commit(next, QStringLiteral("Edit Roughness"), true);
            });
            addSection(QStringLiteral("Ray Tracing (OSPRay + OIDN)"));
            addBool(QStringLiteral("Enable OSPRay Pathtracer"), sc->attributes.osprayEnabled, [this, scId, commit](bool on) {
                SimulationModel next = model_; if (auto* s = next.findScene(scId)) s->attributes.osprayEnabled = on; commit(next, QStringLiteral("Toggle OSPRay"), true);
            });
            addInt(QStringLiteral("Samples Per Pixel"), sc->attributes.ospraySamples, 1, 128, QString(), [this, scId, commit](int v) {
                SimulationModel next = model_; if (auto* s = next.findScene(scId)) s->attributes.ospraySamples = v; commit(next, QStringLiteral("Edit OSPRay SPP"), true);
            });
            addBool(QStringLiteral("Intel OIDN Denoiser"), sc->attributes.osprayDenoiser, [this, scId, commit](bool on) {
                SimulationModel next = model_; if (auto* s = next.findScene(scId)) s->attributes.osprayDenoiser = on; commit(next, QStringLiteral("Toggle OIDN"), true);
            });
        }
        return;
    }

    if (nodeKey.startsWith(QStringLiteral("displayer.item:"))) {
        const QString scId = nodeKey.section(':', 1, 1);
        const QString dId = nodeKey.section(':', 2, 2);
        const auto* sc = model_.findScene(scId);
        const DisplayerSpec* disp = nullptr;
        if (sc) {
            for (const auto& d : sc->displayers) {
                if (d.id == dId) { disp = &d; break; }
            }
        }
        if (disp) {
            resetGrid(disp->name);
            addSection(displayerKindName(disp->kind) + QStringLiteral(" Displayer"));
            addText(QStringLiteral("Name"), disp->name, [this, scId, dId, commit](const QString& v) {
                SimulationModel next = model_;
                if (auto* s = next.findScene(scId)) {
                    for (auto& d : s->displayers) if (d.id == dId) d.name = v.trimmed();
                }
                commit(next, QStringLiteral("Rename Displayer"), false);
            });
            addBool(QStringLiteral("Visible"), disp->visible, [this, scId, dId, commit](bool on) {
                SimulationModel next = model_;
                if (auto* s = next.findScene(scId)) {
                    for (auto& d : s->displayers) if (d.id == dId) d.visible = on;
                }
                commit(next, QStringLiteral("Toggle Displayer"), true);
            });
            addAction(QStringLiteral("Parts"), formatPartRefsSummary(disp->partRefs), [this, scId, dId, refs = disp->partRefs, commit]() {
                PartPickerDialog dlg(model_, refs, this);
                if (dlg.exec() == QDialog::Accepted) {
                    SimulationModel next = model_;
                    if (auto* s = next.findScene(scId)) {
                        for (auto& d : s->displayers) if (d.id == dId) d.partRefs = dlg.selectedPartRefs();
                    }
                    commit(next, QStringLiteral("Select Displayer Parts"), true);
                }
            });
            addCombo(QStringLiteral("Representation"),
                     {QStringLiteral("Surface"), QStringLiteral("Wireframe"), QStringLiteral("Surface With Edges"), QStringLiteral("Points")},
                     static_cast<int>(disp->representation), [this, scId, dId, commit](int idx) {
                         SimulationModel next = model_;
                         if (auto* s = next.findScene(scId)) {
                             for (auto& d : s->displayers) if (d.id == dId) d.representation = static_cast<SurfaceRepresentation>(idx);
                         }
                         commit(next, QStringLiteral("Change Representation"), true);
                     });
            addDouble(QStringLiteral("Opacity"), disp->opacity, 0.02, 1.0, 2, 0.05, QString(), [this, scId, dId, commit](double v) {
                SimulationModel next = model_;
                if (auto* s = next.findScene(scId)) {
                    for (auto& d : s->displayers) if (d.id == dId) d.opacity = v;
                }
                commit(next, QStringLiteral("Edit Displayer Opacity"), true);
            });

            if (disp->kind == DisplayerKind::Geometry) {
                addBool(QStringLiteral("Color By Boundary Type"), disp->colorByBoundaryType, [this, scId, dId, commit](bool on) {
                    SimulationModel next = model_;
                    if (auto* s = next.findScene(scId)) for (auto& d : s->displayers) if (d.id == dId) d.colorByBoundaryType = on;
                    commit(next, QStringLiteral("Toggle Boundary Color"), true);
                });
                addColor(QStringLiteral("Solid Color"), disp->solidColor, [this, scId, dId, commit](const QColor& c) {
                    SimulationModel next = model_;
                    if (auto* s = next.findScene(scId)) for (auto& d : s->displayers) if (d.id == dId) d.solidColor = c;
                    commit(next, QStringLiteral("Edit Geometry Color"), true);
                });
            } else if (disp->kind != DisplayerKind::Outline) {
                addSection(QStringLiteral("Field & Color Map"));
                addEditableCombo(QStringLiteral("Field Function"), allFieldFunctionNames(), disp->fieldFunction, [this, scId, dId, commit](const QString& f) {
                    SimulationModel next = model_;
                    if (auto* s = next.findScene(scId)) for (auto& d : s->displayers) if (d.id == dId) d.fieldFunction = f;
                    commit(next, QStringLiteral("Change Field Function"), true);
                });
                addCombo(QStringLiteral("Component"), {QStringLiteral("Magnitude"), QStringLiteral("X"), QStringLiteral("Y"), QStringLiteral("Z")},
                         qBound(0, disp->component + 1, 3), [this, scId, dId, commit](int idx) {
                             SimulationModel next = model_;
                             if (auto* s = next.findScene(scId)) for (auto& d : s->displayers) if (d.id == dId) d.component = idx - 1;
                             commit(next, QStringLiteral("Change Component"), true);
                         });
                addColorMap(QStringLiteral("Color Map"), disp->colorMap, [this, scId, dId, commit](const QString& cm) {
                    SimulationModel next = model_;
                    if (auto* s = next.findScene(scId)) for (auto& d : s->displayers) if (d.id == dId) d.colorMap = cm;
                    commit(next, QStringLiteral("Change Color Map"), true);
                });
                addBool(QStringLiteral("Invert Color Map"), disp->invertColorMap, [this, scId, dId, commit](bool on) {
                    SimulationModel next = model_;
                    if (auto* s = next.findScene(scId)) for (auto& d : s->displayers) if (d.id == dId) d.invertColorMap = on;
                    commit(next, QStringLiteral("Invert Color Map"), true);
                });
                addBool(QStringLiteral("Auto Range"), disp->autoRange, [this, scId, dId, commit](bool on) {
                    SimulationModel next = model_;
                    if (auto* s = next.findScene(scId)) for (auto& d : s->displayers) if (d.id == dId) d.autoRange = on;
                    commit(next, QStringLiteral("Toggle Auto Range"), true);
                });
                addDouble(QStringLiteral("Min"), disp->rangeMin, -1e9, 1e9, 4, 0.1, QString(), [this, scId, dId, commit](double v) {
                    SimulationModel next = model_;
                    if (auto* s = next.findScene(scId)) for (auto& d : s->displayers) if (d.id == dId) { d.rangeMin = v; d.autoRange = false; }
                    commit(next, QStringLiteral("Edit Range Min"), true);
                });
                addDouble(QStringLiteral("Max"), disp->rangeMax, -1e9, 1e9, 4, 0.1, QString(), [this, scId, dId, commit](double v) {
                    SimulationModel next = model_;
                    if (auto* s = next.findScene(scId)) for (auto& d : s->displayers) if (d.id == dId) { d.rangeMax = v; d.autoRange = false; }
                    commit(next, QStringLiteral("Edit Range Max"), true);
                });
                addBool(QStringLiteral("Banded Contours"), disp->bandedContour, [this, scId, dId, commit](bool on) {
                    SimulationModel next = model_;
                    if (auto* s = next.findScene(scId)) for (auto& d : s->displayers) if (d.id == dId) d.bandedContour = on;
                    commit(next, QStringLiteral("Toggle Banded Contours"), true);
                });
                addInt(QStringLiteral("Contour Levels"), disp->contourLevels, 2, 128, QString(), [this, scId, dId, commit](int v) {
                    SimulationModel next = model_;
                    if (auto* s = next.findScene(scId)) for (auto& d : s->displayers) if (d.id == dId) d.contourLevels = v;
                    commit(next, QStringLiteral("Edit Contour Levels"), true);
                });
                addBool(QStringLiteral("Show Color Bar"), disp->showColorBar, [this, scId, dId, commit](bool on) {
                    SimulationModel next = model_;
                    if (auto* s = next.findScene(scId)) for (auto& d : s->displayers) if (d.id == dId) d.showColorBar = on;
                    commit(next, QStringLiteral("Toggle Color Bar"), true);
                });

                if (disp->kind == DisplayerKind::Vector) {
                    addDouble(QStringLiteral("Glyph Scale"), disp->glyphScale, 0.05, 50.0, 2, 0.1, QString(), [this, scId, dId, commit](double v) {
                        SimulationModel next = model_; if (auto* s = next.findScene(scId)) for (auto& d : s->displayers) if (d.id == dId) d.glyphScale = v; commit(next, QStringLiteral("Edit Glyph Scale"), true);
                    });
                    addInt(QStringLiteral("Sampling Stride"), disp->glyphStride, 1, 256, QString(), [this, scId, dId, commit](int v) {
                        SimulationModel next = model_; if (auto* s = next.findScene(scId)) for (auto& d : s->displayers) if (d.id == dId) d.glyphStride = v; commit(next, QStringLiteral("Edit Glyph Stride"), true);
                    });
                } else if (disp->kind == DisplayerKind::Streamline) {
                    addDouble(QStringLiteral("Tube Radius (0=Auto)"), disp->tubeRadius, 0.0, 10.0, 5, 0.005, lenUnit, [this, scId, dId, commit](double v) {
                        SimulationModel next = model_; if (auto* s = next.findScene(scId)) for (auto& d : s->displayers) if (d.id == dId) d.tubeRadius = v; commit(next, QStringLiteral("Edit Tube Radius"), true);
                    });
                } else if (disp->kind == DisplayerKind::SurfaceLic) {
                    addInt(QStringLiteral("LIC Integration Steps"), disp->licSteps, 4, 100, QString(), [this, scId, dId, commit](int v) {
                        SimulationModel next = model_; if (auto* s = next.findScene(scId)) for (auto& d : s->displayers) if (d.id == dId) d.licSteps = v; commit(next, QStringLiteral("Edit LIC Steps"), true);
                    });
                    addDouble(QStringLiteral("LIC Step Size"), disp->licStepSize, 0.1, 5.0, 2, 0.1, QString(), [this, scId, dId, commit](double v) {
                        SimulationModel next = model_; if (auto* s = next.findScene(scId)) for (auto& d : s->displayers) if (d.id == dId) d.licStepSize = v; commit(next, QStringLiteral("Edit LIC Step Size"), true);
                    });
                } else if (disp->kind == DisplayerKind::Volume) {
                    addDouble(QStringLiteral("Volume Opacity Scale"), disp->volumeOpacityScale, 0.02, 1.0, 2, 0.05, QString(), [this, scId, dId, commit](double v) {
                        SimulationModel next = model_; if (auto* s = next.findScene(scId)) for (auto& d : s->displayers) if (d.id == dId) d.volumeOpacityScale = v; commit(next, QStringLiteral("Edit Volume Opacity"), true);
                    });
                } else if (disp->kind == DisplayerKind::Particle) {
                    addDouble(QStringLiteral("Particle Size"), disp->particlePointSize, 1.0, 24.0, 1, 0.5, QStringLiteral("px"), [this, scId, dId, commit](double v) {
                        SimulationModel next = model_; if (auto* s = next.findScene(scId)) for (auto& d : s->displayers) if (d.id == dId) d.particlePointSize = v; commit(next, QStringLiteral("Edit Particle Size"), true);
                    });
                }
            }
            addAction(QStringLiteral("Delete Displayer"), QStringLiteral("Delete"), [this, scId, dId]() { emit removeDisplayerRequested(scId, dId); });
        }
        return;
    }

    if (nodeKey.startsWith(QStringLiteral("plot.item:"))) {
        const QString pid = nodeKey.mid(10);
        const auto* pl = model_.findPlot(pid);
        if (pl) {
            resetGrid(pl->name);
            addSection(plotKindName(pl->kind));
            addText(QStringLiteral("Title"), pl->name, [this, pid, commit](const QString& v) {
                SimulationModel next = model_; if (auto* p = next.findPlot(pid)) p->name = v.trimmed(); commit(next, QStringLiteral("Rename Plot"), false);
            });
            addBool(QStringLiteral("Log10 Y-Axis"), pl->logScaleY, [this, pid, commit](bool on) {
                SimulationModel next = model_; if (auto* p = next.findPlot(pid)) p->logScaleY = on; commit(next, QStringLiteral("Toggle Log Y"), false);
            });
            addAction(QStringLiteral("Display"), QStringLiteral("Open Plot Tab"), [this, pid]() { emit openPlotRequested(pid); });
        }
        return;
    }

    if (nodeKey == QStringLiteral("tools.fieldfunctions")) {
        resetGrid(QStringLiteral("Field Functions"));
        addSection(QStringLiteral("Solver Output Fields"));
        addReadOnly(QStringLiteral("velocity"), QStringLiteral("Vector [u, v, w] (Magnitude, X, Y, Z)"));
        addReadOnly(QStringLiteral("rho"), QStringLiteral("Scalar fluid density"));
        addReadOnly(QStringLiteral("temperature"), QStringLiteral("Scalar temperature (when Thermal enabled)"));
        addReadOnly(QStringLiteral("flags"), QStringLiteral("Cell classification mask"));
        addSection(QStringLiteral("Derived Field Functions (On-the-Fly VTK)"));
        addReadOnly(QStringLiteral("Vorticity"), QStringLiteral("Curl(u) vector & magnitude via vtkGradientFilter"));
        addReadOnly(QStringLiteral("Q-Criterion"), QStringLiteral("Second invariant Q of velocity gradient tensor"));
        addReadOnly(QStringLiteral("Divergence"), QStringLiteral("Div(u) compressibility check"));
        return;
    }

    if (nodeKey == QStringLiteral("tools.colormaps")) {
        resetGrid(QStringLiteral("Color Maps"));
        addSection(QStringLiteral("Catalog"));
        addReadOnly(QStringLiteral("Available Maps"), QString::number(ColorMapCatalog::instance().names().size()));
        addAction(QStringLiteral("External Catalog"), QStringLiteral("Import ParaView ColorMaps.json..."), [this]() { emit importColorMapRequested(); });
        return;
    }

    if (nodeKey == QStringLiteral("tools.views") || nodeKey.startsWith(QStringLiteral("scene.view:"))) {
        resetGrid(QStringLiteral("Camera Views"));
        addSection(QStringLiteral("Saved Views"));
        addAction(QStringLiteral("Capture Active"), QStringLiteral("Save Current Camera View"), [this]() {
            emit captureCameraPresetRequested(QStringLiteral("View %1").arg(model_.cameraPresets.size() + 1));
        });
        for (int i = 0; i < model_.cameraPresets.size(); ++i) {
            addAction(model_.cameraPresets[i].name, QStringLiteral("Restore"), [this, i]() { emit applyCameraPresetRequested(i); });
        }
        return;
    }

    if (nodeKey == QStringLiteral("tools.plugins")) {
        resetGrid(QStringLiteral("Plugins & StreamCenter+"));
        addSection(QStringLiteral("SCP-SolverSDK / CoolLBM Discovery"));
        addAction(QStringLiteral("Plugin Scan"), QStringLiteral("Rescan Directories"), [this]() { emit discoverPluginsRequested(); });
        addReadOnly(QStringLiteral("Discovered Tools"), QString::number(discoveredPlugins_.size()));
        for (const auto& pl : discoveredPlugins_) {
            addAction(pl.name, QStringLiteral("Run (%1)").arg(pl.category), [this, pl]() {
                PluginJobSpec job;
                job.id = QUuid::createUuid().toString(QUuid::WithoutBraces);
                job.name = pl.name;
                job.solverName = pl.name;
                job.executablePath = pl.executablePath;
                job.argumentsTemplate = QStringLiteral("--solver-info");
                emit runPluginJobRequested(job);
            });
        }
        return;
    }

    if (nodeKey == QStringLiteral("tools.batch")) {
        resetGrid(QStringLiteral("Design Manager (Parametric Sweep)"));
        addSection(QStringLiteral("Queue (%1 case(s))").arg(model_.batchCases.size()));
        for (const auto& b : model_.batchCases) {
            addReadOnly(b.name, QStringLiteral("%1 = %2 (%3)").arg(b.parameterKey, b.parameterValue, b.status));
        }
        addAction(QStringLiteral("Add Design Point"), QStringLiteral("+ Add Viscosity Sweep Point"), [this, commit]() {
            SimulationModel next = model_;
            ParametricRunItem item;
            item.id = QUuid::createUuid().toString(QUuid::WithoutBraces).left(8);
            item.name = QStringLiteral("Design_%1").arg(next.batchCases.size() + 1);
            item.parameterKey = QStringLiteral("physics.kinematic_viscosity");
            item.parameterValue = QString::number(model_.deck.kinematic_viscosity * (0.5 + 0.5 * (next.batchCases.size() + 1)), 'g', 5);
            next.batchCases.append(item);
            commit(next, QStringLiteral("Add Design Point"), false);
        });
        addAction(QStringLiteral("Execute"), QStringLiteral("Run Parametric Study"), [this]() { emit runParametricBatchRequested(); });
        return;
    }

    if (nodeKey == QStringLiteral("tools.tables") || nodeKey == QStringLiteral("tools.toml") || nodeKey == QStringLiteral("tools.hpc")) {
        resetGrid(nodeKey == QStringLiteral("tools.tables") ? QStringLiteral("Tables")
                                                            : (nodeKey == QStringLiteral("tools.toml") ? QStringLiteral("Deck Source (.coollbm)") : QStringLiteral("HPC Export")));
        if (nodeKey == QStringLiteral("tools.hpc")) {
            addAction(QStringLiteral("Cluster Bundle"), QStringLiteral("Export Slurm / PBS / MPI Bundle..."), [this]() { emit exportHpcRequested(); });
        } else {
            addAction(QStringLiteral("Workspace Tab"), QStringLiteral("Open Tab"), [this, nodeKey]() { emit openToolTabRequested(nodeKey); });
        }
        return;
    }

    if (nodeKey == QStringLiteral("geom.ops")) {
        resetGrid(QStringLiteral("Geometry Operations"));
        addSection(QStringLiteral("Mesh Refinement"));
        addReadOnly(QStringLiteral("Vertical Grid Nesting"), model_.deck.nesting_enabled ? QStringLiteral("Enabled") : QStringLiteral("Disabled"));
        addReadOnly(QStringLiteral("Z Interfaces"), QString::number(model_.deck.nesting_z_interfaces.size()));
        addAction(QStringLiteral("Add Part"), QStringLiteral("+ Import STL Surface Mesh..."), [this]() { emit addGeometryRequested(QStringLiteral("Stl")); });
        return;
    }

    if (nodeKey == QStringLiteral("continua.root")) {
        const SimulationDiagnostics diag = model_.computeDiagnostics();
        resetGrid(QStringLiteral("Continua"));
        addSection(QStringLiteral("Active Continua"));
        addReadOnly(QStringLiteral("Physics 1"), model_.deck.sgs.enabled ? QStringLiteral("LBM + Smagorinsky-Lilly LES") : QStringLiteral("LBM Laminar"));
        addReadOnly(QStringLiteral("Mesh 1"), QStringLiteral("%1 x %2 x %3 (%4 cells)")
                                                   .arg(diag.grid[0]).arg(diag.grid[1]).arg(diag.grid[2])
                                                   .arg(static_cast<qulonglong>(diag.totalNestedCells)));
        addAction(QStringLiteral("Physics 1"), QStringLiteral("Select Models..."), [this]() { emit selectModelsRequested(); });
        return;
    }

    if (nodeKey == QStringLiteral("regions.root") || nodeKey == QStringLiteral("regions.fluid") || nodeKey == QStringLiteral("bc.root")) {
        resetGrid(QStringLiteral("Fluid Region Boundaries"));
        addSection(QStringLiteral("6 Domain Faces"));
        const char* names[6] = {"West (-X)", "East (+X)", "South (-Y)", "North (+Y)", "Bottom (-Z)", "Top (+Z)"};
        auto bname = [](coollbm::generic::BoundaryType t) {
            switch (t) {
            case coollbm::generic::BoundaryType::Periodic: return QStringLiteral("Periodic");
            case coollbm::generic::BoundaryType::Wall:     return QStringLiteral("No-Slip Wall");
            case coollbm::generic::BoundaryType::FreeSlip: return QStringLiteral("Free-Slip");
            case coollbm::generic::BoundaryType::Velocity: return QStringLiteral("Velocity Inlet");
            case coollbm::generic::BoundaryType::Pressure: return QStringLiteral("Pressure Outlet");
            case coollbm::generic::BoundaryType::Open:     return QStringLiteral("Open Outflow");
            }
            return QStringLiteral("Wall");
        };
        for (int f = 0; f < 6; ++f) {
            addReadOnly(QString::fromLatin1(names[f]), bname(model_.deck.faces[f].type));
        }
        return;
    }

    if (nodeKey == QStringLiteral("bc.farfield")) {
        resetGrid(QStringLiteral("Far-Field & Inflow"));
        addReadOnly(QStringLiteral("Buffer Nudging"), model_.deck.buffer_nudging.enabled ? QStringLiteral("Enabled") : QStringLiteral("Disabled"));
        addReadOnly(QStringLiteral("Top Sponge Layer"), model_.deck.top_sponge.enabled ? QStringLiteral("Enabled") : QStringLiteral("Disabled"));
        addReadOnly(QStringLiteral("Von Karman Inlet"), model_.deck.vk_inlet.enable ? QStringLiteral("Enabled") : QStringLiteral("Disabled"));
        return;
    }

    if (nodeKey == QStringLiteral("monitors.root") || nodeKey == QStringLiteral("plots.root")) {
        resetGrid(nodeKey == QStringLiteral("monitors.root") ? QStringLiteral("Monitors") : QStringLiteral("Plots"));
        addSection(QStringLiteral("Configured Plots (%1)").arg(model_.plots.size()));
        for (const auto& pl : model_.plots) {
            addAction(pl.name, QStringLiteral("Open Plot"), [this, id = pl.id]() { emit openPlotRequested(id); });
        }
        addSection(QStringLiteral("Probe Monitors (%1)").arg(model_.deck.probes.size()));
        addAction(QStringLiteral("Point Probe"), QStringLiteral("+ New Point Probe"), [this]() { emit addProbeRequested(false); });
        addAction(QStringLiteral("Line Probe"), QStringLiteral("+ New Line Probe"), [this]() { emit addProbeRequested(true); });
        return;
    }

    if (nodeKey == QStringLiteral("tools.root")) {
        resetGrid(QStringLiteral("Tools"));
        addReadOnly(QStringLiteral("Color Maps"), QStringLiteral("%1 loaded").arg(ColorMapCatalog::instance().names().size()));
        addReadOnly(QStringLiteral("Saved Views"), QString::number(model_.cameraPresets.size()));
        addReadOnly(QStringLiteral("Design Points"), QString::number(model_.batchCases.size()));
        addReadOnly(QStringLiteral("Discovered Plugins"), QString::number(discoveredPlugins_.size()));
        addAction(QStringLiteral("Data Tables"), QStringLiteral("Open Tables Tab"), [this]() { emit openToolTabRequested(QStringLiteral("tools.tables")); });
        addAction(QStringLiteral("Deck Source"), QStringLiteral("Open .coollbm Tab"), [this]() { emit openToolTabRequested(QStringLiteral("tools.toml")); });
        addAction(QStringLiteral("HPC Export"), QStringLiteral("Export Cluster Bundle..."), [this]() { emit exportHpcRequested(); });
        return;
    }

    resetGrid(QStringLiteral("Selection"));
    addReadOnly(QStringLiteral("Node"), nodeKey);
}

} // namespace coollbm::gui
