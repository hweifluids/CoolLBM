#include "PropertyInspectorWidget.hpp"

#include "ui/Dialogs.hpp"
#include "viz/ColorLegendSystem.hpp"
#include "viz/ColorMapCatalog.hpp"
#include "viz/FieldFunctionEngine.hpp"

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
#include <QMouseEvent>
#include <QPainter>
#include <QPainterPath>
#include <QPushButton>
#include <QRegularExpression>
#include <QSpinBox>
#include <QStyleOptionComboBox>
#include <QStylePainter>
#include <QToolButton>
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

// Calm, flat STAR-CCM+ 2602 section band inside the 2-column property grid.
class PropertySectionBanner final : public QWidget {
public:
    explicit PropertySectionBanner(const QString& title, QWidget* parent = nullptr)
        : QWidget(parent), title_(title) {
        setMinimumHeight(21);
    }

protected:
    void paintEvent(QPaintEvent*) override {
        QPainter p(this);
        const QPalette pal = palette();
        const QColor base = pal.color(QPalette::Base);
        const bool dark = base.lightnessF() < 0.45;
        const QColor bg = dark ? QColor(28, 39, 52) : QColor(230, 230, 230);
        const QColor line = dark ? QColor(44, 58, 74) : QColor(210, 210, 210);
        const QColor arrowCol = dark ? QColor(168, 184, 198) : QColor(82, 92, 100);

        p.fillRect(rect(), bg);
        p.setPen(line);
        p.drawLine(0, 0, width() - 1, 0);
        p.drawLine(0, height() - 1, width() - 1, height() - 1);

        // Compact downward disclosure triangle matching STAR-CCM+ 2602 section bars
        p.setRenderHint(QPainter::Antialiasing, true);
        p.setPen(Qt::NoPen);
        p.setBrush(arrowCol);
        const qreal cy = height() * 0.5;
        QPainterPath tri;
        tri.moveTo(6.0, cy - 2.0);
        tri.lineTo(12.0, cy - 2.0);
        tri.lineTo(9.0, cy + 2.2);
        tri.closeSubpath();
        p.drawPath(tri);

        QFont f = font();
        f.setWeight(QFont::Normal);
        p.setFont(f);
        p.setPen(pal.color(QPalette::Text));
        p.drawText(rect().adjusted(16, 0, -6, 0), Qt::AlignVCenter | Qt::AlignLeft, title_);
    }

private:
    QString title_;
};

// Authentic STAR-CCM+ flat inline picker text with clean right-elision & exact 6px inset.
class ElidedPickerTextButton final : public QToolButton {
public:
    explicit ElidedPickerTextButton(const QString& text, QWidget* parent = nullptr)
        : QToolButton(parent), displayText_(text) {
        setObjectName(QStringLiteral("property_picker_text"));
        setAutoRaise(true);
        setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Expanding);
        setCursor(Qt::PointingHandCursor);
        setToolTip(text);
    }

protected:
    void paintEvent(QPaintEvent*) override {
        QPainter p(this);
        if (underMouse() || isDown()) {
            p.fillRect(rect(), palette().color(QPalette::AlternateBase));
        }
        p.setPen(palette().color(QPalette::Text));
        p.setFont(font());
        const QRect tr = rect().adjusted(6, 0, -4, 0);
        const QString elided = fontMetrics().elidedText(displayText_, Qt::ElideRight, qMax(10, tr.width()));
        p.drawText(tr, Qt::AlignVCenter | Qt::AlignLeft, elided);
    }

private:
    QString displayText_;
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
    grid_->horizontalHeader()->setVisible(false);
    grid_->verticalHeader()->setVisible(false);
    grid_->verticalHeader()->setDefaultSectionSize(22);
    grid_->horizontalHeader()->setDefaultAlignment(Qt::AlignLeft | Qt::AlignVCenter);
    grid_->horizontalHeader()->setStretchLastSection(true);
    grid_->horizontalHeader()->setSectionResizeMode(0, QHeaderView::Interactive);
    grid_->setColumnWidth(0, 144);
    grid_->setAlternatingRowColors(false);
    grid_->setSelectionMode(QAbstractItemView::NoSelection);
    grid_->setVerticalScrollMode(QAbstractItemView::ScrollPerPixel);
    grid_->setHorizontalScrollMode(QAbstractItemView::ScrollPerPixel);
    grid_->setTextElideMode(Qt::ElideRight);
    grid_->setShowGrid(true);
    grid_->viewport()->setMouseTracking(true);
    grid_->viewport()->installEventFilter(this);
    root->addWidget(grid_, 1);
}

bool PropertyInspectorWidget::eventFilter(QObject* watched, QEvent* event) {
    if (grid_ && watched == grid_->viewport()) {
        if (event->type() == QEvent::MouseMove) {
            auto* me = static_cast<QMouseEvent*>(event);
            const int x = static_cast<int>(me->position().x());
            if (resizingSplit_) {
                const int maxW = qMax(100, grid_->viewport()->width() - 90);
                const int nextW = qBound(84, resizeStartCol0_ + (x - resizeStartX_), maxW);
                grid_->setColumnWidth(0, nextW);
                return true;
            }
            const int splitX = grid_->columnWidth(0);
            if (std::abs(x - splitX) <= 3) {
                grid_->viewport()->setCursor(Qt::SplitHCursor);
            } else if (grid_->viewport()->cursor().shape() == Qt::SplitHCursor) {
                grid_->viewport()->unsetCursor();
            }
        } else if (event->type() == QEvent::MouseButtonPress) {
            auto* me = static_cast<QMouseEvent*>(event);
            if (me->button() == Qt::LeftButton) {
                const int x = static_cast<int>(me->position().x());
                const int splitX = grid_->columnWidth(0);
                if (std::abs(x - splitX) <= 3) {
                    resizingSplit_ = true;
                    resizeStartX_ = x;
                    resizeStartCol0_ = splitX;
                    return true;
                }
            }
        } else if (event->type() == QEvent::MouseButtonRelease) {
            if (resizingSplit_) {
                resizingSplit_ = false;
                grid_->viewport()->unsetCursor();
                return true;
            }
        } else if (event->type() == QEvent::Leave && !resizingSplit_) {
            grid_->viewport()->unsetCursor();
        }
    }
    return QWidget::eventFilter(watched, event);
}

void PropertyInspectorWidget::setContextData(const QVector<LoadedFieldInfo>& fields,
                                             const QVector<DiscoveredPlugin>& plugins) {
    availableFields_ = fields;
    discoveredPlugins_ = plugins;
}

void PropertyInspectorWidget::setLiveTelemetry(const LiveTelemetry& sample) {
    lastTelemetry_ = sample;
    hasLiveTelemetry_ = true;
}

void PropertyInspectorWidget::clearLiveTelemetry() {
    hasLiveTelemetry_ = false;
    lastTelemetry_ = LiveTelemetry{};
}

void PropertyInspectorWidget::setCheckpointInfo(const CheckpointInfo& info) {
    checkpointInfo_ = info;
}

void PropertyInspectorWidget::resetGrid(const QString& title) {
    titleLabel_->setText(title + QStringLiteral(" - Properties"));
    grid_->clearContents();
    grid_->setRowCount(0);
}

int PropertyInspectorWidget::appendRow(const QString& label, QWidget* editor) {
    const int row = grid_->rowCount();
    grid_->insertRow(row);
    grid_->setRowHeight(row, 22);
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
    grid_->setRowHeight(row, 21);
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
    h->setSpacing(0);
    auto* chk = new QCheckBox(host);
    chk->setChecked(value);
    chk->setCursor(Qt::PointingHandCursor);
    chk->setToolTip(value ? QStringLiteral("Enabled") : QStringLiteral("Disabled"));
    h->addWidget(chk, 0, Qt::AlignVCenter);
    h->addStretch(1);
    connect(chk, &QCheckBox::toggled, this, [chk, onChanged](bool on) {
        chk->setToolTip(on ? QStringLiteral("Enabled") : QStringLiteral("Disabled"));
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
    auto lastCommitted = std::make_shared<QString>(currentText.trimmed());
    auto commitValue = [cb, lastCommitted, onChanged](const QString& raw) {
        const QString trimmed = raw.trimmed();
        cb->setToolTip(trimmed);
        if (trimmed.isEmpty() || trimmed == *lastCommitted) return;
        *lastCommitted = trimmed;
        onChanged(trimmed);
    };
    connect(cb, &QComboBox::textActivated, this, commitValue);
    if (auto* le = cb->lineEdit()) {
        connect(le, &QLineEdit::textChanged, cb, [cb](const QString& t) { cb->setToolTip(t); });
        connect(le, &QLineEdit::editingFinished, this, [le, commitValue]() {
            commitValue(le->text());
        });
    }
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
    h->setContentsMargins(0, 0, 2, 0);
    h->setSpacing(2);
    auto* edit = new QLineEdit(path, host);
    edit->setToolTip(path);
    auto* btn = new QToolButton(host);
    btn->setObjectName(QStringLiteral("property_ellipsis_btn"));
    btn->setText(QStringLiteral("..."));
    btn->setFixedSize(19, 19);
    btn->setAutoRaise(true);
    btn->setCursor(Qt::PointingHandCursor);
    btn->setToolTip(QStringLiteral("Browse..."));
    h->addWidget(edit, 1);
    h->addWidget(btn, 0, Qt::AlignVCenter);
    connect(edit, &QLineEdit::editingFinished, this, [edit, path, onChanged]() {
        if (edit->text().trimmed() != path) onChanged(edit->text().trimmed());
    });
    connect(btn, &QToolButton::clicked, this, [this, edit, filter, onChanged]() {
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
    auto* host = new QWidget();
    auto* h = new QHBoxLayout(host);
    h->setContentsMargins(0, 0, 2, 0);
    h->setSpacing(1);

    auto* cb = new ColorMapComboBox(host);
    cb->setFocusPolicy(Qt::StrongFocus);
    cb->installEventFilter(new NoWheelGuard(cb));
    cb->populateFromCatalog(currentMap, true);
    cb->setToolTip(cb->currentText());
    cb->setProperty("previousColorMap", cb->currentText());

    auto* editBtn = new QToolButton(host);
    editBtn->setObjectName(QStringLiteral("property_ellipsis_btn"));
    editBtn->setText(QStringLiteral("..."));
    editBtn->setAutoRaise(true);
    editBtn->setCursor(Qt::PointingHandCursor);
    editBtn->setFixedSize(19, 19);
    editBtn->setToolTip(QStringLiteral("Edit Color Map..."));

    h->addWidget(cb, 1);
    h->addWidget(editBtn, 0, Qt::AlignVCenter);

    connect(cb, qOverload<int>(&QComboBox::currentIndexChanged), this, [this, cb, onChanged](int idx) {
        if (cb->isImportActionIndex(idx)) {
            const QString prev = cb->property("previousColorMap").toString();
            cb->populateFromCatalog(prev, true);
            emit importColorMapRequested();
            return;
        }
        const QString cm = cb->itemText(idx);
        cb->setProperty("previousColorMap", cm);
        cb->setToolTip(cm);
        onChanged(cm);
    });
    connect(editBtn, &QToolButton::clicked, this, [this, cb]() {
        emit editColorMapsRequested(cb->property("previousColorMap").toString());
    });

    appendRow(label, host);
}

void PropertyInspectorWidget::addPicker(const QString& label,
                                        const QString& displayText,
                                        const QString& tooltip,
                                        std::function<void()> onTrigger) {
    auto* host = new QWidget();
    auto* h = new QHBoxLayout(host);
    h->setContentsMargins(0, 0, 2, 0);
    h->setSpacing(1);

    auto* textBtn = new ElidedPickerTextButton(displayText, host);
    if (!tooltip.isEmpty()) textBtn->setToolTip(tooltip);

    auto* dotsBtn = new QToolButton(host);
    dotsBtn->setObjectName(QStringLiteral("property_ellipsis_btn"));
    dotsBtn->setText(QStringLiteral("..."));
    dotsBtn->setAutoRaise(true);
    dotsBtn->setFixedSize(19, 19);
    dotsBtn->setCursor(Qt::PointingHandCursor);
    dotsBtn->setToolTip(tooltip.isEmpty() ? displayText : tooltip);

    h->addWidget(textBtn, 1);
    h->addWidget(dotsBtn, 0, Qt::AlignVCenter);

    connect(textBtn, &QToolButton::clicked, this, [onTrigger]() { onTrigger(); });
    connect(dotsBtn, &QToolButton::clicked, this, [onTrigger]() { onTrigger(); });
    appendRow(label, host);
}

QStringList PropertyInspectorWidget::allFieldFunctionNames() const {
    QStringList out;
    for (const auto& f : availableFields_) out << f.name;
    for (const QString& native : {QStringLiteral("velocity"),
                                  QStringLiteral("rho"),
                                  QStringLiteral("temperature")}) {
        if (!out.contains(native, Qt::CaseInsensitive)) out << native;
    }
    for (const QString& derived : FieldFunctionEngine::builtinDerivedFieldNames()) {
        if (!out.contains(derived, Qt::CaseInsensitive)) out << derived;
    }
    for (const auto& uf : model_.fieldFunctions) {
        if (!uf.name.trimmed().isEmpty() && !out.contains(uf.name, Qt::CaseInsensitive)) {
            out << uf.name;
        }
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

    auto clampInt = [](std::uint64_t v, int lo, int hi) -> int {
        const std::uint64_t hiU = (hi > 0) ? static_cast<std::uint64_t>(hi) : 0ULL;
        const std::uint64_t loU = (lo > 0) ? static_cast<std::uint64_t>(lo) : 0ULL;
        return static_cast<int>(std::clamp<std::uint64_t>(v, loU, hiU));
    };

    if (nodeKey == QStringLiteral("reports.root")) {
        resetGrid(QStringLiteral("Reports"));
        addSection(QStringLiteral("Engineering Reports Summary"));
        addReadOnly(QStringLiteral("Defined Reports"), QString::number(model_.reports.size()));
        int evaluatedCount = 0;
        for (const auto& r : model_.reports) {
            if (r.hasEvaluated) ++evaluatedCount;
        }
        addReadOnly(QStringLiteral("Evaluated Reports"), QString::number(evaluatedCount));
        addReadOnly(QStringLiteral("Aero Reference Area"),
                    model_.deck.aero_ref_area > 0.0
                        ? QStringLiteral("%1 %2").arg(model_.deck.aero_ref_area, 0, 'g', 5).arg(si ? QStringLiteral("m^2") : QStringLiteral("lu^2"))
                        : QStringLiteral("Auto from Geometry"));
        for (const auto& r : model_.reports) {
            addReadOnly(r.name,
                        r.hasEvaluated
                            ? QStringLiteral("%1 %2").arg(r.lastValue, 0, 'g', 6).arg(r.lastUnit).trimmed()
                            : QStringLiteral("Not evaluated"));
        }
        return;
    }

    if (nodeKey == QStringLiteral("sim.root") || nodeKey == QStringLiteral("reports.diagnostics") ||
        nodeKey.isEmpty()) {
        resetGrid(QStringLiteral("Simulation Diagnostics"));
        addSection(QStringLiteral("Case"));
        addText(QStringLiteral("Case Name"), QString::fromStdString(model_.deck.case_name), [this, commit](const QString& v) {
            const QString trimmed = v.trimmed();
            if (trimmed.isEmpty()) return;
            SimulationModel next = model_;
            next.deck.case_name = trimmed.toStdString();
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
        if (!d.boxLevels.isEmpty()) {
            addSection(QStringLiteral("3D Box Nesting Levels (%1)").arg(d.boxLevels.size()));
            addReadOnly(QStringLiteral("Cell Updates / Coarse Step"),
                        QStringLiteral("%1 M").arg(d.totalUpdatesPerCoarseStep / 1.0e6, 0, 'f', 2));
            for (int li = 0; li < d.boxLevels.size(); ++li) {
                const auto& lv = d.boxLevels[li];
                addReadOnly(QStringLiteral("L%1 (%2x) %3").arg(li).arg(lv.ratio).arg(lv.label),
                            QStringLiteral("%1x%2x%3 | dx=%4 %5 | %6M cells")
                                .arg(lv.res[0]).arg(lv.res[1]).arg(lv.res[2])
                                .arg(lv.dx, 0, 'g', 4).arg(lenUnit)
                                .arg(static_cast<double>(lv.cells) / 1.0e6, 0, 'f', 2));
            }
        }
        if (checkpointInfo_.valid) {
            addReadOnly(QStringLiteral("Restart Checkpoint"),
                        QStringLiteral("Step %1 (t = %2 %3) - Resumable")
                            .arg(static_cast<qulonglong>(checkpointInfo_.step))
                            .arg(checkpointInfo_.timeS, 0, 'g', 5)
                            .arg(timeUnit),
                        QColor("#01698d"));
        } else {
            addReadOnly(QStringLiteral("Restart Checkpoint"), QStringLiteral("None"));
        }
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
        const QString collDisplay =
            model_.deck.collision == Collision_Operator::TRT ? QStringLiteral("TRT")
            : (model_.deck.collision == Collision_Operator::MRT ? QStringLiteral("MRT")
               : (model_.deck.collision == Collision_Operator::KBC
                      ? QStringLiteral("%1KBC-%2")
                            .arg(model_.deck.kbc.compressible ? QStringLiteral("Compressible ") : QString(),
                                 QString::fromLatin1(get_kbc_variant_name(model_.deck.kbc.resolved_variant())))
                      : QStringLiteral("SRT")));
        const QString modelSummary = QStringLiteral("%1, %2, %3")
            .arg(model_.deck.velocity_set == Momentum_Lattice::Q27 ? QStringLiteral("D3Q27") : QStringLiteral("D3Q19"),
                 collDisplay,
                 model_.deck.sgs.enabled ? QStringLiteral("LES")
                     : (model_.deck.collision == Collision_Operator::KBC ? QStringLiteral("Entropic ILES") : QStringLiteral("Laminar")));
        addPicker(QStringLiteral("Physics Models"), modelSummary, QStringLiteral("Select Physics Models..."),
                  [this]() { emit selectModelsRequested(); });
        addSection(QStringLiteral("Active Models"));
        addReadOnly(QStringLiteral("Space"), QStringLiteral("Three Dimensional"));
        addReadOnly(QStringLiteral("Time"), QStringLiteral("Explicit Unsteady LBM"));
        addReadOnly(QStringLiteral("Momentum Lattice"), model_.deck.velocity_set == Momentum_Lattice::Q27 ? QStringLiteral("D3Q27") : QStringLiteral("D3Q19"));
        addReadOnly(QStringLiteral("Collision Operator"), collDisplay);
        addReadOnly(QStringLiteral("DDF Storage"), model_.deck.ddf_storage == DDF_Storage::FP32 ? QStringLiteral("FP32") : (model_.deck.ddf_storage == DDF_Storage::FP16S ? QStringLiteral("FP16S") : QStringLiteral("FP16C")));
        addReadOnly(QStringLiteral("Unit System"), si ? QStringLiteral("SI (Metric)") : QStringLiteral("Lattice"));
        const auto sgsName = [&]() -> QString {
            if (!model_.deck.sgs.enabled)
                return model_.deck.collision == Collision_Operator::KBC ? QStringLiteral("Entropic ILES (KBC)") : QStringLiteral("Laminar");
            if (model_.deck.sgs.model == Subgrid_Model::WALE) return QStringLiteral("WALE LES");
            if (model_.deck.sgs.model == Subgrid_Model::Vreman) return QStringLiteral("Vreman LES");
            return QStringLiteral("Smagorinsky-Lilly LES");
        }();
        const auto cwName = [&]() -> QString {
            if (!model_.deck.curved_wall.enabled) return QStringLiteral("Disabled");
            if (model_.deck.curved_wall.mode == coollbm::solver::Curved_Wall_Mode::Bouzidi) return QStringLiteral("Bouzidi 2nd-Order");
            if (model_.deck.curved_wall.mode == coollbm::solver::Curved_Wall_Mode::WallModel) return QStringLiteral("Reichardt Wall Model");
            return QStringLiteral("Auto (Bouzidi / Reichardt WM)");
        }();
        addReadOnly(QStringLiteral("Viscous Regime"), sgsName);
        addReadOnly(QStringLiteral("Wall Treatment"), model_.deck.wall_model.enabled ? QStringLiteral("Equilibrium Wall Model") : QStringLiteral("No-Slip"));
        addReadOnly(QStringLiteral("Curved Wall Boundary"), cwName);
        addReadOnly(QStringLiteral("Immersed Boundary"), model_.deck.surface_ibm.enabled ? QStringLiteral("SurfaceIBM") : QStringLiteral("Voxelized"));
        addReadOnly(QStringLiteral("Thermal Energy"),
                    model_.deck.thermal_enabled
                        ? (model_.deck.thermal_lattice == Temperature_Lattice::Q27
                               ? QStringLiteral("D3Q27 (Compressible Total Energy)")
                               : (model_.deck.thermal_lattice == Temperature_Lattice::Q19
                                      ? QStringLiteral("D3Q19")
                                      : QStringLiteral("D3Q7")))
                        : QStringLiteral("Disabled"));
        addReadOnly(QStringLiteral("Lagrangian Particles"), model_.deck.particles.enabled ? QStringLiteral("Enabled") : QStringLiteral("Disabled"));
        return;
    }

    if (nodeKey == QStringLiteral("continua.units")) {
        resetGrid(QStringLiteral("Reference Values & Units"));
        addSection(QStringLiteral("Unit System & Reference Scales"));
        addCombo(QStringLiteral("Unit Mode"), {QStringLiteral("SI (Metric)"), QStringLiteral("Lattice")}, si ? 0 : 1, [this, commit](int idx) {
            SimulationModel next = model_;
            next.deck.unit_mode = (idx == 0) ? coollbm::generic::UnitMode::SI : coollbm::generic::UnitMode::Lattice;
            commit(next, QStringLiteral("Change Unit Mode"), true);
        });
        addDouble(QStringLiteral("Reference Velocity"), model_.deck.reference_velocity, 1e-6, 1e6, 5, 0.1, QStringLiteral("m/s"), [this, commit](double v) {
            SimulationModel next = model_; next.deck.reference_velocity = v; commit(next, QStringLiteral("Edit Reference Velocity"), false);
        });
        const double maxULbm = model_.deck.is_kbc_compressible() ? 0.85 : 0.30;
        addDouble(QStringLiteral("LBM Reference Velocity"), model_.deck.lbm_reference_velocity, 1e-4, maxULbm, 5, 0.01, QStringLiteral("lu/ts"), [this, commit](double v) {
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
        addCombo(QStringLiteral("Collision Operator"),
                 {QStringLiteral("SRT"), QStringLiteral("TRT"), QStringLiteral("MRT"), QStringLiteral("KBC")},
                 model_.deck.collision == Collision_Operator::TRT ? 1
                     : (model_.deck.collision == Collision_Operator::MRT ? 2
                        : (model_.deck.collision == Collision_Operator::KBC ? 3 : 0)),
                 [this, commit](int idx) {
                     SimulationModel next = model_;
                     next.deck.collision = (idx == 1) ? Collision_Operator::TRT
                                         : (idx == 2 ? Collision_Operator::MRT
                                            : (idx == 3 ? Collision_Operator::KBC : Collision_Operator::SRT));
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
        } else if (model_.deck.collision == Collision_Operator::KBC) {
            addSection(QStringLiteral("KBC Entropic Multi-Relaxation Parameters"));
            addCombo(QStringLiteral("KBC Variant"),
                     {QStringLiteral("N1 (Natural: Shear)"),
                      QStringLiteral("N2 (Natural: Shear + Trace)"),
                      QStringLiteral("N3 (Natural: Shear + 3rd-Order)"),
                      QStringLiteral("N4 (Natural: Shear + Trace + 3rd-Order)"),
                      QStringLiteral("C1 (Central: Shear)"),
                      QStringLiteral("C2 (Central: Shear + Trace)"),
                      QStringLiteral("C3 (Central: Shear + 3rd-Order)"),
                      QStringLiteral("C4 (Central: Shear + Trace + 3rd-Order)"),
                      QStringLiteral("Auto (N1 compressible, N4 weakly compressible)")},
                     static_cast<int>(model_.deck.kbc.variant),
                     [this, commit](int idx) {
                         SimulationModel next = model_;
                         next.deck.kbc.variant = static_cast<KBC_Variant>(std::clamp(idx, 0, static_cast<int>(KBC_Variant::Auto)));
                         commit(next, QStringLiteral("Change KBC Variant"), false);
                     });
            addCombo(QStringLiteral("Equilibrium Form"),
                     {QStringLiteral("Product (Exact Tensor-Product)"),
                      QStringLiteral("Entropic (Maximum-Entropy)"),
                      QStringLiteral("Polynomial (2nd-Order Hermite)")},
                     static_cast<int>(model_.deck.kbc.equilibrium),
                     [this, commit](int idx) {
                         SimulationModel next = model_;
                         next.deck.kbc.equilibrium = static_cast<KBC_Equilibrium>(std::clamp(idx, 0, 2));
                         commit(next, QStringLiteral("Change KBC Equilibrium"), false);
                     });
            addCombo(QStringLiteral("Equilibrium Fallback"),
                     {QStringLiteral("BGK (omega_h = omega)"), QStringLiteral("Regularized (omega_h = 1)")},
                     model_.deck.kbc.fallback == KBC_Fallback_Mode::BGK ? 0 : 1,
                     [this, commit](int idx) {
                         SimulationModel next = model_;
                         next.deck.kbc.fallback = (idx == 0) ? KBC_Fallback_Mode::BGK : KBC_Fallback_Mode::Regularized;
                         commit(next, QStringLiteral("Change KBC Fallback"), false);
                     });
            addDouble(QStringLiteral("Higher-Order Rate Min (omega_h)"), model_.deck.kbc.omega_h_min, 0.0, 2.0, 4, 0.05, QString(), [this, commit](double v) {
                SimulationModel next = model_;
                next.deck.kbc.omega_h_min = static_cast<float>(v);
                if (next.deck.kbc.omega_h_max < next.deck.kbc.omega_h_min)
                    next.deck.kbc.omega_h_max = next.deck.kbc.omega_h_min;
                commit(next, QStringLiteral("Edit KBC omega_h_min"), false);
            });
            addDouble(QStringLiteral("Higher-Order Rate Max (omega_h)"), model_.deck.kbc.omega_h_max, 0.0, 2.0, 4, 0.05, QString(), [this, commit](double v) {
                SimulationModel next = model_;
                next.deck.kbc.omega_h_max = static_cast<float>(v);
                if (next.deck.kbc.omega_h_min > next.deck.kbc.omega_h_max)
                    next.deck.kbc.omega_h_min = next.deck.kbc.omega_h_max;
                commit(next, QStringLiteral("Edit KBC omega_h_max"), false);
            });
            addText(QStringLiteral("Inner-Product Epsilon"), QString::number(model_.deck.kbc.denom_eps, 'g', 4), [this, commit](const QString& text) {
                bool ok = false;
                const double v = text.trimmed().toDouble(&ok);
                if (!ok || !std::isfinite(v) || v <= 0.0) return;
                SimulationModel next = model_;
                next.deck.kbc.denom_eps = static_cast<float>(v);
                commit(next, QStringLiteral("Edit KBC Epsilon"), false);
            });
            addInt(QStringLiteral("Entropy Newton Iterations"), static_cast<int>(model_.deck.kbc.newton_iters), 0, 16, QStringLiteral("iters"), [this, commit](int v) {
                SimulationModel next = model_;
                next.deck.kbc.newton_iters = static_cast<uint>(std::clamp(v, 0, 16));
                commit(next, QStringLiteral("Edit KBC Newton Iters"), false);
            });
            addBool(QStringLiteral("Positivity Safety Guard"), model_.deck.kbc.positivity_guard, [this, commit](bool on) {
                SimulationModel next = model_;
                next.deck.kbc.positivity_guard = on;
                commit(next, QStringLiteral("Toggle KBC Positivity Guard"), false);
            });
            addSection(QStringLiteral("Compressible Ideal-Gas DDF-KBC (D3Q27)"));
            addBool(QStringLiteral("Fully Compressible Mode"), model_.deck.kbc.compressible, [this, commit](bool on) {
                SimulationModel next = model_;
                next.deck.kbc.compressible = on;
                if (on) {
                    next.deck.velocity_set = Momentum_Lattice::Q27;
                    next.deck.thermal_enabled = true;
                    next.deck.thermal_lattice = Temperature_Lattice::Q27;
                } else if (next.deck.thermal_lattice == Temperature_Lattice::Q27) {
                    next.deck.thermal_lattice = Temperature_Lattice::Q7;
                }
                commit(next, QStringLiteral("Toggle Compressible KBC"), true);
            });
            if (model_.deck.kbc.compressible) {
                addDouble(QStringLiteral("Adiabatic Index (gamma)"), model_.deck.kbc.adiabatic_gamma, 1.01, 2.50, 4, 0.05, QString(), [this, commit](double v) {
                    SimulationModel next = model_;
                    next.deck.kbc.adiabatic_gamma = static_cast<float>(v);
                    commit(next, QStringLiteral("Edit KBC gamma"), false);
                });
                addDouble(QStringLiteral("Prandtl Number (Pr)"), model_.deck.kbc.prandtl, 0.05, 10.0, 4, 0.05, QString(), [this, commit](double v) {
                    SimulationModel next = model_;
                    next.deck.kbc.prandtl = static_cast<float>(v);
                    commit(next, QStringLiteral("Edit KBC Prandtl"), false);
                });
                addDouble(QStringLiteral("Reference Temp (T0, lu)"), model_.deck.kbc.reference_temperature, 0.08, 0.45, 4, 0.02, QStringLiteral("lu"), [this, commit](double v) {
                    SimulationModel next = model_;
                    next.deck.kbc.reference_temperature = static_cast<float>(v);
                    commit(next, QStringLiteral("Edit KBC Reference Temp T0"), false);
                });
                addBool(QStringLiteral("Cubic-Moment Stress Correction"), model_.deck.kbc.cubic_correction, [this, commit](bool on) {
                    SimulationModel next = model_;
                    next.deck.kbc.cubic_correction = on;
                    commit(next, QStringLiteral("Toggle KBC Cubic Correction"), false);
                });
                addCombo(QStringLiteral("Energy Ghost Relaxation"),
                         {QStringLiteral("BGK (omega_1)"), QStringLiteral("Entropic (omega_h)"),
                          QStringLiteral("Regularized (Projection)"), QStringLiteral("Hybrid (HRR Blend)")},
                         static_cast<int>(model_.deck.kbc.energy_ghost),
                         [this, commit](int idx) {
                             SimulationModel next = model_;
                             next.deck.kbc.energy_ghost = static_cast<KBC_Energy_Ghost_Mode>(std::clamp(idx, 0, 3));
                             commit(next, QStringLiteral("Change KBC Energy Ghost Mode"), false);
                         });
                if (model_.deck.kbc.energy_ghost == KBC_Energy_Ghost_Mode::Hybrid) {
                    addDouble(QStringLiteral("Energy Ghost Blend"), model_.deck.kbc.energy_ghost_blend, 0.0, 1.0, 3, 0.05, QString(), [this, commit](double v) {
                        SimulationModel next = model_;
                        next.deck.kbc.energy_ghost_blend = static_cast<float>(v);
                        commit(next, QStringLiteral("Edit KBC Energy Ghost Blend"), false);
                    });
                }
                addDouble(QStringLiteral("Viscosity Temp Exponent"), model_.deck.kbc.viscosity_temp_exponent, 0.0, 1.5, 4, 0.1, QString(), [this, commit](double v) {
                    SimulationModel next = model_;
                    next.deck.kbc.viscosity_temp_exponent = static_cast<float>(v);
                    commit(next, QStringLiteral("Edit KBC Viscosity Exponent"), false);
                });
                addDouble(QStringLiteral("Entropic Thermal Coupling"), model_.deck.kbc.entropic_thermal_coeff, 0.0, 5.0, 4, 0.1, QString(), [this, commit](double v) {
                    SimulationModel next = model_;
                    next.deck.kbc.entropic_thermal_coeff = static_cast<float>(v);
                    commit(next, QStringLiteral("Edit KBC Entropic Thermal Coupling"), false);
                });
                addBool(QStringLiteral("Auto-Match Physical Mach (SI)"), model_.deck.kbc.match_physical_mach, [this, commit](bool on) {
                    SimulationModel next = model_;
                    next.deck.kbc.match_physical_mach = on;
                    commit(next, QStringLiteral("Toggle KBC Match Physical Mach"), false);
                });
                addDouble(QStringLiteral("Specific Gas Constant (R)"), model_.deck.kbc.specific_gas_constant, 10.0, 10000.0, 3, 10.0, QStringLiteral("J/(kg*K)"), [this, commit](double v) {
                    SimulationModel next = model_;
                    next.deck.kbc.specific_gas_constant = static_cast<float>(v);
                    commit(next, QStringLiteral("Edit KBC Gas Constant"), false);
                });
            }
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
        addCombo(QStringLiteral("Thermal Lattice"), {QStringLiteral("D3Q7"), QStringLiteral("D3Q19"), QStringLiteral("D3Q27")},
                 model_.deck.thermal_lattice == Temperature_Lattice::Q27 ? 2
                     : (model_.deck.thermal_lattice == Temperature_Lattice::Q19 ? 1 : 0),
                 [this, commit](int idx) {
                     SimulationModel next = model_;
                     next.deck.thermal_lattice = (idx == 2) ? Temperature_Lattice::Q27
                                                            : (idx == 1 ? Temperature_Lattice::Q19 : Temperature_Lattice::Q7);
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
            SimulationModel next = model_;
            next.deck.resolution = v;
            next.deck.has_resolution = true;
            if (next.deck.unit_mode == coollbm::generic::UnitMode::SI && next.deck.has_size && next.deck.size[0] > 0.0) {
                next.deck.cell_size = next.deck.size[0] / static_cast<double>(std::max<std::uint32_t>(1u, v[0]));
            } else {
                next.deck.has_size = false;
            }
            commit(next, QStringLiteral("Edit Resolution"), true);
        });
        addSection(QStringLiteral("Domain Decomposition"));
        addUint3(QStringLiteral("GPU Split (Dx, Dy, Dz)"), model_.deck.gpu_split, 1, 64, [this, commit](auto v) {
            SimulationModel next = model_; next.deck.gpu_split = v; commit(next, QStringLiteral("Edit GPU Split"), false);
        });
        const SimulationDiagnostics d = model_.computeDiagnostics();
        addReadOnly(QStringLiteral("Total GPU Ranks"), QString::number(d.totalGpus));
        addReadOnly(QStringLiteral("Est. VRAM / GPU"), QStringLiteral("%1 MiB").arg(d.estimatedVramMiBPerGpu, 0, 'f', 1));
        if (model_.deck.nesting_enabled && !model_.deck.nesting_boxes.empty()) {
            addReadOnly(QStringLiteral("3D Box Alignment"),
                        QStringLiteral("Auto-snapped to multiples of [%1, %2, %3]")
                            .arg(model_.deck.gpu_split[0]).arg(model_.deck.gpu_split[1]).arg(model_.deck.gpu_split[2]));
        }
        return;
    }

    if (nodeKey == QStringLiteral("continua.nesting")) {
        resetGrid(QStringLiteral("Grid Nesting & Refinement"));
        addSection(QStringLiteral("Nesting Strategy"));
        const int curMode = !model_.deck.nesting_enabled ? 0
                            : (!model_.deck.nesting_boxes.empty() ? 2 : 1);
        addCombo(QStringLiteral("Nesting Mode"),
                 {QStringLiteral("Off (Uniform Grid)"),
                  QStringLiteral("Vertical Slabs (z_interfaces)"),
                  QStringLiteral("3D Refinement Boxes ([[nesting.boxes]])")},
                 curMode, [this, commit](int idx) {
                     SimulationModel next = model_;
                     if (idx == 0) {
                         next.deck.nesting_enabled = false;
                     } else if (idx == 1) {
                         next.deck.nesting_enabled = true;
                         next.deck.nesting_boxes.clear();
                         if (next.deck.nesting_z_interfaces.empty()) {
                             const SimulationDiagnostics diag = next.computeDiagnostics();
                             const double lz = diag.valid ? (static_cast<double>(diag.grid[2]) * diag.dx) : 1.0;
                             next.deck.nesting_z_interfaces.push_back(0.5 * lz);
                         }
                     } else {
                         next.deck.nesting_enabled = true;
                         next.deck.nesting_z_interfaces.clear();
                         if (next.deck.nesting_boxes.empty()) {
                             const SimulationDiagnostics diag = next.computeDiagnostics();
                             const double lx = diag.valid ? (static_cast<double>(diag.grid[0]) * diag.dx) : 1.0;
                             const double ly = diag.valid ? (static_cast<double>(diag.grid[1]) * diag.dx) : 1.0;
                             const double lz = diag.valid ? (static_cast<double>(diag.grid[2]) * diag.dx) : 1.0;
                             coollbm::generic::BoxRefinementSpec box;
                             box.name = "L1_2x";
                             box.min_corner = {next.deck.origin[0] + 0.25 * lx,
                                               next.deck.origin[1] + 0.25 * ly,
                                               next.deck.origin[2]};
                             box.max_corner = {next.deck.origin[0] + 0.75 * lx,
                                               next.deck.origin[1] + 0.75 * ly,
                                               next.deck.origin[2] + 0.60 * lz};
                             next.deck.nesting_boxes.push_back(box);
                         }
                     }
                     commit(next, QStringLiteral("Change Nesting Mode"), true);
                 });

        if (curMode == 1) {
            addSection(QStringLiteral("Vertical Slab Interfaces"));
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
        } else if (curMode == 2) {
            addSection(QStringLiteral("3D Volumetric Refinement Boxes (Outer -> Inner)"));
            addPicker(QStringLiteral("Add Refinement Level"),
                      QStringLiteral("+ Add 3D Refinement Box (L%1, %2x)")
                          .arg(model_.deck.nesting_boxes.size() + 1)
                          .arg(1 << (model_.deck.nesting_boxes.size() + 1)),
                      QStringLiteral("Add a nested 3D refinement box inside the previous level"),
                      [this]() { emit addNestingBoxRequested(); });
            if (!model_.deck.geometries.empty()) {
                addPicker(QStringLiteral("Auto-Fit Geometry"),
                          QStringLiteral("Fit Refinement Box Around '%1'")
                              .arg(QString::fromStdString(model_.deck.geometries.front().name)),
                          QStringLiteral("Create a padded 3D refinement box around the first geometry part"),
                          [this]() { emit fitNestingBoxToGeometryRequested(0); });
            }
        }

        const SimulationDiagnostics d = model_.computeDiagnostics();
        addSection(QStringLiteral("Resolved Multi-Level Summary"));
        const int levels = !model_.deck.nesting_enabled ? 1
                           : (!model_.deck.nesting_boxes.empty()
                                  ? static_cast<int>(model_.deck.nesting_boxes.size() + 1)
                                  : static_cast<int>(model_.deck.nesting_z_interfaces.size() + 1));
        addReadOnly(QStringLiteral("Nesting Levels"), QString::number(levels));
        addReadOnly(QStringLiteral("Total Cells"), QStringLiteral("%1 (%2 M)")
                                                       .arg(static_cast<qulonglong>(d.totalNestedCells))
                                                       .arg(static_cast<double>(d.totalNestedCells) / 1.0e6, 0, 'f', 2));
        addReadOnly(QStringLiteral("Est. VRAM / GPU"), QStringLiteral("%1 MiB (%2 GPU rank(s))")
                                                           .arg(d.estimatedVramMiBPerGpu, 0, 'f', 1).arg(d.totalGpus));
        for (int li = 0; li < d.boxLevels.size(); ++li) {
            const auto& lv = d.boxLevels[li];
            addReadOnly(QStringLiteral("L%1 (%2x) %3").arg(li).arg(lv.ratio).arg(lv.label),
                        QStringLiteral("%1x%2x%3 | dx=%4 %5 | %6M cells")
                            .arg(lv.res[0]).arg(lv.res[1]).arg(lv.res[2])
                            .arg(lv.dx, 0, 'g', 4).arg(lenUnit)
                            .arg(static_cast<double>(lv.cells) / 1.0e6, 0, 'f', 2));
        }
        return;
    }

    if (nodeKey.startsWith(QStringLiteral("nesting.box:"))) {
        const int idx = nodeKey.mid(12).toInt();
        if (idx >= 0 && idx < static_cast<int>(model_.deck.nesting_boxes.size())) {
            const auto& b = model_.deck.nesting_boxes[static_cast<std::size_t>(idx)];
            const int ratio = 1 << (idx + 1);
            const QString bName = b.name.empty() ? QStringLiteral("L%1_%2x").arg(idx + 1).arg(ratio) : QString::fromStdString(b.name);
            resetGrid(QStringLiteral("Refinement Box L%1: %2").arg(idx + 1).arg(bName));
            addSection(QStringLiteral("3D Refinement Box (Level L%1, %2x)").arg(idx + 1).arg(ratio));
            addText(QStringLiteral("Name"), bName, [this, idx, commit](const QString& v) {
                const QString trimmed = v.trimmed();
                if (trimmed.isEmpty()) return;
                SimulationModel next = model_;
                next.deck.nesting_boxes[static_cast<std::size_t>(idx)].name = trimmed.toStdString();
                commit(next, QStringLiteral("Rename Refinement Box"), true);
            });
            addVec3(QStringLiteral("Min Corner (x, y, z)"), b.min_corner, 5, [this, idx, commit](auto v) {
                SimulationModel next = model_;
                next.deck.nesting_boxes[static_cast<std::size_t>(idx)].min_corner = v;
                next.deck.nesting_enabled = true;
                commit(next, QStringLiteral("Edit Refinement Box Min"), true);
            });
            addVec3(QStringLiteral("Max Corner (x, y, z)"), b.max_corner, 5, [this, idx, commit](auto v) {
                SimulationModel next = model_;
                next.deck.nesting_boxes[static_cast<std::size_t>(idx)].max_corner = v;
                next.deck.nesting_enabled = true;
                commit(next, QStringLiteral("Edit Refinement Box Max"), true);
            });
            const std::array<double, 3> center = {
                0.5 * (b.min_corner[0] + b.max_corner[0]),
                0.5 * (b.min_corner[1] + b.max_corner[1]),
                0.5 * (b.min_corner[2] + b.max_corner[2])
            };
            const std::array<double, 3> extent = {
                std::max(1e-6, b.max_corner[0] - b.min_corner[0]),
                std::max(1e-6, b.max_corner[1] - b.min_corner[1]),
                std::max(1e-6, b.max_corner[2] - b.min_corner[2])
            };
            addVec3(QStringLiteral("Center (x, y, z)"), center, 5, [this, idx, extent, commit](auto c) {
                SimulationModel next = model_;
                auto& box = next.deck.nesting_boxes[static_cast<std::size_t>(idx)];
                for (int a = 0; a < 3; ++a) {
                    box.min_corner[a] = c[a] - 0.5 * extent[a];
                    box.max_corner[a] = c[a] + 0.5 * extent[a];
                }
                commit(next, QStringLiteral("Move Refinement Box"), true);
            });
            addVec3(QStringLiteral("Size (Lx, Ly, Lz)"), extent, 5, [this, idx, center, commit](auto s) {
                SimulationModel next = model_;
                auto& box = next.deck.nesting_boxes[static_cast<std::size_t>(idx)];
                for (int a = 0; a < 3; ++a) {
                    const double hs = 0.5 * std::max(1e-6, s[a]);
                    box.min_corner[a] = center[a] - hs;
                    box.max_corner[a] = center[a] + hs;
                }
                commit(next, QStringLiteral("Resize Refinement Box"), true);
            });
            addBool(QStringLiteral("Interactive 3D Box Gizmo"), activeNestingBoxGizmoIndex_ == idx, [this, idx](bool on) {
                activeNestingBoxGizmoIndex_ = on ? idx : -1;
                emit nestingBoxGizmoToggled(idx, on);
            });

            addSection(QStringLiteral("Quick Actions"));
            addPicker(QStringLiteral("Ground Alignment"), QStringLiteral("Snap Bottom to Domain Floor (z_min)"),
                      QStringLiteral("Set box min_z equal to domain origin z for rolling-ground/floor contact"),
                      [this, idx, commit]() {
                          SimulationModel next = model_;
                          next.deck.nesting_boxes[static_cast<std::size_t>(idx)].min_corner[2] = next.deck.origin[2];
                          commit(next, QStringLiteral("Snap Box to Ground"), true);
                      });
            if (idx > 0) {
                addPicker(QStringLiteral("Hierarchy Order"), QStringLiteral("Move Up (Coarser Level)"),
                          QStringLiteral("Swap this box with the coarser outer level"),
                          [this, idx]() { emit moveNestingBoxRequested(idx, -1); });
            }
            if (idx + 1 < static_cast<int>(model_.deck.nesting_boxes.size())) {
                addPicker(QStringLiteral("Hierarchy Order"), QStringLiteral("Move Down (Finer Level)"),
                          QStringLiteral("Swap this box with the finer inner level"),
                          [this, idx]() { emit moveNestingBoxRequested(idx, +1); });
            }
            addPicker(QStringLiteral("Remove"), QStringLiteral("Delete Refinement Box"),
                      QStringLiteral("Remove this 3D refinement box"),
                      [this, idx]() { emit removeNestingBoxRequested(idx); });

            const SimulationDiagnostics d = model_.computeDiagnostics();
            if (idx + 1 < d.boxLevels.size()) {
                const auto& lv = d.boxLevels[idx + 1];
                addSection(QStringLiteral("Snapped Grid Resolution"));
                addReadOnly(QStringLiteral("Snapped Resolution"), QStringLiteral("%1 x %2 x %3").arg(lv.res[0]).arg(lv.res[1]).arg(lv.res[2]));
                addReadOnly(QStringLiteral("Cell Size dx"), QStringLiteral("%1 %2").arg(lv.dx, 0, 'g', 5).arg(lenUnit));
                addReadOnly(QStringLiteral("Time Step dt"), QStringLiteral("%1 %2").arg(lv.dt, 0, 'g', 5).arg(timeUnit));
                addReadOnly(QStringLiteral("Level Cells"), QStringLiteral("%1 (%2 M)")
                                                               .arg(static_cast<qulonglong>(lv.cells))
                                                               .arg(static_cast<double>(lv.cells) / 1.0e6, 0, 'f', 2));
            }
        }
        return;
    }

    if (nodeKey == QStringLiteral("continua.physics") || nodeKey == QStringLiteral("continua.thermal")) {
        resetGrid(QStringLiteral("Fluid & Thermal Properties"));
        addSection(QStringLiteral("Fluid Properties"));
        addDouble(QStringLiteral("Kinematic Viscosity"), model_.deck.kinematic_viscosity, 1e-9, 100.0, 7, 1e-5, si ? QStringLiteral("m^2/s") : QStringLiteral("lu^2/ts"), [this, commit](double v) {
            SimulationModel next = model_; next.deck.kinematic_viscosity = v; commit(next, QStringLiteral("Edit Viscosity"), false);
        });
        addDouble(QStringLiteral("Thermal Diffusivity"), model_.deck.thermal_diffusivity, 1e-9, 100.0, 7, 1e-5, si ? QStringLiteral("m^2/s") : QStringLiteral("lu^2/ts"), [this, commit](double v) {
            SimulationModel next = model_; next.deck.thermal_diffusivity = v; commit(next, QStringLiteral("Edit Diffusivity"), false);
        });
        addVec3(QStringLiteral("Body Force"), model_.deck.body_force, 6, [this, commit](auto v) {
            SimulationModel next = model_; next.deck.body_force = v; commit(next, QStringLiteral("Edit Body Force"), false);
        });
        addVec3(QStringLiteral("Coriolis Rotation"), model_.deck.rotation, 6, [this, commit](auto v) {
            SimulationModel next = model_; next.deck.rotation = v; commit(next, QStringLiteral("Edit Coriolis Rotation"), false);
        });
        addSection(QStringLiteral("Buoyancy & Thermal"));
        addBool(QStringLiteral("Thermal Energy"), model_.deck.thermal_enabled, [this, commit](bool on) {
            SimulationModel next = model_; next.deck.thermal_enabled = on; commit(next, QStringLiteral("Toggle Thermal"), false);
        });
        addBool(QStringLiteral("Boussinesq Buoyancy"), model_.deck.buoyancy, [this, commit](bool on) {
            SimulationModel next = model_; next.deck.buoyancy = on; if (on) next.deck.thermal_enabled = true; commit(next, QStringLiteral("Toggle Buoyancy"), false);
        });
        addVec3(QStringLiteral("Gravity"), model_.deck.gravity, 5, [this, commit](auto v) {
            SimulationModel next = model_; next.deck.gravity = v; commit(next, QStringLiteral("Edit Gravity"), false);
        });
        addDouble(QStringLiteral("Thermal Expansion"), model_.deck.thermal_expansion, 0.0, 10.0, 6, 1e-4, QStringLiteral("1/K"), [this, commit](double v) {
            SimulationModel next = model_; next.deck.thermal_expansion = v; commit(next, QStringLiteral("Edit Thermal Expansion"), false);
        });
        return;
    }

    if (nodeKey == QStringLiteral("continua.sgs")) {
        resetGrid(QStringLiteral("Subgrid-Scale LES"));
        addSection(QStringLiteral("Turbulence SGS Model"));
        addBool(QStringLiteral("Enabled"), model_.deck.sgs.enabled, [this, commit](bool on) {
            SimulationModel next = model_; next.deck.sgs.enabled = on; commit(next, QStringLiteral("Toggle SGS LES"), false);
        });
        const int sgsIdx = (model_.deck.sgs.model == Subgrid_Model::WALE) ? 1
                           : (model_.deck.sgs.model == Subgrid_Model::Vreman ? 2 : 0);
        addCombo(QStringLiteral("SGS Model"),
                 {QStringLiteral("Smagorinsky-Lilly"), QStringLiteral("WALE (Nicoud & Ducros)"), QStringLiteral("Vreman")},
                 sgsIdx, [this, commit](int idx) {
                     SimulationModel next = model_;
                     next.deck.sgs.model = (idx == 1) ? Subgrid_Model::WALE
                                                      : (idx == 2 ? Subgrid_Model::Vreman : Subgrid_Model::Smagorinsky);
                     commit(next, QStringLiteral("Change SGS Model"), false);
                 });
        if (model_.deck.sgs.model == Subgrid_Model::WALE) {
            addDouble(QStringLiteral("WALE Constant Cw"), model_.deck.sgs.wale_constant, 0.0, 2.0, 4, 0.025, QString(), [this, commit](double v) {
                SimulationModel next = model_; next.deck.sgs.wale_constant = static_cast<float>(v); commit(next, QStringLiteral("Edit Cw"), false);
            });
        } else if (model_.deck.sgs.model == Subgrid_Model::Vreman) {
            addDouble(QStringLiteral("Vreman Constant Cv"), model_.deck.sgs.vreman_constant, 0.0, 2.0, 4, 0.01, QString(), [this, commit](double v) {
                SimulationModel next = model_; next.deck.sgs.vreman_constant = static_cast<float>(v); commit(next, QStringLiteral("Edit Cv"), false);
            });
        } else {
            addDouble(QStringLiteral("Smagorinsky Constant Cs"), model_.deck.sgs.smagorinsky_constant, 0.0, 1.0, 5, 0.01, QString(), [this, commit](double v) {
                SimulationModel next = model_; next.deck.sgs.smagorinsky_constant = static_cast<float>(v); commit(next, QStringLiteral("Edit Cs"), false);
            });
        }
        addBool(QStringLiteral("Scalar Coupling"), model_.deck.sgs.scalar_coupling, [this, commit](bool on) {
            SimulationModel next = model_; next.deck.sgs.scalar_coupling = on; commit(next, QStringLiteral("Toggle SGS Scalar Coupling"), false);
        });
        addDouble(QStringLiteral("Turbulent Prandtl Pr_t"), model_.deck.sgs.turbulent_prandtl, 0.1, 10.0, 3, 0.05, QString(), [this, commit](double v) {
            SimulationModel next = model_; next.deck.sgs.turbulent_prandtl = static_cast<float>(v); commit(next, QStringLiteral("Edit Pr_t"), false);
        });
        addDouble(QStringLiteral("Fixed Eddy Viscosity (-1=Auto)"), model_.deck.sgs.fixed_eddy_viscosity, -1.0, 10.0, 5, 0.01, QString(), [this, commit](double v) {
            SimulationModel next = model_; next.deck.sgs.fixed_eddy_viscosity = static_cast<float>(v); commit(next, QStringLiteral("Edit Fixed nu_t"), false);
        });
        addInt(QStringLiteral("Diagnostics Interval"), clampInt(model_.deck.sgs_diagnostics_interval, 0, 10000000), 0, 10000000, QStringLiteral("steps"), [this, commit](int v) {
            SimulationModel next = model_; next.deck.sgs_diagnostics_interval = static_cast<std::uint64_t>(v); commit(next, QStringLiteral("Edit SGS Diagnostics Interval"), false);
        });
        return;
    }

    if (nodeKey == QStringLiteral("continua.curved_wall")) {
        resetGrid(QStringLiteral("Curved Wall Boundary"));
        addSection(QStringLiteral("Sub-Voxel Curved Wall (Bouzidi / Reichardt WM)"));
        addBool(QStringLiteral("Enabled Globally"), model_.deck.curved_wall.enabled, [this, commit](bool on) {
            SimulationModel next = model_;
            next.deck.curved_wall.enabled = on;
            if (on) next.deck.surface_ibm.enabled = false;
            commit(next, QStringLiteral("Toggle Curved Wall Boundary"), true);
        });
        const int cwIdx = (model_.deck.curved_wall.mode == coollbm::solver::Curved_Wall_Mode::Bouzidi) ? 1
                          : (model_.deck.curved_wall.mode == coollbm::solver::Curved_Wall_Mode::WallModel ? 2 : 0);
        addCombo(QStringLiteral("Boundary Mode"),
                 {QStringLiteral("Auto (Bouzidi / Wall Model)"),
                  QStringLiteral("Bouzidi (2nd-Order No-Slip)"),
                  QStringLiteral("Reichardt Wall Model (High-Re)")},
                 cwIdx, [this, commit](int idx) {
                     SimulationModel next = model_;
                     next.deck.curved_wall.mode = (idx == 1) ? coollbm::solver::Curved_Wall_Mode::Bouzidi
                                                             : (idx == 2 ? coollbm::solver::Curved_Wall_Mode::WallModel : coollbm::solver::Curved_Wall_Mode::Auto);
                     commit(next, QStringLiteral("Change Curved Wall Mode"), false);
                 });
        using PressureIntegration = coollbm::solver::Curved_Wall_Pressure_Integration;
        addCombo(QStringLiteral("Curved Wall Load Method"),
                 {QStringLiteral("Gauss Links"), QStringLiteral("STL Surface Moments"), QStringLiteral("STL Tangential Correction"),
                  QStringLiteral("Momentum Balance (Link Impulse)")},
                 static_cast<int>(model_.deck.curved_wall.pressure_integration),
                 [this, commit](int idx) {
                     SimulationModel next = model_;
                     next.deck.curved_wall.pressure_integration = static_cast<PressureIntegration>(idx);
                     commit(next, QStringLiteral("Change Wall Pressure Integration"), false);
                 });
        addBool(QStringLiteral("Confined Gap Bounce-Back (Compressible KBC)"), model_.deck.curved_wall.confined_bounce_back,
                [this, commit](bool on) {
                    SimulationModel next = model_;
                    next.deck.curved_wall.confined_bounce_back = on;
                    commit(next, QStringLiteral("Toggle Confined Gap Bounce-Back"), false);
                });
        addDouble(QStringLiteral("Friction Reference Length (0 = Off)"), model_.deck.curved_wall.friction_length_m, 0.0, 1.e6, 6, 0.01, QStringLiteral("m"), [this, commit](double v) {
            SimulationModel next = model_;
            next.deck.curved_wall.friction_length_m = static_cast<float>(v);
            commit(next, QStringLiteral("Edit Friction Reference Length"), false);
        });
        addDouble(QStringLiteral("Transition Reynolds Number (Stress Estimate)"), model_.deck.curved_wall.transition_re, 1.0, 1.e10, 1, 1.e4, QString(), [this, commit](double v) {
            SimulationModel next = model_;
            next.deck.curved_wall.transition_re = static_cast<float>(v);
            commit(next, QStringLiteral("Edit Transition Reynolds Number"), false);
        });
        addDouble(QStringLiteral("Exchange Distance"), model_.deck.curved_wall.exchange_distance_lu, 1.0, 4.0, 3, 0.1, QStringLiteral("lu"), [this, commit](double v) {
            SimulationModel next = model_; next.deck.curved_wall.exchange_distance_lu = static_cast<float>(v); commit(next, QStringLiteral("Edit Exchange Distance"), false);
        });
        addDouble(QStringLiteral("von Karman kappa"), model_.deck.curved_wall.kappa, 0.1, 1.0, 4, 0.01, QString(), [this, commit](double v) {
            SimulationModel next = model_; next.deck.curved_wall.kappa = static_cast<float>(v); commit(next, QStringLiteral("Edit Curved Wall kappa"), false);
        });
        addDouble(QStringLiteral("Smooth Wall Intercept B"), model_.deck.curved_wall.smooth_wall_B, 0.0, 20.0, 3, 0.1, QString(), [this, commit](double v) {
            SimulationModel next = model_; next.deck.curved_wall.smooth_wall_B = static_cast<float>(v); commit(next, QStringLiteral("Edit Curved Wall B"), false);
        });
        addDouble(QStringLiteral("Roughness z0"), model_.deck.curved_wall.z0_m, 0.0, 10.0, 5, 0.001, QStringLiteral("m"), [this, commit](double v) {
            SimulationModel next = model_; next.deck.curved_wall.z0_m = static_cast<float>(v); commit(next, QStringLiteral("Edit Curved Wall z0"), false);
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
        addInt(QStringLiteral("Near-Wall SGS Layers"), clampInt(model_.deck.wall_model.sgs_layers, 0, 32), 0, 32, QStringLiteral("cells"), [this, commit](int v) {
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
        addCombo(QStringLiteral("Delta Kernel"), {QStringLiteral("Roma3Point"), QStringLiteral("Linear2Point")},
                 model_.deck.surface_ibm.delta_kernel == coollbm::surface_ibm::DeltaKernel::Linear2Point ? 1 : 0,
                 [this, commit](int idx) {
                     SimulationModel next = model_;
                     next.deck.surface_ibm.delta_kernel = (idx == 1)
                         ? coollbm::surface_ibm::DeltaKernel::Linear2Point
                         : coollbm::surface_ibm::DeltaKernel::Roma3Point;
                     commit(next, QStringLiteral("Change IBM Delta Kernel"), false);
                 });
        addCombo(QStringLiteral("Geometry Policy"), {QStringLiteral("ExteriorUnion"), QStringLiteral("AllTriangles")},
                 model_.deck.surface_ibm.geometry_policy == coollbm::surface_ibm::GeometryPolicy::AllTriangles ? 1 : 0,
                 [this, commit](int idx) {
                     SimulationModel next = model_;
                     next.deck.surface_ibm.geometry_policy = (idx == 1)
                         ? coollbm::surface_ibm::GeometryPolicy::AllTriangles
                         : coollbm::surface_ibm::GeometryPolicy::ExteriorUnion;
                     commit(next, QStringLiteral("Change IBM Geometry Policy"), false);
                 });
        addDouble(QStringLiteral("Marker Spacing"), model_.deck.surface_ibm.marker_spacing_lu, 0.1, 10.0, 3, 0.05, QStringLiteral("lu"), [this, commit](double v) {
            SimulationModel next = model_; next.deck.surface_ibm.marker_spacing_lu = static_cast<float>(v); commit(next, QStringLiteral("Edit IBM Marker Spacing"), false);
        });
        addInt(QStringLiteral("Forcing Iterations"), clampInt(model_.deck.surface_ibm.forcing_iterations, 1, 64), 1, 64, QString(), [this, commit](int v) {
            SimulationModel next = model_; next.deck.surface_ibm.forcing_iterations = static_cast<unsigned>(v); commit(next, QStringLiteral("Edit IBM Forcing Iters"), false);
        });
        addDouble(QStringLiteral("Relaxation"), model_.deck.surface_ibm.relaxation, 0.05, 2.0, 3, 0.05, QString(), [this, commit](double v) {
            SimulationModel next = model_; next.deck.surface_ibm.relaxation = static_cast<float>(v); commit(next, QStringLiteral("Edit IBM Relaxation"), false);
        });
        addDouble(QStringLiteral("Residual Tolerance"), model_.deck.surface_ibm.residual_tolerance, 1e-7, 1.0, 6, 1e-4, QString(), [this, commit](double v) {
            SimulationModel next = model_; next.deck.surface_ibm.residual_tolerance = static_cast<float>(v); commit(next, QStringLiteral("Edit IBM Tolerance"), false);
        });
        addDouble(QStringLiteral("Retraction"), model_.deck.surface_ibm.retraction_lu, -2.0, 4.0, 3, 0.05, QStringLiteral("lu"), [this, commit](double v) {
            SimulationModel next = model_; next.deck.surface_ibm.retraction_lu = static_cast<float>(v); commit(next, QStringLiteral("Edit IBM Retraction"), false);
        });
        addDouble(QStringLiteral("Support Thickness"), model_.deck.surface_ibm.support_thickness_lu, 0.1, 10.0, 3, 0.05, QStringLiteral("lu"), [this, commit](double v) {
            SimulationModel next = model_; next.deck.surface_ibm.support_thickness_lu = static_cast<float>(v); commit(next, QStringLiteral("Edit IBM Support Thickness"), false);
        });
        addInt(QStringLiteral("Max Markers"), static_cast<int>(qMin<std::uint64_t>(model_.deck.surface_ibm.max_markers, 100000000ULL)), 1000, 100000000, QString(), [this, commit](int v) {
            SimulationModel next = model_; next.deck.surface_ibm.max_markers = static_cast<std::uint64_t>(v); commit(next, QStringLiteral("Edit IBM Max Markers"), false);
        });
        addBool(QStringLiteral("Strict Geometry"), model_.deck.surface_ibm.strict_geometry, [this, commit](bool on) {
            SimulationModel next = model_; next.deck.surface_ibm.strict_geometry = on; commit(next, QStringLiteral("Toggle Strict IBM Geometry"), false);
        });
        addInt(QStringLiteral("Diagnostics Interval"), clampInt(model_.deck.surface_ibm.diagnostics_interval, 0, 10000000), 0, 10000000, QStringLiteral("steps"), [this, commit](int v) {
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
        addSection(QStringLiteral("Summary"));
        addReadOnly(QStringLiteral("Solid & Surface Parts"), QString::number(model_.deck.geometries.size()));
        int ibmCount = 0;
        for (const auto& g : model_.deck.geometries) if (g.surface_ibm) ++ibmCount;
        addReadOnly(QStringLiteral("SurfaceIBM Parts"), QString::number(ibmCount));
        addPicker(QStringLiteral("Surface Mesh"), QStringLiteral("Import STL..."),
                  QStringLiteral("Import surface mesh into Geometry Parts"),
                  [this]() { emit addGeometryRequested(QStringLiteral("Stl")); });
        return;
    }

    if (nodeKey.startsWith(QStringLiteral("geom.item:"))) {
        const int idx = nodeKey.mid(10).toInt();
        if (idx >= 0 && idx < static_cast<int>(model_.deck.geometries.size())) {
            const auto& g = model_.deck.geometries[static_cast<std::size_t>(idx)];
            resetGrid(QString::fromStdString(g.name));
            addSection(QStringLiteral("Geometry Part"));
            addText(QStringLiteral("Name"), QString::fromStdString(g.name), [this, idx, commit](const QString& v) {
                const QString trimmed = v.trimmed();
                if (trimmed.isEmpty()) return;
                SimulationModel next = model_; next.deck.geometries[static_cast<std::size_t>(idx)].name = trimmed.toStdString();
                commit(next, QStringLiteral("Rename Part"), true);
            });
            addBool(QStringLiteral("SurfaceIBM"), g.surface_ibm, [this, idx, commit](bool on) {
                SimulationModel next = model_;
                next.deck.geometries[static_cast<std::size_t>(idx)].surface_ibm = on;
                if (on) next.deck.surface_ibm.enabled = true;
                commit(next, QStringLiteral("Toggle Part SurfaceIBM"), true);
            });
            const int cwOverride = !g.curved_wall.has_value() ? 0 : (*g.curved_wall ? 1 : 2);
            addCombo(QStringLiteral("Curved Wall"),
                     {QStringLiteral("Inherit Global"), QStringLiteral("Force On"), QStringLiteral("Force Off")},
                     cwOverride, [this, idx, commit](int c) {
                         SimulationModel next = model_;
                         auto& gg = next.deck.geometries[static_cast<std::size_t>(idx)];
                         if (c == 0) gg.curved_wall = std::nullopt;
                         else gg.curved_wall = (c == 1);
                         commit(next, QStringLiteral("Change Part Curved Wall"), true);
                     });
            addPicker(QStringLiteral("3D Refinement Box"), QStringLiteral("Fit Refinement Box Around Part"),
                      QStringLiteral("Create a padded 3D refinement box around this geometry part"),
                      [this, idx]() { emit fitNestingBoxToGeometryRequested(idx); });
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
            addVec3(QStringLiteral("Rotate XYZ (deg)"), g.rotate_deg, 2, [this, idx, commit](auto v) {
                SimulationModel next = model_; next.deck.geometries[static_cast<std::size_t>(idx)].rotate_deg = v; commit(next, QStringLiteral("Rotate Part"), true);
            });

            if (g.kind == coollbm::generic::GeometryKind::Stl && !g.file.empty()) {
                addSection(QStringLiteral("STL Mesh Quality"));
                std::filesystem::path p(g.file);
                if (!p.is_absolute() && !model_.deck.base_dir.empty()) p = model_.deck.base_dir / p;
                const StlMeshQuality mq = VtkSceneWidget::inspectStlMesh(QString::fromStdString(p.generic_string()));
                if (mq.valid) {
                    addReadOnly(QStringLiteral("Triangles / Vertices"),
                                QStringLiteral("%1 tris / %2 pts").arg(mq.triangles).arg(mq.points));
                    addReadOnly(QStringLiteral("Raw Bounds X"), QStringLiteral("[%1, %2]").arg(mq.bounds[0], 0, 'g', 4).arg(mq.bounds[1], 0, 'g', 4));
                    addReadOnly(QStringLiteral("Raw Bounds Y"), QStringLiteral("[%1, %2]").arg(mq.bounds[2], 0, 'g', 4).arg(mq.bounds[3], 0, 'g', 4));
                    addReadOnly(QStringLiteral("Raw Bounds Z"), QStringLiteral("[%1, %2]").arg(mq.bounds[4], 0, 'g', 4).arg(mq.bounds[5], 0, 'g', 4));
                    const bool watertight = (mq.openEdges == 0 && mq.nonManifoldEdges == 0);
                    addReadOnly(QStringLiteral("Watertight Check"),
                                watertight
                                    ? QStringLiteral("Watertight (0 open edges)")
                                    : QStringLiteral("%1 open edge(s), %2 non-manifold").arg(mq.openEdges).arg(mq.nonManifoldEdges),
                                watertight ? QColor("#1f8b4c") : QColor("#b86b00"));
                } else {
                    addReadOnly(QStringLiteral("Mesh Status"), mq.error, QColor("#c43d3d"));
                }
            }

            addSection(QStringLiteral("Motion & Thermal"));
            addVec3(QStringLiteral("Velocity (u, v, w)"), g.velocity, 5, [this, idx, commit](auto v) {
                SimulationModel next = model_; next.deck.geometries[static_cast<std::size_t>(idx)].velocity = v; commit(next, QStringLiteral("Edit Body Velocity"), false);
            });
            addDouble(QStringLiteral("Rotation Speed (RPM)"), g.rpm, -1e5, 1e5, 2, 50.0, QStringLiteral("RPM"), [this, idx, commit](double v) {
                SimulationModel next = model_;
                auto& gg = next.deck.geometries[static_cast<std::size_t>(idx)];
                gg.rpm = v;
                if (std::fabs(v) > 1.0e-12) {
                    gg.angular_velocity = {0.0, 0.0, 0.0};
                    gg.has_rotation_axis = true;
                }
                commit(next, QStringLiteral("Edit Rotation RPM"), true);
            });
            addVec3(QStringLiteral("Rotation Axis (x, y, z)"), g.rotation_axis, 4, [this, idx, commit](auto v) {
                SimulationModel next = model_;
                auto& gg = next.deck.geometries[static_cast<std::size_t>(idx)];
                gg.rotation_axis = v;
                gg.has_rotation_axis = true;
                commit(next, QStringLiteral("Edit Rotation Axis"), true);
            });
            addBool(QStringLiteral("Custom Rotation Center"), g.has_rotation_center, [this, idx, commit](bool on) {
                SimulationModel next = model_;
                auto& gg = next.deck.geometries[static_cast<std::size_t>(idx)];
                gg.has_rotation_center = on;
                if (on && gg.rotation_center[0] == 0.0 && gg.rotation_center[1] == 0.0 && gg.rotation_center[2] == 0.0) {
                    if (gg.kind == coollbm::generic::GeometryKind::Stl) gg.rotation_center = gg.translate;
                    else if (gg.kind == coollbm::generic::GeometryKind::Box && gg.has_min_max) {
                        gg.rotation_center = {0.5 * (gg.min_corner[0] + gg.max_corner[0]),
                                              0.5 * (gg.min_corner[1] + gg.max_corner[1]),
                                              0.5 * (gg.min_corner[2] + gg.max_corner[2])};
                    } else gg.rotation_center = gg.center;
                }
                commit(next, QStringLiteral("Toggle Custom Rotation Center"), true);
            });
            if (g.has_rotation_center) {
                addVec3(QStringLiteral("Rotation Center"), g.rotation_center, 5, [this, idx, commit](auto v) {
                    SimulationModel next = model_;
                    auto& gg = next.deck.geometries[static_cast<std::size_t>(idx)];
                    gg.rotation_center = v;
                    gg.has_rotation_center = true;
                    commit(next, QStringLiteral("Edit Rotation Center"), true);
                });
            }
            addDouble(QStringLiteral("Initial Phase Angle"), g.initial_angle_deg, -360.0, 360.0, 2, 5.0, QStringLiteral("deg"), [this, idx, commit](double v) {
                SimulationModel next = model_; next.deck.geometries[static_cast<std::size_t>(idx)].initial_angle_deg = v; commit(next, QStringLiteral("Edit Initial Phase Angle"), true);
            });
            addDouble(QStringLiteral("Spin-Up Ramp Duration"), g.ramp_duration, 0.0, 1e6, 5, 0.01, si ? QStringLiteral("s") : QStringLiteral("steps"), [this, idx, commit](double v) {
                SimulationModel next = model_; next.deck.geometries[static_cast<std::size_t>(idx)].ramp_duration = v; commit(next, QStringLiteral("Edit Ramp Duration"), false);
            });
            addInt(QStringLiteral("Spin-Up Ramp Steps"), clampInt(g.ramp_steps, 0, 10000000), 0, 10000000, QStringLiteral("steps"), [this, idx, commit](int v) {
                SimulationModel next = model_; next.deck.geometries[static_cast<std::size_t>(idx)].ramp_steps = static_cast<std::uint64_t>(v); commit(next, QStringLiteral("Edit Ramp Steps"), false);
            });
            addBool(QStringLiteral("Moving Voxels (Dynamic Mesh)"), g.moving_voxels, [this, idx, commit](bool on) {
                SimulationModel next = model_; next.deck.geometries[static_cast<std::size_t>(idx)].moving_voxels = on; commit(next, QStringLiteral("Toggle Moving Voxels"), true);
            });
            addVec3(QStringLiteral("Angular Velocity (vector)"), g.angular_velocity, 5, [this, idx, commit](auto v) {
                SimulationModel next = model_;
                auto& gg = next.deck.geometries[static_cast<std::size_t>(idx)];
                gg.angular_velocity = v;
                if (v[0] != 0.0 || v[1] != 0.0 || v[2] != 0.0) gg.rpm = 0.0;
                commit(next, QStringLiteral("Edit Angular Velocity"), true);
            });
            if (g.is_rotating()) {
                const SimulationDiagnostics diag = model_.computeDiagnostics();
                const double omegaPhys = std::fabs(g.rpm) > 1.0e-12
                    ? (std::fabs(g.rpm) * 2.0 * 3.14159265358979323846 / 60.0)
                    : std::sqrt(g.angular_velocity[0] * g.angular_velocity[0] +
                                g.angular_velocity[1] * g.angular_velocity[1] +
                                g.angular_velocity[2] * g.angular_velocity[2]);
                const double dtStep = (si && diag.valid && diag.dt > 0.0) ? diag.dt : 1.0;
                const double omegaStep = omegaPhys * dtStep;
                const double stepsPerRev = omegaStep > 1.0e-12 ? (2.0 * 3.14159265358979323846 / omegaStep) : 0.0;
                addReadOnly(QStringLiteral("Angular Speed"),
                            QStringLiteral("%1 rad/%2 (%3 steps/rev)")
                                .arg(omegaPhys, 0, 'f', 3)
                                .arg(si ? QStringLiteral("s") : QStringLiteral("step"))
                                .arg(stepsPerRev, 0, 'f', 0));
            }
            addOptionalDouble(QStringLiteral("Surface Temperature"), g.temperature, model_.deck.reference_temperature, 0.0, 1e5, 2, QStringLiteral("K"), [this, idx, commit](auto opt) {
                SimulationModel next = model_; next.deck.geometries[static_cast<std::size_t>(idx)].temperature = opt; commit(next, QStringLiteral("Edit Part Temperature"), false);
            });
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
        addInt(QStringLiteral("Random Seed"), clampInt(model_.deck.vk_inlet.seed, 0, 2147483647), 0, 2147483647, QString(), [this, commit](int v) {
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

    if (nodeKey == QStringLiteral("solver.time") || nodeKey == QStringLiteral("solver.root") ||
        nodeKey == QStringLiteral("stopping.root") || nodeKey == QStringLiteral("stopping.criteria")) {
        resetGrid(QStringLiteral("Time Marching & Stopping Criteria"));
        addSection(QStringLiteral("Time Marching & Duration"));
        addCombo(QStringLiteral("Stopping Mode"), {QStringLiteral("Maximum Steps"), QStringLiteral("Maximum Physical Time")},
                 model_.deck.has_steps ? 0 : 1, [this, commit](int idx) {
                     SimulationModel next = model_;
                     next.deck.has_steps = (idx == 0);
                     next.deck.has_duration = (idx == 1);
                     if (next.deck.has_duration && !(next.deck.duration > 0.0)) {
                         const SimulationDiagnostics d = next.computeDiagnostics();
                         next.deck.duration = std::max(1.0e-3, static_cast<double>(std::max<std::uint64_t>(1u, d.steps)) * std::max(1.0e-9, d.dt));
                     }
                     if (next.deck.has_steps && next.deck.steps == 0u) {
                         next.deck.steps = std::max<std::uint64_t>(1u, next.deck.resolved_steps);
                     }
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
        addSection(QStringLiteral("Physical Convergence & Divergence Guard"));
        addOptionalDouble(QStringLiteral("Residual |du| Target"), model_.deck.stop_residual_u, 1.0e-5, 1.0e-12, 1.0, 8, QString(), [this, commit](auto opt) {
            SimulationModel next = model_; next.deck.stop_residual_u = opt; commit(next, QStringLiteral("Edit Residual Target"), false);
        });
        addInt(QStringLiteral("Convergence Patience"), static_cast<int>(model_.deck.stop_residual_patience), 1, 1000, QStringLiteral("samples"), [this, commit](int v) {
            SimulationModel next = model_; next.deck.stop_residual_patience = static_cast<std::uint32_t>(v); commit(next, QStringLiteral("Edit Convergence Patience"), false);
        });
        addDouble(QStringLiteral("Max Mach Guard (0=Off)"), model_.deck.stop_max_mach_guard, 0.0, 2.0, 3, 0.05, QString(), [this, commit](double v) {
            SimulationModel next = model_; next.deck.stop_max_mach_guard = v; commit(next, QStringLiteral("Edit Max Mach Guard"), false);
        });
        return;
    }

    if (nodeKey == QStringLiteral("solver.stats")) {
        resetGrid(QStringLiteral("Field Mean & Turbulence Statistics"));
        addSection(QStringLiteral("Field Mean & Turbulence Statistics"));
        addBool(QStringLiteral("Enabled"), model_.deck.statistics_enabled, [this, commit](bool on) {
            SimulationModel next = model_; next.deck.statistics_enabled = on; commit(next, QStringLiteral("Toggle Statistics"), false);
        });
        addInt(QStringLiteral("Start Step"), clampInt(model_.deck.statistics_start_step, 0, 2000000000), 0, 2000000000, QStringLiteral("steps"), [this, commit](int v) {
            SimulationModel next = model_; next.deck.statistics_start_step = static_cast<std::uint64_t>(v); next.deck.has_statistics_start_step = (v > 0);
            commit(next, QStringLiteral("Edit Statistics Start Step"), false);
        });
        addInt(QStringLiteral("Window Steps"), clampInt(model_.deck.statistics_window_steps, 0, 2000000000), 0, 2000000000, QStringLiteral("steps"), [this, commit](int v) {
            SimulationModel next = model_; next.deck.statistics_window_steps = static_cast<std::uint64_t>(v); commit(next, QStringLiteral("Edit Statistics Window"), false);
        });
        addInt(QStringLiteral("Sampling Stride"), clampInt(model_.deck.statistics_stride, 1, 100000), 1, 100000, QStringLiteral("steps"), [this, commit](int v) {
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

    if (nodeKey == QStringLiteral("solver.acoustics")) {
        resetGrid(QStringLiteral("Aeroacoustics (GPU-Resident)"));
        const auto& ac = model_.deck.acoustics;
        const bool si = (model_.deck.unit_mode == coollbm::generic::UnitMode::SI);
        addSection(QStringLiteral("General Acoustics Settings"));
        addBool(QStringLiteral("Enabled"), ac.enabled, [this, commit](bool on) {
            SimulationModel next = model_; next.deck.acoustics.enabled = on; commit(next, QStringLiteral("Toggle Aeroacoustics"), true);
        });
        addInt(QStringLiteral("Start Step"), static_cast<int>(qMin<std::uint64_t>(ac.start_step, 100000000ULL)), 0, 100000000, QString(), [this, commit](int v) {
            SimulationModel next = model_; next.deck.acoustics.start_step = static_cast<std::uint64_t>(v); commit(next, QStringLiteral("Edit Acoustics Start Step"), false);
        });
        addInt(QStringLiteral("Sample Stride (Steps)"), static_cast<int>(qMin<std::uint64_t>(ac.sample_stride, 100000ULL)), 1, 100000, QString(), [this, commit](int v) {
            SimulationModel next = model_; next.deck.acoustics.sample_stride = static_cast<std::uint64_t>(v); commit(next, QStringLiteral("Edit Acoustics Sample Stride"), false);
        });
        addDouble(QStringLiteral("SPL Reference Pressure"), ac.reference_pressure, 1e-9, 1e4, 7, 1e-6, si ? QStringLiteral("Pa") : QStringLiteral("lbm"), [this, commit](double v) {
            SimulationModel next = model_; next.deck.acoustics.reference_pressure = v; commit(next, QStringLiteral("Edit SPL Reference Pressure"), false);
        });
        addDouble(QStringLiteral("Ambient Pressure (0=Auto)"), ac.ambient_pressure, 0.0, 1e7, 3, 100.0, si ? QStringLiteral("Pa") : QStringLiteral("lbm"), [this, commit](double v) {
            SimulationModel next = model_; next.deck.acoustics.ambient_pressure = v; commit(next, QStringLiteral("Edit Ambient Pressure"), false);
        });
        addDouble(QStringLiteral("Speed of Sound (0=LBM Exact)"), ac.speed_of_sound, 0.0, 5000.0, 3, 1.0, si ? QStringLiteral("m/s") : QStringLiteral("lu/ts"), [this, commit](double v) {
            SimulationModel next = model_; next.deck.acoustics.speed_of_sound = v; commit(next, QStringLiteral("Edit Sound Speed"), false);
        });
        addVec3(QStringLiteral("Freestream Velocity U_inf"), ac.freestream_velocity, 4, [this, commit](auto v) {
            SimulationModel next = model_; next.deck.acoustics.freestream_velocity = v; commit(next, QStringLiteral("Edit Acoustic Freestream Velocity"), false);
        });
        addSection(QStringLiteral("C++ Spectral Post-Processing"));
        addBool(QStringLiteral("Compute Welch PSD & 1/3-Octave"), ac.compute_spectra, [this, commit](bool on) {
            SimulationModel next = model_; next.deck.acoustics.compute_spectra = on; commit(next, QStringLiteral("Toggle Acoustic Spectra"), false);
        });
        addInt(QStringLiteral("Welch Segments"), static_cast<int>(ac.welch_segments), 1, 64, QString(), [this, commit](int v) {
            SimulationModel next = model_; next.deck.acoustics.welch_segments = static_cast<std::uint32_t>(v); commit(next, QStringLiteral("Edit Welch Segments"), false);
        });
        addSection(QStringLiteral("Quick Actions"));
        addPicker(QStringLiteral("Near-Field Microphones"), QStringLiteral("%1 group(s) — Add Point Mic...").arg(ac.microphones.size()),
                  QStringLiteral("Add a near-field direct microphone"), [this]() { emit addAcousticMicrophoneRequested(QStringLiteral("Point")); });
        addPicker(QStringLiteral("Far-Field FWH Observers"), QStringLiteral("%1 group(s) — Add Directivity Ring...").arg(ac.fwh.observers.size()),
                  QStringLiteral("Add a circular far-field FWH observer array"), [this]() { emit addAcousticObserverRequested(QStringLiteral("Circle")); });
        return;
    }

    if (nodeKey == QStringLiteral("acoustics.near_field")) {
        resetGrid(QStringLiteral("Near-Field Direct Resolution"));
        const auto& nf = model_.deck.acoustics.near_field;
        addSection(QStringLiteral("Near-Field Direct Acoustics"));
        addBool(QStringLiteral("Near-Field Enabled"), nf.enabled, [this, commit](bool on) {
            SimulationModel next = model_;
            next.deck.acoustics.near_field.enabled = on;
            if (on) next.deck.acoustics.enabled = true;
            commit(next, QStringLiteral("Toggle Near-Field Acoustics"), true);
        });
        addBool(QStringLiteral("Trilinear DDF Interpolation"), nf.trilinear_interpolation, [this, commit](bool on) {
            SimulationModel next = model_; next.deck.acoustics.near_field.trilinear_interpolation = on; commit(next, QStringLiteral("Toggle Mic Interpolation"), false);
        });
        addSection(QStringLiteral("Volumetric / Planar Acoustic Field (p', p_rms, OASPL)"));
        addBool(QStringLiteral("Accumulate 3D/ROI Field"), nf.field_enabled, [this, commit](bool on) {
            SimulationModel next = model_; next.deck.acoustics.near_field.field_enabled = on; commit(next, QStringLiteral("Toggle Acoustic Field"), true);
        });
        addInt(QStringLiteral("Field Stride (Steps)"), static_cast<int>(qMin<std::uint64_t>(nf.field_stride, 100000ULL)), 1, 100000, QString(), [this, commit](int v) {
            SimulationModel next = model_; next.deck.acoustics.near_field.field_stride = static_cast<std::uint64_t>(v); commit(next, QStringLiteral("Edit Acoustic Field Stride"), false);
        });
        addBool(QStringLiteral("Limit to 3D ROI / Slice"), nf.roi_enabled, [this, commit](bool on) {
            SimulationModel next = model_; next.deck.acoustics.near_field.roi_enabled = on; commit(next, QStringLiteral("Toggle Acoustic ROI"), true);
        });
        addVec3(QStringLiteral("ROI Min"), nf.roi_min, 4, [this, commit](auto v) {
            SimulationModel next = model_; next.deck.acoustics.near_field.roi_min = v; commit(next, QStringLiteral("Edit Acoustic ROI Min"), true);
        });
        addVec3(QStringLiteral("ROI Max"), nf.roi_max, 4, [this, commit](auto v) {
            SimulationModel next = model_; next.deck.acoustics.near_field.roi_max = v; commit(next, QStringLiteral("Edit Acoustic ROI Max"), true);
        });
        addSection(QStringLiteral("Microphone Arrays"));
        addPicker(QStringLiteral("Add Point Microphone"), QStringLiteral("Create Point Mic..."), QStringLiteral("Add a point microphone"),
                  [this]() { emit addAcousticMicrophoneRequested(QStringLiteral("Point")); });
        addPicker(QStringLiteral("Add Linear Array"), QStringLiteral("Create Line Array..."), QStringLiteral("Add a linear microphone array"),
                  [this]() { emit addAcousticMicrophoneRequested(QStringLiteral("Line")); });
        addPicker(QStringLiteral("Add Circular Array"), QStringLiteral("Create Polar Ring..."), QStringLiteral("Add a circular microphone array"),
                  [this]() { emit addAcousticMicrophoneRequested(QStringLiteral("Circle")); });
        return;
    }

    if (nodeKey == QStringLiteral("acoustics.fwh")) {
        resetGrid(QStringLiteral("Far-Field FWH Acoustic Analogy"));
        const auto& fw = model_.deck.acoustics.fwh;
        addSection(QStringLiteral("Ffowcs Williams-Hawkings (GPU Source-Time-Dominant)"));
        addBool(QStringLiteral("FWH Enabled"), fw.enabled, [this, commit](bool on) {
            SimulationModel next = model_;
            next.deck.acoustics.fwh.enabled = on;
            if (on) next.deck.acoustics.enabled = true;
            commit(next, QStringLiteral("Toggle Far-Field FWH"), true);
        });
        addCombo(QStringLiteral("Surface Geometry"),
                 {QStringLiteral("Box (6-Face)"), QStringLiteral("Sphere"), QStringLiteral("Cylinder"), QStringLiteral("STL Mesh")},
                 static_cast<int>(fw.surface_kind), [this, commit](int idx) {
                     SimulationModel next = model_;
                     next.deck.acoustics.fwh.surface_kind = static_cast<coollbm::acoustics::FwhSurfaceKind>(idx);
                     commit(next, QStringLiteral("Change FWH Surface Kind"), true);
                 });
        addCombo(QStringLiteral("Surface Formulation"),
                 {QStringLiteral("Permeable (Porous / di Francescantonio)"), QStringLiteral("Impermeable (Solid Wall / Curle)")},
                 static_cast<int>(fw.surface_type), [this, commit](int idx) {
                     SimulationModel next = model_;
                     next.deck.acoustics.fwh.surface_type = static_cast<coollbm::acoustics::FwhSurfaceType>(idx);
                     commit(next, QStringLiteral("Change FWH Surface Type"), false);
                 });
        addBool(QStringLiteral("Convective Form 1C (Mean Flow)"), fw.convective, [this, commit](bool on) {
            SimulationModel next = model_; next.deck.acoustics.fwh.convective = on; commit(next, QStringLiteral("Toggle Convective FWH"), false);
        });
        addDouble(QStringLiteral("Panel Spacing"), fw.panel_spacing_lu, 0.25, 32.0, 2, 0.25, QStringLiteral("lu"), [this, commit](double v) {
            SimulationModel next = model_; next.deck.acoustics.fwh.panel_spacing_lu = v; commit(next, QStringLiteral("Edit FWH Panel Spacing"), false);
        });
        addDouble(QStringLiteral("Normal Offset (0=Auto)"), fw.sample_offset_lu, 0.0, 8.0, 2, 0.25, QStringLiteral("lu"), [this, commit](double v) {
            SimulationModel next = model_; next.deck.acoustics.fwh.sample_offset_lu = v; commit(next, QStringLiteral("Edit FWH Sample Offset"), false);
        });
        addBool(QStringLiteral("Trilinear DDF Interpolation"), fw.trilinear_interpolation, [this, commit](bool on) {
            SimulationModel next = model_; next.deck.acoustics.fwh.trilinear_interpolation = on; commit(next, QStringLiteral("Toggle FWH Interpolation"), false);
        });

        addSection(QStringLiteral("Surface Dimensions"));
        if (fw.surface_kind == coollbm::acoustics::FwhSurfaceKind::Box) {
            addVec3(QStringLiteral("Box Min"), fw.min_corner, 4, [this, commit](auto v) {
                SimulationModel next = model_; next.deck.acoustics.fwh.min_corner = v; commit(next, QStringLiteral("Edit FWH Box Min"), true);
            });
            addVec3(QStringLiteral("Box Max"), fw.max_corner, 4, [this, commit](auto v) {
                SimulationModel next = model_; next.deck.acoustics.fwh.max_corner = v; commit(next, QStringLiteral("Edit FWH Box Max"), true);
            });
            addSection(QStringLiteral("Wake-Crossing Mitigation (Open Faces)"));
            const char* faceNames[6] = {"Omit West (-X)", "Omit East (+X)", "Omit South (-Y)", "Omit North (+Y)", "Omit Bottom (-Z)", "Omit Top (+Z)"};
            for (int f = 0; f < 6; ++f) {
                const std::uint32_t bit = 1u << static_cast<std::uint32_t>(f);
                addBool(QString::fromLatin1(faceNames[f]), (fw.open_face_mask & bit) != 0u, [this, commit, bit](bool on) {
                    SimulationModel next = model_;
                    if (on) next.deck.acoustics.fwh.open_face_mask |= bit;
                    else next.deck.acoustics.fwh.open_face_mask &= ~bit;
                    commit(next, QStringLiteral("Edit FWH Open Faces"), true);
                });
            }
        } else if (fw.surface_kind == coollbm::acoustics::FwhSurfaceKind::Sphere) {
            addVec3(QStringLiteral("Center"), fw.center, 4, [this, commit](auto v) {
                SimulationModel next = model_; next.deck.acoustics.fwh.center = v; commit(next, QStringLiteral("Edit FWH Sphere Center"), true);
            });
            addDouble(QStringLiteral("Radius"), fw.radius, 1e-6, 1e6, 4, 0.1, QString(), [this, commit](double v) {
                SimulationModel next = model_; next.deck.acoustics.fwh.radius = v; commit(next, QStringLiteral("Edit FWH Sphere Radius"), true);
            });
            addInt(QStringLiteral("Min Tessellation"), static_cast<int>(fw.tessellation), 8, 256, QString(), [this, commit](int v) {
                SimulationModel next = model_; next.deck.acoustics.fwh.tessellation = static_cast<std::uint32_t>(v); commit(next, QStringLiteral("Edit FWH Tessellation"), false);
            });
        } else if (fw.surface_kind == coollbm::acoustics::FwhSurfaceKind::Cylinder) {
            addVec3(QStringLiteral("Center"), fw.center, 4, [this, commit](auto v) {
                SimulationModel next = model_; next.deck.acoustics.fwh.center = v; commit(next, QStringLiteral("Edit FWH Cylinder Center"), true);
            });
            addDouble(QStringLiteral("Radius"), fw.radius, 1e-6, 1e6, 4, 0.1, QString(), [this, commit](double v) {
                SimulationModel next = model_; next.deck.acoustics.fwh.radius = v; commit(next, QStringLiteral("Edit FWH Cylinder Radius"), true);
            });
            addDouble(QStringLiteral("Height"), fw.height, 1e-6, 1e6, 4, 0.1, QString(), [this, commit](double v) {
                SimulationModel next = model_; next.deck.acoustics.fwh.height = v; commit(next, QStringLiteral("Edit FWH Cylinder Height"), true);
            });
            addCombo(QStringLiteral("Axis"), {QStringLiteral("X"), QStringLiteral("Y"), QStringLiteral("Z")},
                     fw.axis == 'x' ? 0 : (fw.axis == 'y' ? 1 : 2), [this, commit](int idx) {
                         SimulationModel next = model_; next.deck.acoustics.fwh.axis = (idx == 0 ? 'x' : (idx == 1 ? 'y' : 'z'));
                         commit(next, QStringLiteral("Edit FWH Cylinder Axis"), true);
                     });
            addBool(QStringLiteral("Include End Caps"), fw.include_caps, [this, commit](bool on) {
                SimulationModel next = model_; next.deck.acoustics.fwh.include_caps = on; commit(next, QStringLiteral("Toggle FWH Cylinder Caps"), true);
            });
        } else {
            addFile(QStringLiteral("STL Surface File"), QString::fromStdString(fw.stl_file),
                    QStringLiteral("STL Meshes (*.stl);;All (*.*)"), [this, commit](const QString& p) {
                        SimulationModel next = model_; next.deck.acoustics.fwh.stl_file = p.toStdString(); commit(next, QStringLiteral("Set FWH STL File"), true);
                    });
            addVec3(QStringLiteral("Translate"), fw.translate, 4, [this, commit](auto v) {
                SimulationModel next = model_; next.deck.acoustics.fwh.translate = v; commit(next, QStringLiteral("Edit FWH STL Translate"), true);
            });
            addVec3(QStringLiteral("Rotate (deg)"), fw.rotate_deg, 2, [this, commit](auto v) {
                SimulationModel next = model_; next.deck.acoustics.fwh.rotate_deg = v; commit(next, QStringLiteral("Edit FWH STL Rotation"), true);
            });
            addDouble(QStringLiteral("Scale"), fw.scale, 1e-6, 1e6, 4, 0.1, QString(), [this, commit](double v) {
                SimulationModel next = model_; next.deck.acoustics.fwh.scale = v; commit(next, QStringLiteral("Edit FWH STL Scale"), true);
            });
        }
        addSection(QStringLiteral("Rotating Machinery Coupling (Moving Farassat 1A)"));
        addBool(QStringLiteral("Rotating FWH Surface"), fw.rotating, [this, commit](bool on) {
            SimulationModel next = model_;
            next.deck.acoustics.fwh.rotating = on;
            if (!on) next.deck.acoustics.fwh.lrf_zone.clear();
            commit(next, QStringLiteral("Toggle Rotating FWH Surface"), true);
        });
        if (fw.rotating || !fw.lrf_zone.empty()) {
            QStringList linkChoices;
            linkChoices << QStringLiteral("(Manual Kinematics)");
            int linkIdx = 0;
            for (const auto& bx : model_.deck.nesting_boxes) {
                if (!bx.rotating_frame) continue;
                const QString nm = QString::fromStdString(bx.name);
                if (!nm.isEmpty()) {
                    if (bx.name == fw.lrf_zone) linkIdx = linkChoices.size();
                    linkChoices << nm;
                }
            }
            for (const auto& g : model_.deck.geometries) {
                const bool isRot = (std::abs(g.rpm) > 0.0) ||
                                   (g.angular_velocity[0] != 0.0 || g.angular_velocity[1] != 0.0 || g.angular_velocity[2] != 0.0);
                if (!isRot) continue;
                const QString nm = QString::fromStdString(g.name);
                if (!nm.isEmpty() && !linkChoices.contains(nm)) {
                    if (g.name == fw.lrf_zone) linkIdx = linkChoices.size();
                    linkChoices << nm;
                }
            }
            if (!fw.lrf_zone.empty() && linkIdx == 0) {
                linkIdx = linkChoices.size();
                linkChoices << QString::fromStdString(fw.lrf_zone);
            }
            addCombo(QStringLiteral("Link LRF Zone / Body"), linkChoices, linkIdx, [this, commit, linkChoices](int idx) {
                SimulationModel next = model_;
                if (idx <= 0 || idx >= linkChoices.size()) {
                    next.deck.acoustics.fwh.lrf_zone.clear();
                } else {
                    const std::string target = linkChoices[idx].toStdString();
                    next.deck.acoustics.fwh.lrf_zone = target;
                    next.deck.acoustics.fwh.rotating = true;
                    for (const auto& bx : next.deck.nesting_boxes) {
                        if (bx.rotating_frame && bx.name == target) {
                            next.deck.acoustics.fwh.rotation_center = bx.has_rotation_center ? bx.rotation_center
                                : std::array<double, 3>{
                                    0.5 * (bx.min_corner[0] + bx.max_corner[0]),
                                    0.5 * (bx.min_corner[1] + bx.max_corner[1]),
                                    0.5 * (bx.min_corner[2] + bx.max_corner[2])};
                            next.deck.acoustics.fwh.rotation_axis = bx.rotation_axis;
                            next.deck.acoustics.fwh.rpm = bx.rpm;
                            next.deck.acoustics.fwh.angular_velocity = bx.angular_velocity;
                            next.deck.acoustics.fwh.initial_angle_deg = bx.initial_angle_deg;
                            next.deck.acoustics.fwh.ramp_duration = bx.ramp_duration;
                            break;
                        }
                    }
                    for (const auto& g : next.deck.geometries) {
                        if (g.name == target) {
                            next.deck.acoustics.fwh.rotation_center = g.has_rotation_center ? g.rotation_center : g.center;
                            next.deck.acoustics.fwh.rotation_axis = g.rotation_axis;
                            next.deck.acoustics.fwh.rpm = g.rpm;
                            next.deck.acoustics.fwh.angular_velocity = g.angular_velocity;
                            next.deck.acoustics.fwh.initial_angle_deg = g.initial_angle_deg;
                            next.deck.acoustics.fwh.ramp_duration = g.ramp_duration;
                            break;
                        }
                    }
                }
                commit(next, QStringLiteral("Link FWH Rotation Kinematics"), true);
            });
            addVec3(QStringLiteral("Rotation Center"), fw.rotation_center, 4, [this, commit](auto v) {
                SimulationModel next = model_; next.deck.acoustics.fwh.rotation_center = v; commit(next, QStringLiteral("Edit FWH Rotation Center"), true);
            });
            addVec3(QStringLiteral("Rotation Axis"), fw.rotation_axis, 4, [this, commit](auto v) {
                SimulationModel next = model_; next.deck.acoustics.fwh.rotation_axis = v; commit(next, QStringLiteral("Edit FWH Rotation Axis"), true);
            });
            addDouble(QStringLiteral("Rotation Speed"), fw.rpm, -200000.0, 200000.0, 2, 100.0, QStringLiteral("RPM"), [this, commit](double v) {
                SimulationModel next = model_; next.deck.acoustics.fwh.rpm = v; commit(next, QStringLiteral("Edit FWH RPM"), false);
            });
            addDouble(QStringLiteral("Initial Angle"), fw.initial_angle_deg, -360.0, 360.0, 2, 15.0, QStringLiteral("deg"), [this, commit](double v) {
                SimulationModel next = model_; next.deck.acoustics.fwh.initial_angle_deg = v; commit(next, QStringLiteral("Edit FWH Initial Angle"), false);
            });
            addDouble(QStringLiteral("Spin-Up Ramp"), fw.ramp_duration, 0.0, 1e6, 4, 0.01,
                      (model_.deck.unit_mode == coollbm::generic::UnitMode::SI) ? QStringLiteral("s") : QStringLiteral("steps"),
                      [this, commit](double v) {
                          SimulationModel next = model_; next.deck.acoustics.fwh.ramp_duration = v; commit(next, QStringLiteral("Edit FWH Spin-Up Ramp"), false);
                      });
        }
        addSection(QStringLiteral("Far-Field Observers"));
        addPicker(QStringLiteral("Add Point Observer"), QStringLiteral("Create Point Observer..."), QStringLiteral("Add a far-field observer point"),
                  [this]() { emit addAcousticObserverRequested(QStringLiteral("Point")); });
        addPicker(QStringLiteral("Add Directivity Ring"), QStringLiteral("Create Polar Observer Ring..."), QStringLiteral("Add a circular far-field directivity ring"),
                  [this]() { emit addAcousticObserverRequested(QStringLiteral("Circle")); });
        return;
    }

    if (nodeKey.startsWith(QStringLiteral("acoustics.mic:")) || nodeKey.startsWith(QStringLiteral("acoustics.observer:"))) {
        const bool isObs = nodeKey.startsWith(QStringLiteral("acoustics.observer:"));
        const int idx = nodeKey.mid(isObs ? 19 : 14).toInt();
        const auto& vec = isObs ? model_.deck.acoustics.fwh.observers : model_.deck.acoustics.microphones;
        if (idx < 0 || idx >= static_cast<int>(vec.size())) return;
        const auto& r = vec[static_cast<std::size_t>(idx)];
        resetGrid(QStringLiteral("%1: %2").arg(isObs ? QStringLiteral("FWH Observer") : QStringLiteral("Near-Field Mic"),
                                               QString::fromStdString(r.name)));
        auto mutate = [this, commit, isObs, idx](auto fn, const QString& desc) {
            SimulationModel next = model_;
            auto& targetVec = isObs ? next.deck.acoustics.fwh.observers : next.deck.acoustics.microphones;
            if (idx >= 0 && idx < static_cast<int>(targetVec.size())) {
                fn(targetVec[static_cast<std::size_t>(idx)]);
                commit(next, desc, true);
            }
        };
        addSection(isObs ? QStringLiteral("Far-Field Observer Array") : QStringLiteral("Near-Field Microphone Array"));
        addText(QStringLiteral("Name"), QString::fromStdString(r.name), [mutate](const QString& v) {
            mutate([&](auto& item) { item.name = v.trimmed().toStdString(); }, QStringLiteral("Rename Acoustic Receiver"));
        });
        addCombo(QStringLiteral("Array Kind"), {QStringLiteral("Point"), QStringLiteral("Line Array"), QStringLiteral("Circular / Polar Arc")},
                 static_cast<int>(r.kind), [mutate](int k) {
                     mutate([&](auto& item) { item.kind = static_cast<coollbm::acoustics::ArrayKind>(k); }, QStringLiteral("Change Acoustic Receiver Kind"));
                 });
        if (r.kind == coollbm::acoustics::ArrayKind::Point) {
            addVec3(QStringLiteral("Position"), r.position, 4, [mutate](auto v) {
                mutate([&](auto& item) { item.position = v; }, QStringLiteral("Edit Acoustic Position"));
            });
        } else if (r.kind == coollbm::acoustics::ArrayKind::Line) {
            addVec3(QStringLiteral("Start"), r.start, 4, [mutate](auto v) {
                mutate([&](auto& item) { item.start = v; }, QStringLiteral("Edit Array Start"));
            });
            addVec3(QStringLiteral("End"), r.end, 4, [mutate](auto v) {
                mutate([&](auto& item) { item.end = v; }, QStringLiteral("Edit Array End"));
            });
            addInt(QStringLiteral("Count"), static_cast<int>(r.count), 1, 2048, QString(), [mutate](int c) {
                mutate([&](auto& item) { item.count = static_cast<std::uint32_t>(c); }, QStringLiteral("Edit Array Count"));
            });
        } else {
            addVec3(QStringLiteral("Center"), r.center, 4, [mutate](auto v) {
                mutate([&](auto& item) { item.center = v; }, QStringLiteral("Edit Ring Center"));
            });
            addVec3(QStringLiteral("Normal Axis"), r.axis, 4, [mutate](auto v) {
                mutate([&](auto& item) { item.axis = v; }, QStringLiteral("Edit Ring Axis"));
            });
            addDouble(QStringLiteral("Radius"), r.radius, 1e-6, 1e7, 4, 0.5, QString(), [mutate](double rad) {
                mutate([&](auto& item) { item.radius = rad; }, QStringLiteral("Edit Ring Radius"));
            });
            addDouble(QStringLiteral("Start Angle"), r.start_angle_deg, -360.0, 360.0, 1, 15.0, QStringLiteral("deg"), [mutate](double a) {
                mutate([&](auto& item) { item.start_angle_deg = a; }, QStringLiteral("Edit Ring Start Angle"));
            });
            addDouble(QStringLiteral("End Angle"), r.end_angle_deg, -360.0, 720.0, 1, 15.0, QStringLiteral("deg"), [mutate](double a) {
                mutate([&](auto& item) { item.end_angle_deg = a; }, QStringLiteral("Edit Ring End Angle"));
            });
            addInt(QStringLiteral("Count"), static_cast<int>(r.count), 1, 2048, QString(), [mutate](int c) {
                mutate([&](auto& item) { item.count = static_cast<std::uint32_t>(c); }, QStringLiteral("Edit Ring Count"));
            });
        }
        if (!isObs) {
            addBool(QStringLiteral("Co-Rotating Frame (LRF)"), r.co_rotating, [mutate](bool on) {
                mutate([&](auto& item) { item.co_rotating = on; }, QStringLiteral("Toggle Co-Rotating Microphone Frame"));
            });
        }
        addPicker(QStringLiteral("Delete"), QStringLiteral("Remove Receiver"), QStringLiteral("Delete this acoustic receiver"), [this, isObs, idx]() {
            if (isObs) emit removeAcousticObserverRequested(idx);
            else emit removeAcousticMicrophoneRequested(idx);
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
        addBool(QStringLiteral("Standard 3D Field"), model_.deck.output_vtk, [this, commit](bool on) {
            SimulationModel next = model_; next.deck.output_vtk = on; commit(next, QStringLiteral("Toggle Standard Field Output"), false);
        });
        addBool(QStringLiteral("Compressed 3D Field"), model_.deck.output_vtkhdf, [this, commit](bool on) {
            SimulationModel next = model_; next.deck.output_vtkhdf = on; commit(next, QStringLiteral("Toggle Compressed Field Output"), false);
        });
        addBool(QStringLiteral("NetCDF Grid"), model_.deck.output_netcdf, [this, commit](bool on) {
            SimulationModel next = model_; next.deck.output_netcdf = on; commit(next, QStringLiteral("Toggle NetCDF Output"), false);
        });
        addBool(QStringLiteral("Raw Binary Field"), model_.deck.output_raw_vtk, [this, commit](bool on) {
            SimulationModel next = model_; next.deck.output_raw_vtk = on; commit(next, QStringLiteral("Toggle Raw Field Output"), false);
        });
        addInt(QStringLiteral("Unsteady Interval"), clampInt(model_.deck.unsteady_interval, 0, 100000000), 0, 100000000, QStringLiteral("steps"), [this, commit](int v) {
            SimulationModel next = model_; next.deck.unsteady_interval = static_cast<std::uint64_t>(v); commit(next, QStringLiteral("Edit Unsteady Interval"), false);
        });
        addInt(QStringLiteral("Unsteady Start Step"), clampInt(model_.deck.unsteady_start_step, 0, 100000000), 0, 100000000, QStringLiteral("steps"), [this, commit](int v) {
            SimulationModel next = model_; next.deck.unsteady_start_step = static_cast<std::uint64_t>(v); commit(next, QStringLiteral("Edit Unsteady Start"), false);
        });

        addSection(QStringLiteral("3D Bounding Box Output"));
        addBool(QStringLiteral("Restrict to 3D Box"), model_.deck.output_clip_enabled, [this, commit](bool on) {
            SimulationModel next = model_;
            next.deck.output_clip_enabled = on;
            if (on && (next.deck.output_clip_max[0] <= next.deck.output_clip_min[0] ||
                       next.deck.output_clip_max[1] <= next.deck.output_clip_min[1] ||
                       next.deck.output_clip_max[2] <= next.deck.output_clip_min[2])) {
                const SimulationDiagnostics d = next.computeDiagnostics();
                next.deck.output_clip_min = next.deck.origin;
                next.deck.output_clip_max = {
                    next.deck.origin[0] + d.grid[0] * d.dx,
                    next.deck.origin[1] + d.grid[1] * d.dx,
                    next.deck.origin[2] + d.grid[2] * d.dx
                };
            }
            commit(next, QStringLiteral("Toggle 3D Output Box"), false);
        });
        addVec3(QStringLiteral("Box Min"), model_.deck.output_clip_min, 5, [this, commit](auto v) {
            SimulationModel next = model_; next.deck.output_clip_min = v; commit(next, QStringLiteral("Edit Output Box Min"), false);
        });
        addVec3(QStringLiteral("Box Max"), model_.deck.output_clip_max, 5, [this, commit](auto v) {
            SimulationModel next = model_; next.deck.output_clip_max = v; commit(next, QStringLiteral("Edit Output Box Max"), false);
        });
        addInt(QStringLiteral("Output Stride"), static_cast<int>(qMax<std::uint32_t>(1u, model_.deck.output_stride)), 1, 64, QStringLiteral("cells"), [this, commit](int v) {
            SimulationModel next = model_; next.deck.output_stride = static_cast<std::uint32_t>(v); commit(next, QStringLiteral("Edit Output Stride"), false);
        });

        addSection(QStringLiteral("Periodic Rolling Auto-Checkpoint"));
        addInt(QStringLiteral("Interval (Steps, 0=Off)"), static_cast<int>(qMin<std::uint64_t>(model_.deck.checkpoint_interval_steps, 100000000ULL)), 0, 100000000, QStringLiteral("steps"), [this, commit](int v) {
            SimulationModel next = model_; next.deck.checkpoint_interval_steps = static_cast<std::uint64_t>(v); commit(next, QStringLiteral("Edit Auto-Checkpoint Steps"), false);
        });
        addDouble(QStringLiteral("Interval (Minutes, 0=Off)"), model_.deck.checkpoint_interval_minutes, 0.0, 1440.0, 1, 5.0, QStringLiteral("min"), [this, commit](double v) {
            SimulationModel next = model_; next.deck.checkpoint_interval_minutes = v; commit(next, QStringLiteral("Edit Auto-Checkpoint Minutes"), false);
        });
        addInt(QStringLiteral("Rolling Keep Count"), static_cast<int>(qBound<std::uint32_t>(1u, model_.deck.checkpoint_keep_count, 16u)), 1, 16, QStringLiteral("files"), [this, commit](int v) {
            SimulationModel next = model_; next.deck.checkpoint_keep_count = static_cast<std::uint32_t>(v); commit(next, QStringLiteral("Edit Checkpoint Keep Count"), false);
        });
        return;
    }

    if (nodeKey == QStringLiteral("derived.root")) {
        resetGrid(QStringLiteral("Derived Parts"));
        addSection(QStringLiteral("Summary"));
        addReadOnly(QStringLiteral("Extracted Parts"), QString::number(model_.derivedParts.size()));
        addReadOnly(QStringLiteral("Probes"), QString::number(model_.deck.probes.size()));
        return;
    }

    if (nodeKey.startsWith(QStringLiteral("derived.item:"))) {
        const QString id = nodeKey.mid(13);
        const auto* dp = model_.findDerivedPart(id);
        if (dp) {
            resetGrid(dp->name);
            addSection(derivedPartKindName(dp->kind));
            addText(QStringLiteral("Name"), dp->name, [this, id, commit](const QString& v) {
                const QString trimmed = v.trimmed();
                if (trimmed.isEmpty()) return;
                SimulationModel next = model_;
                if (auto* p = next.findDerivedPart(id)) p->name = trimmed;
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
                addBool(QStringLiteral("Interactive 3D Box Gizmo"), dp->interactiveBox, [this, id, commit](bool on) {
                    SimulationModel next = model_; if (auto* p = next.findDerivedPart(id)) p->interactiveBox = on; commit(next, QStringLiteral("Toggle Box Gizmo"), true);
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
                addBool(QStringLiteral("Interactive 3D Seed Line"), dp->interactiveLine, [this, id, commit](bool on) {
                    SimulationModel next = model_; if (auto* p = next.findDerivedPart(id)) p->interactiveLine = on; commit(next, QStringLiteral("Toggle Line Gizmo"), true);
                });
            }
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
                const QString trimmed = v.trimmed();
                if (trimmed.isEmpty()) return;
                SimulationModel next = model_; next.deck.probes[static_cast<std::size_t>(idx)].name = trimmed.toStdString(); commit(next, QStringLiteral("Rename Probe"), true);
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
                addInt(QStringLiteral("Sample Points"), clampInt(pr.count, 2, 4096), 2, 4096, QString(), [this, idx, commit](int v) {
                    SimulationModel next = model_; next.deck.probes[static_cast<std::size_t>(idx)].count = static_cast<std::uint32_t>(v); commit(next, QStringLiteral("Edit Probe Count"), false);
                });
            }
            addInt(QStringLiteral("Sampling Interval"), clampInt(pr.interval, 1, 10000000), 1, 10000000, QStringLiteral("steps"), [this, idx, commit](int v) {
                SimulationModel next = model_; next.deck.probes[static_cast<std::size_t>(idx)].interval = static_cast<std::uint64_t>(v); commit(next, QStringLiteral("Edit Probe Interval"), false);
            });
        }
        return;
    }

    if (nodeKey == QStringLiteral("scenes.root")) {
        resetGrid(QStringLiteral("Scenes"));
        addSection(QStringLiteral("Summary"));
        addReadOnly(QStringLiteral("Scene Count"), QString::number(model_.scenes.size()));
        return;
    }

    if (nodeKey.startsWith(QStringLiteral("scene.item:")) || nodeKey.startsWith(QStringLiteral("scene.displayers:"))) {
        const QString scId = nodeKey.section(':', 1, 1);
        const auto* sc = model_.findScene(scId);
        if (sc) {
            resetGrid(sc->name);
            addSection(QStringLiteral("Scene"));
            addText(QStringLiteral("Name"), sc->name, [this, scId, commit](const QString& v) {
                const QString trimmed = v.trimmed();
                if (trimmed.isEmpty()) return;
                SimulationModel next = model_; if (auto* s = next.findScene(scId)) s->name = trimmed; commit(next, QStringLiteral("Rename Scene"), false);
            });
            addReadOnly(QStringLiteral("Displayers"), QString::number(sc->displayers.size()));
            addReadOnly(QStringLiteral("Orientation Axes"), sc->attributes.showOrientationAxes ? QStringLiteral("Visible") : QStringLiteral("Hidden"));
            addReadOnly(QStringLiteral("Coordinate Axes"), sc->attributes.showCoordinateGrid ? QStringLiteral("Visible") : QStringLiteral("Hidden"));
        }
        return;
    }

    if (nodeKey.startsWith(QStringLiteral("scene.attrs:"))) {
        const QString scId = nodeKey.mid(12);
        const auto* sc = model_.findScene(scId);
        if (sc) {
            resetGrid(sc->name + QStringLiteral(" / Attributes"));
            addSection(QStringLiteral("Background & Axes"));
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
                SimulationModel next = model_; if (auto* s = next.findScene(scId)) s->attributes.showOrientationAxes = on; commit(next, QStringLiteral("Toggle Orientation Axes"), true);
            });
            addBool(QStringLiteral("Coordinate Axes"), sc->attributes.showCoordinateGrid, [this, scId, commit](bool on) {
                SimulationModel next = model_; if (auto* s = next.findScene(scId)) s->attributes.showCoordinateGrid = on; commit(next, QStringLiteral("Toggle Coordinate Axes"), true);
            });
            addSection(QStringLiteral("Lighting & Surface"));
            const QStringList rigs = {QStringLiteral("Headlight"), QStringLiteral("SceneLight"), QStringLiteral("Directional")};
            addCombo(QStringLiteral("Lighting Mode"), rigs, qMax(0, rigs.indexOf(sc->attributes.lightingMode)), [this, scId, rigs, commit](int idx) {
                SimulationModel next = model_; if (auto* s = next.findScene(scId)) s->attributes.lightingMode = rigs[idx]; commit(next, QStringLiteral("Change Lighting Mode"), true);
            });
            addDouble(QStringLiteral("Metallic"), sc->attributes.pbrMetallic, 0.0, 1.0, 2, 0.05, QString(), [this, scId, commit](double v) {
                SimulationModel next = model_; if (auto* s = next.findScene(scId)) s->attributes.pbrMetallic = v; commit(next, QStringLiteral("Edit Metallic"), true);
            });
            addDouble(QStringLiteral("Roughness"), sc->attributes.pbrRoughness, 0.05, 1.0, 2, 0.05, QString(), [this, scId, commit](double v) {
                SimulationModel next = model_; if (auto* s = next.findScene(scId)) s->attributes.pbrRoughness = v; commit(next, QStringLiteral("Edit Roughness"), true);
            });
            addSection(QStringLiteral("Ray Tracing"));
            addBool(QStringLiteral("Enable Ray Tracing"), sc->attributes.osprayEnabled, [this, scId, commit](bool on) {
                SimulationModel next = model_; if (auto* s = next.findScene(scId)) s->attributes.osprayEnabled = on; commit(next, QStringLiteral("Toggle Ray Tracing"), true);
            });
            addInt(QStringLiteral("Samples Per Pixel"), sc->attributes.ospraySamples, 1, 128, QString(), [this, scId, commit](int v) {
                SimulationModel next = model_; if (auto* s = next.findScene(scId)) s->attributes.ospraySamples = v; commit(next, QStringLiteral("Edit Ray Tracing Samples"), true);
            });
            addBool(QStringLiteral("Image Denoising"), sc->attributes.osprayDenoiser, [this, scId, commit](bool on) {
                SimulationModel next = model_; if (auto* s = next.findScene(scId)) s->attributes.osprayDenoiser = on; commit(next, QStringLiteral("Toggle Image Denoising"), true);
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
                const QString trimmed = v.trimmed();
                if (trimmed.isEmpty()) return;
                SimulationModel next = model_;
                if (auto* s = next.findScene(scId)) {
                    for (auto& d : s->displayers) if (d.id == dId) d.name = trimmed;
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
            addPicker(QStringLiteral("Parts"),
                      formatPartRefsSummary(disp->partRefs),
                      QStringLiteral("Select parts assigned to this displayer..."),
                      [this, scId, dId, refs = disp->partRefs, commit]() {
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
                addBool(QStringLiteral("Color By Boundary"), disp->colorByBoundaryType, [this, scId, dId, commit](bool on) {
                    SimulationModel next = model_;
                    if (auto* s = next.findScene(scId)) for (auto& d : s->displayers) if (d.id == dId) d.colorByBoundaryType = on;
                    commit(next, QStringLiteral("Toggle Boundary Color"), true);
                });
                addBool(QStringLiteral("Show Probes"), disp->showProbes, [this, scId, dId, commit](bool on) {
                    SimulationModel next = model_;
                    if (auto* s = next.findScene(scId)) for (auto& d : s->displayers) if (d.id == dId) d.showProbes = on;
                    commit(next, QStringLiteral("Toggle Probe Markers"), true);
                });
                addBool(QStringLiteral("Show Acoustics (FWH & Mics)"), disp->showAcoustics, [this, scId, dId, commit](bool on) {
                    SimulationModel next = model_;
                    if (auto* s = next.findScene(scId)) for (auto& d : s->displayers) if (d.id == dId) d.showAcoustics = on;
                    commit(next, QStringLiteral("Toggle Acoustics Overlay"), true);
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
                addCombo(QStringLiteral("Range Mode"),
                         {QStringLiteral("Automatic (Min-Max)"),
                          QStringLiteral("Percentile (1% - 99%)"),
                          QStringLiteral("Percentile (2% - 98%)"),
                          QStringLiteral("User Specified")},
                         disp->autoRange ? 0 : 3,
                         [this, scId, dId, commit](int idx) {
                             if (idx == 0) {
                                 SimulationModel next = model_;
                                 if (auto* s = next.findScene(scId)) for (auto& d : s->displayers) if (d.id == dId) d.autoRange = true;
                                 commit(next, QStringLiteral("Reset Auto Range"), true);
                             } else if (idx == 1) {
                                 emit applyPercentileRangeRequested(scId, dId, 1.0, 99.0);
                             } else if (idx == 2) {
                                 emit applyPercentileRangeRequested(scId, dId, 2.0, 98.0);
                             } else if (idx == 3) {
                                 SimulationModel next = model_;
                                 if (auto* s = next.findScene(scId)) for (auto& d : s->displayers) if (d.id == dId) d.autoRange = false;
                                 commit(next, QStringLiteral("Set User Range"), true);
                             }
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

                addSection(QStringLiteral("Color Legend"));
                addBool(QStringLiteral("Show Color Bar"), disp->showColorBar, [this, scId, dId, commit](bool on) {
                    SimulationModel next = model_;
                    if (auto* s = next.findScene(scId)) for (auto& d : s->displayers) if (d.id == dId) d.showColorBar = on;
                    commit(next, QStringLiteral("Toggle Color Bar"), true);
                });
                addCombo(QStringLiteral("Orientation"),
                         {QStringLiteral("Vertical"), QStringLiteral("Horizontal")},
                         canonicalLegendOrientation(disp->legend.orientation) == QStringLiteral("Horizontal") ? 1 : 0,
                         [this, scId, dId, commit](int idx) {
                             SimulationModel next = model_;
                             if (auto* s = next.findScene(scId)) {
                                 for (auto& d : s->displayers) {
                                     if (d.id == dId) {
                                         d.legend.autoOrient = false;
                                         d.legend.orientation = (idx == 1) ? QStringLiteral("Horizontal") : QStringLiteral("Vertical");
                                     }
                                 }
                             }
                             commit(next, QStringLiteral("Change Legend Orientation"), true);
                         });
                addBool(QStringLiteral("Reverse Legend"), disp->legend.reverseLegend, [this, scId, dId, commit](bool on) {
                    SimulationModel next = model_;
                    if (auto* s = next.findScene(scId)) for (auto& d : s->displayers) if (d.id == dId) d.legend.reverseLegend = on;
                    commit(next, QStringLiteral("Reverse Legend"), true);
                });
                const QString legSummary = QStringLiteral("%1, %2 labels")
                    .arg(canonicalLegendOrientation(disp->legend.orientation))
                    .arg(disp->legend.labelCount);
                addPicker(QStringLiteral("Legend Format"),
                          legSummary,
                          QStringLiteral("Edit Color Legend Properties..."),
                          [this, scId, dId]() { emit editDisplayerLegendRequested(scId, dId); });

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
        }
        return;
    }

    if (nodeKey == QStringLiteral("reports.aero")) {
        resetGrid(QStringLiteral("Aerodynamic Reference"));
        addSection(QStringLiteral("Force & Moment Coefficient Reference"));
        addDouble(QStringLiteral("Reference Area (0=Auto)"), model_.deck.aero_ref_area, 0.0, 1e9, 5, 0.1,
                  si ? QStringLiteral("m^2") : QStringLiteral("lu^2"), [this, commit](double v) {
                      SimulationModel next = model_; next.deck.aero_ref_area = v; commit(next, QStringLiteral("Edit Aero Ref Area"), false);
                  });
        addDouble(QStringLiteral("Reference Length (0=Auto)"), model_.deck.aero_ref_length, 0.0, 1e6, 5, 0.1, lenUnit, [this, commit](double v) {
            SimulationModel next = model_; next.deck.aero_ref_length = v; commit(next, QStringLiteral("Edit Aero Ref Length"), false);
        });
        addVec3(QStringLiteral("Flow (Drag) Direction"), model_.deck.aero_flow_dir, 3, [this, commit](auto v) {
            SimulationModel next = model_; next.deck.aero_flow_dir = v; commit(next, QStringLiteral("Edit Flow Direction"), false);
        });
        addVec3(QStringLiteral("Lift Direction"), model_.deck.aero_lift_dir, 3, [this, commit](auto v) {
            SimulationModel next = model_; next.deck.aero_lift_dir = v; commit(next, QStringLiteral("Edit Lift Direction"), false);
        });
        addVec3(QStringLiteral("Moment Center"), model_.deck.aero_moment_center, 4, [this, commit](auto v) {
            SimulationModel next = model_; next.deck.aero_moment_center = v; commit(next, QStringLiteral("Edit Moment Center"), false);
        });
        return;
    }

    if (nodeKey.startsWith(QStringLiteral("report.item:"))) {
        const QString rid = nodeKey.mid(12);
        const auto* rpt = model_.findReport(rid);
        if (rpt) {
            resetGrid(rpt->name);
            addSection(reportKindName(rpt->kind));
            addText(QStringLiteral("Name"), rpt->name, [this, rid, commit](const QString& v) {
                const QString trimmed = v.trimmed();
                if (trimmed.isEmpty()) return;
                SimulationModel next = model_; if (auto* r = next.findReport(rid)) r->name = trimmed; commit(next, QStringLiteral("Rename Report"), false);
            });
            addCombo(QStringLiteral("Report Type"),
                     {QStringLiteral("Surface Average"), QStringLiteral("Surface Integral"), QStringLiteral("Mass Flow Rate"),
                      QStringLiteral("Volume Average"), QStringLiteral("Volume Min/Max"), QStringLiteral("Force Coefficients")},
                     static_cast<int>(rpt->kind), [this, rid, commit](int idx) {
                         SimulationModel next = model_;
                         if (auto* r = next.findReport(rid)) {
                             r->kind = static_cast<ReportKind>(idx);
                             r->hasEvaluated = false;
                             r->lastDetail.clear();
                         }
                         commit(next, QStringLiteral("Change Report Type"), false);
                     });
            QStringList partOptions = {
                QStringLiteral("domain_volume"),
                QStringLiteral("domain_surface"),
                QStringLiteral("boundary:west"),
                QStringLiteral("boundary:east"),
                QStringLiteral("boundary:south"),
                QStringLiteral("boundary:north"),
                QStringLiteral("boundary:bottom"),
                QStringLiteral("boundary:top")
            };
            for (const auto& dp : model_.derivedParts) {
                partOptions << (QStringLiteral("derived:") + dp.id);
            }
            addEditableCombo(QStringLiteral("Target Part"), partOptions, rpt->partRef, [this, rid, commit](const QString& p) {
                SimulationModel next = model_;
                if (auto* r = next.findReport(rid)) {
                    r->partRef = p.trimmed();
                    r->hasEvaluated = false;
                    r->lastDetail.clear();
                }
                commit(next, QStringLiteral("Change Report Part"), false);
            });
            if (rpt->kind != ReportKind::MassFlowRate && rpt->kind != ReportKind::ForceCoefficients) {
                addEditableCombo(QStringLiteral("Field Function"), allFieldFunctionNames(), rpt->fieldFunction, [this, rid, commit](const QString& f) {
                    SimulationModel next = model_;
                    if (auto* r = next.findReport(rid)) {
                        r->fieldFunction = f;
                        r->hasEvaluated = false;
                        r->lastDetail.clear();
                    }
                    commit(next, QStringLiteral("Change Report Field"), false);
                });
                addCombo(QStringLiteral("Component"), {QStringLiteral("Magnitude"), QStringLiteral("X"), QStringLiteral("Y"), QStringLiteral("Z")},
                         qBound(0, rpt->component + 1, 3), [this, rid, commit](int idx) {
                             SimulationModel next = model_;
                             if (auto* r = next.findReport(rid)) {
                                 r->component = idx - 1;
                                 r->hasEvaluated = false;
                                 r->lastDetail.clear();
                             }
                             commit(next, QStringLiteral("Change Report Component"), false);
                         });
            }
            addSection(QStringLiteral("Evaluation"));
            addPicker(QStringLiteral("Evaluate"), QStringLiteral("Evaluate Report Now"),
                      QStringLiteral("Evaluate this engineering report on the active loaded solution"),
                      [this, rid]() { emit evaluateReportRequested(rid); });
            addReadOnly(QStringLiteral("Value"),
                        rpt->hasEvaluated
                            ? QStringLiteral("%1 %2").arg(rpt->lastValue, 0, 'g', 6).arg(rpt->lastUnit).trimmed()
                            : QStringLiteral("Not evaluated"),
                        rpt->hasEvaluated ? QColor("#01698d") : QColor());
            if (!rpt->lastDetail.isEmpty()) {
                addReadOnly(QStringLiteral("Summary"), rpt->lastDetail);
            }
        }
        return;
    }

    if (nodeKey.startsWith(QStringLiteral("fieldfn.item:"))) {
        const QString fid = nodeKey.mid(13);
        const auto* fn = model_.findFieldFunction(fid);
        if (fn) {
            resetGrid(fn->name);
            addSection(QStringLiteral("Custom Field Function"));
            addText(QStringLiteral("Name"), fn->name, [this, fid, commit](const QString& v) {
                const QString trimmed = v.trimmed();
                if (trimmed.isEmpty()) return;
                SimulationModel next = model_;
                if (auto* f = next.findFieldFunction(fid)) {
                    const QString oldName = f->name;
                    f->name = trimmed;
                    if (oldName.compare(trimmed, Qt::CaseInsensitive) != 0) {
                        for (auto& sc : next.scenes) {
                            for (auto& d : sc.displayers) {
                                if (d.fieldFunction.compare(oldName, Qt::CaseInsensitive) == 0) d.fieldFunction = trimmed;
                            }
                        }
                        for (auto& dp : next.derivedParts) {
                            if (dp.isoField.compare(oldName, Qt::CaseInsensitive) == 0) dp.isoField = trimmed;
                            if (dp.vectorField.compare(oldName, Qt::CaseInsensitive) == 0) dp.vectorField = trimmed;
                        }
                        for (auto& pl : next.plots) {
                            if (pl.xyFieldFunction.compare(oldName, Qt::CaseInsensitive) == 0) pl.xyFieldFunction = trimmed;
                        }
                        for (auto& r : next.reports) {
                            if (r.fieldFunction.compare(oldName, Qt::CaseInsensitive) == 0) {
                                r.fieldFunction = trimmed;
                                r.hasEvaluated = false;
                            }
                        }
                    }
                }
                commit(next, QStringLiteral("Rename Field Function"), true);
            });
            addText(QStringLiteral("Expression"), fn->expression, [this, fid, commit](const QString& v) {
                SimulationModel next = model_; if (auto* f = next.findFieldFunction(fid)) f->expression = v.trimmed(); commit(next, QStringLiteral("Edit Field Expression"), true);
            });
            addText(QStringLiteral("Unit"), fn->unit, [this, fid, commit](const QString& v) {
                SimulationModel next = model_; if (auto* f = next.findFieldFunction(fid)) f->unit = v.trimmed(); commit(next, QStringLiteral("Edit Field Unit"), true);
            });
            addPicker(QStringLiteral("Expression Editor"), QStringLiteral("Open Full Editor..."),
                      QStringLiteral("Edit mathematical expression with live validation"),
                      [this, fid]() { emit editFieldFunctionRequested(fid); });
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
                const QString trimmed = v.trimmed();
                if (trimmed.isEmpty()) return;
                SimulationModel next = model_; if (auto* p = next.findPlot(pid)) p->name = trimmed; commit(next, QStringLiteral("Rename Plot"), false);
            });
            addBool(QStringLiteral("Logarithmic Y-Axis"), pl->logScaleY, [this, pid, commit](bool on) {
                SimulationModel next = model_; if (auto* p = next.findPlot(pid)) p->logScaleY = on; commit(next, QStringLiteral("Toggle Log Y"), false);
            });
            if (pl->kind == PlotKind::Forces) {
                addCombo(QStringLiteral("Display Mode"), {QStringLiteral("Forces (Fx, Fy, Fz)"), QStringLiteral("Coefficients (Cd, Cl, Cs)")},
                         pl->forceCoefficientMode ? 1 : 0, [this, pid, commit](int idx) {
                             SimulationModel next = model_;
                             if (auto* p = next.findPlot(pid)) p->forceCoefficientMode = (idx == 1);
                             commit(next, QStringLiteral("Change Force Plot Mode"), false);
                         });
            }
            if (pl->kind == PlotKind::XYProfile) {
                addSection(QStringLiteral("Spatial Line Profile Sampling"));
                addEditableCombo(QStringLiteral("Field Function"), allFieldFunctionNames(), pl->xyFieldFunction, [this, pid, commit](const QString& f) {
                    SimulationModel next = model_; if (auto* p = next.findPlot(pid)) p->xyFieldFunction = f; commit(next, QStringLiteral("Change XY Plot Field"), false);
                });
                addCombo(QStringLiteral("Component"), {QStringLiteral("Magnitude"), QStringLiteral("X"), QStringLiteral("Y"), QStringLiteral("Z")},
                         qBound(0, pl->xyComponent + 1, 3), [this, pid, commit](int idx) {
                             SimulationModel next = model_; if (auto* p = next.findPlot(pid)) p->xyComponent = idx - 1; commit(next, QStringLiteral("Change XY Plot Component"), false);
                         });
                addCombo(QStringLiteral("X-Axis Coordinate"), {QStringLiteral("Arc Length"), QStringLiteral("X"), QStringLiteral("Y"), QStringLiteral("Z")},
                         qBound(0, pl->xyAxisMode, 3), [this, pid, commit](int idx) {
                             SimulationModel next = model_; if (auto* p = next.findPlot(pid)) p->xyAxisMode = idx; commit(next, QStringLiteral("Change XY Axis Mode"), false);
                         });
                addVec3(QStringLiteral("Start (x, y, z)"), pl->xyStart, 4, [this, pid, commit](auto v) {
                    SimulationModel next = model_; if (auto* p = next.findPlot(pid)) p->xyStart = v; commit(next, QStringLiteral("Edit XY Line Start"), false);
                });
                addVec3(QStringLiteral("End (x, y, z)"), pl->xyEnd, 4, [this, pid, commit](auto v) {
                    SimulationModel next = model_; if (auto* p = next.findPlot(pid)) p->xyEnd = v; commit(next, QStringLiteral("Edit XY Line End"), false);
                });
                addInt(QStringLiteral("Samples"), pl->xySamples, 4, 2048, QString(), [this, pid, commit](int v) {
                    SimulationModel next = model_; if (auto* p = next.findPlot(pid)) p->xySamples = v; commit(next, QStringLiteral("Edit XY Sample Count"), false);
                });
            }
            addText(QStringLiteral("X-Axis Title"), pl->xAxisTitle, [this, pid, commit](const QString& v) {
                SimulationModel next = model_; if (auto* p = next.findPlot(pid)) p->xAxisTitle = v; commit(next, QStringLiteral("Edit Plot X-Axis"), false);
            });
            addText(QStringLiteral("Y-Axis Title"), pl->yAxisTitle, [this, pid, commit](const QString& v) {
                SimulationModel next = model_; if (auto* p = next.findPlot(pid)) p->yAxisTitle = v; commit(next, QStringLiteral("Edit Plot Y-Axis"), false);
            });
        }
        return;
    }

    if (nodeKey == QStringLiteral("tools.fieldfunctions")) {
        resetGrid(QStringLiteral("Field Functions"));
        addSection(QStringLiteral("Primary Fields"));
        addReadOnly(QStringLiteral("velocity"), QStringLiteral("Vector [u, v, w] (Magnitude, X, Y, Z)"));
        addReadOnly(QStringLiteral("rho"), QStringLiteral("Fluid density"));
        addReadOnly(QStringLiteral("temperature"), QStringLiteral("Fluid temperature (when Thermal enabled)"));
        addReadOnly(QStringLiteral("flags"), QStringLiteral("Cell classification mask"));
        addSection(QStringLiteral("Built-in Physical Derived Fields"));
        addReadOnly(QStringLiteral("Static Pressure"), QStringLiteral("p = cs^2 * (rho - rho_ref)"));
        addReadOnly(QStringLiteral("Pressure Coefficient"), QStringLiteral("Cp = p / (0.5 * rho_ref * U_ref^2)"));
        addReadOnly(QStringLiteral("Total Pressure"), QStringLiteral("p0 = p + 0.5 * rho * |u|^2"));
        addReadOnly(QStringLiteral("Local Mach"), QStringLiteral("Ma = |u| / cs"));
        addReadOnly(QStringLiteral("Vorticity"), QStringLiteral("Velocity curl (vector & magnitude)"));
        addReadOnly(QStringLiteral("Q-Criterion"), QStringLiteral("Second invariant of velocity gradient"));
        addReadOnly(QStringLiteral("Lambda2"), QStringLiteral("Jeong-Hussain middle eigenvalue of S^2 + Omega^2"));
        addReadOnly(QStringLiteral("Strain Rate"), QStringLiteral("|S| = sqrt(2 * S_ij * S_ij)"));
        addReadOnly(QStringLiteral("Divergence"), QStringLiteral("Velocity divergence"));
        addReadOnly(QStringLiteral("Velocity Fluctuation"), QStringLiteral("u' = u - u_avg (requires time-average field)"));
        addSection(QStringLiteral("Custom User Field Functions (%1)").arg(model_.fieldFunctions.size()));
        addPicker(QStringLiteral("Create"), QStringLiteral("New Custom Field Function..."),
                  QStringLiteral("Define a custom mathematical expression field function"),
                  [this]() { emit addFieldFunctionRequested(); });
        for (const auto& fn : model_.fieldFunctions) {
            addReadOnly(fn.name, fn.expression + (fn.unit.isEmpty() ? QString() : QStringLiteral(" [%1]").arg(fn.unit)));
        }
        return;
    }

    if (nodeKey == QStringLiteral("tools.colormaps")) {
        resetGrid(QStringLiteral("Color Maps"));
        addSection(QStringLiteral("Catalog"));
        addReadOnly(QStringLiteral("Available Maps"), QString::number(ColorMapCatalog::instance().names().size()));
        addPicker(QStringLiteral("Color Map Editor"), QStringLiteral("Manage & Edit"),
                  QStringLiteral("Open Color Map Editor..."),
                  [this]() { emit editColorMapsRequested(QString()); });
        addPicker(QStringLiteral("External Catalog"), QStringLiteral("Import Color Maps"),
                  QStringLiteral("Import color map definitions..."),
                  [this]() { emit importColorMapRequested(); });
        return;
    }

    if (nodeKey == QStringLiteral("tools.views") || nodeKey.startsWith(QStringLiteral("scene.view:"))) {
        resetGrid(QStringLiteral("Camera Views"));
        addSection(QStringLiteral("Saved Views"));
        addPicker(QStringLiteral("Capture Active"), QStringLiteral("Save Current View"),
                  QStringLiteral("Save active scene camera view"),
                  [this]() { emit captureCameraPresetRequested(QStringLiteral("View %1").arg(model_.cameraPresets.size() + 1)); });
        for (int i = 0; i < model_.cameraPresets.size(); ++i) {
            addPicker(model_.cameraPresets[i].name, QStringLiteral("Restore View"),
                      QStringLiteral("Apply saved camera view"),
                      [this, i]() { emit applyCameraPresetRequested(i); });
        }
        return;
    }

    if (nodeKey == QStringLiteral("tools.coords") || nodeKey == QStringLiteral("tools.coords.lab")) {
        resetGrid(QStringLiteral("Laboratory Coordinate System"));
        addSection(QStringLiteral("Cartesian Reference Frame"));
        addReadOnly(QStringLiteral("Type"), QStringLiteral("Cartesian (Right-Handed)"));
        addReadOnly(QStringLiteral("Origin"), formatVec3(model_.deck.origin, 5));
        addReadOnly(QStringLiteral("Length Unit"), lenUnit);
        addReadOnly(QStringLiteral("X Axis"), QStringLiteral("[1, 0, 0]"));
        addReadOnly(QStringLiteral("Y Axis"), QStringLiteral("[0, 1, 0]"));
        addReadOnly(QStringLiteral("Z Axis"), QStringLiteral("[0, 0, 1]"));
        return;
    }

    if (nodeKey == QStringLiteral("tools.plugins")) {
        resetGrid(QStringLiteral("External Tools"));
        addSection(QStringLiteral("Tool Discovery"));
        addPicker(QStringLiteral("Discovery"), QStringLiteral("Rescan Directories"),
                  QStringLiteral("Scan configured directories for external tools"),
                  [this]() { emit discoverPluginsRequested(); });
        addReadOnly(QStringLiteral("Discovered Tools"), QString::number(discoveredPlugins_.size()));
        for (const auto& pl : discoveredPlugins_) {
            addPicker(pl.name, pl.category, QStringLiteral("Run %1").arg(pl.name), [this, pl]() {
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
        resetGrid(QStringLiteral("Design Manager"));
        addSection(QStringLiteral("Sweep Queue (%1 case(s))").arg(model_.batchCases.size()));
        addPicker(QStringLiteral("Design Workspace"), QStringLiteral("Open Design Manager Tab"),
                  QStringLiteral("Open full parameter matrix, sensitivity plot, and summary table"),
                  [this]() { emit openToolTabRequested(QStringLiteral("tools.batch")); });
        for (const auto& b : model_.batchCases) {
            addReadOnly(b.name, QStringLiteral("%1 = %2 (%3)").arg(b.parameterKey, b.parameterValue, b.status));
        }
        addPicker(QStringLiteral("Design Points"), QStringLiteral("Add Viscosity Sweep Point"),
                  QStringLiteral("Append a new design point to the sweep queue"),
                  [this, commit]() {
                      SimulationModel next = model_;
                      ParametricRunItem item;
                      item.id = QUuid::createUuid().toString(QUuid::WithoutBraces).left(8);
                      item.name = QStringLiteral("Design_%1").arg(next.batchCases.size() + 1);
                      item.parameterKey = QStringLiteral("physics.kinematic_viscosity");
                      item.parameterValue = QString::number(model_.deck.kinematic_viscosity * (0.5 + 0.5 * (next.batchCases.size() + 1)), 'g', 5);
                      next.batchCases.append(item);
                      commit(next, QStringLiteral("Add Design Point"), false);
                  });
        addPicker(QStringLiteral("Execution"), QStringLiteral("Run Parametric Study"),
                  QStringLiteral("Execute all enabled design points"),
                  [this]() { emit runParametricBatchRequested(); });
        return;
    }

    if (nodeKey == QStringLiteral("tools.tables") || nodeKey == QStringLiteral("tools.toml") || nodeKey == QStringLiteral("tools.hpc")) {
        resetGrid(nodeKey == QStringLiteral("tools.tables") ? QStringLiteral("Tables")
                                                            : (nodeKey == QStringLiteral("tools.toml") ? QStringLiteral("Case Input") : QStringLiteral("Cluster Export")));
        if (nodeKey == QStringLiteral("tools.hpc")) {
            addPicker(QStringLiteral("Cluster Package"), QStringLiteral("Export Job Bundle..."),
                      QStringLiteral("Export cluster job scripts and input package"),
                      [this]() { emit exportHpcRequested(); });
        } else {
            addPicker(QStringLiteral("Workspace"), QStringLiteral("Open in Editor"),
                      QStringLiteral("Open workspace tab"),
                      [this, nodeKey]() { emit openToolTabRequested(nodeKey); });
        }
        return;
    }

    if (nodeKey == QStringLiteral("geom.ops")) {
        resetGrid(QStringLiteral("Geometry Operations"));
        addSection(QStringLiteral("Mesh Refinement"));
        const QString modeStr = !model_.deck.nesting_enabled ? QStringLiteral("Disabled")
                                : (!model_.deck.nesting_boxes.empty() ? QStringLiteral("3D Refinement Boxes")
                                                                      : QStringLiteral("Vertical Slabs"));
        addReadOnly(QStringLiteral("Grid Nesting Mode"), modeStr);
        addReadOnly(QStringLiteral("3D Refinement Boxes"), QString::number(model_.deck.nesting_boxes.size()));
        addReadOnly(QStringLiteral("Z Interfaces"), QString::number(model_.deck.nesting_z_interfaces.size()));
        return;
    }

    if (nodeKey == QStringLiteral("continua.root")) {
        const SimulationDiagnostics diag = model_.computeDiagnostics();
        resetGrid(QStringLiteral("Continua"));
        addSection(QStringLiteral("Active Continua"));
        QString physSummary = QStringLiteral("LBM Laminar");
        if (model_.deck.sgs.enabled) {
            if (model_.deck.sgs.model == Subgrid_Model::WALE) physSummary = QStringLiteral("LBM + WALE LES");
            else if (model_.deck.sgs.model == Subgrid_Model::Vreman) physSummary = QStringLiteral("LBM + Vreman LES");
            else physSummary = QStringLiteral("LBM + Smagorinsky-Lilly LES");
        }
        if (model_.deck.curved_wall.enabled) physSummary += QStringLiteral(" + Curved Wall");
        addReadOnly(QStringLiteral("Physics 1"), physSummary);
        addReadOnly(QStringLiteral("Mesh 1"), QStringLiteral("%1 x %2 x %3 (%4 cells)")
                                                   .arg(diag.grid[0]).arg(diag.grid[1]).arg(diag.grid[2])
                                                   .arg(static_cast<qulonglong>(diag.totalNestedCells)));
        addPicker(QStringLiteral("Physics Models"), QStringLiteral("Select Models"),
                  QStringLiteral("Configure active physics models..."),
                  [this]() { emit selectModelsRequested(); });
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
        addSection(QStringLiteral("Summary"));
        addReadOnly(QStringLiteral("Configured Plots"), QString::number(model_.plots.size()));
        addReadOnly(QStringLiteral("Probe Monitors"), QString::number(model_.deck.probes.size()));
        if (nodeKey == QStringLiteral("monitors.root") && hasLiveTelemetry_) {
            const auto& t = lastTelemetry_;
            addSection(QStringLiteral("Live Solution Monitors"));
            addReadOnly(QStringLiteral("Step"), QStringLiteral("%1 / %2")
                                                    .arg(static_cast<qulonglong>(t.step))
                                                    .arg(static_cast<qulonglong>(t.totalSteps)));
            addReadOnly(QStringLiteral("Physical Time"), QStringLiteral("%1 %2").arg(t.timeS, 0, 'g', 6).arg(timeUnit));
            addReadOnly(QStringLiteral("Velocity (Mean / Max)"),
                        QStringLiteral("%1 / %2 %3").arg(t.meanU, 0, 'g', 4).arg(t.maxU, 0, 'g', 4).arg(velUnit));
            addReadOnly(QStringLiteral("Velocity RMS"),
                        QStringLiteral("%1 %2").arg(t.rmsU, 0, 'g', 4).arg(velUnit));
            addReadOnly(QStringLiteral("Residual |du|"), QString::number(t.residualU, 'e', 3));
            addReadOnly(QStringLiteral("Residual |drho|"), QString::number(t.residualRho, 'e', 3));
            addReadOnly(QStringLiteral("Residual |dEk|"), QString::number(t.residualKe, 'e', 3));
            addReadOnly(QStringLiteral("Kinetic Energy"),
                        QStringLiteral("%1 %2").arg(t.kineticEnergy, 0, 'g', 5).arg(si ? QStringLiteral("J") : QStringLiteral("lbm")));
            addReadOnly(QStringLiteral("Specific KE"),
                        QStringLiteral("%1 %2").arg(t.meanKineticEnergy, 0, 'g', 5).arg(si ? QStringLiteral("J/kg") : QStringLiteral("lbm")));
            addReadOnly(QStringLiteral("Fluid Mass"),
                        QStringLiteral("%1 %2").arg(t.fluidMass, 0, 'g', 5).arg(si ? QStringLiteral("kg") : QStringLiteral("lbm")));
            addReadOnly(QStringLiteral("Density Dev. RMS"), QString::number(t.rhoDevRms, 'e', 3));
            if (t.hasForces) {
                addSection(QStringLiteral("Aerodynamic Forces & Torques"));
                addReadOnly(QStringLiteral("Force [Fx, Fy, Fz]"),
                            QStringLiteral("[%1, %2, %3] %4")
                                .arg(t.forceX, 0, 'g', 4)
                                .arg(t.forceY, 0, 'g', 4)
                                .arg(t.forceZ, 0, 'g', 4)
                                .arg(si ? QStringLiteral("N") : QStringLiteral("lbm")));
                addReadOnly(QStringLiteral("Force Magnitude |F|"),
                            QStringLiteral("%1 %2").arg(t.forceMag, 0, 'g', 5).arg(si ? QStringLiteral("N") : QStringLiteral("lbm")));
                addReadOnly(QStringLiteral("Torque [Tx, Ty, Tz]"),
                            QStringLiteral("[%1, %2, %3] %4")
                                .arg(t.torqueX, 0, 'g', 4)
                                .arg(t.torqueY, 0, 'g', 4)
                                .arg(t.torqueZ, 0, 'g', 4)
                                .arg(si ? QStringLiteral("N*m") : QStringLiteral("lbm")));
                addReadOnly(QStringLiteral("Coefficients [Cd, Cl, Cs]"),
                            QStringLiteral("[%1, %2, %3]")
                                .arg(t.cd, 0, 'f', 4)
                                .arg(t.cl, 0, 'f', 4)
                                .arg(t.cs, 0, 'f', 4));
                addReadOnly(QStringLiteral("Moment Coeff [Cmx, Cmy, Cmz]"),
                            QStringLiteral("[%1, %2, %3]")
                                .arg(t.cmX, 0, 'f', 4)
                                .arg(t.cmY, 0, 'f', 4)
                                .arg(t.cmZ, 0, 'f', 4));
                addReadOnly(QStringLiteral("IBM Slip RMS"), QString::number(t.ibmRmsSlip, 'e', 3));
            }
            if (t.hasTemperature) {
                addSection(QStringLiteral("Thermal Monitors"));
                addReadOnly(QStringLiteral("Temperature (Min/Mean/Max)"),
                            QStringLiteral("%1 / %2 / %3 K")
                                .arg(t.minTemp, 0, 'f', 2)
                                .arg(t.meanTemp, 0, 'f', 2)
                                .arg(t.maxTemp, 0, 'f', 2));
                addReadOnly(QStringLiteral("Thermal Energy"), QString::number(t.thermalEnergy, 'g', 5));
            }
            if (t.hasSgs) {
                addSection(QStringLiteral("Turbulence (SGS)"));
                addReadOnly(QStringLiteral("Mean / Max nu_t/nu"),
                            QStringLiteral("%1 / %2").arg(t.meanNuTRatio, 0, 'g', 4).arg(t.maxNuTRatio, 0, 'g', 4));
            }
        }
        return;
    }

    if (nodeKey == QStringLiteral("tools.root")) {
        resetGrid(QStringLiteral("Tools"));
        addSection(QStringLiteral("Workspace Tools"));
        addReadOnly(QStringLiteral("Coordinate Systems"), QStringLiteral("Laboratory"));
        addReadOnly(QStringLiteral("Color Maps"), QString::number(ColorMapCatalog::instance().names().size()));
        addReadOnly(QStringLiteral("Saved Views"), QString::number(model_.cameraPresets.size()));
        addReadOnly(QStringLiteral("Design Points"), QString::number(model_.batchCases.size()));
        return;
    }

    resetGrid(QStringLiteral("Selection"));
    addReadOnly(QStringLiteral("Node"), nodeKey);
}

} // namespace coollbm::gui
