#pragma once

#include <QColor>
#include <QPixmap>
#include <QString>
#include <QStringList>
#include <QStyledItemDelegate>
#include <QVector>

#include <vtkDiscretizableColorTransferFunction.h>
#include <vtkSmartPointer.h>

namespace coollbm::gui {

struct ColorStop {
    double t = 0.0;
    double r = 0.0;
    double g = 0.0;
    double b = 0.0;
};

struct ColorMapDefinition {
    QString name;
    QString colorSpace = QStringLiteral("RGB");
    QVector<ColorStop> stops;
};

class ColorMapCatalog {
public:
    static ColorMapCatalog& instance();

    QStringList names() const;
    bool contains(const QString& name) const;
    ColorMapDefinition definition(const QString& name) const;

    bool importJsonFile(const QString& jsonPath, int& importedCount, QString& error);

    vtkSmartPointer<vtkDiscretizableColorTransferFunction> buildLut(
        const QString& name,
        double minVal,
        double maxVal,
        bool inverted = false) const;

    QPixmap previewPixmap(const QString& name, int width, int height) const;

private:
    ColorMapCatalog();
    bool loadJsonBytes(const QByteArray& data, int& importedCount, QString& error);

    QVector<ColorMapDefinition> maps_;
};

class ColorMapItemDelegate : public QStyledItemDelegate {
    Q_OBJECT

public:
    explicit ColorMapItemDelegate(QObject* parent = nullptr);

    void paint(QPainter* painter, const QStyleOptionViewItem& option, const QModelIndex& index) const override;
    QSize sizeHint(const QStyleOptionViewItem& option, const QModelIndex& index) const override;
};

} // namespace coollbm::gui
