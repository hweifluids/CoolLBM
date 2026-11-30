#pragma once

#include <QAction>
#include <QHash>
#include <QObject>
#include <QString>

namespace coollbm::gui {

class CommandRegistry : public QObject {
    Q_OBJECT
public:
    explicit CommandRegistry(QObject* parent = nullptr) : QObject(parent) {}

    QAction* registerCommand(const QString& id, const QString& text, const QKeySequence& shortcut = {}) {
        auto* act = new QAction(text, this);
        if (!shortcut.isEmpty()) act->setShortcut(shortcut);
        actions_.insert(id, act);
        return act;
    }

    QAction* action(const QString& id) const { return actions_.value(id, nullptr); }
    QList<QString> ids() const { return actions_.keys(); }

private:
    QHash<QString, QAction*> actions_;
};

} // namespace coollbm::gui
