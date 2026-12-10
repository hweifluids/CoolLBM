#pragma once

#include <QJsonObject>
#include <QUndoCommand>

#include <functional>

namespace coollbm::gui {

class SimulationSnapshotCommand : public QUndoCommand {
public:
    using ApplyFn = std::function<void(const QJsonObject&)>;

    SimulationSnapshotCommand(const QString& description,
                              QJsonObject beforeState,
                              QJsonObject afterState,
                              ApplyFn applyFn,
                              int mergeId = -1,
                              QUndoCommand* parent = nullptr);

    void undo() override;
    void redo() override;
    int id() const override { return mergeId_; }
    bool mergeWith(const QUndoCommand* other) override;

private:
    QJsonObject before_;
    QJsonObject after_;
    ApplyFn apply_;
    int mergeId_ = -1;
    bool firstRedo_ = true;
};

} // namespace coollbm::gui
