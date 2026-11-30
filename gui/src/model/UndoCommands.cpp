#include "UndoCommands.hpp"

namespace coollbm::gui {

SimulationSnapshotCommand::SimulationSnapshotCommand(const QString& description,
                                                     QJsonObject beforeState,
                                                     QJsonObject afterState,
                                                     ApplyFn applyFn,
                                                     const int mergeId,
                                                     QUndoCommand* parent)
    : QUndoCommand(description, parent),
      before_(std::move(beforeState)),
      after_(std::move(afterState)),
      apply_(std::move(applyFn)),
      mergeId_(mergeId) {}

void SimulationSnapshotCommand::undo() {
    if (apply_) apply_(before_);
}

void SimulationSnapshotCommand::redo() {
    if (firstRedo_) {
        firstRedo_ = false;
        return;
    }
    if (apply_) apply_(after_);
}

bool SimulationSnapshotCommand::mergeWith(const QUndoCommand* other) {
    if (mergeId_ < 0 || other->id() != mergeId_) return false;
    const auto* rhs = dynamic_cast<const SimulationSnapshotCommand*>(other);
    if (!rhs) return false;
    after_ = rhs->after_;
    return true;
}

} // namespace coollbm::gui
