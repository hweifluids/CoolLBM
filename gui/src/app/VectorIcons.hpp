#pragma once

#include <QColor>
#include <QIcon>
#include <QPixmap>

namespace coollbm::gui {

enum class GlyphId {
    AppLogo,
    NewProject,
    OpenProject,
    SaveProject,
    Undo,
    Redo,
    Validate,
    Run,
    Pause,
    Stop,
    Restart,
    ClearSolution,
    Snapshot,
    FirstFrame,
    PrevFrame,
    PlayFrames,
    NextFrame,
    LastFrame,
    TimeSlider,
    CameraIso,
    CameraAxis,
    Screenshot,
    VideoExport,
    Slice,
    Clip,
    Isosurface,
    Streamline,
    VectorGlyph,
    SurfaceLic,
    Volume,
    Particles,
    Probe,
    Plot,
    Spreadsheet,
    Geometry,
    Continua,
    Physics,
    Mesh,
    Region,
    Boundary,
    Solver,
    Monitor,
    Scene,
    Plugin,
    HpcExport,
    Update,
    Settings,
    BatchQueue,
    CollapseLeft,
    ToggleConsole,
    WinMinimize,
    WinMaximize,
    WinRestore,
    WinClose
};

class VectorIcons {
public:
    static QPixmap pixmap(GlyphId id, int size, const QColor& primary, const QColor& accent = QColor("#01698d"));
    static QIcon icon(GlyphId id, const QColor& primary, const QColor& accent = QColor("#01698d"), int size = 20);
    static QPixmap appLogoBanner(int width, int height, const QColor& foreground, const QColor& accent);
};

} // namespace coollbm::gui
