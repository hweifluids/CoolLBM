#pragma once

// Per-cell 8-bit state flags shared between host and CUDA device code.
enum CellFlag : unsigned char {
	CELL_SOLID            = 0x01u, // solid no-slip / bounce-back boundary
	CELL_EQUILIBRIUM      = 0x02u, // prescribed equilibrium boundary (velocity / density)
	CELL_THERMAL          = 0x04u, // Dirichlet temperature boundary
	CELL_MASKED           = 0x20u, // inactive cell masked out of active solve (e.g. finer box interior)
	CELL_BOUNDARY_SPEC    = 0x40u, // boundary modifier: free-slip (with CELL_SOLID) or pressure BC (with CELL_EQUILIBRIUM)
	CELL_BOUNDARY_MASK    = 0x03u, // CELL_SOLID | CELL_EQUILIBRIUM
	// Device-only runtime acceleration hints baked into unused bits after
	// initialization and cleared on host download so host/VTK flags stay clean.
	// On fluid cells (not CELL_SOLID, not CELL_MASKED):
	CELL_RT_WALL_SGS      = 0x08u, // fluid cell inside near-wall SGS band
	CELL_RT_IBM           = 0x10u, // fluid cell with active SurfaceIBM mask
	CELL_RT_MOVING_ADJ    = 0x40u, // fluid cell adjacent to a moving solid cell
	CELL_RT_WALL_ADJ      = 0x80u, // fluid cell adjacent to a wall-model solid
	CELL_RT_HINT_MASK     = 0x98u, // CELL_RT_WALL_SGS | CELL_RT_IBM | CELL_RT_WALL_ADJ
	CELL_RT_FLUID_HINTS   = 0xD8u, // CELL_RT_HINT_MASK | CELL_RT_MOVING_ADJ
	// On CELL_SOLID cells only (cleared on host download via CELL_RT_HINT_MASK):
	CELL_SOLID_MOVING     = 0x80u, // solid cell belongs to a moving/rotating body
	CELL_SOLID_BODY_MASK  = 0x18u, // 2-bit fast body slot (bits 3..4) on moving solids
	CELL_SOLID_BODY_SHIFT = 3u
};
