# PyCycle Propulsion Analysis Tools with GUI

This repository contains a suite of propulsion cycle analysis tools built on top of **OpenMDAO** and **PyCycle**. Each tool has been enhanced with a modern graphical user interface (GUI) using `tkinter`, allowing for easy parametric studies and engine sizing without modifying code.

## Prerequisites

Ensure you have Python 3.8+ installed. You will need the following libraries:

```bash
pip install -r requirements.txt
```

*Note: You must have access to the `pycycle` library. If it is not installed via pip, ensure it is in your Python path.*

## Tools Overview

### 1. Turbojet Sizing Tool (`pycycle_turbojet.py`)
**Purpose:** Calculates the required engine size (Mass Flow) and Cycle Balance (Turbine PR) to meet a specific **Target Thrust** and **Target Turbine Inlet Temperature (TIT)** at a specific Design Point.

**Key Features:**
- **Design Point Sizing:** Solves for `W` (Mass Flow) to match `Fn_target`.
- **Configurable Inputs:**
  - Flight Conditions (Alt, Mach)
  - Cycle Parameters (Compressor PR, Polytropic Efficiencies)
  - Component Performance (Inlet Recovery, Burner Pressure Loss, Nozzle Cv)
- **Use Case:** "I need an engine that produces 11,800 lbf of thrust. How big does it need to be?"

**Run:**
```bash
python pycycle_turbojet.py
```

---

### 2. Multi-Point Turbojet Analysis (`simple_turbojet.py`)
**Purpose:** Performs a more complex analysis involving a **Design Point** followed by multiple **Off-Design Points**.

**Key Features:**
- **Design & Off-Design:** Define a design point (e.g., Sea Level Static) and see how that engine performs at other conditions (e.g., Cruise, Takeoff).
- **Tabular Output:** Displays detailed performance characteristics (Thrust, TSFC, Station Properties) for every defined point.
- **Customizable OD Points:** Add or modify off-design flight conditions directly in the GUI.

**Run:**
```bash
python simple_turbojet.py
```

---

### 3. Parametric Turbojet Simulator (`ideal_turbojet_gui.py`)
**Purpose:** A flexible tool for exploring the trade space of a turbojet cycle. Unlike the sizing tool, this allows you to set specific component parameters and see the resulting performance.

**Key Features:**
- **Parametric Study:** Quickly change Compressor PR, Burner Temp, or Efficiencies to see the impact on TSFC and Specific Impulse.
- **Detailed Controls:** Fine-tune component quality (Poly Efficiency, Pressure Losses, Shaft mechanical loss).

**Run:**
```bash
python ideal_turbojet_gui.py
```

---

### 4. Ideal Ramjet Simulator (`ramjet_gui.py`)
**Purpose:** A dedicated tool for analyzing Ramjet cycles, useful for high-speed propulsion studies.

**Key Features:**
- **High-Speed Focus:** tailored for Mach 2.0+ regimes.
- **Simplified Topology:** No turbomachinery (Compressor/Turbine/Shaft).
- **Key metrics:** Calculates Ram Drag, Net Thrust, and Fuel-Air Ratios.

**Run:**
```bash
python ramjet_gui.py
```

## Troubleshooting

- **Solver Errors:** If you see a "Solver Error" or "Analysis Error" in the output window, it usually means the cycle conditions are physically impossible (e.g., trying to achieve high thrust with too little airflow or too low TIT). Try relaxing your constraints (lower Thrust target, higher TIT, lower Altitude).
- **Map Errors:** The tools attempt to load standard maps (`LPT2269`, `AXI5`). If a specific map is missing from your PyCycle installation, the tools are designed to fallback to generic maps (`LPT22`), but performance numbers may vary slightly.

## License

This project utilizes the OpenMDAO and PyCycle frameworks. Please refer to their respective licenses for usage terms.

## Simulation Results

![pyCycle Turbojet OPR Design Sweep (Mach 0.8, 35,000 ft)](docs/plots/turbojet_cycle_sweep.png)

