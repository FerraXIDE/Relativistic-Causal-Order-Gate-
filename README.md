# Dynamical Ferra Gate (Relativistic Causal-Order Gate)

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Overview

This repository contains the complete Python implementation of the **Ferra Gate (R-COG)** – a relativistic quantum gate that encodes quantum superpositions of causal orders between operations localized in distinct spacetime regions. The code extends the gate from a kinematic representation to a full dynamical theory, treating causal order as an open quantum system with conserved quantities, evolution equations, and falsifiable predictions.

The implementation numerically solves the Lindblad master equation for the process matrix \(W(t)\), including Hamiltonian evolution, decoherence mechanisms, gravitational phase corrections, and thermal effects. All theoretical predictions from the accompanying paper are verified numerically.

## Key Features

- **Process matrix formalism**: 32×32 dimensional Hilbert space (2 control × 4 field × 4 field)
- **Dynamical evolution**: Lindblad master equation solver using `scipy.integrate.solve_ivp`
- **Conserved quantities**: Causal charge \(\langle \mathcal{Q} \rangle\) tracked to \(10^{-16}\) precision
- **Decoherence mechanisms**: Dephasing (\(L_z\)), causal decay (\(L_-\)), and field-induced transitions
- **Gravitational effects**: Phase accumulation \(\Phi_{\text{grav}}\) and entropy modulation with symmetry violation
- **Thermal dephasing**: Temperature-dependent rates via fluctuation-dissipation theorem
- **Comprehensive testing**: 8 verification tests covering all theoretical predictions

## Requirements

- Python 3.8+
- NumPy
- SciPy
- (Optional) Matplotlib for plotting

## Quick Start

```python
from ferra_gate import DynamicalFerraGate

# Initialize the gate with 4-dimensional field truncation
gate = DynamicalFerraGate(dim_field=4)

# Set parameters: oscillation frequency and dephasing rate
gate.set_parameters(omega_c=1.0, gamma_z=0.1)

# Evolve from t=0 to t=10
gate.evolve((0, 10))

# Measure observables
charge = gate.measure_causal_charge()
purity = gate.measure_causal_purity()
coherence = gate.measure_coherence()
entropy = gate.von_neumann_entropy()