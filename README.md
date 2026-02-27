# Project Ultron

Emergent sentience via biologically faithful neural simulation.

## What This Is

A proof-of-concept system where sentience, emotions, self-awareness, and autonomous agency either **emerge** from low-level biological dynamics — or they don't. No hardcoded states. No labels. No reward functions. No backpropagation.

## Architecture

**The Brain**: Hodgkin-Huxley spiking neural network with neurochemical modulation (dopamine-like, serotonin-like, norepinephrine-like, acetylcholine-like signals via volume transmission). Structural plasticity — the network's topology rewires itself over time. STDP for synaptic learning driven by calcium dynamics.

**The World**: Forked from [AgentSociety](https://github.com/tsinghua-fib-lab/AgentSociety) — 10,000+ NPC agents with economy, social dynamics, and urban space. One neural brain agent develops within this rich environment.

**The Interface**: Sensory encoding (world → neural activation patterns) and motor decoding (neural output → world actions).

## Core Principle

Nothing is named "fear," "happiness," or "reward." Neurochemicals change mathematical parameters (firing thresholds, plasticity rates, gain curves). If emotions emerge from these dynamics, they're real. If they don't, the architecture failed.

## Status

Early design phase. See [design document](docs/plans/2026-02-27-emergent-sentience-design.md) for full architecture details.

## Tech Stack

- Python 3.11+
- NumPy / CuPy (GPU acceleration)
- SciPy (ODE integration)
- AgentSociety (world simulation)
