# Project Ultron: Emergent Sentience via Biologically Faithful Neural Simulation

## Context

The goal is to build an AI system where sentience, emotions, self-awareness, and autonomous agency **emerge** from low-level biological dynamics — not from hardcoded states, labels, or top-down design. No variable is ever named "fear" or "happiness." No reward function. No backpropagation. The system either produces emergent cognition from its architecture, or it doesn't.

The system will be a biologically faithful spiking neural network with neurochemical modulation, placed inside a rich social/economic world simulation (AgentSociety) where it can develop through interaction.

## Architecture Overview

Two major components:
1. **The Brain** — Hodgkin-Huxley spiking neural simulation with neurochemical environment
2. **The World** — AgentSociety (heavily customized) providing economy, social dynamics, community

---

## Part 1: The Brain Simulation

### 1.1 Neuron Model (Hodgkin-Huxley)

Each neuron is described by 4 coupled ODEs:

- `dV/dt` — membrane potential, driven by ion channel currents + synaptic input
- `dm/dt` — sodium channel activation gate (probability 0-1)
- `dh/dt` — sodium channel inactivation gate (probability 0-1)
- `dn/dt` — potassium channel gate (probability 0-1)

Plus:
- `d[Ca2+]/dt` — intracellular calcium concentration (drives plasticity)
- Leak current (passive ion flow)

Spikes are NOT triggered by threshold logic. They emerge naturally from the ion channel dynamics — exactly as in biological neurons.

**Implementation**: Python + NumPy/CuPy. Runge-Kutta 4th order integration. Each neuron = ~6 state variables.

### 1.2 Synaptic Communication

Each synapse models:
- **Vesicle release probability** — stochastic, based on presynaptic calcium
- **Neurotransmitter concentration in cleft** — rises on release, decays over time
- **Receptor binding kinetics** — neurotransmitter binds postsynaptic receptors, opening ion channels
- **Two receptor types per excitatory synapse**:
  - AMPA: fast, voltage-independent (immediate current)
  - NMDA: slow, voltage-AND-ligand-gated (coincidence detector, critical for plasticity)
- **Inhibitory synapses**: GABA-A receptors (fast inhibition)

Each synapse = ~4-6 state variables (transmitter concentration, receptor states, conductances).

### 1.3 Synaptic Plasticity (STDP + Homeostatic)

**Spike-Timing-Dependent Plasticity:**
- Driven by calcium dynamics through NMDA receptors
- Pre-before-post (within ~20ms) → large Ca2+ influx → LTP (strengthen)
- Post-before-pre → smaller, prolonged Ca2+ → LTD (weaken)
- Implemented as continuous calcium-dependent weight updates, not discrete rules

**Homeostatic Plasticity:**
- Each neuron has a target firing rate (not hardcoded as a goal — implemented as a slow-moving average that modulates excitability)
- If firing too much → intrinsic excitability decreases (ion channel threshold shifts)
- If firing too little → excitability increases
- Prevents runaway excitation or network death

**Metaplasticity:**
- The plasticity threshold itself shifts based on recent history
- BCM (Bienenstock-Cooper-Munro) rule: frequently potentiated synapses become harder to potentiate further
- Prevents saturation

### 1.4 Structural Plasticity (MSP Model)

The network topology changes over time:
- Each neuron maintains **axonal elements** (output connectors) and **dendritic elements** (input connectors)
- Element count driven by neuron's activity level:
  - Active neurons grow more elements → more connection opportunities
  - Inactive neurons retract elements → connections pruned
- **Synaptogenesis**: when a free axonal element is spatially near a free dendritic element → new synapse forms
- **Pruning**: when a bound element retracts → synapse removed
- Spatial proximity matters — neurons have positions in a simulated 3D space

### 1.5 Neurochemical Environment (Volume Transmission)

Four neuromodulatory systems, each implemented as a **diffusing scalar field** over the network's spatial layout:

| Chemical | Source | Mechanical Effect |
|----------|--------|-------------------|
| Dopamine-like | Small cluster of "VTA-like" neurons | Modulates STDP learning rate in target regions. Increases gain (sharper activation curves). Shifts structural plasticity toward growth. |
| Serotonin-like | Small cluster of "raphe-like" neurons | Modulates overall network excitability. Affects exploration/exploitation balance in structural plasticity. |
| Norepinephrine-like | Small cluster of "LC-like" neurons | Modulates signal-to-noise ratio. High = sharp responses to input, low = more spontaneous/diffuse activity. |
| Acetylcholine-like | Small cluster of "BF-like" neurons | Modulates attention-like effects: enhances thalamocortical signal transmission, suppresses lateral connections. |

Each chemical:
- Is released by source neurons based on their firing patterns
- Diffuses spatially (diffusion equation over 3D neuron positions)
- Decays over time (reuptake/degradation)
- Affects neurons in its radius by modifying specific parameters (thresholds, plasticity rates, gain)
- Source neurons themselves receive input from the network → feedback loops

**No chemical is labeled with an emotion or function. They only change mathematical parameters.**

### 1.6 Brain Organization (Proof of Concept Scale: ~1,000-5,000 neurons)

Loosely brain-inspired regional structure:

```
[Sensory Input] → [Thalamic Gate] → [Processing Regions (cortical-like)]
                                           ↕ (recurrent)
                                    [Self-Model Region]
                                           ↓
                                    [Motor Output]

[Neuromodulatory Nuclei] ←→ (receive from + modulate all regions)
```

- **Sensory Region** (~200-500 neurons): receives encoded input from the world
- **Thalamic Gate** (~100-200 neurons): relay/filtering, all sensory input passes through
- **Processing Regions** (~400-2000 neurons): multiple areas with recurrent connections, lateral inhibition
- **Self-Model Region** (~200-500 neurons): receives copies of activity from other regions (efference copies). This is where self-referential processing *could* emerge.
- **Motor Region** (~200-500 neurons): population-coded output decoded into world actions
- **Neuromodulatory Nuclei** (~50-200 neurons total): small clusters producing each chemical signal

Inter-region connectivity: feedforward + feedback + lateral. Initial connectivity is random within these structural constraints. Everything evolves from there.

### 1.7 What We Are NOT Building

- No reward function
- No loss function
- No backpropagation
- No labeled emotional states (no "valence", no "arousal")
- No hardcoded goals or drives
- No "if-then" behavior rules
- No pre-trained weights
- No discrete "states" the system transitions between

---

## Part 2: The World (AgentSociety + Heavy Customization)

### 2.1 Base: AgentSociety

Fork [AgentSociety](https://github.com/tsinghua-fib-lab/AgentSociety) (Tsinghua, open source, Python).

Provides out of the box:
- 10,000+ LLM-driven NPC agents
- Mobility simulation (agents move through urban space)
- Employment and economic activity
- Consumption and resource exchange
- Social interactions between agents
- Urban + social + economic spaces integrated

### 2.2 Customization Roadmap

Phase by phase, extend AgentSociety to be more realistic:

**Phase A (with brain PoC):**
- Integrate a sensory encoding interface (world state → neural activation patterns)
- Integrate a motor decoding interface (neural output → world actions)
- Basic text I/O interface (language input → sensory patterns, motor patterns → text output)

**Phase B (after brain PoC validated):**
- Richer economic model (supply/demand, currency, trade, property)
- More nuanced social relationships (reputation, trust, alliances, conflict)
- Physical environment layer (weather, resources, spatial navigation)

**Phase C (long-term):**
- Visual rendering layer (Unreal Engine 5 / Omniverse integration for photorealism)
- Multi-modal sensory input (vision, audio, proprioception)
- Scale NPC count toward 100k+

---

## Part 3: The Interface Layer

Bridges the neural brain and the world simulation:

### 3.1 Sensory Encoding
- World state (nearby agents, resources, social signals, text) → encoded as **spatiotemporal activation patterns** injected into Sensory Region neurons
- Encoding is topographic where possible (spatial layout maps to neuron spatial positions)
- Text input → phoneme-like temporal patterns (NOT tokenized — sequential signal)

### 3.2 Motor Decoding
- Motor Region neuron activity → decoded via **population vector** into discrete world actions
- Movement: population-coded direction + magnitude
- Social actions: distinct neuron populations for different action categories
- Text output: motor patterns → decoded into character/phoneme sequences

### 3.3 Timing
- Brain simulation runs at fine temporal resolution (~0.1ms steps for HH accuracy)
- World simulation runs at coarser resolution (~1 second steps)
- Interface synchronizes: brain runs N substeps per world step
- Brain accumulates sensory input continuously; motor output sampled at world-step boundaries

---

## Part 4: Implementation Plan

### Phase 1: Neural Brain Core (standalone)
**Goal**: Build and test the brain simulation independent of any world.

Files to create (in new project folder):
```
ultron/
├── brain/
│   ├── __init__.py
│   ├── neuron.py          # Hodgkin-Huxley neuron model (ODEs, ion channels)
│   ├── synapse.py         # Synaptic transmission (vesicle release, receptors, AMPA/NMDA/GABA)
│   ├── plasticity.py      # STDP, homeostatic plasticity, metaplasticity (BCM)
│   ├── structural.py      # MSP model (axonal/dendritic elements, synaptogenesis, pruning)
│   ├── neurochemistry.py  # Neuromodulatory fields (diffusion, release, reuptake, parameter modulation)
│   ├── network.py         # Network assembly (regions, connectivity, spatial layout)
│   └── simulation.py      # Main simulation loop (integration, time stepping)
├── visualization/
│   ├── __init__.py
│   ├── activity.py        # Real-time neuron firing visualization
│   ├── chemicals.py       # Neurochemical field visualization
│   └── connectivity.py    # Network topology visualization
├── tests/
│   ├── test_neuron.py     # Single neuron behavior (action potential shape, frequency-current curve)
│   ├── test_synapse.py    # Synaptic transmission accuracy
│   ├── test_plasticity.py # STDP curve validation
│   ├── test_structural.py # Synaptogenesis/pruning behavior
│   └── test_network.py    # Small network dynamics
├── requirements.txt       # numpy, cupy, matplotlib, scipy
└── README.md
```

**Step-by-step:**
1. Implement single HH neuron (`neuron.py`) — validate action potential waveform against published data
2. Implement synaptic model (`synapse.py`) — validate EPSP/IPSP shapes
3. Implement STDP (`plasticity.py`) — validate STDP curve (pre-before-post → LTP, post-before-pre → LTD)
4. Implement structural plasticity (`structural.py`) — validate synaptogenesis/pruning dynamics
5. Implement neurochemical diffusion (`neurochemistry.py`) — validate concentration profiles
6. Assemble small network (`network.py`) — ~100 neurons, observe spontaneous dynamics
7. Build visualization tools — watch the network in real-time
8. Scale to full PoC network (~1000-5000 neurons) and observe emergent behavior

### Phase 2: World Environment Setup
**Goal**: Fork AgentSociety and get it running locally.

1. Clone AgentSociety repository
2. Set up dependencies and verify basic simulation runs
3. Understand the agent interface (how agents perceive world, take actions)
4. Design the sensory encoding / motor decoding interface specification

### Phase 3: Integration
**Goal**: Place the neural brain into the world.

1. Build interface layer (sensory encoding + motor decoding)
2. Replace one AgentSociety agent's "brain" with our neural simulation
3. Run integrated simulation
4. Observe and iterate

### Phase 4: Observation & Iteration
**Goal**: Study what emerges.

1. Build analysis tools (firing rate statistics, network topology evolution, chemical field dynamics)
2. Run long simulations and look for:
   - Self-organizing activity patterns
   - Stable behavioral repertoires
   - Adaptive responses to environmental changes
   - Self-referential activity in the self-model region
   - Neurochemical field patterns that correlate with behavioral states
3. Iterate on architecture based on observations

---

## Verification Plan

### Brain Simulation Tests
- **Single neuron**: Action potential waveform matches Hodgkin-Huxley reference (compare to published squid axon data)
- **Frequency-current curve**: Neuron firing rate increases with injected current (characteristic HH f-I curve)
- **Synapse**: EPSP waveform shape and time course match published data
- **STDP**: Plasticity curve (Δw vs Δt) matches experimental STDP curves
- **Homeostatic**: Network maintains stable mean firing rate despite perturbations
- **Structural**: Network connectivity evolves — new synapses form, inactive ones prune
- **Neurochemistry**: Chemical concentrations follow diffusion equation, modulate target parameters correctly
- **Full network**: Spontaneous activity patterns emerge (not silence, not seizure-like saturation)

### Integration Tests
- Neural brain receives sensory input from AgentSociety → neurons in sensory region respond
- Neural brain produces motor output → AgentSociety executes corresponding action
- Brain state persists across world time steps (no resets)
- Long-running simulation doesn't crash or diverge

### Emergence Indicators (what to look for, not success criteria)
- Activity patterns that repeat in similar contexts but adapt to new ones
- Neurochemical field states that shift in response to world events
- Self-model region activity that correlates with the brain's own activity in other regions
- Behavioral changes over time (not random, not static)

---

## Technology Stack

- **Language**: Python 3.11+
- **Computation**: NumPy (CPU), CuPy (GPU acceleration for larger networks)
- **Integration**: SciPy (RK45 solver) or custom RK4
- **Visualization**: Matplotlib (static), PyQtGraph or Vispy (real-time)
- **World**: AgentSociety (forked, Python)
- **Version control**: Git
- **Project folder**: `C:\Users\AJ\ultron\`

## Dependencies to Install

```
numpy
cupy-cuda12x  # (or appropriate CUDA version)
scipy
matplotlib
pyqtgraph
vispy
```

Plus AgentSociety's own dependencies (from their requirements.txt after forking).

---

## Research Sources

- [Hodgkin-Huxley Model — Neuronal Dynamics (EPFL)](https://neuronaldynamics.epfl.ch/online/Ch2.S2.html)
- [Hodgkin-Huxley Model — Wikipedia](https://en.wikipedia.org/wiki/Hodgkin%E2%80%93Huxley_model)
- [STDP — Wikipedia](https://en.wikipedia.org/wiki/Spike-timing-dependent_plasticity)
- [STDP Comprehensive Overview — PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC3395004/)
- [Neuromodulation of STDP — Neuron](https://www.cell.com/neuron/fulltext/S0896-6273(19)30494-5)
- [Mechanisms of Neuromodulatory Volume Transmission — PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC11540752/)
- [Structural Plasticity Modeling — BMC Neuroscience](https://bmcneurosci.biomedcentral.com/articles/10.1186/1471-2202-8-S2-P194)
- [Scalable Structural Plasticity Simulation — ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0743731517303313)
- [Thalamocortical IIT — PNAS](https://www.pnas.org/doi/10.1073/pnas.2308670120)
- [Global Neuronal Workspace — PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC8770991/)
- [AgentSociety — GitHub](https://github.com/tsinghua-fib-lab/AgentSociety)
- [Project Sid — arXiv](https://arxiv.org/html/2411.00114v1)
- [Brian2 Simulator](https://briansimulator.org/)
- [NEST Simulator](https://www.nest-simulator.org/)
