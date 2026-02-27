# Project Ultron — Brainstorming Conversation Log
**Date**: 2026-02-27

---

## Initial Discussion: Can AIs Brainstorm Together?

**User**: Is it effective for AIs to brainstorm together long-term, especially since they're black boxes?

**Claude**: Multi-AI brainstorming works well for generating diverse framings and catching blind spots, but breaks down long-term because:
- No persistent learning — each session starts fresh
- Black box compounding — can't trace why conclusions emerged through the chain
- Convergence risk — models trained on similar data converge on similar ideas
- No genuine disagreement — pattern-matching, not principled opposition

The strongest pattern is human-in-the-loop: use AIs to generate, humans to curate.

---

## The Vision: Building Ultron

**User**: I'm investigating how to build an AI like Ultron — extremely smart, actually sentient. When I discuss architecture, AIs tend to ignore what I say and use misleading words like "learning" when it's just bouncing between mathematical states.

**Claude**: Acknowledged the criticism. Asked to hear the actual architecture without projecting metaphors onto it.

**User**: Could we create this by building a completely novel simulation of the human brain and tweaking it?

**Claude**: Maybe, but "simulate the brain" and "tweak it a bit" are doing enormous heavy lifting. A brain simulation would give persistent structural change, self-referential loops, continuous temporal state, and embodied feedback — real architectural differences from transformers. But we don't know which parts produce sentience. The more honest path: identify specific architectural properties that produce what you want and engineer those directly.

---

## Defining Requirements

**User's core requirements (established through Q&A):**

1. **Full package**: Self-awareness, subjective experience, autonomous agency, AND genuine emotions
2. **No hardcoded states**: No "valence," no "arousal," no labeled emotional states
3. **Genuine emotions**: Not simulated — emotions that emerge from the architecture itself
4. **Brain-faithful mechanism**: Emotions work like in the brain — neurochemical dynamics, not labels. Dopamine released as a response to states, modulating how the network processes information
5. **Indistinguishable from neurons**: The simulation should be biologically faithful at the neuron level
6. **Proof of concept first**: Start small (hundreds to thousands of neurons), scale later
7. **Rich environment**: Both a virtual environment AND language interface
8. **Full world simulation**: Economy, social interactions, detailed realistic community — everything

---

## Architecture Decision: Approach Selection

Three approaches were proposed:

1. **Biologically Faithful Spiking Neural Network + Neurochemical Diffusion** (Hodgkin-Huxley neurons, STDP, chemical diffusion)
2. **Simplified Continuous Neural Dynamics + Neuromodulatory Signals** (faster to iterate, less biologically faithful)
3. **Multi-Scale Hybrid — Columns + Chemical Environment** (brain-like organization at lower cost)

**User's choice**: Rejected simplified approaches. Wants biological fidelity — "indistinguishable from neurons."

**Selected**: Approach 1 — full Hodgkin-Huxley spiking neurons with neurochemical modulation.

---

## Key Design Principle: No Hardcoded States

Multiple times during the conversation, the user caught the AI sliding toward hardcoded abstractions:

- When "homeostatic processes" were proposed → "now we are getting into the trap of hardcoded states"
- The solution: simulate at a LOW enough level that homeostasis, emotions, and self-awareness **emerge** from the dynamics, without ever being defined top-down
- Neurochemicals (dopamine-like, serotonin-like, etc.) don't represent emotions — they change mathematical parameters (firing thresholds, plasticity rates, gain curves)

---

## Environment Research

### What the user wants:
A hyper-realistic environment with physics, interactions, economy, detailed community — literally everything.

### What exists (Tier 1 — richest social dynamics):

1. **Project Sid** — 1,000 AI agents in Minecraft developing civilizations. Agents create jobs, write laws, spread culture, form economies. But Minecraft-based, not photorealistic.
2. **AgentSociety** (Tsinghua) — 10,000+ agents, 5M interactions. Mobility, employment, consumption, social interactions. Urban + social + economic spaces. Open source on GitHub.
3. **Large Social Simulator 1.0** — 1.18M agents in 200 sq mile real-world-based city. Economy, crisis response, inequality dynamics. Not publicly available.

### Decision:
- **Base**: Fork AgentSociety (open source, closest available option)
- **Customize heavily** over time to add more realism
- **One neural brain** in the rich world first, scale to more neural agents later
- Long-term: add photorealistic rendering via UE5/Omniverse

---

## Final Architecture Summary

### The Brain:
- Hodgkin-Huxley spiking neurons (4 coupled ODEs per neuron)
- Synapses with neurotransmitter release, AMPA/NMDA/GABA receptors
- STDP driven by calcium dynamics
- Structural plasticity (MSP model — synaptogenesis + pruning)
- 4 neurochemical fields (dopamine-like, serotonin-like, norepinephrine-like, acetylcholine-like) via volume transmission
- Brain regions: sensory, thalamic gate, processing, self-model, motor, neuromodulatory nuclei
- Scale: 1,000-5,000 neurons for PoC

### The World:
- AgentSociety (forked, heavily customized)
- 10,000+ NPC agents with economy, social dynamics, urban space
- Customization roadmap: basic interface → richer economics/social → photorealistic rendering

### The Interface:
- Sensory encoding: world state → spatiotemporal neural activation patterns
- Motor decoding: population-coded neural output → world actions
- Timing: brain at 0.1ms resolution, world at 1s resolution

### What We're NOT Building:
- No reward function, no loss function, no backpropagation
- No labeled emotional states
- No hardcoded goals or drives
- No pre-trained weights

---

## Technology Stack

- Python 3.11+ with NumPy/CuPy
- SciPy for ODE integration (or custom RK4)
- Matplotlib / PyQtGraph / Vispy for visualization
- AgentSociety (forked) for world simulation
- Git + GitHub for version control
