# ERA HW16: Reinforcement Learning Assignments

This homework contains three reinforcement learning exercises:
1. **GridWorld Value Iteration** - Classic tabular RL with policy evaluation
2. **CityMap DQN Navigation** - Deep Q-Network for autonomous car navigation (discrete actions)
3. **CityMap TD3 Navigation** - Twin Delayed DDPG for continuous car control

---

## 📁 Files

| File | Description |
|------|-------------|
| `gridworld_value_iteration.ipynb` | Jupyter notebook implementing Value Iteration on a 4x4 GridWorld |
| `citymap_assignment.py` | PyQt6 application with DQN-based self-driving car (discrete actions) |
| `citymap_assignment_v2.py` | **NEW!** PyQt6 application with TD3-based self-driving car (continuous steering) |
| `ERA1S25.ipynb` | Reference TD3 implementation notebook |
| `city_map.JPG` | Map image for the car navigation task |

---

## 1. GridWorld Value Iteration

### Problem Description

A 4×4 GridWorld where an agent starts at the top-left corner (state 0) and tries to reach the bottom-right corner (state 15).

```
|  0 |  1 |  2 |  3 |      START → Goal
|  4 |  5 |  6 |  7 |
|  8 |  9 | 10 | 11 |
| 12 | 13 | 14 | 15 |      ↓ GOAL
```

### Configuration

| Parameter | Value | Description |
|-----------|-------|-------------|
| Grid Size | 4×4 | 16 states total |
| Actions | 4 | Up, Down, Left, Right |
| Policy | Random | Equal probability (0.25) for each action |
| Reward | -1 | For each move (0 at terminal) |
| Gamma (γ) | 1.0 | No discounting |
| Convergence | 1e-4 | Threshold for stopping |

### Bellman Equation

```
V(s) = Σₐ π(a|s) Σₛ' P(s'|s,a) [R(s,a,s') + γV(s')]
```

### Results

The algorithm converges after **471 iterations** with final values:

```
|  -59.42 |  -57.42 |  -54.28 |  -51.71 |
|  -57.42 |  -54.57 |  -49.71 |  -45.14 |
|  -54.28 |  -49.71 |  -40.85 |  -30.00 |
|  -51.71 |  -45.14 |  -30.00 |    0.00 |
```

**Key Observations:**
- Terminal state (15) has value 0
- States closer to goal have higher (less negative) values
- Starting state (0) has the most negative value (-59.42)
- Grid symmetry is reflected in the value function

### Running the Notebook

```bash
jupyter notebook gridworld_value_iteration.ipynb
```

---

## 2. CityMap DQN Navigation

### Overview

A self-driving car simulation using Deep Q-Network (DQN) reinforcement learning. The car learns to navigate from a starting position to one or more target locations while avoiding obstacles (dark areas on the map).

### Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Neural Network (DQN)                     │
│  Input (9) → 128 → 256 → 256 → 128 → Output (5)            │
│                                                             │
│  Input:  7 sensors + angle_to_target + distance_to_target  │
│  Output: Q-values for [Left, Straight, Right, SharpL, SharpR] │
└─────────────────────────────────────────────────────────────┘
```

### Parameters (My Values)

#### Physics Parameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| `CAR_WIDTH` | 14 | Car width in pixels |
| `CAR_HEIGHT` | 8 | Car height in pixels |
| `SENSOR_DIST` | 10 | Distance sensors look ahead (pixels) |
| `SENSOR_ANGLE` | 12 | Angle spread of sensors (degrees) |
| `SPEED` | 2 | Forward speed (pixels/step) |
| `TURN_SPEED` | 0.3 | Regular turn angle (degrees/step) |
| `SHARP_TURN` | 30 | Sharp turn angle for tight corners (degrees) |

#### RL Hyperparameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| `BATCH_SIZE` | 128 | Experiences sampled per training step |
| `GAMMA` | 0.95 | Discount factor for future rewards |
| `LR` | 0.001 | Learning rate for Adam optimizer |
| `TAU` | 0.005 | Soft target update coefficient |
| `EPSILON` | 1.0 → 0.001 | Exploration rate (starts at 100%, decays over time) |
| `MAX_CONSECUTIVE_CRASHES` | 1 | Reset threshold |

### Reward Structure

| Event | Reward | Description |
|-------|--------|-------------|
| Reach Target | +100 | Successfully arrived at target |
| Crash (dark pixel) | -100 | Hit obstacle or boundary |
| Moving away from target | -10 | Distance increased |
| On-road bonus | +0 to +20 | Based on center sensor reading |
| Step penalty | -0.1 | Small cost per step |

### State Representation

The car's state is a 9-dimensional vector:

```
[sensor_0, sensor_1, ..., sensor_6, angle_to_target, distance_to_target]
     ↑           7 sensors (0.0 = obstacle, 1.0 = road)              ↑
                                          normalized angle (-1 to 1) ─┘
                                          normalized distance (0 to 1)
```

### Key RL Concepts Demonstrated

#### 1. Boundary Signal vs Reward
- **Strong signal** (bright pixel ≈ 1.0): Car is on road
- **Weak signal** (dark pixel < 0.4): Car crashes → -100 penalty overrides positive momentum

#### 2. Epsilon (Temperature) Effect
| Epsilon | Behavior |
|---------|----------|
| High (→1.0) | Random exploration, tries new strategies |
| Low (→0.0) | Exploits learned policy, risk of local optima |

#### 3. Gamma (Discount Factor) Effect
| Gamma | Effect |
|-------|--------|
| High (0.99) | Long-term planning, values distant rewards |
| Low (0.5) | Short-sighted, focuses on immediate rewards |

### Running the Application

```bash
# Install dependencies
pip install PyQt6 torch numpy

# Run the application
python citymap_assignment.py
```

### Usage Instructions

1. **Load Map**: Click "LOAD MAP" or use default `city_map.JPG`
2. **Set Car Position**: Click on the map to place the car (starting position)
3. **Set Target(s)**: Left-click to add targets (multiple allowed)
4. **Finish Setup**: Right-click when done adding targets
5. **Start Training**: Press SPACE or click "START"
6. **Observe**: Watch the car learn to navigate!

### Features

- **Multi-target support**: Car learns to visit targets in sequence
- **Prioritized replay**: Successful episodes are stored separately
- **Real-time visualization**: Sensor indicators, reward chart, logs
- **Soft target updates**: Stable learning with Polyak averaging

---

## 3. CityMap TD3 Navigation (V2) 🆕

### Overview

An advanced version using **Twin Delayed DDPG (TD3)** for continuous control. The car learns to navigate through a city map, hitting 4 targets in sequence while avoiding walls. Achieves **~95% success rate** after just **50 episodes** of training.

### Key Innovations

This implementation includes several innovations beyond standard TD3 that dramatically improved learning:

#### 1. Ray-Casting Sensors (Game-Changer!)

Instead of checking brightness at a fixed distance (binary: road/wall), sensors **cast rays** to find actual distance to walls:

```python
# OLD (broken): Check brightness at fixed 40px distance
val = brightness(x + cos(angle) * 40, y + sin(angle) * 40)  # Useless!

# NEW (ray-casting): Find actual distance to wall
for dist in range(1, 40):
    if is_wall(x + cos(angle) * dist, y + sin(angle) * dist):
        return dist / 40  # Normalized distance (0.25 = wall at 10px)
return 1.0  # No wall within range
```

**Why this matters**: Sensor value of `0.25` now means "wall is 10 pixels away", not just "something is there". The car can finally understand road width!

#### 2. Previous Steering in State (Momentum Awareness)

Adding `prev_steering` to the state vector helps the network understand momentum:
- "I was turning left" → continue or correct smoothly
- Prevents jerky oscillating behavior

#### 3. Lookahead Planning (Next Target Visible)

State includes not just current target but the **next target** too:
- While approaching Target 2, car "sees" Target 3's direction
- Enables smarter approach angles for transitions

#### 4. Dominant Progress Reward

Progress toward target is multiplied by **50x** (not 10x), ensuring:
- Going toward target: **strongly positive** reward
- Going away from target: **strongly negative** reward
- Shaping rewards (centering, alignment) kept minimal so progress dominates

### TD3 Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                           TD3 ARCHITECTURE                              │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│   STATE (14 dimensions):                                                │
│   ┌─────────────────────────────────────────────────────────────┐      │
│   │  [0-8]  9 ray-cast sensor distances (actual wall distance!) │      │
│   │  [9]    Previous steering action (-1 to +1)                 │      │
│   │  [10]   Current target angle (normalized)                   │      │
│   │  [11]   Current target distance (normalized)                │      │
│   │  [12]   Next target angle (lookahead!)                      │      │
│   │  [13]   Next target distance (lookahead!)                   │      │
│   └─────────────────────────────────────────────────────────────┘      │
│                                                                         │
│   ACTOR (Policy Network)                                                │
│   ┌─────────────────────────────────────────────────────────────┐      │
│   │  State (14) → 400 → 300 → Action (1)                        │      │
│   │  Output: Steering angle in [-1, +1] → scaled by MAX_STEERING│      │
│   └─────────────────────────────────────────────────────────────┘      │
│                                                                         │
│   TWIN CRITICS (Value Networks)                                         │
│   ┌─────────────────────────────────────────────────────────────┐      │
│   │  Critic 1: (State + Action) → 400 → 300 → Q1               │      │
│   │  Critic 2: (State + Action) → 400 → 300 → Q2               │      │
│   │  Use min(Q1, Q2) to prevent overestimation                  │      │
│   └─────────────────────────────────────────────────────────────┘      │
│                                                                         │
│   SENSOR LAYOUT:                                                        │
│              -45°  -30°  -15°   0°   15°  30°  45°                      │
│               \     \     \    |    /     /    /                        │
│   -90° ────[              CAR              ]──── +90°                   │
│   (left)                                      (right)                   │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

### Hyperparameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| `BATCH_SIZE` | 100 | Experiences sampled per training step |
| `GAMMA` | 0.99 | Discount factor for future rewards |
| `LR_ACTOR` | 0.001 | Learning rate for Actor network |
| `LR_CRITIC` | 0.001 | Learning rate for Critic networks |
| `TAU` | 0.005 | Soft target update coefficient |
| `POLICY_NOISE` | 0.2 | Noise added to target policy (smoothing) |
| `NOISE_CLIP` | 0.5 | Range to clip target policy noise |
| `POLICY_FREQ` | 2 | Delayed policy update frequency |
| `EXPL_NOISE` | 0.1 | Exploration noise STD |
| `START_TIMESTEPS` | 1000 | Random actions before using policy |
| `MAX_STEERING` | 7.0° | Maximum steering angle per step |
| `MAX_SPEED` | 2.0 | Maximum forward speed (pixels/step) |
| `SENSOR_DIST` | 40 | Maximum ray-cast distance (pixels) |

### Reward Structure

| Event | Reward | Description |
|-------|--------|-------------|
| **Crash** | -200 | Hit wall or boundary |
| **Target 1** | +100 | First target reached |
| **Target 2** | +200 | Second target (escalating) |
| **Target 3** | +300 | Third target |
| **Target 4** | +400 | Final target |
| **All Targets Bonus** | +1000 | Completed all targets |
| **Efficiency Bonus** | +max(0, 2000-steps) | Faster = higher reward |
| **Progress** | ×50 | Distance change toward target |
| **Center clear** | ×2 | Clear road ahead |
| **Centering** | ×1 | Balanced side sensors |
| **Alignment** | ×2 | Facing toward target |
| **Wall proximity** | -3 | Too close to walls |
| **Step penalty** | -0.1 | Small cost per step |

### Adaptive Speed Control

The car automatically adjusts speed based on situation:

```python
# Slow down when not facing target (allows turning)
if angle > 126°: speed = 15%  # Near stop - turn in place
if angle > 90°:  speed = 25%  # Very slow
if angle > 45°:  speed = 50%  # Moderate

# Slow down when walls are close
if min_sensor < 0.3: speed = 30%  # Wall very close
if min_sensor < 0.5: speed = 50%  # Wall nearby

# Slow down in narrow roads
if road_width < 1.0: speed = 50%  # Detected via side sensors
```

### Results

| Metric | Value |
|--------|-------|
| **First ALL TARGETS** | Episode 47 |
| **Consistent Success** | Episode 58+ |
| **Success Rate** | ~95% |
| **Reward (completion)** | ~52,000 - 54,000 |

### Running TD3 Version

```bash
python citymap_assignment_v2.py
```

### Key Lessons Learned

1. **State representation matters more than network architecture** - Ray-casting sensors were the single biggest improvement
2. **Progress reward must dominate** - Shaping rewards (centering, alignment) can cause "reward hacking" if too strong
3. **Lookahead enables planning** - Seeing the next target helps approach current target from better angles
4. **Momentum awareness helps smoothness** - Previous steering in state reduces oscillation

---

## Theory Reference

### Value Iteration (GridWorld)
- **Tabular method**: Exact value computation for small state spaces
- **Synchronous updates**: All states updated each iteration
- **Guaranteed convergence**: With proper discount factor

### DQN (CityMap V1)
- **Function approximation**: Neural network approximates Q-values
- **Experience replay**: Breaks correlation in sequential data
- **Target network**: Stabilizes learning with delayed updates
- **ε-greedy policy**: Balances exploration vs exploitation

### TD3 (CityMap V2)
Based on paper: *"Addressing Function Approximation Error in Actor-Critic Methods"*

Three key innovations over DDPG:
1. **Clipped Double Q-learning**: Use minimum of two Q-values to prevent overestimation
2. **Delayed Policy Updates**: Update actor less frequently than critics for stability
3. **Target Policy Smoothing**: Add noise to target actions to smooth Q-function

```
Actor Loss:  L = -Q1(s, actor(s))           # Maximize Q-value
Critic Loss: L = MSE(Q1, target) + MSE(Q2, target)
Target:      y = r + γ * min(Q1', Q2')      # Clipped double Q
```

---

## Dependencies

```
numpy
torch
PyQt6
```

Install all:
```bash
pip install numpy torch PyQt6
```
