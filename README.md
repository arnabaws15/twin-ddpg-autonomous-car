# 🚗 TD3 Self-Driving Car Navigation

A reinforcement learning agent that learns to navigate a car through city streets, hitting multiple targets in sequence while avoiding walls. Built with **TD3 (Twin Delayed DDPG)** algorithm from OpenAI.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![PyQt6](https://img.shields.io/badge/PyQt6-6.0+-green.svg)

## 🎯 Results

- **First successful completion**: Episode 47
- **Consistent success rate**: ~95% after episode 58
- **Learns to**: Navigate narrow streets, make sharp 90° turns, hit 4 targets in sequence

---

## 🚀 Quick Start

```bash
# Install dependencies
pip install torch numpy PyQt6

# Run the application
python citymap_assignment_v2.py
```

**Usage:**
1. Click on map to place the **car** (starting position)
2. Left-click to add **targets** (up to 4 recommended)
3. Right-click when done adding targets
4. Press **SPACE** to start training
5. Watch the car learn!

---

## 🧠 The Strategy

### Problem
A car must navigate from a starting position to multiple targets on a city map (image), avoiding dark areas (walls/obstacles).

### Solution: TD3 with Custom Innovations

We use TD3 (Twin Delayed DDPG) - an actor-critic algorithm for continuous control - with several key innovations:

---

## 🔑 Key Innovation #1: Ray-Casting Sensors

**The Problem**: Standard approach checks pixel brightness at a fixed distance. This gives almost binary information (road/wall) with no depth perception.

**The Solution**: Cast rays outward until hitting a wall, returning the **actual distance**.

```python
def ray_cast(self, angle_offset):
    """Cast a ray and return normalized distance to wall"""
    for dist in range(1, SENSOR_DIST + 1):
        sx = self.car_pos.x() + cos(angle) * dist
        sy = self.car_pos.y() + sin(angle) * dist
        
        if is_wall(sx, sy):  # Dark pixel = wall
            return dist / SENSOR_DIST  # 0.25 = wall at 25% of max distance
    
    return 1.0  # No wall within range
```

**Why it matters**:
- `sensor = 0.25` → "Wall is 10 pixels away"
- `sensor = 1.0` → "Clear for 40+ pixels"
- Car can now understand **road width** = left_sensor + right_sensor

---

## 🔑 Key Innovation #2: Lookahead Planning

**The Problem**: Car only knows current target location. After reaching Target 2, it has no idea Target 3 exists until it switches.

**The Solution**: Include **next target** angle/distance in state.

```python
# State includes both current AND next target
state = [
    *sensors,           # 9 ray-cast distances
    prev_steering,      # Momentum awareness
    current_angle,      # Angle to current target
    current_dist,       # Distance to current target
    next_angle,         # Angle to NEXT target (lookahead!)
    next_dist           # Distance to NEXT target
]
```

**Why it matters**: While approaching Target 2, the car "sees" Target 3's direction and can approach from a better angle.

---

## 🔑 Key Innovation #3: Dominant Progress Reward

**The Problem**: Shaping rewards (staying centered, clear road ahead) can overwhelm the actual goal. Car learns to drive in circles getting positive reward without reaching targets.

**The Solution**: Make progress toward target **5x stronger** than all other rewards combined.

```python
# Progress is KING (multiplied by 50)
progress = prev_dist - current_dist
reward += progress * 50  # Going away = strongly negative!

# Shaping rewards kept minimal
reward += center_clear * 2    # Not 5
reward += centering * 1       # Not 2
reward += alignment * 2       # Not 3+5
```

**The math**:
- Going toward target: `+0.5 × 50 = +25` per step
- Going away from target: `-0.5 × 50 = -25` per step
- Shaping rewards: ~5 per step max

Now going away is **clearly negative** and the car course-corrects immediately.

---

## 🔑 Key Innovation #4: Adaptive Speed Control

**The Problem**: Fixed speed causes crashes on sharp turns - car can't turn fast enough.

**The Solution**: Automatically slow down based on situation.

```python
# Slow down when not facing target
if angle > 126°: speed = 15%   # Almost backwards - stop and turn
if angle > 90°:  speed = 25%   # Big turn needed
if angle > 45°:  speed = 50%   # Moderate turn

# Slow down when walls are close
if min_sensor < 0.3: speed = 30%
if min_sensor < 0.5: speed = 50%

# Slow down in narrow roads (detected via side sensors!)
if left_sensor + right_sensor < 1.0: speed = 50%
```

---

## 📊 State Representation (14 dimensions)

```
Index   Value                    Range
─────   ─────                    ─────
0-8     Ray-cast sensor distances   [0, 1] (0=wall at car, 1=clear)
9       Previous steering action    [-1, 1]
10      Current target angle        [-1, 1] (normalized from -180° to 180°)
11      Current target distance     [0, 1] (normalized)
12      Next target angle           [-1, 1]
13      Next target distance        [0, 1]
```

**Sensor Layout**:
```
         -45°  -30°  -15°   0°   15°  30°  45°
          \     \     \    |    /     /    /
-90° ----[              CAR              ]---- +90°
(left)                                    (right)
```

---

## 💰 Reward Structure

| Event | Reward | Purpose |
|-------|--------|---------|
| Crash | -200 | Strong penalty for hitting walls |
| Target 1 | +100 | Reach first target |
| Target 2 | +200 | Escalating rewards |
| Target 3 | +300 | Later targets worth more |
| Target 4 | +400 | Final target |
| All Targets | +1000 | Big completion bonus |
| Efficiency | +max(0, 2000-steps) | Faster = better |
| Progress | ×50 | Distance change (dominant!) |
| Step | -0.1 | Small time pressure |

---

## 🏗️ Architecture

```
ACTOR NETWORK (Policy)
────────────────────────
Input(14) → Linear(400) → ReLU → Linear(300) → ReLU → Linear(1) → Tanh
                                                              ↓
                                                    Steering [-1, +1]

CRITIC NETWORKS (Twin Q-functions)
──────────────────────────────────
Input(14+1) → Linear(400) → ReLU → Linear(300) → ReLU → Linear(1) → Q-value
                                                                    
Two identical critics, use min(Q1, Q2) to prevent overestimation
```

---

## ⚙️ Hyperparameters

```python
# TD3 Parameters
BATCH_SIZE = 100
GAMMA = 0.99           # Discount factor
LR_ACTOR = 0.001       # Actor learning rate
LR_CRITIC = 0.001      # Critic learning rate
TAU = 0.005            # Soft update coefficient
POLICY_NOISE = 0.2     # Target policy smoothing
NOISE_CLIP = 0.5       # Noise clipping range
POLICY_FREQ = 2        # Delayed policy updates
EXPL_NOISE = 0.1       # Exploration noise
START_TIMESTEPS = 1000 # Random exploration period

# Physics Parameters
MAX_SPEED = 2.0        # Pixels per step
MAX_STEERING = 7.0     # Degrees per step
SENSOR_DIST = 40       # Ray-cast range (pixels)
```

---

## 📈 Training Progression

```
Episodes 0-20:   Random exploration, frequent crashes
Episodes 20-40:  Learning to stay on roads (rewards ~1000-2000)
Episodes 40-50:  First target hits, learning navigation
Episodes 50+:    Consistent multi-target completion (~95% success)
```

---

## 🛠️ How to Build This Yourself

### Step 1: Start Simple
- Begin with basic sensors (brightness at fixed distance)
- Use only current target (no lookahead)
- Simple reward: +100 target, -100 crash

### Step 2: Identify Problems
Watch the car train. Common issues:
- **Spinning in circles**: Reward allows positive score without progress → strengthen progress reward
- **Crashing on turns**: Can't turn fast enough → add adaptive speed control
- **Overshooting targets**: Speed too high → slow down near targets
- **Not understanding road width**: Sensors too simple → implement ray-casting

### Step 3: Iterate on State Representation
The #1 improvement is usually **better sensors**. Try:
- More angles (add side sensors at ±90°)
- Multiple distances per angle
- Ray-casting for actual distance

### Step 4: Balance Rewards
Rule of thumb: **Progress reward should dominate everything else**
- If car gets positive reward while going away from target → reduce shaping rewards
- If car ignores targets → increase target rewards
- If car is too slow → add efficiency bonus

### Step 5: Add Complexity Gradually
Only add features when you understand why they help:
- Lookahead (next target) - helps with transitions
- Previous action in state - helps with smooth control
- Adaptive speed - helps with sharp turns

---

## 📁 File Structure

```
citymap_assignment_v2.py
├── ReplayBuffer          # Experience storage
├── Actor                 # Policy network
├── Critic                # Twin Q-networks
├── TD3                   # Algorithm implementation
├── CarBrain              # Car logic, sensors, rewards
├── TD3NavApp             # PyQt6 GUI application
└── Visualization widgets # Charts, car graphics, etc.
```

---

## 🔧 Customization Ideas

1. **Different maps**: Load any JPG where white=road, dark=walls
2. **More targets**: Add more than 4 targets for longer routes
3. **Obstacles**: Add moving obstacles for dynamic navigation
4. **Multiple cars**: Train several cars simultaneously
5. **Competition**: Race against previous best time

---

## 📚 References

- [TD3 Paper](https://arxiv.org/abs/1802.09477): "Addressing Function Approximation Error in Actor-Critic Methods"
- [DDPG Paper](https://arxiv.org/abs/1509.02971): "Continuous Control with Deep Reinforcement Learning"

---

## 🎉 Key Takeaways

1. **State representation > Network architecture**: Ray-casting sensors were the single biggest improvement
2. **Progress must dominate shaping**: Otherwise the agent "reward hacks"
3. **Adaptive behavior helps**: Slowing down for turns is crucial
4. **Lookahead enables planning**: Seeing the next target improves transitions
5. **Iterate based on observed behavior**: Watch the agent, identify failures, fix systematically

Happy training! 🚗💨

