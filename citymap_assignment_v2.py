"""
===============================================================================
CITYMAP ASSIGNMENT V2: TD3 (Twin Delayed DDPG) Implementation
===============================================================================
"""

import sys
import os
import math
import numpy as np
import random
from collections import deque

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QPushButton, QLabel, QGraphicsScene, 
                             QGraphicsView, QGraphicsItem, QFrame, QFileDialog,
                             QTextEdit, QGridLayout)
from PyQt6.QtGui import (QImage, QPixmap, QColor, QPen, QBrush, QPainter, 
                         QPolygonF, QFont, QPainterPath)
from PyQt6.QtCore import Qt, QTimer, QPointF, QRectF

# ==========================================
# THEME
# ==========================================
C_BG_DARK   = QColor("#2E3440") 
C_PANEL     = QColor("#3B4252")
C_INFO_BG   = QColor("#4C566A") 
C_ACCENT    = QColor("#88C0D0") 
C_TEXT      = QColor("#ECEFF4") 
C_SUCCESS   = QColor("#A3BE8C") 
C_FAILURE   = QColor("#BF616A") 
C_SENSOR_ON = QColor("#A3BE8C")
C_SENSOR_OFF= QColor("#BF616A")

# ==========================================
# PHYSICS PARAMETERS
# ==========================================
CAR_WIDTH = 14     
CAR_HEIGHT = 8   
SENSOR_DIST = 40   # Distance sensors look ahead (pixels)
MAX_SPEED = 2.0
MAX_STEERING = 7.0  # Increased for sharp 90° turns

# ==========================================
# TD3 HYPERPARAMETERS
# ==========================================
BATCH_SIZE = 100
GAMMA = 0.99
LR_ACTOR = 0.001
LR_CRITIC = 0.001
TAU = 0.005
POLICY_NOISE = 0.2
NOISE_CLIP = 0.5
POLICY_FREQ = 2
EXPL_NOISE = 0.1
START_TIMESTEPS = 1000
MEMORY_SIZE = 50000

MAX_CONSECUTIVE_CRASHES = 5

TARGET_COLORS = [
    QColor(0, 255, 255), QColor(255, 100, 255), QColor(0, 255, 100),
    QColor(255, 150, 0), QColor(100, 150, 255), QColor(255, 50, 150),
    QColor(150, 255, 50), QColor(255, 255, 0),
]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================================
# REPLAY BUFFER (SIMPLE)
# ==========================================
class ReplayBuffer:
    def __init__(self, max_size=MEMORY_SIZE):
        self.storage = []
        self.max_size = max_size
        self.ptr = 0

    def add(self, transition):
        if len(self.storage) == self.max_size:
            self.storage[int(self.ptr)] = transition
            self.ptr = (self.ptr + 1) % self.max_size
        else:
            self.storage.append(transition)

    def sample(self, batch_size):
        ind = np.random.randint(0, len(self.storage), size=batch_size)
        batch_states, batch_next_states, batch_actions, batch_rewards, batch_dones = [], [], [], [], []
        
        for i in ind:
            state, next_state, action, reward, done = self.storage[i]
            batch_states.append(np.asarray(state))
            batch_next_states.append(np.asarray(next_state))
            batch_actions.append(np.asarray(action))
            batch_rewards.append(np.asarray(reward))
            batch_dones.append(np.asarray(done))
            
        return (
            np.array(batch_states), 
            np.array(batch_next_states), 
            np.array(batch_actions), 
            np.array(batch_rewards).reshape(-1, 1), 
            np.array(batch_dones).reshape(-1, 1)
        )
    
    def __len__(self):
        return len(self.storage)

# ==========================================
# ACTOR NETWORK
# ==========================================
class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, max_action):
        super(Actor, self).__init__()
        self.layer_1 = nn.Linear(state_dim, 400)
        self.layer_2 = nn.Linear(400, 300)
        self.layer_3 = nn.Linear(300, action_dim)
        self.max_action = max_action

    def forward(self, x):
        x = F.relu(self.layer_1(x))
        x = F.relu(self.layer_2(x))
        x = self.max_action * torch.tanh(self.layer_3(x))
        return x

# ==========================================
# CRITIC NETWORK
# ==========================================
class Critic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(Critic, self).__init__()
        # First critic
        self.layer_1 = nn.Linear(state_dim + action_dim, 400)
        self.layer_2 = nn.Linear(400, 300)
        self.layer_3 = nn.Linear(300, 1)
        # Second critic
        self.layer_4 = nn.Linear(state_dim + action_dim, 400)
        self.layer_5 = nn.Linear(400, 300)
        self.layer_6 = nn.Linear(300, 1)

    def forward(self, x, u):
        xu = torch.cat([x, u], 1)
        x1 = F.relu(self.layer_1(xu))
        x1 = F.relu(self.layer_2(x1))
        x1 = self.layer_3(x1)
        x2 = F.relu(self.layer_4(xu))
        x2 = F.relu(self.layer_5(x2))
        x2 = self.layer_6(x2)
        return x1, x2

    def Q1(self, x, u):
        xu = torch.cat([x, u], 1)
        x1 = F.relu(self.layer_1(xu))
        x1 = F.relu(self.layer_2(x1))
        x1 = self.layer_3(x1)
        return x1

# ==========================================
# TD3 AGENT
# ==========================================
class TD3:
    def __init__(self, state_dim, action_dim, max_action):
        self.actor = Actor(state_dim, action_dim, max_action).to(device)
        self.actor_target = Actor(state_dim, action_dim, max_action).to(device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=LR_ACTOR)
        
        self.critic = Critic(state_dim, action_dim).to(device)
        self.critic_target = Critic(state_dim, action_dim).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=LR_CRITIC)
        
        self.max_action = max_action
        self.total_it = 0

    def select_action(self, state):
        state = torch.FloatTensor(state.reshape(1, -1)).to(device)
        return self.actor(state).cpu().data.numpy().flatten()

    def train(self, replay_buffer, batch_size=BATCH_SIZE):
        self.total_it += 1

        batch_states, batch_next_states, batch_actions, batch_rewards, batch_dones = replay_buffer.sample(batch_size)
        
        state = torch.FloatTensor(batch_states).to(device)
        next_state = torch.FloatTensor(batch_next_states).to(device)
        action = torch.FloatTensor(batch_actions).to(device)
        reward = torch.FloatTensor(batch_rewards).to(device)
        done = torch.FloatTensor(batch_dones).to(device)

        with torch.no_grad():
            noise = (torch.randn_like(action) * POLICY_NOISE).clamp(-NOISE_CLIP, NOISE_CLIP)
            next_action = (self.actor_target(next_state) + noise).clamp(-self.max_action, self.max_action)
            target_Q1, target_Q2 = self.critic_target(next_state, next_action)
            target_Q = torch.min(target_Q1, target_Q2)
            target_Q = reward + ((1 - done) * GAMMA * target_Q)

        current_Q1, current_Q2 = self.critic(state, action)
        critic_loss = F.mse_loss(current_Q1, target_Q) + F.mse_loss(current_Q2, target_Q)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        if self.total_it % POLICY_FREQ == 0:
            actor_loss = -self.critic.Q1(state, self.actor(state)).mean()

            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            self.actor_optimizer.step()

            for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
                target_param.data.copy_(TAU * param.data + (1 - TAU) * target_param.data)

            for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                target_param.data.copy_(TAU * param.data + (1 - TAU) * target_param.data)

# ==========================================
# CAR BRAIN
# ==========================================
class CarBrain:
    def __init__(self, map_image: QImage):
        self.map = map_image
        self.w, self.h = map_image.width(), map_image.height()
        
        # State: 9 RAY-CAST sensors + prev_steering + current target (angle+dist) + next target (angle+dist) = 14
        self.state_dim = 14
        self.action_dim = 1
        self.max_action = 1.0
        
        self.agent = TD3(self.state_dim, self.action_dim, self.max_action)
        self.replay_buffer = ReplayBuffer()
        
        self.total_timesteps = 0
        self.episode_num = 0
        self.episode_timesteps = 0
        self.episode_reward = 0
        self.consecutive_crashes = 0
        
        self.start_pos = QPointF(100, 100) 
        self.car_pos = QPointF(100, 100)   
        self.car_angle = 0
        self.target_pos = QPointF(200, 200)
        
        self.targets = []
        self.current_target_idx = 0
        self.targets_reached = 0
        
        self.alive = True
        self.score = 0
        self.sensor_coords = [] 
        self.prev_dist = None
        self.prev_steering = 0.0  # Track previous steering for momentum awareness

    def set_start_pos(self, point):
        self.start_pos = point
        self.car_pos = point

    def reset(self):
        self.alive = True
        self.score = 0
        self.episode_reward = 0
        self.episode_timesteps = 0
        self.car_pos = QPointF(self.start_pos.x(), self.start_pos.y())
        self.car_angle = random.randint(0, 360)
        self.current_target_idx = 0
        self.targets_reached = 0
        self.prev_steering = 0.0  # Reset steering memory
        if len(self.targets) > 0:
            self.target_pos = self.targets[0]
        state, dist = self.get_state()
        self.prev_dist = dist
        return state
    
    def add_target(self, point):
        self.targets.append(QPointF(point.x(), point.y()))
        if len(self.targets) == 1:
            self.target_pos = self.targets[0]
            self.current_target_idx = 0
    
    def switch_to_next_target(self):
        if self.current_target_idx < len(self.targets) - 1:
            self.current_target_idx += 1
            self.target_pos = self.targets[self.current_target_idx]
            self.targets_reached += 1
            return True
        return False

    def ray_cast(self, angle_offset):
        """Cast a ray and return normalized distance to first wall (0=wall at car, 1=no wall within range)"""
        rad = math.radians(self.car_angle + angle_offset)
        cos_a = math.cos(rad)
        sin_a = math.sin(rad)
        
        # Step along the ray until we hit a wall or reach max distance
        for dist in range(1, SENSOR_DIST + 1):
            sx = self.car_pos.x() + cos_a * dist
            sy = self.car_pos.y() + sin_a * dist
            
            # Check if out of bounds
            if not (0 <= sx < self.w and 0 <= sy < self.h):
                return dist / SENSOR_DIST  # Return distance where we went out of bounds
            
            # Check pixel brightness (dark = wall)
            c = QColor(self.map.pixel(int(sx), int(sy)))
            brightness = (c.red() + c.green() + c.blue()) / 3.0
            if brightness < 100:  # Wall threshold
                return dist / SENSOR_DIST  # Normalized distance to wall
        
        return 1.0  # No wall found within sensor range
    
    def get_state(self):
        """State: 9 RAY-CAST sensors + prev_steering + current target (angle+dist) + next target (angle+dist)"""
        sensor_vals = []
        self.sensor_coords = []
        
        # 9 sensors with RAY-CASTING: returns ACTUAL distance to walls
        # -90° (left), -45°, -30°, -15°, 0° (front), 15°, 30°, 45°, 90° (right)
        angles = [-90, -45, -30, -15, 0, 15, 30, 45, 90]
        
        for a in angles:
            # Get actual distance to wall via ray-casting
            distance = self.ray_cast(a)
            sensor_vals.append(distance)
            
            # Store endpoint for visualization (at actual detected distance or max)
            rad = math.radians(self.car_angle + a)
            actual_dist = distance * SENSOR_DIST
            sx = self.car_pos.x() + math.cos(rad) * actual_dist
            sy = self.car_pos.y() + math.sin(rad) * actual_dist
            self.sensor_coords.append(QPointF(sx, sy))
            
        # Calculate angle/distance to CURRENT target
        dx = self.target_pos.x() - self.car_pos.x()
        dy = self.target_pos.y() - self.car_pos.y()
        dist = math.sqrt(dx*dx + dy*dy)
        
        angle_to_target = math.degrees(math.atan2(dy, dx))
        angle_diff = (angle_to_target - self.car_angle) % 360
        if angle_diff > 180: 
            angle_diff -= 360
        
        norm_angle = angle_diff / 180.0  # -1 to 1
        norm_dist = min(dist / 800.0, 1.0)  # 0 to 1
        
        # Calculate angle/distance to NEXT target (lookahead for path planning)
        next_idx = self.current_target_idx + 1
        if next_idx < len(self.targets):
            next_target = self.targets[next_idx]
            dx2 = next_target.x() - self.car_pos.x()
            dy2 = next_target.y() - self.car_pos.y()
            dist2 = math.sqrt(dx2*dx2 + dy2*dy2)
            angle_to_next = math.degrees(math.atan2(dy2, dx2))
            angle_diff2 = (angle_to_next - self.car_angle) % 360
            if angle_diff2 > 180:
                angle_diff2 -= 360
            norm_angle2 = angle_diff2 / 180.0
            norm_dist2 = min(dist2 / 800.0, 1.0)
        else:
            # No next target - use zeros
            norm_angle2 = 0.0
            norm_dist2 = 0.0
        
        # State: [9 sensors, prev_steering, target_angle, target_dist, next_angle, next_dist]
        state = sensor_vals + [self.prev_steering, norm_angle, norm_dist, norm_angle2, norm_dist2]
        return np.array(state, dtype=np.float32), dist

    def step(self, action):
        """Execute action and return next state, reward, done"""
        # Get current state to determine speed
        current_state, _ = self.get_state()
        # State layout: [0-8: sensors, 9: prev_steering, 10: target_angle, 11: target_dist, 12: next_angle, 13: next_dist]
        current_angle_to_target = current_state[10]  # Target angle is now at index 10
        sensors = current_state[:9]
        
        # Apply steering from action
        steering = action[0] * MAX_STEERING
        self.car_angle += steering
        
        # Update prev_steering for next state (normalized -1 to 1)
        self.prev_steering = action[0]
        
        # ADAPTIVE SPEED based on what the car SEES (sensors)
        speed = MAX_SPEED
        
        # 1. Slow down when not facing target (to allow reorientation)
        angle_factor = abs(current_angle_to_target)
        if angle_factor > 0.7:  # More than 126 degrees off - almost backwards!
            speed = min(speed, MAX_SPEED * 0.15)  # Near stop - turn in place
        elif angle_factor > 0.5:  # More than 90 degrees off
            speed = min(speed, MAX_SPEED * 0.25)  # Very slow - focus on turning
        elif angle_factor > 0.25:  # More than 45 degrees off
            speed = min(speed, MAX_SPEED * 0.5)
        
        # 2. Slow down based on SENSOR DATA (narrow streets, walls nearby)
        min_sensor = min(sensors)
        if min_sensor < 0.3:  # Wall very close - slow way down
            speed = min(speed, MAX_SPEED * 0.3)
        elif min_sensor < 0.5:  # Wall nearby - caution
            speed = min(speed, MAX_SPEED * 0.5)
        
        # 3. Slow down in narrow roads (side sensors detect road width)
        left_clear = sensors[0]   # -90° (left side)
        right_clear = sensors[8]  # +90° (right side)
        road_width = left_clear + right_clear  # Higher = wider road
        if road_width < 1.0:  # Narrow road - be careful
            speed = min(speed, MAX_SPEED * 0.5)
        
        rad = math.radians(self.car_angle)
        new_x = self.car_pos.x() + math.cos(rad) * speed
        new_y = self.car_pos.y() + math.sin(rad) * speed
        self.car_pos = QPointF(new_x, new_y)
        
        next_state, dist = self.get_state()
        sensors = next_state[:9]
        angle_to_target = next_state[10]  # Target angle is at index 10
        
        reward = -0.1  # Small penalty for each step (encourages efficiency)
        done = False
        
        # Check for crash
        car_val = self.check_pixel(self.car_pos.x(), self.car_pos.y())
        
        if car_val < 0.4:
            # CRASH - harsh penalty
            reward = -200
            done = True
            self.alive = False
        elif dist < 25:
            # REACHED TARGET - escalating rewards (later targets worth more)
            target_num = self.current_target_idx + 1  # 1, 2, 3, 4
            reward = 100 * target_num  # Target 1=100, 2=200, 3=300, 4=400
            
            has_next = self.switch_to_next_target()
            if has_next:
                done = False
                _, new_dist = self.get_state()
                self.prev_dist = new_dist
            else:
                # ALL TARGETS COMPLETED! Big bonus + efficiency bonus
                completion_bonus = 1000  # Huge bonus for completing all targets
                efficiency_bonus = max(0, 2000 - self.episode_timesteps)  # Faster = better
                reward += completion_bonus + efficiency_bonus
                done = True
        else:
            # Progress toward target (DOMINANT REWARD - must outweigh everything else)
            if self.prev_dist is not None:
                progress = self.prev_dist - dist  # Positive when getting closer, negative when going away
                reward += progress * 50  # VERY strong - going away MUST hurt
            
            # Small shaping rewards (kept minimal so progress dominates)
            center_clear = sensors[4]  # Center sensor
            reward += center_clear * 2  # Small bonus for clear path
            
            # Road centering - tiny bonus
            left_side = sensors[0]
            right_side = sensors[8]
            centering = 1.0 - abs(left_side - right_side)
            reward += centering * 1  # Minimal centering bonus
            
            # Alignment bonus - only when facing roughly toward target
            alignment = 1.0 - abs(angle_to_target)
            reward += alignment * 2  # Small alignment reward
            
            # Wall proximity penalty
            min_sensor = min(sensors)
            if min_sensor < 0.3:
                reward -= 3  # Penalty for being too close to walls
            
            self.prev_dist = dist
        
        self.score += reward
        self.episode_reward += reward
        self.episode_timesteps += 1
        
        return next_state, reward, done

    def check_pixel(self, x, y):
        """Check if pixel is road (>0.5) or wall (<0.5)"""
        if 0 <= x < self.w and 0 <= y < self.h:
            c = QColor(self.map.pixel(int(x), int(y)))
            return ((c.red() + c.green() + c.blue()) / 3.0) / 255.0
        return 0.0  # Out of bounds = wall

    def select_action(self, state):
        if self.total_timesteps < START_TIMESTEPS:
            action = np.random.uniform(-1, 1, size=(self.action_dim,))
        else:
            action = self.agent.select_action(state)
            noise = np.random.normal(0, EXPL_NOISE, size=self.action_dim)
            action = (action + noise).clip(-self.max_action, self.max_action)
        return action

# ==========================================
# WIDGETS
# ==========================================
class RewardChart(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumHeight(150)
        self.setStyleSheet(f"background-color: {C_PANEL.name()}; border-radius: 5px;")
        self.scores = []
        self.max_points = 50

    def update_chart(self, new_score):
        self.scores.append(new_score)
        if len(self.scores) > self.max_points:
            self.scores.pop(0)
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        painter.fillRect(0, 0, w, h, C_PANEL)
        
        if len(self.scores) < 2:
            return

        min_val, max_val = min(self.scores), max(self.scores)
        if max_val == min_val: max_val += 1
        
        points = []
        step_x = w / (self.max_points - 1)
        
        for i, score in enumerate(self.scores):
            x = i * step_x
            ratio = (score - min_val) / (max_val - min_val)
            y = h - (ratio * (h * 0.8) + (h * 0.1))
            points.append(QPointF(x, y))

        path = QPainterPath()
        path.moveTo(points[0])
        for p in points[1:]:
            path.lineTo(p)
            
        painter.setPen(QPen(C_ACCENT, 2))
        painter.drawPath(path)

class SensorItem(QGraphicsItem):
    def __init__(self):
        super().__init__()
        self.setZValue(90)
        self.is_detecting = True
        
    def set_detecting(self, detecting):
        self.is_detecting = detecting
        self.update()
    
    def boundingRect(self):
        return QRectF(-4, -4, 8, 8)
    
    def paint(self, painter, option, widget):
        color = C_SENSOR_ON if self.is_detecting else C_SENSOR_OFF
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(color))
        painter.drawEllipse(QPointF(0, 0), 3, 3)

class CarItem(QGraphicsItem):
    def __init__(self):
        super().__init__()
        self.setZValue(100)

    def boundingRect(self):
        return QRectF(-CAR_WIDTH/2, -CAR_HEIGHT/2, CAR_WIDTH, CAR_HEIGHT)

    def paint(self, painter, option, widget):
        painter.setBrush(QBrush(C_ACCENT))
        painter.setPen(QPen(Qt.GlobalColor.white, 1))
        painter.drawRoundedRect(self.boundingRect(), 2, 2)
        painter.setBrush(Qt.GlobalColor.white)
        painter.drawRect(int(CAR_WIDTH/2)-2, -3, 2, 6)

class TargetItem(QGraphicsItem):
    def __init__(self, color=None, is_active=True, number=1):
        super().__init__()
        self.setZValue(50)
        self.pulse = 0
        self.growing = True
        self.color = color if color else QColor(0, 255, 255)
        self.is_active = is_active
        self.number = number

    def set_active(self, active):
        self.is_active = active
        self.update()

    def boundingRect(self):
        return QRectF(-20, -20, 40, 40)

    def paint(self, painter, option, widget):
        if self.is_active:
            if self.growing:
                self.pulse += 0.5
                if self.pulse > 10: self.growing = False
            else:
                self.pulse -= 0.5
                if self.pulse < 0: self.growing = True
            
            r = 10 + self.pulse
            painter.setPen(Qt.PenStyle.NoPen)
            outer_color = QColor(self.color)
            outer_color.setAlpha(100)
            painter.setBrush(QBrush(outer_color)) 
            painter.drawEllipse(QPointF(0,0), r, r)
            painter.setBrush(QBrush(self.color)) 
            painter.setPen(QPen(Qt.GlobalColor.white, 2))
            painter.drawEllipse(QPointF(0,0), 8, 8)
        else:
            dimmed = QColor(self.color)
            dimmed.setAlpha(120)
            painter.setPen(QPen(Qt.GlobalColor.white, 1))
            painter.setBrush(QBrush(dimmed))
            painter.drawEllipse(QPointF(0,0), 6, 6)
        
        painter.setPen(QPen(Qt.GlobalColor.white))
        painter.setFont(QFont("Arial", 10, QFont.Weight.Bold))
        painter.drawText(QRectF(-10, -10, 20, 20), Qt.AlignmentFlag.AlignCenter, str(self.number))

# ==========================================
# MAIN APP
# ==========================================
class TD3NavApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("TD3 Car Navigation")
        self.resize(1300, 850)
        self.setStyleSheet(f"""
            QMainWindow {{ background-color: {C_BG_DARK.name()}; }}
            QLabel {{ color: {C_TEXT.name()}; font-family: Segoe UI; font-size: 13px; }}
            QPushButton {{ background-color: {C_PANEL.name()}; color: white; border: 1px solid {C_INFO_BG.name()}; padding: 8px; border-radius: 4px; }}
            QPushButton:hover {{ background-color: {C_INFO_BG.name()}; }}
            QPushButton:checked {{ background-color: {C_ACCENT.name()}; color: black; }}
            QTextEdit {{ background-color: {C_PANEL.name()}; color: #D8DEE9; border: none; font-family: Consolas; font-size: 11px; }}
        """)

        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)

        panel = QFrame()
        panel.setFixedWidth(300)
        vbox = QVBoxLayout(panel)
        vbox.setSpacing(10)
        
        vbox.addWidget(QLabel("<b>TD3 CONTROLS</b>"))
        
        self.lbl_status = QLabel("1. Click Map -> CAR\n2. Click Map -> TARGET(S)")
        self.lbl_status.setStyleSheet(f"background-color: {C_INFO_BG.name()}; padding: 10px; border-radius: 5px;")
        vbox.addWidget(self.lbl_status)

        self.btn_run = QPushButton("▶ START (Space)")
        self.btn_run.setCheckable(True)
        self.btn_run.setEnabled(False) 
        self.btn_run.clicked.connect(self.toggle_training)
        vbox.addWidget(self.btn_run)
        
        self.btn_reset = QPushButton("↺ RESET ALL")
        self.btn_reset.clicked.connect(self.full_reset)
        vbox.addWidget(self.btn_reset)
        
        self.btn_load = QPushButton("📂 LOAD MAP")
        self.btn_load.clicked.connect(self.load_map_dialog)
        vbox.addWidget(self.btn_load)

        vbox.addSpacing(15)
        vbox.addWidget(QLabel("REWARD HISTORY"))
        self.chart = RewardChart()
        vbox.addWidget(self.chart)

        stats = QFrame()
        stats.setStyleSheet(f"background-color: {C_PANEL.name()}; border-radius: 5px;")
        sg = QGridLayout(stats)
        sg.setContentsMargins(10, 10, 10, 10)
        
        self.val_ts = QLabel("0")
        self.val_ts.setStyleSheet(f"color: {C_ACCENT.name()}; font-weight: bold;")
        sg.addWidget(QLabel("Timesteps:"), 0, 0)
        sg.addWidget(self.val_ts, 0, 1)
        
        self.val_ep = QLabel("0")
        self.val_ep.setStyleSheet(f"color: {C_ACCENT.name()}; font-weight: bold;")
        sg.addWidget(QLabel("Episode:"), 1, 0)
        sg.addWidget(self.val_ep, 1, 1)
        
        self.val_rew = QLabel("0")
        self.val_rew.setStyleSheet(f"color: {C_ACCENT.name()}; font-weight: bold;")
        sg.addWidget(QLabel("Reward:"), 2, 0)
        sg.addWidget(self.val_rew, 2, 1)
        
        self.val_targets = QLabel("0/0")
        self.val_targets.setStyleSheet(f"color: {C_SUCCESS.name()}; font-weight: bold;")
        sg.addWidget(QLabel("Targets:"), 3, 0)
        sg.addWidget(self.val_targets, 3, 1)
        
        vbox.addWidget(stats)

        vbox.addWidget(QLabel("LOGS"))
        self.log = QTextEdit()
        self.log.setReadOnly(True)
        vbox.addWidget(self.log)

        main_layout.addWidget(panel)

        self.scene = QGraphicsScene()
        self.view = QGraphicsView(self.scene)
        self.view.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.view.setStyleSheet(f"border: 2px solid {C_PANEL.name()};")
        self.view.mousePressEvent = self.on_click
        main_layout.addWidget(self.view)

        self.setup_map("city_map.JPG")
        self.setup_state = 0 
        self.timer = QTimer()
        self.timer.timeout.connect(self.game_loop)
        
        self.car_item = CarItem()
        self.target_items = []
        self.sensor_items = [SensorItem() for _ in range(9)]  # 9 sensors (including side sensors)
        for s in self.sensor_items:
            self.scene.addItem(s)
        
        self.current_state = None

    def add_log(self, msg):
        self.log.append(msg)
        self.log.verticalScrollBar().setValue(self.log.verticalScrollBar().maximum())

    def setup_map(self, path):
        if not os.path.exists(path):
            img = QImage(1000, 800, QImage.Format.Format_RGB32)
            img.fill(C_BG_DARK)
            p = QPainter(img)
            p.setBrush(Qt.GlobalColor.white)
            p.setPen(Qt.PenStyle.NoPen)
            p.drawEllipse(100, 100, 800, 600)
            p.setBrush(C_BG_DARK)
            p.drawEllipse(250, 250, 500, 300)
            p.end()
            img.save(path)
        self.map_img = QImage(path).convertToFormat(QImage.Format.Format_RGB32)
        self.scene.clear()
        self.scene.addPixmap(QPixmap.fromImage(self.map_img))
        self.brain = CarBrain(self.map_img)
        self.add_log(f"Map loaded. Device: {device}")

    def load_map_dialog(self):
        f, _ = QFileDialog.getOpenFileName(self, "Load Map", "", "Images (*.png *.jpg *.JPG)")
        if f: 
            self.full_reset()
            self.setup_map(f)

    def on_click(self, event):
        pt = self.view.mapToScene(event.pos())
        if self.setup_state == 0:
            self.brain.set_start_pos(pt) 
            self.scene.addItem(self.car_item)
            self.car_item.setPos(pt)
            self.setup_state = 1
            self.lbl_status.setText("Click -> TARGET(S)\nRight-click when done")
        elif self.setup_state == 1:
            if event.button() == Qt.MouseButton.LeftButton:
                self.brain.add_target(pt)
                idx = len(self.brain.targets) - 1
                color = TARGET_COLORS[idx % len(TARGET_COLORS)]
                item = TargetItem(color, idx == 0, len(self.brain.targets))
                item.setPos(pt)
                self.scene.addItem(item)
                self.target_items.append(item)
                self.lbl_status.setText(f"Targets: {len(self.brain.targets)}\nRight-click to start")
                self.add_log(f"Target #{len(self.brain.targets)} at ({pt.x():.0f}, {pt.y():.0f})")
            elif event.button() == Qt.MouseButton.RightButton:
                if len(self.brain.targets) > 0:
                    self.setup_state = 2
                    self.lbl_status.setText(f"READY! {len(self.brain.targets)} target(s). Press SPACE")
                    self.lbl_status.setStyleSheet(f"background-color: {C_SUCCESS.name()}; color: black; padding: 10px;")
                    self.btn_run.setEnabled(True)
                    self.current_state = self.brain.reset()
                    self.update_visuals()

    def full_reset(self):
        self.timer.stop()
        self.btn_run.setChecked(False)
        self.btn_run.setEnabled(False)
        self.setup_state = 0
        if self.car_item.scene():
            self.scene.removeItem(self.car_item)
        for t in self.target_items:
            self.scene.removeItem(t)
        self.target_items = []
        self.brain.targets = []
        self.brain.current_target_idx = 0
        self.brain.targets_reached = 0
        for s in self.sensor_items:
            if s.scene() == self.scene:
                self.scene.removeItem(s)
        self.lbl_status.setText("1. Click Map -> CAR\n2. Click Map -> TARGET(S)")
        self.lbl_status.setStyleSheet(f"background-color: {C_INFO_BG.name()}; padding: 10px;")
        self.add_log("--- RESET ---")
        self.chart.scores = []
        self.chart.update()
        self.current_state = None

    def toggle_training(self):
        if self.btn_run.isChecked():
            self.timer.start(16)
            self.btn_run.setText("⏸ PAUSE")
        else:
            self.timer.stop()
            self.btn_run.setText("▶ RESUME")

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Space and self.setup_state == 2:
            self.btn_run.click()

    def game_loop(self):
        if self.setup_state != 2:
            return
        
        if self.current_state is None:
            self.current_state = self.brain.reset()
            self.brain.episode_num += 1

        prev_idx = self.brain.current_target_idx
        
        action = self.brain.select_action(self.current_state)
        next_state, reward, done = self.brain.step(action)
        
        done_float = float(done)
        self.brain.replay_buffer.add((self.current_state, next_state, action, reward, done_float))
        
        self.current_state = next_state
        self.brain.total_timesteps += 1
        
        if len(self.brain.replay_buffer) >= BATCH_SIZE:
            self.brain.agent.train(self.brain.replay_buffer)
        
        if self.brain.current_target_idx != prev_idx:
            self.add_log(f"<font color='#88C0D0'>🎯 Target {prev_idx + 1} reached!</font>")
        
        if done:
            targets_hit = self.brain.targets_reached
            
            if not self.brain.alive:
                # Crashed
                self.brain.consecutive_crashes += 1
                self.add_log(f"<font color='#BF616A'>CRASH ({self.brain.consecutive_crashes}/{MAX_CONSECUTIVE_CRASHES}) | Ep {self.brain.episode_num} | Targets: {targets_hit}/{len(self.brain.targets)} | Rew: {self.brain.episode_reward:.1f}</font>")
            else:
                # Completed all targets
                self.brain.consecutive_crashes = 0
                self.add_log(f"<font color='#A3BE8C'>🏆 ALL TARGETS! | Ep {self.brain.episode_num} | Rew: {self.brain.episode_reward:.1f}</font>")
            
            self.chart.update_chart(self.brain.episode_reward)
            
            if self.brain.consecutive_crashes >= MAX_CONSECUTIVE_CRASHES:
                self.add_log(f"<font color='#BF616A'><b>⚠️ {MAX_CONSECUTIVE_CRASHES} crashes - resetting...</b></font>")
                self.brain.consecutive_crashes = 0
            
            self.current_state = self.brain.reset()
            self.brain.episode_num += 1

        self.update_visuals()
        self.val_ts.setText(str(self.brain.total_timesteps))
        self.val_ep.setText(str(self.brain.episode_num))
        self.val_rew.setText(f"{self.brain.episode_reward:.1f}")
        self.val_targets.setText(f"{self.brain.targets_reached}/{len(self.brain.targets)}")

    def update_visuals(self):
        self.car_item.setPos(self.brain.car_pos)
        self.car_item.setRotation(self.brain.car_angle)
        
        for i, t in enumerate(self.target_items):
            t.set_active(i == self.brain.current_target_idx)
        
        self.scene.update()
        
        state, _ = self.brain.get_state()
        for i, coord in enumerate(self.brain.sensor_coords):
            if i < len(self.sensor_items):
                self.sensor_items[i].setPos(coord)
                s_val = state[i]
                self.sensor_items[i].set_detecting(s_val > 0.5)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = TD3NavApp()
    win.show()
    sys.exit(app.exec())
