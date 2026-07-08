import os
import warnings

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message="Could not find the number of physical cores.*")
warnings.filterwarnings("ignore", message="Stochastic Optimizer: Maximum iterations.*")

import pygame
import random
import threading
import time
import numpy as np
import sys
import math
from models.q_learning import QLearningAgent
from models.clustering import ClusteringModel
from models.regression import RegressionModel
from models.neural_network import NeuralNetworkModel

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WORLD_WIDTH = 1400
WORLD_HEIGHT = 800
MAIN_AREA_WIDTH = 1600
RIGHT_SIDEBAR_GAP = 20
RIGHT_SIDEBAR_W = 380
RIGHT_PANEL_W = 362          # expanded: use more of the sidebar width
RIGHT_PANEL_PADDING = (RIGHT_SIDEBAR_W - RIGHT_PANEL_W) // 2
UI_WIDTH = MAIN_AREA_WIDTH + RIGHT_SIDEBAR_GAP + RIGHT_SIDEBAR_W
UI_HEIGHT = 1000
TOP_BAR_HEIGHT = 0
BOTTOM_BAR_HEIGHT = 0
LEFT_SIDEBAR_W = 0
COLUMN_GAP = 0
RIGHT_SIDEBAR_X = MAIN_AREA_WIDTH + RIGHT_SIDEBAR_GAP
RIGHT_PANEL_X = RIGHT_SIDEBAR_X + RIGHT_PANEL_PADDING
RIGHT_STACK_TOP = 12
RIGHT_STACK_GAP = 50
RIGHT_SCENARIO_H   = 210
RIGHT_CONGESTION_H = 284
RIGHT_OVERVIEW_H   = 262
RIGHT_CONGESTION_Y = RIGHT_STACK_TOP + RIGHT_SCENARIO_H + RIGHT_STACK_GAP
RIGHT_OVERVIEW_Y   = RIGHT_CONGESTION_Y + RIGHT_CONGESTION_H + RIGHT_STACK_GAP

COLOR_BG = (2, 8, 13)
COLOR_BG_ALT = (3, 11, 16)
COLOR_PANEL = (6, 19, 26)
COLOR_PANEL_ALT = (7, 24, 32)
COLOR_PANEL_INNER = (8, 28, 38)
COLOR_BORDER = (34, 57, 72)
COLOR_BORDER_STRONG = (41, 73, 88)
COLOR_DIVIDER = (19, 40, 50)
COLOR_TEXT = (244, 248, 250)
COLOR_SECONDARY = (200, 215, 225)
COLOR_MUTED = (160, 175, 185)
COLOR_GREEN = (74, 240, 82)
COLOR_CYAN = (0, 183, 255)
COLOR_YELLOW = (255, 184, 28)
COLOR_RED = (255, 67, 67)

HEADER_RECT = pygame.Rect(0, 0, UI_WIDTH, TOP_BAR_HEIGHT)
BOTTOM_BAR_RECT = pygame.Rect(0, UI_HEIGHT - BOTTOM_BAR_HEIGHT, UI_WIDTH, BOTTOM_BAR_HEIGHT)
LEFT_PANEL_RECT = pygame.Rect(0, TOP_BAR_HEIGHT, LEFT_SIDEBAR_W, UI_HEIGHT - TOP_BAR_HEIGHT - BOTTOM_BAR_HEIGHT)
RIGHT_PANEL_RECT = pygame.Rect(RIGHT_SIDEBAR_X, TOP_BAR_HEIGHT, RIGHT_SIDEBAR_W, UI_HEIGHT - TOP_BAR_HEIGHT - BOTTOM_BAR_HEIGHT)
MAP_X = 0
MAP_Y = TOP_BAR_HEIGHT
MAP_W = 1600
MAP_H = UI_HEIGHT - TOP_BAR_HEIGHT
MAP_RECT = pygame.Rect(MAP_X, MAP_Y, MAP_W, MAP_H)
CENTER_REGION_RECT = MAP_RECT


def asset_path(*parts):
    return os.path.join(BASE_DIR, *parts)


def model_path(filename):
    return asset_path("models", "saved", filename)


# Global Constants
defaultRed = 150
defaultYellow = 2
defaultGreen = 10
defaultMinimum = 5
defaultMaximum = 60
noOfSignals = 4
simTime = 2000          # seconds
FPS = 75
clock = pygame.time.Clock()
detectionTime = 5
gap = 20              # queue gap between stopped vehicles
speeds = {'car': 2.0, 'orange_car': 2.0, 'black_car': 1.95, 'silver_car': 2.0, 'blue_car': 2.0, 'bus_white': 1.6, 'bus_green': 1.6, 'truck': 1.6, 'bike_blue': 2.2, 'bike_red': 2.2}
carTime = 2; orange_carTime = 2; black_carTime = 2; silver_carTime = 2; blue_carTime = 2; bikeTime = 1; bus_whiteTime = 2.5; bus_greenTime = 2.5; truckTime = 2.5
vehicleTypes = {0: 'car', 1: 'bus_white', 2: 'truck', 3: 'silver_car', 4: 'blue_car', 5: 'bus_green', 6: 'bike_blue', 7: 'orange_car', 8: 'black_car', 9: 'bike_red'}
directionNumbers = {0: 'right', 1: 'down', 2: 'left', 3: 'up'}
vehicleSpawnWeights = {'car': 20, 'orange_car': 16, 'black_car': 14, 'silver_car': 16, 'blue_car': 16, 'bike_blue': 6, 'bike_red': 6, 'bus_white': 7, 'bus_green': 6, 'truck': 7}
directionSpawnWeights = {'right': 25, 'down': 25, 'left': 25, 'up': 25}
spawnableLanes = {'right': [0, 1], 'down': [0, 1], 'left': [1, 2], 'up': [1, 2]}
turnableLanes = {'right': [1], 'down': [1], 'left': [2], 'up': [2]}
turnEligibleVehicles = {'car', 'orange_car', 'black_car', 'silver_car', 'blue_car', 'bike_blue', 'bike_red'}
turnExitDirection = {
    'right': 'down',
    'down': 'left',
    'left': 'up',
    'up': 'right'
}
spawnClearance = 18
spawnBackupDistance = 90
queueBackupMinimum = 5
spawnIntervalMin = 0.25
spawnIntervalMax = 0.65
earlyReleaseMinimumGreen = 7
rewardThroughputWeight = 1.0
rewardLeftoverPenalty = 0.5
rewardExternalPenalty = 0.1
rewardWaitPenalty = 0.05
useControlCenterVehicleStyle = False
vehicleTelemetryColors = {
    'car': (239, 92, 63),
    'orange_car': (245, 158, 11),
    'black_car': (36, 45, 58),
    'silver_car': (190, 203, 217),
    'blue_car': (41, 151, 255),
    'bus_white': (235, 241, 246),
    'bus_green': (53, 217, 71),
    'truck': (218, 226, 236),
    'bike_blue': (30, 144, 255),
    'bike_red': (220, 20, 60)
}

# Vehicle spawn starting coordinates
x = {'right': [0, 0, 0], 'down': [758, 716, 684], 'left': [1400, 1400, 1400], 'up': [604, 640, 687]}
y = {'right': [330, 364, 390], 'down': [0, 0, 0], 'left': [445, 435, 405], 'up': [800, 800, 800]}
laneCenterX = {'right': [0, 0, 0], 'down': [768, 726, 694], 'left': [1400, 1400, 1400], 'up': [584, 620, 667]}
laneCenterY = {'right': [340, 374, 400], 'down': [0, 0, 0], 'left': [455, 445, 415], 'up': [800, 800, 800]}

stopLines = {'right': 550, 'down': 300, 'left': 840, 'up': 505}
defaultStop = {'right': 540, 'down': 275, 'left': 856, 'up': 515}

# UI coordinates
signalCoods = [(530,230),(810,230),(810,570),(530,570)]
signalTimerCoods = [(530,210),(810,210),(810,550),(530,550)]
vehicleCountCoods = [(480,210),(880,210),(880,550),(480,550)]
mid = {'right':{'x':705,'y':445},'down':{'x':695,'y':450},'left':{'x':650,'y':430},'up':{'x':695,'y':400}}

# ML Models Initialization
q_learning_agent = QLearningAgent(learning_rate=0.1, discount_factor=0.95, epsilon=0.3)
clustering_model = ClusteringModel(method='kmeans', n_clusters=3)
regression_model = RegressionModel()
neural_network_model = NeuralNetworkModel(hidden_layers=(64, 32), max_iter=500)

# Error history and weights for adaptive ensembling
mlr_error_history = []
nn_error_history = []
w_mlr = 0.5
w_nn = 0.5

# State Variables
signals = []
currentGreen = 0   # Indicates which signal is green currently
nextGreen = (currentGreen+1)%noOfSignals
currentYellow = 0   # Indicates whether yellow signal is on or off 

vehicles = {'right': {0:[], 1:[], 2:[], 'crossed':0}, 'down': {0:[], 1:[], 2:[], 'crossed':0}, 'left': {0:[], 1:[], 2:[], 'crossed':0}, 'up': {0:[], 1:[], 2:[], 'crossed':0}}
all_vehicles = [] # Global list for collision detection
vehicleTypeCount = {'car': 0, 'orange_car': 0, 'black_car': 0, 'silver_car': 0, 'blue_car': 0, 'bus_white': 0, 'bus_green': 0, 'truck': 0, 'bike_blue': 0, 'bike_red': 0}

timeElapsed = 0
simulationRunning = True
traffic_history = []
green_time_history = []
last_prediction = {
    'direction': directionNumbers[currentGreen],
    'green_time': defaultGreen,
    'cluster': 'medium',
    'vehicles': 0,
    'model': 'Hierarchical Ensemble',
    'priority': 'Normal'
}
last_all_predictions = {
    'regression': defaultGreen,
    'regression_raw': defaultGreen,
    'neural_network': defaultGreen,
    'neural_network_raw': defaultGreen,
    'hybrid': defaultGreen,
    'hybrid_raw': defaultGreen,
    'scale_factor': 1.0,
    'cluster': 'medium'
}
last_phase_stats = {
    'throughput': 0,
    'leftover': 0,
    'others_total': 0,
    'avg_wait': 0.0,
    'reward': 0.0,
    'target': defaultGreen,
    'released_early': False,
    'duration': 9
}

# Phase tracking for Q-Learning rewards
phase_crossed_start = 0       # crossed count when green phase started
phase_q_state = None           # Q-learning state at phase start
phase_q_action = None          # Q-learning action at phase start
phase_wait_record_start = 0

# Outcome-based training data (actual results, not self-predictions)
outcome_records = []
completed_wait_records = []
last_training_sample_count = 0

# Thread-safe lock for simulation data
simulation_lock = threading.Lock()

# Global cache for rotated vehicle surfaces to eliminate rendering stutter
rotated_image_cache = {}


class SimState:
    def __init__(self, mode):
        self.mode = mode  # 'ai' or 'fixed'
        self.all_vehicles = []
        self.vehicles = {
            'right': {0: [], 1: [], 2: [], 'crossed': 0},
            'down': {0: [], 1: [], 2: [], 'crossed': 0},
            'left': {0: [], 1: [], 2: [], 'crossed': 0},
            'up': {0: [], 1: [], 2: [], 'crossed': 0}
        }
        self.currentGreen = 0
        self.currentYellow = 0
        self.nextGreen = 1
        self.timeElapsed = 0.0
        self.green_timer = 0.0
        self.yellow_timer = 0.0
        self.current_allocated_green = 15.0
        self.completed_wait_records = []
        self.total_wait_time = 0.0
        # Phase tracking for Q-Learning rewards (mirrors main mode)
        self.phase_crossed_start = 0
        self.phase_q_state = None
        self.phase_q_action = None
        self.phase_initial_queue = 0
        self.phase_elapsed = 0.0
        self.phase_wait_record_start = 0
        self.phase_started = False


class TrafficSignal:
    def __init__(self, red, yellow, green):
        self.red = red
        self.yellow = yellow
        self.green = green
        self.signalText = ""

def record_vehicle_crossing(vehicle):
    if vehicle.sim:
        vehicle.sim.completed_wait_records.append({
            'direction': vehicle.spawn_direction,
            'wait': vehicle.waiting_time
        })
    else:
        completed_wait_records.append({
            'direction': vehicle.spawn_direction,
            'wait': vehicle.waiting_time
        })


def average_phase_waiting_time(direction, start_index):
    wait_times = [
        record['wait']
        for record in completed_wait_records[start_index:]
        if record['direction'] == direction
    ]

    with simulation_lock:
        snapshot = list(all_vehicles)
    for vehicle in snapshot:
        if vehicle.crossed:
            continue
        if vehicle.spawn_direction == direction:
            wait_times.append(vehicle.waiting_time)

    return sum(wait_times) / max(1, len(wait_times))


def dashboard_waiting_time():
    with simulation_lock:
        active_waits = [v.waiting_time for v in all_vehicles if not v.crossed]
    recent_completed_waits = [record['wait'] for record in completed_wait_records[-50:]]
    wait_times = active_waits + recent_completed_waits
    return sum(wait_times) / max(1, len(wait_times))


def total_waiting_excluding(signal_index, sim=None):
    total = 0
    for i in range(noOfSignals):
        if i != signal_index:
            _, waiting = extract_traffic_features(directionNumbers[i], sim)
            total += waiting
    return total


def calculate_phase_reward(throughput, leftover, others_total, avg_wait, phase_elapsed, initial_queue):
    """
    Reward redesign:
    - PRIMARY: Clear the initial queue (throughput / initial_queue)
    - SECONDARY: Don't leave vehicles stranded (heavy penalty)
    - TERTIARY: Efficiency bonus only when fully cleared
    """
    if initial_queue == 0:
        # No vehicles expected — penalty for wasted green time
        return -0.3 * phase_elapsed

    if leftover == 0:
        clearance_ratio = throughput / max(1, initial_queue)  # 1.0 = perfect
        starvation_penalty = 0.0
    else:
        clearance_ratio = 0.0  # NO bonus for partial clearance
        # Heavy penalty for NOT clearing the queue
        starvation_penalty = -8.0 * (leftover / max(1, initial_queue))

    # Efficiency bonus: only when fully cleared, reward shorter phases
    # This prevents the agent from extending green "just in case"
    efficiency_bonus = 0.0
    if leftover == 0 and initial_queue > 0:
        # Cleared everything — bonus for doing it fast (cap at +1.0)
        efficiency_bonus = min(1.0, 15.0 / max(1, phase_elapsed))

    reward = (
        4.0 * clearance_ratio           # Main objective: clear the queue
        + starvation_penalty            # Heavy: don't leave vehicles behind
        + efficiency_bonus              # Small bonus for efficient clearance
        - 0.08 * others_total           # Penalty for starving other lanes
        - 0.015 * avg_wait              # Small penalty for long waits
    )
    return reward


# Global cache for vehicle images to speed up loading and spawning
vehicle_image_cache = {}

class Vehicle(pygame.sprite.Sprite):
    active_preset = 'Normal'
    def __init__(self, lane, vehicleClass, direction_number, direction, turn_direction, sim=None):
        pygame.sprite.Sprite.__init__(self)
        self.sim = sim
        self.lane = lane
        self.vehicleClass = vehicleClass
        self.speed = speeds[vehicleClass]
        self.current_speed = self.speed
        self.direction_number = direction_number
        self.direction = direction
        self.spawn_direction = direction
        self.spawn_lane = lane
        self.crossed = 0
        self.waiting_time = 0.0
        self.turn_direction = turn_direction
        self.will_turn = turn_direction is not None
        self.turned = 0
        self.turn_angle = 0.0
        self.rotateAngle = 0
        self.turn_start_x = None
        self.turn_start_y = None
        self.spawned = False
        
        # Check cache before loading from disk to eliminate startup/spawning latency
        cache_key = (direction, vehicleClass)
        if cache_key not in vehicle_image_cache:
            path = asset_path("images", direction, vehicleClass + ".png")
            vehicle_image_cache[cache_key] = pygame.image.load(path).convert_alpha()
        self.original_image = vehicle_image_cache[cache_key]
        self.image = self.original_image
        self.x, self.y = self.lane_aligned_position(direction, lane)

        # Default behavior: spawn naturally at the road edge. Only place a new
        # vehicle behind a queue when that queue has visibly backed up to spawn.
        self.stop = defaultStop[direction]
        if self.spawn_area_blocked():
            if self.queue_backed_up_to_spawn():
                self.place_behind_queue()
            else:
                return

        with simulation_lock:
            target_vehicles = self.sim.vehicles if self.sim else vehicles
            target_all = self.sim.all_vehicles if self.sim else all_vehicles
            self.index = len(target_vehicles[direction][lane])
            target_vehicles[direction][lane].append(self)
            target_all.append(self)
            self.spawned = True

    def lane_queue(self):
        target_vehicles = self.sim.vehicles if self.sim else vehicles
        return [
            v for v in target_vehicles[self.spawn_direction][self.spawn_lane]
            if not v.crossed and not v.turned
        ]

    def spawn_area_blocked(self):
        spawn_rect = self.get_rect().inflate(spawnClearance * 2, spawnClearance * 2)
        for v in self.lane_queue():
            if spawn_rect.colliderect(v.get_rect()):
                return True
        return False

    def queue_backed_up_to_spawn(self):
        queue = self.lane_queue()
        if len(queue) < queueBackupMinimum:
            return False

        direction = self.spawn_direction
        lane = self.spawn_lane
        if direction == 'right':
            back_vehicle = min(queue, key=lambda v: v.x)
            return back_vehicle.x <= x[direction][lane] + spawnBackupDistance
        if direction == 'down':
            back_vehicle = min(queue, key=lambda v: v.y)
            return back_vehicle.y <= y[direction][lane] + spawnBackupDistance
        if direction == 'left':
            back_vehicle = max(queue, key=lambda v: v.x + v.image.get_rect().width)
            return back_vehicle.x + back_vehicle.image.get_rect().width >= x[direction][lane] - spawnBackupDistance
        if direction == 'up':
            back_vehicle = max(queue, key=lambda v: v.y + v.image.get_rect().height)
            return back_vehicle.y + back_vehicle.image.get_rect().height >= y[direction][lane] - spawnBackupDistance
        return False

    def place_behind_queue(self):
        queue = self.lane_queue()
        if not queue:
            return

        direction = self.spawn_direction
        self_width = self.image.get_rect().width
        self_height = self.image.get_rect().height

        if direction == 'right':
            back_vehicle = min(queue, key=lambda v: v.x)
            self.x = back_vehicle.x - self_width - gap
        elif direction == 'down':
            back_vehicle = min(queue, key=lambda v: v.y)
            self.y = back_vehicle.y - self_height - gap
        elif direction == 'left':
            back_vehicle = max(queue, key=lambda v: v.x + v.image.get_rect().width)
            self.x = back_vehicle.x + back_vehicle.image.get_rect().width + gap
        elif direction == 'up':
            back_vehicle = max(queue, key=lambda v: v.y + v.image.get_rect().height)
            self.y = back_vehicle.y + back_vehicle.image.get_rect().height + gap

    def get_rect(self):
        return pygame.Rect(self.x, self.y, self.image.get_rect().width, self.image.get_rect().height)

    def turn_gap_to_ahead(self):
        """For vehicles mid-turn: find the nearest same-lane, same-direction
        vehicle that is also turning (or has completed its turn) and return
        the pixel distance between bounding-box centres. Returns a large
        number if nobody is ahead on the same arc."""
        my_rect = self.get_rect()
        my_cx = my_rect.centerx
        my_cy = my_rect.centery
        best_dist = 9999.0
        target_all = self.sim.all_vehicles if self.sim else all_vehicles
        for other in target_all:
            if other is self:
                continue
            # Must be from the same original direction and lane
            if other.spawn_direction != self.spawn_direction:
                continue
            if other.spawn_lane != self.spawn_lane:
                continue
            # Must be turning or already turned (i.e. ahead on the arc)
            if other.rotateAngle == 0 and not other.turned:
                continue
            # Must be further along the arc than us
            if not other.turned and other.turn_angle <= self.turn_angle:
                continue
            o_rect = other.get_rect()
            dx = o_rect.centerx - my_cx
            dy = o_rect.centery - my_cy
            dist = math.sqrt(dx * dx + dy * dy)
            if dist < best_dist:
                best_dist = dist
        return best_dist

    def lane_aligned_position(self, direction=None, lane=None):
        direction = direction if direction is not None else self.direction
        lane = lane if lane is not None else self.spawn_lane
        rect = self.image.get_rect()

        if direction == 'right':
            return x['right'][lane], laneCenterY['right'][lane] - rect.height / 2
        if direction == 'left':
            return x['left'][lane], laneCenterY['left'][lane] - rect.height / 2
        if direction == 'down':
            return laneCenterX['down'][lane] - rect.width / 2, y['down'][lane]
        if direction == 'up':
            return laneCenterX['up'][lane] - rect.width / 2, y['up'][lane]
        return self.x, self.y

    def set_vehicle_direction(self, new_direction):
        center = self.get_rect().center
        self.direction = new_direction
        cache_key = (new_direction, self.vehicleClass)
        if cache_key not in vehicle_image_cache:
            path = asset_path("images", new_direction, self.vehicleClass + ".png")
            vehicle_image_cache[cache_key] = pygame.image.load(path).convert_alpha()
        self.original_image = vehicle_image_cache[cache_key]
        self.image = self.original_image
        self.x = center[0] - self.image.get_rect().width / 2
        self.y = center[1] - self.image.get_rect().height / 2

    def turn_render_angle(self):
        return -self.rotateAngle if self.turn_direction == 'right' else self.rotateAngle



    def complete_turn(self):
        exit_direction = turnExitDirection[self.spawn_direction]
        rect_before = self.image.get_rect()
        center_x = self.x + rect_before.width / 2
        center_y = self.y + rect_before.height / 2
        
        self.turned = 1
        self.spawn_lane = 1
        self.set_vehicle_direction(exit_direction)
        
        # Center the new sprite exactly on the same pivot point to prevent visual jerking
        rect_after = self.image.get_rect()
        self.x = center_x - rect_after.width / 2
        self.y = center_y - rect_after.height / 2
        self.rotateAngle = 0

    def mark_waiting(self):
        self.waiting_time += 1 / FPS
        self.current_speed = 0.0

    def gap_to_vehicle_ahead(self):
        """Return (distance_gap, vehicle_ahead) to the nearest same-lane vehicle ahead.
        Distance is edge-to-edge in pixels. Returns (large_value, None) if no vehicle ahead.
        Only considers vehicles that share the same direction of travel — turned vehicles
        that have changed direction are NOT counted as blockers in the original lane."""
        best_gap = 9999.0
        best_vehicle = None
        rect = self.get_rect()

        with simulation_lock:
            target_all = self.sim.all_vehicles if self.sim else all_vehicles
            snapshot = list(target_all)
        for other in snapshot:
            if other is self:
                continue
            # Must be travelling in the exact same direction right now
            if other.direction != self.direction:
                continue
            # Must be in the same spawn lane (use spawn_lane for both,
            # because after a complete turn spawn_lane is updated to 1)
            if other.spawn_lane != self.spawn_lane:
                continue
            o_rect = other.get_rect()
            # Compute edge-to-edge gap in the direction of travel
            if self.direction == 'right':
                if o_rect.left > rect.left:        # other is ahead
                    gap_val = o_rect.left - rect.right
                    if gap_val < best_gap:
                        best_gap = gap_val
                        best_vehicle = other
            elif self.direction == 'down':
                if o_rect.top > rect.top:          # other is ahead
                    gap_val = o_rect.top - rect.bottom
                    if gap_val < best_gap:
                        best_gap = gap_val
                        best_vehicle = other
            elif self.direction == 'left':
                if o_rect.right < rect.right:      # other is ahead (decreasing x)
                    gap_val = rect.left - o_rect.right
                    if gap_val < best_gap:
                        best_gap = gap_val
                        best_vehicle = other
            elif self.direction == 'up':
                if o_rect.bottom < rect.bottom:    # other is ahead (decreasing y)
                    gap_val = rect.top - o_rect.bottom
                    if gap_val < best_gap:
                        best_gap = gap_val
                        best_vehicle = other
        return best_gap, best_vehicle

    def will_collide(self):
        """True only when vehicles are about to physically overlap (gap < 2px).
        Speed-following in move() handles gradual deceleration well before this point.
        Using a tiny threshold avoids false-positive freezes from float drift."""
        gap_val, _ = self.gap_to_vehicle_ahead()
        return gap_val < 2.0


    def render(self, screen):
        if useControlCenterVehicleStyle:
            self.render_control_vehicle(screen)
            return

        if self.rotateAngle != 0:
            angle = int(self.turn_render_angle())
            cache_key = (self.vehicleClass, self.direction, angle)
            if cache_key not in rotated_image_cache:
                rotated_image_cache[cache_key] = pygame.transform.rotate(self.original_image, angle)
            rotated = rotated_image_cache[cache_key]
            new_rect = rotated.get_rect(center=self.original_image.get_rect(topleft=(self.x, self.y)).center)
            self.render_vehicle_image(screen, rotated, new_rect.topleft)
        else:
            self.render_vehicle_image(screen, self.image, (self.x, self.y))

    def render_vehicle_image(self, screen, image, position):
        shadow = image.copy()
        shadow.fill((0, 0, 0, 92), special_flags=pygame.BLEND_RGBA_MULT)
        screen.blit(shadow, (position[0] + 3, position[1] + 5))
        screen.blit(image, position)

    def render_control_vehicle(self, screen):
        rect = self.image.get_rect()
        body = vehicleTelemetryColors.get(self.vehicleClass, (226, 232, 240))
        is_horizontal = rect.width >= rect.height
        scale = 1.08
        if self.vehicleClass in ('bus_white', 'bus_green', 'truck'):
            scale = 0.96
        elif self.vehicleClass in ('bike_blue', 'bike_red'):
            scale = 1.12

        draw_w = max(8, int(rect.width * scale))
        draw_h = max(8, int(rect.height * scale))
        pad = 10
        surf = pygame.Surface((draw_w + pad * 2, draw_h + pad * 2), pygame.SRCALPHA)
        body_rect = pygame.Rect(pad, pad, draw_w, draw_h)
        radius = max(4, min(draw_w, draw_h) // 4)

        shadow_rect = body_rect.move(4, 6).inflate(10, 7)
        pygame.draw.ellipse(surf, (0, 0, 0, 38), shadow_rect.inflate(10, 8))
        pygame.draw.ellipse(surf, (0, 0, 0, 78), shadow_rect)
        pygame.draw.rect(surf, (0, 0, 0, 72), body_rect.move(2, 3), border_radius=radius)

        if self.vehicleClass in ('bike_blue', 'bike_red'):
            wheel_color = (5, 10, 16)
            if self.vehicleClass == 'bike_blue':
                frame_color = (30, 144, 255)
            elif self.vehicleClass == 'bike_red':
                frame_color = (220, 20, 60)
            else:
                frame_color = (248, 250, 252)
            if is_horizontal:
                pygame.draw.circle(surf, wheel_color, (body_rect.left + 5, body_rect.centery), 5)
                pygame.draw.circle(surf, wheel_color, (body_rect.right - 5, body_rect.centery), 5)
                pygame.draw.line(surf, body, (body_rect.left + 7, body_rect.centery), (body_rect.centerx, body_rect.top + 3), 3)
                pygame.draw.line(surf, body, (body_rect.centerx, body_rect.top + 3), (body_rect.right - 7, body_rect.centery), 3)
                pygame.draw.circle(surf, frame_color, (body_rect.centerx, body_rect.centery - 1), 4)
            else:
                pygame.draw.circle(surf, wheel_color, (body_rect.centerx, body_rect.top + 5), 5)
                pygame.draw.circle(surf, wheel_color, (body_rect.centerx, body_rect.bottom - 5), 5)
                pygame.draw.line(surf, body, (body_rect.centerx, body_rect.top + 7), (body_rect.left + 3, body_rect.centery), 3)
                pygame.draw.line(surf, body, (body_rect.left + 3, body_rect.centery), (body_rect.centerx, body_rect.bottom - 7), 3)
                pygame.draw.circle(surf, frame_color, (body_rect.centerx + 1, body_rect.centery), 4)
        else:
            darker = tuple(max(0, int(c * 0.62)) for c in body)
            highlight = tuple(min(255, int(c + (255 - c) * 0.42)) for c in body)
            glass = (180, 225, 245, 190)
            tire = (6, 10, 18)
            trim = (4, 9, 14)

            pygame.draw.rect(surf, darker, body_rect, border_radius=radius)
            upper_rect = pygame.Rect(body_rect.x + 1, body_rect.y + 1, body_rect.w - 4, max(4, body_rect.h - 5))
            pygame.draw.rect(surf, body, upper_rect, border_radius=radius)

            if is_horizontal:
                pygame.draw.rect(surf, tire, (body_rect.left + 7, body_rect.top - 1, 8, 4), border_radius=2)
                pygame.draw.rect(surf, tire, (body_rect.left + 7, body_rect.bottom - 3, 8, 4), border_radius=2)
                pygame.draw.rect(surf, tire, (body_rect.right - 15, body_rect.top - 1, 8, 4), border_radius=2)
                pygame.draw.rect(surf, tire, (body_rect.right - 15, body_rect.bottom - 3, 8, 4), border_radius=2)

                if self.vehicleClass in ('bus_white', 'bus_green', 'truck'):
                    window_count = 5 if self.vehicleClass in ('bus_white', 'bus_green') else 3
                    for i in range(window_count):
                        wx = body_rect.left + 8 + i * max(8, (body_rect.w - 20) // max(1, window_count))
                        pygame.draw.rect(surf, glass, (wx, body_rect.top + 4, 5, body_rect.h - 8), border_radius=2)
                    pygame.draw.rect(surf, (6, 182, 212), (body_rect.left + 4, body_rect.bottom - 6, body_rect.w - 8, 2), border_radius=1)
                else:
                    cabin = pygame.Rect(body_rect.centerx - body_rect.w // 6, body_rect.top + 4, body_rect.w // 3, body_rect.h - 8)
                    pygame.draw.rect(surf, glass, cabin, border_radius=3)
                    pygame.draw.line(surf, (245, 249, 252, 120), (cabin.left + 2, cabin.top + 2), (cabin.right - 2, cabin.top + 2), 1)

                if self.direction == 'left':
                    pygame.draw.rect(surf, (255, 237, 169), (body_rect.left + 1, body_rect.top + 5, 3, 4), border_radius=1)
                    pygame.draw.rect(surf, (255, 237, 169), (body_rect.left + 1, body_rect.bottom - 9, 3, 4), border_radius=1)
                    pygame.draw.rect(surf, (239, 68, 68), (body_rect.right - 4, body_rect.top + 5, 3, 4), border_radius=1)
                    pygame.draw.rect(surf, (239, 68, 68), (body_rect.right - 4, body_rect.bottom - 9, 3, 4), border_radius=1)
                else:
                    pygame.draw.rect(surf, (255, 237, 169), (body_rect.right - 4, body_rect.top + 5, 3, 4), border_radius=1)
                    pygame.draw.rect(surf, (255, 237, 169), (body_rect.right - 4, body_rect.bottom - 9, 3, 4), border_radius=1)
                    pygame.draw.rect(surf, (239, 68, 68), (body_rect.left + 1, body_rect.top + 5, 3, 4), border_radius=1)
                    pygame.draw.rect(surf, (239, 68, 68), (body_rect.left + 1, body_rect.bottom - 9, 3, 4), border_radius=1)

                pygame.draw.line(surf, highlight, (body_rect.left + 6, body_rect.top + 3), (body_rect.right - 8, body_rect.top + 3), 1)
                pygame.draw.line(surf, trim, (body_rect.left + 5, body_rect.bottom - 4), (body_rect.right - 5, body_rect.bottom - 4), 1)
            else:
                pygame.draw.rect(surf, tire, (body_rect.left - 1, body_rect.top + 7, 4, 8), border_radius=2)
                pygame.draw.rect(surf, tire, (body_rect.right - 3, body_rect.top + 7, 4, 8), border_radius=2)
                pygame.draw.rect(surf, tire, (body_rect.left - 1, body_rect.bottom - 15, 4, 8), border_radius=2)
                pygame.draw.rect(surf, tire, (body_rect.right - 3, body_rect.bottom - 15, 4, 8), border_radius=2)

                if self.vehicleClass in ('bus_white', 'bus_green', 'truck'):
                    window_count = 5 if self.vehicleClass in ('bus_white', 'bus_green') else 3
                    for i in range(window_count):
                        wy = body_rect.top + 8 + i * max(8, (body_rect.h - 20) // max(1, window_count))
                        pygame.draw.rect(surf, glass, (body_rect.left + 4, wy, body_rect.w - 8, 5), border_radius=2)
                    pygame.draw.rect(surf, (6, 182, 212), (body_rect.right - 6, body_rect.top + 4, 2, body_rect.h - 8), border_radius=1)
                else:
                    cabin = pygame.Rect(body_rect.left + 4, body_rect.centery - body_rect.h // 6, body_rect.w - 8, body_rect.h // 3)
                    pygame.draw.rect(surf, glass, cabin, border_radius=3)
                    pygame.draw.line(surf, (245, 249, 252, 120), (cabin.left + 2, cabin.top + 2), (cabin.right - 2, cabin.top + 2), 1)

                if self.direction == 'up':
                    pygame.draw.rect(surf, (255, 237, 169), (body_rect.left + 5, body_rect.top + 1, 4, 3), border_radius=1)
                    pygame.draw.rect(surf, (255, 237, 169), (body_rect.right - 9, body_rect.top + 1, 4, 3), border_radius=1)
                    pygame.draw.rect(surf, (239, 68, 68), (body_rect.left + 5, body_rect.bottom - 4, 4, 3), border_radius=1)
                    pygame.draw.rect(surf, (239, 68, 68), (body_rect.right - 9, body_rect.bottom - 4, 4, 3), border_radius=1)
                else:
                    pygame.draw.rect(surf, (255, 237, 169), (body_rect.left + 5, body_rect.bottom - 4, 4, 3), border_radius=1)
                    pygame.draw.rect(surf, (255, 237, 169), (body_rect.right - 9, body_rect.bottom - 4, 4, 3), border_radius=1)
                    pygame.draw.rect(surf, (239, 68, 68), (body_rect.left + 5, body_rect.top + 1, 4, 3), border_radius=1)
                    pygame.draw.rect(surf, (239, 68, 68), (body_rect.right - 9, body_rect.top + 1, 4, 3), border_radius=1)

                pygame.draw.line(surf, highlight, (body_rect.left + 3, body_rect.top + 6), (body_rect.left + 3, body_rect.bottom - 8), 1)
                pygame.draw.line(surf, trim, (body_rect.right - 4, body_rect.top + 5), (body_rect.right - 4, body_rect.bottom - 5), 1)

        vehicle_center = self.get_rect().center
        if self.rotateAngle != 0:
            rotated = pygame.transform.rotate(surf, self.turn_render_angle())
            new_rect = rotated.get_rect(center=vehicle_center)
            screen.blit(rotated, new_rect.topleft)
        else:
            new_rect = surf.get_rect(center=vehicle_center)
            screen.blit(surf, new_rect.topleft)

    def move(self):
        # Remove off-screen or out-of-bounds vehicles
        if self.x > 1500 or self.x < -100 or self.y > 900 or self.y < -100:
            with simulation_lock:
                target_all = self.sim.all_vehicles if self.sim else all_vehicles
                target_vehicles = self.sim.vehicles if self.sim else vehicles
                if self in target_all:
                    target_all.remove(self)
                if self in target_vehicles[self.spawn_direction][self.spawn_lane]:
                    target_vehicles[self.spawn_direction][self.spawn_lane].remove(self)
            return

        # Speed-following: smoothly match speed of vehicle ahead to avoid stutter.
        # Uses a wide braking zone with quadratic easing so cars behind buses/trucks
        # decelerate gradually instead of stuttering (stuck-go-stuck-go).
        MIN_CRAWL = 0.4  # px/frame floor — keep vehicles visually moving
        base_spd = self.speed * 1.25 if self.crossed else self.speed
        gap_val, ahead = self.gap_to_vehicle_ahead()
        safe_gap = gap          # minimum safe following distance (pixels)
        speed_match_zone = safe_gap + 60  # wider braking zone (was 32)
        if ahead is not None and gap_val < speed_match_zone:
            if gap_val < safe_gap:
                # Scale down ahead_spd proportionally to restore safe gap
                gap_ratio = max(0.1, gap_val / max(1.0, safe_gap))
                ahead_spd = getattr(ahead, 'current_speed', ahead.speed) * gap_ratio
                target_spd = ahead_spd
            else:
                ratio = max(0.0, (gap_val - safe_gap) / max(1, speed_match_zone - safe_gap))
                ratio = ratio * ratio  # quadratic — smooth deceleration
                ahead_spd = getattr(ahead, 'current_speed', ahead.speed)
                target_spd = ahead_spd + ratio * (base_spd - ahead_spd)
            spd = max(MIN_CRAWL, min(base_spd, target_spd))
        else:
            spd = base_spd

        self.current_speed = spd

        # --- TURNING ARC ---
        if self.will_turn and self.crossed and self.rotateAngle > 0 and not self.turned:
            # Check same-lane turn spacing — don't advance if too close to vehicle ahead on arc
            turn_gap = self.turn_gap_to_ahead()
            min_turn_gap = 35.0  # minimum center-to-center pixel distance during turns
            if turn_gap < min_turn_gap:
                self.mark_waiting()
                return

            # Increment the circular turn angle using the physical vehicle speed
            # Radius R = 50.0 pixels
            da = spd / 50.0
            self.turn_angle = min(self.turn_angle + da, math.pi / 2)
            self.rotateAngle = self.turn_angle * 180.0 / math.pi
            
            sd = self.spawn_direction
            rect = self.image.get_rect()
            
            if sd == 'right':
                cx, cy = 676.0, 424.0
                x_c = cx + 50.0 * math.sin(self.turn_angle)
                y_c = cy - 50.0 * math.cos(self.turn_angle)
            elif sd == 'down':
                cx, cy = 676.0, 395.0
                x_c = cx + 50.0 * math.cos(self.turn_angle)
                y_c = cy + 50.0 * math.sin(self.turn_angle)
            elif sd == 'left':
                cx, cy = 670.0, 365.0
                x_c = cx - 50.0 * math.sin(self.turn_angle)
                y_c = cy + 50.0 * math.cos(self.turn_angle)
            elif sd == 'up':
                cx, cy = 717.0, 424.0
                x_c = cx - 50.0 * math.cos(self.turn_angle)
                y_c = cy - 50.0 * math.sin(self.turn_angle)
                
            self.x = x_c - rect.width / 2
            self.y = y_c - rect.height / 2

            # Turn complete: snap to exact lane of new road and set new direction
            if self.turn_angle >= math.pi / 2:
                self.complete_turn()
            return

        # --- STRAIGHT MOVEMENT ---
        # Signal logic already prevents vehicles from reaching stopLine during red/yellow.
        # No is_intersection_clear() check needed; signals handle cross-traffic conflict.
        w = self.image.get_rect().width
        h = self.image.get_rect().height

        sim_g = self.sim.currentGreen if self.sim else currentGreen
        sim_y = self.sim.currentYellow if self.sim else currentYellow
        target_vehicles = self.sim.vehicles if self.sim else vehicles

        if self.direction == 'right':
            # Smoothly transition Y-coordinate during lane merges
            target_y = laneCenterY['right'][self.spawn_lane] - h / 2
            if self.y < target_y: self.y = min(target_y, self.y + 1.5)
            elif self.y > target_y: self.y = max(target_y, self.y - 1.5)



            if not self.crossed and not (sim_g == 0 and sim_y == 0):
                stop_here = defaultStop['right']
                for v in target_vehicles['right'][self.spawn_lane]:
                    if v is not self and not v.crossed and v.x > self.x + w:
                        stop_here = min(stop_here, v.x - gap)
                if self.x + w >= stop_here:
                    self.mark_waiting()
                    return

            # Mark crossed when vehicle passes stop line
            if not self.crossed and self.x + w > stopLines['right']:
                self.crossed = 1; target_vehicles['right']['crossed'] += 1
                record_vehicle_crossing(self)
            # Trigger arc turn at exact circular entrance
            if self.will_turn and self.crossed and not self.turned and self.rotateAngle == 0 and (self.x + w / 2) > 676.0:
                overshoot = (self.x + w / 2) - 676.0
                self.turn_angle = math.asin(min(1.0, overshoot / 50.0))
                self.rotateAngle = self.turn_angle * 180.0 / math.pi
                return
            # Move forward — will_collide() guards against overlap
            if not self.will_collide():
                self.x += spd
            else:
                self.mark_waiting()

        elif self.direction == 'down':
            # Smoothly transition X-coordinate during lane merges / offsets
            target_x = laneCenterX['down'][self.spawn_lane] - w / 2
            if self.x < target_x: self.x = min(target_x, self.x + 1.5)
            elif self.x > target_x: self.x = max(target_x, self.x - 1.5)

            if not self.crossed and not (sim_g == 1 and sim_y == 0):
                stop_here = defaultStop['down']
                for v in target_vehicles['down'][self.spawn_lane]:
                    if v is not self and not v.crossed and v.y > self.y + h:
                        stop_here = min(stop_here, v.y - gap)
                if self.y + h >= stop_here:
                    self.mark_waiting()
                    return

            if not self.crossed and self.y + h > stopLines['down']:
                self.crossed = 1; target_vehicles['down']['crossed'] += 1
                record_vehicle_crossing(self)
            if self.will_turn and self.crossed and not self.turned and self.rotateAngle == 0 and (self.y + h / 2) > 395.0:
                overshoot = (self.y + h / 2) - 395.0
                self.turn_angle = math.asin(min(1.0, overshoot / 50.0))
                self.rotateAngle = self.turn_angle * 180.0 / math.pi
                return
            if not self.will_collide():
                self.y += spd
            else:
                self.mark_waiting()

        elif self.direction == 'left':
            # Smoothly transition Y-coordinate during lane merges
            target_y = laneCenterY['left'][self.spawn_lane] - h / 2
            if self.y < target_y: self.y = min(target_y, self.y + 1.5)
            elif self.y > target_y: self.y = max(target_y, self.y - 1.5)



            if not self.crossed and not (sim_g == 2 and sim_y == 0):
                stop_here = defaultStop['left']
                for v in target_vehicles['left'][self.spawn_lane]:
                    if v is not self and not v.crossed and v.x + v.image.get_rect().width < self.x:
                        stop_here = max(stop_here, v.x + v.image.get_rect().width + gap)
                if self.x <= stop_here:
                    self.mark_waiting()
                    return

            if not self.crossed and self.x < stopLines['left']:
                self.crossed = 1; target_vehicles['left']['crossed'] += 1
                record_vehicle_crossing(self)
            if self.will_turn and self.crossed and not self.turned and self.rotateAngle == 0 and (self.x + w / 2) < 670.0:
                overshoot = 670.0 - (self.x + w / 2)
                self.turn_angle = math.asin(min(1.0, overshoot / 50.0))
                self.rotateAngle = self.turn_angle * 180.0 / math.pi
                return
            if not self.will_collide():
                self.x -= spd
            else:
                self.mark_waiting()

        elif self.direction == 'up':
            # Smoothly transition X-coordinate during lane merges / offsets
            target_x = laneCenterX['up'][self.spawn_lane] - w / 2
            if self.x < target_x: self.x = min(target_x, self.x + 1.5)
            elif self.x > target_x: self.x = max(target_x, self.x - 1.5)

            if not self.crossed and not (sim_g == 3 and sim_y == 0):
                stop_here = defaultStop['up']
                for v in target_vehicles['up'][self.spawn_lane]:
                    if v is not self and not v.crossed and v.y + v.image.get_rect().height < self.y:
                        stop_here = max(stop_here, v.y + v.image.get_rect().height + gap)
                if self.y <= stop_here:
                    self.mark_waiting()
                    return

            if not self.crossed and self.y < stopLines['up']:
                self.crossed = 1; target_vehicles['up']['crossed'] += 1
                record_vehicle_crossing(self)
            if self.will_turn and self.crossed and not self.turned and self.rotateAngle == 0 and (self.y + h / 2) < 424.0:
                overshoot = 424.0 - (self.y + h / 2)
                self.turn_angle = math.asin(min(1.0, overshoot / 50.0))
                self.rotateAngle = self.turn_angle * 180.0 / math.pi
                return
            if not self.will_collide():
                self.y -= spd
            else:
                self.mark_waiting()


def seed_initial_training_data():
    global last_training_sample_count
    
    saved_models = {
        'neural_net': model_path('neural_net.pkl'),
        'regression': model_path('regression.pkl'),
        'clustering': model_path('clustering.pkl'),
        'q_learning': model_path('q_learning.pkl')
    }
    
    # 1. Generate synthetic baseline data for online training history
    rng = np.random.default_rng(42)
    # Generate structured traffic density partitions for K-Means calibration
    # Light traffic: low volume and low wait times (20 samples)
    for _ in range(20):
        cars = int(rng.integers(1, 5))
        bikes = int(rng.integers(0, 3))
        buses = 0
        trucks = 0
        max_lane = int(rng.integers(1, 4))
        avg_wait = float(rng.uniform(1.0, 5.0))
        feat = np.array([cars, bikes, buses, trucks, max_lane, avg_wait])
        label = float(np.clip(max_lane * 2.0 + rng.normal(0, 1.0), defaultMinimum, defaultMaximum))
        outcome_records.append({'features': feat, 'label': label})
    
    # Medium traffic: moderate volume and moderate wait times (20 samples)
    for _ in range(20):
        cars = int(rng.integers(5, 13))
        bikes = int(rng.integers(1, 5))
        buses = int(rng.integers(0, 3))
        trucks = int(rng.integers(0, 3))
        max_lane = int(rng.integers(4, 9))
        avg_wait = float(rng.uniform(6.0, 15.0))
        feat = np.array([cars, bikes, buses, trucks, max_lane, avg_wait])
        label = float(np.clip(max_lane * 2.0 + rng.normal(0, 2.0), defaultMinimum, defaultMaximum))
        outcome_records.append({'features': feat, 'label': label})
        
    # Heavy traffic: high volume and longer wait times (20 samples)
    for _ in range(20):
        cars = int(rng.integers(13, 26))
        bikes = int(rng.integers(2, 9))
        buses = int(rng.integers(1, 5))
        trucks = int(rng.integers(1, 5))
        max_lane = int(rng.integers(9, 19))
        avg_wait = float(rng.uniform(16.0, 40.0))
        feat = np.array([cars, bikes, buses, trucks, max_lane, avg_wait])
        label = float(np.clip(max_lane * 2.0 + rng.normal(0, 3.0), defaultMinimum, defaultMaximum))
        outcome_records.append({'features': feat, 'label': label})
    
    last_training_sample_count = len(outcome_records)

    if all(os.path.exists(path) for path in saved_models.values()):
        # Try loading supervised models. Since reward function has changed, we reset Q-learning agent.
        if (neural_network_model.load_model(saved_models['neural_net']) and
            regression_model.load_model(saved_models['regression']) and
            clustering_model.load_model(saved_models['clustering'])):
            print("[Startup] Supervised models loaded from disk. Resetting Q-learning agent for new reward function.")
            q_learning_agent.q_table.clear()
            q_learning_agent.epsilon = 0.3
            return

    print("[Startup] Pre-training models with synthetic data...")
    X = np.array([r['features'] for r in outcome_records])
    y_arr = np.array([r['label'] for r in outcome_records])
    regression_model.fit(X, y_arr)
    clustering_model.fit(X)
    
    # Cap MLP iterations during pre-training to 50 for instantaneous fit (< 50ms)
    orig_max_iter = neural_network_model.model.max_iter
    neural_network_model.model.max_iter = 50
    neural_network_model.fit(X, y_arr)
    neural_network_model.model.max_iter = orig_max_iter
    
    q_learning_agent.q_table.clear()
    q_learning_agent.epsilon = 0.3
    print("[Startup] Neural Network and ML models pre-trained successfully. Baseline outcome data initialized.\n")


def extract_traffic_features(direction, sim=None):
    counts = {'car': 0, 'bus': 0, 'truck': 0, 'bike': 0}
    lane_counts = [0, 0, 0]
    target_vehicles = sim.vehicles if sim else vehicles
    
    wait_times = []
    for lane in range(3):
        for v in target_vehicles[direction][lane]:
            if v.crossed == 0:
                # Group all car colors under 'car' for ML feature vector compatibility
                v_class = v.vehicleClass
                if v_class in ['car', 'orange_car', 'black_car', 'silver_car', 'blue_car']:
                    counts['car'] += 1
                elif v_class in ['bus_white', 'bus_green']:
                    counts['bus'] += 1
                elif v_class in ['bike_blue', 'bike_red']:
                    counts['bike'] += 1
                elif v_class in counts:
                    counts[v_class] += 1
                lane_counts[lane] += 1
                wait_times.append(v.waiting_time)
    
    max_lane = max(lane_counts)
    avg_wait = sum(wait_times) / max(1, len(wait_times))
    
    # Use max_lane (bottleneck) instead of total; all lanes run simultaneously.
    features = np.array([counts['car'], counts['bike'], counts['bus'], counts['truck'], max_lane, avg_wait])
    return features, max_lane


def predict_green_time_ml(direction_index, main_obj=None, sim=None):
    """Predict optimal green time using ML models.
    Uses clustering to adjust context and tracks data for Q-learning rewards with 7 action adjustments
    and a 3-element discretized state (base_green, cluster, direction)."""
    global phase_crossed_start, phase_q_state, phase_q_action, last_prediction, last_all_predictions
    global w_mlr, w_nn
    
    direction = directionNumbers[direction_index]
    features, max_lane = extract_traffic_features(direction, sim)
    
    # Calculate base green times for all models
    X = features.reshape(1, -1)
    try:
        reg_raw = regression_model.predict(X)[0]
    except Exception:
        reg_raw = defaultGreen
    try:
        nn_raw = neural_network_model.predict(X)[0]
    except Exception:
        nn_raw = defaultGreen
        
    reg_base = int(np.clip(reg_raw, defaultMinimum, defaultMaximum))
    nn_base = int(np.clip(nn_raw, defaultMinimum, defaultMaximum))
    
    # Calculate adaptive weights
    if len(mlr_error_history) < 20 or len(nn_error_history) < 20:
        w_mlr, w_nn = 0.5, 0.5
    else:
        avg_mlr = sum(mlr_error_history) / len(mlr_error_history)
        avg_nn = sum(nn_error_history) / len(nn_error_history)
        w_mlr = (1.0 / max(avg_mlr, 0.1)) / (1.0 / max(avg_mlr, 0.1) + 1.0 / max(avg_nn, 0.1))
        w_nn = 1.0 - w_mlr
        
    hybrid_raw = w_mlr * reg_raw + w_nn * nn_raw
    hybrid_base = int(np.clip(hybrid_raw, defaultMinimum, defaultMaximum))
    
    # Cluster assignment
    cluster = 0
    if clustering_model.is_fitted:
        try:
            ml_cluster = int(clustering_model.predict(X)[0])
            cluster = max(0, min(ml_cluster, 2))
        except Exception:
            if max_lane < 4: cluster = 0
            elif max_lane < 10: cluster = 1
            else: cluster = 2
    else:
        if max_lane < 4: cluster = 0
        elif max_lane < 10: cluster = 1
        else: cluster = 2
        
    # Get Q-learning actions and adjustments for state representation
    state_hybrid = (hybrid_base, cluster, direction_index)
    
    def select_action_for_state(state_t):
        state_tuple = q_learning_agent._state_to_tuple(state_t)
        if np.random.random() >= q_learning_agent.epsilon:
            return np.argmax(q_learning_agent.q_table[state_tuple])
        else:
            return np.random.randint(7)
            
    # Always use the Hybrid Ensemble as the base for Q-Learning adjustment
    q_action_idx = select_action_for_state(state_hybrid)
    # RL trust boundary constraint: limit adjustment to ±30% of base green (min ±2s)
    max_adj = max(2, int(hybrid_base * 0.3))
    selected_adj = int(np.clip(q_learning_agent.actions[q_action_idx], -max_adj, max_adj))
    final_time = int(np.clip(hybrid_base + selected_adj, defaultMinimum, defaultMaximum))
        
    # Save predictions
    all_preds = {
        'regression_raw': reg_raw,
        'neural_network_raw': nn_raw,
        'hybrid_raw': hybrid_raw,
        'regression': reg_base,
        'neural_network': nn_base,
        'hybrid': final_time,
        'scale_factor': 1.0,
        'cluster': {0: 'light', 1: 'medium', 2: 'heavy'}.get(cluster, 'light')
    }
    
    if sim is None:
        # Save Q-learning state and action index for off-policy update at end of phase
        phase_q_state = state_hybrid
        phase_q_action = q_action_idx
        
        last_all_predictions = all_preds
        if main_obj:
            main_obj.last_all_predictions = all_preds
            
        cluster_name = {0: 'light', 1: 'medium', 2: 'heavy'}.get(cluster, 'light').upper()
        print(
            f"ML Green Time for {direction}: {final_time}s\n"
            f"  Layer 1 (Ensemble): MLR={int(reg_raw)}s, NN={int(nn_raw)}s -> Hybrid Base={hybrid_base}s\n"
            f"  Layer 2 (Cluster): {cluster_name} (Max Lane Queue: {max_lane})\n"
            f"  Layer 3 (RL Refinement): state=(base={hybrid_base}s, cluster={cluster}, dir={direction_index}) -> adj={selected_adj:+}s"
        )
        last_prediction = {
            'direction': direction,
            'green_time': final_time,
            'cluster': {0: 'light', 1: 'medium', 2: 'heavy'}.get(cluster, 'light'),
            'vehicles': max_lane,
            'model': 'Hierarchical Ensemble',
            'priority': 'Normal',
            'adjustment': selected_adj
        }
        # Track phase start for outcome measurement
        phase_crossed_start = vehicles[direction]['crossed']
        with simulation_lock:
            outcome_records.append({
                'features': features,
                'label': None,
                'reg_pred': reg_base,
                'nn_pred': nn_base,
                'active_model': 'hybrid'
            })
    else:
        # Comparison AI sim: save Q-learning state on the sim object for phase-end reward update
        sim.phase_q_state = state_hybrid
        sim.phase_q_action = q_action_idx
        # Log prediction like main mode so we can see what's being predicted
        cluster_name = {0: 'light', 1: 'medium', 2: 'heavy'}.get(cluster, 'light').upper()
        print(
            f"[Comparison AI] Green Time for {direction}: {final_time}s "
            f"(MLR={int(reg_raw)}s, NN={int(nn_raw)}s, Hybrid={hybrid_base}s, "
            f"Cluster={cluster_name}, RL adj={selected_adj:+}s)"
        )
        # Record outcome data so online training benefits from comparison runs too
        with simulation_lock:
            outcome_records.append({
                'features': features,
                'label': None,
                'reg_pred': reg_base,
                'nn_pred': nn_base,
                'active_model': 'hybrid'
            })
            
    return final_time


def train_models_online():
    """Background thread: re-train models periodically using actual outcome data
    instead of circular self-predictions."""
    global last_training_sample_count
    while simulationRunning:
        time.sleep(5)
        
        # Snapshot lists atomically under simulation_lock to avoid race with main thread
        with simulation_lock:
            completed = [r for r in outcome_records if r['label'] is not None]
            if len(completed) >= 10:
                if len(completed) - last_training_sample_count < 1:
                    continue
                print(f"[Background] Re-training models on {len(completed)} outcome samples...")
                X = np.array([r['features'] for r in completed[-100:]])
                y_arr = np.array([r['label'] for r in completed[-100:]])
                last_training_sample_count = len(completed)
            else:
                continue

        # Fit models outside the lock to keep the Pygame main render loop thread running smoothly!
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Stochastic Optimizer: Maximum iterations.*")
                regression_model.fit(X, y_arr)
                neural_network_model.fit(X, y_arr)
                clustering_model.fit(X)
        except Exception as e:
            print(f"[Background] Training error: {e}")


def initialize_signals():
    # Signal 1 starts GREEN
    signals.clear()
    ts1 = TrafficSignal(0, defaultYellow, defaultGreen)
    signals.append(ts1)
    # Signal 2 starts RED, waits for S1
    ts2 = TrafficSignal(ts1.green + ts1.yellow, defaultYellow, defaultGreen)
    signals.append(ts2)
    # Signal 3 waits for previous 2 signals
    ts3 = TrafficSignal(ts2.red + ts2.green + ts2.yellow, defaultYellow, defaultGreen)
    signals.append(ts3)
    # Signal 4 waits for previous 3 signals
    ts4 = TrafficSignal(ts3.red + ts3.green + ts3.yellow, defaultYellow, defaultGreen)
    signals.append(ts4)





def repeat(main_obj):
    """Main signal cycle controller."""
    global currentGreen, currentYellow, nextGreen
    global phase_crossed_start, phase_q_state, phase_q_action, phase_wait_record_start, last_phase_stats
    
    while simulationRunning:
        if main_obj.paused or main_obj.comparison_mode:
            time.sleep(0.1)
            continue
            
        # --- GREEN PHASE ---
        direction = directionNumbers[currentGreen]
        phase_crossed_start = vehicles[direction]['crossed']
        # Track initial queue at start of green phase
        phase_initial_queue = sum(
            1 for lane in range(3)
            for v in vehicles[direction][lane]
            if not v.crossed
        )
        phase_wait_record_start = len(completed_wait_records)
        phase_released_early = False
        phase_elapsed = 0
        while simulationRunning and signals[currentGreen].green > 0:
            if main_obj.paused:
                time.sleep(0.1)
                continue
            updateValues()
            phase_elapsed += 1
            _, current_waiting = extract_traffic_features(direction)
            others_waiting_now = total_waiting_excluding(currentGreen)
            min_green = earlyReleaseMinimumGreen

            if current_waiting == 0:
                print(f"Early release: {direction} cleared after {phase_elapsed}s")
                signals[currentGreen].green = 0
                phase_released_early = True
            time.sleep(1)

        if not simulationRunning:
            break
        
        # --- Phase outcome tracking ---
        direction = directionNumbers[currentGreen]
        
        # Count how many vehicles are STILL waiting at end of green
        _, leftover = extract_traffic_features(direction)
        
        # Calculate true throughput (only initial queue vehicles)
        true_throughput = max(0, phase_initial_queue - leftover)
        
        # Count total waiting vehicles across all other directions (externality cost)
        others_total = total_waiting_excluding(currentGreen)
        avg_phase_wait = average_phase_waiting_time(direction, phase_wait_record_start)
        reward = calculate_phase_reward(true_throughput, leftover, others_total, avg_phase_wait, phase_elapsed, phase_initial_queue)
        
        # Target: actual time needed based on real outcome
        # When fully cleared: the elapsed time IS the ground truth
        # When not cleared: estimate additional time from observed throughput rate
        if leftover == 0:
            target = float(phase_elapsed)
        else:
            if true_throughput > 0:
                seconds_per_vehicle = phase_elapsed / true_throughput
                target = phase_initial_queue * seconds_per_vehicle
            else:
                target = float(defaultMaximum)
            target = float(np.clip(target, defaultMinimum, defaultMaximum))
            
        last_phase_stats = {
            'throughput': true_throughput,
            'leftover': leftover,
            'others_total': others_total,
            'avg_wait': avg_phase_wait,
            'reward': reward,
            'target': target,
            'released_early': phase_released_early,
            'duration': phase_elapsed
        }
        
        print(
            f"  Reward: {reward:.1f} "
            f"(throughput={true_throughput}, leftover={leftover}, others={others_total}, wait={avg_phase_wait:.1f}s)"
        )

        # Q-Learning background update
        if phase_q_state is not None and phase_q_action is not None:
            next_dir_idx = (currentGreen + 1) % noOfSignals
            next_direction = directionNumbers[next_dir_idx]
            next_features, next_max_lane = extract_traffic_features(next_direction)
            
            # Base green time for the next direction state (always hybrid base prediction)
            next_features_reshaped = next_features.reshape(1, -1)
            try:
                next_reg_raw = regression_model.predict(next_features_reshaped)[0]
            except Exception:
                next_reg_raw = defaultGreen
            try:
                next_nn_raw = neural_network_model.predict(next_features_reshaped)[0]
            except Exception:
                next_nn_raw = defaultGreen
            next_hybrid_raw = w_mlr * next_reg_raw + w_nn * next_nn_raw
            next_base = int(np.clip(next_hybrid_raw, defaultMinimum, defaultMaximum))
            
            # Cluster assignment for the next direction state
            next_cluster = 0
            if clustering_model.is_fitted:
                try:
                    next_cluster = max(0, min(int(clustering_model.predict(next_features_reshaped)[0]), 2))
                except Exception:
                    if next_max_lane < 4: next_cluster = 0
                    elif next_max_lane < 10: next_cluster = 1
                    else: next_cluster = 2
            else:
                if next_max_lane < 4: next_cluster = 0
                elif next_max_lane < 10: next_cluster = 1
                else: next_cluster = 2
                
            next_state = (next_base, next_cluster, next_dir_idx)
            q_learning_agent.update_q_table(phase_q_state, phase_q_action, reward, next_state)
            
            # Capture RL adjustment before clearing
            current_rl_adjustment = q_learning_agent.actions[phase_q_action]
            
            phase_q_state = None
            phase_q_action = None
        else:
            current_rl_adjustment = 0
        
        # Record training data: find the pending record and set its target label under simulation_lock
        with simulation_lock:
            for i in range(len(outcome_records) - 1, -1, -1):
                record = outcome_records[i]
                if record['label'] is None:
                    # Only train supervised models if RL didn't make a massive correction
                    if abs(current_rl_adjustment) <= 2:
                        record['label'] = float(target)
                        print(f"  Outcome: target={target:.0f}s (crossed {true_throughput}, leftover {leftover})")
                        # Update error history for error-adaptive weighting
                        if 'reg_pred' in record and 'nn_pred' in record:
                            mlr_err = abs(record['reg_pred'] - target)
                            nn_err = abs(record['nn_pred'] - target)
                            mlr_error_history.append(mlr_err)
                            nn_error_history.append(nn_err)
                            if len(mlr_error_history) > 20:
                                mlr_error_history.pop(0)
                            if len(nn_error_history) > 20:
                                nn_error_history.pop(0)
                    else:
                        print(f"  Outcome: target ignored for ML training (RL adj={current_rl_adjustment}s)")
                        outcome_records.pop(i)
                    break
        
        # --- YELLOW PHASE ---
        currentYellow = 1
        for i in range(noOfSignals):
            signals[i].signalText = ""
        while simulationRunning and signals[currentGreen].yellow > 0:
            if main_obj.paused:
                time.sleep(0.1)
                continue
            updateValues()
            time.sleep(1)

        if not simulationRunning:
            break
        currentYellow = 0
        
        # Reset current signal times
        signals[currentGreen].red = defaultRed
        signals[currentGreen].yellow = defaultYellow
        signals[currentGreen].green = defaultGreen
        
        # Strict sequential round-robin cycle (eliminates random jumps and keeps sequence strict: 1 -> 2 -> 3 -> 4 -> 1)
        currentGreen = nextGreen
        nextGreen = (currentGreen + 1) % noOfSignals
                
        # ML Prediction for the new green signal
        signals[currentGreen].green = predict_green_time_ml(currentGreen, main_obj)
        
        # Properly calculate red timers for ALL signals based on actual green time
        # so red countdown shows a realistic number (not 150)
        phase_duration = signals[currentGreen].green + defaultYellow
        for i in range(noOfSignals):
            if i != currentGreen:
                hops = (i - currentGreen) % noOfSignals  # phases until signal i gets green
                signals[i].red = hops * phase_duration


def updateValues():
    for i in range(noOfSignals):
        if(i==currentGreen):
            if(currentYellow==0):
                signals[i].green -= 1
            else:
                signals[i].yellow -= 1
        else:
            signals[i].red -= 1


def format_model_name(model_name):
    return {
        'regression': 'Linear Regression',
        'neural_network': 'Neural Network',
        'q_learning': 'Q-Learning',
        'hybrid': 'Hybrid'
    }.get(model_name, model_name.title())


def collect_dashboard_metrics():
    waiting_by_direction = {}

    for direction in directionNumbers.values():
        _, total = extract_traffic_features(direction)
        waiting_by_direction[direction] = total

    total_crossed = sum(vehicles[d]['crossed'] for d in directionNumbers.values())
    total_waiting = sum(waiting_by_direction.values())
    total_spawned = sum(vehicleTypeCount.values())

    return {
        'waiting_by_direction': waiting_by_direction,
        'total_waiting': total_waiting,
        'active_vehicles': len(all_vehicles),
        'total_crossed': total_crossed,
        'total_spawned': total_spawned,
        'avg_wait_time': dashboard_waiting_time(),
        'throughput': total_crossed / max(1, timeElapsed)
    }


def generateVehicles(main_obj):
    while simulationRunning:
        if main_obj.paused or main_obj.comparison_mode:
            time.sleep(0.1)
            continue

        # Normal Mode: spawn randomly
        vehicle_class = random.choices(
            list(vehicleSpawnWeights.keys()),
            weights=list(vehicleSpawnWeights.values()),
            k=1
        )[0]
        
        # Dynamically adjust direction weights based on the active scenario preset
        preset = main_obj.active_preset
        if preset == 'Morning':
            dir_weights = {'right': 10, 'down': 70, 'left': 10, 'up': 10}
        else:
            dir_weights = {'right': 25, 'down': 25, 'left': 25, 'up': 25}
            
        direction = random.choices(
            list(dir_weights.keys()),
            weights=list(dir_weights.values()),
            k=1
        )[0]
        
        if main_obj.blocked_spawn_direction == direction:
            # Skip this spawn attempt since it is blocked
            time.sleep(0.1)
            continue
            
        direction_number = next(
            index for index, value in directionNumbers.items()
            if value == direction
        )

        lane_number = random.choice(spawnableLanes[direction])
        if vehicle_class in ('bike_blue', 'bike_red'):
            lane_number = spawnableLanes[direction][0]

        turn_direction = None
        if (
            lane_number in turnableLanes[direction]
            and vehicle_class in turnEligibleVehicles
            and random.random() < 0.28
        ):
            turn_direction = 'right'
        
        vehicle = Vehicle(lane_number, vehicle_class, direction_number, direction, turn_direction)
        if vehicle.spawned:
            vehicleTypeCount[vehicle_class] += 1
            main_obj.fixed_queues[direction] += 1
            delay = 0.18 if len(all_vehicles) < 8 else random.uniform(spawnIntervalMin, spawnIntervalMax)
        else:
            delay = 0.08
            
        time.sleep(delay)


def simulationTime(main_obj):
    global timeElapsed, simulationRunning
    while timeElapsed < simTime:
        if not main_obj.paused:
            timeElapsed += 1
        time.sleep(1)
    simulationRunning = False
    print("=== SIMULATION COMPLETE ===")
    
    # Save Models
    os.makedirs(asset_path('models', 'saved'), exist_ok=True)
    regression_model.save_model(model_path('regression.pkl'))
    neural_network_model.save_model(model_path('neural_net.pkl'))
    clustering_model.save_model(model_path('clustering.pkl'))
    q_learning_agent.save_model(model_path('q_learning.pkl'))
    print("Models saved successfully.")
    
    # Print statistics
    total_crossed = sum(vehicles[d]['crossed'] for d in directionNumbers.values())
    print(f"Throughput: {total_crossed / simTime:.2f} vehicles/sec")
    for d in directionNumbers.values():
        print(f"Lane {d} crossed: {vehicles[d]['crossed']}")
    
    return


class Main:
    def __init__(self):
        pygame.init()
        # Keep the 16:10 control-center canvas, but open a window that fits the
        # current monitor so the dashboard is never clipped off-screen.
        window_w, window_h = self.initial_window_size()
        self.screen = pygame.display.set_mode((window_w, window_h), pygame.RESIZABLE)
        pygame.display.set_caption("Traffic AI Research Control Center")
        
        # Virtual canvas for physics, rendering, and aspect-ratio scaling stability
        self.virtual_screen = pygame.Surface((UI_WIDTH, UI_HEIGHT))
        self.world_screen = pygame.Surface((WORLD_WIDTH, WORLD_HEIGHT))
        self.scale_width = window_w
        self.scale_height = window_h
        self.x_offset = 0
        self.y_offset = 0
        self.recalculate_scale()
        
        # Load images
        self.background = pygame.image.load(asset_path("images", "intersection.png"))
        self.redSignal = pygame.image.load(asset_path("images", "signals", "red.png")).convert_alpha()
        self.yellowSignal = pygame.image.load(asset_path("images", "signals", "yellow.png")).convert_alpha()
        self.greenSignal = pygame.image.load(asset_path("images", "signals", "green.png")).convert_alpha()
        self.signal_image_cache = {}
        self.ui_font_name = self.select_dashboard_font()
        self._font_cache = {}
        self.font = pygame.font.SysFont(self.ui_font_name, 30)
        self.titleFont = pygame.font.SysFont(self.ui_font_name, 26, bold=True)
        self.statsFont = pygame.font.SysFont(self.ui_font_name, 20, bold=True)
        self.smallFont = pygame.font.SysFont(self.ui_font_name, 15)
        self.labelFont = pygame.font.SysFont(self.ui_font_name, 13)
        self.metricFont = pygame.font.SysFont(self.ui_font_name, 22, bold=True)
        self.valueFont = pygame.font.SysFont(self.ui_font_name, 28, bold=True)
        self.timerFont = pygame.font.SysFont(self.ui_font_name, 32, bold=True)
        self.map_texture = self.build_satellite_map_layer()

        # Scenario Presets state
        self.active_preset = 'Normal'
        
        # Parallel Fixed-Time Simulator state
        self.fixed_queues = {'right': 0, 'down': 0, 'left': 0, 'up': 0}
        self.fixed_crossed = 0
        self.fixed_total_wait = 0.0
        self.fixed_timer = 0.0
        self.fixed_current_green = 0
        self.fixed_current_yellow = 0
        self.fixed_avg_wait = 24.5
        # Telemetry History lists
        self.ai_wait_history = [0.0, 0.0]      # Start with 2 baseline points
        self.fixed_wait_history = [0.0, 0.0]   # Start with 2 baseline points
        self.rl_reward_history = [0.0] * 40
        self.best_reward = -999.0
        self.rolling_rewards = []

        # Spawn control and comparison states
        self.last_all_predictions = {
            'regression': defaultGreen,
            'regression_raw': defaultGreen,
            'neural_network': defaultGreen,
            'neural_network_raw': defaultGreen,
            'q_learning': defaultGreen,
            'q_learning_raw': defaultGreen,
            'hybrid': defaultGreen,
            'hybrid_raw': defaultGreen,
            'scale_factor': 1.0,
            'cluster': 'medium'
        }

        # Spawn control and comparison surfaces
        self.blocked_spawn_direction = None
        self.comparison_mode = False
        self.ai_surface = pygame.Surface((WORLD_WIDTH, WORLD_HEIGHT))
        self.fixed_surface = pygame.Surface((WORLD_WIDTH, WORLD_HEIGHT))
        self.comp_ai_history = [0.0, 0.0]
        self.comp_fixed_history = [0.0, 0.0]
        self.comparison_history_timer = 0
        self.comparison_spawn_timer = 0.0
        self.comparison_elapsed = 0.0
        self.comparison_results = None  # Results dialog data (dict or None)

        # Simulation Controls state
        self.paused = False
        self.single_step = False

        seed_initial_training_data()
        initialize_signals()
        
        # Start threads
        thread1 = threading.Thread(name="simulationTime", target=simulationTime, args=(self,))
        thread1.daemon = True
        thread1.start()

        thread2 = threading.Thread(name="generateVehicles", target=generateVehicles, args=(self,))
        thread2.daemon = True
        thread2.start()

        thread3 = threading.Thread(name="signalController", target=repeat, args=(self,))
        thread3.daemon = True
        thread3.start()
        
        thread4 = threading.Thread(name="trainModels", target=train_models_online, args=())
        thread4.daemon = True
        thread4.start()

        self.run()

    def select_dashboard_font(self):
        preferred_fonts = [
            'Segoe UI',
            'Inter',
            'Arial',
            'Helvetica',
            'Calibri',
            'Bahnschrift',
            'Trebuchet MS'
        ]
        for font_name in preferred_fonts:
            if pygame.font.match_font(font_name):
                return font_name
        return 'Arial'

    def initial_window_size(self):
        display_info = pygame.display.Info()
        max_w = max(960, display_info.current_w - 80)
        max_h = max(600, display_info.current_h - 120)
        target_ratio = UI_WIDTH / UI_HEIGHT

        window_w = min(UI_WIDTH, max_w)
        window_h = int(window_w / target_ratio)
        if window_h > max_h:
            window_h = min(UI_HEIGHT, max_h)
            window_w = int(window_h * target_ratio)

        return max(960, window_w), max(600, window_h)

    def recalculate_scale(self):
        window_w, window_h = self.screen.get_size()
        target_ratio = UI_WIDTH / UI_HEIGHT
        window_ratio = float(window_w) / float(window_h)
        
        if window_ratio > target_ratio:
            # Window is wider than target aspect ratio (pillarboxing)
            self.scale_height = window_h
            self.scale_width = int(self.scale_height * target_ratio)
            self.x_offset = (window_w - self.scale_width) // 2
            self.y_offset = 0
        else:
            # Window is taller than target aspect ratio (letterboxing)
            self.scale_width = window_w
            self.scale_height = int(self.scale_width / target_ratio)
            self.x_offset = 0
            self.y_offset = (window_h - self.scale_height) // 2

    def build_satellite_map_layer(self):
        # Load the high-fidelity satellite intersection background image and scale it to the simulation world.
        path = asset_path("images", "intersection.png")
        img = pygame.image.load(path)
        surf = pygame.transform.smoothscale(img, (WORLD_WIDTH, WORLD_HEIGHT))
        return surf

    def map_view_rect(self):
        return pygame.Rect(0, 0, WORLD_WIDTH, WORLD_HEIGHT)

    def blit_center_map(self):
        pygame.draw.rect(self.virtual_screen, COLOR_BG, CENTER_REGION_RECT, border_radius=8)
        frame_rect = MAP_RECT.inflate(16, 16)
        pygame.draw.rect(self.virtual_screen, COLOR_BG, frame_rect, border_radius=10)
        pygame.draw.rect(self.virtual_screen, COLOR_BORDER, frame_rect, 1, border_radius=10)
        map_view = self.world_screen.subsurface(self.map_view_rect())
        scaled_map = pygame.transform.smoothscale(map_view, (MAP_W, MAP_H))
        self.virtual_screen.blit(scaled_map, (MAP_X, MAP_Y))

    def signal_light_image(self, active_color, size):
        if active_color == COLOR_GREEN:
            key = 'green'
            source = self.greenSignal
        elif active_color == COLOR_YELLOW:
            key = 'yellow'
            source = self.yellowSignal
        else:
            key = 'red'
            source = self.redSignal

        cache_key = (key, size)
        if cache_key not in self.signal_image_cache:
            self.signal_image_cache[cache_key] = pygame.transform.smoothscale(source, size)
        return self.signal_image_cache[cache_key]

    def draw_signal_module(self, position, active_color, surface=None):
        target = surface if surface is not None else self.virtual_screen
        x_pos, y_pos = position
        module = self.signal_light_image(active_color, (28, 54))
        target.blit(module, (x_pos, y_pos))

    def fit_text(self, text, size, color, max_width, bold=False):
        if not hasattr(self, '_text_cache'):
            self._text_cache = {}
        key = (str(text), size, color, max_width, bold)
        if key not in self._text_cache:
            font_size = size
            while font_size > 9:
                font = self.ui_font(font_size, bold)
                w, _ = font.size(str(text))
                if w <= max_width:
                    break
                font_size -= 1
            font = self.ui_font(font_size, bold)
            self._text_cache[key] = font.render(str(text), True, color)
        return self._text_cache[key]

    def ui_font(self, size, bold=False):
        if not hasattr(self, '_font_cache'):
            self._font_cache = {}
        key = (size, bold)
        if key not in self._font_cache:
            self._font_cache[key] = pygame.font.SysFont(self.ui_font_name, size, bold=bold)
        return self._font_cache[key]

    def blit_centered_text(self, surface, text, rect, color, size=14, bold=False):
        rendered = self.fit_text(text, size, color, rect.w - 8, bold)
        surface.blit(rendered, (rect.x + (rect.w - rendered.get_width()) // 2, rect.y + (rect.h - rendered.get_height()) // 2))
        return rendered

    def draw_panel_shell(self, surface, width, height, accent_color):
        pygame.draw.rect(surface, (0, 0, 0, 86), (4, 6, width - 4, height - 4), border_radius=8)
        pygame.draw.rect(surface, (*COLOR_PANEL, 235), (0, 0, width, height), border_radius=8)
        pygame.draw.rect(surface, (*COLOR_PANEL_INNER, 105), (1, 1, width - 2, height // 2), border_radius=8)
        pygame.draw.rect(surface, (*COLOR_BORDER_STRONG, 150), (0, 0, width, height), 1, border_radius=8)
        pygame.draw.rect(surface, accent_color, (0, 0, width, 3), border_radius=2)

    def draw_reference_sidebar_shell(self, surface, width, height):
        """Premium sidebar card shell with light-blue theme border matching the cyan color system."""
        surface.fill((0, 0, 0, 0))
        # Dark card body
        pygame.draw.rect(surface, (9, 18, 26, 255), (0, 0, width, height), border_radius=10)
        # Light-blue / cyan themed border — matches COLOR_CYAN family
        pygame.draw.rect(surface, (0, 120, 180, 200), (0, 0, width, height), 1, border_radius=10)
        # Subtle inner highlight strip along the top edge
        pygame.draw.line(surface, (0, 160, 220, 60), (12, 1), (width - 12, 1), 1)

    def draw_cutout_panel_shell(self, surface, width, height, accent_color):
        surface.fill((0, 0, 0, 0))
        pygame.draw.rect(surface, (0, 0, 0, 255), (0, 0, width, height), border_radius=10)
        body = pygame.Rect(1, 1, width - 2, height - 2)
        pygame.draw.rect(surface, (*COLOR_PANEL, 255), body, border_radius=9)
        pygame.draw.rect(surface, (*COLOR_PANEL_ALT, 255), (3, 3, width - 6, min(58, height - 6)), border_radius=8)
        pygame.draw.rect(surface, (*COLOR_BORDER_STRONG, 255), body, 2, border_radius=9)
        pygame.draw.rect(surface, (*COLOR_DIVIDER, 235), (5, 5, width - 10, height - 10), 1, border_radius=7)
        pygame.draw.line(surface, accent_color, (4, 4), (width - 5, 4), 3)
        pygame.draw.line(surface, (11, 31, 40, 255), (12, height - 4), (width - 12, height - 4), 1)

    def draw_right_sidebar_background(self):
        divider_x = MAIN_AREA_WIDTH + RIGHT_SIDEBAR_GAP // 2
        pygame.draw.rect(
            self.virtual_screen,
            COLOR_BG,
            (MAIN_AREA_WIDTH, TOP_BAR_HEIGHT, UI_WIDTH - MAIN_AREA_WIDTH, UI_HEIGHT - TOP_BAR_HEIGHT)
        )

    def draw_button(self, surface, label, rect, active=False, accent=COLOR_GREEN):
        bg = (13, 35, 20) if active else (18, 26, 33)
        border = COLOR_GREEN if active else (33, 47, 60)
        text = COLOR_GREEN if active else (210, 225, 235)
        pygame.draw.rect(surface, bg, rect, border_radius=6)
        pygame.draw.rect(surface, border, rect, 1, border_radius=6)
        self.blit_centered_text(surface, label, rect, text, 13, True)

    def step_fixed_simulation(self):
        # 1. Update Timer
        self.fixed_timer += 1 / FPS
        
        # 2. Accumulate wait times for queued vehicles
        for d_idx, direction in directionNumbers.items():
            if d_idx != self.fixed_current_green or self.fixed_current_yellow == 1:
                # Vehicles waiting during red/yellow
                self.fixed_total_wait += self.fixed_queues[direction] * (1 / FPS)
            else:
                # During green: vehicles at front of queue aren't waiting
                waiting_in_green = max(0, self.fixed_queues[direction] - 2)  # 2 vehicles can proceed
                self.fixed_total_wait += waiting_in_green * (1 / FPS)
        
        # 3. Handle Phase transitions
        phase_green_limit = 30.0
        phase_yellow_limit = 3.0
        
        if self.fixed_current_yellow == 0:
            if self.fixed_timer >= phase_green_limit:
                self.fixed_current_yellow = 1
                self.fixed_timer = 0.0
        else:
            if self.fixed_timer >= phase_yellow_limit:
                self.fixed_current_yellow = 0
                self.fixed_timer = 0.0
                self.fixed_current_green = (self.fixed_current_green + 1) % noOfSignals
        
        # 4. Drain vehicles from green direction (1 per second = realistic)
        active_direction = directionNumbers[self.fixed_current_green]
        if self.fixed_current_yellow == 0 and self.fixed_queues[active_direction] > 0:
            if not hasattr(self, 'fixed_drain_timer'):
                self.fixed_drain_timer = 0.0
            self.fixed_drain_timer += 1 / FPS
            if self.fixed_drain_timer >= 1.0:  # 1 vehicle per second
                self.fixed_queues[active_direction] -= 1
                self.fixed_crossed += 1
                self.fixed_drain_timer = 0.0
        
        # 5. Update running average (with safety cap)
        total_vehicles_fixed = self.fixed_crossed + sum(self.fixed_queues.values())
        self.fixed_avg_wait = self.fixed_total_wait / max(1, total_vehicles_fixed)
        self.fixed_avg_wait = min(self.fixed_avg_wait, 120.0)  # Cap at 120s

    def draw_scenario_panel(self):
        panel_w, panel_h = RIGHT_PANEL_W, RIGHT_SCENARIO_H  # 362 x 220
        panel_x, panel_y = RIGHT_PANEL_X, RIGHT_STACK_TOP
        panel = pygame.Surface((panel_w, panel_h), pygame.SRCALPHA)
        self.draw_reference_sidebar_shell(panel, panel_w, panel_h)

        # Title
        title_font = self.ui_font(16, True)
        sub_font   = self.ui_font(13, True)
        panel.blit(title_font.render("SCENARIO & CONTROLS", True, COLOR_TEXT), (16, 12))

        # Row 1: Presets (2 buttons)
        btn_w = 162
        btn_h = 32
        presets = [
            ('Normal', 'Normal'),
            ('Morning', 'Rush')
        ]
        for idx, (internal_name, display_name) in enumerate(presets):
            x = 16 + idx * (btn_w + 8)
            rect = pygame.Rect(x, 48, btn_w, btn_h)
            is_active = (self.active_preset == internal_name)
            self.draw_button(panel, display_name, rect, is_active, COLOR_GREEN)

        # Divider
        pygame.draw.line(panel, COLOR_DIVIDER, (16, 94), (panel_w - 16, 94), 1)

        # Row 3: Simulation Controls label
        panel.blit(sub_font.render("Simulation Controls", True, COLOR_SECONDARY), (16, 102))

        # Row 4: Pause, Step, Reset (3 buttons)
        ctrl_y = 122
        ctrl_btn_w = 104
        ctrl_btn_h = 32
        controls = {
            'Pause': ("Resume" if self.paused else "Pause", 16),
            'Step': ("Step", 16 + ctrl_btn_w + 8),
            'Reset': ("Reset", 16 + (ctrl_btn_w + 8) * 2),
        }
        for name, (label, x) in controls.items():
            rect = pygame.Rect(x, ctrl_y, ctrl_btn_w, ctrl_btn_h)
            is_active = (name == 'Pause' and self.paused)
            self.draw_button(panel, label, rect, is_active, COLOR_GREEN)

        # Row 5: Comparison Mode (full width button)
        compare_y = 164
        compare_rect = pygame.Rect(16, compare_y, 330, ctrl_btn_h)
        compare_label = "Comparison Mode"
        self.draw_button(panel, compare_label, compare_rect, self.comparison_mode, COLOR_CYAN)

        self.virtual_screen.blit(panel, (panel_x, panel_y))

    def draw_why_panel(self):
        panel_w, panel_h = 460, 245
        panel_x, panel_y = 1123, 12
        panel = pygame.Surface((panel_w, panel_h), pygame.SRCALPHA)
        
        # Card shell
        pygame.draw.rect(panel, (0, 0, 0, 92), (5, 8, panel_w-6, panel_h-6), border_radius=12)
        pygame.draw.rect(panel, (*COLOR_PANEL, 222), (0, 0, panel_w, panel_h), border_radius=12)
        pygame.draw.rect(panel, (*COLOR_BORDER_STRONG, 180), (0, 0, panel_w, panel_h), 1, border_radius=12)
        pygame.draw.rect(panel, COLOR_CYAN, (0, 0, panel_w, 3), border_radius=2)
        
        # Title
        title_font = self.ui_font(16, True)
        panel.blit(title_font.render("AI DECISION DIAGNOSTIC", True, COLOR_TEXT), (14, 10))
        
        # Get prediction data
        preds = getattr(self, 'last_all_predictions', None)
        direction = last_prediction.get('direction', 'unknown') if 'last_prediction' in globals() else 'unknown'
        cluster = last_prediction.get('cluster', 'unknown') if 'last_prediction' in globals() else 'unknown'
        green_time = last_prediction.get('green_time', 0) if 'last_prediction' in globals() else 0
        selected_adj = last_prediction.get('adjustment', 0) if 'last_prediction' in globals() else 0
        
        # If no prediction yet, show waiting message
        if not preds:
            wait_font = self.ui_font(14, False)
            panel.blit(wait_font.render("Waiting for first green phase...", True, COLOR_MUTED), (14, 40))
            self.virtual_screen.blit(panel, (panel_x, panel_y))
            return
        
        label_font = self.ui_font(13, True)
        value_font = self.ui_font(13, True)
        desc_font = self.ui_font(13, False)
        
        # Draw Hierarchical Pipeline Steps
        row_y = 36
        row_h = 21
        
        # 1. Layer 1: Supervised Ensemble
        panel.blit(label_font.render("Layer 1: Supervised Ensemble", True, COLOR_CYAN), (14, row_y))
        row_y += row_h
        
        reg_raw = preds.get("regression_raw", 0)
        nn_raw = preds.get("neural_network_raw", 0)
        hybrid_raw = preds.get("hybrid_raw", 0)
        
        panel.blit(desc_font.render("  Linear Regression (MLR):", True, COLOR_TEXT), (14, row_y))
        reg_val_surf = value_font.render(f"{int(reg_raw)}s (w={w_mlr:.2f})", True, COLOR_TEXT)
        panel.blit(reg_val_surf, (panel_w - 14 - reg_val_surf.get_width(), row_y))
        row_y += row_h
        
        panel.blit(desc_font.render("  Neural Network (NN):", True, COLOR_TEXT), (14, row_y))
        nn_val_surf = value_font.render(f"{int(nn_raw)}s (w={w_nn:.2f})", True, COLOR_TEXT)
        panel.blit(nn_val_surf, (panel_w - 14 - nn_val_surf.get_width(), row_y))
        row_y += row_h
        
        panel.blit(desc_font.render("  Combined Hybrid Base:", True, COLOR_TEXT), (14, row_y))
        hybrid_val_surf = value_font.render(f"{int(hybrid_raw)}s", True, COLOR_GREEN)
        panel.blit(hybrid_val_surf, (panel_w - 14 - hybrid_val_surf.get_width(), row_y))
        row_y += row_h
        
        # Divider
        pygame.draw.line(panel, (*COLOR_DIVIDER, 150), (14, row_y), (panel_w - 14, row_y), 1)
        row_y += 6
        
        # 2. Layer 2: Unsupervised Clustering
        panel.blit(label_font.render("Layer 2: Unsupervised Clustering", True, COLOR_CYAN), (14, row_y))
        cluster_surf = value_font.render(f"{cluster.upper()} traffic", True, COLOR_YELLOW)
        panel.blit(cluster_surf, (panel_w - 14 - cluster_surf.get_width(), row_y))
        row_y += row_h + 2
        
        # 3. Layer 3: Adaptive RL Refinement
        panel.blit(label_font.render("Layer 3: Adaptive Refinement", True, COLOR_CYAN), (14, row_y))
        adj_surf = value_font.render(f"{selected_adj:+}s adjustment", True, COLOR_GREEN if selected_adj >= 0 else COLOR_YELLOW)
        panel.blit(adj_surf, (panel_w - 14 - adj_surf.get_width(), row_y))
        row_y += row_h + 2
        
        # Divider
        pygame.draw.line(panel, (*COLOR_DIVIDER, 150), (14, row_y), (panel_w - 14, row_y), 1)
        row_y += 6
        
        # Final output
        final_surf = label_font.render("FINAL OUTPUT (clip to 5-60s):", True, COLOR_TEXT)
        panel.blit(final_surf, (14, row_y))
        final_val_surf = self.ui_font(14, True).render(f"{green_time}s", True, COLOR_GREEN)
        panel.blit(final_val_surf, (panel_w - 14 - final_val_surf.get_width(), row_y - 2))
        row_y += 18
        
        # Reason explanation
        if selected_adj > 0:
            reason = f"Why: Q-Learning extended green (+{selected_adj}s) to clear heavy queues."
        elif selected_adj < 0:
            reason = f"Why: Q-Learning reduced green ({selected_adj}s) to prevent cross-lane starvation."
        else:
            reason = "Why: Q-Learning kept base green as optimal based on past rewards."
            
        if len(reason) > 62:
            reason = reason[:59] + "..."
        panel.blit(desc_font.render(reason, True, COLOR_TEXT), (14, row_y))
        
        self.virtual_screen.blit(panel, (panel_x, panel_y))

    def draw_top_left_panel(self):
        metrics = collect_dashboard_metrics()

        panel_w, panel_h = 465, 260
        panel_surf = pygame.Surface((panel_w, panel_h), pygame.SRCALPHA)
        # Card body
        pygame.draw.rect(panel_surf, (0, 0, 0, 100), (5, 8, panel_w - 5, panel_h - 5), border_top_right_radius=12, border_bottom_right_radius=12)
        pygame.draw.rect(panel_surf, (9, 18, 26, 230), (0, 0, panel_w, panel_h), border_top_right_radius=12, border_bottom_right_radius=12)
        # Cyan-blue themed border
        pygame.draw.rect(panel_surf, (0, 120, 180, 200), (0, 0, panel_w, panel_h), 1, border_top_right_radius=12, border_bottom_right_radius=12)
        # Cyan top accent
        self.virtual_screen.blit(panel_surf, (12, 12))

        PX = 24  # left content margin
        PW = panel_w - 12  # right edge

        # Title row
        title_font = self.ui_font(17, True)
        sub_font   = self.ui_font(13, False)
        
        self.virtual_screen.blit(title_font.render("ADAPTIVE CONTROL", True, COLOR_TEXT), (PX + 4, 28))

        # Model name
        model_name = format_model_name(last_prediction['model'])
        self.virtual_screen.blit(sub_font.render(f"{model_name} Model", True, COLOR_TEXT), (PX + 4, 56))

        # Three metric cards
        ai_wait = metrics['avg_wait_time']
        def draw_card(label, value, rect, accent_color):
            pygame.draw.rect(self.virtual_screen, (14, 26, 36, 220), rect, border_radius=7)
            pygame.draw.rect(self.virtual_screen, (0, 100, 160, 160), rect, 1, border_radius=7)
            pygame.draw.rect(self.virtual_screen, accent_color, (rect.x, rect.y, rect.w, 3), border_radius=2)
            lbl = self.fit_text(label, 11, COLOR_TEXT, rect.w - 10)
            self.virtual_screen.blit(lbl, (rect.x + (rect.w - lbl.get_width()) // 2, rect.y + 8))
            val = self.fit_text(value, 21, accent_color, rect.w - 10, True)
            self.virtual_screen.blit(val, (rect.x + (rect.w - val.get_width()) // 2, rect.y + 26))

        card_gap = 8
        card_w = (panel_w - 32 - card_gap * 2) // 3
        draw_card("GLOBAL AVG WAIT",  f"{ai_wait:.1f} s",                       pygame.Rect(PX, 80, card_w, 54), COLOR_GREEN)
        draw_card("ACTIVE WAIT",      f"{last_phase_stats['avg_wait']:.1f} s",  pygame.Rect(PX + card_w + card_gap, 80, card_w, 54), COLOR_CYAN)
        draw_card("PREDICTED GREEN",  f"{last_prediction['green_time']} s",     pygame.Rect(PX + (card_w + card_gap) * 2, 80, card_w, 54), COLOR_YELLOW)

        # Data rows
        max_wait = max([v.waiting_time for v in list(all_vehicles) if not v.crossed] + [0.0])
        clearance_rate = (metrics['total_crossed'] / max(1, metrics['total_spawned'])) * 100
        co2_saved = max(0.0, (metrics['total_crossed'] * 12.0 - metrics['avg_wait_time'] * metrics['total_waiting']) * 0.12)
        congestion_val  = float(extract_traffic_features(directionNumbers[currentGreen])[1])
        congestion_text = last_prediction['cluster'].title()
        congestion_color = COLOR_GREEN
        if congestion_text.lower() == 'medium':
            congestion_color = COLOR_YELLOW
        elif congestion_text.lower() == 'heavy':
            congestion_color = COLOR_RED

        fixed_wait  = self.fixed_avg_wait
        improvement = max(0.0, ((fixed_wait - ai_wait) / max(1.0, fixed_wait)) * 100)

        ROW_H = 24
        RIGHT_X = 12 + panel_w - 20   # right boundary for values
        MAX_VAL_W = 160               # maximum pixel width for value text

        def draw_row(label, value, y_pos, value_color=COLOR_TEXT, has_bullet=False, bullet_color=None):
            pygame.draw.line(self.virtual_screen, (*COLOR_DIVIDER, 80),
                             (PX, y_pos - 1), (RIGHT_X - 4, y_pos - 1), 1)
            lbl_s = self.ui_font(12, True).render(label.upper(), True, COLOR_TEXT)
            self.virtual_screen.blit(lbl_s, (PX + 4, y_pos + 4))
            val_s = self.fit_text(str(value), 13, value_color, MAX_VAL_W, True)
            vx = RIGHT_X - val_s.get_width()
            if has_bullet and bullet_color:
                pygame.draw.circle(self.virtual_screen, bullet_color, (vx - 8, y_pos + 10), 4)
            self.virtual_screen.blit(val_s, (vx, y_pos + 3))

        y0 = 148
        draw_row("Active Vehicles",   metrics['active_vehicles'],                   y0,           COLOR_CYAN)
        draw_row("Clearance Rate",    f"{clearance_rate:.1f} %",                    y0 + ROW_H,   COLOR_CYAN)
        draw_row("Max Queue Wait",    f"{max_wait:.1f} s",                          y0 + ROW_H*2, COLOR_YELLOW)
        draw_row("Est. CO2 Saved",    f"{co2_saved:.1f} g",                         y0 + ROW_H*3, COLOR_GREEN)
        draw_row("Improvement",       f"{improvement:.1f} %",                       y0 + ROW_H*4, COLOR_GREEN)

    def draw_bottom_left_panel(self):
        panel_w, panel_h = 475, 295
        panel_x, panel_y = 12, UI_HEIGHT - panel_h - 14
        panel = pygame.Surface((panel_w, panel_h), pygame.SRCALPHA)

        # Dark card shell
        pygame.draw.rect(panel, (0, 0, 0, 100), (5, 8, panel_w - 5, panel_h - 4), border_radius=10)
        pygame.draw.rect(panel, (6, 14, 22, 255), (0, 0, panel_w, panel_h), border_radius=10)
        pygame.draw.rect(panel, (0, 100, 155, 160), (0, 0, panel_w, panel_h), 1, border_radius=10)
        pygame.draw.rect(panel, COLOR_CYAN, (0, 0, panel_w, 3), border_radius=2)

        title_font = self.ui_font(14, True)
        label_font = self.ui_font(10, False)

        panel.blit(title_font.render("REAL-TIME WAIT TIME TREND", True, COLOR_TEXT), (16, 13))

        # Legend inline with title on the right
        legend_font = self.ui_font(11, True)
        lg_y = 16
        # Fixed Timer dot + label
        pygame.draw.line(panel, COLOR_RED,   (panel_w - 160, lg_y + 6), (panel_w - 146, lg_y + 6), 2)
        pygame.draw.circle(panel, COLOR_RED, (panel_w - 153, lg_y + 6), 3)
        panel.blit(legend_font.render("Fixed", True, (200, 215, 225)), (panel_w - 142, lg_y))
        pygame.draw.line(panel, COLOR_GREEN, (panel_w - 96, lg_y + 6), (panel_w - 82, lg_y + 6), 2)
        pygame.draw.circle(panel, COLOR_GREEN, (panel_w - 89, lg_y + 6), 3)
        panel.blit(legend_font.render("AI", True, (200, 215, 225)), (panel_w - 78, lg_y))

        # Chart area
        chart_x, chart_y = 48, 56
        chart_w, chart_h = panel_w - 66, 174

        # Chart bg — very dark, subtle border
        pygame.draw.rect(panel, (3, 9, 15), (chart_x - 1, chart_y - 1, chart_w + 2, chart_h + 2), border_radius=3)
        pygame.draw.rect(panel, (5, 14, 20), (chart_x, chart_y, chart_w, chart_h))

        ai_hist    = self.ai_wait_history[-50:]
        fixed_hist = self.fixed_wait_history[-50:]
        highest    = max(ai_hist + fixed_hist + [60.0])
        display_max = max(60.0, math.ceil((highest * 1.1) / 20.0) * 20.0)

        GRID_C  = (22, 38, 50)   # horizontal grid line color
        AXIS_C  = (70, 95, 112)  # axis / tick color
        LABEL_C = (130, 155, 170)  # axis number color

        # Y-axis: horizontal dashed grid lines
        for yi in range(6):  # 0, 20, 40, 60 ...
            v = display_max * yi / 5
            gy = chart_y + chart_h - int(v * chart_h / display_max)
            # dashed line
            x = chart_x
            while x < chart_x + chart_w:
                ex = min(x + 5, chart_x + chart_w)
                pygame.draw.line(panel, GRID_C, (x, gy), (ex, gy), 1)
                x += 9
            # tick + label
            pygame.draw.line(panel, AXIS_C, (chart_x - 4, gy), (chart_x, gy), 1)
            lbl = label_font.render(str(int(v)), True, LABEL_C)
            panel.blit(lbl, (chart_x - lbl.get_width() - 5, gy - lbl.get_height() // 2))

        # X-axis tick labels
        for lv in [0, 10, 20, 30, 40, 50]:
            gx = chart_x + int(lv * chart_w / 50)
            pygame.draw.line(panel, AXIS_C, (gx, chart_y + chart_h), (gx, chart_y + chart_h + 4), 1)
            xl = label_font.render(str(lv), True, LABEL_C)
            panel.blit(xl, (gx - xl.get_width() // 2, chart_y + chart_h + 5))

        # Axis lines
        pygame.draw.line(panel, AXIS_C, (chart_x, chart_y), (chart_x, chart_y + chart_h), 1)
        pygame.draw.line(panel, AXIS_C, (chart_x, chart_y + chart_h), (chart_x + chart_w, chart_y + chart_h), 1)

        def pts_from(hist):
            if not hist:
                return []
            n = 50
            return [(chart_x + int(i * chart_w / n),
                     chart_y + chart_h - int(max(0, min(display_max, v)) * chart_h / display_max))
                    for i, v in enumerate(hist)]

        def draw_series(pts, color, panel_surface):
            if len(pts) < 2:
                return
            # Draw dots at every point
            for px, py in pts:
                pygame.draw.circle(panel_surface, (4, 10, 18), (px, py), 5)
                pygame.draw.circle(panel_surface, color, (px, py), 3)
            # Connect with smooth line only when we have enough points
            if len(pts) >= 15:
                pygame.draw.lines(panel_surface, color, False, pts, 2)
            # Highlight newest point
            if pts:
                px, py = pts[-1]
                pygame.draw.circle(panel_surface, (4, 10, 18), (px, py), 7)
                pygame.draw.circle(panel_surface, color, (px, py), 5)

        ai_pts    = pts_from(ai_hist)
        fixed_pts = pts_from(fixed_hist)
        draw_series(fixed_pts, COLOR_RED, panel)
        draw_series(ai_pts,    COLOR_GREEN, panel)

        # Current-value pill labels anchored just inside the right edge
        def tail_pill(hist, pts, color):
            if not hist or not pts:
                return
            surf = self.ui_font(14, True).render(f"{hist[-1]:.1f}s", True, color)
            lx = min(pts[-1][0] + 5, chart_x + chart_w - surf.get_width() - 5)
            ly = max(chart_y + 2, min(chart_y + chart_h - surf.get_height() - 3,
                                      pts[-1][1] - surf.get_height() // 2))
            bg = pygame.Rect(lx - 3, ly - 2, surf.get_width() + 6, surf.get_height() + 3)
            pygame.draw.rect(panel, (4, 9, 16, 230), bg, border_radius=3)
            pygame.draw.rect(panel, color, bg, 1, border_radius=3)
            panel.blit(surf, (lx, ly))

        tail_pill(fixed_hist, fixed_pts, COLOR_RED)
        tail_pill(ai_hist,    ai_pts,    COLOR_GREEN)

        # X-axis title
        xt = label_font.render("Cycles (last 50)", True, (95, 120, 138))
        panel.blit(xt, (chart_x + (chart_w - xt.get_width()) // 2, chart_y + chart_h + 18))

        self.virtual_screen.blit(panel, (panel_x, panel_y))

    def draw_rl_dashboard(self):
        panel_w, panel_h = RIGHT_PANEL_W, RIGHT_CONGESTION_H
        panel_x, panel_y = RIGHT_PANEL_X, RIGHT_CONGESTION_Y
        panel = pygame.Surface((panel_w, panel_h), pygame.SRCALPHA)
        self.draw_reference_sidebar_shell(panel, panel_w, panel_h)

        title_font = self.ui_font(15, True)
        sub_font   = self.ui_font(12, True)

        panel.blit(title_font.render("CONGESTION ANALYSIS", True, COLOR_TEXT), (14, 12))

        # Compute cluster fresh from CURRENT traffic (real-time update every frame)
        congestion_val = float(extract_traffic_features(directionNumbers[currentGreen])[1])
        if congestion_val < 4:
            cluster = 'light'
            congestion_color = COLOR_GREEN
        elif congestion_val < 10:
            cluster = 'medium'
            congestion_color = COLOR_YELLOW
        else:
            cluster = 'heavy'
            congestion_color = COLOR_RED
        congestion_text = cluster.title()
        # Sync to last_prediction so Why panel matches
        if 'last_prediction' in globals() and last_prediction:
            last_prediction['cluster'] = cluster

        def rl_card(surface, label, value, rect, accent_color):
            pygame.draw.rect(surface, (12, 20, 28), rect, border_radius=7)
            pygame.draw.rect(surface, (0, 110, 170, 180), rect, 1, border_radius=7)
            pygame.draw.rect(surface, accent_color, (rect.x, rect.y, rect.w, 3), border_radius=2)
            lbl = self.fit_text(label, 12, (170, 192, 210), rect.w - 14, True)
            surface.blit(lbl, (rect.x + (rect.w - lbl.get_width()) // 2, rect.y + 14))
            val = self.fit_text(value, 26, accent_color, rect.w - 14, True)
            surface.blit(val, (rect.x + (rect.w - val.get_width()) // 2, rect.y + 36))

        card_gap = 10
        card_w = (panel_w - 28 - card_gap) // 2
        rl_card(panel, "CONGESTION SCORE", f"{congestion_val:.1f} / 20",
                pygame.Rect(14, 42, card_w, 84), congestion_color)
        rl_card(panel, "CLUSTER", congestion_text,
                pygame.Rect(14 + card_w + card_gap, 42, card_w, 84), congestion_color)

        pygame.draw.line(panel, (0, 100, 155, 180), (14, 140), (panel_w - 14, 140), 1)
        panel.blit(sub_font.render("CLUSTER THRESHOLDS  (Queue Length)", True, (200, 220, 235)), (14, 152))

        thresholds = [
            ("Light",  "Q < 4",      COLOR_GREEN),
            ("Medium", "4 ≤ Q < 10", COLOR_YELLOW),
            ("Heavy",  "Q ≥ 10",     COLOR_RED),
        ]
        thresh_count = len(thresholds)
        thresh_gap   = 8
        thresh_w     = (panel_w - 28 - thresh_gap * (thresh_count - 1)) // thresh_count
        thresh_h, thresh_y = 64, 174
        for idx, (label, val_str, color) in enumerate(thresholds):
            tx = 14 + idx * (thresh_w + thresh_gap)
            card_rect = pygame.Rect(tx, thresh_y, thresh_w, thresh_h)
            pygame.draw.rect(panel, (12, 20, 28), card_rect, border_radius=7)
            pygame.draw.rect(panel, (0, 110, 170, 160), card_rect, 1, border_radius=7)
            pygame.draw.rect(panel, color, (tx, thresh_y, thresh_w, 3), border_radius=2)
            lbl_surf = self.fit_text(label,   14, COLOR_TEXT,      thresh_w - 16, True)
            val_surf = self.fit_text(val_str, 12, (180, 205, 220), thresh_w - 16, False)
            panel.blit(lbl_surf, (tx + (thresh_w - lbl_surf.get_width()) // 2, thresh_y + 12))
            panel.blit(val_surf, (tx + (thresh_w - val_surf.get_width()) // 2, thresh_y + 36))

        self.virtual_screen.blit(panel, (panel_x, panel_y))

    def draw_analytics_chart(self):
        panel_w, panel_h = RIGHT_PANEL_W, RIGHT_OVERVIEW_H
        panel_x, panel_y = RIGHT_PANEL_X, RIGHT_OVERVIEW_Y
        panel = pygame.Surface((panel_w, panel_h), pygame.SRCALPHA)
        self.draw_reference_sidebar_shell(panel, panel_w, panel_h)

        title_font  = self.ui_font(15, True)
        sub_font    = self.ui_font(12, True)
        val_font_lg = self.ui_font(22, True)

        panel.blit(title_font.render("SYSTEM OVERVIEW", True, COLOR_TEXT), (14, 12))

        metrics        = collect_dashboard_metrics()
        total_crossed  = metrics['total_crossed']
        total_spawned  = metrics['total_spawned']
        throughput_val = metrics['throughput']
        step_reward    = last_phase_stats['reward']

        def overview_card(surface, label, value, rect, icon_type, color=COLOR_TEXT):
            pygame.draw.rect(surface, (12, 20, 28), rect, border_radius=7)
            pygame.draw.rect(surface, (0, 110, 170, 160), rect, 1, border_radius=7)

            ix, iy = rect.x + 14, rect.y + rect.h // 2 - 11
            if icon_type == 'car':
                pygame.draw.rect(surface, COLOR_CYAN, (ix + 2, iy + 7, 22, 11), border_radius=3)
                pygame.draw.rect(surface, COLOR_CYAN, (ix + 6, iy + 2, 13, 6),  border_radius=2)
                pygame.draw.circle(surface, (8, 16, 24), (ix + 8,  iy + 18), 4)
                pygame.draw.circle(surface, (8, 16, 24), (ix + 19, iy + 18), 4)
                pygame.draw.circle(surface, COLOR_TEXT, (ix + 8,  iy + 18), 2)
                pygame.draw.circle(surface, COLOR_TEXT, (ix + 19, iy + 18), 2)
            elif icon_type == 'crossed':
                pygame.draw.line(surface, COLOR_GREEN, (ix + 2,  iy + 11), (ix + 22, iy + 11), 2)
                pygame.draw.line(surface, COLOR_GREEN, (ix + 15, iy + 4),  (ix + 22, iy + 11), 2)
                pygame.draw.line(surface, COLOR_GREEN, (ix + 15, iy + 18), (ix + 22, iy + 11), 2)
            elif icon_type == 'throughput':
                pygame.draw.arc(surface, COLOR_CYAN, (ix + 2, iy + 2, 22, 22), 0, math.pi, 2)
                pygame.draw.line(surface, COLOR_CYAN, (ix + 13, iy + 13), (ix + 20, iy + 6), 2)
                pygame.draw.circle(surface, COLOR_CYAN, (ix + 13, iy + 13), 2)
            elif icon_type == 'reward':
                pygame.draw.rect(surface, COLOR_YELLOW, (ix + 6, iy + 4, 14, 11), border_radius=2)
                pygame.draw.line(surface, COLOR_YELLOW, (ix + 13, iy + 15), (ix + 13, iy + 20), 2)
                pygame.draw.line(surface, COLOR_YELLOW, (ix + 8,  iy + 20), (ix + 18, iy + 20), 2)

            lbl_s = self.fit_text(label,     12, (170, 195, 215), rect.w - 52, True)
            val_s = self.fit_text(str(value), 21, color,           rect.w - 52, True)
            surface.blit(lbl_s, (rect.x + 48, rect.y + 10))
            surface.blit(val_s, (rect.x + 48, rect.y + 32))

        card_gap = 10
        card_w   = (panel_w - 28 - card_gap) // 2
        card_h   = 70
        overview_card(panel, "TOTAL VEHICLES",  total_spawned,                  pygame.Rect(14,                   42, card_w, card_h), 'car',        COLOR_TEXT)
        overview_card(panel, "CROSSED",          total_crossed,                  pygame.Rect(14 + card_w + card_gap, 42, card_w, card_h), 'crossed',    COLOR_TEXT)
        overview_card(panel, "AVG THROUGHPUT",   f"{throughput_val:.2f} veh/s",  pygame.Rect(14,                  124, card_w, card_h), 'throughput', COLOR_CYAN)
        reward_color = COLOR_YELLOW if step_reward >= 0 else COLOR_RED
        phase_duration = last_phase_stats.get('duration', 9)
        overview_card(panel, "REWARD (RL)",      f"{step_reward:.1f} / {phase_duration} s",     pygame.Rect(14 + card_w + card_gap, 124, card_w, card_h), 'reward', reward_color)
        self.virtual_screen.blit(panel, (panel_x, panel_y))



    def step_fixed_sim_signals(self, sim):
        sim.green_timer += 1 / FPS
        phase_green_limit = 30.0
        phase_yellow_limit = 3.0
        
        if sim.currentYellow == 0:
            if sim.green_timer >= phase_green_limit:
                sim.currentYellow = 1
                sim.green_timer = 0.0
        else:
            if sim.green_timer >= phase_yellow_limit:
                sim.currentYellow = 0
                sim.green_timer = 0.0
                sim.currentGreen = (sim.currentGreen + 1) % noOfSignals

    def step_ai_sim_signals(self, sim):
        """Full AI signal controller for comparison mode — mirrors the main repeat() logic
        with phase outcome tracking, Q-learning reward updates, and early release."""
        sim.green_timer += 1 / FPS
        phase_yellow_limit = defaultYellow  # Same yellow duration as main mode
        
        if sim.currentYellow == 0:
            direction = directionNumbers[sim.currentGreen]
            features, current_waiting = extract_traffic_features(direction, sim)
            
            # Start of green phase: predict and record initial queue
            if not sim.phase_started:
                sim.phase_started = True
                sim.current_allocated_green = predict_green_time_ml(sim.currentGreen, self, sim)
                sim.phase_crossed_start = sim.vehicles[direction]['crossed']
                sim.phase_initial_queue = sum(
                    1 for lane in range(3)
                    for v in sim.vehicles[direction][lane]
                    if not v.crossed
                )
                sim.phase_elapsed = 0.0
                sim.phase_wait_record_start = len(sim.completed_wait_records)
            
            sim.phase_elapsed += 1 / FPS
            
            # Transition to yellow if green expires or early release triggers
            if sim.green_timer >= sim.current_allocated_green:
                self._end_ai_green_phase(sim, direction, False)
            elif current_waiting == 0 and sim.green_timer >= earlyReleaseMinimumGreen:
                self._end_ai_green_phase(sim, direction, True)
        else:
            if sim.green_timer >= phase_yellow_limit:
                sim.currentYellow = 0
                sim.green_timer = 0.0
                sim.currentGreen = (sim.currentGreen + 1) % noOfSignals
                sim.phase_started = False  # Next green phase will re-predict

    def _end_ai_green_phase(self, sim, direction, released_early):
        """End-of-green-phase outcome tracking, Q-learning update, and training data
        recording — mirrors the main repeat() logic exactly."""
        # Compute phase outcomes (same as main repeat())
        _, leftover = extract_traffic_features(direction, sim)
        true_throughput = max(0, sim.phase_initial_queue - leftover)
        others_total = total_waiting_excluding(sim.currentGreen, sim)
        
        # Average wait time for this phase
        wait_times = [
            record['wait']
            for record in sim.completed_wait_records[sim.phase_wait_record_start:]
            if record['direction'] == direction
        ]
        for vehicle in sim.all_vehicles:
            if not vehicle.crossed and vehicle.spawn_direction == direction:
                wait_times.append(vehicle.waiting_time)
        avg_phase_wait = sum(wait_times) / max(1, len(wait_times))
        
        # Phase elapsed in seconds (sim.phase_elapsed is already in seconds)
        phase_elapsed_s = max(1, int(sim.phase_elapsed))
        
        # Calculate reward using the same function as main mode
        reward = calculate_phase_reward(
            true_throughput, leftover, others_total,
            avg_phase_wait, phase_elapsed_s, sim.phase_initial_queue
        )
        
        # Q-Learning update (same logic as main repeat())
        current_rl_adjustment = 0
        if sim.phase_q_state is not None and sim.phase_q_action is not None:
            next_dir_idx = (sim.currentGreen + 1) % noOfSignals
            next_direction = directionNumbers[next_dir_idx]
            next_features, next_max_lane = extract_traffic_features(next_direction, sim)
            
            next_features_reshaped = next_features.reshape(1, -1)
            try:
                next_reg_raw = regression_model.predict(next_features_reshaped)[0]
            except Exception:
                next_reg_raw = defaultGreen
            try:
                next_nn_raw = neural_network_model.predict(next_features_reshaped)[0]
            except Exception:
                next_nn_raw = defaultGreen
            next_hybrid_raw = w_mlr * next_reg_raw + w_nn * next_nn_raw
            next_base = int(np.clip(next_hybrid_raw, defaultMinimum, defaultMaximum))
            
            next_cluster = 0
            if clustering_model.is_fitted:
                try:
                    next_cluster = max(0, min(int(clustering_model.predict(next_features_reshaped)[0]), 2))
                except Exception:
                    if next_max_lane < 4: next_cluster = 0
                    elif next_max_lane < 10: next_cluster = 1
                    else: next_cluster = 2
            else:
                if next_max_lane < 4: next_cluster = 0
                elif next_max_lane < 10: next_cluster = 1
                else: next_cluster = 2
                
            next_state = (next_base, next_cluster, next_dir_idx)
            q_learning_agent.update_q_table(sim.phase_q_state, sim.phase_q_action, reward, next_state)
            
            current_rl_adjustment = q_learning_agent.actions[sim.phase_q_action]
            sim.phase_q_state = None
            sim.phase_q_action = None
        
        # Target label for training data (same logic as main repeat())
        if leftover == 0:
            target = float(phase_elapsed_s)
        else:
            if true_throughput > 0:
                seconds_per_vehicle = phase_elapsed_s / true_throughput
                target = sim.phase_initial_queue * seconds_per_vehicle
            else:
                target = float(defaultMaximum)
            target = float(np.clip(target, defaultMinimum, defaultMaximum))
        
        # Record training outcome (same as main repeat())
        with simulation_lock:
            for i in range(len(outcome_records) - 1, -1, -1):
                record = outcome_records[i]
                if record['label'] is None:
                    if abs(current_rl_adjustment) <= 2:
                        record['label'] = float(target)
                        if 'reg_pred' in record and 'nn_pred' in record:
                            mlr_err = abs(record['reg_pred'] - target)
                            nn_err = abs(record['nn_pred'] - target)
                            mlr_error_history.append(mlr_err)
                            nn_error_history.append(nn_err)
                            if len(mlr_error_history) > 20:
                                mlr_error_history.pop(0)
                            if len(nn_error_history) > 20:
                                nn_error_history.pop(0)
                    else:
                        outcome_records.pop(i)
                    break
        
        if released_early:
            print(f"[Comparison AI] Early release: {direction} cleared after {sim.green_timer:.1f}s (reward={reward:.1f})")
        
        # Transition to yellow
        sim.currentYellow = 1
        sim.green_timer = 0.0

    def draw_cards_for_sim(self, surface, sim, win_x, win_y):
        card_w = 86
        card_h = 150
        
        # Centered positions relative to the 950x540 scaled window origin on screen
        capsuleCoods = [
            (win_x + 246 + 13, win_y + 37 + 17),   # EAST
            (win_x + 585 + 13, win_y + 37 + 17),  # SOUTH
            (win_x + 585 + 13, win_y + 340 + 17),  # WEST
            (win_x + 246 + 13, win_y + 340 + 17)    # NORTH
        ]
        
        header_labels = {0: "LEFT LANE", 1: "UP LANE", 2: "RIGHT LANE", 3: "DOWN LANE"}
        for i in range(noOfSignals):
            cx, cy = capsuleCoods[i]
            
            # Determine signal color and timer value for this simulation
            if i == sim.currentGreen:
                if sim.currentYellow == 1:
                    signal_color = COLOR_YELLOW
                    yellow_limit = 3.0 if sim.mode == 'fixed' else 2.0
                    timer_val = max(0, math.ceil(yellow_limit - sim.green_timer))
                else:
                    signal_color = COLOR_GREEN
                    if sim.mode == 'fixed':
                        timer_val = max(0, math.ceil(30.0 - sim.green_timer))
                    else:
                        timer_val = max(0, math.ceil(sim.current_allocated_green - sim.green_timer))
            else:
                signal_color = COLOR_RED
                positions_ahead = (i - sim.currentGreen) % noOfSignals
                if sim.mode == 'fixed':
                    current_remaining = max(0, math.ceil((3.0 if sim.currentYellow == 1 else 30.0) - sim.green_timer))
                    timer_val = current_remaining + (positions_ahead - 1) * 33
                else:
                    current_remaining = max(0, math.ceil((2.0 if sim.currentYellow == 1 else sim.current_allocated_green) - sim.green_timer))
                    timer_val = current_remaining + (positions_ahead - 1) * 17
            
            card = pygame.Surface((card_w, card_h), pygame.SRCALPHA)
            pygame.draw.rect(card, (0, 0, 0, 92), (5, 8, card_w - 6, card_h - 6), border_radius=12)
            pygame.draw.rect(card, (*COLOR_PANEL, 222), (0, 0, card_w, card_h), border_radius=12)
            pygame.draw.rect(card, (*COLOR_BORDER_STRONG, 180), (0, 0, card_w, card_h), 1, border_radius=12)
            
            # Header
            pygame.draw.circle(card, signal_color, (10, 21), 5)
            lbl_color = COLOR_TEXT if i == sim.currentGreen else COLOR_SECONDARY
            header_surf = self.fit_text(header_labels[i], 11, lbl_color, card_w - 24, True)
            card.blit(header_surf, (20, 12))
            
            # Timer
            timer_surf = self.fit_text(f"{timer_val} s", 20, signal_color, card_w - 14, True)
            card.blit(timer_surf, ((card_w - timer_surf.get_width()) // 2, 38))
            
            # Q/C Stats
            q_len = sum(1 for lane in range(3) for v in sim.vehicles[directionNumbers[i]][lane] if not v.crossed)
            c_count = sim.vehicles[directionNumbers[i]]['crossed']
            stats_surf = self.fit_text(f"Q: {q_len}  C: {c_count}", 11, COLOR_TEXT, card_w - 10)
            card.blit(stats_surf, ((card_w - stats_surf.get_width()) // 2, 68))
            
            # Signal Light Box
            box_w, box_h = 24, 38
            box_x = (card_w - box_w) // 2
            box_y = 86
            card.blit(self.signal_light_image(signal_color, (box_w, box_h)), (box_x, box_y))
            
            # Spawn block indicator on each card in comparison mode
            btn_x = 6
            btn_y = 118
            btn_w = card_w - 12
            btn_h = 24
            is_blocked = (self.blocked_spawn_direction == directionNumbers[i])
            
            btn_color = (239, 68, 68) if is_blocked else (33, 47, 60)
            pygame.draw.rect(card, btn_color, (btn_x, btn_y, btn_w, btn_h), border_radius=4)
            pygame.draw.rect(card, (255, 255, 255) if is_blocked else (70, 90, 105), (btn_x, btn_y, btn_w, btn_h), 1, border_radius=4)
            
            btn_text = "RESUME" if is_blocked else "BLOCK"
            text_color = (255, 255, 255) if is_blocked else COLOR_SECONDARY
            btn_font = self.ui_font(10, True)
            btn_surf = btn_font.render(btn_text, True, text_color)
            card.blit(btn_surf, (btn_x + (btn_w - btn_surf.get_width()) // 2, btn_y + (btn_h - btn_surf.get_height()) // 2))

            surface.blit(card, (cx, cy))

    def _show_comparison_results(self):
        """Compute final comparison metrics and store them for the results overlay."""
        def sim_avg_wait(sim):
            active_waits = [v.waiting_time for v in sim.all_vehicles if not v.crossed]
            recent = [r['wait'] for r in sim.completed_wait_records[-50:]]
            wt = active_waits + recent
            return sum(wt) / max(1, len(wt))

        crossed_ai = sum(self.ai_sim.vehicles[d]['crossed'] for d in directionNumbers.values())
        crossed_fixed = sum(self.fixed_sim.vehicles[d]['crossed'] for d in directionNumbers.values())
        avg_wait_ai = sim_avg_wait(self.ai_sim)
        avg_wait_fixed = sim_avg_wait(self.fixed_sim)
        elapsed = max(1.0, self.comparison_elapsed)
        tp_ai = crossed_ai / elapsed
        tp_fixed = crossed_fixed / elapsed

        # Per-direction breakdown
        per_dir = {}
        for d in directionNumbers.values():
            ai_c = self.ai_sim.vehicles[d]['crossed']
            fi_c = self.fixed_sim.vehicles[d]['crossed']
            ai_q = sum(1 for lane in range(3) for v in self.ai_sim.vehicles[d][lane] if not v.crossed)
            fi_q = sum(1 for lane in range(3) for v in self.fixed_sim.vehicles[d][lane] if not v.crossed)
            per_dir[d] = {'ai_crossed': ai_c, 'fixed_crossed': fi_c, 'ai_queue': ai_q, 'fixed_queue': fi_q}

        wait_improvement = ((avg_wait_fixed - avg_wait_ai) / max(0.1, avg_wait_fixed)) * 100 if avg_wait_fixed > 0 else 0.0
        throughput_improvement = ((tp_ai - tp_fixed) / max(0.001, tp_fixed)) * 100 if tp_fixed > 0 else 0.0

        self.comparison_results = {
            'crossed_ai': crossed_ai,
            'crossed_fixed': crossed_fixed,
            'avg_wait_ai': avg_wait_ai,
            'avg_wait_fixed': avg_wait_fixed,
            'throughput_ai': tp_ai,
            'throughput_fixed': tp_fixed,
            'elapsed': elapsed,
            'per_dir': per_dir,
            'wait_improvement': wait_improvement,
            'throughput_improvement': throughput_improvement,
        }
        self.paused = True
        print(f"[Comparison Results] AI crossed={crossed_ai}, Fixed crossed={crossed_fixed}, "
              f"Wait improvement={wait_improvement:.1f}%")

    def _exit_comparison_mode(self):
        """Clean up and return to main mode."""
        global currentGreen, nextGreen, currentYellow
        self.comparison_mode = False
        self.comparison_results = None
        self.comparison_elapsed = 0.0
        with simulation_lock:
            all_vehicles.clear()
            for direction in directionNumbers.values():
                for lane in range(3):
                    vehicles[direction][lane].clear()
                vehicles[direction]['crossed'] = 0
        completed_wait_records.clear()
        self.fixed_queues = {'right': 0, 'down': 0, 'left': 0, 'up': 0}
        self.fixed_crossed = 0
        self.fixed_total_wait = 0.0
        self.fixed_timer = 0.0
        self.fixed_current_green = 0
        self.fixed_current_yellow = 0
        self.fixed_avg_wait = 0.0
        initialize_signals()
        currentGreen = 0
        nextGreen = 1
        currentYellow = 0
        self.paused = False
        print("[Comparison Mode] Returned to Main Control Center")

    def draw_comparison_results(self):
        """Draw premium results overlay on top of comparison dashboard."""
        r = self.comparison_results
        if not r:
            return

        # Semi-transparent overlay
        overlay = pygame.Surface((UI_WIDTH, UI_HEIGHT), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 180))
        self.virtual_screen.blit(overlay, (0, 0))

        # Dialog card
        dlg_w, dlg_h = 900, 780
        dlg_x = (UI_WIDTH - dlg_w) // 2
        dlg_y = (UI_HEIGHT - dlg_h) // 2 - 10
        dlg = pygame.Surface((dlg_w, dlg_h), pygame.SRCALPHA)

        # Card background layers
        pygame.draw.rect(dlg, (0, 0, 0, 120), (6, 10, dlg_w - 6, dlg_h - 6), border_radius=16)
        pygame.draw.rect(dlg, (8, 18, 28, 250), (0, 0, dlg_w, dlg_h), border_radius=16)
        pygame.draw.rect(dlg, (0, 120, 180, 200), (0, 0, dlg_w, dlg_h), 1, border_radius=16)

        # Top accent bar
        pygame.draw.rect(dlg, COLOR_CYAN, (0, 0, dlg_w, 4), border_radius=2)

        # Fonts
        title_f = self.ui_font(22, True)
        sub_f = self.ui_font(14, True)
        label_f = self.ui_font(12, True)
        value_f = self.ui_font(18, True)
        big_f = self.ui_font(42, True)
        small_f = self.ui_font(11, False)
        dir_f = self.ui_font(13, True)
        dir_val_f = self.ui_font(13, True)

        # Title
        dlg.blit(title_f.render("COMPARISON RESULTS", True, COLOR_TEXT), (30, 22))
        elapsed_str = f"Duration: {int(r['elapsed'])}s"
        elapsed_surf = small_f.render(elapsed_str, True, COLOR_MUTED)
        dlg.blit(elapsed_surf, (dlg_w - 30 - elapsed_surf.get_width(), 28))

        # Winner banner
        wait_imp = r['wait_improvement']
        if wait_imp > 0:
            winner_text = "AI ADAPTIVE WINS"
            winner_color = COLOR_GREEN
            banner_bg = (10, 40, 18, 200)
        elif wait_imp < 0:
            winner_text = "FIXED TIMER WINS"
            winner_color = COLOR_RED
            banner_bg = (40, 10, 10, 200)
        else:
            winner_text = "TIE"
            winner_color = COLOR_YELLOW
            banner_bg = (40, 35, 8, 200)

        banner_rect = pygame.Rect(30, 60, dlg_w - 60, 72)
        pygame.draw.rect(dlg, banner_bg, banner_rect, border_radius=10)
        pygame.draw.rect(dlg, winner_color, banner_rect, 1, border_radius=10)
        pygame.draw.rect(dlg, winner_color, (30, 60, dlg_w - 60, 3), border_radius=2)

        winner_surf = big_f.render(winner_text, True, winner_color)
        dlg.blit(winner_surf, (banner_rect.centerx - winner_surf.get_width() // 2, banner_rect.centery - winner_surf.get_height() // 2))

        # Divider
        pygame.draw.line(dlg, (0, 100, 155, 120), (30, 148), (dlg_w - 30, 148), 1)

        # Column headers
        col_left = 30
        col_metric = 240
        col_fixed = 450
        col_ai = 650
        col_winner_x = 810

        header_y = 162
        dlg.blit(label_f.render("METRIC", True, COLOR_MUTED), (col_left, header_y))
        dlg.blit(label_f.render("FIXED TIMER", True, (239, 120, 120)), (col_fixed, header_y))
        dlg.blit(label_f.render("AI ADAPTIVE", True, (74, 240, 82)), (col_ai, header_y))
        dlg.blit(label_f.render("WINNER", True, COLOR_MUTED), (col_winner_x, header_y))
        pygame.draw.line(dlg, (0, 100, 155, 120), (30, 182), (dlg_w - 30, 182), 1)

        # Metric rows
        def draw_metric_row(label, fixed_val, ai_val, y, higher_is_better=True):
            # Row background (alternating)
            if ((y - 192) // 44) % 2 == 0:
                pygame.draw.rect(dlg, (12, 24, 34, 140), (24, y - 4, dlg_w - 48, 40), border_radius=5)

            dlg.blit(sub_f.render(label, True, (220, 235, 248)), (col_left, y + 6))

            fixed_surf = value_f.render(str(fixed_val), True, COLOR_TEXT)
            ai_surf = value_f.render(str(ai_val), True, COLOR_TEXT)
            dlg.blit(fixed_surf, (col_fixed, y + 4))
            dlg.blit(ai_surf, (col_ai, y + 4))

            # Winner indicator
            try:
                fv = float(fixed_val.split()[0]) if isinstance(fixed_val, str) else float(fixed_val)
                av = float(ai_val.split()[0]) if isinstance(ai_val, str) else float(ai_val)
            except (ValueError, IndexError):
                fv, av = 0, 0

            if higher_is_better:
                winner = "AI" if av > fv else ("Fixed" if fv > av else "Tie")
            else:
                winner = "AI" if av < fv else ("Fixed" if fv < av else "Tie")

            w_color = COLOR_GREEN if winner == "AI" else (COLOR_RED if winner == "Fixed" else COLOR_YELLOW)
            w_surf = dir_f.render(winner, True, w_color)
            pygame.draw.circle(dlg, w_color, (col_winner_x + 4, y + 16), 4)
            dlg.blit(w_surf, (col_winner_x + 14, y + 7))

        row_y = 192
        row_gap = 44
        draw_metric_row("Vehicles Crossed",
                        str(r['crossed_fixed']), str(r['crossed_ai']),
                        row_y, higher_is_better=True)
        draw_metric_row("Avg Wait Time",
                        f"{r['avg_wait_fixed']:.1f} s", f"{r['avg_wait_ai']:.1f} s",
                        row_y + row_gap, higher_is_better=False)
        draw_metric_row("Throughput",
                        f"{r['throughput_fixed']:.3f} v/s", f"{r['throughput_ai']:.3f} v/s",
                        row_y + row_gap * 2, higher_is_better=True)

        # Divider before per-direction
        sep_y = row_y + row_gap * 3 + 8
        pygame.draw.line(dlg, (0, 100, 155, 120), (30, sep_y), (dlg_w - 30, sep_y), 1)

        # Per-direction breakdown header
        dir_header_y = sep_y + 12
        dlg.blit(sub_f.render("PER-DIRECTION BREAKDOWN", True, COLOR_CYAN), (30, dir_header_y))

        # Direction column headers
        dir_col_y = dir_header_y + 28
        dlg.blit(label_f.render("DIRECTION", True, COLOR_MUTED), (col_left, dir_col_y))
        dlg.blit(label_f.render("FIXED CROSSED", True, (239, 120, 120)), (240, dir_col_y))
        dlg.blit(label_f.render("AI CROSSED", True, (74, 240, 82)), (420, dir_col_y))
        dlg.blit(label_f.render("FIXED QUEUE", True, (239, 120, 120)), (580, dir_col_y))
        dlg.blit(label_f.render("AI QUEUE", True, (74, 240, 82)), (730, dir_col_y))
        pygame.draw.line(dlg, (0, 100, 155, 80), (30, dir_col_y + 20), (dlg_w - 30, dir_col_y + 20), 1)

        # Direction rows
        dir_row_y = dir_col_y + 28
        dir_names = {'right': 'RIGHT  →', 'down': 'DOWN   ↓', 'left': 'LEFT   ←', 'up': 'UP     ↑'}
        for idx, d in enumerate(directionNumbers.values()):
            y = dir_row_y + idx * 36
            if idx % 2 == 0:
                pygame.draw.rect(dlg, (12, 24, 34, 140), (24, y - 4, dlg_w - 48, 32), border_radius=4)
            pd = r['per_dir'][d]
            dlg.blit(dir_f.render(dir_names.get(d, d.upper()), True, (220, 235, 248)), (col_left + 4, y + 4))
            dlg.blit(dir_val_f.render(str(pd['fixed_crossed']), True, COLOR_TEXT), (280, y + 4))
            dlg.blit(dir_val_f.render(str(pd['ai_crossed']), True, COLOR_TEXT), (460, y + 4))
            dlg.blit(dir_val_f.render(str(pd['fixed_queue']), True, COLOR_TEXT), (620, y + 4))
            dlg.blit(dir_val_f.render(str(pd['ai_queue']), True, COLOR_TEXT), (760, y + 4))

            # Mini winner dot
            c_winner = COLOR_GREEN if pd['ai_crossed'] > pd['fixed_crossed'] else (
                COLOR_RED if pd['fixed_crossed'] > pd['ai_crossed'] else COLOR_YELLOW)
            pygame.draw.circle(dlg, c_winner, (dlg_w - 40, y + 12), 4)

        # Improvement summary strip
        strip_y = dir_row_y + 4 * 36 + 12
        pygame.draw.rect(dlg, (6, 16, 24, 230), (30, strip_y, dlg_w - 60, 46), border_radius=8)
        pygame.draw.rect(dlg, (0, 100, 155, 140), (30, strip_y, dlg_w - 60, 46), 1, border_radius=8)

        imp_items = [
            (f"Wait: {abs(wait_imp):.1f}% {'better' if wait_imp >= 0 else 'worse'}",
             COLOR_GREEN if wait_imp >= 0 else COLOR_RED),
            (f"Throughput: {abs(r['throughput_improvement']):.1f}% {'better' if r['throughput_improvement'] >= 0 else 'worse'}",
             COLOR_GREEN if r['throughput_improvement'] >= 0 else COLOR_RED),
            (f"Crossed: {r['crossed_ai'] - r['crossed_fixed']:+d} vehicles",
             COLOR_GREEN if r['crossed_ai'] >= r['crossed_fixed'] else COLOR_RED),
        ]
        imp_x = 50
        for text, color in imp_items:
            pygame.draw.circle(dlg, color, (imp_x, strip_y + 23), 4)
            s = small_f.render(text, True, (210, 225, 240))
            dlg.blit(s, (imp_x + 10, strip_y + 15))
            imp_x += s.get_width() + 40

        # Close button parameters
        close_w, close_h = 240, 44
        close_x = (dlg_w - close_w) // 2
        close_y = dlg_h - 60

        # Performance summary text above close button
        summary_font = self.ui_font(18, True)
        pct_str = f"Wait Time {'Reduced' if wait_imp >= 0 else 'Increased'} by {abs(wait_imp):.1f}%"
        pct_surf = summary_font.render(pct_str, True, winner_color)
        dlg.blit(pct_surf, (dlg_w // 2 - pct_surf.get_width() // 2, close_y - 36))

        # Close button
        close_rect = pygame.Rect(close_x, close_y, close_w, close_h)
        pygame.draw.rect(dlg, (12, 35, 50), close_rect, border_radius=8)
        pygame.draw.rect(dlg, COLOR_CYAN, close_rect, 1, border_radius=8)
        close_surf = sub_f.render("CLOSE & RETURN", True, COLOR_CYAN)
        dlg.blit(close_surf, (close_x + (close_w - close_surf.get_width()) // 2,
                               close_y + (close_h - close_surf.get_height()) // 2))

        self.virtual_screen.blit(dlg, (dlg_x, dlg_y))

    def run(self):
        global simulationRunning, timeElapsed, currentGreen, currentYellow, nextGreen
        global last_prediction, last_phase_stats, last_all_predictions
        while simulationRunning:
            # Get virtual mouse position for hover checks
            mx, my = pygame.mouse.get_pos()
            virtual_x = 0
            virtual_y = 0
            if self.scale_width > 0 and self.scale_height > 0:
                virtual_x = int((mx - self.x_offset) * (UI_WIDTH / self.scale_width))
                virtual_y = int((my - self.y_offset) * (UI_HEIGHT / self.scale_height))
                
            if self.comparison_mode:
                # ---------------------------------------------
                # COMPARISON MODE DASHBOARD SCREEN (SIDE-BY-SIDE)
                # ---------------------------------------------
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        simulationRunning = False
                        pygame.quit()
                        return
                    elif event.type == pygame.VIDEORESIZE:
                        self.screen = pygame.display.set_mode((event.w, event.h), pygame.RESIZABLE)
                        self.recalculate_scale()
                    elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                        mx, my = event.pos
                        if self.scale_width > 0 and self.scale_height > 0:
                            virtual_x = int((mx - self.x_offset) * (UI_WIDTH / self.scale_width))
                            virtual_y = int((my - self.y_offset) * (UI_HEIGHT / self.scale_height))
                            
                            # Handle Back button on comparison dashboard
                            back_rect = pygame.Rect(30, 12, 140, 36)
                            if back_rect.collidepoint(virtual_x, virtual_y):
                                if self.comparison_results is not None:
                                    # Results dialog is showing — close it and return
                                    self._exit_comparison_mode()
                                    continue
                                # Compute results and show dialog
                                self._show_comparison_results()
                                continue

                             # Handle click on comparison card spawn block buttons
                            fixed_coods = [
                                (30 + 246 + 13, 80 + 37 + 17),
                                (30 + 585 + 13, 80 + 37 + 17),
                                (30 + 585 + 13, 80 + 340 + 17),
                                (30 + 246 + 13, 80 + 340 + 17)
                            ]
                            ai_coods = [
                                (1020 + 246 + 13, 80 + 37 + 17),
                                (1020 + 585 + 13, 80 + 37 + 17),
                                (1020 + 585 + 13, 80 + 340 + 17),
                                (1020 + 246 + 13, 80 + 340 + 17)
                            ]
                            clicked_block_btn = False
                            for idx in range(noOfSignals):
                                for cx, cy in [fixed_coods[idx], ai_coods[idx]]:
                                    btn_rect = pygame.Rect(cx + 6, cy + 118, 86 - 12, 24)
                                    if btn_rect.collidepoint(virtual_x, virtual_y):
                                        target_dir = directionNumbers[idx]
                                        if self.blocked_spawn_direction == target_dir:
                                            self.blocked_spawn_direction = None
                                            print(f"[Comparison Spawn Control] Unblocked spawning on {target_dir}")
                                        else:
                                            self.blocked_spawn_direction = target_dir
                                            print(f"[Comparison Spawn Control] Blocked spawning on {target_dir}")
                                        clicked_block_btn = True
                                        break
                                if clicked_block_btn:
                                    break

                            # Handle results dialog Close button
                            if self.comparison_results is not None:
                                dlg_w, dlg_h = 900, 780
                                dlg_x = (UI_WIDTH - dlg_w) // 2
                                dlg_y = (UI_HEIGHT - dlg_h) // 2 - 10
                                close_w, close_h = 240, 44
                                abs_close_x = dlg_x + (dlg_w - close_w) // 2
                                abs_close_y = dlg_y + dlg_h - 60
                                close_rect = pygame.Rect(abs_close_x, abs_close_y, close_w, close_h)
                                if close_rect.collidepoint(virtual_x, virtual_y):
                                    self._exit_comparison_mode()
                                    continue

                # Step compare simulations
                if not self.paused:
                    dt = min(0.1, clock.get_time() / 1000.0)
                    if not hasattr(self, 'comparison_accumulator'):
                        self.comparison_accumulator = 0.0
                    self.comparison_accumulator += dt
                    
                    step_size = 1.0 / FPS
                    while self.comparison_accumulator >= step_size:
                        self.comparison_accumulator -= step_size
                        self.comparison_elapsed += step_size
                        
                        # Spawn vehicles using standard spawn logic into BOTH simulation states
                        self.comparison_spawn_timer -= step_size
                        if self.comparison_spawn_timer <= 0:
                            vehicle_class = random.choices(
                                list(vehicleSpawnWeights.keys()),
                                weights=list(vehicleSpawnWeights.values()),
                                k=1
                            )[0]
                            preset = self.active_preset
                            if preset == 'Morning':
                                dir_weights = {'right': 10, 'down': 70, 'left': 10, 'up': 10}
                            else:
                                dir_weights = {'right': 25, 'down': 25, 'left': 25, 'up': 25}
                            direction = random.choices(
                                list(dir_weights.keys()),
                                weights=list(dir_weights.values()),
                                k=1
                            )[0]
                            direction_number = next(idx for idx, val in directionNumbers.items() if val == direction)
                            lane_number = random.choice(spawnableLanes[direction])
                            if vehicle_class in ('bike_blue', 'bike_red'):
                                lane_number = spawnableLanes[direction][0]
                            
                            turn_direction = None
                            if (
                                lane_number in turnableLanes[direction]
                                and vehicle_class in turnEligibleVehicles
                                and random.random() < 0.28
                            ):
                                turn_direction = 'right'
                                
                            if self.blocked_spawn_direction != direction:
                                # Spawn same vehicle in BOTH sim instances
                                Vehicle(lane_number, vehicle_class, direction_number, direction, turn_direction, sim=self.ai_sim)
                                Vehicle(lane_number, vehicle_class, direction_number, direction, turn_direction, sim=self.fixed_sim)
                            
                            self.comparison_spawn_timer = 0.18 if len(self.ai_sim.all_vehicles) < 8 else random.uniform(spawnIntervalMin, spawnIntervalMax)

                        # Step signals
                        self.step_fixed_sim_signals(self.fixed_sim)
                        self.step_ai_sim_signals(self.ai_sim)
                        
                        # Step AI sim vehicles
                        for direction in directionNumbers.values():
                            for lane in range(3):
                                for vehicle in list(self.ai_sim.vehicles[direction][lane]):
                                    vehicle.move()
                                    
                        # Step Fixed sim vehicles
                        for direction in directionNumbers.values():
                            for lane in range(3):
                                for vehicle in list(self.fixed_sim.vehicles[direction][lane]):
                                    vehicle.move()

                        # Accumulate fixed waiting times
                        for d in directionNumbers.values():
                            q_count = sum(1 for lane in range(3) for v in self.fixed_sim.vehicles[d][lane] if not v.crossed)
                            self.fixed_sim.total_wait_time += (q_count * step_size)
                        
                # Update vehicles and render onto comparison surfaces
                self.ai_surface.blit(self.map_texture, (0, 0))
                self.fixed_surface.blit(self.map_texture, (0, 0))
                
                # Render AI
                for direction in directionNumbers.values():
                    for lane in range(3):
                        for vehicle in list(self.ai_sim.vehicles[direction][lane]):
                            vehicle.render(self.ai_surface)
                
                # Render Fixed
                for direction in directionNumbers.values():
                    for lane in range(3):
                        for vehicle in list(self.fixed_sim.vehicles[direction][lane]):
                            vehicle.render(self.fixed_surface)

                # Draw to virtual screen
                self.virtual_screen.fill(COLOR_BG)
                
                scaled_fixed = pygame.transform.scale(self.fixed_surface, (950, 540))
                self.virtual_screen.blit(scaled_fixed, (30, 80))
                scaled_ai = pygame.transform.scale(self.ai_surface, (950, 540))
                self.virtual_screen.blit(scaled_ai, (1020, 80))
                
                # Draw sharp, full-size signal cards directly on self.virtual_screen (aligned to roads)
                self.draw_cards_for_sim(self.virtual_screen, self.fixed_sim, 30, 80)
                self.draw_cards_for_sim(self.virtual_screen, self.ai_sim, 1020, 80)
                
                # Box borders
                pygame.draw.rect(self.virtual_screen, (239, 68, 68), (30, 80, 950, 540), 2, border_radius=6)
                pygame.draw.rect(self.virtual_screen, (74, 240, 82), (1020, 80, 950, 540), 2, border_radius=6)
                
                # Labels
                label_font = self.ui_font(14, True)
                self.virtual_screen.blit(label_font.render("FIXED TIMER SIMULATION", True, (239, 68, 68)), (45, 95))
                self.virtual_screen.blit(label_font.render("AI ADAPTIVE SIMULATION", True, (74, 240, 82)), (1035, 95))
                
                # Compute stats
                def get_sim_avg_wait(sim):
                    active_waits = [v.waiting_time for v in sim.all_vehicles if not v.crossed]
                    recent_completed_waits = [record['wait'] for record in sim.completed_wait_records[-50:]]
                    wait_times = active_waits + recent_completed_waits
                    return sum(wait_times) / max(1, len(wait_times))
                
                avg_wait_fixed = get_sim_avg_wait(self.fixed_sim)
                avg_wait_ai = get_sim_avg_wait(self.ai_sim)
                
                crossed_fixed = sum(self.fixed_sim.vehicles[d]['crossed'] for d in directionNumbers.values())
                crossed_ai = sum(self.ai_sim.vehicles[d]['crossed'] for d in directionNumbers.values())
                
                stat_font = self.ui_font(12, True)
                self.virtual_screen.blit(stat_font.render(f"Avg Wait: {avg_wait_fixed:.1f}s   Crossed: {crossed_fixed}", True, (244, 248, 250)), (45, 120))
                self.virtual_screen.blit(stat_font.render(f"Avg Wait: {avg_wait_ai:.1f}s   Crossed: {crossed_ai}", True, (244, 248, 250)), (1035, 120))

                # Top header bar
                pygame.draw.rect(self.virtual_screen, (*COLOR_BG_ALT, 248), (0, 0, UI_WIDTH, 60))
                pygame.draw.line(self.virtual_screen, (*COLOR_BORDER_STRONG, 150), (0, 59), (UI_WIDTH, 59), 1)
                
                title_surf = self.titleFont.render("SIDE-BY-SIDE SIMULATION COMPARISON", True, COLOR_TEXT)
                self.virtual_screen.blit(title_surf, (180, 12))
                
                # Back button
                back_rect = pygame.Rect(30, 12, 140, 36)
                self.draw_button(self.virtual_screen, "← Back", back_rect, False, COLOR_CYAN)
                
                # Update history lists for graph
                if not self.paused:
                    self.comparison_history_timer += 1
                    if self.comparison_history_timer >= int(FPS * 0.5):
                        self.comparison_history_timer = 0
                        self.comp_ai_history.append(avg_wait_ai)
                        self.comp_fixed_history.append(avg_wait_fixed)
                        if len(self.comp_ai_history) > 50: self.comp_ai_history.pop(0)
                        if len(self.comp_fixed_history) > 50: self.comp_fixed_history.pop(0)
                
                # Draw Comparison Graph at bottom-left
                graph_rect = pygame.Rect(30, 640, 1480, 330)
                pygame.draw.rect(self.virtual_screen, (*COLOR_PANEL, 222), graph_rect, border_radius=12)
                pygame.draw.rect(self.virtual_screen, (*COLOR_BORDER_STRONG, 180), graph_rect, 1, border_radius=12)
                self.virtual_screen.blit(label_font.render("AVERAGE WAIT TIME COMPARISON TREND", True, COLOR_TEXT), (45, 655))
                
                # Draw Legend on Graph
                # AI Series
                pygame.draw.circle(self.virtual_screen, (74, 240, 82), (1170, 663), 5)
                self.virtual_screen.blit(self.ui_font(12, True).render("AI Adaptive", True, COLOR_TEXT), (1182, 655))
                # Fixed Series
                pygame.draw.circle(self.virtual_screen, (239, 68, 68), (1310, 663), 5)
                self.virtual_screen.blit(self.ui_font(12, True).render("Fixed Timer", True, COLOR_TEXT), (1322, 655))
                
                # Axes and Gridlines
                chart_x, chart_y = 90, 690
                chart_w, chart_h = 1340, 240
                
                # Chart bg — very dark, subtle border (same as main panel)
                pygame.draw.rect(self.virtual_screen, (3, 9, 15), (chart_x - 1, chart_y - 1, chart_w + 2, chart_h + 2), border_radius=3)
                pygame.draw.rect(self.virtual_screen, (5, 14, 20), (chart_x, chart_y, chart_w, chart_h))
                
                # Determine max value for Y-axis scaling
                combined_histories = self.comp_fixed_history + self.comp_ai_history
                highest = max(combined_histories + [60.0])
                display_max = max(60.0, math.ceil((highest * 1.1) / 20.0) * 20.0)
                
                GRID_C  = (22, 38, 50)   # horizontal grid line color
                AXIS_C  = (70, 95, 112)  # axis / tick color
                LABEL_C = (130, 155, 170)  # axis number color
                
                # Y-axis: horizontal dashed grid lines
                for yi in range(6):  # 0, 20, 40 ... display_max
                    v = display_max * yi / 5
                    gy = chart_y + chart_h - int(v * chart_h / display_max)
                    # dashed line
                    x = chart_x
                    while x < chart_x + chart_w:
                        ex = min(x + 5, chart_x + chart_w)
                        pygame.draw.line(self.virtual_screen, GRID_C, (x, gy), (ex, gy), 1)
                        x += 9
                    # tick + label
                    pygame.draw.line(self.virtual_screen, AXIS_C, (chart_x - 4, gy), (chart_x, gy), 1)
                    lbl = label_font.render(str(int(v)), True, LABEL_C)
                    self.virtual_screen.blit(lbl, (chart_x - lbl.get_width() - 5, gy - lbl.get_height() // 2))
                
                # X-axis tick labels
                for lv in [0, 10, 20, 30, 40, 50]:
                    gx = chart_x + int(lv * chart_w / 50)
                    pygame.draw.line(self.virtual_screen, AXIS_C, (gx, chart_y + chart_h), (gx, chart_y + chart_h + 4), 1)
                    xl = label_font.render(str(lv), True, LABEL_C)
                    self.virtual_screen.blit(xl, (gx - xl.get_width() // 2, chart_y + chart_h + 5))
                
                # Axis lines
                pygame.draw.line(self.virtual_screen, AXIS_C, (chart_x, chart_y), (chart_x, chart_y + chart_h), 1)
                pygame.draw.line(self.virtual_screen, AXIS_C, (chart_x, chart_y + chart_h), (chart_x + chart_w, chart_y + chart_h), 1)
                
                def pts_from_comp(history):
                    if not history:
                        return []
                    n = 50
                    hist_slice = history[-50:]
                    return [(chart_x + int(i * chart_w / n),
                             chart_y + chart_h - int(max(0, min(display_max, v)) * chart_h / display_max))
                            for i, v in enumerate(hist_slice)]
                
                def draw_comp_series(history, color):
                    pts = pts_from_comp(history)
                    if len(pts) < 1: return
                    
                    # Draw dots at every point
                    for px, py in pts:
                        pygame.draw.circle(self.virtual_screen, (4, 10, 18), (px, py), 5)
                        pygame.draw.circle(self.virtual_screen, color, (px, py), 3)
                        
                    # Connect with line only when we have enough points (same as main panel: len(pts) >= 15)
                    if len(pts) >= 15:
                        # Area fill under the line (using transparency)
                        fill_surf = pygame.Surface((UI_WIDTH, UI_HEIGHT), pygame.SRCALPHA)
                        poly_points = [(chart_x, chart_y + chart_h)] + pts + [(pts[-1][0], chart_y + chart_h)]
                        pygame.draw.polygon(fill_surf, (*color, 25), poly_points)
                        self.virtual_screen.blit(fill_surf, (0, 0))
                        
                        pygame.draw.lines(self.virtual_screen, color, False, pts, 2)
                        
                    # Highlight newest point
                    px, py = pts[-1]
                    pygame.draw.circle(self.virtual_screen, (4, 10, 18), (px, py), 7)
                    pygame.draw.circle(self.virtual_screen, color, (px, py), 5)
                
                draw_comp_series(self.comp_fixed_history, (239, 68, 68))
                draw_comp_series(self.comp_ai_history, (74, 240, 82))
                
                # Current-value pill labels anchored just inside the right edge (same as main panel)
                def tail_pill_comp(history, color):
                    pts = pts_from_comp(history)
                    if not history or not pts:
                        return
                    surf = self.ui_font(14, True).render(f"{history[-1]:.1f}s", True, color)
                    lx = min(pts[-1][0] + 5, chart_x + chart_w - surf.get_width() - 5)
                    ly = max(chart_y + 2, min(chart_y + chart_h - surf.get_height() - 3,
                                              pts[-1][1] - surf.get_height() // 2))
                    bg = pygame.Rect(lx - 3, ly - 2, surf.get_width() + 6, surf.get_height() + 3)
                    pygame.draw.rect(self.virtual_screen, (4, 9, 16, 230), bg, border_radius=3)
                    pygame.draw.rect(self.virtual_screen, color, bg, 1, border_radius=3)
                    self.virtual_screen.blit(surf, (lx, ly))
                
                tail_pill_comp(self.comp_fixed_history, (239, 68, 68))
                tail_pill_comp(self.comp_ai_history, (74, 240, 82))
                
                # Draw KPI Card on bottom-right
                kpi_rect = pygame.Rect(1530, 640, 440, 330)
                pygame.draw.rect(self.virtual_screen, (*COLOR_PANEL, 222), kpi_rect, border_radius=12)
                pygame.draw.rect(self.virtual_screen, (*COLOR_BORDER_STRONG, 180), kpi_rect, 1, border_radius=12)
                pygame.draw.rect(self.virtual_screen, COLOR_GREEN, (1530, 640, 440, 4), border_radius=2)
                
                self.virtual_screen.blit(label_font.render("AI EFFICIENCY PERFORMANCE", True, COLOR_TEXT), (1545, 655))
                
                if avg_wait_fixed > 0:
                    imp = ((avg_wait_fixed - avg_wait_ai) / avg_wait_fixed) * 100
                else:
                    imp = 0.0
                
                stat_surf = self.ui_font(48, True).render(f"{abs(imp):.1f}%", True, COLOR_GREEN if imp >= 0 else (239, 68, 68))
                self.virtual_screen.blit(stat_surf, (1545, 710))
                
                status_text = "AI BEATS FIXED BY" if imp >= 0 else "FIXED BEATS AI BY"
                self.virtual_screen.blit(self.ui_font(13, True).render(status_text, True, COLOR_SECONDARY), (1545, 680))
                
                desc_font = self.ui_font(12, False)
                desc_text = "AI Adaptive agent optimizes signal phases in real-time,"
                desc_text2 = "reducing wait time and preventing queue backups."
                self.virtual_screen.blit(desc_font.render(desc_text, True, COLOR_MUTED), (1545, 800))
                self.virtual_screen.blit(desc_font.render(desc_text2, True, COLOR_MUTED), (1545, 820))
                
                # Check for hover on comparison cards
                tooltip_text = None
                tooltip_rect = None
                card_w = 86
                card_h = 150
                # Fixed Sim cards
                fixed_coods = [
                    (30 + 246 + 13, 80 + 37 + 17),
                    (30 + 585 + 13, 80 + 37 + 17),
                    (30 + 585 + 13, 80 + 340 + 17),
                    (30 + 246 + 13, 80 + 340 + 17)
                ]
                # AI Sim cards
                ai_coods = [
                    (1020 + 246 + 13, 80 + 37 + 17),
                    (1020 + 585 + 13, 80 + 37 + 17),
                    (1020 + 585 + 13, 80 + 340 + 17),
                    (1020 + 246 + 13, 80 + 340 + 17)
                ]
                
                for idx in range(noOfSignals):
                    for cx, cy in [fixed_coods[idx], ai_coods[idx]]:
                        btn_rect = pygame.Rect(cx + 6, cy + 118, card_w - 12, 24)
                        if btn_rect.collidepoint(virtual_x, virtual_y):
                            target_dir = directionNumbers[idx]
                            if self.blocked_spawn_direction == target_dir:
                                tooltip_text = "CLICK TO RESUME CARS SPAWNING"
                            else:
                                tooltip_text = "CLICK TO STOP CARS FROM SPAWNING"
                            tooltip_rect = btn_rect
                            break
                    if tooltip_text:
                        break
                
                if tooltip_text and tooltip_rect:
                    tx = tooltip_rect.centerx
                    ty = tooltip_rect.top - 12
                    t_font = self.ui_font(11, True)
                    t_surf = t_font.render(tooltip_text, True, COLOR_TEXT)
                    pad_x, pad_y = 10, 6
                    bg_w = t_surf.get_width() + pad_x * 2
                    bg_h = t_surf.get_height() + pad_y * 2
                    bg_x = max(10, min(tx - bg_w // 2, UI_WIDTH - bg_w - 10))
                    bg_y = max(10, ty - bg_h)
                    pygame.draw.rect(self.virtual_screen, (0, 0, 0, 150), (bg_x + 2, bg_y + 3, bg_w, bg_h), border_radius=6)
                    pygame.draw.rect(self.virtual_screen, (6, 18, 28, 245), (bg_x, bg_y, bg_w, bg_h), border_radius=6)
                    pygame.draw.rect(self.virtual_screen, COLOR_CYAN, (bg_x, bg_y, bg_w, bg_h), 1, border_radius=6)
                    self.virtual_screen.blit(t_surf, (bg_x + pad_x, bg_y + pad_y))
                
                # Draw results overlay if showing
                if self.comparison_results is not None:
                    self.draw_comparison_results()
                
                # Render virtual screen
                self.screen.fill(COLOR_BG)
                scaled_surf = pygame.transform.smoothscale(self.virtual_screen, (self.scale_width, self.scale_height))
                self.screen.blit(scaled_surf, (self.x_offset, self.y_offset))
                pygame.display.update()
                clock.tick(FPS)
                continue

            if not self.paused or self.single_step:
                self.step_fixed_simulation()
            
            # Dynamic chart history updates
            if not self.paused:
                if not hasattr(self, 'history_timer'):
                    self.history_timer = 0
                self.history_timer += 1
                if self.history_timer >= int(FPS * 0.5):   # Every 0.5 second
                    self.history_timer = 0
                    metrics = collect_dashboard_metrics()
                    self.ai_wait_history.append(metrics['avg_wait_time'])
                    self.fixed_wait_history.append(self.fixed_avg_wait)
                    if len(self.ai_wait_history) > 50:
                        self.ai_wait_history.pop(0)
                    if len(self.fixed_wait_history) > 50:
                        self.fixed_wait_history.pop(0)
                        
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    simulationRunning = False
                    pygame.quit()
                    return
                elif event.type == pygame.VIDEORESIZE:
                    self.screen = pygame.display.set_mode((event.w, event.h), pygame.RESIZABLE)
                    self.recalculate_scale()
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    mx, my = event.pos
                    if self.scale_width > 0 and self.scale_height > 0:
                        virtual_x = int((mx - self.x_offset) * (UI_WIDTH / self.scale_width))
                        virtual_y = int((my - self.y_offset) * (UI_HEIGHT / self.scale_height))
                        
                        if self.comparison_mode:
                            # Handle Back button on comparison dashboard
                            back_rect = pygame.Rect(20, 12, 140, 36)
                            if back_rect.collidepoint(virtual_x, virtual_y):
                                self.comparison_mode = False
                                # Reset AI simulation (main) so it starts clean
                                with simulation_lock:
                                    all_vehicles.clear()
                                    for direction in directionNumbers.values():
                                        for lane in range(3):
                                            vehicles[direction][lane].clear()
                                        vehicles[direction]['crossed'] = 0
                                completed_wait_records.clear()
                                self.fixed_queues = {'right': 0, 'down': 0, 'left': 0, 'up': 0}
                                self.fixed_crossed = 0
                                self.fixed_total_wait = 0.0
                                self.fixed_timer = 0.0
                                self.fixed_current_green = 0
                                self.fixed_current_yellow = 0
                                self.fixed_avg_wait = 0.0
                                initialize_signals()
                                currentGreen = 0
                                nextGreen = 1
                                currentYellow = 0
                                print("[Comparison Mode] Returned to Main Control Center")
                            continue
                        
                        # Define the clickable button bounds on the right sidebar panel.
                        right_panel_x = RIGHT_PANEL_X
                        right_panel_y = RIGHT_STACK_TOP
                        
                        # 2 Presets
                        preset_rects = {}
                        presets_list = [
                            ('Normal', 'Normal'),
                            ('Morning', 'Rush')
                        ]
                        btn_w = 162
                        btn_h = 32
                        for idx, (internal_name, display_name) in enumerate(presets_list):
                            x = right_panel_x + 16 + idx * (btn_w + 8)
                            preset_rects[internal_name] = pygame.Rect(x, right_panel_y + 48, btn_w, btn_h)

                        for name, rect in preset_rects.items():
                            if rect.collidepoint(virtual_x, virtual_y):
                                self.active_preset = name
                                Vehicle.active_preset = name
                                print(f"[Preset Activated] {name}")

                        # Simulation controls
                        ctrl_y = 122
                        ctrl_btn_w = 104
                        ctrl_btn_h = 32
                        control_rects = {
                            'Pause': pygame.Rect(right_panel_x + 16, right_panel_y + ctrl_y, ctrl_btn_w, ctrl_btn_h),
                            'Step':  pygame.Rect(right_panel_x + 16 + ctrl_btn_w + 8, right_panel_y + ctrl_y, ctrl_btn_w, ctrl_btn_h),
                            'Reset': pygame.Rect(right_panel_x + 16 + (ctrl_btn_w + 8) * 2, right_panel_y + ctrl_y, ctrl_btn_w, ctrl_btn_h),
                        }
                        
                        if control_rects['Pause'].collidepoint(virtual_x, virtual_y):
                            self.paused = not self.paused
                            print(f"[Simulation] {'Paused' if self.paused else 'Resumed'}")
                        elif control_rects['Step'].collidepoint(virtual_x, virtual_y):
                            if self.paused:
                                self.single_step = True
                                print("[Simulation] Single Step Frame")
                        elif control_rects['Reset'].collidepoint(virtual_x, virtual_y):
                            timeElapsed = 0
                            
                            # Reset AI simulation
                            with simulation_lock:
                                all_vehicles.clear()
                                for direction in directionNumbers.values():
                                    for lane in range(3):
                                        vehicles[direction][lane].clear()
                                    vehicles[direction]['crossed'] = 0
                                outcome_records.clear()
                            completed_wait_records.clear()
                            
                            # Reset Q-learning agent state
                            q_learning_agent.q_table.clear()
                            q_learning_agent.epsilon = 0.3
                            
                            # Reset fixed timer simulation
                            self.fixed_queues = {'right': 0, 'down': 0, 'left': 0, 'up': 0}
                            self.fixed_crossed = 0
                            self.fixed_total_wait = 0.0
                            self.fixed_timer = 0.0
                            self.fixed_current_green = 0
                            self.fixed_current_yellow = 0
                            self.fixed_avg_wait = 0.0
                            if hasattr(self, 'fixed_drain_timer'):
                                self.fixed_drain_timer = 0.0
                            if hasattr(self, 'fixed_drain_accumulator'):
                                self.fixed_drain_accumulator = 0.0
                            
                            self.fixed_wait_history.clear()
                            self.fixed_wait_history = [0.0, 0.0]
                            self.ai_wait_history.clear()
                            self.ai_wait_history = [0.0, 0.0]
                            
                            global last_training_sample_count
                            last_training_sample_count = 0
                            
                            initialize_signals()
                            currentGreen = 0
                            nextGreen = 1
                            currentYellow = 0
                            self.paused = False
                            self.single_step = False
                            
                            # Reset predictions
                            last_prediction = {
                                'direction': directionNumbers[0],
                                'green_time': defaultGreen,
                                'cluster': 'medium',
                                'vehicles': 0,
                                'model': 'Hierarchical Ensemble',
                                'priority': 'Normal'
                            }
                            last_all_predictions = {
                                'regression': defaultGreen,
                                'regression_raw': defaultGreen,
                                'neural_network': defaultGreen,
                                'neural_network_raw': defaultGreen,
                                'hybrid': defaultGreen,
                                'hybrid_raw': defaultGreen,
                                'scale_factor': 1.0,
                                'cluster': 'medium'
                            }
                            self.last_all_predictions = last_all_predictions
                            last_phase_stats = {
                                'throughput': 0,
                                'leftover': 0,
                                'others_total': 0,
                                'avg_wait': 0.0,
                                'reward': 0.0,
                                'target': defaultGreen,
                                'released_early': False
                            }
                            print("[Simulation] Reset Complete — All state cleared")

                        # Compare Mode click handler
                        compare_rect = pygame.Rect(right_panel_x + 16, right_panel_y + 164, 330, ctrl_btn_h)
                        if compare_rect.collidepoint(virtual_x, virtual_y):
                            self.comparison_mode = True
                            self.paused = False
                            self.blocked_spawn_direction = None
                            
                            # Initialize sim states
                            self.ai_sim = SimState('ai')
                            self.fixed_sim = SimState('fixed')
                            
                            # Force-retrain models from current outcome data to flush stale weights
                            with simulation_lock:
                                completed = [r for r in outcome_records if r['label'] is not None]
                            if len(completed) >= 10:
                                X_retrain = np.array([r['features'] for r in completed[-100:]])
                                y_retrain = np.array([r['label'] for r in completed[-100:]])
                                try:
                                    regression_model.fit(X_retrain, y_retrain)
                                    neural_network_model.fit(X_retrain, y_retrain)
                                    clustering_model.fit(X_retrain)
                                    print(f"[Comparison Mode] Force-retrained models on {len(completed)} outcome samples")
                                except Exception as e:
                                    print(f"[Comparison Mode] Retrain warning: {e}")
                            
                            self.comp_ai_history = [0.0, 0.0]
                            self.comp_fixed_history = [0.0, 0.0]
                            self.comparison_history_timer = 0
                            self.comparison_spawn_timer = 0.0
                            print("[Comparison Mode] Started side-by-side comparison screen")
                            continue
                            
                        # Click on signal card spawn block buttons
                        card_w = 112
                        card_h = 185
                        def clamp_card_local(x_pos, y_pos):
                            return (
                                max(MAP_X + 12, min(x_pos, MAP_X + MAP_W - card_w - 12)),
                                max(MAP_Y + 12, min(y_pos, MAP_Y + MAP_H - card_h - 12))
                            )
                        capsuleCoods = [
                            clamp_card_local(490, 200),  # EAST
                            clamp_card_local(985, 200),  # SOUTH
                            clamp_card_local(985, 630),  # WEST
                            clamp_card_local(490, 630)   # NORTH
                        ]
                        for idx in range(noOfSignals):
                            cx, cy = capsuleCoods[idx]
                            btn_rect = pygame.Rect(cx + 8, cy + 150, card_w - 16, 26)
                            if btn_rect.collidepoint(virtual_x, virtual_y):
                                target_dir = directionNumbers[idx]
                                if self.blocked_spawn_direction == target_dir:
                                    self.blocked_spawn_direction = None
                                    print(f"[Spawn Control] Unblocked spawning on {target_dir}")
                                else:
                                    self.blocked_spawn_direction = target_dir
                                    print(f"[Spawn Control] Blocked spawning on {target_dir} (1 at a time)")

            # --- MAP / TRAFFIC LAYER ---
            self.virtual_screen.fill(COLOR_BG)
            self.world_screen.blit(self.map_texture, (0, 0))

            signal_states = []
            for i in range(noOfSignals):
                if i == currentGreen:
                    if currentYellow == 1:
                        signal_color = COLOR_YELLOW
                        timer_val = signals[i].yellow
                    else:
                        signal_color = COLOR_GREEN
                        timer_val = signals[i].green
                else:
                    signal_color = COLOR_RED
                    timer_val = signals[i].red

                signal_states.append((i, signal_color, timer_val))



            # Move and render vehicles
            for direction in directionNumbers.values():
                for lane in range(3):
                    for vehicle in list(vehicles[direction][lane]):
                        vehicle.render(self.world_screen)
                        if not self.paused or self.single_step:
                            vehicle.move()

            if self.single_step:
                self.single_step = False

            self.blit_center_map()
            
            # Draw solid cockpit background for left sidebar areas (exposing horizontal road corridor)
            pygame.draw.rect(self.virtual_screen, COLOR_BG, (0, 0, 480, 275))
            pygame.draw.rect(self.virtual_screen, COLOR_BG, (0, 695, 492, 1000 - 695))
            
            pygame.draw.rect(self.virtual_screen, (*COLOR_BORDER_STRONG, 150), (MAP_X, MAP_Y, MAP_W, MAP_H), 1, border_radius=4)
            self.draw_right_sidebar_background()

            # --- TOP STATUS BAR ---
            if TOP_BAR_HEIGHT > 0:
                top_bar = pygame.Surface((UI_WIDTH, TOP_BAR_HEIGHT), pygame.SRCALPHA)
                pygame.draw.rect(top_bar, (*COLOR_BG_ALT, 248), (0, 0, UI_WIDTH, TOP_BAR_HEIGHT))
                pygame.draw.line(top_bar, (*COLOR_BORDER_STRONG, 150), (0, TOP_BAR_HEIGHT - 1), (UI_WIDTH, TOP_BAR_HEIGHT - 1), 1)

                pygame.draw.rect(top_bar, COLOR_SECONDARY, (18, 22, 5, 24), border_radius=1)
                pygame.draw.rect(top_bar, COLOR_SECONDARY, (27, 14, 5, 32), border_radius=1)
                pygame.draw.rect(top_bar, COLOR_SECONDARY, (36, 28, 5, 18), border_radius=1)
                pygame.draw.line(top_bar, COLOR_SECONDARY, (14, 46), (45, 46), 2)

                title_surf = self.titleFont.render("SMART CITY TRAFFIC AI CONTROL CENTER", True, COLOR_TEXT)
                top_bar.blit(title_surf, (58, 8))
                sub_surf = self.smallFont.render("Enhanced Adaptive Traffic Signal Simulation", True, COLOR_SECONDARY)
                top_bar.blit(sub_surf, (58, 38))

                from datetime import datetime
                date_surf = self.labelFont.render(datetime.now().strftime("%d %b %Y"), True, COLOR_TEXT)
                time_surf = self.labelFont.render(datetime.now().strftime("%I:%M:%S %p"), True, COLOR_TEXT)
                top_bar.blit(date_surf, (UI_WIDTH - 330, 22))
                pygame.draw.line(top_bar, (*COLOR_BORDER_STRONG, 130), (UI_WIDTH - 246, 15), (UI_WIDTH - 246, 45), 1)
                top_bar.blit(time_surf, (UI_WIDTH - 232, 22))
                pygame.draw.line(top_bar, (*COLOR_BORDER_STRONG, 130), (UI_WIDTH - 128, 15), (UI_WIDTH - 128, 45), 1)
                status_text = self.labelFont.render("SYSTEM ONLINE", True, COLOR_GREEN)
                pygame.draw.circle(top_bar, COLOR_GREEN, (UI_WIDTH - 108, 30), 5)
                top_bar.blit(status_text, (UI_WIDTH - 94, 22))

            # Draw floating signal cards only inside green safe zones of the center map.
            card_w = 112
            card_h = 185
            
            def clamp_card(x_pos, y_pos):
                return (
                    max(MAP_X + 12, min(x_pos, MAP_X + MAP_W - card_w - 12)),
                    max(MAP_Y + 12, min(y_pos, MAP_Y + MAP_H - card_h - 12))
                )
            
            capsuleCoods = [
                clamp_card(490, 180),  # EAST
                clamp_card(985, 180),  # SOUTH
                clamp_card(985, 630),  # WEST
                clamp_card(495, 630)   # NORTH
            ]

            header_labels = {0: "LEFT LANE", 1: "UP LANE", 2: "RIGHT LANE", 3: "DOWN LANE"}
            for i, signal_color, timer_val in signal_states:
                cx, cy = capsuleCoods[i]
                
                card = pygame.Surface((card_w, card_h), pygame.SRCALPHA)
                
                # Card background
                pygame.draw.rect(card, (0, 0, 0, 92), (5, 8, card_w - 6, card_h - 6), border_radius=12)
                pygame.draw.rect(card, (*COLOR_PANEL, 222), (0, 0, card_w, card_h), border_radius=12)
                pygame.draw.rect(card, (*COLOR_BORDER_STRONG, 180), (0, 0, card_w, card_h), 1, border_radius=12)
                
                # === HEADER (always at top) ===
                pygame.draw.circle(card, signal_color, (15, 21), 5)
                lbl_color = COLOR_TEXT if i == currentGreen else COLOR_SECONDARY
                header_surf = self.fit_text(header_labels[i], 14, lbl_color, card_w - 34, True)
                card.blit(header_surf, (28, 12))

                # === AI TIMER ===
                timer_surf = self.fit_text(f"{timer_val} s", 28, signal_color, card_w - 20, True)
                card.blit(timer_surf, ((card_w - timer_surf.get_width()) // 2, 38))
                
                # === Q/C STATS ===
                with simulation_lock:
                    q_len = sum(1 for lane in range(3) for v in vehicles[directionNumbers[i]][lane] if not v.crossed)
                    c_count = vehicles[directionNumbers[i]]['crossed']
                stats_surf = self.fit_text(f"Q: {q_len}    C: {c_count}", 14, COLOR_TEXT, card_w - 18)
                card.blit(stats_surf, ((card_w - stats_surf.get_width()) // 2, 72))
                
                # === SIGNAL LIGHT ===
                box_w, box_h = 34, 52
                box_x = (card_w - box_w) // 2
                box_y = 90
                card.blit(self.signal_light_image(signal_color, (box_w, box_h)), (box_x, box_y))

                # Spawn block toggle button (bottom of the card)
                btn_x = 8
                btn_y = 150
                btn_w = card_w - 16
                btn_h = 26
                is_blocked = (self.blocked_spawn_direction == directionNumbers[i])
                
                btn_color = (239, 68, 68) if is_blocked else (33, 47, 60)
                pygame.draw.rect(card, btn_color, (btn_x, btn_y, btn_w, btn_h), border_radius=5)
                pygame.draw.rect(card, (255, 255, 255) if is_blocked else (70, 90, 105), (btn_x, btn_y, btn_w, btn_h), 1, border_radius=5)
                
                btn_text = "RESUME" if is_blocked else "BLOCK"
                text_color = (255, 255, 255) if is_blocked else COLOR_SECONDARY
                btn_font = self.ui_font(11, True)
                btn_surf = btn_font.render(btn_text, True, text_color)
                card.blit(btn_surf, (btn_x + (btn_w - btn_surf.get_width()) // 2, btn_y + (btn_h - btn_surf.get_height()) // 2))
                
                self.virtual_screen.blit(card, (cx, cy))

            # Foreground dashboard panels
            self.draw_top_left_panel()
            self.draw_bottom_left_panel()
            self.draw_scenario_panel()
            self.draw_why_panel()
            self.draw_rl_dashboard()
            self.draw_analytics_chart()

            # Check for hover on main mode cards
            tooltip_text = None
            tooltip_rect = None
            card_w = 112
            card_h = 185
            def clamp_card_local(x_pos, y_pos):
                return (
                    max(MAP_X + 12, min(x_pos, MAP_X + MAP_W - card_w - 12)),
                    max(MAP_Y + 12, min(y_pos, MAP_Y + MAP_H - card_h - 12))
                )
            capsuleCoods = [
                clamp_card_local(490, 200),  # EAST
                clamp_card_local(985, 200),  # SOUTH
                clamp_card_local(985, 630),  # WEST
                clamp_card_local(490, 630)   # NORTH
            ]
            for idx in range(noOfSignals):
                cx, cy = capsuleCoods[idx]
                btn_rect = pygame.Rect(cx + 8, cy + 150, card_w - 16, 26)
                if btn_rect.collidepoint(virtual_x, virtual_y):
                    target_dir = directionNumbers[idx]
                    if self.blocked_spawn_direction == target_dir:
                        tooltip_text = "CLICK TO RESUME CARS SPAWNING"
                    else:
                        tooltip_text = "CLICK TO STOP CARS FROM SPAWNING"
                    tooltip_rect = btn_rect
                    break
                    
            if tooltip_text and tooltip_rect:
                tx = tooltip_rect.centerx
                ty = tooltip_rect.top - 12
                t_font = self.ui_font(11, True)
                t_surf = t_font.render(tooltip_text, True, COLOR_TEXT)
                pad_x, pad_y = 10, 6
                bg_w = t_surf.get_width() + pad_x * 2
                bg_h = t_surf.get_height() + pad_y * 2
                bg_x = max(10, min(tx - bg_w // 2, UI_WIDTH - bg_w - 10))
                bg_y = max(10, ty - bg_h)
                pygame.draw.rect(self.virtual_screen, (0, 0, 0, 150), (bg_x + 2, bg_y + 3, bg_w, bg_h), border_radius=6)
                pygame.draw.rect(self.virtual_screen, (6, 18, 28, 245), (bg_x, bg_y, bg_w, bg_h), border_radius=6)
                pygame.draw.rect(self.virtual_screen, COLOR_CYAN, (bg_x, bg_y, bg_w, bg_h), 1, border_radius=6)
                self.virtual_screen.blit(t_surf, (bg_x + pad_x, bg_y + pad_y))

            # Draw the virtual screen onto the actual window screen with scale
            self.screen.fill(COLOR_BG)
            scaled_surf = pygame.transform.smoothscale(self.virtual_screen, (self.scale_width, self.scale_height))
            self.screen.blit(scaled_surf, (self.x_offset, self.y_offset))

            pygame.display.update()
            clock.tick(FPS)

        pygame.quit()


if __name__ == "__main__":
    Main()