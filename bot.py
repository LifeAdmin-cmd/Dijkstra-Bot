#!/usr/bin/env python3
import heapq
import itertools  # <-- NEW IMPORT
import json
import random
import sys
import time
from collections import deque

# Set seed for deterministic random-move fallback
random.seed(1)


class Bot:
    def __init__(self):
        """Initializes bot state."""
        self.first_tick = True
        self.map_data = []  # 2D list for map
        self.width = 0
        self.height = 0
        self.path = []  # Current path to follow
        self.target = None  # Current (x, y) target
        self.central_point = (0, 0)

        # --- Properties for Timing ---
        self.total_overtime_estimate_ms = 0.0
        self.soft_limit_ms = 100.0
        self.tick = 0

        # --- Properties for Signal Hunting ---
        self.last_signal = 0.0
        self.hunting_direction = None

        # --- NEW: TSP Limit ---
        # The max number of gems to include in our TSP calculation.
        # (N+1)^2 Dijkstra calls + N! route checks.
        # 5 is already 6*6=36 Dijkstra calls + 120 checks.
        # Do NOT set this higher than 6.
        self.tsp_gem_limit = 5

    def setup(self, config):
        """Initializes bot state on the first tick."""
        self.width = config.get("width")
        self.height = config.get("height")
        self.map_data = [["unknown"] * self.width for _ in range(self.height)]
        self.central_point = (self.width // 2, self.height // 2)
        print(
            f"Dijkstra Bot (Python) launching on a {self.width}x{self.height} map",
            file=sys.stderr,
            flush=True,
        )

    def get_neighbors(self, pos):
        """Gets valid, traversable neighbors for a given position."""
        x, y = pos
        neighbors = [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]
        valid_neighbors = []
        for nx, ny in neighbors:
            if 0 <= nx < self.width and 0 <= ny < self.height:
                if self.map_data[ny][nx] != "wall":
                    valid_neighbors.append((nx, ny))
        return valid_neighbors

    def dijkstra(self, start, goal):
        """Finds the shortest path from start to goal. Returns the full path."""
        distances = {}
        previous_nodes = {}
        pq = [(0, start)]
        distances[start] = 0

        while pq:
            current_distance, current_node = heapq.heappop(pq)
            if current_distance > distances.get(current_node, float("inf")):
                continue
            if current_node == goal:
                break
            for neighbor in self.get_neighbors(current_node):
                distance = current_distance + 1
                if distance < distances.get(neighbor, float("inf")):
                    distances[neighbor] = distance
                    previous_nodes[neighbor] = current_node
                    heapq.heappush(pq, (distance, neighbor))

        # Path Reconstruction
        path = []
        current = goal
        if current not in distances or distances[current] == float("inf"):
            return []  # Goal not reachable
        while current in previous_nodes:
            path.append(current)
            current = previous_nodes[current]
        if current == start:
            path.append(start)
            return path[::-1]
        return []

    def get_path_length(self, path_cache, start, goal):
        """
        Helper function to get path length from cache,
        or compute it with Dijkstra if not present.
        """
        if (start, goal) in path_cache:
            return path_cache[(start, goal)]

        path = self.dijkstra(start, goal)
        length = (len(path) - 1) if path else float("inf")

        path_cache[(start, goal)] = length
        path_cache[(goal, start)] = length  # Paths are symmetrical
        return length

    def get_move_direction(self, current_pos, next_pos):
        """Converts two positions into a cardinal direction move."""
        dx = next_pos[0] - current_pos[0]
        dy = next_pos[1] - current_pos[1]
        if dx == 1:
            return "E"
        if dx == -1:
            return "W"
        if dy == 1:
            return "S"
        if dy == -1:
            return "N"
        return "WAIT"

    def update_map(self, data):
        """Updates the internal map with new data from the game."""
        for x, y in data.get("floor", []):
            self.map_data[y][x] = "floor"
        for x, y in data.get("wall", []):
            self.map_data[y][x] = "wall"
        bot_x, bot_y = data["bot"]
        self.map_data[bot_y][bot_x] = "floor"
        for gem in data.get("visible_gems", []):
            gem_x, gem_y = gem["position"]
            self.map_data[gem_y][gem_x] = "floor"

    def manhattan_dist(self, pos1, pos2):
        return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])

    def get_random_valid_move(self, bot_pos):
        """Picks a random valid cardinal direction to move."""
        valid_moves = [
            self.get_move_direction(bot_pos, n) for n in self.get_neighbors(bot_pos)
        ]
        return random.choice(valid_moves) if valid_moves else "WAIT"

    def find_closest_unknown(self, start_pos):
        """Finds the closest "unknown" tile using a Breadth-First Search (BFS)."""
        queue = deque([start_pos])
        visited = {start_pos}
        while queue:
            current_pos = queue.popleft()
            cx, cy = current_pos
            if (
                0 <= cx < self.width
                and 0 <= cy < self.height
                and self.map_data[cy][cx] == "unknown"
            ):
                return current_pos
            for neighbor in self.get_neighbors(current_pos):
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)
        return None

    def print_timing(self, start_time):
        """Calculates and prints timing info to stderr."""
        end_time = time.perf_counter()
        elapsed_ms = (end_time - start_time) * 1000.0
        overtime = 0.0
        if elapsed_ms > self.soft_limit_ms and self.tick > 0:
            overtime = elapsed_ms - self.soft_limit_ms
            self.total_overtime_estimate_ms += overtime
        print(
            f"Tick {self.tick}: {elapsed_ms:.2f} ms. "
            f"Overtime: +{overtime:.2f} ms. "
            f"Total Overtime: {self.total_overtime_estimate_ms:.2f} ms",
            file=sys.stderr,
            flush=True,
        )

    # --- FULL RUN FUNCTION ---

    def run(self):
        """Main game loop."""
        for line in sys.stdin:
            start_time = time.perf_counter()
            data = json.loads(line)
            self.tick = data.get("tick", 0)

            if self.first_tick:
                self.setup(data.get("config", {}))
                self.first_tick = False

            bot_pos = tuple(data["bot"])
            visible_gems = data.get("visible_gems", [])
            current_signal = data.get("signal_level", 0.0)
            self.update_map(data)

            # --- Target Selection Logic ---
            best_gem_target = None
            best_gem_score = -float("inf")

            # This cache will store path lengths: (pos_a, pos_b) -> length
            path_cache = {}

            # --- PRIORITY 1: GEM TARGETING ---

            # 1. Find all *individually* profitable gems
            profitable_gems = []
            for gem in visible_gems:
                gem_info = {"pos": tuple(gem["position"]), "ttl": gem["ttl"]}

                # Get path length from bot to this gem
                path_len = self.get_path_length(path_cache, bot_pos, gem_info["pos"])
                if path_len == float("inf"):
                    continue  # Gem is unreachable

                net_score = gem_info["ttl"] - path_len
                if net_score > 0:
                    gem_info["net_score"] = net_score
                    profitable_gems.append(gem_info)

            # Sort by best individual score
            profitable_gems.sort(key=lambda g: g["net_score"], reverse=True)

            # 2. Select gems for TSP calculation
            tsp_gems = profitable_gems[: self.tsp_gem_limit]

            if tsp_gems:
                # 3. Build the full path_cache (distance matrix)
                nodes = [bot_pos] + [g["pos"] for g in tsp_gems]
                for i in range(len(nodes)):
                    for j in range(i + 1, len(nodes)):
                        self.get_path_length(path_cache, nodes[i], nodes[j])

                # 4. Evaluate all permutations
                for perm in itertools.permutations(tsp_gems):
                    current_time = 0
                    current_score = 0
                    last_pos = bot_pos

                    for gem in perm:
                        path_len = path_cache.get((last_pos, gem["pos"]), float("inf"))
                        if path_len == float("inf"):
                            current_score = -float("inf")
                            break  # Invalid route

                        current_time += path_len
                        score = gem["ttl"] - current_time
                        if score > 0:
                            current_score += score
                        last_pos = gem["pos"]

                    # This permutation's total score is a candidate
                    if current_score > best_gem_score:
                        best_gem_score = current_score
                        best_gem_target = perm[0][
                            "pos"
                        ]  # Target is the *first gem* of this route

            # 5. Check if any *other* gems (not in TSP) are a better "greedy" target
            for gem in profitable_gems[self.tsp_gem_limit :]:
                if gem["net_score"] > best_gem_score:
                    best_gem_score = gem["net_score"]
                    best_gem_target = gem["pos"]

            # --- End of Gem Targeting ---

            if best_gem_target:
                # A profitable gem route was found. This is our new plan.
                self.hunting_direction = None
                self.last_signal = 0.0
                if self.target != best_gem_target:
                    self.target = best_gem_target
                    self.path = self.dijkstra(bot_pos, self.target)
                    if self.path:
                        self.path.pop(0)

            # --- PRIORITY 2: SIGNAL HUNTING ---
            elif current_signal > 0:
                self.path = []
                self.target = None
                move = "WAIT"
                if current_signal > self.last_signal and self.hunting_direction:
                    move = self.hunting_direction
                else:
                    move = self.get_random_valid_move(bot_pos)
                    self.hunting_direction = move
                self.last_signal = current_signal
                self.print_timing(start_time)
                print(move, flush=True)
                continue

            # --- PRIORITY 3: EXPLORATION (with persistence) ---
            elif self.path:
                self.last_signal = 0.0
                self.hunting_direction = None
                next_x, next_y = self.path[0]
                if self.map_data[next_y][next_x] == "wall":
                    self.path = []
                    self.target = None

            if not self.path and not best_gem_target:
                # Idle: Find new exploration target
                self.last_signal = 0.0
                self.hunting_direction = None
                self.target = self.find_closest_unknown(bot_pos)
                if self.target and bot_pos != self.target:
                    self.path = self.dijkstra(bot_pos, self.target)
                    if self.path:
                        self.path.pop(0)
                else:
                    self.path = []

            # 4. Get Next Move
            move = "WAIT"
            if self.path:
                next_pos = self.path.pop(0)
                move = self.get_move_direction(bot_pos, next_pos)
            elif not best_gem_target:
                move = self.get_random_valid_move(bot_pos)

            # 5. Send move to game engine & Print Timing
            self.print_timing(start_time)
            print(move, flush=True)


if __name__ == "__main__":
    Bot().run()
