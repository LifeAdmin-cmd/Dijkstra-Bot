#!/usr/bin/env python3
import heapq
import itertools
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

        # --- TSP Limit ---
        self.tsp_gem_limit = 5

    def setup(self, config):
        """Initializes bot state on the first tick."""
        self.width = config.get("width")
        self.height = config.get("height")
        self.map_data = [["unknown"] * self.width for _ in range(self.height)]
        self.central_point = (self.width // 2, self.height // 2)
        print(
            f"A* Frontier Bot (Python) launching on a {self.width}x{self.height} map",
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

    def manhattan_dist(self, pos1, pos2):
        return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])

    # --- NEW: A* Pathfinding ---
    def a_star(self, start, goal):
        """Finds the shortest path from start to goal using A*."""

        # Priority queue stores (f_score, node)
        # f_score = g_score (distance from start) + h_score (heuristic)
        g_scores = {start: 0}
        h_score = self.manhattan_dist(start, goal)
        pq = [(h_score, start)]  # f_score = 0 + h_score

        previous_nodes = {}

        while pq:
            current_f_score, current_node = heapq.heappop(pq)

            # Use g_score for stale check
            if current_f_score > g_scores.get(
                current_node, float("inf")
            ) + self.manhattan_dist(current_node, goal):
                continue

            if current_node == goal:
                break  # Found the goal

            for neighbor in self.get_neighbors(current_node):
                tentative_g_score = (
                    g_scores[current_node] + 1
                )  # All edges have weight 1

                if tentative_g_score < g_scores.get(neighbor, float("inf")):
                    previous_nodes[neighbor] = current_node
                    g_scores[neighbor] = tentative_g_score
                    f_score = tentative_g_score + self.manhattan_dist(neighbor, goal)
                    heapq.heappush(pq, (f_score, neighbor))

        # --- Path Reconstruction ---
        path = []
        current = goal
        if current not in g_scores:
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
        or compute it with A* if not present.
        """
        if (start, goal) in path_cache:
            return path_cache[(start, goal)]

        path = self.a_star(start, goal)  # <-- Use A*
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

    def get_random_valid_move(self, bot_pos):
        """Picks a random valid cardinal direction to move."""
        valid_moves = [
            self.get_move_direction(bot_pos, n) for n in self.get_neighbors(bot_pos)
        ]
        return random.choice(valid_moves) if valid_moves else "WAIT"

    # --- NEW: Frontier Exploration ---
    def find_best_frontier_target(self, start_pos, path_cache):
        """
        Finds the best 'unknown' tile to explore.
        1. Finds all reachable 'unknown' (frontier) tiles.
        2. Scores them based on adjacent 'floor' tiles (prefers 'doorways').
        3. Returns the *closest* tile with the *highest* score.
        """
        queue = deque([start_pos])
        visited = {start_pos}
        frontier_scores = {}  # (x, y) -> score

        while queue:
            current_pos = queue.popleft()

            # BFS search *only* through known territory
            if self.map_data[current_pos[1]][current_pos[0]] == "unknown":
                continue  # Don't search past the frontier

            for neighbor in self.get_neighbors(current_pos):
                nx, ny = neighbor
                if neighbor in visited:
                    continue

                neighbor_tile = self.map_data[ny][nx]

                if neighbor_tile == "unknown":
                    # This is a frontier tile. Score it.
                    if neighbor not in frontier_scores:
                        score = 0
                        # Check its neighbors (the 4 tiles around the unknown tile)
                        for nnx, nny in [
                            (nx + 1, ny),
                            (nx - 1, ny),
                            (nx, ny + 1),
                            (nx, ny - 1),
                        ]:
                            if 0 <= nnx < self.width and 0 <= nny < self.height:
                                if self.map_data[nny][nnx] == "floor":
                                    score += 1
                        frontier_scores[neighbor] = score

                elif neighbor_tile == "floor":
                    # This is a known floor tile, add it to the queue to search from
                    visited.add(neighbor)
                    queue.append(neighbor)

        if not frontier_scores:
            return None  # No reachable unknown tiles

        # Find the highest score
        max_score = max(frontier_scores.values())

        # Get all tiles with that highest score
        best_frontier_tiles = [
            tile for tile, score in frontier_scores.items() if score == max_score
        ]

        # Of the best-scoring tiles, find the closest one to us
        min_len = float("inf")
        best_target = None
        for target in best_frontier_tiles:
            # Use get_path_length (which uses A*) to find true distance
            length = self.get_path_length(path_cache, start_pos, target)
            if length < min_len:
                min_len = length
                best_target = target

        return best_target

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

            best_gem_target = None
            best_gem_score = -float("inf")
            path_cache = {}

            # --- PRIORITY 1: GEM TARGETING ---
            profitable_gems = []
            for gem in visible_gems:
                gem_info = {"pos": tuple(gem["position"]), "ttl": gem["ttl"]}
                path_len = self.get_path_length(path_cache, bot_pos, gem_info["pos"])
                if path_len == float("inf"):
                    continue
                net_score = gem_info["ttl"] - path_len
                if net_score > 0:
                    gem_info["net_score"] = net_score
                    profitable_gems.append(gem_info)

            profitable_gems.sort(key=lambda g: g["net_score"], reverse=True)
            tsp_gems = profitable_gems[: self.tsp_gem_limit]

            if tsp_gems:
                nodes = [bot_pos] + [g["pos"] for g in tsp_gems]
                for i in range(len(nodes)):
                    for j in range(i + 1, len(nodes)):
                        self.get_path_length(path_cache, nodes[i], nodes[j])

                for perm in itertools.permutations(tsp_gems):
                    current_time = 0
                    current_score = 0
                    last_pos = bot_pos
                    for gem in perm:
                        path_len = path_cache.get((last_pos, gem["pos"]), float("inf"))
                        if path_len == float("inf"):
                            current_score = -float("inf")
                            break
                        current_time += path_len
                        score = gem["ttl"] - current_time
                        if score > 0:
                            current_score += score
                        last_pos = gem["pos"]
                    if current_score > best_gem_score:
                        best_gem_score = current_score
                        best_gem_target = perm[0]["pos"]

            for gem in profitable_gems[self.tsp_gem_limit :]:
                if gem["net_score"] > best_gem_score:
                    best_gem_score = gem["net_score"]
                    best_gem_target = gem["pos"]

            if best_gem_target:
                self.hunting_direction = None
                self.last_signal = 0.0
                if self.target != best_gem_target:
                    self.target = best_gem_target
                    self.path = self.a_star(bot_pos, self.target)  # <-- Use A*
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

                # --- Use new Frontier Exploration ---
                self.target = self.find_best_frontier_target(bot_pos, path_cache)

                if self.target and bot_pos != self.target:
                    # We already have the path length, but we need the *full path*
                    self.path = self.a_star(bot_pos, self.target)  # <-- Use A*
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
