#!/usr/bin/env python3
import heapq
import json
import random
import sys

# Set seed for deterministic random-move fallback
random.seed(1)


class Bot:
    def __init__(self):
        self.first_tick = True
        self.map_data = []  # 2D list for map
        self.width = 0
        self.height = 0
        self.path = []  # Current path to follow
        self.target = None  # Current (x, y) target
        self.central_point = (0, 0)  # (x, y) for the map center

    def setup(self, config):
        """Initializes bot state on the first tick."""
        self.width = config.get("width")
        self.height = config.get("height")
        # Initialize map as a 2D array of "unknown"
        self.map_data = [["unknown"] * self.width for _ in range(self.height)]
        # Set the "return" point to the geometric center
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
            # Check bounds
            if 0 <= nx < self.width and 0 <= ny < self.height:
                # Pathfind through unknown tiles, but not walls
                if self.map_data[ny][nx] != "wall":
                    valid_neighbors.append((nx, ny))
        return valid_neighbors

    def dijkstra(self, start, goal):
        """
        Implementation of Dijkstra's algorithm.
        Finds the shortest path from start to goal.
        """
        distances = {}  # Store {node: distance}
        previous_nodes = {}  # Store {node: previous_node}

        # Priority queue stores (distance, node)
        pq = [(0, start)]
        distances[start] = 0

        while pq:
            current_distance, current_node = heapq.heappop(pq)

            # If this is a stale entry (found a shorter path already), skip
            if current_distance > distances.get(current_node, float("inf")):
                continue

            # Found the goal
            if current_node == goal:
                break

            for neighbor in self.get_neighbors(current_node):
                distance = current_distance + 1  # All edges have weight 1

                # If this is a shorter path to the neighbor
                if distance < distances.get(neighbor, float("inf")):
                    distances[neighbor] = distance
                    previous_nodes[neighbor] = current_node
                    heapq.heappush(pq, (distance, neighbor))

        # --- Path Reconstruction ---
        path = []
        current = goal

        # If goal was never reached
        if current not in distances or distances[current] == float("inf"):
            return []

        # Work backwards from goal to start
        while current in previous_nodes:
            path.append(current)
            current = previous_nodes[current]

        if current == start:
            path.append(start)
            # Return path from [start, ... , goal]
            return path[::-1]

        return []  # No path found

    def get_move_direction(self, current_pos, next_pos):
        """Converts two positions into a cardinal direction move."""
        dx = next_pos[0] - current_pos[0]
        dy = next_pos[1] - current_pos[1]
        if dx == 1:
            return "E"
        if dx == -1:
            return "W"
        if dy == 1:
            return "S"  # +y is South
        if dy == -1:
            return "N"  # -y is North
        return "STOP"

    def update_map(self, data):
        """Updates the internal map with new data from the game."""
        # Update floor tiles
        for x, y in data.get("floor", []):
            self.map_data[y][x] = "floor"
        # Update wall tiles
        for x, y in data.get("wall", []):
            self.map_data[y][x] = "wall"

        # Bot's current position is definitely floor
        bot_x, bot_y = data["bot"]
        self.map_data[bot_y][bot_x] = "floor"

        # Gem positions are also floor
        for gem in data.get("visible_gems", []):
            gem_x, gem_y = gem["position"]
            self.map_data[gem_y][gem_x] = "floor"

    def manhattan_dist(self, pos1, pos2):
        """Calculates Manhattan distance (grid distance)."""
        return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])

    def run(self):
        """Main game loop."""
        for line in sys.stdin:
            data = json.loads(line)

            if self.first_tick:
                self.setup(data.get("config", {}))
                self.first_tick = False

            # 1. Get current state
            bot_pos = tuple(data["bot"])
            visible_gems = data.get("visible_gems", [])

            # 2. Update internal map
            self.update_map(data)

            # 3. Determine best target
            best_target = None
            if visible_gems:
                # Find *heuristically* closest gem (Manhattan distance)
                closest_gem = min(
                    visible_gems,
                    key=lambda g: self.manhattan_dist(bot_pos, g["position"]),
                )
                best_target = tuple(closest_gem["position"])
            else:
                # No gems, target the central point
                best_target = self.central_point

            # 4. Path Management
            recalculate_path = False

            # Recalculate if:
            # - The target has changed
            # - We have no path (e.g., just started or finished old path)
            # - The next step in our path is now known to be a wall

            if best_target != self.target:
                recalculate_path = True
            elif not self.path:
                recalculate_path = True
            elif self.path:
                next_x, next_y = self.path[0]
                if self.map_data[next_y][next_x] == "wall":
                    recalculate_path = True

            if recalculate_path:
                self.target = best_target
                if bot_pos == self.target:
                    self.path = []  # We're already there
                else:
                    # Calculate the new path
                    self.path = self.dijkstra(bot_pos, self.target)
                    if self.path:
                        # Remove the first step (which is our current position)
                        self.path.pop(0)

            # 5. Get Next Move
            move = "STOP"
            if self.path:
                # Follow the path
                next_pos = self.path.pop(0)
                move = self.get_move_direction(bot_pos, next_pos)
            elif bot_pos == self.target:
                # Arrived at target (or target is current pos)
                move = "STOP"
            else:
                # No path found (target is unreachable)
                # Fallback: make a random valid move to explore/get unstuck
                valid_moves = []
                for neighbor in self.get_neighbors(bot_pos):
                    valid_moves.append(self.get_move_direction(bot_pos, neighbor))

                if valid_moves:
                    move = random.choice(valid_moves)
                else:
                    move = "STOP"  # Truly boxed in

            # 6. Send move to game engine
            print(move, flush=True)


if __name__ == "__main__":
    Bot().run()
