"""
Traffic generation using Poisson process.

Implements realistic traffic arrival patterns based on traffic flow theory.
Car arrivals follow an exponential distribution (Poisson process).
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class Car:
    """
    Represents a car on the road.

    Attributes:
        lane: Which lane the car is in (0-indexed)
        position: Distance from the crossing point in meters
                  (negative = approaching, positive = past crossing)
        velocity: Speed in m/s (positive = approaching crossing)
    """

    lane: int
    position: float  # Distance from crossing (negative = approaching)
    velocity: float  # Speed in m/s

    def update(self, dt: float) -> None:
        """Update car position based on velocity and time step."""
        # Position increases (cars move toward and past the crossing)
        self.position += self.velocity * dt

    @property
    def time_to_crossing(self) -> float:
        """Time until the car reaches the crossing point (seconds)."""
        if self.position >= 0:
            return float("inf")  # Already past
        return abs(self.position) / self.velocity if self.velocity > 0 else float("inf")

    def is_at_crossing(self, lane_width: float, pedestrian_position: float) -> bool:
        """
        Check if car is at the crossing zone for a given pedestrian position.

        Args:
            lane_width: Width of each lane in meters
            pedestrian_position: Which lane the pedestrian is in (0 = before road)

        Returns:
            True if car overlaps with pedestrian's current lane
        """
        # Pedestrian at position p is crossing lane p (when p >= 1)
        if pedestrian_position <= 0:
            return False  # Pedestrian hasn't started crossing

        current_lane = int(pedestrian_position)  # 1-indexed lane number
        if current_lane != self.lane + 1:  # Car lanes are 0-indexed
            return False

        # Check if car is within the crossing zone
        # Crossing zone is from -lane_width/2 to +lane_width/2 around position 0
        car_length = 4.5  # Average car length in meters
        car_front = self.position + car_length / 2
        car_back = self.position - car_length / 2

        # The crossing is at position 0
        crossing_zone_start = -lane_width / 2
        crossing_zone_end = lane_width / 2

        return car_front >= crossing_zone_start and car_back <= crossing_zone_end


class TrafficGenerator:
    """
    Generates realistic traffic using a Poisson process.

    Traffic arrivals follow an exponential distribution, which is
    commonly used in traffic flow theory to model vehicle arrivals.
    """

    def __init__(
        self,
        arrival_rate: float,
        speed_min: float,
        speed_max: float,
        visible_distance: float,
    ):
        """
        Initialize the traffic generator.

        Args:
            arrival_rate: Average arrivals per second per lane (Poisson λ)
            speed_min: Minimum car speed in m/s
            speed_max: Maximum car speed in m/s
            visible_distance: How far cars can be seen approaching
        """
        self.arrival_rate = arrival_rate
        self.speed_min = speed_min
        self.speed_max = speed_max
        self.visible_distance = visible_distance

    def generate_initial_traffic(
        self,
        num_lanes: int,
        rng: np.random.Generator,
    ) -> list[Car]:
        """
        Generate initial traffic state for all lanes.

        Uses Poisson process to generate cars already on the road
        at the start of an episode.

        Args:
            num_lanes: Number of lanes to generate traffic for
            rng: NumPy random generator for reproducibility

        Returns:
            List of Car objects representing initial traffic
        """
        cars = []

        for lane in range(num_lanes):
            # Generate cars for this lane using Poisson process
            # Average spacing = average speed / arrival rate
            avg_speed = (self.speed_min + self.speed_max) / 2
            avg_spacing = avg_speed / self.arrival_rate if self.arrival_rate > 0 else float("inf")

            if avg_spacing < float("inf"):
                # Start from the visible distance, work backward
                position = -rng.exponential(avg_spacing / 2)  # Random offset

                while position > -self.visible_distance:
                    speed = rng.uniform(self.speed_min, self.speed_max)
                    cars.append(Car(lane=lane, position=position, velocity=speed))

                    # Next car is behind (more negative position)
                    gap = rng.exponential(avg_spacing)
                    position -= gap

        return cars

    def maybe_spawn_car(
        self,
        lane: int,
        dt: float,
        rng: np.random.Generator,
    ) -> Car | None:
        """
        Possibly spawn a new car at the edge of visibility.

        Uses Poisson process: probability of arrival in dt seconds
        follows an exponential distribution.

        Args:
            lane: Which lane to potentially spawn a car in
            dt: Time step in seconds
            rng: NumPy random generator

        Returns:
            A new Car if one should spawn, None otherwise
        """
        # Probability of at least one arrival in time dt
        # For Poisson process: P(arrival) = 1 - e^(-λ*dt)
        if self.arrival_rate <= 0:
            return None

        prob_arrival = 1 - np.exp(-self.arrival_rate * dt)

        if rng.random() < prob_arrival:
            speed = rng.uniform(self.speed_min, self.speed_max)
            return Car(
                lane=lane,
                position=-self.visible_distance,
                velocity=speed,
            )

        return None

    def update_traffic(
        self,
        cars: list[Car],
        num_lanes: int,
        dt: float,
        rng: np.random.Generator,
    ) -> list[Car]:
        """
        Update all cars and potentially spawn new ones.

        Args:
            cars: Current list of cars
            num_lanes: Number of lanes
            dt: Time step in seconds
            rng: NumPy random generator

        Returns:
            Updated list of cars (old cars removed, new cars added)
        """
        # Update existing cars
        for car in cars:
            car.update(dt)

        # Remove cars that have passed far beyond the crossing
        cars = [car for car in cars if car.position < self.visible_distance]

        # Potentially spawn new cars in each lane
        for lane in range(num_lanes):
            new_car = self.maybe_spawn_car(lane, dt, rng)
            if new_car is not None:
                cars.append(new_car)

        return cars
