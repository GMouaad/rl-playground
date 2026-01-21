"""
Configuration for the Street Crossing environment.

Contains realistic parameters based on traffic studies and urban planning standards.
"""

from dataclasses import dataclass, field


@dataclass
class StreetCrossingConfig:
    """
    Configuration parameters for the Street Crossing environment.

    All physical quantities use SI units (meters, seconds, m/s).

    Attributes:
        num_lanes: Number of lanes to cross (default: 4 for typical urban road)
        lane_width: Width of each lane in meters (standard: 3.5m)
        pedestrian_speed: Walking speed in m/s (average adult: 1.2 m/s)
        car_speed_min: Minimum car speed in m/s (30 km/h ≈ 8.33 m/s)
        car_speed_max: Maximum car speed in m/s (50 km/h ≈ 13.89 m/s)
        arrival_rate: Average car arrivals per second per lane (Poisson λ)
        dt: Discrete time step in seconds
        road_visible_distance: How far the pedestrian can see cars approaching
        reward_collision: Penalty for getting hit by a car
        reward_goal: Reward for successfully crossing
        reward_step: Small penalty per time step (encourages efficiency)
    """

    # Road geometry
    num_lanes: int = 4
    lane_width: float = 3.5  # meters

    # Pedestrian parameters
    pedestrian_speed: float = 1.2  # m/s (average walking speed)

    # Traffic parameters
    car_speed_min: float = 8.33  # m/s (30 km/h)
    car_speed_max: float = 13.89  # m/s (50 km/h)
    arrival_rate: float = 0.5  # cars per second per lane (Poisson λ)
    road_visible_distance: float = 100.0  # meters (how far pedestrian can see)

    # Simulation parameters
    dt: float = 0.5  # seconds per timestep

    # Reward parameters
    reward_collision: float = -100.0
    reward_goal: float = 100.0
    reward_step: float = -0.5  # Reduced from -1.0 to avoid rushing
    reward_progress: float = 10.0  # Bonus for crossing each lane

    # Derived properties
    @property
    def road_width(self) -> float:
        """Total width of the road in meters."""
        return self.num_lanes * self.lane_width

    @property
    def crossing_time_estimate(self) -> float:
        """Estimated time to cross without waiting (seconds)."""
        return self.road_width / self.pedestrian_speed

    @property
    def lane_crossing_time(self) -> float:
        """Time to cross one lane (seconds)."""
        return self.lane_width / self.pedestrian_speed

    def validate(self) -> None:
        """Validate configuration parameters."""
        if self.num_lanes < 1:
            raise ValueError("num_lanes must be at least 1")
        if self.lane_width <= 0:
            raise ValueError("lane_width must be positive")
        if self.pedestrian_speed <= 0:
            raise ValueError("pedestrian_speed must be positive")
        if self.car_speed_min <= 0 or self.car_speed_max < self.car_speed_min:
            raise ValueError("Invalid car speed range")
        if self.arrival_rate < 0:
            raise ValueError("arrival_rate cannot be negative")
        if self.dt <= 0:
            raise ValueError("dt must be positive")
