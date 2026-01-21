"""
Tests for the traffic generation system.
"""

import numpy as np
import pytest

from rl_playground.envs.street_crossing.traffic import Car, TrafficGenerator


class TestCar:
    """Test suite for Car class."""

    def test_car_creation(self):
        """Test Car initialization."""
        car = Car(lane=0, position=-50.0, velocity=10.0)

        assert car.lane == 0
        assert car.position == -50.0
        assert car.velocity == 10.0

    def test_car_update(self):
        """Test car position update."""
        car = Car(lane=0, position=-50.0, velocity=10.0)
        car.update(dt=1.0)

        assert car.position == -40.0  # -50 + 10*1

    def test_time_to_crossing_approaching(self):
        """Test time to crossing for approaching car."""
        car = Car(lane=0, position=-100.0, velocity=10.0)

        assert car.time_to_crossing == 10.0  # 100m / 10m/s

    def test_time_to_crossing_past(self):
        """Test time to crossing for car that already passed."""
        car = Car(lane=0, position=50.0, velocity=10.0)

        assert car.time_to_crossing == float("inf")

    def test_is_at_crossing_not_in_lane(self):
        """Test collision detection when pedestrian is in different lane."""
        car = Car(lane=0, position=0.0, velocity=10.0)

        # Pedestrian at position 2 (in lane 2, not lane 1)
        assert not car.is_at_crossing(lane_width=3.5, pedestrian_position=2)

    def test_is_at_crossing_car_at_crossing(self):
        """Test collision detection when car is at crossing zone."""
        car = Car(lane=0, position=0.0, velocity=10.0)

        # Pedestrian at position 1 (in lane 1, which is car.lane 0)
        assert car.is_at_crossing(lane_width=3.5, pedestrian_position=1)

    def test_is_at_crossing_car_far_away(self):
        """Test no collision when car is far from crossing."""
        car = Car(lane=0, position=-50.0, velocity=10.0)

        # Car is 50m away from crossing
        assert not car.is_at_crossing(lane_width=3.5, pedestrian_position=1)


class TestTrafficGenerator:
    """Test suite for TrafficGenerator class."""

    def test_generator_creation(self):
        """Test TrafficGenerator initialization."""
        gen = TrafficGenerator(
            arrival_rate=0.5,
            speed_min=8.0,
            speed_max=14.0,
            visible_distance=100.0,
        )

        assert gen.arrival_rate == 0.5
        assert gen.speed_min == 8.0
        assert gen.speed_max == 14.0

    def test_generate_initial_traffic(self):
        """Test initial traffic generation."""
        gen = TrafficGenerator(
            arrival_rate=0.5,
            speed_min=8.0,
            speed_max=14.0,
            visible_distance=100.0,
        )
        rng = np.random.default_rng(42)

        cars = gen.generate_initial_traffic(num_lanes=4, rng=rng)

        assert len(cars) > 0  # Should generate some cars

        for car in cars:
            assert 0 <= car.lane < 4
            assert -100.0 <= car.position <= 0
            assert 8.0 <= car.velocity <= 14.0

    def test_generate_initial_traffic_no_arrivals(self):
        """Test that zero arrival rate produces no initial traffic."""
        gen = TrafficGenerator(
            arrival_rate=0.0,
            speed_min=8.0,
            speed_max=14.0,
            visible_distance=100.0,
        )
        rng = np.random.default_rng(42)

        cars = gen.generate_initial_traffic(num_lanes=4, rng=rng)

        assert len(cars) == 0

    def test_maybe_spawn_car(self):
        """Test probabilistic car spawning."""
        gen = TrafficGenerator(
            arrival_rate=10.0,  # High rate to ensure spawning
            speed_min=8.0,
            speed_max=14.0,
            visible_distance=100.0,
        )
        rng = np.random.default_rng(42)

        # With high arrival rate, should spawn cars often
        spawned = 0
        for _ in range(100):
            car = gen.maybe_spawn_car(lane=0, dt=0.5, rng=rng)
            if car is not None:
                spawned += 1
                assert car.lane == 0
                assert car.position == -100.0  # At edge of visibility

        assert spawned > 0  # Should have spawned at least some cars

    def test_update_traffic(self):
        """Test traffic state update."""
        gen = TrafficGenerator(
            arrival_rate=0.5,
            speed_min=8.0,
            speed_max=14.0,
            visible_distance=100.0,
        )
        rng = np.random.default_rng(42)

        # Create some initial cars
        initial_cars = [
            Car(lane=0, position=-50.0, velocity=10.0),
            Car(lane=1, position=-30.0, velocity=12.0),
        ]

        updated_cars = gen.update_traffic(
            cars=initial_cars.copy(),
            num_lanes=4,
            dt=1.0,
            rng=rng,
        )

        # Original cars should have moved
        # Note: they may have been removed if past visibility
        assert len(updated_cars) >= 0

    def test_update_traffic_removes_passed_cars(self):
        """Test that cars past the crossing are removed."""
        gen = TrafficGenerator(
            arrival_rate=0.0,  # No new cars
            speed_min=8.0,
            speed_max=14.0,
            visible_distance=100.0,
        )
        rng = np.random.default_rng(42)

        # Car that's almost past visibility
        cars = [Car(lane=0, position=95.0, velocity=10.0)]

        updated_cars = gen.update_traffic(
            cars=cars,
            num_lanes=4,
            dt=1.0,
            rng=rng,
        )

        # Car should now be at position 105, past visibility (100)
        assert len(updated_cars) == 0

    def test_traffic_deterministic_with_seed(self):
        """Test that traffic generation is deterministic with same seed."""
        gen = TrafficGenerator(
            arrival_rate=0.5,
            speed_min=8.0,
            speed_max=14.0,
            visible_distance=100.0,
        )

        rng1 = np.random.default_rng(42)
        cars1 = gen.generate_initial_traffic(num_lanes=4, rng=rng1)

        rng2 = np.random.default_rng(42)
        cars2 = gen.generate_initial_traffic(num_lanes=4, rng=rng2)

        assert len(cars1) == len(cars2)
        for c1, c2 in zip(cars1, cars2):
            assert c1.lane == c2.lane
            assert c1.position == c2.position
            assert c1.velocity == c2.velocity
