#pragma once

namespace drone_learning
{
	struct Vec3
	{
		float x = 0.0f;
		float y = 0.0f;
		float z = 0.0f;
	};

	struct DroneState
	{
		Vec3 position;
		Vec3 velocity;
		Vec3 orientation;
		float timestamp = 0.0f;
	};

	struct DroneObservation
	{
		// Debug observation for the first milestone. These fields are exposed
		// through a sensor model, not passed directly from the simulator.
		Vec3 position;
		Vec3 velocity;
		Vec3 orientation;
		float timestamp = 0.0f;
	};
}
