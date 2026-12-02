#pragma once

#include "DroneState.h"

namespace drone_learning
{
	class DroneSensorModel
	{
	public:
		// The first version is a deterministic debug sensor. Future versions
		// can replace these state values with camera and IMU measurements.
		DroneObservation Observe(const DroneState& state) const;
	};
}
