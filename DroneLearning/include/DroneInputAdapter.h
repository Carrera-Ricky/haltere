#pragma once

#include "DroneAction.h"

namespace drone_learning
{
	struct RawControllerInput
	{
		// Provisional controller contract: all axes are centered signed values.
		float throttle = 0.0f;
		float roll = 0.0f;
		float pitch = 0.0f;
		float yaw = 0.0f;
	};

	class DroneInputAdapter
	{
	public:
		DroneAction Adapt(const RawControllerInput& input) const;
	};
}
