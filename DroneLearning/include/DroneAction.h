#pragma once

#include <algorithm>

namespace drone_learning
{
	struct DroneAction
	{
		// Throttle uses [0, 1]; the other controller axes use [-1, 1].
		float throttle = 0.5f;
		float roll = 0.0f;
		float pitch = 0.0f;
		float yaw = 0.0f;

		void Clamp()
		{
			throttle = std::clamp(throttle, 0.0f, 1.0f);
			roll = std::clamp(roll, -1.0f, 1.0f);
			pitch = std::clamp(pitch, -1.0f, 1.0f);
			yaw = std::clamp(yaw, -1.0f, 1.0f);
		}

		static DroneAction Neutral()
		{
			return DroneAction{};
		}
	};
}
