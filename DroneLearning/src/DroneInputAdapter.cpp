#include "DroneInputAdapter.h"

#include <algorithm>

namespace drone_learning
{
	DroneAction DroneInputAdapter::Adapt(const RawControllerInput& input) const
	{
		const float centeredThrottle = std::clamp(input.throttle, -1.0f, 1.0f);

		DroneAction action;
		action.throttle = (centeredThrottle + 1.0f) * 0.5f;
		action.roll = input.roll;
		action.pitch = input.pitch;
		action.yaw = input.yaw;
		action.Clamp();
		return action;
	}
}
