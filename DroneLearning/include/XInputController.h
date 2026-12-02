#pragma once

#include "DroneInputAdapter.h"

#include <cstdint>

namespace drone_learning
{
	struct ControllerSample
	{
		RawControllerInput rawInput;
		float leftTrigger = 0.0f;
		float rightTrigger = 0.0f;
	};

	class XInputController
	{
	public:
		bool Poll(std::uint32_t controllerIndex, ControllerSample& sample) const;
		bool PollFirstConnected(std::uint32_t& controllerIndex, ControllerSample& sample) const;

	private:
		static float NormalizeStick(std::int16_t value, std::int16_t deadzone);
	};
}
